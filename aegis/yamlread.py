"""Read YAML from a model file without running it.

Configs inside model files (NeMo `model_config.yaml`, MLflow `MLmodel`) are YAML that a framework later
turns into objects. Aegis reads them with PyYAML's safe loader, the C loader when libyaml is present,
which builds only plain data: never a loader that builds Python objects. What a scan must not pass
silently is reported as an issue:

- every duplicate key (PyYAML keeps the last value, another loader may keep the first);
- Python tags (`!!python/object/apply:os.system`) and other unknown tags, whose plain value is read so
  the strings under the tag can still be checked;
- YAML that does not parse. Such YAML is searched as text for the keys the caller watches
  (`watched`), so a payload is never passed unread.

YAML within MAX_YAML_BYTES, MAX_YAML_DEPTH and MAX_YAML_NODES (merge keys expanded) is built as
values (`documents`). Past one of these bounds it is still read to its end, as a stream of events:
no node or value tree is built, and for each mapping only the keys the caller keeps (`keep`) are
kept, with merge keys applied and each reading a merge may give (`mappings`). The bounds decide how YAML is
read, never whether it is, so a config padded past them is judged like any other. Aliases stay
shared references, `walk` visits each container once, and the stream keeps one small summary per
anchor, so neither an alias bomb nor a merge key bomb costs more than its text.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any, cast

import yaml
from yaml.nodes import MappingNode, Node, SequenceNode

# Real configs are kilobytes (NeMo's model_config.yaml is about 21 KB), a few levels deep and a few
# thousand nodes. Past these bounds the YAML is read as a stream instead of built as values.
MAX_YAML_BYTES = 16 << 20
MAX_YAML_DEPTH = 128
MAX_YAML_NODES = 1_000_000

_MERGE_TAG = "tag:yaml.org,2002:merge"
_STR_TAG = "tag:yaml.org,2002:str"
_PYTHON_TAG = "tag:yaml.org,2002:python/"


@dataclass(frozen=True)
class YamlIssue:
    kind: str  # duplicate_key | python_tag | unknown_tag | unparseable | too_large | too_deep | too_many_nodes
    where: str  # "line 3", or "" for the whole text
    message: str


@dataclass(frozen=True)
class Collection:
    """A mapping or sequence that a kept key's value is, in YAML read as a stream (not built)."""

    kind: str  # mapping | sequence
    where: str

    def __repr__(self) -> str:
        return f"<{self.kind} at {self.where}>"


_HEAD = 4  # first parts of a path kept for display
_SHOWN = 12  # paths longer than this are shown as their first _HEAD and last _TAIL parts
_TAIL = 6


class YamlPath:
    """Where a mapping sits in streamed YAML: keys and indices from the document's root.

    Stored as a link to its parent, so a mapping deep in hostile YAML costs one link, not a copy of
    its whole path. It compares, hashes and iterates as the tuple of its parts."""

    __slots__ = ("depth", "head", "parent", "part")

    def __init__(self, parent: YamlPath | None = None, part: Any = None) -> None:
        self.parent = parent
        self.part = part
        self.depth: int = 0 if parent is None else parent.depth + 1
        self.head: tuple = () if parent is None else parent.head if parent.depth >= _HEAD else (*parent.head, part)

    def child(self, part: Any) -> YamlPath:
        return YamlPath(self, part)

    def tail(self, count: int) -> tuple:
        parts: list[Any] = []
        node: YamlPath = self
        while node.parent is not None and len(parts) < count:
            parts.append(node.part)
            node = node.parent
        return tuple(reversed(parts))

    def __iter__(self) -> Iterator[Any]:
        return iter(self.tail(self.depth))

    def __len__(self) -> int:
        return self.depth

    def __eq__(self, other: object) -> bool:
        if isinstance(other, (YamlPath, tuple)):
            return tuple(self) == tuple(other)
        return NotImplemented

    def __hash__(self) -> int:
        return hash(tuple(self))

    def __repr__(self) -> str:
        return f"YamlPath{tuple(self)!r}"


@dataclass
class YamlRead:
    documents: list[Any] = field(default_factory=list)
    issues: list[YamlIssue] = field(default_factory=list)
    parsed: bool = True  # False: not built as values, and `documents` is empty
    watched: list[str] = field(default_factory=list)  # watched keys named in text not built as values
    streamed: bool = False  # True: past a bound, read whole as a stream; issues[0] names the bound
    mappings: list[tuple[YamlPath, dict]] = field(default_factory=list)  # streamed: each mapping's kept keys


def _line(node: Node) -> str:
    return f"line {node.start_mark.line + 1}"


def loader_on(base: type) -> type:
    """A safe loader on ``base`` (yaml.CSafeLoader or yaml.SafeLoader) that records issues."""

    class _Loader(base):
        def __init__(self, stream: str | bytes) -> None:
            super().__init__(stream)
            self.issues: list[YamlIssue] = []
            self.checked: set[int] = set()  # mapping nodes whose own keys were checked

        def flatten_mapping(self, node: MappingNode) -> None:
            # Flattening writes merged keys into the node, also into a mapping that another one
            # merges before it is built: its own keys are checked first, once.
            self._check_duplicates(node)
            super().flatten_mapping(node)

        def construct_mapping(self, node: MappingNode, deep: bool = False) -> dict:
            self._check_duplicates(node)
            return super().construct_mapping(node, deep=deep)

        def _check_duplicates(self, node: MappingNode) -> None:
            if id(node) in self.checked:
                return
            self.checked.add(id(node))
            seen = set()
            for key_node, _ in node.value:
                if key_node.tag == _MERGE_TAG:
                    continue
                key = self.construct_object(key_node, deep=True)
                try:
                    duplicate = key in seen
                    seen.add(key)
                except TypeError:  # unhashable: the base class refuses it below
                    continue
                if duplicate:
                    message = f"duplicate key {key!r}: loaders disagree on which value wins"
                    self.issues.append(YamlIssue("duplicate_key", _line(key_node), message))

        def construct_tagged(self, node: Node) -> Any:
            self.issues.append(_tag_issue(node.tag, _line(node)))
            if isinstance(node, MappingNode):
                return self.construct_mapping(node, deep=True)
            if isinstance(node, SequenceNode):
                return self.construct_sequence(node, deep=True)
            return self.construct_scalar(node)

    _Loader.add_constructor(None, _Loader.construct_tagged)
    return _Loader


def _tag_issue(tag: str, where: str) -> YamlIssue:
    if tag.startswith(_PYTHON_TAG):
        name = tag.removeprefix("tag:yaml.org,2002:")
        return YamlIssue("python_tag", where, f"tag !!{name}: an unsafe loader would build a Python object from it")
    return YamlIssue("unknown_tag", where, f"tag {tag} is not standard YAML")


Loader = loader_on(getattr(yaml, "CSafeLoader", yaml.SafeLoader))


def _too_big(data: str | bytes) -> YamlIssue | None:
    """Walk the event stream, which libyaml parses without recursion; stop at the first bound passed."""
    depth = 0
    for events, event in enumerate(yaml.parse(data, Loader=Loader), 1):
        if isinstance(event, (yaml.MappingStartEvent, yaml.SequenceStartEvent)):
            depth += 1
            if depth > MAX_YAML_DEPTH:
                return YamlIssue("too_deep", "", f"nested deeper than {MAX_YAML_DEPTH} levels")
        elif isinstance(event, (yaml.MappingEndEvent, yaml.SequenceEndEvent)):
            depth -= 1
        if events > MAX_YAML_NODES:
            return _too_many()
    return None


def _too_many() -> YamlIssue:
    return YamlIssue("too_many_nodes", "", f"more than {MAX_YAML_NODES:,} nodes once merge keys are expanded")


def _merged(node: MappingNode) -> list[Node]:
    """The mappings a node's merge keys (`<<`) copy in."""
    targets: list[Node] = []
    for key_node, value_node in node.value:
        if key_node.tag == _MERGE_TAG:
            targets.extend(value_node.value if isinstance(value_node, SequenceNode) else [value_node])
    return targets


def _expanded_size(roots: list[Node]) -> int | None:
    """Values the loader will build, with merge keys expanded; None if a merge refers back to itself.

    Iterative, in post-order, so a long chain of merges cannot exhaust the recursion limit."""
    sizes: dict[int, int] = {}
    entered: set[int] = set()
    total = 0
    stack: list[tuple[Node, bool]] = [(root, False) for root in roots]
    while stack:
        node, children_done = stack.pop()
        key = id(node)
        if children_done:
            size = 1
            if isinstance(node, MappingNode):
                size = sum(1 for k, _ in node.value if k.tag != _MERGE_TAG)
                for target in _merged(node):
                    if id(target) not in sizes:
                        return None  # merges a mapping that contains it
                    size += sizes[id(target)]
            elif isinstance(node, SequenceNode):
                size = len(node.value)
            sizes[key] = size
            total += size
            if total > MAX_YAML_NODES:
                return total
            continue
        if key in entered:
            continue
        entered.add(key)
        stack.append((node, True))
        if isinstance(node, MappingNode):
            children = [n for pair in node.value for n in pair]
        elif isinstance(node, SequenceNode):
            children = list(node.value)
        else:
            children = []
        stack.extend((child, False) for child in reversed(children) if id(child) not in entered)
    return total


def _watched_in_text(data: str | bytes, watch: Iterable[str]) -> list[str]:
    """Watched keys that appear as keys (`name:` or `"name":`) in text, matched as whole names."""
    text = data if isinstance(data, str) else data.decode("utf-8", "replace").replace("\x00", "")
    found = []
    for name in watch:
        if re.search(rf"(?<![\w.-])[\"']?{re.escape(name)}[\"']?\s*:", text):
            found.append(name)
    return sorted(found)


def _parse(data: str | bytes) -> YamlRead | YamlIssue:
    size = len(data.encode("utf-8") if isinstance(data, str) else data)
    if size > MAX_YAML_BYTES:
        return YamlIssue("too_large", "", f"{size:,} bytes (limit {MAX_YAML_BYTES:,})")
    try:
        if issue := _too_big(data):
            return issue
        loader = Loader(data)
        try:
            roots = []
            while loader.check_node():
                roots.append(loader.get_node())
            expanded = _expanded_size(roots)
            if expanded is None:
                return YamlIssue("unparseable", "", "a merge key refers to the mapping that contains it")
            if expanded > MAX_YAML_NODES:
                return _too_many()
            return YamlRead([loader.construct_document(root) for root in roots], loader.issues)
        finally:
            loader.dispose()
    except (yaml.YAMLError, RecursionError, ValueError) as error:
        first = str(error).strip().splitlines()[0] if str(error).strip() else type(error).__name__
        return YamlIssue("unparseable", "", f"not valid YAML ({first})")


def read_yaml(data: str | bytes, watch: Iterable[str] = (), keep: Iterable[str] = ()) -> YamlRead:
    """Read ``data`` safely and whole: every document, or past a bound every mapping's ``keep`` keys.

    Every issue is reported. YAML that does not parse is searched as text for the ``watch`` keys."""
    result = _parse(data)
    if isinstance(result, YamlRead):
        return result
    if result.kind != "unparseable":
        streamed = _stream(data, frozenset(keep))
        if isinstance(streamed, YamlRead):
            streamed.issues.insert(0, result)
            streamed.watched = _watched_in_text(data, watch)
            return streamed
        result = streamed
    return YamlRead([], [result], parsed=False, watched=_watched_in_text(data, watch))


# --- The stream: YAML past a bound, read event by event ------------------------------------------


class _SelfMerge(yaml.YAMLError):
    pass


@dataclass
class _Done:
    kind: str  # scalar | mapping | sequence
    where: str
    value: Any = None  # scalar: its value, if it was built; mapping: its kept keys, merges applied
    items: list | None = None  # sequence: its items, if it may be merged (anchored or a merge value)
    merge: bool = False  # a scalar `<<`


@dataclass
class _Open:
    """An anchor whose collection has not ended: an alias to it refers to one of its ancestors.

    Once the collection ends, ``done`` is set, so a sequence holding the alias can still be merged."""

    name: str
    kind: str
    where: str
    done: _Done | None = None


class _Map:
    __slots__ = ("key", "merges", "opened", "own", "path", "seen", "start", "where")

    def __init__(self, path: YamlPath, opened: _Open | None, start: Any) -> None:
        self.path, self.opened, self.start = path, opened, start
        self.where = f"line {start.line + 1}"
        self.own: dict = {}
        self.seen: set = set()
        self.merges: list[dict] = []
        self.key: Any = _NO_KEY


class _Seq:
    __slots__ = ("index", "items", "merge", "opened", "path", "where")

    def __init__(self, path: YamlPath, opened: _Open | None, start: Any, merge: bool) -> None:
        self.path, self.opened, self.merge = path, opened, merge
        self.where = f"line {start.line + 1}"
        self.index = 0
        self.items: list | None = [] if opened or merge else None


_NO_KEY = object()
_MERGE = object()
_COLLECTION_TAGS = {
    yaml.MappingStartEvent: "tag:yaml.org,2002:map",
    yaml.SequenceStartEvent: "tag:yaml.org,2002:seq",
}


def _stream(data: str | bytes, keep: frozenset[str]) -> YamlRead | YamlIssue:
    """Read every event of ``data``; for each mapping that holds a ``keep`` key, its path and kept keys.

    Memory is the open collections, one small summary per anchor and what is kept: never a node tree."""
    loader = Loader(data)
    try:
        return _read_events(loader, keep)
    except _SelfMerge:
        return YamlIssue("unparseable", "", "a merge key refers to the mapping that contains it")
    except (yaml.YAMLError, RecursionError, ValueError) as error:
        first = str(error).strip().splitlines()[0] if str(error).strip() else type(error).__name__
        return YamlIssue("unparseable", "", f"not valid YAML ({first})")
    finally:
        loader.dispose()


def _read_events(loader: Any, keep: frozenset[str]) -> YamlRead:
    known = {tag for tag in loader.yaml_constructors if tag is not None}
    mappings: list[tuple[YamlPath, dict]] = []
    anchors: dict[str, _Open | _Done] = {}
    stack: list[_Map | _Seq] = []
    root = YamlPath()

    def place() -> str:
        """Where the node starting now sits: root, key, value, merge or item."""
        if not stack:
            return "root"
        top = stack[-1]
        if isinstance(top, _Seq):
            return "merge" if top.merge else "item"
        if top.key is _NO_KEY:
            return "key"
        return "merge" if top.key is _MERGE else "value"

    def path(where_in: str) -> YamlPath:
        """The path of a collection starting now; a merged mapping's keys belong to the one merging it."""
        if where_in == "root":
            return root
        top = stack[-1]
        if where_in == "item":
            return top.path.child(top.index)  # type: ignore[union-attr]
        if where_in == "value":
            return top.path.child(top.key)  # type: ignore[union-attr]
        return top.path

    def finish(node: _Done | _Open, mark: Any) -> None:
        """Give a finished node to the collection it is in."""
        if not stack:
            return
        top = stack[-1]
        if isinstance(top, _Seq):
            if top.items is not None:
                top.items.append(node)
            top.index += 1
            return
        if top.key is _NO_KEY:
            if node.kind != "scalar":
                raise yaml.constructor.ConstructorError(
                    "while constructing a mapping", top.start, "found unhashable key", mark
                )
            node = cast(_Done, node)  # an _Open is a mapping or a sequence
            if node.merge:
                top.key = _MERGE
                return
            key = node.value  # a scalar's value: always hashable
            duplicate = key in top.seen
            top.seen.add(key)
            if duplicate:
                message = f"duplicate key {key!r}: loaders disagree on which value wins"
                loader.issues.append(YamlIssue("duplicate_key", node.where, message))
            top.key = key
            return
        if top.key is _MERGE:
            if isinstance(node, _Done) and node.kind == "sequence" and node.items is not None:
                merged = list(reversed(node.items))  # the first mapping of a merge list wins
            elif node.kind == "mapping":
                merged = [node]
            else:
                raise _not_mergeable(top, mark)
            for item in merged:
                if isinstance(item, _Open):
                    if item.done is None:  # still open: a mapping that contains this merge
                        raise _SelfMerge
                    item = item.done
                if item.kind != "mapping":
                    raise _not_mergeable(top, mark)
                top.merges.append(item.value)
        elif top.key in keep:
            top.own[top.key] = (
                node.value if isinstance(node, _Done) and node.kind == "scalar" else Collection(node.kind, node.where)
            )
        top.key = _NO_KEY

    while loader.check_event():
        event = loader.get_event()
        if isinstance(event, yaml.ScalarEvent):
            where_in = place()
            node = _scalar(loader, event, known, where_in, keep, stack)
            if event.anchor:
                anchors[event.anchor] = node
            finish(node, event.start_mark)
        elif isinstance(event, yaml.DocumentEndEvent):
            anchors.clear()
        elif isinstance(event, yaml.AliasEvent):
            target = anchors.get(event.anchor)
            if target is None:
                raise yaml.composer.ComposerError(
                    None, None, f"found undefined alias {event.anchor!r}", event.start_mark
                )
            if isinstance(target, _Open) and place() == "merge":
                raise _SelfMerge
            finish(target, event.start_mark)
        elif isinstance(event, (yaml.MappingStartEvent, yaml.SequenceStartEvent)):
            where_in = place()
            if event.tag not in (None, "!", _COLLECTION_TAGS[type(event)]) and event.tag not in known:
                loader.issues.append(_tag_issue(event.tag, f"line {event.start_mark.line + 1}"))
            if where_in == "key":  # only a mapping waits for a key
                top = stack[-1]
                start = top.start if isinstance(top, _Map) else None
                raise yaml.constructor.ConstructorError(
                    "while constructing a mapping", start, "found unhashable key", event.start_mark
                )
            kind = "mapping" if isinstance(event, yaml.MappingStartEvent) else "sequence"
            opened = None
            if event.anchor:
                opened = anchors[event.anchor] = _Open(event.anchor, kind, f"line {event.start_mark.line + 1}")
            if kind == "mapping":
                stack.append(_Map(path(where_in), opened, event.start_mark))
            else:
                stack.append(_Seq(path(where_in), opened, event.start_mark, merge=where_in == "merge"))
        elif isinstance(event, yaml.MappingEndEvent):
            frame = cast(_Map, stack.pop())  # the parser ends collections in order
            kept: dict = {}
            for merged in frame.merges:
                kept.update(merged)
            kept.update(frame.own)
            if kept:
                mappings.append((frame.path, kept))
            # Which merged value wins differs between PyYAML releases (6.0.4 keeps only the last `<<`
            # key and dedupes merged keys by node), so the mapping is also kept as it reads when each
            # mapping it merges wins: no value a loader may pick goes unjudged.
            readings = {frozenset(kept.items())}  # kept values are scalars or Collections: hashable
            for merged in frame.merges:
                reading = {**kept, **merged, **frame.own}
                if frozenset(reading.items()) not in readings:
                    readings.add(frozenset(reading.items()))
                    mappings.append((frame.path, reading))
            done = _Done("mapping", frame.where, kept)
            _ended(frame.opened, done, anchors)
            finish(done, event.start_mark)
        elif isinstance(event, yaml.SequenceEndEvent):
            seq = cast(_Seq, stack.pop())
            done = _Done("sequence", seq.where, items=seq.items)
            _ended(seq.opened, done, anchors)
            finish(done, event.start_mark)
    return YamlRead([], loader.issues, parsed=False, streamed=True, mappings=mappings)


def _ended(opened: _Open | None, done: _Done, anchors: dict[str, _Open | _Done]) -> None:
    """An anchored collection ended: later aliases get ``done``, and earlier ones inside it see it too."""
    if opened is not None:
        opened.done = done
        if anchors.get(opened.name) is opened:  # unless the name was given again inside it
            anchors[opened.name] = done


def _not_mergeable(top: _Map, mark: Any) -> yaml.YAMLError:
    return yaml.constructor.ConstructorError(
        "while constructing a mapping", top.start, "expected a mapping or list of mappings for merging", mark
    )


def _scalar(loader: Any, event: Any, known: set, where_in: str, keep: frozenset, stack: list) -> _Done:
    """A scalar event as the safe loader types it; its value is built only where it can matter."""
    tag = event.tag
    explicit = tag is not None and tag != "!"
    if tag == _MERGE_TAG or (not explicit and event.implicit[0] and event.value == "<<"):
        # PyYAML types a plain `<<` as a merge key wherever it is; anywhere but a key it is no standard tag.
        where = f"line {event.start_mark.line + 1}"
        if where_in != "key":
            loader.issues.append(_tag_issue(_MERGE_TAG, where))
        return _Done("scalar", where, event.value, merge=True)
    if explicit and tag not in known:
        loader.issues.append(_tag_issue(tag, f"line {event.start_mark.line + 1}"))
    if not (event.anchor or where_in == "key" or (where_in == "value" and stack[-1].key in keep)):
        return _UNBUILT
    where = f"line {event.start_mark.line + 1}"
    if not explicit:
        tag = loader.resolve(yaml.ScalarNode, event.value, event.implicit)
    if tag == _STR_TAG:
        return _Done("scalar", where, event.value)
    node = yaml.ScalarNode(tag, event.value, event.start_mark, event.end_mark, event.style)
    value = loader.construct_document(node) if tag in known else loader.construct_scalar(node)
    return _Done("scalar", where, value)


_UNBUILT = _Done("scalar", "")  # a scalar whose value no kept key or anchor needs


def walk(root: Any) -> Iterator[tuple[tuple, Any, Any]]:
    """(path to the container, key or index, value) for every entry, each container once.

    Aliases are shared references and may form cycles; a container already visited is not entered again.
    """
    seen: set[int] = set()
    stack: list[tuple[tuple, Any]] = [((), root)]
    while stack:
        path, node = stack.pop()
        if isinstance(node, dict):
            items: Iterable[tuple[Any, Any]] = node.items()
        elif isinstance(node, (list, tuple, set)):
            items = enumerate(node)
        else:
            continue
        if id(node) in seen:
            continue
        seen.add(id(node))
        for key, value in items:
            yield path, key, value
            if isinstance(value, (dict, list, tuple, set)) and id(value) not in seen:
                stack.append(((*path, key), value))


def path_text(path: Iterable[Any]) -> str:
    """`model.layers[3]._target_` for ("model", "layers", 3, "_target_"); keys with a dot are quoted.

    A path of more than _SHOWN parts is written as its first _HEAD and last _TAIL parts."""
    if isinstance(path, YamlPath):
        depth = path.depth
        head, tail = (path.head, path.tail(_TAIL)) if depth > _SHOWN else ((), tuple(path))
    else:
        parts = tuple(path)
        depth = len(parts)
        head, tail = (parts[:_HEAD], parts[-_TAIL:]) if depth > _SHOWN else ((), parts)
    if not head:
        return _parts_text(tail)
    return f"{_parts_text(head)} …{depth - len(head) - len(tail):,} levels… {_parts_text(tail)}"


def _parts_text(parts: Iterable[Any]) -> str:
    out = ""
    for part in parts:
        if isinstance(part, int) and not isinstance(part, bool):
            out += f"[{part}]"
        else:
            text = str(part)
            text = repr(text) if "." in text or not text else text
            out += f".{text}" if out else text
    return out

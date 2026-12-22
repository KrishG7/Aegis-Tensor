"""Read YAML from a model file without running it.

Configs inside model files (NeMo `model_config.yaml`, MLflow `MLmodel`) are YAML that a framework later
turns into objects. Aegis reads them with PyYAML's safe loader, the C loader when libyaml is present,
which builds only plain data: never a loader that builds Python objects. What a scan must not pass
silently is reported as an issue:

- every duplicate key (PyYAML keeps the last value, another loader may keep the first);
- Python tags (`!!python/object/apply:os.system`) and other unknown tags, whose plain value is read so
  the strings under the tag can still be checked;
- YAML that is not read whole: unparseable, larger than MAX_YAML_BYTES, nested deeper than
  MAX_YAML_DEPTH, or with more than MAX_YAML_NODES nodes once merge keys are expanded. Such YAML is
  searched as text for the keys the caller watches (`watched`), so a payload is never passed unread.

Hostile YAML is bounded before any value is built: an event pass checks depth and size, the composed
node graph is counted with merge keys expanded, and only then are values built. Aliases stay shared
references, and `walk` visits each container once, so an alias bomb costs no more than its text.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

import yaml
from yaml.nodes import MappingNode, Node, SequenceNode

# Real configs are kilobytes (NeMo's model_config.yaml is about 21 KB), a few levels deep and a few
# thousand nodes. Past these bounds the YAML is reported and searched as text, never parsed.
MAX_YAML_BYTES = 16 << 20
MAX_YAML_DEPTH = 128
MAX_YAML_NODES = 1_000_000

_MERGE_TAG = "tag:yaml.org,2002:merge"
_PYTHON_TAG = "tag:yaml.org,2002:python/"


@dataclass(frozen=True)
class YamlIssue:
    kind: str  # duplicate_key | python_tag | unknown_tag | unparseable | too_large | too_deep | too_many_nodes
    where: str  # "line 3", or "" for the whole text
    message: str


@dataclass
class YamlRead:
    documents: list[Any] = field(default_factory=list)
    issues: list[YamlIssue] = field(default_factory=list)
    parsed: bool = True  # False: not read, `documents` is empty and `watched` came from the text
    watched: list[str] = field(default_factory=list)  # watched keys found in text that was not parsed


def _line(node: Node) -> str:
    return f"line {node.start_mark.line + 1}"


def loader_on(base: type) -> type:
    """A safe loader on ``base`` (yaml.CSafeLoader or yaml.SafeLoader) that records issues."""

    class _Loader(base):
        def __init__(self, stream: str | bytes) -> None:
            super().__init__(stream)
            self.issues: list[YamlIssue] = []

        def construct_mapping(self, node: MappingNode, deep: bool = False) -> dict:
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
            return super().construct_mapping(node, deep=deep)

        def construct_tagged(self, node: Node) -> Any:
            python = node.tag.startswith(_PYTHON_TAG)
            name = node.tag.removeprefix("tag:yaml.org,2002:")
            message = (
                f"tag !!{name}: an unsafe loader would build a Python object from it"
                if python
                else f"tag {node.tag} is not standard YAML"
            )
            self.issues.append(YamlIssue("python_tag" if python else "unknown_tag", _line(node), message))
            if isinstance(node, MappingNode):
                return self.construct_mapping(node, deep=True)
            if isinstance(node, SequenceNode):
                return self.construct_sequence(node, deep=True)
            return self.construct_scalar(node)

    _Loader.add_constructor(None, _Loader.construct_tagged)
    return _Loader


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


def read_yaml(data: str | bytes, watch: Iterable[str] = ()) -> YamlRead:
    """Parse ``data`` safely: every document, every issue, or the watched keys found in its text."""
    result = _parse(data)
    if isinstance(result, YamlRead):
        return result
    return YamlRead([], [result], parsed=False, watched=_watched_in_text(data, watch))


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


def path_text(path: tuple) -> str:
    """`model.layers[3]._target_` for ("model", "layers", 3, "_target_"); keys with a dot are quoted."""
    out = ""
    for part in path:
        if isinstance(part, int) and not isinstance(part, bool):
            out += f"[{part}]"
        else:
            text = str(part)
            text = repr(text) if "." in text or not text else text
            out += f".{text}" if out else text
    return out

"""Reading YAML from model files without running it (K11).

`aegis.yamlread` parses with PyYAML's safe loader (the C loader when libyaml is present), never a
loader that builds Python objects. It reports what a scan must not pass silently: duplicate keys,
Python and other unknown tags, and YAML it could not read whole. Hostile YAML is bounded: size,
nesting depth and node count (merge keys expanded) are checked before any value is built, and
aliases are shared references, which the walk visits once. YAML that is not read is searched as
text for the keys a caller watches, so a payload is never passed unread.
"""

import re
import time
from collections import Counter
from pathlib import Path

import pytest
import yaml
from packaging.requirements import Requirement

import aegis.yamlread as yamlread
from aegis.yamlread import MAX_YAML_DEPTH, path_text, read_yaml, walk

ROOT = Path(__file__).resolve().parent.parent
WATCH = ("_target_", "target", "flavors")


def _entries(read) -> dict[str, object]:
    return {path_text((*path, key)): value for doc in read.documents for path, key, value in walk(doc)}


def _kinds(read) -> list[str]:
    return [issue.kind for issue in read.issues]


@pytest.fixture
def marker(tmp_path):
    path = tmp_path / "MARKER"
    yield path
    assert not path.exists(), "YAML ran code"


def test_a_config_is_read_and_every_value_is_walked_with_its_path():
    read = read_yaml(
        "model:\n  encoder:\n    _target_: nemo.collections.asr.modules.ConformerEncoder\n"
        "    n_layers: 17\n  optim:\n    betas: [0.9, 0.98]\n"
    )
    assert read.parsed and read.issues == []
    entries = _entries(read)
    assert entries["model.encoder._target_"] == "nemo.collections.asr.modules.ConformerEncoder"
    assert entries["model.encoder.n_layers"] == 17
    assert entries["model.optim.betas[1]"] == 0.98


def test_bytes_are_read_and_several_documents_are_kept():
    read = read_yaml(b"a: 1\n---\nb: 2\n")
    assert read.documents == [{"a": 1}, {"b": 2}]


def test_the_c_loader_is_used_when_libyaml_is_present():
    expected = yaml.CSafeLoader if getattr(yaml, "__with_libyaml__", False) else yaml.SafeLoader
    assert issubclass(yamlread.Loader, expected)
    assert issubclass(yamlread.Loader, yaml.SafeLoader) or issubclass(yamlread.Loader, yaml.CSafeLoader)


@pytest.mark.parametrize("kind", ["c", "pure"])
def test_both_loaders_give_the_same_result(monkeypatch, kind):
    if kind == "c" and not getattr(yaml, "__with_libyaml__", False):
        pytest.skip("libyaml not available")  # not a claim test: the pure loader is checked below
    monkeypatch.setattr(yamlread, "Loader", yamlread.loader_on(yaml.CSafeLoader if kind == "c" else yaml.SafeLoader))
    read = read_yaml("a: 1\na: 2\nb: !!python/name:os.system ''\n")
    assert _kinds(read) == ["duplicate_key", "python_tag"]


# --- What a scan must see -------------------------------------------------------------------------


def test_every_duplicate_key_is_reported_with_its_line():
    """PyYAML keeps the last value; another loader may keep the first, so a scan must see both."""
    read = read_yaml("_target_: torch.nn.Linear\nx: 1\n_target_: os.system\nx: 2\n")
    assert [(i.kind, i.where) for i in read.issues] == [("duplicate_key", "line 3"), ("duplicate_key", "line 4")]
    assert "'_target_'" in read.issues[0].message


def test_a_key_given_over_a_merge_is_not_a_duplicate():
    read = read_yaml("base: &b {lr: 0.1, wd: 0}\nrun:\n  <<: *b\n  lr: 0.2\n")
    assert read.issues == []
    assert read.documents[0]["run"] == {"lr": 0.2, "wd": 0}


def test_keys_merged_into_a_mapping_that_is_merged_again_are_not_duplicates():
    """When the root merges `b` before `b` is built, PyYAML writes `b`'s merged keys into its node; they
    are not `b`'s own keys, so `k` is no duplicate there (found by the stream's property test below)."""
    read = read_yaml("b: &b {k: 1, <<: {k: 2}}\n<<: *b\nk: 3\nk: 4\n")
    assert [(i.kind, i.where) for i in read.issues] == [("duplicate_key", "line 4")]
    assert read.documents[0] == {"b": {"k": 1}, "k": 4}


@pytest.mark.parametrize(
    ("text", "tag"),
    [
        ("run: !!python/object/apply:os.system ['touch {m}']\n", "python/object/apply:os.system"),
        ("run: !!python/name:os.system ''\n", "python/name:os.system"),
        ("run: !!python/object:subprocess.Popen {{args: ['touch', '{m}']}}\n", "python/object:subprocess.Popen"),
    ],
)
def test_python_tags_are_reported_and_their_values_still_read(marker, text, tag):
    """The safe loader refuses these tags; Aegis reads the plain value under the tag instead, so the
    strings inside it can still be checked, and builds no Python object."""
    read = read_yaml(text.format(m=marker))
    assert read.parsed
    assert [(i.kind, i.where) for i in read.issues] == [("python_tag", "line 1")]
    assert tag in read.issues[0].message
    assert "run" in read.documents[0]


def test_an_unknown_tag_is_reported_and_its_value_read():
    read = read_yaml("a: !custom {b: [1, 2]}\n")
    assert _kinds(read) == ["unknown_tag"]
    assert read.documents == [{"a": {"b": [1, 2]}}]


def test_keys_are_matched_exactly_in_text_that_does_not_parse():
    read = read_yaml("alsd_max_target_len: 2\ntarget_len: 3\nmy_flavors_x: 1\n: : bad\n", watch=WATCH)
    assert not read.parsed
    assert read.watched == []


@pytest.mark.parametrize(
    "text",
    [
        "a: [unclosed\n_target_: os.system\n",
        "{_target_: os.system, args: ['x']\n",
        "  - target: builtins.exec\n bad indent: [\n",
        '"flavors": {python_function: {loader_module: evil}}\n\t: x\n',
    ],
)
def test_yaml_that_does_not_parse_is_reported_and_watched_keys_are_found_as_text(text):
    read = read_yaml(text, watch=WATCH)
    assert not read.parsed and read.documents == []
    assert _kinds(read) == ["unparseable"]
    assert len(read.watched) == 1


def test_an_unhashable_key_makes_the_yaml_unparseable():
    read = read_yaml("? [a, b]\n: 1\n_target_: x\n", watch=WATCH)
    assert not read.parsed
    assert read.watched == ["_target_"]


# --- Hostile YAML is bounded and reported, never passed -----------------------------------------


def test_an_alias_bomb_is_read_without_expanding_it():
    """Each level refers to the one before nine times: 9**9 strings if expanded, a few nodes as read."""
    lines = ['a0: &a0 ["lol"]']
    lines += [f"a{i}: &a{i} [{', '.join([f'*a{i - 1}'] * 9)}]" for i in range(1, 10)]
    started = time.monotonic()
    read = read_yaml("\n".join(lines) + "\n")
    count = sum(1 for doc in read.documents for _ in walk(doc))
    assert read.parsed and read.issues == []
    assert count < 200
    assert time.monotonic() - started < 2


def test_a_merge_key_bomb_is_reported_before_any_value_is_built():
    """A merge copies the merged keys: each level merging the one before twice doubles the keys."""
    lines = ["m0: &m0 {k0: 0, k1: 1}"]
    lines += [f"m{i}: &m{i} {{<<: [*m{i - 1}, *m{i - 1}], x{i}: {i}}}" for i in range(1, 40)]
    lines.append("_target_: os.system")
    started = time.monotonic()
    read = read_yaml("\n".join(lines) + "\n", watch=WATCH)
    assert time.monotonic() - started < 2
    assert not read.parsed
    assert _kinds(read) == ["too_many_nodes"]
    assert read.watched == ["_target_"]


def test_a_long_merge_chain_is_counted_without_recursion():
    lines = ["m0: &m0 {k: 0}"] + [f"m{i}: &m{i} {{<<: *m{i - 1}, k{i}: {i}}}" for i in range(1, 3000)]
    read = read_yaml("\n".join(lines) + "\n")  # about 4.5 million keys once merged
    assert _kinds(read) == ["too_many_nodes"]


@pytest.mark.parametrize("style", ["flow", "block"])
def test_nesting_deeper_than_the_limit_is_reported_without_a_crash(style):
    depth = MAX_YAML_DEPTH + 1
    if style == "flow":
        text = "[" * depth + "]" * depth
    else:
        text = "".join(f"{' ' * i}k:\n" for i in range(depth)) + " " * depth + "_target_: os.system\n"
    read = read_yaml(text, watch=WATCH)
    assert not read.parsed
    assert _kinds(read) == ["too_deep"]
    if style == "block":
        assert read.watched == ["_target_"]


@pytest.mark.parametrize("opening", ["[", "{a: "])
def test_extreme_nesting_is_reported_without_a_crash(opening):
    """libyaml refuses flow nesting this deep itself; either way the YAML is reported, not read."""
    read = read_yaml(opening * 100_000)
    assert not read.parsed
    assert _kinds(read)[0] in ("too_deep", "unparseable")


def test_nesting_up_to_the_limit_is_read():
    text = "[" * (MAX_YAML_DEPTH - 1) + "1" + "]" * (MAX_YAML_DEPTH - 1)
    read = read_yaml(text)
    assert read.parsed and read.issues == []


def test_a_node_count_over_the_limit_is_reported(monkeypatch):
    monkeypatch.setattr(yamlread, "MAX_YAML_NODES", 50)
    read = read_yaml("items: [" + ", ".join(str(i) for i in range(100)) + "]\n_target_: os.system\n", watch=WATCH)
    assert _kinds(read) == ["too_many_nodes"]
    assert read.watched == ["_target_"]


def test_yaml_over_the_size_limit_is_not_parsed_but_searched(monkeypatch):
    monkeypatch.setattr(yamlread, "MAX_YAML_BYTES", 64)
    read = read_yaml("note: " + "x" * 100 + "\n_target_: os.system\n", watch=WATCH)
    assert not read.parsed
    assert _kinds(read) == ["too_large"]
    assert read.watched == ["_target_"]


def test_a_recursive_structure_is_walked_once():
    read = read_yaml("a: &a [1, *a]\n")
    assert read.parsed
    assert [value for _, _, value in walk(read.documents[0]) if not isinstance(value, list)] == [1]


def test_a_mapping_that_merges_itself_is_reported():
    read = read_yaml("a: &a {x: 1, <<: *a}\n_target_: os.system\n", watch=WATCH)
    assert not read.parsed
    assert read.watched == ["_target_"]


def test_paths_are_written_as_keys_and_indices():
    assert path_text(("model", "layers", 3, "_target_")) == "model.layers[3]._target_"
    assert path_text((1,)) == "[1]"
    assert path_text(("a.b", "c")) == "'a.b'.c"


def test_a_deep_path_is_written_as_its_first_and_last_parts():
    """Hostile YAML may nest a target hundreds of levels deep; its path is shortened, never dropped."""
    parts = ("model", *(f"k{i}" for i in range(1, 30)), 0, "_target_")
    expected = "model.k1.k2.k3 …22 levels… k26.k27.k28.k29[0]._target_"
    assert path_text(parts) == expected
    linked = yamlread.YamlPath()
    for part in parts:
        linked = linked.child(part)
    assert path_text(linked) == expected
    assert tuple(linked) == parts and len(linked) == len(parts) and linked == parts
    assert path_text(parts[:12]) == "model." + ".".join(f"k{i}" for i in range(1, 12))


# --- PyYAML is a runtime dependency ------------------------------------------------------------


def _runtime_requirements() -> dict[str, Requirement]:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    block = re.search(r"^dependencies = \[(.*?)^\]", text, re.M | re.S)
    assert block is not None
    lines = re.findall(r'^\s*"([^"]+)"', block.group(1), re.M)
    return {Requirement(line).name.lower(): Requirement(line) for line in lines}


def test_pyyaml_is_a_runtime_dependency():
    """Approved in K11: an optional extra would leave most users with a weaker NeMo and MLflow check."""
    requirement = _runtime_requirements()["pyyaml"]
    assert requirement.specifier.contains("6.0")
    assert not requirement.specifier.contains("5.4")


def test_the_lint_job_installs_every_runtime_dependency():
    """mypy resolves the runtime imports, so the lint job installs them by hand."""
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    lint_install = next(line for line in ci.splitlines() if "pip install ruff==" in line)
    for name in _runtime_requirements():
        assert f'"{name}' in lint_install.lower(), name


# --- YAML past the in-memory bounds is read whole as a stream (F1) -------------------------------
#
# The bounds above decide how YAML is read, not whether it is: past one of them no tree of nodes or
# values is built, and the event stream is read to its end instead. The stream keeps, for each
# mapping, only the keys the caller asks for (`keep`), with merge keys applied as PyYAML applies them,
# so memory stays near the size of the text whatever its depth, node count or merges.

KEEP = ("_target_", "target", "cls", "params")
CONFIG = "model:\n  encoder:\n    _target_: os.system\n    n: 1\n  items: [1, 2, 3]\n"


def _found(read) -> list[tuple[str, object]]:
    return sorted((path_text((*path, key)), value) for path, mapping in read.mappings for key, value in mapping.items())


@pytest.mark.parametrize(
    ("bound", "value", "kind"),
    [("MAX_YAML_BYTES", 16, "too_large"), ("MAX_YAML_DEPTH", 1, "too_deep"), ("MAX_YAML_NODES", 3, "too_many_nodes")],
)
def test_yaml_past_a_bound_is_read_whole_as_a_stream(monkeypatch, bound, value, kind):
    monkeypatch.setattr(yamlread, bound, value)
    read = read_yaml(CONFIG, watch=WATCH, keep=KEEP)
    assert not read.parsed and read.streamed
    assert read.documents == []
    assert _kinds(read) == [kind]
    assert read.mappings == [(("model", "encoder"), {"_target_": "os.system"})]


def test_yaml_within_the_bounds_is_not_streamed():
    read = read_yaml(CONFIG, watch=WATCH, keep=KEEP)
    assert read.parsed and not read.streamed and read.mappings == []


def test_yaml_larger_than_the_size_bound_is_read_to_its_last_line():
    """Padding a config past 16 MiB used to leave its targets unjudged; the last line is read too."""
    filler = "".join(f"  key_{i}: value number {i}\n" for i in range(700_000))
    text = "model:\n" + filler + "  head:\n    _target_: os.system\n"
    assert len(text) > yamlread.MAX_YAML_BYTES
    started = time.monotonic()
    read = read_yaml(text, watch=WATCH, keep=KEEP)
    assert time.monotonic() - started < 60
    assert read.streamed and _kinds(read) == ["too_large"]
    assert read.mappings == [(("model", "head"), {"_target_": "os.system"})]


def test_nesting_far_deeper_than_the_depth_bound_is_read_without_recursion():
    """900 levels: past the bound and past Python's recursion limit, within libyaml's own 1000."""
    depth = 900
    read = read_yaml("- " * depth + "_target_: os.system\n", watch=WATCH, keep=KEEP)
    assert read.streamed and _kinds(read) == ["too_deep"]
    assert read.mappings == [((0,) * depth, {"_target_": "os.system"})]


def test_a_merge_key_bomb_is_read_as_a_stream_without_expanding_it():
    """Each level merges the one before twice: 2**40 keys if expanded, about 40 small mappings as read."""
    lines = ["m0: &m0 {_target_: os.system, k1: 1}"]
    lines += [f"m{i}: &m{i} {{<<: [*m{i - 1}, *m{i - 1}], x{i}: {i}}}" for i in range(1, 40)]
    started = time.monotonic()
    read = read_yaml("\n".join(lines) + "\n", watch=WATCH, keep=KEEP)
    assert time.monotonic() - started < 2
    assert read.streamed and _kinds(read) == ["too_many_nodes"]
    assert [mapping for _, mapping in read.mappings] == [{"_target_": "os.system"}] * 40
    assert read.mappings[-1][0] == ("m39",)


def test_a_long_merge_chain_is_read_as_a_stream():
    lines = ["m0: &m0 {k: 0, params: {}}"] + [f"m{i}: &m{i} {{<<: *m{i - 1}, k{i}: {i}}}" for i in range(1, 3000)]
    lines.append("run: {<<: *m2999, cls: os.system}")
    read = read_yaml("\n".join(lines) + "\n", keep=KEEP)
    assert read.streamed
    assert read.mappings[-1] == (("run",), {"params": yamlread.Collection("mapping", "line 1"), "cls": "os.system"})


# --- The stream keeps PyYAML's meaning ------------------------------------------------------------


def _stream(text: str, monkeypatch, keep=KEEP):
    monkeypatch.setattr(yamlread, "MAX_YAML_NODES", 0)
    return read_yaml(text, watch=WATCH, keep=keep)


def test_merged_keys_are_kept_and_a_key_of_the_mapping_itself_wins(monkeypatch):
    text = (
        "a: &a {_target_: os.system, params: 1}\n"
        "b: &b {_target_: builtins.exec, cls: x}\n"
        "own: {<<: [*a, *b], _target_: torch.nn.Linear}\n"
        "first: {<<: [*a, *b]}\n"
        "inline: {<<: {cls: os.popen}, params: 2}\n"
    )
    read = _stream(text, monkeypatch)
    assert read.streamed and read.issues[1:] == []
    readings = {}
    for path, mapping in read.mappings:
        readings.setdefault(tuple(path), []).append(mapping)
    assert readings[("own",)] == [{"_target_": "torch.nn.Linear", "params": 1, "cls": "x"}]
    assert readings[("first",)][0] == {"_target_": "os.system", "params": 1, "cls": "x"}
    assert readings[("inline",)] == [{"cls": "os.popen"}, {"cls": "os.popen", "params": 2}]


def test_a_value_another_pyyaml_release_would_merge_is_read_too(monkeypatch):
    """PyYAML before 6.0.4 lets the first mapping of a merge list win; 6.0.4 and later dedupe merged
    keys by node, so a mapping that already merged one of the others can win instead. Each reading of
    the merging mapping is kept, so whichever the loader picks is judged."""
    text = "a: &a {_target_: torch.nn.Linear}\nb: &b {<<: *a, _target_: os.system}\nm: {<<: [*a, *b]}\n"
    read = _stream(text, monkeypatch)
    assert [(tuple(p), m) for p, m in read.mappings if tuple(p) == ("m",)] == [
        (("m",), {"_target_": "torch.nn.Linear"}),
        (("m",), {"_target_": "os.system"}),
    ]
    monkeypatch.setattr(yamlread, "MAX_YAML_NODES", 1_000_000)
    assert read_yaml(text).documents[0]["m"]["_target_"] in ("torch.nn.Linear", "os.system")


def test_an_alias_gives_the_value_it_names(monkeypatch):
    text = "name: &n os.system\nlist: &l [1, 2]\nm: {_target_: *n}\nk: {_target_: *l}\n"
    mappings = dict(_stream(text, monkeypatch).mappings)
    assert mappings[("m",)] == {"_target_": "os.system"}
    assert mappings[("k",)] == {"_target_": yamlread.Collection("sequence", "line 2")}
    assert not isinstance(mappings[("k",)]["_target_"], str)


def test_scalars_are_typed_as_the_safe_loader_types_them(monkeypatch):
    text = "a: {_target_: 5}\nb: {_target_: '5'}\nc: {_target_: !!str 5}\nd: {_target_: null}\n"
    mappings = dict(_stream(text, monkeypatch).mappings)
    assert [mappings[(k,)]["_target_"] for k in "abcd"] == [5, "5", "5", None]


def test_duplicate_keys_and_tags_are_reported_in_a_stream(marker, monkeypatch):
    text = (
        "_target_: torch.nn.Linear\nx: 1\n_target_: os.system\nx: 2\n"
        f"run: !!python/object/apply:os.system ['touch {marker}']\n"
        "name: !!python/name:os.system ''\nother: !custom {b: 1}\n"
    )
    read = _stream(text, monkeypatch)
    assert read.streamed
    assert [(i.kind, i.where) for i in read.issues[1:]] == [
        ("duplicate_key", "line 3"),
        ("duplicate_key", "line 4"),
        ("python_tag", "line 5"),
        ("python_tag", "line 6"),
        ("unknown_tag", "line 7"),
    ]
    assert "python/object/apply:os.system" in read.issues[3].message
    assert read.mappings == [((), {"_target_": "os.system"})]


def test_several_documents_are_streamed_with_their_own_anchors(monkeypatch):
    text = "a: &x os.system\n_target_: *x\n---\nx: &x torch.nn.Linear\n_target_: *x\n"
    read = _stream(text, monkeypatch)
    assert read.mappings == [((), {"_target_": "os.system"}), ((), {"_target_": "torch.nn.Linear"})]


@pytest.mark.parametrize(
    ("text", "why"),
    [
        ("a: &a {x: 1, <<: *a}\n_target_: os.system\n", "refers to the mapping that contains it"),
        ("a: &a {x: 1, b: {<<: *a}}\n_target_: os.system\n", "refers to the mapping that contains it"),
        ("? [a, b]\n: 1\n_target_: x\n", "not valid YAML"),
        ("l: &l [1]\n*l : 1\n_target_: x\n", "not valid YAML"),
        ("a: &a {x: 1}\nb: {<<: [*a, 1]}\n_target_: x\n", "not valid YAML"),
        ("a: &a {x: 1, b: {<<: [*a]}}\n_target_: x\n", "refers to the mapping that contains it"),
        ("m: &m {s: &s [*m], t: {<<: *s}}\n_target_: x\n", "refers to the mapping that contains it"),
        ("a: {<<: 1}\n_target_: x\n", "not valid YAML"),
        ("a: [unclosed\n_target_: os.system\n", "not valid YAML"),
        ("_target_: *missing\n", "not valid YAML"),
    ],
)
def test_yaml_a_stream_cannot_read_is_reported_and_searched_as_text(monkeypatch, text, why):
    read = _stream(text, monkeypatch)
    assert not read.parsed and not read.streamed
    assert _kinds(read) == ["unparseable"]
    assert why in read.issues[0].message
    assert read.watched == ["_target_"]


def test_an_alias_to_a_mapping_still_open_is_merged_once_the_mapping_ends(monkeypatch):
    """`s` holds an alias to `m` before `m` ends; merging `s` later merges the whole of `m`."""
    text = "m: &m {s: &s [*m], k: 1, _target_: os.system}\nn: {<<: *s}\n"
    read = _stream(text, monkeypatch)
    assert read.streamed
    assert dict(read.mappings)[("n",)] == {"_target_": "os.system"}


def test_a_recursive_structure_is_streamed_and_its_values_are_typed(monkeypatch):
    read = _stream("a: &a {_target_: *a, params: [1, *a]}\n", monkeypatch)
    assert read.mappings == [
        (
            ("a",),
            {"_target_": yamlread.Collection("mapping", "line 1"), "params": yamlread.Collection("sequence", "line 1")},
        )
    ]
    assert repr(read.mappings[0][1]["_target_"]) == "<mapping at line 1>"
    assert repr(read.mappings[0][0]) == "YamlPath('a',)"
    assert read.mappings[0][0] != "a"


def test_a_merge_scalar_that_is_not_a_key_is_an_unknown_tag_in_a_stream(monkeypatch):
    """PyYAML types a plain `<<` as a merge key wherever it is; as a value it is no standard tag."""
    read = _stream("x: <<\n_target_: !!merge <<\na: &m <<\nb: {*m : {_target_: os.system}}\n", monkeypatch)
    assert [(i.kind, i.where) for i in read.issues[1:]] == [("unknown_tag", f"line {n}") for n in (1, 2, 3)]
    # The merged mapping is read at `b` on its own and as `b`'s merged keys.
    assert read.mappings == [(("b",), {"_target_": "os.system"})] * 2 + [((), {"_target_": "<<"})]


def test_both_loaders_stream_the_same_result(monkeypatch):
    if not getattr(yaml, "__with_libyaml__", False):
        pytest.skip("libyaml not available")  # not a claim test: the pure loader runs everywhere
    results = []
    for base in (yaml.CSafeLoader, yaml.SafeLoader):
        monkeypatch.setattr(yamlread, "Loader", yamlread.loader_on(base))
        read = _stream("a: &a {_target_: os.system}\nb: {<<: *a, params: 1}\nc: !!python/name:x ''\n", monkeypatch)
        results.append((read.mappings, read.issues))
    assert results[0] == results[1]


# --- Property: on YAML within the bounds the stream finds what the full parse finds -------------


def _random_yaml(rng) -> str:
    """A config of nested mappings and lists with anchors, aliases, merges, tags and duplicate keys."""
    anchors: list[tuple[str, str]] = []  # (name, kind)
    keys = ["_target_", "target", "cls", "params", "name", "lr", "1", "x", "<<"]
    scalars = [
        "os.system",
        "torch.nn.Linear",
        "5",
        "'5'",
        "null",
        "${a.b}",
        "!!str 7",
        "!!python/name:os.system ''",
        "<<",
    ]

    def node(depth: int) -> str:
        roll = rng.random()
        if anchors and roll < 0.12:
            return f"*{rng.choice(anchors)[0]}"
        if depth > 3 or roll < 0.45:
            text = rng.choice(scalars)
            kind = "scalar"
        elif roll < 0.6:
            text = "[" + ", ".join(node(depth + 1) for _ in range(rng.randint(0, 3))) + "]"
            kind = "sequence"
        else:
            text = "{" + ", ".join(entry(depth + 1) for _ in range(rng.randint(0, 4))) + "}"
            kind = "mapping"
        if rng.random() < 0.2 and not text.startswith("!!"):
            name = f"a{len(anchors)}"
            anchors.append((name, kind))
            return f"&{name} {text}"
        return text

    def entry(depth: int) -> str:
        key = rng.choice(keys)
        if key == "<<":
            mappings = [name for name, kind in anchors if kind == "mapping"]
            if not mappings:
                key = "x"
            else:
                if rng.random() < 0.5:
                    return f"<<: *{rng.choice(mappings)}"
                return "<<: [*" + ", *".join(rng.sample(mappings, min(2, len(mappings)))) + "]"
        return f"{key}: {node(depth)}"

    return "\n".join(entry(0) for _ in range(rng.randint(1, 6))) + "\n"


def _normalised(pairs) -> list[tuple[str, str]]:
    """(key, value) of each kept entry; a mapping or sequence value by its kind only."""

    def kind(value):
        if isinstance(value, dict) or (isinstance(value, yamlread.Collection) and value.kind == "mapping"):
            return "<mapping>"
        if isinstance(value, list) or (isinstance(value, yamlread.Collection) and value.kind == "sequence"):
            return "<sequence>"
        return repr(value)

    return sorted((key, kind(value)) for mapping in pairs for key, value in mapping.items())


def test_the_stream_finds_the_keys_the_full_parse_finds(monkeypatch):
    import random

    rng = random.Random(20261222)  # noqa: S311 (a fixed seed, not cryptography)
    compared = exact = 0
    for _ in range(3000):
        text = _random_yaml(rng)
        whole = read_yaml(text, watch=WATCH)
        if not whole.parsed:
            continue  # a merge of a mapping into itself: both readers refuse it (tested above)
        unique = {id(m): m for doc in whole.documents for m in [doc, *(v for _, _, v in walk(doc))]}
        tree = [{k: v for k, v in m.items() if k in KEEP} for m in unique.values() if isinstance(m, dict)]
        with monkeypatch.context() as patch:
            streamed = _stream(text, patch)
        assert streamed.streamed, text
        assert sorted(whole.issues, key=repr) == sorted(streamed.issues[1:], key=repr), text
        built, read = _normalised(m for m in tree if m), _normalised(m for _, m in streamed.mappings)
        assert set(built) <= set(read), text  # every value the built config holds is read
        if "<<" not in text and not any(issue.kind == "duplicate_key" for issue in whole.issues):
            assert Counter(built) == Counter(read), text  # and nothing else, when no merge or duplicate
            exact += 1
        compared += 1
    # A mapping that loses a duplicate-key race is dropped from the built values but still read by the
    # stream (another loader may keep the first value); a merge is read as each merged mapping winning.
    assert compared > 1500 and exact > 500, (compared, exact)  # 1,773 and 631 with this seed

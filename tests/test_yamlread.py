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

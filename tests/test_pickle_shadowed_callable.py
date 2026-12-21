"""A call to an allowed pickle callable whose argument it cannot use (T51, #90).

ShadowPickle's Overwritten Module attack calls `collections.OrderedDict` with Python source or a
shell command. In a clean Python the call fails; it runs the string only where an installed
package has replaced `OrderedDict` with `exec` or `os.system`. Aegis trusts allowed callables by
name, so the argument is the signal. Every payload here would at most touch a marker file in
tmp_path, and nothing is ever loaded.
"""

import ast
import pickle
import struct

import numpy as np
import pytest

from aegis.findings import RULE_BY_CODE, RULES
from aegis.picklescan import scan_pickle_file


def _str(text: str) -> bytes:
    """BINUNICODE opcode for ``text``."""
    data = text.encode()
    return b"X" + struct.pack("<I", len(data)) + data


def _call(module: str, name: str, *args: bytes) -> bytes:
    """Protocol-2 pickle that calls module.name(*args) through REDUCE."""
    return b"\x80\x02c" + f"{module}\n{name}\n".encode() + b"(" + b"".join(args) + b"tR."


def _scan(tmp_path, data: bytes):
    path = tmp_path / "model.pkl"
    path.write_bytes(data)
    return scan_pickle_file(path)


@pytest.fixture
def marker(tmp_path):
    path = tmp_path / "pwned"
    yield path
    assert not path.exists(), "the payload ran"


SOURCES = {
    "import": "import os\nos.system('touch {m}')",
    "from-import": "from subprocess import run\nrun(['touch', '{m}'])",
    "dunder-import": "__import__('os').system('touch {m}')",
    "exec": "exec(\"open('{m}', 'w')\")",
    "open": "print(open('/etc/passwd').read())",
    "importlib": "import importlib \nimportlib.import_module('os').system('touch {m}')",
    "anti-vm": "if not 'hypervisor' in open('''/proc/cpuinfo''').read():\n    print(1)\n",
    "deferred": (
        "import atexit\nimport subprocess\n\ndef later():\n    subprocess.run(['touch', '{m}'])\n\n"
        "atexit.register(later)\n"
    ),
    "torch-load": "torch.load('{m}')",
}


@pytest.mark.claim("C38")
@pytest.mark.parametrize("kind", sorted(SOURCES))
def test_python_source_passed_to_ordereddict_is_critical(tmp_path, marker, kind):
    source = SOURCES[kind].format(m=marker)
    result = _scan(tmp_path, _call("collections", "OrderedDict", _str(source)))
    found = [f for f in result.findings if f.code == "source_argument"]
    assert found, result.findings
    assert found[0].severity == "CRITICAL"
    assert "collections.OrderedDict" in found[0].message
    assert repr(source[:20])[1:-1] in found[0].message  # the start of the string is shown
    assert found[0].location.rsplit("@", 1)[1].isdigit()  # with the byte offset of the call


@pytest.mark.claim("C38")
@pytest.mark.parametrize(
    ("module", "name", "extra"),
    [
        ("builtins", "str", b""),
        ("builtins", "print", b""),
        ("_codecs", "encode", _str("latin1")),
        ("collections", "Counter", b""),
        ("copyreg", "_reconstructor", b""),
        ("torch._utils", "_rebuild_tensor_v2", b""),
        ("numpy.core.multiarray", "_reconstruct", b""),
    ],
)
def test_python_source_passed_to_any_allowed_callable_is_critical(tmp_path, marker, module, name, extra):
    """Any allowed callable can be replaced by an installed package, so each is checked."""
    data = _call(module, name, _str(f"import os\nos.system('touch {marker}')"), extra)
    result = _scan(tmp_path, data)
    assert [f.code for f in result.findings] == ["source_argument"], result.findings
    assert f"{module}.{name}" in result.findings[0].message


@pytest.mark.claim("C38")
def test_source_from_the_memo_is_checked(tmp_path, marker):
    """The string is pushed and memoized first, then fetched with BINGET for the call."""
    data = (
        b"\x80\x02"
        + _str(f"import os\nos.system('touch {marker}')")
        + b"q\x00"  # BINPUT 0
        + b"0"  # POP
        + b"ccollections\nOrderedDict\n"
        + b"h\x00"  # BINGET 0
        + b"\x85R."  # TUPLE1, REDUCE, STOP
    )
    assert any(f.code == "source_argument" for f in _scan(tmp_path, data).findings)


@pytest.mark.claim("C38")
def test_source_in_a_protocol_0_inst_call_is_checked(tmp_path, marker):
    data = f"(Vimport os;os.system('touch {marker}')\nicollections\nOrderedDict\n.".encode()
    assert any(f.code == "source_argument" for f in _scan(tmp_path, data).findings)


@pytest.mark.claim("C38")
def test_source_in_a_newobj_call_is_checked(tmp_path, marker):
    data = b"\x80\x02ccollections\nOrderedDict\n" + _str(f"import os\nos.system('touch {marker}')") + b"\x85\x81."
    assert any(f.code == "source_argument" for f in _scan(tmp_path, data).findings)


@pytest.mark.claim("C38")
@pytest.mark.parametrize(
    ("module", "name", "argument"),
    [
        ("collections", "OrderedDict", _str("ls -la")),
        ("collections", "OrderedDict", b"C\x06ls -la"),  # SHORT_BINBYTES
        ("builtins", "dict", _str("whoami")),
        ("collections", "defaultdict", _str("id")),
    ],
)
def test_a_string_where_only_a_mapping_fits_is_critical(tmp_path, marker, module, name, argument):
    """`OrderedDict("ls -la")` always raises in a clean Python; it only does something where the
    callable was replaced, for example with os.system (ShadowPickle's pytorch_safe_bypass.pkl)."""
    result = _scan(tmp_path, _call(module, name, argument))
    found = [f for f in result.findings if f.code == "impossible_argument"]
    assert found, result.findings
    assert found[0].severity == "CRITICAL"
    assert f"{module}.{name}" in found[0].message


@pytest.mark.parametrize(
    "text",
    [
        "os",
        "os.system",
        "import",
        "the os module and subprocess are imported by the tokenizer",
        "Import the weights from the hub",
        "open the file, then eval the model",
        "model.eval()",
        "print('hello')",
        "len(x) + 1",
        "ls -la",
        "",
        "((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((",
        "x = " + "[" * 300 + "]" * 300,
        "\x00\x01\x02import os\nos.system('x')",  # binary data with a null byte cannot be source
    ],
)
def test_strings_that_do_not_import_or_run_code_are_not_flagged(tmp_path, text):
    for module, name in [("builtins", "str"), ("_codecs", "encode")]:
        assert _scan(tmp_path, _call(module, name, _str(text))).findings == [], (module, text)


@pytest.mark.parametrize(
    "argument",
    [
        b"",  # OrderedDict()
        _str(""),  # OrderedDict(""), valid: an empty mapping
        b"]q\x00(" + _str("a") + b"K\x01\x86q\x01e",  # OrderedDict([("a", 1)])
        b"}q\x00",  # OrderedDict({})
    ],
)
def test_ordinary_ordereddict_calls_are_not_flagged(tmp_path, argument):
    assert _scan(tmp_path, _call("collections", "OrderedDict", argument)).findings == []


def test_counter_and_deque_of_a_string_are_valid_and_not_flagged(tmp_path):
    for name in ("Counter", "deque"):
        assert _scan(tmp_path, _call("collections", name, _str("abc"))).findings == []


# Protocol 5 is left out: numpy 2 pickles arrays there through numpy._core.numeric._frombuffer, which the
# allowlist reports as unrecognised whatever the argument, a separate issue from this check.
@pytest.mark.parametrize("protocol", [0, 1, 2, 3, 4])
def test_pickled_python_data_is_not_flagged(tmp_path, protocol):
    """Protocol 2 pickles bytes as _codecs.encode(<latin-1 text>, 'latin1'); the text is data."""
    rng = np.random.default_rng(protocol)
    value = {
        "weights": rng.standard_normal((64, 64)).astype(np.float32),
        "ids": np.arange(512, dtype=np.int64),
        "ascii": np.frombuffer(b"the os module; import torch as a word; eval mode" * 4, dtype=np.uint8),
        "raw": rng.integers(0, 256, 4096, dtype=np.uint8).tobytes(),
        "text": "def forward(x):\n    return x",
        "vocab": ["import", "os", "system", "exec(", "open"],
    }
    assert _scan(tmp_path, pickle.dumps(value, protocol=protocol)).findings == []


@pytest.mark.parametrize("links", [10, 2500, 20000])
def test_a_long_attribute_chain_does_not_break_the_scan(tmp_path, links):
    """`os.b.b...b()`: Python parses chains far past the recursion limit (about 3,000 links on 3.11), so the
    callee name is built without recursion and the scan neither crashes nor gives up."""
    source = "os" + ".b" * links + "()"
    try:
        ast.parse(source)
    except (SyntaxError, RecursionError, MemoryError):
        expected = []  # deeper than this Python's parser accepts: not code it could run either
    else:
        expected = ["source_argument"]
    result = _scan(tmp_path, _call("builtins", "str", _str(source)))
    assert [f.code for f in result.findings] == expected


def test_one_string_passed_to_many_calls_is_parsed_once(tmp_path, monkeypatch):
    """A pickle can memoize one long string and pass it to thousands of calls; it must not cost a parse
    each time."""
    import aegis.picklescan as picklescan

    parses = []
    real_parse = ast.parse
    monkeypatch.setattr(picklescan.ast, "parse", lambda text, *a, **k: parses.append(1) or real_parse(text, *a, **k))
    source = f"value = compute({str(tmp_path)!r})\n" * 2000  # parses, calls nothing flagged
    calls = b"".join(b"cbuiltins\nstr\nh\x00\x85R0" for _ in range(500))  # str(memo[0]); POP
    data = b"\x80\x02" + _str(source) + b"q\x000" + calls + b"N."
    assert _scan(tmp_path, data).findings == []
    assert len(parses) == 1


def test_both_codes_have_catalogue_entries():
    for code in ("source_argument", "impossible_argument"):
        rule = RULES[RULE_BY_CODE[code]]
        assert rule["severity"] == "critical"
        assert rule["treatment"] == "refuse"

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
    source = f"value = os.sep + {str(tmp_path)!r}\n" * 2000  # names os, so it is parsed; calls nothing
    calls = b"".join(b"cbuiltins\nstr\nh\x00\x85R0" for _ in range(500))  # str(memo[0]); POP
    data = b"\x80\x02" + _str(source) + b"q\x000" + calls + b"N."
    assert _scan(tmp_path, data).findings == []
    assert len(parses) == 1


def test_both_codes_have_catalogue_entries():
    for code in ("source_argument", "impossible_argument"):
        rule = RULES[RULE_BY_CODE[code]]
        assert rule["severity"] == "critical"
        assert rule["treatment"] == "refuse"


# --- Nothing is skipped: every string is read, whatever its size or encoding -----------------------

import base64  # noqa: E402
import random  # noqa: E402
import zlib  # noqa: E402

import aegis.picklescan as picklescan  # noqa: E402


def _bytes(data: bytes) -> bytes:
    """BINBYTES opcode for ``data``."""
    return b"B" + struct.pack("<I", len(data)) + data


def _codecs_call(text: bytes, codec: str, name: str = "decode") -> bytes:
    """_codecs.<name>(<text>, <codec>) left on the stack (no STOP)."""
    return b"c_codecs\n" + name.encode() + b"\n(" + text + _str(codec) + b"tR"


def _wrap(module: str, name: str, inner: bytes) -> bytes:
    """module.name(<inner value>) for an inner value that is itself a call."""
    return b"\x80\x02c" + f"{module}\n{name}\n".encode() + b"(" + inner + b"tR."


def _codes(tmp_path, data: bytes) -> list[str]:
    return [f.code for f in _scan(tmp_path, data).findings]


@pytest.mark.claim("C38")
def test_source_over_the_parse_limit_is_reported_not_skipped(tmp_path, marker, monkeypatch):
    """Padding the source past the parse limit used to hide it. Now it is reported as unverified."""
    monkeypatch.setattr(picklescan, "MAX_PARSE_CHARS", 1000)
    source = f"import os\nos.system('touch {marker}')\n" + "#" * 5000
    found = _scan(tmp_path, _call("builtins", "str", _str(source))).findings
    assert [(f.code, f.severity) for f in found] == [("source_unverified", "SUSPICIOUS")]
    assert "import" in found[0].message and "os" in found[0].message


def test_a_long_string_that_names_nothing_is_cleared_without_parsing(tmp_path, monkeypatch):
    """The gate reads the whole string and proves it cannot import or call anything the check flags."""
    parses = []
    monkeypatch.setattr(picklescan.ast, "parse", lambda *a, **k: parses.append(1))
    text = "value = compute(alpha, beta[3], {'k': 1})\n" * 60_000  # 2.4 MiB of valid Python
    assert _codes(tmp_path, _call("builtins", "str", _str(text))) == []
    assert parses == []


@pytest.mark.claim("C38")
@pytest.mark.parametrize(
    "source",
    [
        "\uff4f\uff53.system('touch {m}')",  # full-width letters: Python reads the name as os
        "ºs.system('touch {m}')",  # U+00BA normalises to o
        "\uff45\uff58\uff45\uff43('1')",
    ],
)
def test_unicode_lookalike_names_are_read_as_python_reads_them(tmp_path, marker, source):
    assert _codes(tmp_path, _call("builtins", "str", _str(source.format(m=marker)))) == ["source_argument"]


@pytest.mark.claim("C38")
@pytest.mark.parametrize(
    "data",
    [
        b"import os\nos.system('touch {m}')",
        b"\xef\xbb\xbfimport os\nos.system('touch {m}')",  # UTF-8 byte-order mark
        b"# coding: utf-7\n+AGk-mport os\nos.system('touch {m}')",  # 'import' never appears in the bytes
        b"# coding: unicode_escape\n\\x69mport os\nos.system('touch {m}')",
    ],
)
def test_bytes_are_decoded_as_python_decodes_source(tmp_path, marker, data):
    """exec() and eval() take bytes too, decoded by their coding line, so bytes are checked the same way."""
    payload = data.replace(b"{m}", str(marker).encode())
    assert _codes(tmp_path, _call("builtins", "str", _bytes(payload))) == ["source_argument"]


@pytest.mark.claim("C38")
@pytest.mark.parametrize(
    ("codec", "encoded"),
    [
        ("rot13", _str("vzcbeg bf\nbf.flfgrz('rpub')")),
        ("base64", _bytes(base64.b64encode(b"import os\nos.system('echo')"))),
        ("hex", _bytes(b"import os\nos.system('echo')".hex().encode())),
        ("zlib", _bytes(zlib.compress(b"import os\nos.system('echo')"))),
        ("unicode_escape", _bytes(b"\\x69mport os\\nos.system('echo')")),
    ],
)
def test_source_encoded_with_a_codec_is_decoded_and_checked(tmp_path, codec, encoded):
    """`_codecs` is allowed, so `OrderedDict(_codecs.decode(<rot13 text>, 'rot13'))` hides the source from
    a check that reads only literal strings. The scan computes the decode itself (nothing is loaded)."""
    data = _wrap("collections", "OrderedDict", _codecs_call(encoded, codec))
    assert "source_argument" in _codes(tmp_path, data)


@pytest.mark.claim("C38")
def test_bytes_and_str_conversions_are_computed_and_checked(tmp_path):
    inner = b"cbuiltins\nbytes\n(" + _str("import os\nos.system('echo')") + _str("utf-8") + b"tR"
    assert "source_argument" in _codes(tmp_path, _wrap("builtins", "str", inner))


@pytest.mark.claim("C38")
def test_a_string_built_from_values_the_scan_cannot_read_is_reported(tmp_path):
    """bytes([105, 109, ...]) builds text from integers. The scan does not guess: the result is unverified."""
    ints = b"]q\x00(" + b"".join(b"K" + bytes([c]) for c in b"import os") + b"e"
    inner = b"cbuiltins\nbytes\n(" + ints + b"tR"
    assert _codes(tmp_path, _wrap("builtins", "str", inner)) == ["source_unverified"]


@pytest.mark.claim("C38")
def test_an_unknown_codec_makes_the_result_unverified(tmp_path):
    data = _wrap("collections", "OrderedDict", _codecs_call(_str("abc"), "made_up_codec"))
    assert "source_unverified" in _codes(tmp_path, data)


def test_a_decompression_bomb_in_a_codec_is_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(picklescan, "MAX_FOLD_BYTES", 1 << 16)
    bomb = zlib.compress(b"A" * (1 << 24))  # 16 MiB of output from about 16 KB
    data = _wrap("collections", "OrderedDict", _codecs_call(_bytes(bomb), "zlib"))
    assert "source_unverified" in _codes(tmp_path, data)


# A replaced class runs code in more places than its constructor: __setstate__ (BUILD), __setitem__
# (SETITEM, SETITEMS), append and extend (APPEND, APPENDS) and add (ADDITEMS).


@pytest.mark.claim("C38")
def test_source_given_as_build_state_of_an_allowed_object_is_critical(tmp_path, marker):
    data = b"\x80\x02ccollections\nOrderedDict\n)R" + _str(f"import os\nos.system('touch {marker}')") + b"b."
    assert _codes(tmp_path, data) == ["source_argument"]


@pytest.mark.claim("C38")
def test_source_inside_a_dict_given_as_build_state_is_critical(tmp_path, marker):
    state = b"}" + _str("k") + _str(f"import os\nos.system('touch {marker}')") + b"s"  # {"k": source}
    data = b"\x80\x02ccollections\nOrderedDict\n)R" + state + b"b."
    assert _codes(tmp_path, data) == ["source_argument"]


@pytest.mark.claim("C38")
@pytest.mark.parametrize(
    ("receiver", "items"),
    [
        (b"ccollections\nOrderedDict\n)R", b"(" + _str("k") + _str("import os\nos.system('echo')") + b"u"),
        (b"ccollections\nOrderedDict\n)R", _str("k") + _str("import os\nos.system('echo')") + b"s"),
        (b"ccollections\ndeque\n)R", _str("import os\nos.system('echo')") + b"a"),
        (b"ccollections\ndeque\n)R", b"(" + _str("import os\nos.system('echo')") + b"e"),
        (b"cbuiltins\nset\n)R", b"(" + _str("import os\nos.system('echo')") + b"\x90"),
    ],
)
def test_source_added_to_an_allowed_object_is_critical(tmp_path, receiver, items):
    assert _codes(tmp_path, b"\x80\x04" + receiver + items + b".") == ["source_argument"]


@pytest.mark.claim("C38")
def test_source_inside_a_list_argument_is_critical(tmp_path):
    pairs = b"](" + _str("k") + _str("import os\nos.system('echo')") + b"\x86e"  # [("k", source)]
    assert _codes(tmp_path, _call("collections", "OrderedDict", pairs)) == ["source_argument"]


def test_source_kept_as_plain_data_is_not_a_finding(tmp_path):
    """A plain dict or list is made by an opcode, not by an importable class, so no package can replace it:
    loading the file only builds the data. (Code a script may later run from data is T52/T53.)"""
    value = {"snippet": "import os\nos.system('echo')", "list": ["import os\nos.system('echo')"]}
    for protocol in (0, 2, 4):
        assert _codes(tmp_path, pickle.dumps(value, protocol=protocol)) == []


def test_a_container_that_contains_itself_does_not_hang_the_scan(tmp_path):
    loop = b"\x80\x02]q\x00h\x00a" + b"ccollections\nOrderedDict\nh\x00\x85R."  # l = []; l.append(l)
    assert _codes(tmp_path, loop) == []


def test_the_gate_never_clears_a_string_the_full_check_would_flag():
    """Soundness of the fast gate: whenever it finds no name that could make the check fire, the full
    parse-based check agrees. Random strings built from names, punctuation and look-alike letters."""
    pieces = [
        "os",
        "\uff4f\uff53",
        "ºs",
        "import",
        "from",
        "exec",
        "eval",
        "open",
        "torch",
        "load",
        "hub",
        "x",
        "_",
        "é",
        ".",
        "(",
        ")",
        "'",
        '"',
        " ",
        "\n",
        "\\\n",
        ";",
        ":",
        "#",
        "=",
        ",",
        "1",
        "sys",
        "pty",
        "spawn",
    ]
    rng = random.Random(90)  # noqa: S311 (a fixed seed, not cryptography)
    checked = 0
    for _ in range(20_000):
        text = "".join(rng.choice(pieces) for _ in range(rng.randint(1, 12)))
        if not picklescan._trigger_names(text):
            assert picklescan._parsed_action(text) == "", text
            checked += 1
    assert checked > 1000

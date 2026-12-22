"""Python bytecode and code-loading helpers in dill and cloudpickle pickles (T61, T62; AEGIS-P025, P026).

dill and cloudpickle pickle functions by value: the file carries a code object (bytecode, constants and the
names it uses) that becomes a function when the file is loaded, and helpers that import modules, evaluate
strings or open files by name. The fixtures are built opcode by opcode in the layouts dill 0.4.1 and
cloudpickle 3.1.3 write, so neither package is needed. Nothing here is unpickled: the scan reads opcodes.
Any payload would at most create a marker file, and each test checks the marker never appears.
"""

import json
import marshal
import struct
from pathlib import Path

import pytest
from typer.testing import CliRunner

from aegis.cli import app
from aegis.findings import RULE_BY_CODE, RULES, from_container
from aegis.picklescan import scan_pickle_file

runner = CliRunner()


# --- Opcode builders -----------------------------------------------------------------------------


def _u(text: str) -> bytes:
    data = text.encode()
    return b"\x8c" + bytes([len(data)]) + data if len(data) < 256 else b"X" + len(data).to_bytes(4, "little") + data


def _b(data: bytes) -> bytes:
    return b"C" + bytes([len(data)]) + data if len(data) < 256 else b"B" + len(data).to_bytes(4, "little") + data


def _i(n: int) -> bytes:
    return b"K" + bytes([n])


NONE = b"N"
EMPTY_DICT = b"}"


def _glob(module: str, name: str) -> bytes:
    return _u(module) + _u(name) + b"\x93"


def _tuple(*items: bytes) -> bytes:
    return b"(" + b"".join(items) + b"t"


def _call(func: bytes, *args: bytes) -> bytes:
    return func + _tuple(*args) + b"R"


def _pickle(body: bytes) -> bytes:
    return b"\x80\x04" + body + b"."


def _code_args(names: list[str], consts: bytes, *, lnotab: bool) -> list[bytes]:
    """Code-object arguments in the Python 3.11 layout (dill puts its LNOTAB first; cloudpickle does not)."""
    head = [_b(b"\x02\x01")] if lnotab else []
    return [
        *head,
        *(_i(n) for n in (0, 0, 0, 1, 3, 3)),  # argcount, posonly, kwonly, nlocals, stacksize, flags
        _b(b"\x97\x00d\x01d\x00l\x00}\x00d\x00S\x00"),  # bytecode: never run
        consts,
        _tuple(*(_u(n) for n in names)),  # co_names
        _tuple(_u("x")),  # co_varnames
        _u("<file>"),
        _u("make_marker"),
        _u("make_marker"),
        _i(10),
        _b(b"\x80\x00"),
        _b(b""),
        _tuple(),
        _tuple(),
    ]


def _consts(*strings: str) -> bytes:
    return _tuple(NONE, _i(0), *(_u(s) for s in strings))


def _dill_code(names: list[str], consts: bytes, module: str = "dill._dill") -> bytes:
    return _call(_glob(module, "_create_code"), *_code_args(names, consts, lnotab=True))


def _dill_function(code: bytes, module: str = "dill._dill") -> bytes:
    return _call(_glob(module, "_create_function"), code, EMPTY_DICT, _u("make_marker"), NONE, NONE)


def _cloudpickle_code(names: list[str], consts: bytes, module: str = "cloudpickle.cloudpickle") -> bytes:
    code_type = _call(_glob(module, "_builtin_type"), _u("CodeType"))
    return _call(code_type, *_code_args(names, consts, lnotab=False))


def _cloudpickle_function(code: bytes) -> bytes:
    return _call(_glob("cloudpickle.cloudpickle", "_make_function"), code, EMPTY_DICT, NONE, NONE, NONE)


@pytest.fixture
def marker(tmp_path):
    path = tmp_path / "MARKER"
    yield path
    assert not path.exists(), "a payload executed"


def _scan(tmp_path, data: bytes):
    path = tmp_path / "model.pkl"
    path.write_bytes(data)
    return scan_pickle_file(path)


def _found(result, code: str) -> list:
    return [f for f in result.findings if f.code == code]


# --- Pickled bytecode (AEGIS-P025) ---------------------------------------------------------------


@pytest.mark.claim("C47")
@pytest.mark.parametrize("module", ["dill._dill", "dill.dill"])
def test_a_dill_function_whose_bytecode_names_os_is_critical(tmp_path, marker, module):
    """Today such a file gets only two medium findings for unrecognised imports (AEGIS-P002)."""
    code = _dill_code(["os", "system"], _consts(f"touch {marker}"), module)
    result = _scan(tmp_path, _pickle(_dill_function(code, module)))
    [finding] = _found(result, "pickled_bytecode")
    assert finding.severity == "CRITICAL"
    assert "os, system" in finding.message
    assert f"touch {marker}"[:20] in finding.message
    assert f"{module}._create_code" in finding.message
    assert finding.location.startswith("model.pkl@")


@pytest.mark.claim("C47")
@pytest.mark.parametrize("module", ["cloudpickle.cloudpickle", "cloudpickle.cloudpickle_fast"])
def test_a_cloudpickle_function_whose_bytecode_names_os_is_critical_and_keeps_its_runtime_call(
    tmp_path, marker, module
):
    code = _cloudpickle_code(["os", "system"], _consts(f"touch {marker}"), module)
    result = _scan(tmp_path, _pickle(_cloudpickle_function(code)))
    [finding] = _found(result, "pickled_bytecode")
    assert finding.severity == "CRITICAL"
    assert "os, system" in finding.message
    assert "CodeType" in finding.message
    # cloudpickle calls the result of _builtin_type('CodeType'): that stays a critical finding of its own.
    assert [f.severity for f in _found(result, "unresolved_callable")] == ["CRITICAL"]


@pytest.mark.claim("C47")
@pytest.mark.parametrize(
    "names",
    [
        ["subprocess", "run"],
        ["eval"],
        ["__import__"],
        ["exec"],
        ["open", "write"],
        ["torch", "load"],
        ["__builtins__", "get"],
        ["__subclasses__"],
        ["__globals__"],
    ],
    ids=[
        "subprocess",
        "eval",
        "__import__",
        "exec",
        "open",
        "torch.load",
        "__builtins__",
        "__subclasses__",
        "__globals__",
    ],
)
def test_bytecode_naming_any_dangerous_module_builtin_or_global_is_critical(tmp_path, names):
    result = _scan(tmp_path, _pickle(_dill_code(names, _consts())))
    [finding] = _found(result, "pickled_bytecode")
    assert finding.severity == "CRITICAL"


@pytest.mark.claim("C47")
@pytest.mark.parametrize("build", [_dill_code, _cloudpickle_code], ids=["dill", "cloudpickle"])
def test_bytecode_that_names_nothing_dangerous_is_high_not_critical(tmp_path, build):
    """`lambda x: x * 2` still carries code that runs once the function is called: high, refuse."""
    result = _scan(tmp_path, _pickle(build(["math", "sqrt", "super", "__class__", "__dict__"], _consts("scale"))))
    [finding] = _found(result, "pickled_bytecode")
    assert finding.severity == "SUSPICIOUS"
    assert "math, sqrt" in finding.message
    [entry] = [f for f in from_container("model.pkl", result) if f.rule == "AEGIS-P025"]
    assert entry.severity == "high"


@pytest.mark.claim("C47")
def test_a_function_gets_one_finding_for_its_code(tmp_path):
    result = _scan(tmp_path, _pickle(_dill_function(_dill_code(["math"], _consts()))))
    assert len(_found(result, "pickled_bytecode")) == 1


@pytest.mark.claim("C47")
def test_names_kept_in_the_memo_are_read(tmp_path):
    """The names tuple is memoised first and fetched with BINGET where the code needs it."""
    names = _tuple(_u("os"), _u("system")) + b"\x94"  # MEMOIZE as 0
    args = _code_args([], _consts(), lnotab=True)
    args[9] = b"h\x00"  # BINGET 0 in place of co_names
    data = _pickle(names + b"0" + _call(_glob("dill._dill", "_create_code"), *args))  # POP the original
    [finding] = _found(_scan(tmp_path, data), "pickled_bytecode")
    assert finding.severity == "CRITICAL"
    assert "os, system" in finding.message


@pytest.mark.claim("C47")
def test_names_the_scan_cannot_read_are_critical(tmp_path):
    """Names built by a call cannot be read statically; benign dill and cloudpickle always write them as a tuple."""
    args = _code_args([], _consts(), lnotab=True)
    args[9] = _call(_glob("builtins", "tuple"), _u("os"))
    [finding] = _found(_scan(tmp_path, _pickle(_call(_glob("dill._dill", "_create_code"), *args))), "pickled_bytecode")
    assert finding.severity == "CRITICAL"
    assert "could not be read" in finding.message


@pytest.mark.claim("C47")
def test_a_function_built_from_code_the_scan_cannot_read_is_critical(tmp_path):
    code = _call(_glob("builtins", "getattr"), _u("x"), _u("y"))
    result = _scan(tmp_path, _pickle(_dill_function(code)))
    [finding] = _found(result, "pickled_bytecode")
    assert finding.severity == "CRITICAL"
    assert "dill._dill._create_function" in finding.message


@pytest.mark.claim("C47")
def test_nested_code_objects_are_each_reported(tmp_path, marker):
    inner = _dill_code(["os", "system"], _consts(f"touch {marker}"))
    outer = _dill_code(["math"], _tuple(NONE, inner))
    findings = _found(_scan(tmp_path, _pickle(outer)), "pickled_bytecode")
    assert sorted(f.severity for f in findings) == ["CRITICAL", "SUSPICIOUS"]


@pytest.mark.claim("C47")
def test_code_built_with_types_codetype_and_dill_load_type_is_reported(tmp_path):
    direct = _call(_glob("types", "CodeType"), *_code_args(["eval"], _consts(), lnotab=False))
    loaded = _call(
        _call(_glob("dill._dill", "_load_type"), _u("CodeType")), *_code_args(["eval"], _consts(), lnotab=False)
    )
    created = _call(
        _glob("dill._dill", "_create_type"),
        _call(_glob("dill._dill", "_load_type"), _u("CodeType")),
        *_code_args(["eval"], _consts(), lnotab=False),
    )
    for data in (direct, loaded, created):
        [finding] = _found(_scan(tmp_path, _pickle(data)), "pickled_bytecode")
        assert finding.severity == "CRITICAL"
        assert "eval" in finding.message


@pytest.mark.claim("C47")
def test_a_function_built_with_types_functiontype_from_unreadable_code_is_reported(tmp_path):
    func = _call(_glob("types", "FunctionType"), _call(_glob("builtins", "getattr"), _u("a"), _u("b")), EMPTY_DICT)
    [finding] = _found(_scan(tmp_path, _pickle(func)), "pickled_bytecode")
    assert finding.severity == "CRITICAL"


@pytest.mark.claim("C47")
def test_the_python_3_8_layout_is_read(tmp_path):
    """16 members, no LNOTAB and no qualname: the names still follow the bytecode and the constants."""
    args = [*(_i(n) for n in (0, 0, 0, 1, 3, 3)), _b(b"d\x00S\x00"), _consts(), _tuple(_u("posix"), _u("system"))]
    args += [_tuple(), _u("<file>"), _u("f"), _i(1), _b(b""), _tuple(), _tuple()]
    [finding] = _found(_scan(tmp_path, _pickle(_call(_glob("dill._dill", "_create_code"), *args))), "pickled_bytecode")
    assert finding.severity == "CRITICAL"


@pytest.mark.claim("C47")
def test_marshalled_bytecode_is_read_without_unmarshalling(tmp_path, marker):
    """marshal.loads turns bytes into a code object. The scan reads the strings the marshal format stores."""
    payload = marshal.dumps(compile(f"import os\nos.system('touch {marker}')", "<s>", "exec"))
    benign = marshal.dumps(compile("import math\nresult = math.sqrt(2)", "<s>", "exec"))
    for data, severity in ((payload, "CRITICAL"), (benign, "SUSPICIOUS")):
        result = _scan(tmp_path, _pickle(_call(_glob("marshal", "loads"), _b(data))))
        [finding] = _found(result, "pickled_bytecode")
        assert finding.severity == severity
        assert "marshal.loads" in finding.message


# --- Code-loading helpers ------------------------------------------------------------------------


@pytest.mark.claim("C48")
@pytest.mark.parametrize("name", ["_eval_repr", "_getattr"])
def test_dill_helpers_that_evaluate_strings_are_critical(tmp_path, marker, name):
    args = [_u(f"__import__('os').system('touch {marker}')")] if name == "_eval_repr" else [NONE, _u("x"), _u("y")]
    result = _scan(tmp_path, _pickle(_call(_glob("dill._dill", name), *args)))
    assert [(f.code, f.severity) for f in result.findings] == [("dangerous_import", "CRITICAL")]


@pytest.mark.claim("C48")
@pytest.mark.parametrize(
    ("module", "name", "target"),
    [
        ("cloudpickle.cloudpickle", "subimport", "os"),
        ("cloudpickle.cloudpickle", "subimport", "subprocess"),
        ("dill._dill", "_import_module", "posix"),
        ("dill._dill", "_import_module", "torch.hub"),
        ("dill._dill", "_import_module", "torch.load"),
    ],
)
def test_a_helper_that_imports_a_dangerous_module_by_name_is_critical(tmp_path, module, name, target):
    result = _scan(tmp_path, _pickle(_call(_glob(module, name), _u(target))))
    critical = [f for f in result.findings if f.severity == "CRITICAL"]
    assert [f.code for f in critical] == ["dangerous_import"]
    assert target in critical[0].message
    assert f"{module}.{name}" in critical[0].message


@pytest.mark.claim("C48")
@pytest.mark.parametrize(
    ("module", "attr"),
    [("numpy", "exec"), ("posix", "system"), ("builtins", "eval")],
)
def test_dill_get_attr_on_an_imported_module_is_judged_by_what_it_returns(tmp_path, module, attr):
    """_get_attr(obj, name) falls back to builtins, so `exec` is reached through any object."""
    imported = _call(_glob("dill._dill", "_import_module"), _u(module))
    result = _scan(tmp_path, _pickle(_call(_glob("dill._dill", "_get_attr"), imported, _u(attr))))
    assert any(f.severity == "CRITICAL" and attr in f.message for f in result.findings)


def test_helpers_that_import_harmless_modules_add_no_critical_finding(tmp_path):
    imported = _call(_glob("cloudpickle.cloudpickle", "subimport"), _u("numpy"))
    got = _call(
        _glob("dill._dill", "_get_attr"),
        _call(_glob("dill._dill", "_import_module"), _u("collections")),
        _u("OrderedDict"),
    )
    for data in (imported, got):
        result = _scan(tmp_path, _pickle(data))
        assert not result.is_critical
        assert {f.code for f in result.findings} == {"unknown_import"}


def test_dynamic_subimport_builds_a_module_and_imports_nothing(tmp_path):
    """cloudpickle's dynamic_subimport makes a new module object from the given names; it never imports `os`."""
    data = _call(_glob("cloudpickle.cloudpickle", "dynamic_subimport"), _u("os"), EMPTY_DICT)
    assert not _scan(tmp_path, _pickle(data)).is_critical


# --- File handles opened at load (AEGIS-P026) ----------------------------------------------------


def _filehandle(name: str, mode: str, fmode: bytes = _i(0), fdata: str = "") -> bytes:
    # name, mode, position, closed, open, strictio, fmode (0 handle, 1 contents, 2 file), fdata
    args = [_u(name), _u(mode), _i(0), b"\x89", b"\x88", b"\x89", fmode, _u(fdata)]
    return _pickle(_call(_glob("dill._dill", "_create_filehandle"), *args))


@pytest.mark.claim("C48")
def test_a_file_opened_for_reading_at_load_is_high(tmp_path):
    [finding] = _found(_scan(tmp_path, _filehandle("/etc/hostname", "r")), "pickled_filehandle")
    assert finding.severity == "SUSPICIOUS"
    assert "'/etc/hostname'" in finding.message
    assert "'r'" in finding.message


@pytest.mark.claim("C48")
@pytest.mark.parametrize(
    ("mode", "fmode"),
    [("w", _i(0)), ("a", _i(0)), ("r+", _i(0)), ("x", _i(0)), ("r", _i(2)), ("r", NONE)],
    ids=["w", "a", "r+", "x", "file-mode", "unknown-mode"],
)
def test_a_file_written_at_load_is_critical(tmp_path, marker, mode, fmode):
    """dill opens the named file when the pickle loads. A write mode creates or truncates it, and in dill's
    file mode (2) even a read handle is opened for writing and gets the stored contents; a mode the scan
    cannot read is treated as writing."""
    data = _filehandle(str(marker), mode, fmode, "echo hi\n")
    [finding] = _found(_scan(tmp_path, data), "pickled_filehandle")
    assert finding.severity == "CRITICAL"
    assert "writes" in finding.message


# --- Reporting -----------------------------------------------------------------------------------


def test_the_new_codes_have_catalogue_entries():
    assert RULE_BY_CODE["pickled_bytecode"] == "AEGIS-P025"
    assert RULE_BY_CODE["pickled_filehandle"] == "AEGIS-P026"
    for rule in ("AEGIS-P025", "AEGIS-P026"):
        assert RULES[rule]["severity"] == "high"
        assert RULES[rule]["treatment"] == "refuse"


@pytest.mark.claim("C47")
def test_the_cli_verdict_on_a_dill_function_that_names_os_is_critical(tmp_path, marker):
    path = tmp_path / "pipeline.dill"
    path.write_bytes(_pickle(_dill_function(_dill_code(["os", "system"], _consts(f"touch {marker}")))))
    cli = runner.invoke(app, ["scan", str(path), "--format", "json", "--engines", "none"])
    entry = json.loads(cli.stdout)["files"][0]
    assert cli.exit_code == 1
    assert "AEGIS-P025" in {f["rule"] for f in entry["findings"]}
    assert entry["verdict"]["level"] == "critical"


# --- What the bytecode does (F3): real code objects from CPython 3.8 to 3.15 ----------------------
# tests/data/bytecode holds code objects compiled (never run) by each version; they are written here in
# the layout dill or cloudpickle uses for that version, and the finding must say what the code calls.

BYTECODE_DATA = Path(__file__).parent / "data" / "bytecode"


def _fixture(stem: str, sample: str) -> dict:
    return json.loads((BYTECODE_DATA / f"{stem}.json").read_text())["samples"][sample]


def _value(item: dict) -> bytes:
    (kind, value), = item.items()  # fmt: skip
    if kind == "s":
        return _u(value)
    if kind == "b":
        return _b(bytes.fromhex(value))
    if kind == "t":
        return _tuple(*(_value(v) for v in value))
    if kind == "code":
        return _real_code(value, "dill")
    if value is None:
        return NONE
    if isinstance(value, bool):
        return b"\x88" if value else b"\x89"
    if isinstance(value, int):
        return _i(value) if 0 <= value < 256 else b"J" + value.to_bytes(4, "little", signed=True)
    return b"G" + struct.pack(">d", value)


def _real_code(fields: dict, writer: str) -> bytes:
    """Code-object arguments as dill 0.4.1 (`_create_code`) or cloudpickle 3.1.3 (`_builtin_type('CodeType')`)
    write them under the Python that compiled `fields`."""
    modern = fields.get("co_exceptiontable") is not None
    table = bytes.fromhex(fields["co_linetable"] or fields["co_lnotab"] or "")
    names = lambda key: _tuple(*(_u(n) for n in fields[key]))  # noqa: E731
    ints = [_i(fields[k]) for k in ("co_argcount", "co_posonlyargcount", "co_kwonlyargcount", "co_nlocals")]
    ints += [_i(fields["co_stacksize"]), _value({"v": fields["co_flags"]})]
    args = [*ints, _b(bytes.fromhex(fields["co_code"])), _tuple(*(_value(c) for c in fields["co_consts"]))]
    args += [names("co_names"), names("co_varnames"), _u("<file>"), _u(fields["co_name"])]
    if modern:
        args.append(_u(fields["co_qualname"]))
    args += [_i(fields["co_firstlineno"] % 256), _b(table)]
    if modern:
        args.append(_b(bytes.fromhex(fields["co_exceptiontable"])))
    args += [names("co_freevars"), names("co_cellvars")]
    if writer == "cloudpickle":
        return _call(_call(_glob("cloudpickle.cloudpickle", "_builtin_type"), _u("CodeType")), *args)
    has_lnotab_first = modern or fields.get("co_linetable") is not None
    head = [_b(bytes.fromhex(fields["co_lnotab"] or ""))] if has_lnotab_first else []
    return _call(_glob("dill._dill", "_create_code"), *head, *args)


@pytest.mark.parametrize("stem", ["py38", "py39", "py310", "py311", "py312", "py313", "py314", "py315"])
@pytest.mark.parametrize("writer", ["dill", "cloudpickle"])
def test_the_finding_says_what_real_pickled_bytecode_calls(tmp_path, stem, writer):
    fields = _fixture(stem, "system")["code"]
    result = _scan(tmp_path, _pickle(_real_code(fields, writer)))
    [finding] = _found(result, "pickled_bytecode")
    assert finding.severity == "CRITICAL"
    assert "imports os and calls os.system('touch MARKER')" in finding.message
    version = stem[2] + "." + stem[3:]
    assert "Read statically as Python " in finding.message and "never run" in finding.message
    assert version in finding.message or "to" in finding.message


@pytest.mark.parametrize(
    ("sample", "says"),
    [
        # the scan reads a pickled None as an unknown value, so the slice 'so'[::-1] is not computed here
        ("obfuscated", "calls getattr(__import__(…), 'system')('touch MARKER')"),
        ("open_write", "calls open('MARKER', 'w')"),
        ("from_import_alias", "calls subprocess.run(['sh', '-c', 'touch MARKER'], check=True)"),
    ],
)
def test_obfuscated_and_aliased_calls_are_spelled_out(tmp_path, sample, says):
    result = _scan(tmp_path, _pickle(_real_code(_fixture("py312", sample)["code"], "dill")))
    [finding] = _found(result, "pickled_bytecode")
    assert says in finding.message


def test_benign_bytecode_keeps_its_severity_and_is_described(tmp_path):
    """The generator expression inside is a code object of its own, with its own finding."""
    result = _scan(tmp_path, _pickle(_real_code(_fixture("py313", "benign")["code"], "dill")))
    findings = _found(result, "pickled_bytecode")
    assert len(findings) == 2
    assert {f.severity for f in findings} == {"SUSPICIOUS"}
    assert any("calls sum(…), len(…), max(…)" in f.message for f in findings)


@pytest.mark.parametrize("stem", ["py310", "py313", "py315"])
def test_marshalled_bytecode_is_described_without_unmarshalling(tmp_path, monkeypatch, stem):
    monkeypatch.setattr(marshal, "loads", lambda *a: pytest.fail("marshal.loads was called"))
    data = bytes.fromhex(_fixture(stem, "closure")["marshal"])
    result = _scan(tmp_path, _pickle(_call(_glob("marshal", "loads"), _b(data))))
    [finding] = _found(result, "pickled_bytecode")
    assert finding.severity == "CRITICAL"
    assert "imports os and calls os.system(cmd)" in finding.message


def test_bytecode_no_version_reads_is_reported_without_a_description(tmp_path, marker):
    code = _dill_code(["os", "system"], _consts(f"touch {marker}")).replace(b"\x97\x00d\x01", b"\xff\xffd\x01")
    [finding] = _found(_scan(tmp_path, _pickle(_dill_function(code))), "pickled_bytecode")
    assert finding.severity == "CRITICAL"
    assert "Read statically" not in finding.message


def test_the_hand_built_fixture_bytecode_is_read_for_what_it_is(tmp_path, marker):
    """The builders' bytecode is valid 3.11 code: RESUME, then `import os` into a local, then return."""
    code = _dill_code(["os", "system"], _consts(f"touch {marker}"))
    [finding] = _found(_scan(tmp_path, _pickle(_dill_function(code))), "pickled_bytecode")
    assert "Read statically as Python 3.11 to 3.12 bytecode (never run), it imports os" in finding.message

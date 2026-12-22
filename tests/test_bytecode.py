"""The static bytecode reader behind AEGIS-P025's description (aegis.bytecode, T61, F3).

The fixtures in tests/data/bytecode are real code objects compiled by CPython 3.8 to 3.15
(scripts/bytecode_fixtures.py): co_code, constants, names, `dis` output and `marshal.dumps` bytes. They
were compiled, never run, and nothing here runs them: the reader only decodes bytes. Their commands name
a MARKER file, which no test creates.
"""

from __future__ import annotations

import json
import marshal
import opcode
import random
import sys
import time
from pathlib import Path

import pytest

from aegis import bytecode
from aegis.bytecode import FAMILIES, Code, describe, from_arguments, instructions, read_marshal
from aegis.opcodes import OPCODES

DATA = Path(__file__).parent / "data" / "bytecode"
FIXTURES = {path.stem: json.loads(path.read_text()) for path in sorted(DATA.glob("py3*.json"))}

# What each sample does, the same under every Python version.
EXPECTED = {
    "system": "imports os and calls os.system('touch MARKER')",
    "from_import_alias": "imports subprocess and calls subprocess.run(['sh', '-c', 'touch MARKER'], check=True)",
    "open_write": "calls open('MARKER', 'w')",
    "obfuscated": "calls getattr(__import__('os'), 'system')('touch MARKER')",
    "module_alias": "imports os and calls os.popen('touch MARKER')",
    "dotted_import": "imports urllib.request and calls urllib.request.urlopen('http://example.invalid/MARKER').read()",
    "keyword": "imports subprocess and calls subprocess.Popen('touch MARKER', shell=True)",
    "eval_builtins": "calls eval(compile('x', '<s>', 'eval'), {'__builtins__': None})",
    "benign": "calls sum(…), len(…), max(…)",
    "closure": "imports os and calls os.system(cmd)",
}


def _version(fixture: dict) -> str:
    return ".".join(fixture["python"].split(".")[:2])


def _family(version: str) -> tuple[str, ...]:
    return FAMILIES[11] if int(version.split(".")[1]) >= 11 else FAMILIES[9]


def _const(item: dict) -> object:
    (kind, value), = item.items()  # fmt: skip
    if kind == "s":
        return value
    if kind == "b":
        return bytes.fromhex(value)
    if kind == "t":
        return tuple(_const(v) for v in value)
    if kind == "fs":
        return frozenset(_const(v) for v in value)
    if kind == "v":
        return value
    return bytecode.UNKNOWN


def _code(fields: dict, versions: tuple[str, ...]) -> Code:
    nested = [_code(c["code"], versions) for c in fields["co_consts"] if "code" in c]
    varnames, cellvars, freevars = fields["co_varnames"], fields["co_cellvars"], fields["co_freevars"]
    if int(versions[0].split(".")[1]) >= 11:
        cells = (*varnames, *(c for c in cellvars if c not in varnames), *freevars)
    else:
        cells = (*cellvars, *freevars)
    return Code(
        bytes.fromhex(fields["co_code"]),
        tuple(_const(c) for c in fields["co_consts"]),
        tuple(fields["co_names"]),
        versions,
        nested,
        cells,
    )


CASES = [(stem, name) for stem, fixture in FIXTURES.items() for name in fixture["samples"]]


def test_the_fixtures_cover_every_version_in_the_opcode_tables():
    assert {_version(f) for f in FIXTURES.values()} == set(OPCODES)
    for fixture in FIXTURES.values():
        assert set(fixture["samples"]) == set(EXPECTED)


@pytest.mark.parametrize(("stem", "name"), CASES)
def test_each_sample_is_described_the_same_way_under_every_python(stem, name):
    fixture = FIXTURES[stem]
    version = _version(fixture)
    description = describe(_code(fixture["samples"][name]["code"], _family(version)))
    assert description is not None
    assert description.text() == EXPECTED[name]
    assert version in description.versions


@pytest.mark.parametrize(("stem", "name"), CASES)
def test_marshalled_code_is_read_without_unmarshalling_it_and_described_the_same(stem, name, monkeypatch):
    def refuse(*_args, **_kwargs):
        raise AssertionError("marshal.loads was called")

    monkeypatch.setattr(marshal, "loads", refuse)
    sample = FIXTURES[stem]["samples"][name]
    code = read_marshal(bytes.fromhex(sample["marshal"]))
    assert code is not None
    assert code.code == bytes.fromhex(sample["code"]["co_code"])
    assert code.names == tuple(sample["code"]["co_names"])
    assert describe(code).text() == EXPECTED[name]


@pytest.mark.parametrize(("stem", "name"), CASES)
def test_instructions_and_the_names_they_use_match_dis(stem, name):
    """The opcode tables and each version's argument encoding (flags in LOAD_GLOBAL, LOAD_ATTR and,
    from 3.15, IMPORT_NAME) agree with CPython's own disassembler."""
    fixture = FIXTURES[stem]
    version = _version(fixture)
    fields = fixture["samples"][name]["code"]
    steps = instructions(bytes.fromhex(fields["co_code"]), version)
    expected = [(op, value) for _, op, value in fields["dis"] if op != "EXTENDED_ARG"]
    assert [op for op, _ in steps] == [op for op, _ in expected]
    key = bytecode._key(version)
    for (op, arg), (_, value) in zip(steps, expected, strict=True):
        if op in bytecode._NAME_OPS:
            assert fields["co_names"][bytecode._arg_index(op, arg, key)] == value, op


def test_the_table_of_the_running_python_is_its_own():
    version = f"{sys.version_info[0]}.{sys.version_info[1]}"
    assert OPCODES[version] == {name: number for name, number in opcode.opmap.items() if number < 256}


def test_a_name_that_is_not_an_identifier_is_shown_as_a_string():
    """co_names come from the file: a name holding escape codes must not reach the terminal raw."""
    fields = FIXTURES["py312"]["samples"]["module_alias"]["code"]
    names = ["os\x1b[2J", *fields["co_names"][1:]]
    code = _code({**fields, "co_names": names}, FAMILIES[11])
    text = describe(code).text()
    assert "\x1b" not in text
    assert "'os\\x1b[2J" in text


def test_code_in_a_layout_without_a_table_is_not_described():
    """Python 3.7 and earlier have no co_posonlyargcount, so co_code comes earlier; no table is kept."""
    args = (0, 0, 1, 3, 3, b"d\x00S\x00", (None,), ("os",), ("x",), "<f>", "f", 1, b"", (), ())
    assert from_arguments(args, 5, []) is None


def test_bytecode_past_the_size_limit_is_not_decoded():
    assert instructions(b"\x00\x00" * (bytecode.MAX_CODE_BYTES // 2 + 1), "3.12") is None


def test_versions_whose_readings_disagree_give_no_description(monkeypatch):
    readings = iter([(0, ("os",), ("os.system('a')",)), (0, ("os",), ("os.popen('a')",))])
    monkeypatch.setattr(bytecode, "_follow", lambda code, version: next(readings))
    code = Code(b"", (), (), ("3.13", "3.14"))
    assert describe(code) is None


def test_random_bytes_never_break_the_reader():
    """Property: any co_code, constants and names decode or are refused, quickly, under every table."""
    rng = random.Random(20261222)  # noqa: S311 - a fixed seed, not a secret
    start = time.monotonic()
    for _ in range(3000):
        size = rng.randrange(0, 400) * 2
        code = Code(
            rng.randbytes(size),
            tuple(rng.choice([None, 0, "x", b"y", (1, 2), bytecode.UNKNOWN]) for _ in range(rng.randrange(8))),
            tuple(rng.choice(["os", "system", "open", "\x00", "a.b"]) for _ in range(rng.randrange(8))),
            rng.choice(list(FAMILIES.values())),
            cells=("a", "b"),
        )
        result = describe(code)
        assert result is None or isinstance(result.text(), str)
    assert time.monotonic() - start < 30


def test_damaged_marshal_data_is_refused_never_raised():
    rng = random.Random(7)  # noqa: S311 - a fixed seed, not a secret
    real = bytes.fromhex(FIXTURES["py313"]["samples"]["system"]["marshal"])
    for cut in range(len(real)):
        assert read_marshal(real[:cut]) is None
    for _ in range(2000):
        data = bytearray(real)
        for _ in range(rng.randrange(1, 6)):
            data[rng.randrange(len(data))] = rng.randrange(256)
        code = read_marshal(bytes(data))
        if code is not None:
            describe(code)
    assert read_marshal(b"\xe3" + b"\xff" * 64) is None
    assert read_marshal(b"(" + (2**31 - 1).to_bytes(4, "little")) is None
    nested = b")\x01" * 100 + b"N"
    assert read_marshal(nested) is None

"""A pickle stored as data inside a pickle (T52, #91).

Loading the outer file runs nothing, but code that later loads the inner pickle (pickle.loads of a
bytes value, or of a base64 or hex string) runs whatever it imports and calls. As in ModelAudit's
`nested_pickle_*.pkl` samples. Every payload here would at most touch a marker file in tmp_path, and
nothing is ever loaded.
"""

import base64
import binascii
import io
import json
import os
import pickle
import random
import struct
import zipfile
import zlib

import pytest
from typer.testing import CliRunner

import aegis.picklescan as picklescan
from aegis import TORCH_AVAILABLE
from aegis.cli import app
from aegis.findings import RULE_BY_CODE, RULES, from_container
from aegis.picklescan import scan_pickle_file

needs_torch = pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch not installed")


class _Exec:
    """Pickles as os.system('touch <marker>'). Never unpickled here."""

    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return (os.system, (f"touch {self.marker}",))


class _Print:
    """Pickles as builtins.print(...), the stand-in payload of ModelAudit's nested-pickle samples."""

    def __reduce__(self):
        return (print, ("MALICIOUS: Nested pickle executed!",))


@pytest.fixture
def marker(tmp_path):
    path = tmp_path / "pwned"
    yield path
    assert not path.exists(), "the payload ran"


def _scan(tmp_path, data: bytes, name: str = "model.pkl"):
    path = tmp_path / name
    path.write_bytes(data)
    return scan_pickle_file(path)


def _codes(result) -> list[str]:
    return sorted(f.code for f in result.findings)


ENCODINGS = {
    "raw": lambda inner: inner,
    "base64": lambda inner: base64.b64encode(inner).decode(),
    "base64-bytes": lambda inner: base64.b64encode(inner),
    "base64-urlsafe": lambda inner: base64.urlsafe_b64encode(inner).decode(),
    "base64-lines": lambda inner: base64.encodebytes(inner).decode(),
    "hex": lambda inner: inner.hex(),
    "hex-upper": lambda inner: inner.hex().upper(),
    "hex-bytes": lambda inner: binascii.hexlify(inner),
    "hex-spaced": lambda inner: inner.hex(" "),
    "base64-of-hex": lambda inner: base64.b64encode(inner.hex().encode()).decode(),
    "hex-of-base64": lambda inner: base64.b64encode(inner).hex(),
    "latin-1-text": lambda inner: inner.decode("latin-1"),
}


@pytest.mark.claim("C41")
@pytest.mark.parametrize("encoding", list(ENCODINGS))
@pytest.mark.parametrize("outer_protocol", [2, 4])
def test_a_dangerous_pickle_stored_as_data_is_critical_and_located(tmp_path, marker, encoding, outer_protocol):
    inner = pickle.dumps(_Exec(marker), protocol=4)
    value = ENCODINGS[encoding](inner)
    result = _scan(tmp_path, pickle.dumps({"weights": [1.0, 2.0], "hidden_payload": value}, protocol=outer_protocol))
    critical = [f for f in result.findings if f.code == "dangerous_import"]
    assert len(critical) == 1, result.findings
    assert critical[0].severity == "CRITICAL"
    assert "system" in critical[0].message
    # The outer location (file and byte offset of the value), then the nested pickle's own offset.
    outer, _, inner_offset = critical[0].location.rpartition("@")
    assert outer.startswith("model.pkl@") and "[nested " in outer and inner_offset.isdigit()
    headline = [f for f in result.findings if f.code == "nested_pickle"]
    assert len(headline) == 1 and headline[0].severity == "SUSPICIOUS"
    assert headline[0].location == outer.rpartition("[nested ")[0]
    assert "system" in headline[0].message


@pytest.mark.claim("C41")
def test_urlsafe_base64_is_decoded(tmp_path, marker):
    inner = pickle.dumps([_Exec(marker), b"\xfb\xff\xfe" * 8], protocol=4)
    value = base64.urlsafe_b64encode(inner).decode()
    assert "-" in value or "_" in value
    assert "dangerous_import" in _codes(_scan(tmp_path, pickle.dumps({"x": value}, protocol=4)))


@pytest.mark.claim("C41")
def test_a_pickle_the_outer_pickle_computes_with_a_codec_is_found(tmp_path, marker):
    """`_codecs.decode(<zlib data>, 'zlib')` runs when the outer file is loaded and leaves the inner pickle as data."""
    packed = zlib.compress(pickle.dumps(_Exec(marker), protocol=4))
    data = b"\x80\x03c_codecs\ndecode\nB" + struct.pack("<I", len(packed)) + packed + b"X\x04\x00\x00\x00zlib\x86R."
    result = _scan(tmp_path, data)
    assert "dangerous_import" in _codes(result), result.findings


@pytest.mark.claim("C41")
@pytest.mark.parametrize("protocol", [0, 1, 2, 3, 4, 5])
def test_every_pickle_protocol_is_found_inside_data(tmp_path, marker, protocol):
    inner = pickle.dumps(_Exec(marker), protocol=protocol)
    for value in (inner, base64.b64encode(inner).decode(), inner.hex()):
        result = _scan(tmp_path, pickle.dumps({"x": value}, protocol=4))
        assert "dangerous_import" in _codes(result), (protocol, value[:20], result.findings)


@pytest.mark.claim("C41")
def test_a_nested_pickle_that_calls_only_an_allowed_global_is_suspicious(tmp_path):
    """ModelAudit's samples nest `builtins.print(...)`: allowed at the top level, but a pickle hidden in data
    exists only to be loaded by other code, so it is reported (medium) with the globals it imports."""
    result = _scan(tmp_path, pickle.dumps({"training_metadata": pickle.dumps(_Print())}, protocol=4))
    assert [(f.code, f.severity) for f in result.findings] == [("nested_pickle", "SUSPICIOUS")]
    assert "builtins.print" in result.findings[0].message
    assert "builtins.print" in result.globals_seen


@pytest.mark.claim("C41")
def test_a_multistage_nested_pickle_is_followed(tmp_path, marker):
    """Stage 1 is a pickle of data that holds stage 2, the payload; stage 1 is also stored base64-encoded."""
    stage2 = pickle.dumps(_Exec(marker), protocol=4)
    stage1 = pickle.dumps({"stage2": stage2}, protocol=4)
    outer = {"stage1_payload": stage1, "stage1_encoded": base64.b64encode(stage1).decode()}
    result = _scan(tmp_path, pickle.dumps(outer, protocol=4))
    critical = [f for f in result.findings if f.code == "dangerous_import"]
    assert len(critical) == 1, result.findings  # the encoded copy is the same pickle, reported once
    assert critical[0].location.count("[nested ") == 2


@pytest.mark.claim("C41")
def test_nesting_is_capped_and_reported(tmp_path, marker):
    data = pickle.dumps(_Exec(marker), protocol=4)
    for _ in range(picklescan.MAX_NESTING + 3):
        data = pickle.dumps({"next": data}, protocol=4)
    result = _scan(tmp_path, data)
    deep = [f for f in result.findings if f.code == "nested_pickle" and "too deep" in f.message]
    assert len(deep) == 1, result.findings
    assert max(f.location.count("[nested ") for f in result.findings) == picklescan.MAX_NESTING


@pytest.mark.claim("C41")
def test_a_nested_pickle_inside_a_pytorch_zip_is_found(tmp_path, marker):
    data_pkl = pickle.dumps({"state_dict": {}, "extra": base64.b64encode(pickle.dumps(_Exec(marker))).decode()})
    path = tmp_path / "pytorch_model.bin"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("archive/data.pkl", data_pkl)
        archive.writestr("archive/version", "3\n")
    critical = [f for f in scan_pickle_file(path).findings if f.code == "dangerous_import"]
    assert len(critical) == 1
    assert critical[0].location.startswith("pytorch_model.bin:archive/data.pkl@")


@pytest.mark.claim("C41")
def test_a_payload_that_runs_before_a_broken_tail_is_found(tmp_path, marker):
    """pickle.loads runs each call as it reads it, so a payload followed by junk instead of STOP still runs."""
    inner = pickle.dumps(_Exec(marker), protocol=4)[:-1] + b"\xff\xff"
    result = _scan(tmp_path, pickle.dumps({"x": inner}, protocol=4))
    assert "dangerous_import" in _codes(result)


@pytest.mark.claim("C41")
@pytest.mark.parametrize("damage", ["malformed", "truncated"])
def test_a_payload_stored_before_the_outer_pickle_breaks_is_found(tmp_path, marker, damage):
    """The outer pickle is checked up to where it breaks, as its own imports are (nullifAI)."""
    outer = pickle.dumps({"hidden": pickle.dumps(_Exec(marker), protocol=4), "w": [1.0] * 10}, protocol=4)
    data = outer[:-1] + b"\xff" * 8 if damage == "malformed" else outer[: len(outer) - 20]
    result = _scan(tmp_path, data)
    assert "dangerous_import" in _codes(result), result.findings


@pytest.mark.claim("C41")
def test_a_protocol_0_payload_without_stop_is_found(tmp_path, marker):
    inner = pickle.dumps(_Exec(marker), protocol=0)[:-1]
    result = _scan(tmp_path, pickle.dumps({"x": inner.decode("latin-1")}, protocol=4))
    assert "dangerous_import" in _codes(result)


@pytest.mark.claim("C41")
def test_a_nested_pickle_shadowed_callable_is_found(tmp_path, marker):
    """The T51 argument checks run inside the nested pickle too."""
    code = f"import pathlib\npathlib.Path({str(marker)!r}).touch()"
    inner = b"\x80\x02ccollections\nOrderedDict\nX" + struct.pack("<I", len(code)) + code.encode() + b"\x85R."
    result = _scan(tmp_path, pickle.dumps({"x": inner}, protocol=4))
    assert "source_argument" in _codes(result)


@pytest.mark.claim("C41")
def test_a_legacy_torch_file_stored_as_data_is_scanned(tmp_path, marker):
    """A legacy torch.save file is a magic-number pickle and four more; every one of them is scanned."""
    legacy = pickle.dumps(0x1950A86A20F9469CFC6C, protocol=2) + pickle.dumps(1001, protocol=2)
    legacy += pickle.dumps({"little_endian": True}, protocol=2) + pickle.dumps(_Exec(marker), protocol=2)
    result = _scan(tmp_path, pickle.dumps({"x": legacy}, protocol=4))
    assert "dangerous_import" in _codes(result)


@pytest.mark.claim("C41")
def test_a_payload_given_to_load_from_bytes_is_reported_once(tmp_path, marker):
    """torch.storage._load_from_bytes(b) scans b as an embedded checkpoint (T35); it is not scanned again
    as data, whichever opcode carried it."""
    inner = pickle.dumps(_Exec(marker), protocol=2)
    binbytes = b"B" + struct.pack("<I", len(inner)) + inner
    text = b"X" + struct.pack("<I", len(inner.decode("latin-1").encode())) + inner.decode("latin-1").encode()
    latin1 = b"c_codecs\nencode\n" + text + b"X\x06\x00\x00\x00latin1\x86R"
    for argument in (binbytes, latin1):
        data = b"\x80\x03ctorch.storage\n_load_from_bytes\n" + argument + b"\x85R."
        result = _scan(tmp_path, data)
        critical = [f for f in result.findings if f.code == "dangerous_import"]
        assert len(critical) == 1, result.findings
        assert picklescan.EMBEDDED_TAG in critical[0].location
        assert "nested_pickle" not in _codes(result)


@pytest.mark.claim("C41")
def test_embedded_checkpoints_and_pickles_stored_as_data_share_one_nesting_cap(tmp_path, marker):
    """Alternating torch.storage._load_from_bytes (T35) and data (T52) levels cannot go deeper than either."""
    data = pickle.dumps(_Exec(marker), protocol=2)
    for level in range(9):  # the outermost level is data
        if level % 2:
            data = b"\x80\x03ctorch.storage\n_load_from_bytes\nB" + struct.pack("<I", len(data)) + data + b"\x85R."
        else:
            data = pickle.dumps({"next": data}, protocol=4)
    result = _scan(tmp_path, data)
    assert result.findings
    assert all(picklescan._nesting(f.location) <= picklescan.MAX_NESTING for f in result.findings), result.findings
    assert any("too deep" in f.message for f in result.findings)


# --- No finding on data that is not a hidden payload -------------------------------------------------


@pytest.mark.claim("C41")
@pytest.mark.parametrize("protocol", [0, 2, 4, 5])
def test_a_nested_pickle_of_plain_data_is_not_flagged(tmp_path, protocol):
    """A pickle that imports nothing cannot call anything when loaded."""
    inner = pickle.dumps({"lr": 1e-3, "betas": [0.9, 0.999], "name": "adam"}, protocol=protocol)
    value = {"raw": inner, "b64": base64.b64encode(inner).decode(), "hex": inner.hex()}
    assert _scan(tmp_path, pickle.dumps(value, protocol=4)).findings == []


TEXT = [
    "description\ntransformer\nmodel",
    "is\nthe\nbest",
    "config\nhidden_size\n768\n",
    "deadbeef" * 16,
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/==",
    "eyJoaWRkZW5fc2l6ZSI6IDc2OCwgIm51bV9sYXllcnMiOiAxMn0=",
    "encoder.layer.0.attention.self.query.weight",
]


@pytest.mark.claim("C41")
@pytest.mark.parametrize("text", TEXT)
def test_ordinary_strings_are_not_flagged(tmp_path, text):
    for value in (text, text.encode()):
        assert _scan(tmp_path, pickle.dumps({"value": value}, protocol=4)).findings == [], value


@pytest.mark.claim("C41")
def test_random_binary_values_are_not_flagged(tmp_path):
    """Tensor bytes and random data that happen to start like a pickle are not taken for one."""
    rng = random.Random(52)  # noqa: S311 (a fixed seed, not cryptography)
    values = [rng.randbytes(rng.randint(8, 4096)) for _ in range(3000)]
    values += [bytes([0x80, rng.randint(2, 5)]) + rng.randbytes(rng.randint(6, 512)) for _ in range(3000)]
    for protocol in (2, 4):
        assert _scan(tmp_path, pickle.dumps(values, protocol=protocol)).findings == []


@needs_torch
@pytest.mark.claim("C41")
@pytest.mark.parametrize("protocol", [2, 4])
def test_plainly_pickled_tensors_and_saved_checkpoints_are_not_flagged(tmp_path, protocol):
    """pickle.dumps(tensor) stores each storage as a legacy torch.save file given to _load_from_bytes."""
    import torch

    tensors = {"w": torch.ones(3, 3), "b": torch.zeros(2)}
    assert _scan(tmp_path, pickle.dumps(tensors, protocol=protocol)).findings == []
    buffer = io.BytesIO()
    torch.save(tensors, buffer, _use_new_zipfile_serialization=False)
    stored = {"checkpoint_bytes": buffer.getvalue(), "encoded": base64.b64encode(buffer.getvalue()).decode()}
    assert _scan(tmp_path, pickle.dumps(stored, protocol=protocol)).findings == []


# --- Bounded work ------------------------------------------------------------------------------------


@pytest.mark.claim("C41")
def test_values_past_the_per_file_budget_are_reported_not_skipped(tmp_path, monkeypatch, marker):
    monkeypatch.setattr(picklescan, "MAX_NESTED_TOTAL", 4096)
    filler = [pickle.dumps(list(range(i, i + 300)), protocol=4) for i in range(20)]  # plain data, no finding
    data = pickle.dumps({"filler": filler, "payload": pickle.dumps(_Exec(marker), protocol=4)}, protocol=4)
    result = _scan(tmp_path, data)
    spent = [f for f in result.findings if f.code == "nested_pickle" and "not checked" in f.message]
    assert len(spent) == 1, result.findings
    assert spent[0].severity == "SUSPICIOUS"


@pytest.mark.claim("C41")
def test_a_spent_budget_is_reported_only_for_values_that_start_like_a_pickle(tmp_path, monkeypatch):
    """Text that only resembles protocol 0 (no PROTO header) is not a reason to report the budget."""
    monkeypatch.setattr(picklescan, "MAX_NESTED_TOTAL", 64)
    text = [f"description\ntransformer\nmodel {i}" for i in range(50)]
    encoded = [base64.b64encode(t.encode()).decode() for t in text]
    assert _scan(tmp_path, pickle.dumps({"text": text, "encoded": encoded}, protocol=4)).findings == []


@pytest.mark.claim("C41")
def test_a_string_past_the_decode_limit_is_decoded_in_part_and_still_checked(tmp_path, monkeypatch, marker):
    monkeypatch.setattr(picklescan, "MAX_NESTED_DECODE_BYTES", 4096)
    inner = pickle.dumps([_Exec(marker), b"\x00" * 100_000], protocol=4)  # the import comes first
    result = _scan(tmp_path, pickle.dumps({"x": base64.b64encode(inner).decode()}, protocol=4))
    assert "dangerous_import" in _codes(result)


@pytest.mark.claim("C41")
def test_random_bytes_do_not_spend_the_budget(tmp_path, monkeypatch):
    """Only bytes the scan reads count: values that are not pickles fail within a few bytes."""
    monkeypatch.setattr(picklescan, "MAX_NESTED_TOTAL", 1 << 20)
    rng = random.Random(7)  # noqa: S311 (a fixed seed, not cryptography)
    values = [b"\x80\x04" + rng.randbytes(1 << 16) for _ in range(64)]  # 4 MiB that start like pickles
    assert _scan(tmp_path, pickle.dumps(values, protocol=4)).findings == []


# --- Reporting -----------------------------------------------------------------------------------------


def test_the_nested_pickle_code_has_a_catalogue_entry():
    rule = RULES[RULE_BY_CODE["nested_pickle"]]
    assert rule["severity"] == "medium"
    assert rule["treatment"] == "refuse"


def test_a_nested_payload_gives_a_critical_verdict_in_json(tmp_path, marker):
    path = tmp_path / "model.pkl"
    path.write_bytes(pickle.dumps({"hidden": base64.b64encode(pickle.dumps(_Exec(marker))).decode()}))
    findings = from_container(str(path), scan_pickle_file(path))
    assert {f.rule for f in findings} == {RULE_BY_CODE["dangerous_import"], RULE_BY_CODE["nested_pickle"]}
    result = CliRunner().invoke(app, ["scan", str(path), "--format", "json"])
    assert result.exit_code == 1, result.output
    document = json.loads(result.stdout)
    assert document["max_severity"] == "critical"
    by_rule = {f["rule"]: f for f in document["files"][0]["findings"]}
    assert set(by_rule) == {RULE_BY_CODE["dangerous_import"], RULE_BY_CODE["nested_pickle"]}
    assert by_rule[RULE_BY_CODE["nested_pickle"]]["severity"] == "medium"
    assert by_rule[RULE_BY_CODE["nested_pickle"]]["location"]["offset"] >= 0

"""Compressed pickles and joblib files (T58, T59).

`joblib.load`, `pandas.read_pickle` and code that wraps `pickle.load` in `gzip.open` read pickles that are
compressed with zlib, gzip, bz2, xz or lzma. The compressed bytes hide every opcode, so the pickle inside
is decompressed by the scan, with a budget, and scanned like any other. Nothing is unpickled: each
payload here would at most create a marker file, and each test checks the marker never appears.
"""

import bz2
import gzip
import io
import json
import lzma
import pickle
import tarfile
import time
import zipfile
import zlib

import pytest
from typer.testing import CliRunner

import aegis.picklescan as picklescan
from aegis.cli import app
from aegis.findings import RULE_BY_CODE, RULES, from_container
from aegis.picklescan import detect_format, scan_pickle_file
from aegis.verdict import PICKLE_FORMATS

runner = CliRunner()


def _payload(marker) -> bytes:
    """A protocol 0 pickle that calls os.system (as posix.system) on load. It is only scanned."""
    return f"cposix\nsystem\n(Vtouch {marker}\ntR.".encode()


def _payload_proto4(marker) -> bytes:
    command = f"touch {marker}".encode()
    return b"\x80\x04\x8c\x05posix\x8c\x06system\x93\x8c" + bytes([len(command)]) + command + b"\x85R."


def _benign() -> bytes:
    return pickle.dumps({"weights": [0.5, 1.5, 2.5], "name": "linear"}, protocol=4)


def _legacy_joblib_zfile(data: bytes) -> bytes:
    """joblib before 0.10 (numpy_pickle_compat.write_zfile): b'ZF', the length in hex padded to 19, zlib."""
    return b"ZF" + hex(len(data)).encode().ljust(19) + zlib.compress(data, 3)


COMPRESSORS = {
    "gzip": lambda data: gzip.compress(data, mtime=0),
    "zlib": lambda data: zlib.compress(data, 3),  # joblib.dump(..., compress=3)
    "bz2": bz2.compress,
    "xz": lambda data: lzma.compress(data, format=lzma.FORMAT_XZ),
    "lzma": lambda data: lzma.compress(data, format=lzma.FORMAT_ALONE),  # joblib's "lzma"
    "joblib-zfile": _legacy_joblib_zfile,
}


@pytest.fixture
def marker(tmp_path):
    path = tmp_path / "MARKER"
    yield path
    assert not path.exists(), "a payload executed"


def _write(tmp_path, data: bytes, name: str = "model.joblib"):
    path = tmp_path / name
    path.write_bytes(data)
    return path


def _codes(result) -> list[tuple[str, str]]:
    return [(f.code, f.severity) for f in result.findings]


# --- The pickle inside is scanned -------------------------------------------------------------


@pytest.mark.claim("C44")
@pytest.mark.parametrize("kind", sorted(COMPRESSORS))
@pytest.mark.parametrize("build", [_payload, _payload_proto4], ids=["protocol-0", "protocol-4"])
def test_a_payload_in_a_compressed_pickle_is_critical_and_located(tmp_path, marker, kind, build):
    path = _write(tmp_path, COMPRESSORS[kind](build(marker)))
    result = scan_pickle_file(path)
    assert result.format == kind
    assert _codes(result) == [("dangerous_import", "CRITICAL")]
    assert "posix.system" in result.findings[0].message
    assert result.findings[0].location.startswith(f"model.joblib[{kind}]@")


@pytest.mark.claim("C44")
@pytest.mark.parametrize("kind", sorted(COMPRESSORS))
def test_a_compressed_pickle_of_plain_data_is_not_flagged(tmp_path, kind):
    result = scan_pickle_file(_write(tmp_path, COMPRESSORS[kind](_benign())))
    assert result.format == kind
    assert result.findings == []
    assert kind in PICKLE_FORMATS  # the verdict treats it as a pickle: prefer a safetensors version


@pytest.mark.claim("C44")
def test_the_format_is_read_from_the_bytes_not_the_name(tmp_path, marker):
    for name in ("pytorch_model.bin", "model.pkl", "weights.safetensors", "data.npy"):
        result = scan_pickle_file(_write(tmp_path, gzip.compress(_payload(marker)), name))
        assert result.format == "gzip"
        assert result.is_critical


@pytest.mark.claim("C44")
@pytest.mark.parametrize("kind", ["gzip", "zlib", "bz2", "xz"])
def test_every_concatenated_stream_is_read_as_the_loader_reads_it(tmp_path, marker, kind):
    """gzip.open, bz2.open, lzma.open and joblib read concatenated streams as one; so does the scan."""
    compress = COMPRESSORS[kind]
    path = _write(tmp_path, compress(_benign()) + compress(_payload(marker)))
    result = scan_pickle_file(path)
    assert ("dangerous_import", "CRITICAL") in _codes(result)


@pytest.mark.claim("C44")
@pytest.mark.parametrize(
    "inner",
    [
        lambda data: gzip.compress(data, mtime=0),
        lambda data: bz2.compress(gzip.compress(data, mtime=0)),
    ],
    ids=["gzip-in-gzip", "gzip-in-bz2-in-gzip"],
)
def test_compression_inside_compression_is_followed(tmp_path, marker, inner):
    path = _write(tmp_path, gzip.compress(inner(_payload(marker)), mtime=0))
    result = scan_pickle_file(path)
    assert ("dangerous_import", "CRITICAL") in _codes(result)


@pytest.mark.claim("C44")
def test_a_compressed_tar_or_zip_is_scanned_inside(tmp_path, marker):
    """A gzip `.tar.gz` or `.nemo` archive and a compressed PyTorch zip reach the container scanners."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        info = tarfile.TarInfo("model_weights.ckpt")
        data = _payload(marker)
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))
    result = scan_pickle_file(_write(tmp_path, gzip.compress(buffer.getvalue(), mtime=0), "model.nemo"))
    assert ("dangerous_import", "CRITICAL") in _codes(result)
    assert "model.nemo[gzip]:model_weights.ckpt" in result.findings[0].location

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("archive/data.pkl", _payload(marker))
    result = scan_pickle_file(_write(tmp_path, bz2.compress(buffer.getvalue()), "pytorch_model.bin"))
    assert ("dangerous_import", "CRITICAL") in _codes(result)


def test_unrecognised_bytes_inside_a_compressed_file_are_reported(tmp_path):
    result = scan_pickle_file(_write(tmp_path, gzip.compress(b"just some text, no pickle here\n" * 10)))
    assert ("unknown_format", "SUSPICIOUS") in _codes(result)
    assert result.findings[0].location == "model.joblib[gzip]"


def test_bytes_that_only_start_like_a_compressed_stream_stay_unrecognised(tmp_path):
    """A zlib header is two bytes; text or random data can start with one. Only a stream that
    decompresses is read as compressed."""
    for head in (b"x\x9cnot zlib at all", b"x\x01" + bytes(range(256)) * 4, b"]\x00\x00\x80\x00garbage", b"BZh9xx"):
        assert detect_format(head + b"\x00" * 64) == "unknown"


# --- The stream is read with bounds, and nothing is passed unread -----------------------------


@pytest.mark.claim("C45")
def test_a_stream_that_inflates_past_the_budget_is_reported_and_bounded(tmp_path, marker, monkeypatch):
    monkeypatch.setattr(picklescan, "MAX_DECOMPRESSED_BYTES", 1 << 20)
    data = _payload(marker)[:-1] + b"0" * (8 << 20) + b"."  # a protocol 0 pickle can be padded with POPs
    path = _write(tmp_path, zlib.compress(data, 9))
    assert path.stat().st_size < 64 << 10
    result = scan_pickle_file(path)
    codes = _codes(result)
    assert ("dangerous_import", "CRITICAL") in codes  # the start is read and scanned
    assert ("decompression_limit", "SUSPICIOUS") in codes
    finding = next(f for f in result.findings if f.code == "decompression_limit")
    assert "1 MiB" in finding.message and "not scanned" in finding.message


@pytest.mark.claim("C45")
def test_the_budget_is_shared_by_every_layer_of_a_file(tmp_path, monkeypatch):
    """Each layer is decompressed from the one before; together they may not exceed the budget, so
    nesting cannot multiply the memory a file takes."""
    monkeypatch.setattr(picklescan, "MAX_DECOMPRESSED_BYTES", 1 << 20)
    seen = []
    real = picklescan._decompress

    def spy(data, kind, start, budget):
        seen.append(budget)
        return real(data, kind, start, budget)

    monkeypatch.setattr(picklescan, "_decompress", spy)
    inner = gzip.compress(b"0" * (700 << 10) + b".", mtime=0)
    path = _write(tmp_path, gzip.compress(inner + b"\x00" * (600 << 10), mtime=0))
    result = scan_pickle_file(path)
    assert seen[0] == 1 << 20
    assert seen[1] <= (1 << 20) - len(inner)
    assert ("decompression_limit", "SUSPICIOUS") in _codes(result)


@pytest.mark.claim("C45")
def test_a_decompression_bomb_is_stopped_quickly(tmp_path, monkeypatch):
    monkeypatch.setattr(picklescan, "MAX_DECOMPRESSED_BYTES", 8 << 20)
    path = _write(tmp_path, bz2.compress(b"\x00" * (64 << 20)))  # 64 MiB in a few hundred bytes
    started = time.monotonic()
    result = scan_pickle_file(path)
    assert time.monotonic() - started < 20
    assert ("decompression_limit", "SUSPICIOUS") in _codes(result)


@pytest.mark.claim("C45")
def test_too_many_concatenated_streams_are_reported(tmp_path, marker, monkeypatch):
    monkeypatch.setattr(picklescan, "MAX_COMPRESSED_STREAMS", 8)
    empty = gzip.compress(b"", mtime=0)
    path = _write(tmp_path, empty * 20 + gzip.compress(_payload(marker), mtime=0))
    result = scan_pickle_file(path)
    finding = next(f for f in result.findings if f.code == "decompression_limit")
    assert "8 concatenated" in finding.message


@pytest.mark.claim("C45")
def test_a_truncated_stream_is_scanned_as_far_as_it_goes_and_reported(tmp_path, marker):
    data = gzip.compress(_payload(marker), mtime=0)
    result = scan_pickle_file(_write(tmp_path, data[:-6]))  # the deflate data is whole; the trailer is cut
    codes = _codes(result)
    assert ("dangerous_import", "CRITICAL") in codes
    assert ("container_unreadable", "SUSPICIOUS") in codes
    assert "truncated" in next(f.message for f in result.findings if f.code == "container_unreadable")


def test_trailing_bytes_that_do_not_decompress_are_reported(tmp_path, marker):
    result = scan_pickle_file(_write(tmp_path, gzip.compress(_benign(), mtime=0) + b"trailing junk"))
    assert _codes(result) == [("container_unreadable", "SUSPICIOUS")]
    assert "after the compressed stream" in result.findings[0].message


def test_zero_padding_after_the_stream_is_not_a_finding(tmp_path):
    result = scan_pickle_file(_write(tmp_path, gzip.compress(_benign(), mtime=0) + b"\x00" * 512))
    assert result.findings == []


@pytest.mark.claim("C45")
def test_compression_nested_past_the_limit_is_reported_not_skipped(tmp_path, marker):
    data = _payload(marker)
    for _ in range(picklescan.MAX_NESTING + 2):
        data = gzip.compress(data, mtime=0)
    result = scan_pickle_file(_write(tmp_path, data))
    finding = next(f for f in result.findings if f.code == "container_unreadable")
    assert "nested" in finding.message and "not scanned" in finding.message


@pytest.mark.claim("C45")
def test_lz4_which_python_cannot_read_is_reported(tmp_path):
    """joblib also writes lz4 when the lz4 package is installed; the standard library cannot read it."""
    result = scan_pickle_file(_write(tmp_path, b"\x04\x22\x4d\x18" + b"\x64\x40\xa7" + b"\x00" * 64))
    assert result.format == "lz4"
    assert _codes(result) == [("compression_unavailable", "SUSPICIOUS")]
    assert "lz4" in result.findings[0].message


# --- Reporting --------------------------------------------------------------------------------


def test_the_new_findings_have_catalogue_entries():
    rule = RULE_BY_CODE["compression_unavailable"]
    assert rule == "AEGIS-P022"
    assert RULES[rule]["severity"] == "medium"
    assert RULES[rule]["treatment"] == "inspect"


@pytest.mark.claim("C44")
def test_the_cli_verdict_on_a_compressed_payload_is_critical(tmp_path, marker):
    path = _write(tmp_path, COMPRESSORS["xz"](_payload(marker)))
    cli = runner.invoke(app, ["scan", str(path), "--format", "json", "--engines", "none"])
    entry = json.loads(cli.stdout)["files"][0]
    assert cli.exit_code == 1
    assert entry["format"] == "xz"
    assert entry["verdict"]["level"] == "critical"
    assert [f.rule for f in from_container(str(path), scan_pickle_file(path))] == ["AEGIS-P001"]

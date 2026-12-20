"""Remote pickle scanning over HTTP range requests (aegis.hub.fetch_pickle).

Every test serves files from a fake Hugging Face (monkeypatched `aegis.hub._http_get`) that counts
the bytes it sends. No test touches the network, and every payload is benign: at most it would
create a marker file, and the marker fixture asserts it never appears.
"""

import io
import json
import pickle
import zipfile

import numpy as np
import pytest
from typer.testing import CliRunner

from aegis import hub
from aegis.cli import app
from aegis.hub import fetch_pickle, scan_remote_file
from aegis.picklescan import scan_pickle_file
from tests.test_pickle_bypasses import memo_assembled_system

runner = CliRunner()
REPO, SHA = "test-org/model", "0123456789abcdef0123456789abcdef01234567"
LEGACY_MAGIC = pickle.dumps(0x1950A86A20F9469CFC6C, protocol=2)
MIB = 1 << 20


@pytest.fixture
def marker(tmp_path):
    path = tmp_path / "MARKER"
    yield path
    assert not path.exists(), "a payload executed during scanning"


class FakeHub:
    """Serves `files` the way huggingface.co does: a tree listing with sizes, and byte ranges."""

    def __init__(self, files: dict[str, bytes], honour_range: bool = True):
        self.files = files
        self.honour_range = honour_range
        self.served = 0
        self.requests: list[str] = []

    def __call__(self, url, headers=None, limit=None):
        self.requests.append(url)
        if "/api/models/" in url and "/revision/" in url:
            siblings = [{"rfilename": name} for name in self.files]
            return 200, json.dumps({"sha": SHA, "siblings": siblings}).encode()
        if "/api/models/" in url and "/tree/" in url:
            listing = [{"type": "file", "path": name, "size": len(data)} for name, data in self.files.items()]
            return 200, json.dumps(listing).encode()
        name = url.split(f"/resolve/{SHA}/", 1)[1]
        data = self.files[name]
        if not self.honour_range:
            body = data if limit is None else data[: limit + 1]
            self.served += len(body)
            return 200, body
        start, end = (int(x) for x in headers["Range"].removeprefix("bytes=").split("-"))
        body = data[start : end + 1]
        if limit is not None:
            body = body[: limit + 1]
        self.served += len(body)
        return 206, body


def _zip_checkpoint(payload: bytes, storages: int = 8, storage_bytes: int = 2 * MIB) -> bytes:
    """A torch.save-style zip: data.pkl, version, and large raw tensor storages."""
    rng = np.random.default_rng(0)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("archive/data.pkl", payload)
        for i in range(storages):
            archive.writestr(f"archive/data/{i}", rng.integers(0, 256, storage_bytes, dtype=np.uint8).tobytes())
        archive.writestr("archive/version", "3\n")
    return buffer.getvalue()


def _legacy_checkpoint(object_pickle: bytes, tail_bytes: int = 8 * MIB) -> bytes:
    """Legacy torch.save layout: magic, protocol, sys_info and object pickles, storage keys, raw storages."""
    tail = np.random.default_rng(1).integers(0, 256, tail_bytes, dtype=np.uint8).tobytes()
    return (
        LEGACY_MAGIC
        + pickle.dumps(1001, protocol=2)
        + pickle.dumps({}, protocol=2)
        + object_pickle
        + pickle.dumps([], protocol=2)
        + tail
    )


def _serve(monkeypatch, files, **kwargs) -> FakeHub:
    fake = FakeHub(files, **kwargs)
    monkeypatch.setattr("aegis.hub._http_get", fake)
    return fake


def _codes(result) -> set[str]:
    return {f.code for f in result.findings}


@pytest.mark.claim("C26")
def test_payload_in_a_remote_zip_checkpoint_is_found_without_fetching_its_storages(monkeypatch, tmp_path, marker):
    blob = _zip_checkpoint(memo_assembled_system(marker))
    fake = _serve(monkeypatch, {"pytorch_model.bin": blob})

    result = fetch_pickle(REPO, SHA, "pytorch_model.bin")

    assert any(f.code == "dangerous_import" and "os.system" in f.message for f in result.findings), result.findings
    assert fake.served < MIB, f"fetched {fake.served} of {len(blob)} bytes"
    local = scan_pickle_file(_write(tmp_path / "local.bin", blob))
    assert _codes(result) == _codes(local)


@pytest.mark.claim("C26")
def test_clean_remote_zip_checkpoint_matches_the_local_scan(monkeypatch, tmp_path):
    blob = _zip_checkpoint(pickle.dumps({"weight": [1.0, 2.0]}, protocol=2))
    fake = _serve(monkeypatch, {"pytorch_model.bin": blob})

    result = fetch_pickle(REPO, SHA, "pytorch_model.bin")

    assert result.findings == []
    assert result.format == "zip"
    assert fake.served < MIB
    assert scan_pickle_file(_write(tmp_path / "local.bin", blob)).findings == []


@pytest.mark.claim("C26")
def test_remote_legacy_checkpoint_is_read_only_up_to_its_storages(monkeypatch, marker):
    blob = _legacy_checkpoint(memo_assembled_system(marker))
    fake = _serve(monkeypatch, {"model.pt": blob})

    result = fetch_pickle(REPO, SHA, "model.pt")

    assert result.format == "pytorch-legacy"
    assert any(f.code == "dangerous_import" for f in result.findings), result.findings
    assert fake.served < MIB, f"fetched {fake.served} of {len(blob)} bytes"


@pytest.mark.claim("C26")
def test_remote_pickle_needing_more_than_the_budget_is_reported_never_clean(monkeypatch):
    monkeypatch.setattr(hub, "MAX_REMOTE_PICKLE_BYTES", 256 * 1024)
    blob = pickle.dumps(list(range(400_000)), protocol=4)  # a clean plain pickle of about 2 MB
    fake = _serve(monkeypatch, {"model.pkl": blob})

    result = fetch_pickle(REPO, SHA, "model.pkl")

    assert result.is_suspicious
    assert "pickle_needs_download" in _codes(result)
    assert fake.served <= 256 * 1024


@pytest.mark.claim("C26")
def test_remote_zip_with_a_damaged_index_is_not_downloaded_whole(monkeypatch, marker):
    """A damaged central directory sends the local scanner to read every local header; remotely
    that would mean the whole file, so the budget stops it and the file is reported."""
    monkeypatch.setattr(hub, "MAX_REMOTE_PICKLE_BYTES", MIB)
    blob = bytearray(_zip_checkpoint(memo_assembled_system(marker)))
    eocd = blob.rfind(b"PK\x05\x06")
    blob[eocd : eocd + 4] = b"XX\x05\x06"  # no end-of-central-directory record: zipfile cannot open it
    fake = _serve(monkeypatch, {"pytorch_model.bin": bytes(blob)})

    result = fetch_pickle(REPO, SHA, "pytorch_model.bin")

    assert result.is_suspicious
    assert "pickle_needs_download" in _codes(result)
    assert fake.served <= MIB


def test_remote_pickle_on_a_server_ignoring_range_is_refused(monkeypatch, marker):
    blob = _zip_checkpoint(memo_assembled_system(marker))
    fake = _serve(monkeypatch, {"pytorch_model.bin": blob}, honour_range=False)

    result = fetch_pickle(REPO, SHA, "pytorch_model.bin")

    assert result.is_suspicious
    assert "header_unreadable" in _codes(result)
    assert fake.served < MIB


def test_remote_pickle_of_unknown_size_is_reported(monkeypatch):
    fake = _serve(monkeypatch, {"pytorch_model.bin": b"\x80\x02N."})
    fake.files = {}  # the tree listing no longer names the file

    result = fetch_pickle(REPO, SHA, "pytorch_model.bin")

    assert result.is_suspicious
    assert "pickle_needs_download" in _codes(result)


def test_scan_remote_file_routes_pickles_to_the_range_scanner(monkeypatch, marker):
    _serve(monkeypatch, {"pytorch_model.bin": _zip_checkpoint(memo_assembled_system(marker))})

    result = scan_remote_file(REPO, SHA, "pytorch_model.bin")

    assert any(f.code == "dangerous_import" for f in result.findings)


@pytest.mark.claim("C26")
def test_hf_scan_of_a_malicious_pickle_repo_is_critical(monkeypatch, marker):
    blob = _zip_checkpoint(memo_assembled_system(marker))
    fake = _serve(monkeypatch, {"pytorch_model.bin": blob})

    result = runner.invoke(app, ["scan", f"hf://{REPO}", "--format", "json"])

    outcome = json.loads(result.output)["files"][0]
    assert outcome["verdict"]["level"] == "critical", outcome
    assert result.exit_code == 1
    assert fake.served < MIB


def _write(path, data: bytes):
    path.write_bytes(data)
    return path


def _torch_checkpoint(tmp_path, legacy: bool) -> bytes:
    import torch as real_torch

    path = tmp_path / "real.pt"
    state = {"embed.weight": real_torch.zeros(1024, 1024), "head.bias": real_torch.zeros(16)}  # 4 MiB of storage
    real_torch.save(state, path, _use_new_zipfile_serialization=not legacy)
    return path.read_bytes()


@pytest.mark.claim("C26")
@pytest.mark.skipif(not __import__("aegis").TORCH_AVAILABLE, reason="PyTorch not installed")
@pytest.mark.parametrize("legacy", [False, True], ids=["zip", "legacy"])
def test_real_torch_checkpoint_is_scanned_remotely_from_a_fraction_of_its_bytes(monkeypatch, tmp_path, legacy):
    blob = _torch_checkpoint(tmp_path, legacy)
    fake = _serve(monkeypatch, {"pytorch_model.bin": blob})

    result = fetch_pickle(REPO, SHA, "pytorch_model.bin")

    assert result.findings == scan_pickle_file(_write(tmp_path / "local.bin", blob)).findings == []
    assert result.format == ("pytorch-legacy" if legacy else "zip")
    assert fake.served < len(blob) // 4, f"fetched {fake.served} of {len(blob)} bytes"


def test_remote_raw_pickle_with_text_opcodes_is_scanned(monkeypatch):
    """GLOBAL reads its module and name with readline, which the remote file serves across blocks."""
    from tests.test_pickle_bypasses import eval_global

    monkeypatch.setattr(hub, "REMOTE_BLOCK_BYTES", 8)
    _serve(monkeypatch, {"model.pkl": eval_global("1")})

    result = fetch_pickle(REPO, SHA, "model.pkl")

    assert any(f.code == "dangerous_import" and "eval" in f.message for f in result.findings), result.findings


def _remote(monkeypatch, data: bytes, **kwargs) -> hub.RemoteFile:
    fake = _serve(monkeypatch, {"f.bin": data}, **kwargs)
    remote = hub.RemoteFile(f"https://huggingface.co/{REPO}/resolve/{SHA}/f.bin", len(data), budget=1 << 20, block=4)
    remote.fake = fake
    return remote


def test_remote_file_reads_like_a_memory_map(monkeypatch):
    data = b"line one\nline two\nend"
    remote = _remote(monkeypatch, data)

    assert len(remote) == len(data)
    assert remote[0] == data[0] and remote[-1] == data[-1]
    assert remote[3:15] == data[3:15] and remote[100:200] == b""
    assert bytes(remote) == data
    assert remote.readline() == b"line one\n"
    assert remote.readline(4) == b"line"
    assert remote.read(5) == b" two\n" and remote.tell() == 18
    assert remote.read() == b"end" and remote.readline() == b""
    assert remote.seek(-3, 2) == len(data) - 3 and remote.seek(1, 1) == len(data) - 2
    assert remote.seekable() and remote.readable()
    with pytest.raises(IndexError):
        remote[len(data)]
    with pytest.raises(ValueError):
        remote[::2]


def test_remote_file_fetches_each_block_once(monkeypatch):
    remote = _remote(monkeypatch, bytes(range(64)))

    remote[0:16]
    remote[8:24]
    remote[0:24]

    assert remote.fake.served == 24
    assert remote.requests == 2


@pytest.mark.parametrize(
    ("reply", "message"),
    [((0, b"timed out"), "could not reach Hugging Face"), ((206, b"ab"), "server returned 2 bytes")],
)
def test_remote_file_failures_stop_the_scan(monkeypatch, reply, message):
    from aegis.picklescan import SourceReadStopped

    remote = hub.RemoteFile("https://huggingface.co/x", 64, budget=1 << 20, block=16)
    monkeypatch.setattr("aegis.hub._http_get", lambda url, headers=None, limit=None: reply)

    with pytest.raises(SourceReadStopped, match=message):
        remote[0:16]


def test_tree_listing_that_cannot_be_read_gives_no_size(monkeypatch):
    for reply in ((404, b""), (200, b"not json"), (200, b'{"path": "x"}')):
        monkeypatch.setattr("aegis.hub._http_get", lambda url, headers=None, limit=None, reply=reply: reply)
        assert hub._remote_file_size(REPO, SHA, "sub/model.bin") is None


def test_remote_file_in_a_subfolder_is_found_in_its_folder_listing(monkeypatch, marker):
    fake = _serve(monkeypatch, {"sub/pytorch_model.bin": _zip_checkpoint(memo_assembled_system(marker), storages=1)})

    result = fetch_pickle(REPO, SHA, "sub/pytorch_model.bin")

    assert any(f.code == "dangerous_import" for f in result.findings)
    assert any(url.endswith(f"/tree/{SHA}/sub") for url in fake.requests)


def test_empty_remote_file_is_reported(monkeypatch):
    _serve(monkeypatch, {"model.pkl": b""})

    result = fetch_pickle(REPO, SHA, "model.pkl")

    assert [f.code for f in result.findings] == ["unknown_format"]

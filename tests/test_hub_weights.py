"""Full weight scan of remote safetensors files (`aegis scan hf://... --weights full`, K6, #86).

Every tensor byte is read over HTTP range requests and judged by the same Rust scan as a local file, so
the findings are the local scan's. Files are served by a fake Hugging Face (a monkeypatched
`aegis.hub._http_get` and `aegis.hub._http_stream`) or by a real HTTP server on 127.0.0.1. No test
touches the network.
"""

from __future__ import annotations

import http.server
import json
import struct
import threading
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file
from typer.testing import CliRunner

from aegis import CORE_AVAILABLE, hub, scan_safetensors
from aegis.cli import app
from aegis.hub import scan_remote_repo, scan_safetensors_weights
from tests.test_hub_pickle import SHA
from tests.test_hub_sample import (
    REPO,
    TARGET,
    _clean,
    _data_start,
    _header,
    _random_floats,
    _safetensors,
    _serve,
)

pytestmark = pytest.mark.skipif(not CORE_AVAILABLE, reason="needs the Rust core")

runner = CliRunner()
MIB = 1 << 20
ROOT = Path(__file__).resolve().parent.parent


def _local_findings(path: Path) -> set[tuple[str, str | None]]:
    doc = json.loads(runner.invoke(app, ["scan", str(path), "--format", "json"]).stdout)
    return {(f["rule"], f["location"].get("tensor")) for f in doc["files"][0]["findings"]}


def _remote_findings(outcome: dict) -> set[tuple[str, str | None]]:
    return {(f.rule, f.location.get("tensor")) for f in outcome["findings"]}


def _full(monkeypatch, files: dict[str, bytes], **kwargs) -> tuple[dict, object]:
    fake = _serve(monkeypatch, files, **kwargs)
    outcome = next(o for o in scan_remote_repo(TARGET, weights="full") if o["format"] == "safetensors")
    return outcome, fake


def _mixed(tmp_path: Path) -> Path:
    """Clean and overwritten float tensors, tiny tensors that pool into a finding, float16 and integer ones."""
    tensors = {f"norm{i}": _random_floats(100, seed=i) for i in range(4)}
    tensors.update(
        {
            "embed": _clean(1 << 18),
            "overwritten": _random_floats(1 << 17, seed=9),
            "half": _clean(5000).astype(np.float16),
            "ids": np.arange(4096, dtype=np.int32),
            "empty": np.zeros(0, np.float32),
        }
    )
    path = tmp_path / "model.safetensors"
    save_file(tensors, path)
    return path


@pytest.mark.claim("C40")
def test_full_scan_reads_every_tensor_byte_once_and_matches_the_local_scan(monkeypatch, tmp_path):
    path = _mixed(tmp_path)
    blob = path.read_bytes()
    local = _local_findings(path)
    assert ("AEGIS-T001", "overwritten") in {(r, t) for r, t in local}, local
    assert any(t and t.startswith("pooled small") for _, t in local), "the fixture must pool tiny tensors"

    outcome, fake = _full(monkeypatch, {"model.safetensors": blob})

    assert _remote_findings(outcome) == local
    assert fake.tensor_bytes_served("model.safetensors", _data_start(blob)) == len(blob) - _data_start(blob)
    scan = outcome["weight_scan"]
    assert scan.complete and scan.fraction_read == 1.0
    assert {r.name for r in outcome["tensor_results"]} == {r.name for r in scan_safetensors(str(path))}
    assert outcome["verdict"]["level"] == "suspicious"


@pytest.mark.claim("C40")
def test_full_scan_finds_a_payload_between_the_sampled_slices(monkeypatch, tmp_path):
    """The T55 gap of the sampled scan: the full scan reads the bytes a sample skips."""
    from tests.test_threat_matrix import _payload_between_slices

    tensors = _payload_between_slices(tmp_path)
    blob = _safetensors(tmp_path, tensors)

    outcome, _ = _full(monkeypatch, {"model.safetensors": blob})

    local = _local_findings(tmp_path / "model.safetensors")
    assert any(t == "w" for _, t in local), local
    assert _remote_findings(outcome) == local
    assert outcome["verdict"]["label"] != "NO KNOWN FINDINGS IN SAMPLE"


@pytest.mark.claim("C40")
@pytest.mark.parametrize("fmt", ["gptq_int4", "awq_int4", "bnb_4bit", "fp8_e4m3"])
@pytest.mark.parametrize("payload", [0.0, 1.0], ids=["clean", "payload"])
def test_packed_tensors_get_the_packed_rule_with_the_repo_config(monkeypatch, tmp_path, fmt, payload):
    from tests.test_threat_matrix import _packed_model

    path = _packed_model(tmp_path, fmt, payload=payload)
    files = {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    local = _local_findings(path)
    assert any(rule == "AEGIS-T007" for rule, _ in local) == (payload == 1.0), local

    outcome, _ = _full(monkeypatch, files)

    assert _remote_findings(outcome) == local
    assert outcome["weight_scan"].complete


@pytest.mark.claim("C40")
@pytest.mark.parametrize("payload", [0.0, 0.01])
def test_mlx_weights_are_judged_with_their_scales_even_when_staged_apart(monkeypatch, tmp_path, payload):
    """The MLX group size comes from the `scales` sibling, so it must be in the staged file of its weight."""
    from tests.test_threat_matrix import _mlx_model

    monkeypatch.setattr(hub, "STAGE_BYTES", 4096)  # every tensor in its own staged file
    path = _mlx_model(tmp_path, payload=payload, rows=256, bits=8)
    files = {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    local = _local_findings(path)

    outcome, _ = _full(monkeypatch, files)

    assert _remote_findings(outcome) == local
    assert bool(local) == bool(payload)


@pytest.mark.claim("C40")
def test_a_file_over_the_old_64_mib_cap_is_read_whole(monkeypatch, tmp_path):
    """No byte or request cap: 68 MiB of tensor data is read in full and judged."""
    tensors = {"a": _clean(17 * MIB // 2), "b": _random_floats(17 * MIB // 2)}
    blob = _safetensors(tmp_path, tensors)

    outcome, fake = _full(monkeypatch, {"model.safetensors": blob})

    assert fake.tensor_bytes_served("model.safetensors", _data_start(blob)) == 68 * MIB
    assert ("AEGIS-T001", "b") in _remote_findings(outcome)
    assert outcome["weight_scan"].complete


def test_tensor_bytes_are_staged_in_bounded_temporary_files_that_are_deleted(monkeypatch, tmp_path):
    stage = tmp_path / "stage"
    stage.mkdir()
    monkeypatch.setattr("tempfile.tempdir", str(stage))
    monkeypatch.setattr(hub, "STAGE_BYTES", 300_000)
    tensors = {f"layer{i}": _clean(50_000, seed=i) for i in range(6)}  # 200 KB each
    blob = _safetensors(tmp_path, tensors)
    sizes: list[int] = []
    real = hub._scan_staged_file

    def spy(path, *args, **kwargs):
        sizes.append(Path(path).stat().st_size)
        return real(path, *args, **kwargs)

    monkeypatch.setattr(hub, "_scan_staged_file", spy)

    outcome, _ = _full(monkeypatch, {"model.safetensors": blob})

    assert outcome["weight_scan"].complete
    assert len(sizes) >= 3 and max(sizes) < 2 * 300_000
    assert outcome["weight_scan"].summary()["staged_bytes_max"] == max(sizes)
    assert list(stage.iterdir()) == [], "nothing is left on disk"


def test_a_tensor_larger_than_the_stage_size_is_still_scanned_whole(monkeypatch, tmp_path):
    monkeypatch.setattr(hub, "STAGE_BYTES", 1024)
    blob = _safetensors(tmp_path, {"big": _random_floats(1 << 18), "small": _clean(300)})

    outcome, _ = _full(monkeypatch, {"model.safetensors": blob})

    assert ("AEGIS-T001", "big") in _remote_findings(outcome)
    assert all(t.whole for t in outcome["weight_scan"].tensors)


def test_range_requests_are_bounded_so_memory_stays_bounded(monkeypatch, tmp_path):
    monkeypatch.setattr(hub, "FULL_CHUNK_BYTES", 64 * 1024)
    blob = _safetensors(tmp_path, {"w": _clean(1 << 18)})  # 1 MiB

    outcome, fake = _full(monkeypatch, {"model.safetensors": blob})

    data_ranges = [(s, e) for _, s, e in fake.ranges if s >= _data_start(blob)]
    assert max(e - s for s, e in data_ranges) <= 64 * 1024
    assert sum(e - s for s, e in data_ranges) == 1 << 20
    assert outcome["weight_scan"].requests == len(data_ranges)


@pytest.mark.claim("C40")
@pytest.mark.parametrize(
    "reply",
    [(200, b"whole file"), (0, b"timed out"), (206, b"short")],
    ids=["range-ignored", "network", "short-body"],
)
def test_a_range_that_cannot_be_read_is_a_finding_never_clean(monkeypatch, tmp_path, reply):
    blob = _safetensors(tmp_path, {"a": _clean(1 << 16), "b": _clean(1 << 16, seed=2)})
    fake = _serve(monkeypatch, {"model.safetensors": blob})
    serve = fake.__call__

    def failing(url, headers=None, limit=None):
        if headers and "Range" in headers:
            end = int(headers["Range"].rsplit("-", 1)[1])
            if end >= _data_start(blob) + (1 << 18):  # any range that covers part of tensor "b"
                return reply
        return serve(url, headers, limit)

    monkeypatch.setattr("aegis.hub._http_get", failing)

    outcome = next(o for o in scan_remote_repo(TARGET, weights="full") if o["format"] == "safetensors")

    assert ("AEGIS-H007", "b") in _remote_findings(outcome)
    assert outcome["verdict"]["level"] == "suspicious"
    scan = outcome["weight_scan"]
    assert not scan.complete
    assert next(t for t in scan.tensors if t.name == "b").skipped.startswith("not read")


def test_a_dropped_connection_is_retried_from_where_it_stopped(monkeypatch, tmp_path):
    blob = _safetensors(tmp_path, {"w": _clean(1 << 16)})
    _serve(monkeypatch, {"model.safetensors": blob})
    real = hub._http_stream
    calls = {"n": 0}

    def flaky(url, start, end, sink, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:  # half the range arrives, then the connection drops
            middle = (start + end) // 2
            real(url, start, middle, sink, **kwargs)
            return "could not reach Hugging Face: connection reset", None, middle
        return real(url, start, end, sink, **kwargs)

    monkeypatch.setattr(hub, "_http_stream", flaky)

    outcome = next(o for o in scan_remote_repo(TARGET, weights="full") if o["format"] == "safetensors")

    assert outcome["weight_scan"].complete, outcome["findings"]
    assert calls["n"] == 2


def _with_header(blob: bytes, mutate) -> bytes:
    header = mutate(_header(blob))
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * ((-len(raw)) % 8)
    return struct.pack("<Q", len(raw)) + raw + blob[_data_start(blob) :]


def _shift(header: dict, name: str, by: int) -> dict:
    begin, end = header[name]["data_offsets"]
    header[name]["data_offsets"] = [begin + by, end + by]
    return header


@pytest.mark.parametrize(
    ("make", "reason"),
    [
        (lambda b: b + b"\x00" * 64, "after the last tensor"),
        (lambda b: b[:-16], "shorter"),
        (lambda b: _with_header(b, lambda h: _shift(h, "b", 8)) + b"\x00" * 8, "gap or overlap"),
        (lambda b: _with_header(b, lambda h: {**h, "a": {**h["a"], "dtype": "Q4"}}), "unknown dtype"),
    ],
    ids=["trailing-bytes", "truncated", "gap", "unknown-dtype"],
)
def test_a_layout_a_local_scan_refuses_is_a_finding(monkeypatch, tmp_path, make, reason):
    blob = make(_safetensors(tmp_path, {"a": _clean(1000), "b": _clean(1000, seed=2)}))
    bad = tmp_path / "bad.safetensors"
    bad.write_bytes(blob)
    with pytest.raises(Exception):  # noqa: B017 - the local scan refuses the file outright
        scan_safetensors(str(bad))

    outcome, _ = _full(monkeypatch, {"model.safetensors": blob})

    problems = [f for f in outcome["findings"] if f.rule == "AEGIS-H007"]
    assert problems and any(reason in f.message for f in problems), [f.message for f in problems]
    assert outcome["verdict"]["level"] == "suspicious"
    assert not outcome["weight_scan"].complete


def test_not_enough_free_disk_space_is_a_finding_never_skipped(monkeypatch, tmp_path):
    import shutil
    from collections import namedtuple

    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda path: usage(1 << 40, 1 << 40, 1024))
    blob = _safetensors(tmp_path, {"w": _clean(1 << 16)})

    outcome, _ = _full(monkeypatch, {"model.safetensors": blob})

    assert any("disk" in f.message for f in outcome["findings"] if f.rule == "AEGIS-H007")
    assert not outcome["weight_scan"].complete and outcome["verdict"]["level"] == "suspicious"


def test_a_config_that_cannot_be_read_is_a_finding(monkeypatch, tmp_path):
    from tests.test_threat_matrix import _packed_model

    path = _packed_model(tmp_path, "gptq_int4")
    files = {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    fake = _serve(monkeypatch, files)
    serve = fake.__call__
    monkeypatch.setattr(
        "aegis.hub._http_get",
        lambda url, headers=None, limit=None: (
            (500, b"") if url.endswith("quantize_config.json") else serve(url, headers, limit)
        ),
    )
    assert path.exists()

    outcome = next(o for o in scan_remote_repo(TARGET, weights="full") if o["format"] == "safetensors")

    assert any("quantize_config.json" in f.message for f in outcome["findings"] if f.rule == "AEGIS-H007")
    assert outcome["verdict"]["level"] == "suspicious"


def test_full_scan_needs_the_rust_core(monkeypatch, tmp_path):
    import aegis

    blob = _safetensors(tmp_path, {"w": _clean(100)})
    _serve(monkeypatch, {"model.safetensors": blob})
    monkeypatch.setattr(aegis, "scan_safetensors", None)

    with pytest.raises(hub.HubError, match="Rust core"):
        scan_safetensors_weights(REPO, SHA, "model.safetensors", _header(blob), _data_start(blob) - 8)


# --- CLI ---------------------------------------------------------------------------------------


@pytest.mark.claim("C40")
def test_cli_full_scan_of_a_clean_file_says_every_byte_was_read(monkeypatch, tmp_path):
    import jsonschema

    _serve(monkeypatch, {"model.safetensors": _safetensors(tmp_path, {"w": _clean(1 << 16)})})

    res = runner.invoke(app, ["scan", TARGET, "--weights", "full", "--format", "json"])
    text = runner.invoke(app, ["scan", TARGET, "--weights", "full"])

    assert res.exit_code == 0, res.stdout
    doc = json.loads(res.stdout)
    schema = json.loads((ROOT / "docs" / "schema" / "findings-v1.schema.json").read_text())
    jsonschema.Draft202012Validator(schema, format_checker=jsonschema.Draft202012Validator.FORMAT_CHECKER).validate(doc)
    entry = next(f for f in doc["files"] if f["format"] == "safetensors")
    scan = entry["weight_scan"]
    assert scan["mode"] == "full" and scan["complete"] is True
    assert scan["bytes_read"] == scan["tensor_bytes"] == 1 << 18 and scan["fraction_read"] == 1
    assert entry["verdict"]["label"] == "NO KNOWN FINDINGS"
    assert "read in full" in entry["verdict"]["next_step"]
    assert entry["tensors"][0]["fraction_read"] == 1 and entry["tensors"][0]["entropy"] > 0
    out = " ".join(text.stdout.split())
    assert text.exit_code == 0
    assert "Full weight scan" in out and "100%" in out and "temporary" in out
    assert "IN SAMPLE" not in out and "Header-only" not in out


def test_cli_full_scan_with_a_finding_exits_1(monkeypatch, tmp_path):
    _serve(monkeypatch, {"model.safetensors": _safetensors(tmp_path, {"w": _random_floats(1 << 16)})})

    res = runner.invoke(app, ["scan", TARGET, "--weights", "full"])

    assert res.exit_code == 1
    assert "SUSPICIOUS" in res.stdout and "w" in res.stdout


@pytest.mark.claim("C23")
@pytest.mark.parametrize("args", [[], ["--weights", "none"]], ids=["default", "none"])
def test_by_default_no_tensor_byte_is_fetched(monkeypatch, tmp_path, args):
    blob = _safetensors(tmp_path, {"w": _clean(1 << 16)})
    fake = _serve(monkeypatch, {"model.safetensors": blob})

    res = runner.invoke(app, ["scan", TARGET, "--format", "json", *args])

    assert res.exit_code == 0
    assert fake.tensor_bytes_served("model.safetensors", _data_start(blob)) == 0
    entry = next(f for f in json.loads(res.stdout)["files"] if f["format"] == "safetensors")
    assert "weight_scan" not in entry
    assert entry["verdict"]["next_step"].startswith("Header-only inspection")


def test_an_unknown_weights_mode_is_an_error(monkeypatch, tmp_path):
    _serve(monkeypatch, {"model.safetensors": _safetensors(tmp_path, {"w": _clean(100)})})
    res = runner.invoke(app, ["scan", TARGET, "--weights", "some"])
    assert res.exit_code == 2


def test_gguf_weights_are_not_read_and_the_report_says_so(monkeypatch):
    from tests.test_model_formats import gguf_bytes

    _serve(monkeypatch, {"model.gguf": gguf_bytes([("general.name", "clean")], [])})

    res = runner.invoke(app, ["scan", TARGET, "--weights", "full", "--format", "json"])

    entry = next(f for f in json.loads(res.stdout)["files"] if f["format"] == "gguf")
    assert "weight_scan" not in entry
    assert entry["verdict"]["next_step"].startswith("Header-only inspection")
    text = runner.invoke(app, ["scan", TARGET, "--weights", "full"])
    assert "GGUF weights are not read remotely" in " ".join(text.stdout.split())


# --- Over a real HTTP server -------------------------------------------------------------------


class _Server(http.server.ThreadingHTTPServer):
    request_queue_size = 64
    daemon_threads = True


def _serve_http(blob: bytes, honour_range: bool = True):
    """A server on 127.0.0.1 that answers the API, redirects /resolve/ to /cdn/ as huggingface.co does, and
    serves ranges there over kept-alive connections. Returns (server, base url, stats)."""
    api = json.dumps({"sha": SHA, "siblings": [{"rfilename": "model.safetensors"}]}).encode()
    tree = json.dumps([{"type": "file", "path": "model.safetensors", "size": len(blob)}]).encode()
    stats = {"served": 0, "connections": set(), "redirects": 0}
    lock = threading.Lock()

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send(self, status, body, headers=()):
            self.send_response(status)
            for key, value in headers:
                self.send_header(key, value)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            with lock:
                stats["connections"].add(self.client_address)
            if "/api/models/" in self.path:
                self._send(200, tree if "/tree/" in self.path else api)
                return
            if "/resolve/" in self.path:
                with lock:
                    stats["redirects"] += 1
                self._send(302, b"", [("Location", "/cdn/model.safetensors?signed=1")])
                return
            if not honour_range or "Range" not in self.headers:
                self._send(200, blob)
                return
            start, end = (int(x) for x in self.headers["Range"].removeprefix("bytes=").split("-"))
            body = blob[start : end + 1]
            with lock:
                stats["served"] += len(body)
            self._send(206, body, [("Content-Range", f"bytes {start}-{start + len(body) - 1}/{len(blob)}")])

        def log_message(self, *args):
            pass

    server = _Server(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}", stats


def _point_at(monkeypatch, base: str) -> None:
    real_get = hub._http_get
    monkeypatch.setattr(
        "aegis.hub._http_get",
        lambda url, headers=None, limit=None: real_get(url.replace("https://huggingface.co", base), headers, limit),
    )
    monkeypatch.setattr(hub, "HF_ENDPOINT", base)


@pytest.mark.claim("C40")
def test_full_scan_over_a_real_http_server_follows_the_redirect_and_reuses_connections(monkeypatch, tmp_path):
    monkeypatch.setattr(hub, "FULL_CHUNK_BYTES", 64 * 1024)
    blob = _safetensors(tmp_path, {"clean": _clean(1 << 18), "bad": _random_floats(1 << 18)})
    server, base, stats = _serve_http(blob)
    _point_at(monkeypatch, base)
    try:
        outcome = next(o for o in scan_remote_repo(TARGET, weights="full") if o["format"] == "safetensors")
    finally:
        server.shutdown()
        server.server_close()

    local = tmp_path / "model.safetensors"
    assert _remote_findings(outcome) == _local_findings(local)
    assert ("AEGIS-T001", "bad") in _remote_findings(outcome)
    assert outcome["weight_scan"].complete
    tensor_bytes = len(blob) - _data_start(blob)
    assert stats["served"] >= tensor_bytes
    requests = outcome["weight_scan"].requests
    assert requests == tensor_bytes // (64 * 1024)
    # The header's two requests go through urllib, which follows the redirect itself; the tensor reads
    # resolve it once for the file, not once per range or per connection.
    assert stats["redirects"] == 2 + 1
    assert len(stats["connections"]) <= 2 * hub.FULL_FETCH_WORKERS + 4, "connections are kept alive"


def test_a_server_that_ignores_range_is_a_finding_over_real_http(monkeypatch, tmp_path):
    blob = _safetensors(tmp_path, {"w": _clean(1 << 16)})
    server, base, _ = _serve_http(blob, honour_range=False)
    _point_at(monkeypatch, base)
    try:
        result = scan_safetensors_weights(REPO, SHA, "model.safetensors", _header(blob), _data_start(blob) - 8)
    finally:
        server.shutdown()
        server.server_close()

    assert not result.complete
    assert any("range" in f.message.lower() for f in result.findings)


def test_the_stream_gateway_reports_an_unreachable_host():
    error, total, offset = hub._http_stream("http://127.0.0.1:9/model.safetensors", 0, 10, lambda o, d: None)
    assert error.startswith("could not reach") and total is None and offset == 0


def test_tensors_next_to_each_other_are_read_in_one_request(monkeypatch, tmp_path):
    """Many small layers cost one range request, not one each; tiny pooled tensors are staged apart."""
    tensors = {f"layer{i:02}": _clean(1000, seed=i) for i in range(50)}
    blob = _safetensors(tmp_path, tensors)

    outcome, fake = _full(monkeypatch, {"model.safetensors": blob})

    assert outcome["weight_scan"].complete
    assert outcome["weight_scan"].requests == 1
    assert fake.tensor_bytes_served("model.safetensors", _data_start(blob)) == 50 * 4000

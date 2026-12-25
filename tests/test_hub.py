"""Tests for remote model scanning via HTTP range requests (aegis.hub).

Every test replaces `aegis.hub._http_get` with a fake (monkeypatch). No test touches the network.
"""

import http.server
import json
import struct
import threading
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file
from typer.testing import CliRunner

from aegis import hub
from aegis.cli import app
from aegis.formatscan import scan_safetensors_header
from aegis.hub import (
    _http_get,
    fetch_gguf_header,
    fetch_safetensors_header,
    resolve,
    scan_remote_file,
    scan_remote_repo,
)
from tests.test_model_formats import SSTI_TEMPLATE, gguf_bytes


def _weights(n=1024):
    return np.random.default_rng(42).normal(0, 0.02, n).astype(np.float32)


def test_resolve_pins_revision_to_commit_sha(monkeypatch):
    """resolve() calls the HF API and pins the revision to the commit SHA."""
    expected_sha = "9e2c81d85642a8b38914b1021481a79d01234567"
    api_payload = {
        "sha": expected_sha,
        "siblings": [{"rfilename": "model.safetensors"}, {"rfilename": "config.json"}],
    }

    def fake_get(url, headers=None, limit=None):
        assert "api/models/test-org/test-model/revision/main" in url
        return 200, json.dumps(api_payload).encode("utf-8")

    monkeypatch.setattr("aegis.hub._http_get", fake_get)

    info = resolve("test-org/test-model", revision="main")
    assert info.sha == expected_sha
    assert "model.safetensors" in info.files
    assert info.repo == "test-org/test-model"


def test_resolve_raises_on_http_error(monkeypatch):
    """resolve() raises ValueError when the Hugging Face API returns non-200."""
    monkeypatch.setattr("aegis.hub._http_get", lambda url, headers=None, limit=None: (404, b"Not Found"))
    with pytest.raises(ValueError, match="Hugging Face API returned status 404"):
        resolve("nonexistent/model")

    monkeypatch.setattr("aegis.hub._http_get", lambda url, headers=None, limit=None: (500, b"Server Error"))
    with pytest.raises(ValueError, match="Hugging Face API returned status 500"):
        resolve("test-org/model")

    monkeypatch.setattr("aegis.hub._http_get", lambda url, headers=None, limit=None: (200, b"not-json"))
    with pytest.raises(ValueError, match="invalid JSON response"):
        resolve("test-org/model")


def test_resolve_raises_clean_message_on_network_error(monkeypatch):
    """resolve() raises clean 'could not reach Hugging Face' on network failure (status 0)."""
    monkeypatch.setattr(
        "aegis.hub._http_get",
        lambda url, headers=None, limit=None: (0, b"connection timed out"),
    )
    with pytest.raises(ValueError, match="could not reach Hugging Face: connection timed out"):
        resolve("test-org/model")


@pytest.mark.claim("C23")
def test_safetensors_header_is_fetched_with_two_range_requests(monkeypatch, tmp_path):
    """Assert exactly the Range: bytes=0-7 request and then the header-range request, and nothing else."""
    test_file = tmp_path / "model.safetensors"
    save_file({"w": _weights()}, test_file, metadata={"tag": "safe"})
    file_bytes = test_file.read_bytes()
    (header_len,) = struct.unpack("<Q", file_bytes[:8])

    calls = []

    def fake_get(url, headers=None, limit=None):
        headers = headers or {}
        range_header = headers.get("Range")
        calls.append((url, range_header))
        if range_header == "bytes=0-7":
            return 206, file_bytes[:8]
        if range_header == f"bytes=8-{7 + header_len}":
            return 206, file_bytes[8 : 8 + header_len]
        pytest.fail(f"Unexpected Range request: {range_header}")

    monkeypatch.setattr("aegis.hub._http_get", fake_get)

    result = fetch_safetensors_header("test-org/model", "abc1234", "model.safetensors")
    assert len(calls) == 2
    assert calls[0][1] == "bytes=0-7"
    assert calls[1][1] == f"bytes=8-{7 + header_len}"
    assert result.header_bytes == header_len
    assert not result.is_suspicious


@pytest.mark.claim("C24")
def test_oversized_header_length_is_refused_without_fetching(monkeypatch):
    """Length field 2^40. Expect a finding and no second request."""
    calls = []
    oversized_length = 1 << 40

    def fake_get(url, headers=None, limit=None):
        headers = headers or {}
        calls.append((url, headers.get("Range")))
        return 206, struct.pack("<Q", oversized_length)

    monkeypatch.setattr("aegis.hub._http_get", fake_get)

    result = fetch_safetensors_header("test-org/model", "abc1234", "model.safetensors")
    assert len(calls) == 1
    assert calls[0][1] == "bytes=0-7"
    assert result.is_suspicious
    assert any("exceeds 100 MB" in f.message for f in result.findings)
    assert any(f.channel == "header_unreadable" for f in result.findings)


def test_zero_header_length_is_refused_without_fetching(monkeypatch):
    """Length field 0. Expect a finding and no second request."""
    calls = []

    def fake_get(url, headers=None, limit=None):
        headers = headers or {}
        calls.append((url, headers.get("Range")))
        return 206, struct.pack("<Q", 0)

    monkeypatch.setattr("aegis.hub._http_get", fake_get)

    result = fetch_safetensors_header("test-org/model", "abc1234", "model.safetensors")
    assert len(calls) == 1
    assert calls[0][1] == "bytes=0-7"
    assert result.is_suspicious
    assert any("header length is 0" in f.message for f in result.findings)
    assert any(f.channel == "header_unreadable" for f in result.findings)


@pytest.mark.claim("C25")
def test_safetensors_server_ignoring_range_is_refused(monkeypatch):
    """Server that answers 200 instead of 206 is flagged as not supporting range requests."""
    calls = []

    def fake_get(url, headers=None, limit=None):
        calls.append((url, limit))
        return 200, b"this-is-a-full-file-not-range"

    monkeypatch.setattr("aegis.hub._http_get", fake_get)

    result = fetch_safetensors_header("test-org/model", "abc1234", "model.safetensors")
    assert len(calls) == 1
    assert calls[0][1] == 8
    assert result.is_suspicious
    assert any("range requests not supported" in f.message.lower() for f in result.findings)


def test_metadata_payload_found_remotely_matches_local_scan(monkeypatch, tmp_path):
    """The same file scanned locally and through the fake hub gives the same header findings."""
    test_file = tmp_path / "payload.safetensors"
    save_file({"w": _weights()}, test_file, metadata={"hidden_note": "X" * 15000})

    local_result = scan_safetensors_header(test_file)
    assert local_result.is_suspicious

    file_bytes = test_file.read_bytes()
    (header_len,) = struct.unpack("<Q", file_bytes[:8])

    def fake_get(url, headers=None, limit=None):
        headers = headers or {}
        range_header = headers.get("Range")
        if range_header == "bytes=0-7":
            return 206, file_bytes[:8]
        if range_header == f"bytes=8-{7 + header_len}":
            return 206, file_bytes[8 : 8 + header_len]
        return 404, b""

    monkeypatch.setattr("aegis.hub._http_get", fake_get)

    remote_result = fetch_safetensors_header("test-org/model", "abc1234", "payload.safetensors")
    assert remote_result.is_suspicious
    assert len(remote_result.findings) == len(local_result.findings)
    assert remote_result.findings[0].channel == local_result.findings[0].channel
    assert remote_result.findings[0].where == local_result.findings[0].where
    assert remote_result.findings[0].message == local_result.findings[0].message


def test_leaked_token_in_remote_metadata_is_masked(monkeypatch, tmp_path):
    """Leaked credentials in remote metadata are detected and masked in findings."""
    raw_token = "hf_0123456789abcdef0123456789abcdef01"  # noqa: S105
    test_file = tmp_path / "leaked.safetensors"
    save_file({"w": _weights()}, test_file, metadata={"api_key": raw_token})
    file_bytes = test_file.read_bytes()
    (header_len,) = struct.unpack("<Q", file_bytes[:8])

    def fake_get(url, headers=None, limit=None):
        headers = headers or {}
        range_header = headers.get("Range")
        if range_header == "bytes=0-7":
            return 206, file_bytes[:8]
        if range_header == f"bytes=8-{7 + header_len}":
            return 206, file_bytes[8 : 8 + header_len]
        return 404, b""

    monkeypatch.setattr("aegis.hub._http_get", fake_get)

    result = fetch_safetensors_header("test-org/model", "abc1234", "leaked.safetensors")
    assert result.is_suspicious
    secret_findings = [f for f in result.findings if f.channel == "secret"]
    assert len(secret_findings) == 1
    msg = secret_findings[0].message
    assert "Hugging Face token in metadata" in msg
    assert raw_token not in msg  # plaintext token must never be exposed
    assert "hf_" in msg


def test_trust_remote_code_repo_gets_a_finding(monkeypatch):
    """Repositories with .py files or auto_map in config.json receive a trust_remote_code finding."""
    # Case 1: Repo has Python files
    api_payload_py = {
        "sha": "1234567890abcdef1234567890abcdef12345678",
        "siblings": [{"rfilename": "model.safetensors"}, {"rfilename": "modeling_custom.py"}],
    }

    def fake_get_py(url, headers=None, limit=None):
        return 200, json.dumps(api_payload_py).encode("utf-8")

    monkeypatch.setattr("aegis.hub._http_get", fake_get_py)
    info_py = resolve("test-org/custom-model", revision="main")
    assert len(info_py.findings) == 1
    assert info_py.findings[0].code == "trust_remote_code"
    assert info_py.findings[0].rule == "AEGIS-H005"
    assert "custom Python code" in info_py.findings[0].message

    # Case 2: config.json has auto_map entry
    api_payload_automap = {
        "sha": "abcdef1234567890abcdef1234567890abcdef12",
        "siblings": [{"rfilename": "model.safetensors"}, {"rfilename": "config.json"}],
        "config": {"auto_map": {"AutoModel": "modeling_remote.RemoteModel"}},
    }

    def fake_get_automap(url, headers=None, limit=None):
        return 200, json.dumps(api_payload_automap).encode("utf-8")

    monkeypatch.setattr("aegis.hub._http_get", fake_get_automap)
    info_automap = resolve("test-org/automap-model", revision="main")
    assert len(info_automap.findings) == 1
    assert info_automap.findings[0].code == "trust_remote_code"
    assert info_automap.findings[0].rule == "AEGIS-H005"


def test_network_error_status_zero_gets_own_message(monkeypatch):
    """A network failure (status 0) must report 'could not reach Hugging Face', not 'range not supported'."""
    monkeypatch.setattr("aegis.hub._http_get", lambda url, headers=None, limit=None: (0, b"connection timed out"))
    result = fetch_safetensors_header("test-org/model", "abc", "model.safetensors")
    assert result.is_suspicious
    assert any(f.channel == "header_unreadable" for f in result.findings)
    msgs = [f.message for f in result.findings]
    assert any("could not reach Hugging Face" in m for m in msgs), f"Expected 'could not reach Hugging Face' in: {msgs}"
    assert not any("range requests not supported" in m for m in msgs), (
        "Status-0 must not say 'range requests not supported'"
    )


def test_invalid_json_header_gives_finding(monkeypatch):
    """A header with valid length but invalid JSON must return a finding, not raise."""
    invalid_json = b"{this is not valid json"
    header_len = len(invalid_json)

    def fake_get(url, headers=None, limit=None):
        headers = headers or {}
        rng = headers.get("Range", "")
        if rng == "bytes=0-7":
            return 206, struct.pack("<Q", header_len)
        if rng == f"bytes=8-{7 + header_len}":
            return 206, invalid_json
        return 404, b""

    monkeypatch.setattr("aegis.hub._http_get", fake_get)
    result = fetch_safetensors_header("test-org/model", "abc", "model.safetensors")
    assert result.is_suspicious
    assert any(f.channel == "header_unreadable" for f in result.findings)


def test_invalid_utf8_header_gives_finding(monkeypatch):
    """A header with invalid UTF-8 bytes must return a finding, not raise UnicodeDecodeError."""
    bad_utf8 = b"\x80\x81\x82\x83\x84\x85\x86\x87"
    header_len = len(bad_utf8)

    def fake_get(url, headers=None, limit=None):
        headers = headers or {}
        rng = headers.get("Range", "")
        if rng == "bytes=0-7":
            return 206, struct.pack("<Q", header_len)
        if rng == f"bytes=8-{7 + header_len}":
            return 206, bad_utf8
        return 404, b""

    monkeypatch.setattr("aegis.hub._http_get", fake_get)
    result = fetch_safetensors_header("test-org/model", "abc", "model.safetensors")
    assert result.is_suspicious
    assert any(f.channel == "header_unreadable" for f in result.findings)


def test_non_object_json_header_gives_finding(monkeypatch):
    """A header that parses as valid JSON but is not an object (e.g. a list) returns a finding."""
    json_list = b"[1, 2, 3, 4]"
    header_len = len(json_list)

    def fake_get(url, headers=None, limit=None):
        headers = headers or {}
        rng = headers.get("Range", "")
        if rng == "bytes=0-7":
            return 206, struct.pack("<Q", header_len)
        if rng == f"bytes=8-{7 + header_len}":
            return 206, json_list
        return 404, b""

    monkeypatch.setattr("aegis.hub._http_get", fake_get)
    result = fetch_safetensors_header("test-org/model", "abc", "model.safetensors")
    assert result.is_suspicious
    assert any(f.channel == "header_unreadable" for f in result.findings)
    assert any("not a JSON object" in f.message for f in result.findings)


def test_fetch_safetensors_header_prefix_error(monkeypatch):
    """fetch_safetensors_header reports failure if prefix fetch fails or is truncated."""
    # Sub-case A: Non-206 status
    monkeypatch.setattr("aegis.hub._http_get", lambda url, headers=None, limit=None: (500, b""))
    result = fetch_safetensors_header("test-org/model", "abc", "model.safetensors")
    assert result.is_suspicious
    assert any(f.channel == "header_unreadable" for f in result.findings)
    assert any("not supported" in f.message for f in result.findings)

    # Sub-case B: 206 status but truncated length prefix (< 8 bytes)
    monkeypatch.setattr("aegis.hub._http_get", lambda url, headers=None, limit=None: (206, b"1234"))
    result_truncated = fetch_safetensors_header("test-org/model", "abc", "model.safetensors")
    assert result_truncated.is_suspicious
    assert any("failed to read safetensors header length prefix" in f.message for f in result_truncated.findings)


def test_fetch_safetensors_header_body_error(monkeypatch):
    """fetch_safetensors_header reports failure if header bytes fetch fails or is truncated."""

    # Sub-case A: Non-206 status for header bytes
    def fake_get_500(url, headers=None, limit=None):
        headers = headers or {}
        if headers.get("Range") == "bytes=0-7":
            return 206, struct.pack("<Q", 500)
        return 500, b"server error"

    monkeypatch.setattr("aegis.hub._http_get", fake_get_500)
    result_500 = fetch_safetensors_header("test-org/model", "abc", "model.safetensors")
    assert result_500.is_suspicious
    assert any("not supported for header bytes (status 500)" in f.message for f in result_500.findings)

    # Sub-case B: Status 0 (network error) for header bytes
    def fake_get_0(url, headers=None, limit=None):
        headers = headers or {}
        if headers.get("Range") == "bytes=0-7":
            return 206, struct.pack("<Q", 500)
        return 0, b"dropped connection"

    monkeypatch.setattr("aegis.hub._http_get", fake_get_0)
    result_0 = fetch_safetensors_header("test-org/model", "abc", "model.safetensors")
    assert result_0.is_suspicious
    assert any("could not reach Hugging Face: dropped connection" in f.message for f in result_0.findings)

    # Sub-case C: Truncated header bytes (fewer than expected)
    def fake_get_trunc(url, headers=None, limit=None):
        headers = headers or {}
        if headers.get("Range") == "bytes=0-7":
            return 206, struct.pack("<Q", 500)
        return 206, b"only-10-bytes"

    monkeypatch.setattr("aegis.hub._http_get", fake_get_trunc)
    result_trunc = fetch_safetensors_header("test-org/model", "abc", "model.safetensors")
    assert result_trunc.is_suspicious
    assert any("failed to read complete safetensors header bytes" in f.message for f in result_trunc.findings)


def test_scan_remote_file_safetensors_and_other(monkeypatch, tmp_path):
    """scan_remote_file routes safetensors to range fetch and leaves unrecognized files clean."""
    test_file = tmp_path / "model.safetensors"
    save_file({"w": _weights()}, test_file)
    file_bytes = test_file.read_bytes()
    (header_len,) = struct.unpack("<Q", file_bytes[:8])

    def fake_get(url, headers=None, limit=None):
        headers = headers or {}
        range_header = headers.get("Range")
        if range_header == "bytes=0-7":
            return 206, file_bytes[:8]
        if range_header == f"bytes=8-{7 + header_len}":
            return 206, file_bytes[8 : 8 + header_len]
        return 404, b""

    monkeypatch.setattr("aegis.hub._http_get", fake_get)

    result_st = scan_remote_file("test-org/model", "abc", "model.safetensors")
    assert not result_st.is_suspicious

    result_other = scan_remote_file("test-org/model", "abc", "README.md")
    assert not result_other.is_suspicious

    result_onnx = scan_remote_file("test-org/model", "abc", "model.onnx")
    assert result_onnx.is_suspicious
    assert any(f.channel == "hub_uninspected_format" for f in result_onnx.findings)

    from aegis.hub import parse_hf_target

    repo, rev = parse_hf_target("hf://test-org/test-repo@v1.0")
    assert repo == "test-org/test-repo"
    assert rev == "v1.0"


def test_http_get_local_server():
    """Verify _http_get execution against a real local socket (no external network)."""

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/ok":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"hello-hub")
            else:
                self.send_response(404)
                self.end_headers()
                self.wfile.write(b"not-found")

        def log_message(self, format, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_port
    thread = threading.Thread(target=server.handle_request)
    thread.start()

    status, body = _http_get(f"http://127.0.0.1:{port}/ok")
    assert status == 200
    assert body == b"hello-hub"

    thread2 = threading.Thread(target=server.handle_request)
    thread2.start()
    status404, body404 = _http_get(f"http://127.0.0.1:{port}/missing", limit=10)
    assert status404 == 404
    assert body404 == b"not-found"
    server.server_close()


def test_http_get_url_error():
    """Verify _http_get returns status 0 on network/socket connection errors."""
    # Connecting to an unbound local port triggers URLError
    status, body = _http_get("http://127.0.0.1:1")
    assert status == 0
    assert len(body) > 0


def test_http_get_read_stall_mid_body():
    """Verify _http_get catches read timeouts and stalled servers without raising unhandled exceptions."""
    import time

    class StallHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(206)
            self.send_header("Content-Range", "bytes 0-7/100")
            self.send_header("Content-Length", "8")
            self.end_headers()
            self.wfile.write(b"x")
            self.wfile.flush()
            time.sleep(0.3)

        def log_message(self, format, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), StallHandler)
    port = server.server_port
    thread = threading.Thread(target=server.handle_request)
    thread.start()

    # Pass short timeout so test finishes in <0.2s
    status, body = _http_get(f"http://127.0.0.1:{port}/stall", limit=8, timeout=0.1)
    assert status == 0
    assert len(body) > 0
    server.server_close()
    thread.join()


def _range_response(data: bytes, headers: dict | None) -> tuple[int, bytes]:
    range_hdr = (headers or {}).get("Range")
    if range_hdr and range_hdr.startswith("bytes="):
        s, _, e = range_hdr[6:].partition("-")
        return 206, data[int(s) : int(e) + 1 if e else None]
    return 200, data


@pytest.mark.claim("C27")
def test_gguf_template_injection_found_from_header_only(monkeypatch):
    """Chat template injection in a GGUF header is detected using only range requests."""
    gguf_raw = gguf_bytes([("tokenizer.chat_template", SSTI_TEMPLATE)], [])
    monkeypatch.setattr("aegis.hub._http_get", lambda url, headers=None, limit=None: _range_response(gguf_raw, headers))

    result = fetch_gguf_header("org/model", "sha123", "model.gguf")
    assert result.is_suspicious and result.is_critical
    assert any(f.code == "gguf_template" and f.severity == "CRITICAL" for f in result.findings)
    assert any("CVE-2024-34359" in f.message for f in result.findings)


@pytest.mark.claim("C27")
def test_gguf_header_growth_stops_at_cap(monkeypatch):
    """Range requests grow until reaching the 64 MB cap and refuse to fetch further."""
    calls = []
    truncated = b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", 100_000_000)

    def fake_get(url, headers=None, limit=None):
        range_hdr = (headers or {}).get("Range", "")
        calls.append(range_hdr)
        parts = range_hdr[6:].split("-") if range_hdr.startswith("bytes=") else [0, len(truncated) - 1]
        start, end = int(parts[0]), int(parts[1])
        size = end - start + 1
        prefix = truncated[start : end + 1] if start < len(truncated) else b""
        return 206, prefix + b"\x00" * (size - len(prefix))

    monkeypatch.setattr("aegis.hub._http_get", fake_get)
    result = fetch_gguf_header("org/model", "sha123", "huge.gguf")
    assert result.is_suspicious
    assert any(f.code == "gguf_malformed" and "64 MB" in f.message for f in result.findings)
    assert any(f"-{hub.MAX_GGUF_HEADER_BYTES - 1}" in c for c in calls)


def test_gguf_network_error_and_range_ignore(monkeypatch):
    """Network failure and servers ignoring Range header on GGUF return header_unreadable."""
    monkeypatch.setattr("aegis.hub._http_get", lambda url, headers=None, limit=None: (0, b"connection refused"))
    res_net = fetch_gguf_header("org/model", "sha123", "model.gguf")
    assert res_net.is_suspicious
    assert any(f.code == "header_unreadable" and "could not reach Hugging Face" in f.message for f in res_net.findings)

    monkeypatch.setattr("aegis.hub._http_get", lambda url, headers=None, limit=None: (200, b"full-body"))
    res_200 = fetch_gguf_header("org/model", "sha123", "model.gguf")
    assert res_200.is_suspicious
    assert any(f.code == "header_unreadable" and "not supported" in f.message for f in res_200.findings)


def test_gguf_malformed_and_eof_handling(monkeypatch):
    """Non-GGUF files, premature EOF, and truncated chunk are caught and flagged without growing."""
    monkeypatch.setattr("aegis.hub._http_get", lambda url, headers=None, limit=None: (206, b"NOT_GGUF_DATA"))
    assert fetch_gguf_header("org/model", "sha123", "bad.gguf").is_suspicious

    monkeypatch.setattr("aegis.hub._http_get", lambda url, headers=None, limit=None: (500, b""))
    assert fetch_gguf_header("org/model", "sha123", "err.gguf").is_suspicious

    # Chunk shorter than fetch_size with truncated error
    truncated_header = b"GGUF" + struct.pack("<IQQ", 3, 0, 100)
    monkeypatch.setattr("aegis.hub._http_get", lambda url, headers=None, limit=None: (206, truncated_header))
    assert fetch_gguf_header("org/model", "sha123", "short.gguf").is_suspicious


@pytest.mark.claim("C28")
def test_cli_hf_scan_json_validates_against_schema(monkeypatch):
    """CLI scan of a hf:// repository outputs valid JSON conforming to findings-v1.schema.json."""
    import jsonschema

    runner = CliRunner()
    root = Path(__file__).resolve().parent.parent
    schema_path = root / "docs" / "schema" / "findings-v1.schema.json"
    findings_schema = json.loads(schema_path.read_text(encoding="utf-8"))

    st_bytes = struct.pack("<Q", 2) + b"{}"
    gguf_raw = gguf_bytes([("tokenizer.chat_template", SSTI_TEMPLATE)], [])
    api_payload = {
        "sha": "1234567890abcdef1234567890abcdef12345678",
        "siblings": [
            {"rfilename": "model.safetensors"},
            {"rfilename": "model.gguf"},
            {"rfilename": "pytorch_model.bin"},
            {"rfilename": "modeling_custom.py"},
        ],
    }

    def fake_get(url, headers=None, limit=None):
        if "api/models" in url:
            return 200, json.dumps(api_payload).encode("utf-8")
        if "model.safetensors" in url:
            return _range_response(st_bytes, headers)
        if "model.gguf" in url:
            return _range_response(gguf_raw, headers)
        if "pytorch_model.bin" in url:
            return 200, b"pickle-binary"
        return 404, b""

    monkeypatch.setattr("aegis.hub._http_get", fake_get)
    res = runner.invoke(app, ["scan", "hf://test-org/full-repo", "--format", "json"])
    assert res.exit_code == 1
    doc = json.loads(res.stdout)

    validator = jsonschema.Draft202012Validator(
        findings_schema, format_checker=jsonschema.Draft202012Validator.FORMAT_CHECKER
    )
    validator.validate(doc)
    assert doc["max_severity"] == "critical"
    file_paths = [f["path"] for f in doc["files"]]
    assert any("model.safetensors" in p for p in file_paths)
    assert any("model.gguf" in p for p in file_paths)
    assert any("pytorch_model.bin" in p for p in file_paths)


@pytest.mark.claim("C28")
def test_cli_hf_scan_text_modes(monkeypatch):
    """Text output renders cleanly for remote safetensors, GGUF, pickle, uninspected formats, and repo findings."""
    runner = CliRunner()
    st_bytes = struct.pack("<Q", 2) + b"{}"
    gguf_raw = gguf_bytes([("general.name", "clean")], [])
    api_payload = {
        "sha": "1234567890abcdef1234567890abcdef12345678",
        "siblings": [
            {"rfilename": "model.safetensors"},
            {"rfilename": "model.gguf"},
            {"rfilename": "pytorch_model.bin"},
            {"rfilename": "model.onnx"},
            {"rfilename": "modeling_custom.py"},
        ],
    }

    def fake_get(url, headers=None, limit=None):
        if "api/models" in url:
            return 200, json.dumps(api_payload).encode("utf-8")
        if "model.safetensors" in url:
            return _range_response(st_bytes, headers)
        if "model.gguf" in url:
            return _range_response(gguf_raw, headers)
        return 404, b""

    monkeypatch.setattr("aegis.hub._http_get", fake_get)

    res = runner.invoke(app, ["scan", "hf://test-org/multi-repo"])
    assert res.exit_code == 1
    assert "Header-only remote inspection (weights not downloaded)" in res.stdout
    assert "model.safetensors" in res.stdout
    assert "model.gguf" in res.stdout
    assert "pytorch_model.bin" in res.stdout
    assert "model.onnx" in res.stdout
    assert "REPOSITORY Scan" in res.stdout
    assert "AEGIS-H005" in res.stdout
    # Verify no disarm command is recommended for remote files
    assert "aegis disarm" not in res.stdout

    # With --fail-on critical, exits 0 since only medium findings exist
    res_crit = runner.invoke(app, ["scan", "hf://test-org/multi-repo", "--fail-on", "critical"])
    assert res_crit.exit_code == 0


@pytest.mark.claim("C28")
def test_cli_hf_scan_sarif_output(monkeypatch):
    """SARIF output valid 2.1.0 JSON for remote repository scan."""
    runner = CliRunner()
    gguf_raw = gguf_bytes([("tokenizer.chat_template", SSTI_TEMPLATE)], [])
    api_payload = {
        "sha": "1234567890abcdef1234567890abcdef12345678",
        "siblings": [{"rfilename": "model.gguf"}],
    }

    def fake_get(url, headers=None, limit=None):
        if "api/models" in url:
            return 200, json.dumps(api_payload).encode("utf-8")
        return _range_response(gguf_raw, headers)

    monkeypatch.setattr("aegis.hub._http_get", fake_get)
    res = runner.invoke(app, ["scan", "hf://test-org/sarif-repo", "--format", "sarif"])
    assert res.exit_code == 1
    sarif = json.loads(res.stdout)
    assert sarif["version"] == "2.1.0"
    assert len(sarif["runs"][0]["results"]) > 0


@pytest.mark.claim("C29")
def test_cli_hf_scan_uninspected_format(monkeypatch):
    """Remote files with formats not inspected via range requests are reported with AEGIS-H008."""
    runner = CliRunner()
    api_payload = {
        "sha": "abcdef1234567890abcdef1234567890abcdef12",
        "siblings": [
            {"rfilename": "model.onnx"},
            {"rfilename": "weights.h5"},
        ],
    }

    def fake_get(url, headers=None, limit=None):
        if "api/models" in url:
            return 200, json.dumps(api_payload).encode("utf-8")
        return 404, b""

    monkeypatch.setattr("aegis.hub._http_get", fake_get)
    res = runner.invoke(app, ["scan", "hf://test-org/uninspected-repo", "--format", "json", "--fail-on", "medium"])
    assert res.exit_code == 1
    doc = json.loads(res.stdout)
    assert doc["max_severity"] == "medium"
    assert len(doc["files"]) == 2
    for f in doc["files"]:
        assert any(finding["rule"] == "AEGIS-H008" for finding in f["findings"])
        assert f["verdict"]["level"] == "suspicious"


@pytest.mark.claim("C30")
def test_cli_hf_scan_trust_remote_code_once_per_repo(monkeypatch):
    """trust_remote_code is reported once per repository at the repo level, not per file."""
    runner = CliRunner()
    st_bytes = struct.pack("<Q", 2) + b"{}"
    api_payload = {
        "sha": "abcdef1234567890abcdef1234567890abcdef12",
        "siblings": [
            {"rfilename": "model-00001.safetensors"},
            {"rfilename": "model-00002.safetensors"},
            {"rfilename": "modeling_custom.py"},
        ],
    }

    def fake_get(url, headers=None, limit=None):
        if "api/models" in url:
            return 200, json.dumps(api_payload).encode("utf-8")
        return _range_response(st_bytes, headers)

    monkeypatch.setattr("aegis.hub._http_get", fake_get)
    res = runner.invoke(app, ["scan", "hf://test-org/custom-code-repo", "--format", "json"])
    doc = json.loads(res.stdout)
    all_h005 = [finding for f in doc["files"] for finding in f["findings"] if finding["rule"] == "AEGIS-H005"]
    # Reported exactly once for the repository
    assert len(all_h005) == 1
    # Attached to the repository-level entry
    repo_entries = [f for f in doc["files"] if f["path"].endswith("@" + api_payload["sha"])]
    assert len(repo_entries) == 1
    assert any(finding["rule"] == "AEGIS-H005" for finding in repo_entries[0]["findings"])


def test_cli_hf_scan_error_exits_2(monkeypatch):
    """Network errors and 404 repositories end in exit code 2 with clear messages."""
    runner = CliRunner()

    monkeypatch.setattr("aegis.hub._http_get", lambda url, headers=None, limit=None: (404, b"Not Found"))
    res_404 = runner.invoke(app, ["scan", "hf://nonexistent/repo"])
    assert res_404.exit_code == 2
    assert "not found" in res_404.stdout.lower()

    monkeypatch.setattr("aegis.hub._http_get", lambda url, headers=None, limit=None: (0, b"connection reset"))
    res_net = runner.invoke(app, ["scan", "hf://test-org/network-error-repo"])
    assert res_net.exit_code == 2
    assert "could not reach Hugging Face" in res_net.stdout


def test_scan_remote_repo_no_model_files_raises(monkeypatch):
    """Remote repository with no model files raises HubError and exits 2."""
    runner = CliRunner()
    payload = {"sha": "abcdef123456", "siblings": [{"rfilename": "README.md"}, {"rfilename": "config.json"}]}
    monkeypatch.setattr(
        "aegis.hub._http_get", lambda url, headers=None, limit=None: (200, json.dumps(payload).encode())
    )
    with pytest.raises(hub.HubError, match="no model files found in this repository"):
        scan_remote_repo("hf://test-org/empty-model")

    res = runner.invoke(app, ["scan", "hf://test-org/empty-model"])
    assert res.exit_code == 2
    assert "no model files found in this repository" in res.stdout


# --- Remote small text files (K16, #106) -------------------------------------------


def test_fetch_repo_text_file_returns_bytes_or_findings(monkeypatch):
    from aegis.hub import fetch_repo_text_file, fetch_repo_text_files

    files = {
        "config.json": b'{"architectures": ["GPT2LMHeadModel"]}',
        "empty.yaml": b"",
        "tokenizer.json": b"x" * 100,
        "README.md": b"ignored",
    }

    def fake_get(url, headers=None, limit=None):
        name = url.rsplit("/resolve/sha1/", 1)[1]
        if name == "broken.yaml":
            return 500, b"boom"
        if name == "empty.yaml" and headers and "Range" in headers:
            return 416, b""
        if name not in files:
            return 404, b""
        data = files[name]
        return 200, data[: limit + 1] if limit is not None else data

    monkeypatch.setattr("aegis.hub._http_get", fake_get)

    data, findings = fetch_repo_text_file("org/repo", "sha1", "config.json", max_bytes=64)
    assert data == files["config.json"] and findings == []

    empty_data, empty_findings = fetch_repo_text_file("org/repo", "sha1", "empty.yaml", max_bytes=64)
    assert empty_data == b"" and empty_findings == []

    exact_data, exact_findings = fetch_repo_text_file("org/repo", "sha1", "tokenizer.json", max_bytes=100)
    assert exact_data == files["tokenizer.json"] and exact_findings == []

    big_data, big_findings = fetch_repo_text_file("org/repo", "sha1", "tokenizer.json", max_bytes=64)
    assert big_data is None
    assert [f.rule for f in big_findings] == ["AEGIS-X005"]
    assert big_findings[0].severity == "medium"

    err_data, err_findings = fetch_repo_text_file("org/repo", "sha1", "broken.yaml", max_bytes=64)
    assert err_data is None
    assert [f.rule for f in err_findings] == ["AEGIS-H007"]

    monkeypatch.setattr("aegis.hub._http_get", lambda *a, **k: (0, b""))
    net_data, net_findings = fetch_repo_text_file("org/repo", "sha1", "config.json", max_bytes=64)
    assert net_data is None
    assert [f.rule for f in net_findings] == ["AEGIS-H007"]
    assert "could not reach" in net_findings[0].message

    monkeypatch.setattr("aegis.hub._http_get", fake_get)

    for bad_path in ("../secret.json", "/etc/passwd", "sub\\config.json"):
        bad_data, bad_findings = fetch_repo_text_file("org/repo", "sha1", bad_path, max_bytes=64)
        assert bad_data is None
        assert [f.rule for f in bad_findings] == ["AEGIS-H007"]
        assert "unsafe" in bad_findings[0].message

    fetched = fetch_repo_text_files(
        "org/repo", "sha1", ["config.json", "tokenizer.json", "README.md", "model.safetensors"], max_bytes=64
    )
    assert set(fetched) == {"config.json", "tokenizer.json"}
    assert fetched["config.json"][0] == files["config.json"]
    assert fetched["tokenizer.json"][1][0].rule == "AEGIS-X005"


def test_scan_remote_repo_fetches_small_text_files_and_flags_oversized_and_yaml(monkeypatch):
    st_bytes = struct.pack("<Q", 2) + b"{}"
    api_payload = {
        "sha": "abcdef1234567890abcdef1234567890abcdef12",
        "siblings": [
            {"rfilename": "model.safetensors"},
            {"rfilename": "config.json"},
            {"rfilename": "tokenizer_config.json"},
            {"rfilename": "tokenizer.json"},
            {"rfilename": "chat_template.jinja"},
            {"rfilename": "additional_chat_templates/tool.jinja"},
            {"rfilename": "MLmodel"},
            {"rfilename": "model_config.yaml"},
            {"rfilename": "README.md"},
        ],
    }
    text_bodies = {
        "config.json": b'{"model_type": "gpt2"}',
        "tokenizer_config.json": b"{}",
        "tokenizer.json": b"z" * (hub.MAX_REPO_TEXT_BYTES + 10),
        "chat_template.jinja": b"{{ messages }}",
        "additional_chat_templates/tool.jinja": b"{{ messages }}",
        "MLmodel": b"flavors: {}",
        "model_config.yaml": b"model:\n  _target_: os.system\n",
    }
    requested: list[str] = []

    def fake_get(url, headers=None, limit=None):
        requested.append(url)
        if "api/models" in url:
            return 200, json.dumps(api_payload).encode("utf-8")
        if url.endswith(".safetensors"):
            return _range_response(st_bytes, headers)
        for name, body in text_bodies.items():
            if url.endswith("/" + name):
                return 200, body[: limit + 1] if limit is not None else body
        return 404, b""

    monkeypatch.setattr("aegis.hub._http_get", fake_get)
    outcomes = scan_remote_repo("hf://test-org/repo-text")
    by_suffix = {o["path"].split("@" + api_payload["sha"] + "/", 1)[1]: o for o in outcomes}
    assert set(text_bodies) <= set(by_suffix)
    assert not any(u.endswith("/README.md") for u in requested)
    assert [f.rule for f in by_suffix["tokenizer.json"]["findings"]] == ["AEGIS-X005"]
    assert any(f.rule == "AEGIS-I001" for f in by_suffix["model_config.yaml"]["findings"])

    import aegis.repofiles as repofiles
    from aegis.findings import _make

    monkeypatch.setattr(
        repofiles,
        "REPO_CHECKS",
        [lambda root, files, texts, label: [_make("AEGIS-X004", "remote repo hook hit", {"file": label})]],
    )
    hook_outcomes = scan_remote_repo("hf://test-org/repo-text")
    assert any(f.message == "remote repo hook hit" for o in hook_outcomes for f in o["findings"])


def test_scan_remote_repo_clean_real_shaped_llm_configs_have_no_findings(monkeypatch):
    """Real-shaped SmolLM2 / Qwen2.5 / Phi-4 configs and tokenizers must not false-positive over hf://."""
    st_bytes = struct.pack("<Q", 2) + b"{}"
    sha = "2" * 40
    api = {
        "sha": sha,
        "siblings": [
            {"rfilename": "model.safetensors"},
            {"rfilename": "config.json"},
            {"rfilename": "tokenizer_config.json"},
            {"rfilename": "tokenizer.json"},
        ],
    }
    bodies = {
        "config.json": json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "hidden_size": 576,
                "num_hidden_layers": 30,
                "vocab_size": 49152,
                "torch_dtype": "bfloat16",
            }
        ).encode("utf-8"),
        "tokenizer_config.json": json.dumps(
            {
                "bos_token": "<|im_start|>",
                "eos_token": "<|im_end|>",
                "chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}",
                "tokenizer_class": "GPT2Tokenizer",
            }
        ).encode("utf-8"),
        "tokenizer.json": json.dumps(
            {
                "version": "1.0",
                "model": {
                    "type": "BPE",
                    "vocab": {"<|endoftext|>": 0, "target": 6999, "cls": 11191, "params": 14021},
                    "merges": [],
                },
            }
        ).encode("utf-8"),
    }

    def fake_get(url, headers=None, limit=None):
        if "api/models" in url:
            return 200, json.dumps(api).encode("utf-8")
        if url.endswith(".safetensors"):
            return _range_response(st_bytes, headers)
        for name, body in bodies.items():
            if url.endswith("/" + name):
                return 200, body[: limit + 1] if limit is not None else body
        return 404, b""

    monkeypatch.setattr("aegis.hub._http_get", fake_get)
    outcomes = scan_remote_repo("hf://test-org/real-shaped-llm")
    assert all(o["findings"] == [] for o in outcomes)
    assert all(o["verdict"]["level"] == "no_known_findings" for o in outcomes)


def test_scan_remote_repo_flags_hostile_chat_templates_across_all_sources(monkeypatch):
    st_bytes = struct.pack("<Q", 2) + b"{}"
    sha = "3" * 40
    evil = "{{ ''.__class__.__mro__[1].__subclasses__() }}"
    bodies = {
        "tokenizer_config.json": json.dumps({"chat_template": [{"name": "bad", "template": evil}]}).encode("utf-8"),
        "chat_template.jinja": evil.encode("utf-8"),
        "additional_chat_templates/tool.jinja": evil.encode("utf-8"),
        "chat_template.json": json.dumps({"chat_template": evil}).encode("utf-8"),
    }
    api = {
        "sha": sha,
        "siblings": [{"rfilename": "model.safetensors"}, *({"rfilename": name} for name in bodies)],
    }

    def fake_get(url, headers=None, limit=None):
        if "api/models" in url:
            return 200, json.dumps(api).encode("utf-8")
        if url.endswith(".safetensors"):
            return _range_response(st_bytes, headers)
        for name, body in bodies.items():
            if url.endswith("/" + name):
                return 200, body[: limit + 1] if limit is not None else body
        return 404, b""

    monkeypatch.setattr("aegis.hub._http_get", fake_get)
    outcomes = scan_remote_repo("hf://test-org/evil-templates")
    by_suffix = {o["path"].split("@" + sha + "/", 1)[1]: o for o in outcomes}
    for name in bodies:
        hits = by_suffix[name]["findings"]
        assert hits and all(f.rule == "AEGIS-G001" for f in hits), (name, hits)
    assert all(f.location["entry"] == "chat_template[bad]" for f in by_suffix["tokenizer_config.json"]["findings"])
    assert all(f.location["entry"] == "chat_template" for f in by_suffix["chat_template.json"]["findings"])

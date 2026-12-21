"""Sampled weight scan of remote safetensors files (`aegis scan hf://... --weights sample`, K6, #86).

Every test serves files from a fake Hugging Face: either a monkeypatched `aegis.hub._http_get` (and
`aegis.hub._http_stream`, which reads tensor bytes, routed through it) that records each range it serves,
or a real HTTP server on 127.0.0.1. No test touches the network.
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
from aegis.hub import (
    SAMPLE_WINDOW_BYTES,
    SAMPLE_WINDOWS,
    plan_weight_sample,
    sample_safetensors_weights,
    scan_remote_repo,
)
from aegis.thresholds import DEFAULT_THRESHOLDS
from tests.test_hub_pickle import SHA, FakeHub

pytestmark = pytest.mark.skipif(not CORE_AVAILABLE, reason="needs the Rust core")

runner = CliRunner()
REPO = "test-org/model"
TARGET = f"hf://{REPO}"
MIB = 1 << 20
ROOT = Path(__file__).resolve().parent.parent


class RangeHub(FakeHub):
    """FakeHub that also records the byte ranges of each file it serves (thread-safe)."""

    def __init__(self, files, **kwargs):
        super().__init__(files, **kwargs)
        self.ranges: list[tuple[str, int, int]] = []
        self._lock = threading.Lock()

    def __call__(self, url, headers=None, limit=None):
        with self._lock:
            if "/resolve/" in url and headers and "Range" in headers:
                start, end = (int(x) for x in headers["Range"].removeprefix("bytes=").split("-"))
                self.ranges.append((url.rsplit("/", 1)[1], start, end + 1))
            return super().__call__(url, headers, limit)

    def tensor_bytes_served(self, name: str, data_start: int) -> int:
        """Bytes served from the tensor data region (after the header) of file ``name``."""
        return sum(max(0, end - max(start, data_start)) for f, start, end in self.ranges if f == name)


def _clean(n: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(0, 0.02, n).astype(np.float32)


def _random_floats(n: int, seed: int = 1) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, n * 4, dtype=np.uint8).view(np.float32)


def _safetensors(tmp_path: Path, tensors: dict, name: str = "model.safetensors") -> bytes:
    path = tmp_path / name
    save_file(tensors, path)
    return path.read_bytes()


def _data_start(blob: bytes) -> int:
    return 8 + struct.unpack("<Q", blob[:8])[0]


def _header(blob: bytes) -> dict:
    return json.loads(blob[8 : _data_start(blob)])


def _stream_through_get(url, start, end, sink, **kwargs):
    """`hub._http_stream` served by whatever `hub._http_get` is at the time of the call (a FakeHub)."""
    status, body = hub._http_get(url, headers={"Range": f"bytes={start}-{end - 1}"}, limit=end - start)
    if status == 0:
        return "could not reach Hugging Face", None, start
    if status != 206:
        return f"HTTP range requests not supported by server (status {status})", None, start
    body = body[: end - start]
    if body:
        sink(start, body)
    if len(body) != end - start:
        return f"server returned {len(body)} bytes for a {end - start}-byte range", None, start + len(body)
    return "", None, end


def _serve(monkeypatch, files: dict[str, bytes], **kwargs) -> RangeHub:
    fake = RangeHub(files, **kwargs)
    monkeypatch.setattr("aegis.hub._http_get", fake)
    monkeypatch.setattr("aegis.hub._http_stream", _stream_through_get)
    return fake


def _large_model(tmp_path, overwrite: str | None = None, tensors: int = 4, n: int = 2 * MIB // 4 * 4):
    """Float32 tensors of ``n`` elements each (8 MiB at the default); ``overwrite`` is replaced with random bytes."""
    weights = {f"layer{i}.weight": _clean(n, seed=i) for i in range(tensors)}
    if overwrite:
        weights[overwrite] = _random_floats(n)
    return _safetensors(tmp_path, weights)


def _rules(results) -> dict[str, list[str]]:
    return {r.name: sorted(r.rules) for r in results if r.rules}


@pytest.mark.claim("C40")
def test_sampled_scan_finds_an_overwritten_tensor_from_a_fraction_of_the_file(monkeypatch, tmp_path):
    blob = _large_model(tmp_path, overwrite="layer2.weight")
    fake = _serve(monkeypatch, {"model.safetensors": blob})

    outcome = next(o for o in scan_remote_repo(TARGET, weights="sample") if o["format"] == "safetensors")

    flagged = {f.location.get("tensor") for f in outcome["findings"] if f.rule.startswith("AEGIS-T")}
    assert flagged == {"layer2.weight"}, outcome["findings"]
    assert outcome["verdict"]["level"] == "suspicious"
    # The sample of every tensor is a fraction of it; only the flagged tensor is then read whole.
    served = fake.tensor_bytes_served("model.safetensors", _data_start(blob))
    one_tensor = (len(blob) - _data_start(blob)) // 4
    assert served == one_tensor + 4 * SAMPLE_WINDOWS * SAMPLE_WINDOW_BYTES, f"read {served} of {len(blob)} bytes"
    scan = outcome["weight_scan"]
    assert [t.name for t in scan.tensors if t.whole] == ["layer2.weight"]
    assert all(t.fraction_read < 0.1 for t in scan.tensors if t.name != "layer2.weight")
    finding = next(f for f in outcome["findings"] if f.location.get("tensor") == "layer2.weight")
    assert "flagged in the sample, then read whole" in finding.message
    assert finding.evidence["confirmed_from_sample"] is True


@pytest.mark.claim("C40")
def test_a_sampled_finding_the_whole_tensor_does_not_raise_is_dropped(monkeypatch, tmp_path):
    """Joined slices can look unlike the tensor: here the sample's low-bit-plane entropy (7.997) is under a
    7.999 floor that the whole tensor (8.0) passes. The tensor is read whole and the local result kept."""
    blob = _safetensors(tmp_path, {"w": _clean(1 << 20)})
    _serve(monkeypatch, {"model.safetensors": blob})
    strict = {**DEFAULT_THRESHOLDS, "plane": 7.999}
    plan = plan_weight_sample(_header(blob), _data_start(blob), seed=7)
    sampled = b"".join(blob[a:b] for a, b in plan.tensors[0].ranges)
    from aegis import scan_tensor_bytes

    limits = (strict["entropy"], strict["benford"], strict["exponent"], strict["plane"])
    assert "low_plane" in scan_tensor_bytes("w", "F32", [len(sampled) // 4], sampled, *limits).rules

    sample = sample_safetensors_weights(
        REPO, SHA, "model.safetensors", _header(blob), _data_start(blob) - 8, thresholds=strict, seed=7
    )

    assert _rules(sample.results) == {}
    tensor = sample.tensors[0]
    assert tensor.confirmed and tensor.whole
    assert sample.summary()["tensors_confirmed"] == 1


@pytest.mark.claim("C40")
def test_sampled_scan_finds_structured_low_bits_in_a_large_tensor(monkeypatch, tmp_path):
    n = 1 << 20
    words = _clean(n).view(np.uint32).copy()
    text = np.frombuffer(b"import os; os.system('echo hidden payload') # " * (n // 360 + 1), dtype=np.uint8)
    words = (words & ~np.uint32(1)) | np.unpackbits(text)[:n].astype(np.uint32)
    blob = _safetensors(tmp_path, {"w": words.view(np.float32), "clean": _clean(n, seed=3)})
    _serve(monkeypatch, {"model.safetensors": blob})

    sample = sample_safetensors_weights(REPO, SHA, "model.safetensors", _header(blob), _data_start(blob) - 8)

    assert _rules(sample.results) == {"w": ["low_plane"]}
    assert not sample.complete


@pytest.mark.claim("C40")
def test_sampled_scan_has_no_byte_or_request_cap():
    """Every float tensor gets its full sample however large the file: 2,000 tensors of 4 MiB take 8,000
    windows (500 MiB), past the 64 MiB and 4,096-request caps an earlier design had."""
    header, offset = {}, 0
    for i in range(2000):
        header[f"t{i}"] = {"dtype": "F32", "shape": [1 << 20], "data_offsets": [offset, offset + (4 << 20)]}
        offset += 4 << 20

    sample = plan_weight_sample(header, 8, seed=0)

    assert all(t.skipped is None and len(t.ranges) == SAMPLE_WINDOWS for t in sample.tensors)
    assert sum(len(t.ranges) for t in sample.tensors) == 8000
    assert sum(t.bytes_read for t in sample.tensors) == 8000 * SAMPLE_WINDOW_BYTES
    assert "budget_bytes" not in sample.summary() and "max_requests" not in sample.summary()


@pytest.mark.claim("C40")
def test_small_remote_file_is_read_whole_and_matches_the_local_scan(monkeypatch, tmp_path):
    """Tensors under the per-tensor sample are read whole, and tiny ones are pooled as the local scan pools them
    (T19), so the remote result is the local one."""
    tensors = {f"norm{i}": _random_floats(100, seed=i) for i in range(4)}  # each under the 256-element floor
    tensors.update({"embed": _clean(20_000), "bias": _clean(300, seed=7), "half": _clean(5000).astype(np.float16)})
    blob = _safetensors(tmp_path, tensors)
    _serve(monkeypatch, {"model.safetensors": blob})

    sample = sample_safetensors_weights(REPO, SHA, "model.safetensors", _header(blob), _data_start(blob) - 8)

    local = scan_safetensors(str(tmp_path / "model.safetensors"))
    assert _rules(local), "the fixture must raise a local finding for the comparison to mean anything"
    assert _rules(sample.results) == _rules(local)
    assert sample.complete and sample.fraction_read == 1.0
    assert all(t.fraction_read == 1.0 for t in sample.tensors)


@pytest.mark.claim("L07")
def test_tensors_the_float_rules_do_not_cover_are_listed_as_not_sampled(monkeypatch, tmp_path):
    tensors = {
        "w": _clean(1000),
        "qweight": np.arange(4096, dtype=np.int32),
        "mask": np.ones(64, dtype=np.uint8),
    }
    blob = _safetensors(tmp_path, tensors)
    _serve(monkeypatch, {"model.safetensors": blob})

    sample = sample_safetensors_weights(REPO, SHA, "model.safetensors", _header(blob), _data_start(blob) - 8)

    skipped = {t.name: t.skipped for t in sample.tensors if t.skipped}
    assert set(skipped) == {"qweight", "mask"}
    assert all("I32" in reason or "U8" in reason for reason in skipped.values())
    assert not sample.complete


@pytest.mark.claim("C40")
def test_sample_windows_are_random_reproducible_and_start_at_the_tensor(tmp_path):
    blob = _large_model(tmp_path, tensors=3, n=1 << 20)
    header, start = _header(blob), _data_start(blob)

    first = plan_weight_sample(header, start, seed=1)
    again = plan_weight_sample(header, start, seed=1)
    other = plan_weight_sample(header, start, seed=2)

    assert [t.ranges for t in first.tensors] == [t.ranges for t in again.tensors]
    assert [t.ranges for t in first.tensors] != [t.ranges for t in other.tensors]
    for tensor in first.tensors:
        assert len(tensor.ranges) == hub.SAMPLE_WINDOWS
        assert tensor.ranges[0][0] == tensor.start, "the first window is the start of the tensor"
        for (_, b), (c, _) in zip(tensor.ranges, tensor.ranges[1:], strict=False):
            assert b <= c, "windows are sorted and do not overlap"
        for a, b in tensor.ranges:
            assert tensor.start <= a < b <= tensor.start + tensor.nbytes
            assert (a - tensor.start) % 4 == 0 and b - a == SAMPLE_WINDOW_BYTES


@pytest.mark.parametrize(
    ("entry", "reason"),
    [
        ({"dtype": "F32", "shape": [10], "data_offsets": [0, 400]}, "does not match"),
        ({"dtype": "F32", "shape": [10], "data_offsets": [40, 0]}, "invalid data_offsets"),
        ({"dtype": "F32", "shape": "ten", "data_offsets": [0, 40]}, "invalid shape"),
        ({"dtype": "F32", "shape": [-1], "data_offsets": [0, 40]}, "invalid shape"),
        ("not an object", "not an object"),
    ],
)
def test_a_malformed_tensor_entry_is_a_finding_and_is_not_fetched(monkeypatch, entry, reason):
    header = {"bad": entry, "ok": {"dtype": "F32", "shape": [10], "data_offsets": [0, 40]}}
    raw = json.dumps(header).encode()
    blob = struct.pack("<Q", len(raw)) + raw + _clean(10).tobytes()
    fake = _serve(monkeypatch, {"model.safetensors": blob})

    sample = sample_safetensors_weights(REPO, SHA, "model.safetensors", header, len(raw))

    assert [f.channel for f in sample.findings] == ["header_unreadable"]
    assert "'bad'" in sample.findings[0].message and reason in sample.findings[0].message
    assert all(start >= 8 + len(raw) and end <= len(blob) for _, start, end in fake.ranges)
    assert not sample.complete


@pytest.mark.claim("C40")
@pytest.mark.parametrize(
    "reply",
    [(200, b"whole file"), (0, b"timed out"), (206, b"short")],
    ids=["range-ignored", "network", "short-body"],
)
def test_a_slice_that_cannot_be_read_is_reported_never_clean(monkeypatch, tmp_path, reply):
    blob = _large_model(tmp_path, tensors=2, n=1 << 18)
    fake = _serve(monkeypatch, {"model.safetensors": blob})
    serve_header = fake.__call__

    def failing(url, headers=None, limit=None):
        if headers and "Range" in headers:
            start = int(headers["Range"].removeprefix("bytes=").split("-")[0])
            if start >= _data_start(blob):
                return reply
        return serve_header(url, headers, limit)

    monkeypatch.setattr("aegis.hub._http_get", failing)

    outcome = next(o for o in scan_remote_repo(TARGET, weights="sample") if o["format"] == "safetensors")

    assert "AEGIS-H007" in {f.rule for f in outcome["findings"]}
    assert outcome["verdict"]["level"] == "suspicious"
    assert outcome["weight_scan"].summary()["complete"] is False


@pytest.mark.claim("C40")
def test_clean_sample_is_reported_as_a_sample_never_as_a_full_scan(monkeypatch, tmp_path):
    blob = _large_model(tmp_path)
    _serve(monkeypatch, {"model.safetensors": blob})

    res = runner.invoke(app, ["scan", TARGET, "--weights", "sample", "--format", "json"])

    assert res.exit_code == 0, res.stdout
    doc = json.loads(res.stdout)
    entry = next(f for f in doc["files"] if f["format"] == "safetensors")
    assert entry["verdict"]["level"] == "no_known_findings"
    assert entry["verdict"]["label"] == "NO KNOWN FINDINGS IN SAMPLE"
    assert "not read" in entry["verdict"]["reason"]
    assert "Download" in entry["verdict"]["next_step"]
    assert doc["verdict"]["label"] == "NO KNOWN FINDINGS IN SAMPLE"
    sample = entry["weight_scan"]
    assert sample["mode"] == "sample" and sample["complete"] is False
    assert sample["bytes_read"] == 4 * SAMPLE_WINDOWS * SAMPLE_WINDOW_BYTES
    assert 0 < sample["fraction_read"] < 0.1
    assert {t["name"] for t in entry["tensors"]} == {f"layer{i}.weight" for i in range(4)}
    assert all(0 < t["fraction_read"] < 1 and t["shape"] == [2 * MIB // 4 * 4] for t in entry["tensors"])


@pytest.mark.claim("C40")
def test_text_report_states_the_fraction_read_and_what_was_not(monkeypatch, tmp_path):
    blob = _large_model(tmp_path, tensors=2)
    _serve(monkeypatch, {"model.safetensors": blob})

    res = runner.invoke(app, ["scan", TARGET, "--weights", "sample"])

    assert res.exit_code == 0, res.stdout
    out = " ".join(res.stdout.split())
    assert "Sampled weight scan" in out
    assert "NO KNOWN FINDINGS IN SAMPLE" in out
    assert "not read" in out and "%" in out
    assert "Header-only remote inspection" not in out
    assert "Model Clean" not in out and "Header Clean" not in out and "✅" not in out


def test_a_sample_that_read_every_byte_says_so(monkeypatch, tmp_path):
    blob = _safetensors(tmp_path, {"w": _clean(5000)})
    _serve(monkeypatch, {"model.safetensors": blob})

    res = runner.invoke(app, ["scan", TARGET, "--weights", "sample", "--format", "json"])

    entry = next(f for f in json.loads(res.stdout)["files"] if f["format"] == "safetensors")
    assert entry["weight_scan"]["complete"] is True
    assert entry["verdict"]["label"] == "NO KNOWN FINDINGS"
    assert "read in full" in entry["verdict"]["next_step"]


def test_cli_sampled_scan_with_a_finding_exits_1_and_validates(monkeypatch, tmp_path):
    import jsonschema

    blob = _large_model(tmp_path, overwrite="layer0.weight", tensors=2, n=1 << 18)
    _serve(monkeypatch, {"model.safetensors": blob})

    res = runner.invoke(app, ["scan", TARGET, "--weights", "sample", "--format", "json"])

    assert res.exit_code == 1
    doc = json.loads(res.stdout)
    schema = json.loads((ROOT / "docs" / "schema" / "findings-v1.schema.json").read_text())
    jsonschema.Draft202012Validator(schema, format_checker=jsonschema.Draft202012Validator.FORMAT_CHECKER).validate(doc)
    text = runner.invoke(app, ["scan", TARGET, "--weights", "sample"])
    assert text.exit_code == 1 and "layer0.weight" in text.stdout and "SUSPICIOUS" in text.stdout


@pytest.mark.claim("C23")
def test_without_a_weights_mode_no_tensor_byte_is_fetched(monkeypatch, tmp_path):
    blob = _large_model(tmp_path, tensors=2, n=1 << 18)
    fake = _serve(monkeypatch, {"model.safetensors": blob})

    res = runner.invoke(app, ["scan", TARGET, "--format", "json"])

    assert res.exit_code == 0
    assert fake.tensor_bytes_served("model.safetensors", _data_start(blob)) == 0
    assert len(fake.ranges) == 2
    entry = next(f for f in json.loads(res.stdout)["files"] if f["format"] == "safetensors")
    assert "weight_scan" not in entry


@pytest.mark.claim("L07")
def test_gguf_weights_are_not_sampled(monkeypatch):
    from tests.test_model_formats import gguf_bytes

    _serve(monkeypatch, {"model.gguf": gguf_bytes([("general.name", "clean")], [])})

    res = runner.invoke(app, ["scan", TARGET, "--weights", "sample", "--format", "json"])

    entry = next(f for f in json.loads(res.stdout)["files"] if f["format"] == "gguf")
    assert "weight_scan" not in entry
    assert entry["verdict"]["next_step"].startswith("Header-only inspection")


def test_text_and_json_report_tensors_not_read_and_pooled_ones(monkeypatch, tmp_path):
    """A malformed entry, an integer tensor and a pooled payload of tiny tensors in one file."""
    tensors = {f"norm{i}": _random_floats(100, seed=i) for i in range(4)}
    tensors.update({"w": _clean(5000), "ids": np.arange(64, dtype=np.int32), "empty": np.zeros(0, np.float32)})
    path = tmp_path / "model.safetensors"
    save_file(tensors, path, metadata={"format": "np"})
    blob = path.read_bytes()
    header = _header(blob)
    header["w"]["shape"] = [5001]  # no longer matches its data_offsets
    raw = json.dumps(header, separators=(",", ":")).encode()
    blob = struct.pack("<Q", len(raw)) + raw + blob[_data_start(blob) :]
    _serve(monkeypatch, {"model.safetensors": blob})

    text = runner.invoke(app, ["scan", TARGET, "--weights", "sample"])
    doc = json.loads(runner.invoke(app, ["scan", TARGET, "--weights", "sample", "--format", "json"]).stdout)

    out = " ".join(text.stdout.split())
    assert text.exit_code == 1
    assert "Weight Sample Incomplete" in out and "NOT READ" in out
    assert "ids: not sampled" in out and "w: not read: malformed header entry" in out
    records = {t["name"]: t for t in doc["files"][0]["tensors"]}
    assert "does not match" in records["w"]["not_read"] and records["w"]["fraction_read"] == 0
    assert "I32" in records["ids"]["not_read"]
    assert records["empty"]["fraction_read"] == 1 and "not_read" not in records["empty"]
    assert records["pooled small F32 tensors (4)"]["pooled_from"] == [f"norm{i}" for i in range(4)]
    rules = {(f["rule"], f["location"].get("tensor")) for f in doc["files"][0]["findings"]}
    assert ("AEGIS-H007", "w") in rules


def test_text_report_of_a_sample_that_read_every_byte(monkeypatch, tmp_path):
    _serve(monkeypatch, {"model.safetensors": _safetensors(tmp_path, {"w": _clean(5000)})})

    res = runner.invoke(app, ["scan", TARGET, "--weights", "sample"])

    assert res.exit_code == 0
    assert "Every Byte Read" in res.stdout and "IN SAMPLE" not in res.stdout


@pytest.mark.parametrize(
    ("entry", "reason"),
    [
        ({"dtype": 4, "shape": [1], "data_offsets": [0, 4]}, "invalid dtype"),
        ({"dtype": "F32", "shape": [1]}, "offsets"),
    ],
)
def test_more_malformed_entries_are_reported(entry, reason):
    sample = plan_weight_sample({"x": entry}, 8, seed=0)
    assert reason in sample.findings[0].message
    assert sample.tensors[0].fraction_read == 0 and not sample.complete


def test_a_file_without_tensors_is_read_in_full():
    sample = plan_weight_sample({"__metadata__": {"a": "b"}}, 8, seed=0)
    assert sample.tensors == [] and sample.complete and sample.fraction_read == 1.0


def test_sample_needs_the_rust_core(monkeypatch, tmp_path):
    import aegis

    blob = _safetensors(tmp_path, {"w": _clean(100)})
    _serve(monkeypatch, {"model.safetensors": blob})
    monkeypatch.setattr(aegis, "scan_tensor_bytes", None)

    with pytest.raises(hub.HubError, match="Rust core"):
        sample_safetensors_weights(REPO, SHA, "model.safetensors", _header(blob), _data_start(blob) - 8)


@pytest.mark.parametrize(
    ("fraction", "text"), [(0, "0%"), (1, "100%"), (0.0004, "<0.1%"), (0.25, "25.0%"), (0.99999, "99.9%")]
)
def test_read_fractions_are_never_rounded_to_all_or_nothing(fraction, text):
    from aegis.verdict import percent

    assert percent(fraction) == text


def test_a_long_list_of_tensors_not_read_is_cut_short_in_text(monkeypatch, tmp_path):
    tensors = {f"ids{i:02}": np.arange(8, dtype=np.int32) for i in range(23)}
    _serve(monkeypatch, {"model.safetensors": _safetensors(tmp_path, tensors)})

    out = " ".join(runner.invoke(app, ["scan", TARGET, "--weights", "sample"]).stdout.split())

    assert "ids19: not sampled" in out and "ids20: not sampled" not in out
    assert "and 3 more tensor(s) not read" in out


@pytest.mark.parametrize(("n", "text"), [(100, "100 bytes"), (64 * 1024, "64 KiB"), (3 * MIB // 2, "1.5 MiB")])
def test_sizes_are_written_for_people(n, text):
    assert hub.format_size(n) == text


@pytest.mark.parametrize("mode", ["sample", "full"])
def test_a_weights_mode_changes_nothing_for_a_local_file(tmp_path, mode):
    path = tmp_path / "local.safetensors"
    save_file({"w": _clean(5000)}, path)

    plain = runner.invoke(app, ["scan", str(path), "--format", "json"])
    flagged = runner.invoke(app, ["scan", str(path), "--format", "json", "--weights", mode])

    assert plain.exit_code == flagged.exit_code == 0
    strip = lambda doc: {**doc, "generated_at": None}  # noqa: E731
    assert strip(json.loads(plain.stdout)) == strip(json.loads(flagged.stdout))


def test_sampled_scan_uses_the_thresholds_given(monkeypatch, tmp_path):
    blob = _safetensors(tmp_path, {"w": _clean(20_000)})
    _serve(monkeypatch, {"model.safetensors": blob})
    header, header_len = _header(blob), _data_start(blob) - 8

    default = sample_safetensors_weights(REPO, SHA, "model.safetensors", header, header_len)
    strict = sample_safetensors_weights(
        REPO, SHA, "model.safetensors", header, header_len, thresholds={**DEFAULT_THRESHOLDS, "entropy": 1.0}
    )

    assert _rules(default.results) == {}
    assert _rules(strict.results) == {"w": ["pooled_entropy"]}


def test_sampled_scan_over_a_real_local_http_server(monkeypatch, tmp_path):
    """The real `_http_get` against a server on 127.0.0.1 that honours Range, as huggingface.co does."""
    blob = _large_model(tmp_path, overwrite="layer1.weight", tensors=2, n=1 << 19)
    api = json.dumps({"sha": SHA, "siblings": [{"rfilename": "model.safetensors"}]}).encode()
    served: list[int] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if "/api/models/" in self.path:
                self.send_response(200)
                self.send_header("Content-Length", str(len(api)))
                self.end_headers()
                self.wfile.write(api)
                return
            start, end = (int(x) for x in self.headers["Range"].removeprefix("bytes=").split("-"))
            body = blob[start : end + 1]
            served.append(len(body))
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(blob)}")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    class Server(http.server.ThreadingHTTPServer):
        request_queue_size = 64  # the sample fetches several ranges at once

    server = Server(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    real_get = hub._http_get
    local = f"http://127.0.0.1:{server.server_address[1]}"
    monkeypatch.setattr(
        "aegis.hub._http_get",
        lambda url, headers=None, limit=None: real_get(url.replace("https://huggingface.co", local), headers, limit),
    )
    monkeypatch.setattr(hub, "HF_ENDPOINT", local)  # tensor bytes go through the real `_http_stream`
    try:
        outcome = next(o for o in scan_remote_repo(TARGET, weights="sample") if o["format"] == "safetensors")
    finally:
        server.shutdown()
        server.server_close()

    assert {f.location.get("tensor") for f in outcome["findings"]} == {"layer1.weight"}, outcome["findings"]
    # layer0 is sampled; layer1, flagged by its sample, is then read whole to confirm it.
    sampled = 2 * SAMPLE_WINDOWS * SAMPLE_WINDOW_BYTES
    assert sum(served) <= (len(blob) - _data_start(blob)) // 2 + sampled + _data_start(blob) + 1

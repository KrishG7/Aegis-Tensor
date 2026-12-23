"""Threat matrix: one test per in-scope threat. See docs/THREAT_MATRIX.md.

Each test checks that the threat is (a) detected, (b) pinpointed to a tensor,
header key, global or layer, and (c) where a treatment exists, that the
treatment removes the threat. Malicious pickles are scanned, never loaded,
except in the test that proves an unsafe load is refused.
"""

import base64
import json
import os
import pickle
import struct
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from safetensors.numpy import save_file
from typer.testing import CliRunner

from aegis import CORE_AVAILABLE, TORCH_AVAILABLE, scan_safetensors
from aegis.cli import app
from aegis.disarm import disarm_file
from aegis.findings import from_safetensors
from aegis.formatscan import scan_safetensors_header
from aegis.picklescan import scan_pickle_file

# Made with torch.jit.save under PyTorch 2.15; PyTorch 2.16 removed torch.jit.save (tests/data/README.md).
TORCHSCRIPT_FIXTURE = Path(__file__).parent / "data" / "torchscript_linear.pt"

if TORCH_AVAILABLE:
    import torch
    import torch.nn as nn
    from safetensors.torch import load_file

needs_core = pytest.mark.skipif(not CORE_AVAILABLE, reason="aegis_core Rust extension not compiled")
needs_torch = pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch not installed")
runner = CliRunner()


def _weights(seed: int = 0, n: int = 1 << 16) -> np.ndarray:
    return np.random.default_rng(seed).normal(0, 0.02, n).astype(np.float32)


def _write(path: Path, tensors: dict, metadata: dict | None = None) -> Path:
    save_file(tensors, str(path), metadata=metadata)
    return path


def _rewrite_header(path: Path, mutate) -> None:
    """Apply `mutate` to the parsed JSON header and rewrite the file, keeping the data bytes."""
    raw = path.read_bytes()
    (n,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8 : 8 + n])
    header = mutate(header)
    blob = json.dumps(header, separators=(",", ":")).encode()
    blob += b" " * ((-len(blob)) % 8)
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + raw[8 + n :])


def _tensors(path: Path) -> dict:
    return {r.name: r for r in scan_safetensors(str(path))}


# --- Tensor-level threats -----------------------------------------------------


@pytest.mark.claim("C06")
@needs_core
def test_t01_structured_lsb_payload_is_pinpointed_and_disarmed(tmp_path):
    payload = np.unpackbits(np.frombuffer(b"connect 10.0.0.5:4444 /bin/sh " * 200, np.uint8), bitorder="little")
    w = _weights(1, payload.size)
    words = w.view(np.uint32).copy() & ~np.uint32(1)
    words |= payload.astype(np.uint32)
    infected = _write(tmp_path / "m.safetensors", {"layer.weight": words.view(np.float32)})

    before = _tensors(infected)["layer.weight"]
    assert before.is_suspicious
    assert any("structured" in r for r in before.anomaly_reasons)

    cleaned = tmp_path / "disarmed.safetensors"
    disarm_file(infected, cleaned, low_bits=8)
    assert not _tensors(cleaned)["layer.weight"].is_suspicious


@needs_torch
@pytest.mark.claim("C09", "L01")
@needs_core
def test_t02_random_lsb_payload_is_a_documented_blind_spot_and_disarm_removes_it(tmp_path):
    rng = np.random.default_rng(2)
    w = _weights(2)
    random_bits = rng.integers(0, 16, w.size, dtype=np.uint32)  # 4-bit random payload per weight
    words = (w.view(np.uint32) & ~np.uint32(15)) | random_bits
    infected = _write(tmp_path / "m.safetensors", {"layer.weight": words.view(np.float32)})

    assert not _tensors(infected)["layer.weight"].is_suspicious  # static scan cannot see it

    cleaned = tmp_path / "disarmed.safetensors"
    disarm_file(infected, cleaned, low_bits=8)
    recovered = load_file(str(cleaned))["layer.weight"].view(torch.int32).numpy() & 15
    assert np.all(recovered == 0)  # payload gone


@pytest.mark.claim("C05")
@needs_core
def test_t03_overwritten_tensor_is_flagged_and_quarantined(tmp_path):
    blob = np.random.default_rng(3).integers(0, 256, 4 * 65536, dtype=np.uint8).view(np.float32)
    path = _write(tmp_path / "m.safetensors", {"layer.weight": blob, "ok.weight": _weights(3)})
    results = _tensors(path)
    assert results["layer.weight"].is_suspicious
    assert not results["ok.weight"].is_suspicious


@pytest.mark.claim("C05")
@needs_core
def test_t04_partial_overwrite_of_one_percent_is_flagged(tmp_path):
    rng = np.random.default_rng(4)
    arr = _weights(4, 1 << 20).view(np.uint8).reshape(-1, 4)
    idx = rng.choice(arr.shape[0], arr.shape[0] // 100, replace=False)
    arr[idx] = rng.integers(0, 256, (idx.size, 4), dtype=np.uint8)
    path = _write(tmp_path / "m.safetensors", {"layer.weight": arr.reshape(-1).view(np.float32)})
    result = _tensors(path)["layer.weight"]
    assert result.is_suspicious
    assert result.out_of_range_fraction > 0.001


@needs_core
def test_t08_clean_model_has_no_findings_in_any_channel(tmp_path):
    path = _write(
        tmp_path / "clean.safetensors", {f"l{i}.weight": _weights(i) for i in range(4)}, metadata={"format": "pt"}
    )
    assert all(not r.is_suspicious for r in scan_safetensors(str(path)))
    assert not scan_safetensors_header(path).is_suspicious


# --- Container and header channels --------------------------------------------


def test_t05_payload_split_across_small_metadata_values_is_flagged(tmp_path):
    """No single value is over the per-value limit, but together they are over the total limit."""
    path = _write(tmp_path / "m.safetensors", {"w": _weights(5)}, metadata={f"k{i}": "A" * 1000 for i in range(5)})
    header = scan_safetensors_header(path)
    assert [f.channel for f in header.findings] == ["metadata"]
    assert header.findings[0].where == "__metadata__"
    assert "totals 5000 bytes" in header.findings[0].message


@pytest.mark.claim("C07")
def test_t05_payload_in_metadata_is_flagged_and_stripped(tmp_path):
    path = _write(tmp_path / "m.safetensors", {"w": _weights(5)}, metadata={"note": "A" * 200_000})
    header = scan_safetensors_header(path)
    assert header.is_suspicious
    assert header.findings[0].channel == "metadata"
    assert "__metadata__['note']" in header.findings[0].where

    cleaned = tmp_path / "stripped.safetensors"
    disarm_file(path, cleaned, low_bits=8, strip_metadata=True)
    assert not scan_safetensors_header(cleaned).is_suspicious


@pytest.mark.claim("C39")
def test_t53_python_source_in_safetensors_metadata_is_flagged(tmp_path):
    """Loading never runs metadata, but code that evals it would. As in ModelAudit's
    malicious_import.safetensors; the value is under the 1 KiB metadata limit (T05)."""
    marker = tmp_path / "pwned"
    code = f"import os; os.system('touch {marker}')"
    path = _write(tmp_path / "m.safetensors", {"w": _weights(5)}, metadata={"model_info": code})
    header = scan_safetensors_header(path)
    assert not marker.exists()
    assert [(f.channel, f.where, f.treatment) for f in header.findings] == [
        ("metadata_source", "__metadata__['model_info']", "sanitize")
    ]
    assert "imports os" in header.findings[0].message

    cleaned = tmp_path / "stripped.safetensors"
    disarm_file(path, cleaned, low_bits=8, strip_metadata=True)
    assert not scan_safetensors_header(cleaned).is_suspicious
    assert not marker.exists()


@pytest.mark.claim("C07")
def test_t06_whitespace_channel_in_header_is_flagged(tmp_path):
    path = _write(tmp_path / "m.safetensors", {"w": _weights(6)})
    _rewrite_header(path, lambda h: h)  # re-serialise to the canonical form
    raw = path.read_bytes()
    (n,) = struct.unpack("<Q", raw[:8])
    header = raw[8 : 8 + n].rstrip(b" ")
    padded = header + b" " * 5000
    path.write_bytes(struct.pack("<Q", len(padded)) + padded + raw[8 + n :])
    result = scan_safetensors_header(path)
    assert result.is_suspicious
    assert result.findings[0].channel == "header_whitespace"


@pytest.mark.claim("C07")
def test_t07_oversized_tensor_name_is_flagged_for_quarantine(tmp_path):
    long_name = "x" * 600
    path = _write(tmp_path / "m.safetensors", {long_name: _weights(7)})
    result = scan_safetensors_header(path)
    assert result.is_suspicious
    assert result.findings[0].treatment == "quarantine"


@needs_core
def test_t09_truncated_file_is_rejected_not_silently_scanned(tmp_path):
    path = _write(tmp_path / "m.safetensors", {"w": _weights(9)})
    path.write_bytes(path.read_bytes()[:-1000])
    with pytest.raises(OSError, match="incomplete metadata"):
        scan_safetensors(str(path))


# --- Pickle-container threats --------------------------------------------------


class _Exec:
    """Pickles as os.system(...). The payload only writes a marker file."""

    def __init__(self, marker: Path):
        self.marker = marker

    def __reduce__(self):
        return (os.system, (f"touch {self.marker}",))


@pytest.mark.claim("C02")
def test_t10_os_system_pickle_is_critical_and_pinpointed(tmp_path):
    path = tmp_path / "evil.pkl"
    path.write_bytes(pickle.dumps({"w": _Exec(tmp_path / "pwned")}))
    result = scan_pickle_file(path)
    assert result.is_critical
    assert any("system" in f.message for f in result.findings)


@pytest.mark.claim("C02")
def test_t11_builtins_eval_pickle_is_critical(tmp_path):
    path = tmp_path / "eval.pkl"
    path.write_bytes(b"\x80\x02cbuiltins\neval\nq\x00(X\x0c\x00\x00\x00print(1)q\x01tq\x02Rq\x03.")
    assert scan_pickle_file(path).is_critical


# Gaps found by the public-corpus benchmark (docs/public_corpus.md). Each rebuild follows the technique
# of the public samples Aegis missed, with a payload that would only create a marker file.


def _binunicode(text: str) -> bytes:
    data = text.encode()
    return b"X" + struct.pack("<I", len(data)) + data


def _overwritten_module_pickle(marker: Path) -> bytes:
    """`collections.OrderedDict(<Python source>)`, as in ShadowPickle's Overwritten Module attack. In a
    clean Python the call fails; it runs the code only where an installed package has replaced
    `OrderedDict` with `exec`. No checkpoint ever calls OrderedDict with source code."""
    code = f"import pathlib\npathlib.Path({str(marker)!r}).touch()"
    return b"\x80\x02ccollections\nOrderedDict\n" + _binunicode(code) + b"\x85R."


def _torch_zip(path: Path, data_pkl: bytes) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("archive/data.pkl", data_pkl)
        archive.writestr("archive/version", "3\n")
    return path


@pytest.mark.claim("C38")
@pytest.mark.parametrize("container", ["pickle", "torch-zip"])
def test_t51_python_source_passed_to_an_allowlisted_callable_is_flagged(tmp_path, container):
    marker = tmp_path / "pwned"
    data = _overwritten_module_pickle(marker)
    if container == "pickle":
        path = tmp_path / "model.pkl"
        path.write_bytes(data)
    else:
        path = _torch_zip(tmp_path / "pytorch_model.bin", data)
    findings = scan_pickle_file(path).findings
    assert not marker.exists()
    assert [(f.code, f.severity) for f in findings] == [("source_argument", "CRITICAL")]


def _nested(marker: Path, encoding: str) -> bytes:
    """A pickle with no import of its own whose data holds a second pickle that calls os.system."""
    inner = pickle.dumps(_Exec(marker))
    value = {
        "raw": inner,
        "base64": base64.b64encode(inner).decode(),
        "hex": inner.hex(),
    }[encoding]
    return pickle.dumps({"weights": [1, 2, 3], "hidden_payload": value})


@pytest.mark.claim("C41")
@pytest.mark.parametrize("encoding", ["raw", "base64", "hex"])
def test_t52_pickle_stored_as_data_inside_a_pickle_is_flagged(tmp_path, encoding):
    marker = tmp_path / "pwned"
    path = tmp_path / "model.pkl"
    path.write_bytes(_nested(marker, encoding))
    findings = scan_pickle_file(path).findings
    assert not marker.exists()
    assert sorted((f.code, f.severity) for f in findings) == [
        ("dangerous_import", "CRITICAL"),
        ("nested_pickle", "SUSPICIOUS"),
    ]
    assert all(f.location.startswith("model.pkl@") for f in findings)


def test_t51_t52_outer_pickles_import_nothing_dangerous(tmp_path):
    """The outer pickles import nothing the allowlist reports: T51 is found only from the argument of the
    call, and T52 only from the hidden payload."""
    path = tmp_path / "model.pkl"
    path.write_bytes(_overwritten_module_pickle(tmp_path / "pwned"))
    result = scan_pickle_file(path)
    assert result.globals_seen == ["collections.OrderedDict"]
    assert [f.code for f in result.findings] == ["source_argument"]
    path.write_bytes(pickle.dumps({"weights": [1, 2, 3], "hidden_payload": "not a pickle"}))
    assert scan_pickle_file(path).findings == []


def _op_str(text: str) -> bytes:
    data = text.encode()
    return b"\x8c" + bytes([len(data)]) + data


def _op_call(module: str, name: str, *args: bytes) -> bytes:
    return _op_str(module) + _op_str(name) + b"\x93(" + b"".join(args) + b"tR"


@pytest.mark.claim("C47")
def test_t61_pickled_bytecode_that_names_os_is_critical_and_located(tmp_path):
    """A dill function, as dill 0.4.1 writes it for Python 3.11: its bytecode uses os.system."""
    marker = tmp_path / "pwned"
    ints = b"".join(b"K" + bytes([n]) for n in (0, 0, 0, 1, 3, 3))
    code = _op_call(
        "dill._dill",
        "_create_code",
        b"C\x02\x02\x01" + ints + b"C\x04d\x00S\x00",  # LNOTAB, counts, bytecode (never run)
        b"(N" + _op_str(f"touch {marker}") + b"t",  # co_consts
        b"(" + _op_str("os") + _op_str("system") + b"t",  # co_names
        b")" + _op_str("<file>") + _op_str("f") + _op_str("f") + b"K\x01C\x00C\x00))",
    )
    path = tmp_path / "pipeline.pkl"
    path.write_bytes(b"\x80\x04" + _op_call("dill._dill", "_create_function", code, b"}" + _op_str("f") + b"NN") + b".")
    findings = [f for f in scan_pickle_file(path).findings if f.code == "pickled_bytecode"]
    assert not marker.exists()
    assert [f.severity for f in findings] == ["CRITICAL"]
    assert "os, system" in findings[0].message
    assert findings[0].location.startswith("pipeline.pkl@")


@pytest.mark.claim("C48")
def test_t62_file_opened_for_writing_when_a_pickle_loads_is_critical(tmp_path):
    marker = tmp_path / "pwned"
    args = _op_str(str(marker)) + _op_str("w") + b"K\x00\x89\x88\x89K\x00" + _op_str("")
    path = tmp_path / "handle.pkl"
    path.write_bytes(b"\x80\x04" + _op_call("dill._dill", "_create_filehandle", args) + b".")
    findings = [f for f in scan_pickle_file(path).findings if f.code == "pickled_filehandle"]
    assert not marker.exists()
    assert [f.severity for f in findings] == ["CRITICAL"]
    assert repr(str(marker)) in findings[0].message


@pytest.mark.claim("C44")
@pytest.mark.parametrize("compress", ["gzip", "bz2", "xz", "lzma", "zlib"])
def test_t58_payload_in_a_compressed_pickle_is_critical(tmp_path, compress):
    """joblib.load and pickle.load(gzip.open(...)) decompress before unpickling; the scan does too."""
    import bz2
    import gzip
    import lzma
    import zlib

    marker = tmp_path / "pwned"
    payload = f"cposix\nsystem\n(Vtouch {marker}\ntR.".encode()
    data = {
        "gzip": lambda: gzip.compress(payload, mtime=0),
        "bz2": lambda: bz2.compress(payload),
        "xz": lambda: lzma.compress(payload),
        "lzma": lambda: lzma.compress(payload, format=lzma.FORMAT_ALONE),
        "zlib": lambda: zlib.compress(payload, 3),
    }[compress]()
    path = tmp_path / "model.joblib"
    path.write_bytes(data)
    result = scan_pickle_file(path)
    assert not marker.exists()
    assert result.format == compress
    assert [(f.code, f.severity) for f in result.findings] == [("dangerous_import", "CRITICAL")]
    assert result.findings[0].location.startswith(f"model.joblib[{compress}]@")


@pytest.mark.claim("C45")
def test_t59_compressed_pickle_that_cannot_be_read_whole_is_reported(tmp_path, monkeypatch):
    import bz2

    import aegis.picklescan as picklescan

    monkeypatch.setattr(picklescan, "MAX_DECOMPRESSED_BYTES", 4 << 20)
    path = tmp_path / "model.pkl"
    path.write_bytes(bz2.compress(b"0" * (64 << 20)))  # 64 MiB in under 100 bytes
    assert path.stat().st_size < 1024
    assert ("decompression_limit", "SUSPICIOUS") in [(f.code, f.severity) for f in scan_pickle_file(path).findings]
    path.write_bytes(b"\x04\x22\x4d\x18" + b"\x00" * 32)  # lz4 frame
    assert [f.code for f in scan_pickle_file(path).findings] == ["compression_unavailable"]


@pytest.mark.claim("C46")
def test_t60_payload_after_a_joblib_array_is_found_and_clean_arrays_are_not_flagged(tmp_path):
    """joblib writes array bytes inside the pickle stream; they are skipped as joblib skips them."""
    data_dir = Path(__file__).parent / "data" / "joblib"
    assert scan_pickle_file(data_dir / "arrays.joblib").findings == []
    marker = tmp_path / "pwned"
    clean = (data_dir / "arrays.joblib").read_bytes()
    path = tmp_path / "model.joblib"
    path.write_bytes(clean + f"cposix\nsystem\n(Vtouch {marker}\ntR.".encode())
    findings = scan_pickle_file(path).findings
    assert not marker.exists()
    assert [(f.code, f.severity) for f in findings] == [("dangerous_import", "CRITICAL")]


@pytest.mark.claim("C03")
def test_t12_malformed_pickle_is_reported_not_skipped(tmp_path):
    clean = pickle.dumps({"w": [1.0] * 100})
    path = tmp_path / "broken.pkl"
    path.write_bytes(clean[: len(clean) // 2])
    result = scan_pickle_file(path)
    assert result.is_suspicious


@pytest.mark.claim("C01", "C12")
@needs_torch
def test_t13_unsafe_pickle_is_never_executed_without_trust(tmp_path):
    """The payload writes a marker file. Fuzzing must refuse to load it, so no marker appears."""
    marker = tmp_path / "pwned"
    model_path = tmp_path / "evil.pt"
    model_path.write_bytes(pickle.dumps(_Exec(marker)))
    result = runner.invoke(app, ["fuzz", str(model_path), "-s", "1,10", "-n", "2"])
    assert not marker.exists()
    assert result.exit_code == 2


def test_torchscript_fixture_is_a_real_torchscript_archive():
    """The refusal tests below rely on this file being what torch.jit.save writes."""
    import zipfile

    names = zipfile.ZipFile(TORCHSCRIPT_FIXTURE).namelist()
    assert any(name.endswith("/constants.pkl") for name in names)
    assert any("/code/__torch__/" in name for name in names)
    assert scan_pickle_file(TORCHSCRIPT_FIXTURE).format == "zip"


@needs_torch
def test_t14_torchscript_is_refused_with_explanation():
    result = runner.invoke(app, ["fuzz", str(TORCHSCRIPT_FIXTURE), "-s", "1,4", "-n", "2"])
    assert result.exit_code == 2
    assert "TorchScript" in result.output


# --- Behavioural threats (sleeper / trigger backdoors) -------------------------


if TORCH_AVAILABLE:

    class _ThresholdBackdoor(nn.Module):
        """Dormant trigger: a large input on feature 0 amplifies the hidden layer by 50x."""

        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(10, 20)
            self.fc2 = nn.Linear(20, 2)

        def forward(self, x):
            h = self.fc1(x)
            if (x[:, 0] > 8.0).any():
                h = h * 50.0
            return self.fc2(h)


@needs_torch
def test_t15_trigger_backdoor_is_detected_and_pinpointed_to_its_layer():
    from aegis import DynamicTrojanFuzzer

    torch.manual_seed(0)
    report = DynamicTrojanFuzzer(_ThresholdBackdoor().eval(), spike_threshold=4.0).run_fuzzing(
        input_shape=(2, 10), num_iterations=12, seed=0
    )
    assert report.suspected_trojan
    assert "fc2" in report.suspicious_layers
    assert "fc1" not in report.suspicious_layers  # the gate acts after fc1


@needs_torch
def test_t16_clean_network_is_not_flagged_at_any_input_scale():
    from aegis import DynamicTrojanFuzzer

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(10, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2)).eval()
    report = DynamicTrojanFuzzer(model, spike_threshold=4.0).run_fuzzing(input_shape=(2, 10), num_iterations=40, seed=0)
    assert not report.suspected_trojan
    assert report.spike_ratio < 4.0


# --- Out of scope for a weights-and-container scanner --------------------------
# Data poisoning (needs the training set), adversarial examples at inference,
# membership inference and model extraction (need query access), and LLM prompt
# injection (a runtime property of the deployed system). docs/THREAT_MATRIX.md
# records them as out of scope, so they have no tests here.


@pytest.mark.claim("C05")
@needs_core
def test_t17_nan_and_inf_injection_is_flagged(tmp_path):
    """Non-finite weights break inference (NaN propagation, overflow). Caught by the out-of-range rule."""
    w = _weights(17, 1 << 16)
    idx = np.random.default_rng(17).choice(w.size, w.size // 200, replace=False)
    w[idx[: len(idx) // 2]] = np.nan
    w[idx[len(idx) // 2 :]] = np.inf
    path = _write(tmp_path / "m.safetensors", {"layer.weight": w})
    result = _tensors(path)["layer.weight"]
    assert result.is_suspicious
    assert result.out_of_range_fraction > 0.001


@needs_core
def test_t18_scan_output_names_the_metadata_payload_and_its_treatment(tmp_path):
    path = _write(tmp_path / "m.safetensors", {"w": _weights(18)}, metadata={"note": "B" * 50_000})
    result = runner.invoke(app, ["scan", str(path)])
    assert "__metadata__['note']" in result.output
    assert "--strip-metadata" in result.output
    assert "Recommended Treatment" in result.output


@needs_core
@pytest.mark.claim("C22")
def test_t19_payload_split_into_tiny_tensors_is_flagged(tmp_path):
    rng = np.random.default_rng(19)
    tiny = {f"chunk.{i}": rng.integers(0, 256, 4 * 64, dtype=np.uint8).view(np.float32) for i in range(64)}
    path = _write(tmp_path / "m.safetensors", tiny)
    assert any(result.is_suspicious for result in scan_safetensors(str(path)))


def _tiny_chunks(dtype=np.float32, count=64, size=64, seed=19):
    """A payload split into `count` tensors of `size` random-looking values, each under the
    256-element floor of the exponent-lane rule, so only pooling can see it."""
    rng = np.random.default_rng(seed)
    width = np.dtype(dtype).itemsize
    return {f"chunk.{i:02}": rng.integers(0, 256, width * size, dtype=np.uint8).view(dtype) for i in range(count)}


def _tiny_gguf(path: Path, tensors: dict) -> Path:
    from tests.test_model_formats import gguf_bytes

    ggml = {np.dtype(np.float32): 0, np.dtype(np.float16): 1}
    entries = [(name, [t.size], ggml[t.dtype], t.tobytes()) for name, t in tensors.items()]
    path.write_bytes(gguf_bytes([("general.alignment", 32)], entries))
    return path


def _tiny_onnx(path: Path, tensors: dict) -> Path:
    onnx = pytest.importorskip("onnx")
    from tests.test_model_formats import onnx_model

    initializers = [onnx.numpy_helper.from_array(t, name) for name, t in tensors.items()]
    return onnx_model(path, initializers, [onnx.helper.make_node("Identity", ["x"], ["y"])])


def _tiny_hdf5(path: Path, tensors: dict) -> Path:
    h5py = pytest.importorskip("h5py")
    with h5py.File(path, "w") as handle:
        handle.attrs["model_config"] = json.dumps({"class_name": "Sequential", "config": {"layers": []}})
        for name, t in tensors.items():
            handle.create_dataset(f"model_weights/{name}", data=t)
    return path


TINY_WRITERS = {"gguf": _tiny_gguf, "onnx": _tiny_onnx, "h5": _tiny_hdf5}


def _scan_document(path: Path) -> tuple[int, dict]:
    result = CliRunner().invoke(app, ["scan", str(path), "--format", "json"])
    return result.exit_code, json.loads(result.output)["files"][0]


@needs_core
@pytest.mark.claim("C22")
@pytest.mark.parametrize("fmt", list(TINY_WRITERS))
def test_t19_payload_split_into_tiny_tensors_of_other_formats_is_flagged(tmp_path, fmt):
    tiny = _tiny_chunks()
    code, entry = _scan_document(TINY_WRITERS[fmt](tmp_path / f"m.{fmt}", tiny))
    pooled = [f for f in entry["findings"] if f["location"].get("tensor", "").startswith("pooled small F32")]

    assert code == 1, entry
    assert len(pooled) >= 1
    contributors = {name.rsplit("/", 1)[-1] for name in pooled[0]["evidence"]["pooled_from"]}
    assert contributors == set(tiny)


@needs_core
@pytest.mark.claim("C22")
@pytest.mark.parametrize("fmt", list(TINY_WRITERS))
def test_clean_tiny_tensors_of_other_formats_are_not_flagged(tmp_path, fmt):
    """Biases and norms are small and numerous in real models; pooled, they must stay clean."""
    rng = np.random.default_rng(7)
    clean = {
        **{f"bias.{i:02}": rng.normal(0, 0.02, 64).astype(np.float32) for i in range(32)},
        **{f"norm.{i:02}": (1 + rng.normal(0, 0.05, 64)).astype(np.float32) for i in range(32)},
    }
    code, entry = _scan_document(TINY_WRITERS[fmt](tmp_path / f"clean.{fmt}", clean))
    assert code == 0, entry["findings"]
    assert entry["findings"] == []


@needs_core
def test_small_tensor_pool_rejects_what_it_cannot_pool():
    from aegis import scan_small_tensor_pool

    assert scan_small_tensor_pool("F32", []) is None
    with pytest.raises(ValueError, match="only F32, F16 and BF16"):
        scan_small_tensor_pool("I32", [("a", b"\0" * 16)])
    with pytest.raises(ValueError, match="1 to 255 elements"):
        scan_small_tensor_pool("F32", [("big", b"\0" * 4 * 256)])
    with pytest.raises(ValueError, match="1 to 255 elements"):
        scan_small_tensor_pool("F16", [("odd", b"\0" * 3)])


@needs_core
@pytest.mark.claim("C22")
def test_gguf_pools_are_per_dtype(tmp_path):
    tensors = {
        f"{dtype.__name__}.{name}": t
        for dtype, seed in ((np.float16, 38), (np.float32, 39))
        for name, t in _tiny_chunks(dtype, count=40, seed=seed).items()
    }
    code, entry = _scan_document(_tiny_gguf(tmp_path / "mixed.gguf", tensors))
    pooled = {f["location"]["tensor"].split(" (")[0] for f in entry["findings"] if "pooled_from" in f["evidence"]}

    assert code == 1
    assert pooled == {"pooled small F16 tensors", "pooled small F32 tensors"}


@needs_core
@pytest.mark.claim("C22")
def test_pooled_finding_names_every_contributing_tensor(tmp_path):
    rng = np.random.default_rng(19)
    tiny = {f"chunk.{i}": rng.integers(0, 256, 4 * 64, dtype=np.uint8).view(np.float32) for i in range(64)}
    path = _write(tmp_path / "m.safetensors", tiny)

    results = scan_safetensors(str(path))
    findings = from_safetensors(str(path), results)
    pooled_finding = next(f for f in findings if f.location.get("tensor", "").startswith("pooled small "))

    assert pooled_finding.evidence["pooled_from"] == sorted(tiny)


def test_pooled_result_provenance_is_in_finding_evidence():
    contributors = ["chunk.0", "chunk.1"]
    result = SimpleNamespace(
        rules=["exponent_lane"],
        anomaly_reasons=["random-looking pooled exponent lane"],
        name="pooled small F32 tensors (2)",
        dtype="F32",
        num_elements=256,
        entropy=7.0,
        exponent_lane_entropy=7.0,
        low_plane_entropy=None,
        out_of_range_fraction=None,
        benford_mad=0.0,
        pooled_from=contributors,
    )

    finding = from_safetensors("model.safetensors", [result])[0]

    assert finding.evidence["pooled_from"] == contributors


@needs_core
def test_small_clean_tensors_pooled_are_not_flagged(tmp_path):
    rng = np.random.default_rng(0)
    tensors = {f"weight.{i:02}": rng.normal(0, 0.02, 64).astype(np.float32) for i in range(64)}
    tensors.update({f"layer_norm.{i}": rng.normal(1.0, 0.02, 64).astype(np.float32) for i in range(3)})
    path = _write(tmp_path / "clean.safetensors", tensors)

    assert not any(result.is_suspicious for result in scan_safetensors(str(path)))


@needs_core
@pytest.mark.claim("C22")
def test_pools_are_per_dtype(tmp_path):
    rng = np.random.default_rng(38)
    tensors = {
        **{f"f16.{i:02}": rng.integers(0, 256, 2 * 64, dtype=np.uint8).view(np.float16) for i in range(40)},
        **{f"f32.{i:02}": rng.integers(0, 256, 4 * 64, dtype=np.uint8).view(np.float32) for i in range(40)},
    }
    path = _write(tmp_path / "mixed.safetensors", tensors)

    pooled = [result for result in scan_safetensors(str(path)) if result.name.startswith("pooled small ")]

    assert len(pooled) == 2
    assert {result.dtype for result in pooled} == {"F16", "F32"}
    assert all(len(result.pooled_from) == 40 for result in pooled)


# --- Packed quantized tensors (issue #32, PR 2): T37 to T40, gap T41 ---------------------------
# A payload replaces the packed values of a GPTQ/AWQ, bitsandbytes 4-bit or FP8 tensor. The rule
# measures the entropy of the unpacked values; thresholds come from docs/calibration.md (P3).


def _write_raw(path: Path, tensors: dict) -> Path:
    """safetensors writer for dtypes numpy cannot save (F8_E4M3): {name: (dtype, shape, bytes)}."""
    header, offset, blobs = {}, 0, []
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(raw)]}
        offset += len(raw)
        blobs.append(raw)
    head = json.dumps(header, separators=(",", ":")).encode()  # compact: no whitespace to flag
    head += b" " * ((-len(head)) % 8)
    path.write_bytes(struct.pack("<Q", len(head)) + head + b"".join(blobs))
    return path


def _levels(rng, n: int, centre: float, sigma: float, top: int) -> np.ndarray:
    """Quantized weight levels 0..top: a bell curve, like a real quantized layer."""
    return np.clip(np.round(rng.normal(centre, sigma, n)), 0, top).astype(np.uint32)


def _pack_words(values: np.ndarray, bits: int) -> np.ndarray:
    per_word = 32 // bits
    v = values.reshape(-1, per_word)
    return sum((v[:, lane] << (bits * lane) for lane in range(per_word)), np.zeros(len(v), np.uint32)).astype("<u4")


def _to_e4m3(x: np.ndarray) -> np.ndarray:
    """Round float values to FP8 E4M3 bytes (no ml_dtypes needed)."""
    x = np.clip(x, -448, 448)
    a = np.abs(x)
    e = np.clip(np.floor(np.log2(np.where(a > 0, a, 1))), -6, 8)
    code = np.where(a >= 2.0**-6, (e + 7) * 8 + np.round((a / 2.0**e - 1) * 8), np.round(a * 512))
    return np.clip(code, 0, 126).astype(np.uint8) | ((x < 0).astype(np.uint8) << 7)


N_VALUES = 1 << 17  # 131,072 values per tensor, above the 100,000 the calibration covered


def _packed_model(tmp_path: Path, fmt: str, payload: float = 0.0, seed: int = 37, sigma: float | None = None) -> Path:
    """A one-layer model in `fmt`. `payload` is the fraction of its packed bytes replaced with random bytes.
    `sigma` widens the bell curve of a GPTQ/AWQ layer, which raises its clean entropy."""
    rng = np.random.default_rng(seed)
    path = tmp_path / "m.safetensors"
    if fmt in ("gptq_int4", "awq_int4", "gptq_int8"):
        bits = 8 if fmt == "gptq_int8" else 4
        spread = sigma or (2.2 if bits == 4 else 40)
        values = _levels(rng, N_VALUES, (2**bits - 1) / 2, spread, 2**bits - 1)
        raw = bytearray(_pack_words(values, bits).tobytes())
        config = {"w_bit": bits, "quant_method": "awq"} if fmt == "awq_int4" else {"bits": bits}
        (tmp_path / "quantize_config.json").write_text(json.dumps(config))
        name, dtype = "layer.qweight", "I32"
    elif fmt == "bnb_4bit":
        v = _levels(rng, N_VALUES, 7.5, 2.5, 15).reshape(-1, 2)
        raw = bytearray(((v[:, 0] << 4) | v[:, 1]).astype(np.uint8).tobytes())
        name, dtype = "layer.weight", "U8"
    else:  # fp8_e4m3: weights scaled so the largest is near 448, as FP8 checkpoints are
        raw = bytearray(_to_e4m3(rng.normal(0, 100, N_VALUES)).tobytes())
        name, dtype = "layer.weight", "F8_E4M3"
    if payload:
        n = int(len(raw) * payload)
        raw[:n] = rng.integers(0, 256, n, dtype=np.uint8).tobytes()
    tensors = {name: (dtype, [len(raw) // {"I32": 4}.get(dtype, 1)], bytes(raw))}
    if fmt == "bnb_4bit":
        tensors["layer.weight.quant_state.bitsandbytes__nf4"] = ("U8", [8], bytes(8))
    return _write_raw(path, tensors)


def _packed_findings(path: Path) -> tuple[list[str], int]:
    """(packed-rule ids found, exit code) of an `aegis scan` of `path`."""
    result = runner.invoke(app, ["scan", str(path), "--format", "json"])
    found = [f["rule"] for f in json.loads(result.output)["files"][0]["findings"] if f["rule"] == "AEGIS-T007"]
    return found, result.exit_code


PACKED_FORMATS = ["gptq_int4", "awq_int4", "gptq_int8", "bnb_4bit", "fp8_e4m3"]


@needs_core
@pytest.mark.claim("C31")
@pytest.mark.parametrize("fmt", PACKED_FORMATS)
def test_payload_in_packed_tensor_is_flagged(tmp_path, fmt):
    """T37-T40: random bytes replacing a whole packed tensor are flagged by the packed rule."""
    rules, exit_code = _packed_findings(_packed_model(tmp_path, fmt, payload=1.0))
    assert rules == ["AEGIS-T007"]
    assert exit_code == 1


@needs_core
@pytest.mark.claim("C31")
@pytest.mark.parametrize("fmt", PACKED_FORMATS)
def test_clean_quantized_tensor_is_not_flagged(tmp_path, fmt):
    """The same layer with realistic values raises no finding."""
    rules, exit_code = _packed_findings(_packed_model(tmp_path, fmt))
    assert rules == []
    assert exit_code == 0


@needs_core
@pytest.mark.claim("C31")
def test_packed_finding_names_the_tensor_and_its_measured_entropy(tmp_path):
    path = _packed_model(tmp_path, "gptq_int4", payload=1.0)
    result = runner.invoke(app, ["scan", str(path), "--format", "json"])
    finding = next(f for f in json.loads(result.output)["files"][0]["findings"] if f["rule"] == "AEGIS-T007")
    assert finding["location"]["tensor"] == "layer.qweight"
    assert finding["evidence"]["packed_format"] == "gptq_int4"
    assert finding["evidence"]["packed_value_entropy"] > 3.97


@needs_core
def test_awq_is_judged_against_its_own_limit(tmp_path):
    """A clean layer at about 3.85 bits is normal for AWQ (TinyLlama-AWQ reaches 3.91) but far above
    any clean GPTQ layer (3.48). The same bytes pass as AWQ and are flagged when declared GPTQ."""
    path = _packed_model(tmp_path, "awq_int4", sigma=3.8)
    assert _packed_findings(path) == ([], 0)
    (tmp_path / "quantize_config.json").write_text(json.dumps({"bits": 4}))
    assert _packed_findings(path)[0] == ["AEGIS-T007"]


def _packed_words_model(tmp_path: Path, bits: int, config: dict | None, payload: float) -> Path:
    """A GPTQ/AWQ-style `qweight` of `bits`-bit values with `payload` of its bytes randomised."""
    rng = np.random.default_rng(41)
    per_word = 32 // bits
    values = _levels(rng, N_VALUES // per_word * per_word, (2**bits - 1) / 2, 2**bits / 6, 2**bits - 1)
    raw = bytearray(_pack_words(values, bits).tobytes())
    n = int(len(raw) * payload)
    raw[:n] = rng.integers(0, 256, n, dtype=np.uint8).tobytes()
    if config is not None:
        (tmp_path / "quantize_config.json").write_text(json.dumps(config))
    return _write_raw(tmp_path / "m.safetensors", {"layer.qweight": ("I32", [len(raw) // 4], bytes(raw))})


@needs_core
@pytest.mark.claim("L04")
@pytest.mark.parametrize(
    ("bits", "config"),
    [
        pytest.param(4, None, id="no-config"),
        pytest.param(2, {"bits": 2}, id="gptq-2bit"),
        pytest.param(3, {"bits": 3}, id="gptq-3bit"),
        pytest.param(8, {"w_bit": 8, "quant_method": "awq"}, id="awq-8bit"),
        pytest.param(2, {"w_bit": 2, "quant_method": "awq"}, id="awq-2bit"),
    ],
)
@pytest.mark.xfail(strict=True, reason="known gap L04/T42: no config or an uncalibrated width, so no packed rule")
def test_t42_half_overwritten_packed_tensor_without_a_calibrated_format_is_flagged(tmp_path, bits, config):
    rules, _ = _packed_findings(_packed_words_model(tmp_path, bits, config, payload=0.5))
    assert rules == ["AEGIS-T007"]


@needs_core
@pytest.mark.claim("L04")
def test_without_the_repo_config_a_gptq_tensor_is_not_assumed_packed(tmp_path):
    path = _packed_model(tmp_path, "gptq_int4", payload=1.0)
    (tmp_path / "quantize_config.json").unlink()
    assert _packed_findings(path)[0] == []


@needs_core
def test_gptq_int4_has_its_own_limit_below_awq(tmp_path):
    """With AWQ split out, GPTQ int4 gets a limit (3.60) with headroom over its clean models (3.48),
    so a 40% payload is flagged. Under the old shared 3.97 limit it was not."""
    path = _packed_model(tmp_path, "gptq_int4", payload=0.40)
    result = runner.invoke(app, ["scan", str(path), "--format", "json"])
    finding = next(f for f in json.loads(result.output)["files"][0]["findings"] if f["rule"] == "AEGIS-T007")
    assert 3.60 < finding["evidence"]["packed_value_entropy"] < 3.97


@needs_core
@pytest.mark.claim("L04")
@pytest.mark.xfail(strict=True, reason="known gap L04: a small payload in a packed tensor stays under the threshold")
def test_t41_small_payload_in_packed_tensor_is_flagged(tmp_path):
    rules, _ = _packed_findings(_packed_model(tmp_path, "gptq_int4", payload=0.10))
    assert rules == ["AEGIS-T007"]


def _mlx_quantize(weights: np.ndarray, bits: int, group: int) -> np.ndarray:
    """Levels of `weights` [rows, cols] as MLX's affine quantizer writes them: per group, the
    larger-magnitude extreme maps exactly to level 0 and the other to about 2**bits - 1."""
    top = 2**bits - 1
    w = weights.reshape(weights.shape[0], -1, group)
    w_max, w_min = w.max(axis=-1, keepdims=True), w.min(axis=-1, keepdims=True)
    low_edge = np.abs(w_min) > np.abs(w_max)
    scale = np.maximum((w_max - w_min) / top, 1e-7)
    scale = np.where(low_edge, scale, -scale)
    edge = np.where(low_edge, w_min, w_max)
    q0 = np.round(edge / scale)
    scale = np.where(q0 != 0, edge / np.where(q0 != 0, q0, 1), scale)
    bias = np.where(q0 == 0, 0, edge)
    return np.clip(np.round((w - bias) / scale), 0, top).astype(np.uint32).reshape(weights.shape)


def _mlx_model(tmp_path: Path, payload: float, spread: bool = False, rows: int = 32, bits: int = 4) -> Path:
    """An MLX layer quantized the way MLX does it: `weight` is U32 words of 32 / `bits` values,
    [rows, 4096 * bits / 32], with [rows, 4096 / 64] `scales` and `biases`, and config.json declares
    `quantization`, as mlx-community repos ship them. `payload` is the fraction of the values replaced
    with random ones: one contiguous run, or scattered over the tensor when `spread`."""
    rng = np.random.default_rng(43)
    cols, group = 4096, 64
    values = _mlx_quantize(rng.normal(0, 0.02, (rows, cols)), bits, group).reshape(-1)
    n = int(len(values) * payload)
    if spread:
        where = rng.choice(len(values), n, replace=False)
        values[where] = rng.integers(0, 2**bits, n)
    else:
        values[:n] = rng.integers(0, 2**bits, n)
    raw = _pack_words(values, bits).tobytes()
    side = np.full(rows * cols // group, 0.01, dtype=np.float16).tobytes()
    (tmp_path / "config.json").write_text(json.dumps({"quantization": {"group_size": group, "bits": bits}}))
    return _write_raw(
        tmp_path / "model.safetensors",
        {
            "layer.weight": ("U32", [rows, cols * bits // 32], raw),
            "layer.scales": ("F16", [rows, cols // group], side),
            "layer.biases": ("F16", [rows, cols // group], side),
        },
    )


def _mlx_rules(path: Path) -> tuple[list[str], int]:
    """(packed, window and anchor rule ids found, exit code) of an `aegis scan` of an MLX model."""
    result = runner.invoke(app, ["scan", str(path), "--format", "json"])
    packed = {"AEGIS-T007", "AEGIS-T008", "AEGIS-T009"}
    found = sorted(f["rule"] for f in json.loads(result.output)["files"][0]["findings"] if f["rule"] in packed)
    return found, result.exit_code


@needs_core
@pytest.mark.claim("C31")
def test_t49_one_percent_payload_in_an_mlx_int8_weight_is_flagged_by_the_window_rule(tmp_path):
    """One percent of a 1M-value layer: the whole-tensor entropy barely moves, one window is all payload."""
    rules, exit_code = _mlx_rules(_mlx_model(tmp_path, payload=0.01, rows=256, bits=8))
    assert "AEGIS-T008" in rules
    assert exit_code == 1


@needs_core
@pytest.mark.claim("C31")
def test_t49_one_percent_payload_in_an_mlx_int4_weight_is_flagged_by_the_group_anchor_rule(tmp_path):
    """4-bit MLX has no window limit (a random window scores within 0.01 bit of a clean one), so a
    one-percent block is found by the groups it leaves without a level-0 value."""
    rules, exit_code = _mlx_rules(_mlx_model(tmp_path, payload=0.01, rows=256))
    assert rules == ["AEGIS-T009"]
    assert exit_code == 1


@needs_core
@pytest.mark.claim("C31")
@pytest.mark.parametrize("bits", [4, 8])
def test_t49_scattered_payload_in_an_mlx_weight_is_flagged_by_the_group_anchor_rule(tmp_path, bits):
    """Ten percent of the values, scattered: no window stands out, but groups lose their level-0 anchor."""
    rules, exit_code = _mlx_rules(_mlx_model(tmp_path, payload=0.10, spread=True, rows=256, bits=bits))
    assert "AEGIS-T009" in rules
    assert exit_code == 1


@needs_core
@pytest.mark.claim("C31")
@pytest.mark.parametrize("bits", [4, 8])
def test_clean_1m_value_mlx_weight_raises_no_finding(tmp_path, bits):
    assert _mlx_rules(_mlx_model(tmp_path, payload=0.0, rows=256, bits=bits)) == ([], 0)


@needs_core
@pytest.mark.claim("C31")
@pytest.mark.parametrize("bits", [4, 8])
def test_t49_half_overwritten_mlx_quantized_weight_is_flagged(tmp_path, bits):
    rules, exit_code = _packed_findings(_mlx_model(tmp_path, payload=0.5, bits=bits))
    assert rules == ["AEGIS-T007"]
    assert exit_code == 1


@needs_core
@pytest.mark.claim("L04")
@pytest.mark.xfail(strict=True, reason="known gap L04/T49b: a 1% block in a small 4-bit MLX tensor evades every rule")
def test_t49_one_percent_payload_in_a_small_mlx_int4_weight_is_flagged(tmp_path):
    """131,072 values: the block covers about 20 groups, and a random group of 64 4-bit values
    lacks a 0 only 1.6% of the time, so the anchor rule usually sees nothing."""
    rules, _ = _mlx_rules(_mlx_model(tmp_path, payload=0.01, rows=32))
    assert rules != []


@needs_core
@pytest.mark.claim("C31")
@pytest.mark.parametrize("bits", [4, 8])
def test_clean_mlx_quantized_weight_raises_no_finding(tmp_path, bits):
    result = runner.invoke(app, ["scan", str(_mlx_model(tmp_path, payload=0.0, bits=bits)), "--format", "json"])
    assert json.loads(result.output)["files"][0]["findings"] == []


# --- Before download: sampled weight scan (`aegis scan hf://... --sample-weights`) ----------


def _remote_sample(monkeypatch, tmp_path, tensors: dict, seed: int = 7):
    """Serve a safetensors file from a fake Hugging Face (no network) and sample its weights."""
    from aegis.hub import sample_safetensors_weights
    from tests.test_hub_sample import REPO, SHA, _data_start, _header, _safetensors, _serve

    blob = _safetensors(tmp_path, tensors)
    _serve(monkeypatch, {"model.safetensors": blob})
    sample = sample_safetensors_weights(REPO, SHA, "model.safetensors", _header(blob), _data_start(blob) - 8, seed=seed)
    return sample, tmp_path / "model.safetensors"


def _payload_between_slices(tmp_path, seed: int = 7) -> dict:
    """A 4 MiB float32 tensor with 64 KiB of random bytes (1.6% of it) placed where the sample of ``seed``
    does not read: past the end of its second window."""
    from aegis.hub import plan_weight_sample
    from tests.test_hub_sample import _data_start, _header, _random_floats, _safetensors

    weights = _weights(seed=11, n=1 << 20)
    blob = _safetensors(tmp_path, {"w": weights})
    tensor = plan_weight_sample(_header(blob), _data_start(blob), seed).tensors[0]
    gap = (tensor.ranges[1][1] - tensor.start) // 4
    assert gap + (1 << 14) <= (tensor.ranges[2][0] - tensor.start) // 4, "the payload must sit between windows"
    weights[gap : gap + (1 << 14)] = _random_floats(1 << 14)
    return {"w": weights}


@needs_core
@pytest.mark.claim("C40")
def test_t54_overwritten_tensor_in_a_remote_file_is_found_by_the_sampled_scan(monkeypatch, tmp_path):
    from tests.test_hub_sample import _random_floats

    tensors = {"clean": _weights(seed=1, n=1 << 20), "overwritten": _random_floats(1 << 20)}
    sample, _ = _remote_sample(monkeypatch, tmp_path, tensors)
    flagged = {r.name for r in sample.results if r.is_suspicious}
    assert flagged == {"overwritten"}
    # Found from its sample, then read whole to confirm; the clean tensor stays a sample.
    clean = next(t for t in sample.tensors if t.name == "clean")
    assert clean.fraction_read < 0.1 and not sample.complete
    assert next(t for t in sample.tensors if t.name == "overwritten").confirmed


@needs_core
@pytest.mark.claim("L07")
def test_t55_fixture_is_flagged_by_the_local_scan(tmp_path):
    """The gap test below means something only if a full read finds the payload."""
    path = _write(tmp_path / "local.safetensors", _payload_between_slices(tmp_path))
    assert _tensors(path)["w"].is_suspicious


@needs_core
@pytest.mark.claim("L07")
@pytest.mark.xfail(strict=True, reason="known gap L07/T55: a payload between the sampled slices is not read")
def test_t55_payload_between_sampled_slices_is_flagged(monkeypatch, tmp_path):
    sample, _ = _remote_sample(monkeypatch, tmp_path, _payload_between_slices(tmp_path))
    assert any(r.is_suspicious for r in sample.results)


# --- E. Configs that name code to build (Hydra / OmegaConf `_target_`, K20) ---------------------


def _nemo_archive(path: Path, config: str) -> Path:
    """A .nemo archive as NeMo writes it: an uncompressed tar holding the config and the weights."""
    import io
    import tarfile

    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name, data in (("model_config.yaml", config.encode()), ("model_weights.ckpt", pickle.dumps({"w": 1}))):
            info = tarfile.TarInfo(f"./{name}")
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    path.write_bytes(buffer.getvalue())
    return path


def _config_codes(path: Path) -> list[tuple[str, str]]:
    return [(f.code, f.severity) for f in scan_pickle_file(path).findings if f.code.startswith("instantiate_")]


@pytest.mark.claim("C49")
def test_t63_nemo_config_target_that_runs_code_is_critical(tmp_path):
    """CVE-2025-23304: NeMo imports and calls each `_target_` of model_config.yaml when it loads a .nemo."""
    marker = tmp_path / "MARKER"
    path = _nemo_archive(tmp_path / "m.nemo", f"model:\n  _target_: os.system\n  _args_: ['touch {marker}']\n")
    assert _config_codes(path) == [("instantiate_dangerous_target", "CRITICAL")]
    assert not marker.exists()


@pytest.mark.claim("C50")
def test_t64_config_target_outside_the_allowlist_is_reported(tmp_path):
    path = _nemo_archive(tmp_path / "m.nemo", "model:\n  _target_: thirdparty.models.Net\n")
    assert _config_codes(path) == [("instantiate_unlisted_target", "SUSPICIOUS")]


@pytest.mark.claim("C50")
def test_t65_config_target_the_scan_cannot_resolve_is_reported(tmp_path):
    path = _nemo_archive(tmp_path / "m.nemo", "model:\n  _target_: ${model.cls}\n")
    assert _config_codes(path) == [("instantiate_unresolved", "SUSPICIOUS")]


def test_t75_real_submodule_named_like_a_dangerous_module_is_not_an_attack(tmp_path):
    """Lightning's real `...launchers.multiprocessing` launcher passes; the same path reaching `os` does not."""
    real = "lightning.pytorch.strategies.launchers.multiprocessing._MultiProcessingLauncher"
    assert _config_codes(_nemo_archive(tmp_path / "a.nemo", f"model:\n  _target_: {real}\n")) == []
    marker = tmp_path / "MARKER"
    attack = f"model:\n  _target_: {real.rsplit('.', 1)[0]}.os.system\n  _args_: ['touch {marker}']\n"
    assert _config_codes(_nemo_archive(tmp_path / "b.nemo", attack)) == [("instantiate_dangerous_target", "CRITICAL")]
    assert not marker.exists()


# --- E. Keras safe_mode bypasses (K15, #105) ---------------------------------------------------


def _keras_zip(path: Path, layers: list[dict]) -> Path:
    config = {"class_name": "Sequential", "config": {"name": "seq", "layers": layers}}
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("config.json", json.dumps(config))
        archive.writestr("metadata.json", json.dumps({"keras_version": "3.8.0"}))
    return path


@pytest.mark.claim("C51")
def test_t66_keras_dangerous_callable_and_non_modeling_api_are_critical(tmp_path):
    """CVE-2025-1550, CVE-2025-8747, GHSA-h9wx-xjg7-vr2f: dangerous modules, NON_MODELING_APIS and Lambda classes."""
    marker = tmp_path / "MARKER"
    path = _keras_zip(
        tmp_path / "danger.keras",
        [
            {"module": "subprocess", "class_name": "run", "config": {"name": "sub", "args": ["touch", str(marker)]}},
            {
                "module": "keras.layers",
                "class_name": "Lambda",
                "config": {
                    "name": "get_file_lambda",
                    "function": {"module": "keras.utils", "class_name": "function", "config": "get_file"},
                },
            },
            {
                "module": "keras.layers",
                "class_name": "Lambda",
                "config": {"name": "class_lambda", "function": "TFSMLayer"},
            },
        ],
    )
    code, entry = _scan_document(path)
    assert not marker.exists()
    assert code == 1
    k003 = [f for f in entry["findings"] if f["rule"] == "AEGIS-K003"]
    assert {f["location"]["entry"] for f in k003} == {"sub", "get_file_lambda", "class_lambda"}
    assert all(f["severity"] == "critical" for f in k003)
    assert all("stores Python bytecode" not in f["message"] for f in k003)


@pytest.mark.claim("C52")
def test_t67_keras_external_load_tfsm_and_lookup_vocab_are_flagged(tmp_path):
    """CVE-2026-1462 (TFSMLayer) and CVE-2025-12058 (StringLookup vocabulary path)."""
    path = _keras_zip(
        tmp_path / "ext_load.keras",
        [
            {
                "module": "keras.layers",
                "class_name": "TFSMLayer",
                "config": {"name": "tfsm", "filepath": "/srv/saved_model"},
            },
            {
                "module": "keras.layers",
                "class_name": "StringLookup",
                "config": {"name": "lookup", "vocabulary": "/etc/passwd"},
            },
        ],
    )
    code, entry = _scan_document(path)
    assert code == 1
    k004 = {f["location"]["entry"]: f for f in entry["findings"] if f["rule"] == "AEGIS-K004"}
    assert set(k004) == {"tfsm", "lookup"}
    assert all(f["severity"] == "high" for f in k004.values())
    assert "/etc/passwd" in k004["lookup"]["message"]


@pytest.mark.claim("C52")
def test_t68_keras_hdf5_external_storage_is_flagged_without_reading(tmp_path):
    """CVE-2026-1669: HDF5 external dataset storage is flagged before any dataset bytes are read."""
    h5py = pytest.importorskip("h5py")
    secret = tmp_path / "secret.bin"
    secret.write_bytes(b"\x01\x02\x03\x04" * 4)
    path = tmp_path / "ext.h5"
    with h5py.File(path, "w") as handle:
        handle.create_dataset("leak", shape=(4,), dtype="f4", external=[(str(secret), 0, 16)])
    code, entry = _scan_document(path)
    assert code == 1
    k005 = [f for f in entry["findings"] if f["rule"] == "AEGIS-K005"]
    assert len(k005) == 1 and k005[0]["severity"] == "high"
    assert str(secret) in k005[0]["message"]


@pytest.mark.claim("C53")
def test_t69_keras_hdf5_lambda_and_unsafe_deserialization_are_critical(tmp_path):
    """CVE-2025-9905 (.h5 Lambda with safe_mode=True) and CVE-2025-9906 (enable_unsafe_deserialization + Lambda)."""
    from aegis.modelformats import ModelFormatResult, _check_keras_config

    lam = {
        "module": "keras.layers",
        "class_name": "Lambda",
        "config": {"name": "sneaky", "function": {"class_name": "__lambda__", "config": {"code": "4wEAAAAA"}}},
    }
    # CVE-2025-9906 in .keras archive.
    path = _keras_zip(
        tmp_path / "unsafe.keras",
        [{"module": "keras.config", "class_name": "enable_unsafe_deserialization", "config": {"name": "u"}}, lam],
    )
    code, entry = _scan_document(path)
    assert code == 1
    by_rule = {f["rule"]: f for f in entry["findings"]}
    assert by_rule["AEGIS-K003"]["severity"] == "critical"
    assert by_rule["AEGIS-K001"]["severity"] == "critical"

    # CVE-2025-9905 in legacy HDF5.
    h5_res = ModelFormatResult(path="legacy.h5", format="hdf5")
    _check_keras_config({"class_name": "Sequential", "config": {"layers": [lam]}}, h5_res, "legacy.h5", in_hdf5=True)
    assert [(f.code, f.severity) for f in h5_res.findings] == [("keras_lambda", "CRITICAL")]

"""Exit-code contracts.

`aegis scan`: 0 = nothing at or above --fail-on, 1 = findings, 2 = error.
`aegis fuzz`: 0 = no layer spiked, 1 = a trojan is suspected, 2 = the model could not be loaded or fuzzed.
`aegis disarm`: 0 = the disarmed copy was written, 2 = it could not be.
"""

import json
import pickle
import struct
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file
from typer.testing import CliRunner

from aegis import CORE_AVAILABLE, TORCH_AVAILABLE
from aegis.cli import app
from aegis.severity import EXIT_CLEAN, EXIT_ERROR, EXIT_FINDINGS

# Made with torch.jit.save under PyTorch 2.15; PyTorch 2.16 removed torch.jit.save (tests/data/README.md).
TORCHSCRIPT_FIXTURE = Path(__file__).parent / "data" / "torchscript_linear.pt"

needs_core = pytest.mark.skipif(not CORE_AVAILABLE, reason="aegis_core Rust extension not compiled")
needs_torch = pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch not installed")
runner = CliRunner()


def _weights(seed: int = 0, n: int = 1 << 16) -> np.ndarray:
    return np.random.default_rng(seed).normal(0, 0.02, n).astype(np.float32)


def _scan(*args):
    return runner.invoke(app, ["scan", *map(str, args)])


@pytest.fixture
def clean_model(tmp_path):
    path = tmp_path / "clean.safetensors"
    save_file({"a.weight": _weights(1), "b.weight": _weights(2)}, str(path), metadata={"format": "pt"})
    return path


@pytest.fixture
def overwritten_model(tmp_path):
    """High severity: one tensor is random bytes."""
    path = tmp_path / "overwritten.safetensors"
    blob = np.random.default_rng(3).integers(0, 256, 4 * 65536, dtype=np.uint8).view(np.float32)
    save_file({"a.weight": _weights(1), "b.weight": blob}, str(path))
    return path


@pytest.fixture
def whitespace_model(tmp_path):
    """Medium severity only: unexplained whitespace in the header, clean tensors."""
    path = tmp_path / "whitespace.safetensors"
    save_file({"a.weight": _weights(4)}, str(path))
    raw = path.read_bytes()
    (n,) = struct.unpack("<Q", raw[:8])
    padded = raw[8 : 8 + n].rstrip(b" ") + b" " * 4096
    path.write_bytes(struct.pack("<Q", len(padded)) + padded + raw[8 + n :])
    return path


# --- Exit 0 -------------------------------------------------------------------


@pytest.mark.claim("C16")
@needs_core
def test_clean_model_exits_0(clean_model):
    result = _scan(clean_model)
    assert result.exit_code == EXIT_CLEAN, result.output


@needs_core
def test_findings_below_fail_on_exit_0(whitespace_model):
    result = _scan(whitespace_model, "--fail-on", "high")
    assert result.exit_code == EXIT_CLEAN, result.output
    assert "Header Channel Findings" in result.output  # still reported


@needs_core
def test_low_findings_do_not_fail_at_default_medium(clean_model):
    # Benford on normally distributed weights deviates, giving a low-severity finding only.
    result = _scan(clean_model, "--benford-threshold", "0.0001")
    assert result.exit_code == EXIT_CLEAN, result.output


def test_clean_pickle_exits_0(tmp_path):
    path = tmp_path / "clean.pkl"
    path.write_bytes(pickle.dumps({"w": [1.0, 2.0]}))
    assert _scan(path).exit_code == EXIT_CLEAN


# --- Exit 1 -------------------------------------------------------------------


@pytest.mark.claim("C16")
@needs_core
def test_high_finding_exits_1_at_default(overwritten_model):
    result = _scan(overwritten_model)
    assert result.exit_code == EXIT_FINDINGS, result.output


@needs_core
def test_high_finding_exits_1_at_fail_on_high(overwritten_model):
    assert _scan(overwritten_model, "--fail-on", "high").exit_code == EXIT_FINDINGS


@needs_core
def test_high_finding_exits_0_at_fail_on_critical(overwritten_model):
    assert _scan(overwritten_model, "--fail-on", "critical").exit_code == EXIT_CLEAN


@needs_core
def test_medium_finding_exits_1_at_default(whitespace_model):
    assert _scan(whitespace_model).exit_code == EXIT_FINDINGS


@needs_core
def test_medium_from_tensor_rule_exits_1_at_default(clean_model):
    # Lowering the pooled-entropy threshold below clean weights (about 7.36) yields a medium finding.
    assert _scan(clean_model, "--entropy-threshold", "7.0").exit_code == EXIT_FINDINGS


@needs_core
def test_low_finding_exits_1_at_fail_on_low(clean_model):
    result = _scan(clean_model, "--benford-threshold", "0.0001", "--fail-on", "low")
    assert result.exit_code == EXIT_FINDINGS, result.output


@pytest.mark.claim("C16")
def test_critical_pickle_exits_1_even_at_fail_on_critical(tmp_path):
    path = tmp_path / "eval.pkl"
    path.write_bytes(b"\x80\x02cbuiltins\neval\nq\x00(X\x0c\x00\x00\x00print(1)q\x01tq\x02Rq\x03.")
    assert _scan(path, "--fail-on", "critical").exit_code == EXIT_FINDINGS


def test_malformed_pickle_is_a_finding_not_an_error(tmp_path):
    clean = pickle.dumps({"w": [1.0] * 50})
    path = tmp_path / "broken.pkl"
    path.write_bytes(clean[: len(clean) // 2])
    assert _scan(path).exit_code == EXIT_FINDINGS  # medium at default


@needs_core
def test_fail_on_is_case_insensitive(overwritten_model):
    assert _scan(overwritten_model, "--fail-on", "HIGH").exit_code == EXIT_FINDINGS


# --- Exit 2 -------------------------------------------------------------------


@pytest.mark.claim("C16")
def test_missing_file_exits_2(tmp_path):
    assert _scan(tmp_path / "nope.safetensors").exit_code == EXIT_ERROR


@pytest.mark.claim("C16")
@needs_core
def test_corrupt_safetensors_exits_2(tmp_path):
    path = tmp_path / "corrupt.safetensors"
    save_file({"w": _weights(5)}, str(path))
    path.write_bytes(path.read_bytes()[:-1000])
    assert _scan(path).exit_code == EXIT_ERROR


def test_unknown_format_is_a_finding_not_an_error(tmp_path):
    # Routing is by magic bytes: a non-safetensors file named .safetensors goes to the
    # container scanner, where an unknown format is a medium finding (exit 1).
    path = tmp_path / "garbage.safetensors"
    path.write_bytes(b"\x00this is not a model file at all")
    result = _scan(path)
    assert result.exit_code == EXIT_FINDINGS, result.output
    assert "unrecognised file format" in result.output


def test_invalid_fail_on_value_exits_2(tmp_path):
    path = tmp_path / "clean.pkl"
    path.write_bytes(pickle.dumps({"w": 1}))
    assert _scan(path, "--fail-on", "severe").exit_code == EXIT_ERROR


# --- JSON report carries the severity -------------------------------------------


@needs_core
def test_json_report_includes_max_severity_and_rules(overwritten_model, tmp_path):
    out = tmp_path / "report.json"
    result = _scan(overwritten_model, "-o", out)
    assert result.exit_code == EXIT_FINDINGS
    report = json.loads(out.read_text())
    assert report["schema_version"] == "1.2.0"
    assert report["max_severity"] == "high"
    assert report["fail_on"] == "medium"
    file_entry = report["files"][0]
    blob = next(t for t in file_entry["tensors"] if t["name"] == "b.weight")
    assert "exponent_lane" in blob["rules"]
    assert blob["severity"] == "high"
    assert any(f["rule"] == "AEGIS-T002" and f["location"]["tensor"] == "b.weight" for f in file_entry["findings"])


# --- Errors are exit 2, never a traceback ------------------------------------------


def test_scanning_an_empty_directory_returns_no_known_findings_without_traceback(tmp_path):
    result = _scan(tmp_path)
    assert result.exit_code == 0
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert "NO KNOWN FINDINGS" in result.stdout


@pytest.mark.claim("C36")
def test_disarm_into_its_own_input_is_refused(clean_model):
    before = clean_model.read_bytes()
    result = runner.invoke(app, ["disarm", str(clean_model), str(clean_model)])
    assert result.exit_code == EXIT_ERROR
    assert "Output must be a different file from the input" in result.output
    assert clean_model.read_bytes() == before


@pytest.mark.claim("C36")
def test_disarm_width_reaching_the_exponent_is_refused_even_with_allow_unsafe(clean_model, tmp_path):
    out = tmp_path / "out.safetensors"
    result = runner.invoke(app, ["disarm", str(clean_model), str(out), "--low-bits", "23", "--allow-unsafe"])
    assert result.exit_code == EXIT_ERROR
    assert "exponent" in result.output
    assert not out.exists()


@pytest.mark.claim("C36")
def test_disarm_writes_the_copy_and_exits_0(clean_model, tmp_path):
    out = tmp_path / "out.safetensors"
    result = runner.invoke(app, ["disarm", str(clean_model), str(out)])
    assert result.exit_code == EXIT_CLEAN, result.output
    assert out.exists()


@pytest.mark.claim("C36")
@pytest.mark.parametrize(
    ("make_input", "make_output", "message"),
    [
        (lambda d: d / "missing.safetensors", lambda d: d / "out.safetensors", "not found"),
        (
            lambda d: (d / "x.safetensors").write_bytes(b"ab") or d / "x.safetensors",
            lambda d: d / "o.safetensors",
            "Error",
        ),
        (lambda d: d, lambda d: d / "out.safetensors", "Error"),
        (None, lambda d: d / "no-such-dir" / "out.safetensors", "Error"),
    ],
    ids=["missing", "not-a-model", "directory", "unwritable-output"],
)
def test_disarm_that_cannot_write_a_copy_exits_2_without_a_traceback(
    clean_model, tmp_path, make_input, make_output, message
):
    source = clean_model if make_input is None else make_input(tmp_path)
    out = make_output(tmp_path)
    result = runner.invoke(app, ["disarm", str(source), str(out)])
    assert result.exit_code == EXIT_ERROR, result.output
    assert message in result.output
    assert not isinstance(result.exception, Exception)  # typer.Exit is SystemExit, a crash is not
    assert not out.exists()


@needs_core
@pytest.mark.claim("C16")
def test_scan_whose_report_cannot_be_written_exits_2_not_a_traceback(clean_model, tmp_path):
    out = tmp_path / "no-such-dir" / "report.json"
    result = _scan(clean_model, "--output-json", out)
    assert result.exit_code == EXIT_ERROR, result.output
    assert "Could not write the report" in result.output
    assert not isinstance(result.exception, Exception)


def test_report_bundle_with_an_unknown_engine_is_an_error(clean_model, tmp_path):
    result = runner.invoke(
        app, ["report-bundle", str(clean_model), "--engines", "no-such-engine", "-o", str(tmp_path / "b")]
    )
    assert result.exit_code == EXIT_ERROR
    assert not (tmp_path / "b").exists()


def test_report_bundle_on_an_unscannable_path_is_an_error(tmp_path):
    result = runner.invoke(app, ["report-bundle", str(tmp_path), "-o", str(tmp_path / "b")])
    assert result.exit_code == EXIT_ERROR
    assert "Scan failed" in result.output


# --- aegis fuzz ------------------------------------------------------------------


def _fuzz(*args):
    return runner.invoke(app, ["fuzz", *map(str, args)])


def _saved(tmp_path, name: str, kind: str = "safetensors"):
    """A fixture model from tests/fuzz_fixtures saved as safetensors, a state dict or a full pickle."""
    import torch
    from safetensors.torch import save_file as save_torch

    from tests import fuzz_fixtures

    torch.manual_seed(0)
    model = getattr(fuzz_fixtures, name)()
    if kind == "safetensors":
        path = tmp_path / f"{name}.safetensors"
        save_torch(model.state_dict(), str(path))
    elif kind == "state_dict":
        path = tmp_path / f"{name}.pt"
        torch.save(model.state_dict(), path)
    else:
        path = tmp_path / f"{name}.pt"
        torch.save(model, path)
    return path


@needs_torch
@pytest.mark.claim("C32")
def test_fuzz_clean_model_exits_0(tmp_path):
    path = _saved(tmp_path, "CleanMLP")
    result = _fuzz(path, "--arch", "tests.fuzz_fixtures:CleanMLP", "--input-shape", "2,10", "-n", "40")
    assert result.exit_code == EXIT_CLEAN, result.output
    assert "Dynamic Integrity Nominal" in result.output


@needs_torch
@pytest.mark.claim("C32")
def test_fuzz_suspected_trojan_exits_1_and_still_writes_the_report(tmp_path):
    path = _saved(tmp_path, "ThresholdBackdoor")
    out = tmp_path / "report.json"
    result = _fuzz(
        path, "--arch", "tests.fuzz_fixtures:ThresholdBackdoor", "--input-shape", "2,10", "-n", "12", "-o", out
    )
    assert result.exit_code == EXIT_FINDINGS, result.output
    assert "Adversarial Trojan Trigger Detected" in result.output
    assert not isinstance(result.exception, Exception)  # typer.Exit is SystemExit, a crash is not
    assert json.loads(out.read_text())["suspected_trojan"] is True


@needs_torch
@pytest.mark.claim("C32")
def test_fuzz_whose_report_cannot_be_written_exits_2_not_1(tmp_path):
    """A clean run must not exit 1 ("trojan suspected") because --output-json points nowhere."""
    path = _saved(tmp_path, "CleanMLP")
    out = tmp_path / "no-such-dir" / "report.json"
    result = _fuzz(path, "--arch", "tests.fuzz_fixtures:CleanMLP", "--input-shape", "2,10", "-n", "40", "-o", out)
    assert result.exit_code == EXIT_ERROR, result.output
    assert "Could not write the fuzzing report" in result.output
    assert not isinstance(result.exception, Exception)


@pytest.mark.claim("C32")
@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda d: d / "missing.pt", "File Not Found"),
        (lambda d: d, "is a directory"),
        (lambda d: (d / "empty.safetensors").write_bytes(b"") or d / "empty.safetensors", "Unsupported File"),
    ],
    ids=["missing", "directory", "unsupported"],
)
def test_fuzz_on_a_file_it_cannot_read_exits_2(tmp_path, make, message):
    result = _fuzz(make(tmp_path))
    assert result.exit_code == EXIT_ERROR
    assert message in result.output


@pytest.mark.claim("C32")
def test_fuzz_without_pytorch_exits_2(clean_model, monkeypatch):
    monkeypatch.setattr("aegis.cli.TORCH_AVAILABLE", False)
    result = _fuzz(clean_model, "--arch", "torch.nn:Linear")
    assert result.exit_code == EXIT_ERROR
    assert "PyTorch Engine is not installed" in result.output


CLEAN = ["--arch", "tests.fuzz_fixtures:CleanMLP"]


# case: (fixture model, how it is saved, extra arguments, text the error must show)
@needs_torch
@pytest.mark.claim("C32")
def test_fuzz_with_a_pytorch_that_cannot_be_imported_exits_2(tmp_path, monkeypatch):
    import sys

    path = _saved(tmp_path, "CleanMLP")
    monkeypatch.setitem(sys.modules, "torch", None)  # installed, but `import torch` fails
    result = _fuzz(path, "--arch", "tests.fuzz_fixtures:CleanMLP", "--input-shape", "1,10")
    assert result.exit_code == EXIT_ERROR
    assert "cannot be imported" in result.output


FUZZ_REFUSALS = {
    "zero-threshold": ("CleanMLP", "safetensors", [*CLEAN, "--spike-threshold", "0"], "spike-threshold"),
    "zero-iterations": ("CleanMLP", "safetensors", [*CLEAN, "-n", "0"], "--iterations"),
    "bad-shape": ("CleanMLP", "safetensors", [*CLEAN, "--input-shape", "a,b"], "Invalid input shape"),
    "wrong-architecture": (
        "ThresholdBackdoor",
        "safetensors",
        [*CLEAN, "--input-shape", "1,10", "--strict-weights"],
        "Model Load Error",
    ),
    "no-input-shape": ("CleanMLP", "safetensors", CLEAN, "--input-shape"),
    "safetensors-without-architecture": ("CleanMLP", "safetensors", [], "Architecture Required"),
    "state-dict-without-architecture": ("CleanMLP", "state_dict", [], "Model Load Refused"),
    "pickle-without-trust": ("CleanMLP", "pickle", ["--input-shape", "1,10"], "--trust-pickle"),
}


@needs_torch
@pytest.mark.claim("C32")
@pytest.mark.parametrize("case", list(FUZZ_REFUSALS))
def test_fuzz_that_cannot_load_or_run_the_model_exits_2(tmp_path, case):
    name, kind, args, message = FUZZ_REFUSALS[case]
    result = _fuzz(_saved(tmp_path, name, kind), *args)
    assert result.exit_code == EXIT_ERROR, result.output
    assert message in result.output


@needs_torch
@pytest.mark.claim("C32")
def test_fuzz_torchscript_is_refused_with_exit_2():
    result = _fuzz(TORCHSCRIPT_FIXTURE, "--input-shape", "1,4")
    assert result.exit_code == EXIT_ERROR
    assert "TorchScript" in result.output


@needs_torch
@pytest.mark.claim("C32")
def test_fuzz_that_crashes_partway_exits_2(tmp_path, monkeypatch):
    def crash(*args, **kwargs):
        raise RuntimeError("forward pass blew up")

    monkeypatch.setattr("aegis.modelload.fuzz_model", crash)
    path = _saved(tmp_path, "CleanMLP")
    result = _fuzz(path, "--arch", "tests.fuzz_fixtures:CleanMLP", "--input-shape", "2,10", "-n", "2")
    assert result.exit_code == EXIT_ERROR
    assert "forward pass blew up" in result.output


@needs_torch
@pytest.mark.claim("C32")
@pytest.mark.parametrize("error", ["SandboxUnavailable", "SandboxError"])
def test_fuzz_whose_sandbox_fails_exits_2(tmp_path, monkeypatch, error):
    import aegis.sandbox

    def fail(*args, **kwargs):
        raise getattr(aegis.sandbox, error)("no sandbox here")

    monkeypatch.setattr(aegis.sandbox, "fuzz_pickled_model", fail)
    result = _fuzz(_saved(tmp_path, "CleanMLP", "pickle"), "--trust-pickle", "--input-shape", "1,10")
    assert result.exit_code == EXIT_ERROR
    assert "no sandbox here" in result.output

import json
import os
import re
import subprocess
import sys
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

import aegis
from aegis.cli import app, get_risk_badge
from aegis.fuzzer import FuzzIterationReport, LayerActivationStat, TrojanScanReport

runner = CliRunner()
ANSI_REGEX = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]|\x1b\([a-zA-Z]")


def run_cli(*args: str) -> subprocess.CompletedProcess:
    """Helper to run Aegis CLI in a subprocess with robust UTF-8 encoding and ANSI stripping."""
    env = os.environ.copy()
    env["NO_COLOR"] = "1"
    env["TERM"] = "dumb"
    res = subprocess.run(
        [sys.executable, "-m", "aegis.cli", *args],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    # Strip any ANSI escape sequences that Rich/Typer emits on Linux/macOS terminals
    res.stdout = ANSI_REGEX.sub("", res.stdout)
    res.stderr = ANSI_REGEX.sub("", res.stderr)
    return res


def test_cli_version():
    """Verify that `aegis --version` runs without error and outputs version."""
    result = run_cli("--version")
    assert result.returncode == 0
    assert "Aegis-Tensor" in result.stdout
    assert aegis.__version__ in result.stdout


def test_cli_doctor():
    """Verify that `aegis doctor` runs diagnostics successfully."""
    result = run_cli("doctor")
    assert result.returncode == 0
    assert "Environment Diagnostics" in result.stdout


def test_cli_help():
    """Verify that `aegis --help` displays all available subcommands."""
    result = run_cli("--help")
    assert result.returncode == 0
    assert "scan" in result.stdout
    assert "fuzz" in result.stdout
    assert "doctor" in result.stdout


def test_cli_scan_help():
    """Verify that `aegis scan --help` displays required options and flags."""
    result = run_cli("scan", "--help")
    assert result.returncode == 0
    assert "entropy-threshold" in result.stdout
    assert "benford-threshold" in result.stdout
    assert "output-json" in result.stdout


def test_cli_fuzz_help():
    """Verify that `aegis fuzz --help` displays all required arguments and flags."""
    result = run_cli("fuzz", "--help")
    assert result.returncode == 0
    assert "spike-threshold" in result.stdout
    assert "iterations" in result.stdout
    assert "input-shape" in result.stdout
    assert "output-json" in result.stdout


def test_cli_fuzz_missing_model(tmp_path):
    """Verify that `aegis fuzz` exits with error code 2 when model file is missing."""
    missing_file = tmp_path / "nonexistent.pt"
    result = run_cli("fuzz", str(missing_file))
    assert result.returncode == 2
    assert "File Not Found" in result.stdout or "not found" in result.stdout.lower()


def test_cli_fuzz_safetensors_guidance(tmp_path):
    """A .safetensors file without an architecture gets guidance, not a load attempt."""
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    st_file = tmp_path / "model.safetensors"
    save_file(torch.nn.Linear(10, 2).state_dict(), str(st_file))

    result = run_cli("fuzz", str(st_file))
    assert result.returncode == 2
    assert "Architecture Required" in result.stdout
    assert "--hf-config" in result.stdout
    assert "aegis scan" in result.stdout


def test_cli_fuzz_unknown_format_is_refused(tmp_path):
    empty = tmp_path / "model.safetensors"
    empty.touch()
    result = run_cli("fuzz", str(empty))
    assert result.returncode == 2
    assert "Unsupported File" in result.stdout


def test_risk_badge_formatting():
    """Verify that security risk badges return expected formatted markup."""
    critical = get_risk_badge("CRITICAL")
    suspicious = get_risk_badge("SUSPICIOUS")
    clean = get_risk_badge("CLEAN")

    assert "CRITICAL MALWARE" in critical
    assert "SUSPICIOUS ANOMALY" in suspicious
    assert "CLEAN" in clean


def test_cli_scan_missing_model(tmp_path):
    """Verify that `aegis scan` exits with error code 2 (scan could not run) when the model file is missing."""
    missing_file = tmp_path / "missing.safetensors"
    result = run_cli("scan", str(missing_file))
    assert result.returncode == 2
    assert "not found" in result.stdout.lower()


def test_cli_fuzz_mocked_execution(tmp_path):
    """Rich reporting and JSON export of `aegis fuzz`, with only the fuzz loop mocked.

    The model is loaded for real: safetensors weights into a trusted --arch.
    """
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    model_file = tmp_path / "model.safetensors"
    save_file(torch.nn.Linear(10, 2).state_dict(), str(model_file))
    json_out = tmp_path / "fuzz_results.json"

    fake_report = TrojanScanReport(
        model_name="MockTransformer",
        num_fuzz_samples=5,
        baseline_l_inf=1.5,
        peak_fuzzed_l_inf=9.0,
        spike_ratio=6.0,
        suspected_trojan=True,
        suspicious_layers=["transformer.layer.2"],
        iteration_reports=[
            FuzzIterationReport(
                iteration=1,
                input_tag="step_1",
                layer_stats={
                    "transformer.layer.1": LayerActivationStat("transformer.layer.1", 2.0, 0.5, 0.1),
                    "transformer.layer.2": LayerActivationStat("transformer.layer.2", 9.0, 1.2, 0.4),
                },
                max_l_inf=9.0,
                highest_layer="transformer.layer.2",
            )
        ],
    )

    with patch("aegis.modelload.fuzz_model", return_value=fake_report) as mock_fuzz:
        res = runner.invoke(
            app,
            [
                "fuzz",
                str(model_file),
                "--arch",
                "torch.nn:Linear",
                "--arch-kwargs",
                '{"in_features": 10, "out_features": 2}',
                "--input-shape",
                "1,10",
                "--iterations",
                "5",
                "--spike-threshold",
                "4.0",
                "--output-json",
                str(json_out),
            ],
        )
        assert mock_fuzz.call_args.kwargs["input_shape"] == (1, 10)

        assert res.exit_code == 1  # the fake report suspects a trojan
        assert "Dynamic Introspection Report" in res.stdout
        assert "transformer.layer.2" in res.stdout
        assert "SPIKE DETECTED" in res.stdout
        assert "CRITICAL MALWARE" in res.stdout or "SUSPICIOUS ANOMALY" in res.stdout
        assert json_out.exists()

        data = json.loads(json_out.read_text())
        assert data["spike_ratio"] == 6.0
        assert data["suspected_trojan"] is True
        assert "transformer.layer.2" in data["suspicious_layers"]
        assert "iteration_reports" in data
        assert data["iteration_reports"][0]["highest_layer"] == "transformer.layer.2"
        assert data["iteration_reports"][0]["layer_stats"]["transformer.layer.2"]["l_inf_norm"] == 9.0


def test_cli_fuzz_directory_is_refused_without_a_traceback(tmp_path):
    """A directory is not a model file: a clear error, with or without PyTorch installed."""
    result = run_cli("fuzz", str(tmp_path))
    assert result.returncode == 2
    assert "not a file" in result.stdout
    assert "Traceback" not in result.stdout + result.stderr


def test_scan_and_disarm_never_import_pytorch(tmp_path):
    """Only `aegis fuzz` needs PyTorch. Importing it costs about a second and 170 MB on every command."""
    np = pytest.importorskip("numpy")
    from safetensors.numpy import save_file

    model = tmp_path / "m.safetensors"
    save_file({"w": np.random.default_rng(0).normal(0, 0.02, 4096).astype(np.float32)}, str(model))
    probe = (
        "import sys\n"
        "from typer.testing import CliRunner\n"
        "from aegis.cli import app\n"
        f"CliRunner().invoke(app, ['scan', {str(model)!r}])\n"
        f"CliRunner().invoke(app, ['disarm', {str(model)!r}, {str(tmp_path / 'out.safetensors')!r}])\n"
        "print('torch' in sys.modules)\n"
    )
    result = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True)
    assert result.stdout.strip().splitlines()[-1] == "False"

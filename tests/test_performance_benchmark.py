"""benchmarks/performance.py and the C34 claim it backs. No network: real-model runs are faked."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from aegis import CORE_AVAILABLE  # noqa: E402
from benchmarks import performance  # noqa: E402
from scripts import claims  # noqa: E402

needs_core = pytest.mark.skipif(not CORE_AVAILABLE, reason="aegis_core Rust extension not compiled")


@needs_core
def test_synthetic_file_is_a_valid_clean_safetensors_of_the_requested_size(tmp_path, monkeypatch):
    from safetensors import safe_open

    from aegis import scan_safetensors

    monkeypatch.setattr(performance, "TENSOR_BYTES", 1 << 20)
    path = tmp_path / "m.safetensors"
    tensors = performance.write_synthetic(path, 6 << 20)
    with safe_open(str(path), framework="numpy") as handle:
        names = list(handle.keys())
        dtypes = {handle.get_slice(n).get_dtype() for n in names}
    assert len(names) == tensors == 12  # six weights and six norm vectors
    assert dtypes == {"BF16", "F32"}
    assert path.stat().st_size >= 6 << 20
    assert not any(r.is_suspicious for r in scan_safetensors(str(path)))


def test_machine_reports_memory_in_binary_units(monkeypatch):
    # A 16 GiB machine is sold as 16 GB; dividing by 1e9 would print 17.2.
    sysctl = {"machdep.cpu.brand_string": "Test CPU", "hw.memsize": str(16 * 2**30), "hw.perflevel0.physicalcpu": "4"}
    monkeypatch.setattr(performance, "_sysctl", sysctl.get)
    info = performance.machine()
    assert info["memory_gib"] == 16
    assert "memory_gb" not in info


def test_time_field_reads_the_macos_counters():
    stderr = (
        "        3.73 real        11.59 user         0.95 sys\n"
        "          1910341632  maximum resident set size\n"
        "           825313344  peak memory footprint\n"
    )
    assert performance._time_field(stderr, "peak memory footprint") == 825313344
    assert performance._time_field(stderr, "maximum resident set size") == 1910341632
    assert performance._time_field(stderr, "page reclaims") == 0


def test_measured_run_reports_time_memory_and_output():
    run = performance.run_measured([sys.executable, "-c", "print('hello')"])
    assert run["stdout"].strip() == "hello"
    assert run["exit_code"] == 0
    assert run["seconds"] > 0
    assert run["max_rss_bytes"] > 1_000_000 and run["footprint_bytes"] > 0


def _results(fingerprint: str) -> dict:
    size = {
        "tensors": 16,
        "cli_seconds": 1.0,
        "cli_footprint_mb": 600.0,
        "cli_max_rss_mb": 900.0,
        "core_seconds": 0.5,
        "core_footprint_mb": 550.0,
        "core_gb_per_s": 0.6,
        "findings": 0,
    }
    return {
        "machine": {
            "cpu": "Test CPU",
            "cores": 8,
            "performance_cores": 4,
            "memory_gib": 16,
            "os": "Darwin 27",
            "python": "3.15.2",
            "commit": "abc1234",
        },
        "fingerprint": fingerprint,
        "synthetic": {
            "startup": {
                "cli_seconds": 0.54,
                "cli_footprint_mb": 122.0,
                "import_seconds": 0.17,
                "import_footprint_mb": 28.0,
                "import_with_torch_seconds": 1.11,
                "import_with_torch_footprint_mb": 173.0,
            },
            "sizes": [
                {**size, "gib": 0.25, "bytes": 268_000_000},
                {**size, "gib": 4.0, "bytes": 4_295_000_000, "cli_footprint_mb": 860.0},
            ],
            "threads": {
                "file_bytes": 2_148_000_000,
                "one_thread_seconds": 17.0,
                "all_cores_seconds": 3.0,
                "cores": 8,
                "speedup": 5.67,
            },
            "disarm": {"file_bytes": 1_074_000_000, "seconds": 5.7, "gb_per_s": 0.19, "footprint_mb": 1178.0},
        },
        "real_models": [
            {
                "repo": "mlx-community/whisper-large-v3-turbo",
                "sha": "a" * 40,
                "files": [{"file": "weights.safetensors"}],
                "bytes": 1_613_000_000,
                "tensors": 1286,
                "cli_seconds": 2.41,
                "cli_footprint_mb": 700.0,
                "findings": 0,
            }
        ],
        "hub_repos": [
            {
                "repo": "Qwen/Qwen2.5-7B-Instruct",
                "sha": "b" * 40,
                "repo_model_bytes": 15_231_271_888,
                "bytes_fetched": 46_769,
                "requests": 9,
                "seconds": 21.6,
                "fraction_of_repo": 3.07e-06,
            },
            {
                "repo": "Qwen/Qwen2.5-72B-Instruct",
                "sha": "c" * 40,
                "repo_model_bytes": 145_400_000_000,
                "bytes_fetched": 410_000,
                "requests": 75,
                "seconds": 90.0,
                "fraction_of_repo": 2.8e-06,
            },
        ],
    }


def test_report_shows_every_measurement(tmp_path, monkeypatch):
    report = tmp_path / "performance.md"
    monkeypatch.setattr(performance, "REPORT_PATH", report)
    performance.write_report(_results("f" * 16))
    text = report.read_text()
    for expected in (
        "Test CPU, 8 cores (4 performance), 16 GiB memory",
        "| 4.29 GB | 16 | 1.00 s | 860 MB | 900 MB | 0.50 s | 0.60 GB/s |",
        "a **5.7x** speedup",
        "1.11 s and 173 MB",
        "| 1.61 GB | 1286 | 2.41 s | 700 MB | 0 |",
        "| 15.23 GB | 46.8 KB | 9 | 21.6 s | 0.00031% |",
        "| 145.40 GB | 410.0 KB | 75 | 90.0 s | 0.00028% |",
        "0.19 GB/s",
    ):
        assert expected in text, expected


def test_performance_claim_values_come_from_the_results(tmp_path, monkeypatch):
    from benchmarks.fingerprint import scan_fingerprint

    results = tmp_path / "performance.json"
    monkeypatch.setattr(performance, "RESULTS_PATH", results)
    results.write_text(json.dumps(_results(scan_fingerprint())))
    values, problems = claims.performance_values()
    assert problems == []
    assert values["machine"] == "Test CPU (8 cores, 16 GiB)"
    assert (values["w_gb"], values["w_tensors"], values["w_seconds"]) == ("1.61", "1286", "2.4")
    assert (values["q7_gb"], values["q7_kb"], values["q72_gb"], values["q72_kb"]) == ("15.2", "47", "145", "410")
    assert (values["mem_small"], values["mem_large"], values["speedup"]) == ("600", "860", "5.7")


def test_performance_claim_goes_stale_when_the_scan_code_changes(tmp_path, monkeypatch):
    results = tmp_path / "performance.json"
    monkeypatch.setattr(performance, "RESULTS_PATH", results)
    results.write_text(json.dumps(_results("0" * 16)))
    _, problems = claims.performance_values()
    assert any("re-run benchmarks/performance.py" in p for p in problems)

"""benchmarks/comparison.py and claim C35. The other tools are not installed in CI, so their
columns come from the committed results; the Aegis column is re-run here."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from aegis import CORE_AVAILABLE  # noqa: E402
from benchmarks import comparison  # noqa: E402

needs_core = pytest.mark.skipif(not CORE_AVAILABLE, reason="aegis_core Rust extension not compiled")


def test_corpus_is_built_and_no_payload_runs(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("py7zr")
    samples, marker = comparison.build(tmp_path)
    assert len({s.id for s in samples}) == len(samples)
    assert all((tmp_path / s.file).stat().st_size > 0 for s in samples)
    assert {s.format for s in samples} == {"pickle", "keras", "gguf", "safetensors"}
    assert not marker.exists()


@needs_core
@pytest.mark.claim("C35")
def test_committed_aegis_results_match_a_fresh_run(tmp_path):
    """Every attack sample is flagged and no clean file is, now, not only when the benchmark ran."""
    pytest.importorskip("torch")
    pytest.importorskip("py7zr")
    committed = {s["id"]: s for s in json.loads(comparison.RESULTS_PATH.read_text())["samples"]}
    samples, marker = comparison.build(tmp_path)
    assert set(committed) == {s.id for s in samples}, "re-run benchmarks/comparison.py: the corpus changed"
    for sample in samples:
        fresh = comparison.run_aegis(tmp_path / sample.file)
        assert fresh["flagged"] == sample.malicious, sample.id
        assert fresh["flagged"] == committed[sample.id]["results"]["aegis"]["flagged"], sample.id
    assert not marker.exists()


def _fake(rows):
    return {
        "versions": {"aegis": "0", "picklescan": "1", "modelscan": "2", "fickling": "3"},
        "tools_python": "3.12",
        "samples": [
            {
                "id": f"s{i}",
                "category": category,
                "technique": f"technique {i}",
                "file": f"f{i}",
                "format": fmt,
                "results": {tool: {"flagged": flag, "error": None} for tool, flag in flags.items()},
            }
            for i, (category, fmt, flags) in enumerate(rows)
        ],
    }


ALL = dict.fromkeys(comparison.TOOLS, True)


def test_tools_are_scored_only_on_formats_they_support():
    results = _fake(
        [
            ("pickle", "pickle", ALL),
            ("format", "gguf", {**ALL, "fickling": True}),  # Fickling "flags" a GGUF by misreading it
            ("format", "keras", {**ALL, "picklescan": False}),
            ("clean", "gguf", {**dict.fromkeys(comparison.TOOLS, False), "fickling": True}),
        ]
    )
    totals = comparison.summary(results)
    assert totals["fickling"]["all_malicious"] == {"flagged": 1, "total": 1}  # only the pickle counts
    assert totals["fickling"]["clean"]["total"] == 0  # its GGUF "false alarm" is not applicable
    assert totals["modelscan"]["all_malicious"] == {"flagged": 2, "total": 2}  # pickle and Keras
    assert totals["aegis"]["all_malicious"] == {"flagged": 3, "total": 3}


def test_report_marks_unsupported_formats(tmp_path, monkeypatch):
    monkeypatch.setattr(comparison, "REPORT_PATH", tmp_path / "comparison.md")
    comparison.write_report(_fake([("pickle", "pickle", ALL), ("tensor", "safetensors", ALL)]))
    text = (tmp_path / "comparison.md").read_text()
    assert "| technique 1 | `f1` | ✅ | — | — | — |" in text
    assert "| **All malicious files the tool supports** | **2 / 2** | **1 / 1** | **1 / 1** | **1 / 1** |" in text


def test_a_tool_gets_its_best_result_over_several_environments():
    run_numpy2 = {
        "versions": {"modelscan": "0.8.8"},
        "python": "3.12",
        "files": {
            "keras": {"modelscan": {"flagged": True, "error": None}},
            "npy": {"modelscan": {"flagged": False, "error": "numpy 2"}},
        },
    }
    run_numpy1 = {
        "versions": {"modelscan": "0.8.8"},
        "python": "3.12",
        "files": {
            "keras": {"modelscan": {"flagged": False, "error": "needs tensorflow"}},
            "npy": {"modelscan": {"flagged": False, "error": None}},
        },
    }
    merged = comparison._merge([run_numpy2, run_numpy1])
    assert merged["files"]["keras"]["modelscan"]["flagged"] is True
    assert merged["files"]["npy"]["modelscan"] == {"flagged": False, "error": None}

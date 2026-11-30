"""The backdoor report must be rebuilt exactly from the committed results."""

import importlib.util
import json
import statistics
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _benchmark():
    pytest.importorskip("torch")
    spec = importlib.util.spec_from_file_location("backdoor_eval", ROOT / "benchmarks" / "backdoor_eval.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_neural_cleanse_reset_keeps_the_learning_rate():
    pytest.importorskip("art")
    pytest.importorskip("keras")
    from art.defences.transformer.poisoning import NeuralCleanse
    from art.estimators.classification import KerasClassifier

    module = _benchmark()
    clf = KerasClassifier(module.to_keras(module.GapNet().eval()), clip_values=(0, 1), use_logits=False)
    defence = NeuralCleanse(clf)(clf, steps=1, batch_size=8)
    module.keep_optimiser_alive(defence)
    defence.reset()
    assert float(defence.opt.learning_rate.numpy()) > 0


def test_backdoor_results_match_the_report():
    module = _benchmark()
    data = json.loads(module.RESULTS_PATH.read_text())
    assert module.render(data["results"], data["meta"]) == module.REPORT_PATH.read_text()


class _Value:
    """Stand-in for the TensorFlow variables ART keeps on the defence."""

    def __init__(self, value):
        self.value = value

    def numpy(self):
        return self.value

    def assign(self, value):
        self.value = value


class _Defence:
    """Behaves like ART 1.20.1 on Keras 3: reset() zeroes the learning rate."""

    def __init__(self):
        self.opt = SimpleNamespace(learning_rate=_Value(0.1))
        self.mask_tensor_raw = _Value(1.0)
        self.pattern_tensor_raw = _Value(2.0)
        self.resets = 0

    def reset(self):
        self.resets += 1
        self.opt.learning_rate = _Value(0.0)


def test_keep_optimiser_alive_restores_rate_mask_and_pattern_without_art():
    module = _benchmark()
    defence = _Defence()
    module.keep_optimiser_alive(defence)
    for expected_resets in (1, 2):
        defence.mask_tensor_raw.assign(9.0)  # what optimising one class leaves behind
        defence.pattern_tensor_raw.assign(9.0)
        defence.reset()
        assert defence.resets == expected_resets  # ART's own reset still runs
        assert float(getattr(defence.opt.learning_rate, "value", defence.opt.learning_rate)) == 0.1
        assert defence.mask_tensor_raw.numpy() == 1.0
        assert defence.pattern_tensor_raw.numpy() == 2.0


def test_runtime_table_reports_median_and_names_slow_runs():
    module = _benchmark()
    data = json.loads(module.RESULTS_PATH.read_text())
    report = module.render(data["results"], data["meta"])
    runtime = report.split("## Runtime per detector")[1].split("\n## ")[0]
    blended = [r["detector_seconds"]["nc"] for r in data["results"] if r["attack"] == "blended"]
    assert f"{statistics.mean(blended):.1f} / {statistics.median(blended):.1f}" in runtime
    assert "- blended seed 0: Neural Cleanse took 68840 s" in runtime
    assert "- wanet seed 2: the first run took 34522 s in total" in runtime
    assert "blended seed 1:" not in runtime  # ordinary runs are not listed


def _fuzzer_limit_numbers() -> dict:
    data = json.loads((ROOT / "benchmarks" / "results" / "backdoor_eval.json").read_text())
    clean = [r for r in data["results"] if r["attack"] == "clean"]
    implanted = [r for r in data["results"] if r["attack"] != "clean" and r["asr"] >= data["meta"]["min_asr"]]
    numbers = {}
    for name, rows in (("clean", clean), ("implanted", implanted)):
        ratios = [r["aegis"]["spike_ratio"] for r in rows]
        numbers[name] = len(rows)
        numbers[f"{name}_flagged"] = sum(r["aegis"]["flagged"] for r in rows)
        numbers[f"{name}_low"] = f"{min(ratios):.1f}"
        numbers[f"{name}_high"] = f"{max(ratios):.1f}"
    return numbers


@pytest.mark.claim("L05")
def test_fuzzer_false_alarm_limit_matches_the_benchmark_results():
    n = _fuzzer_limit_numbers()
    clean = f"{n['clean_flagged']} of {n['clean']} clean"
    implanted = f"{n['implanted_flagged']} of {n['implanted']} implanted"
    clean_range = f"{n['clean_low']} to {n['clean_high']}"
    implanted_range = f"{n['implanted_low']} to {n['implanted_high']}"

    claims = json.loads((ROOT / "docs" / "claims.json").read_text())["claims"]
    claim = next(c for c in claims if c["id"] == "L05")
    assert claim["kind"] == "limit"
    matrix = (ROOT / "docs" / "THREAT_MATRIX.md").read_text()
    rows = {line.split("|")[1].strip(): line for line in matrix.splitlines() if line.startswith("| T1")}
    assert rows["T15"].rstrip(" |").endswith("limit")
    assert rows["T16"].rstrip(" |").endswith("limit")
    behavioural = matrix.split("## D. Behavioural backdoors")[1].split("\n## ")[0]
    readme = (ROOT / "README.md").read_text()
    fuzzing = readme.split("## Backdoor fuzzing")[1].split("\n## ")[0]

    for text in (claim["text"], behavioural, fuzzing):
        flat = " ".join(text.split())
        for part in (clean, implanted, clean_range, implanted_range, "backdoor_eval.md"):
            assert part in flat, part

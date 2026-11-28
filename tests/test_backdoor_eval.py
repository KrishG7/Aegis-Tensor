"""The backdoor report must be rebuilt exactly from the committed results."""

import importlib.util
import json
from pathlib import Path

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

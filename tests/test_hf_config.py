"""`--hf-config` builds the architecture a config names (#58). No test touches the network."""

import sys
from types import ModuleType, SimpleNamespace

import pytest

pytest.importorskip("torch", reason="PyTorch not installed")


class _ConcreteModel:
    """Like a concrete transformers class: built from a config, with no `from_config`."""

    def __init__(self, config):
        self.config = config


class _AutoModel:
    @staticmethod
    def from_config(config):
        return ("auto", config)


def _fake_transformers(monkeypatch, config):
    """Stand-in for transformers, so these tests also run where it is not installed (CI)."""
    calls = []

    class _AutoConfig:
        @staticmethod
        def from_pretrained(source, **kwargs):
            calls.append((source, kwargs))
            return config

    module = ModuleType("transformers")
    module.AutoConfig = _AutoConfig
    module.AutoModel = _AutoModel
    module.ConcreteModel = _ConcreteModel
    monkeypatch.setitem(sys.modules, "transformers", module)
    return calls


def test_named_architecture_is_built_by_calling_the_class(monkeypatch):
    from aegis.modelload import build_from_hf_config

    config = SimpleNamespace(architectures=["ConcreteModel"])
    calls = _fake_transformers(monkeypatch, config)

    model, returned = build_from_hf_config("some/repo", revision="abc123")

    assert isinstance(model, _ConcreteModel)
    assert model.config is config
    assert returned is config
    assert calls == [("some/repo", {"revision": "abc123", "trust_remote_code": False})]


@pytest.mark.parametrize("architectures", [None, [], ["NotInTransformers"]])
def test_unnamed_or_unknown_architecture_falls_back_to_auto_model(monkeypatch, architectures):
    from aegis.modelload import build_from_hf_config

    config = SimpleNamespace(architectures=architectures)
    _fake_transformers(monkeypatch, config)

    model, returned = build_from_hf_config("some/repo")

    assert model == ("auto", config)
    assert returned is config


def test_real_bert_config_builds_the_named_class(monkeypatch):
    transformers = pytest.importorskip("transformers", reason="transformers not installed")
    from aegis.modelload import build_from_hf_config

    config = transformers.BertConfig(
        vocab_size=32,
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=16,
        architectures=["BertForMaskedLM"],
    )
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", lambda *args, **kwargs: config)

    model, returned = build_from_hf_config("bert-base-uncased")

    assert isinstance(model, transformers.BertForMaskedLM)
    assert returned is config

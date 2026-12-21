"""Python source in safetensors ``__metadata__`` (T53, AEGIS-H009).

Loading a safetensors file never runs its metadata, but a training or serving script that evals a
metadata value would. Values under the T05 size limit are read as Python with the check the pickle
scan uses for shadowed callables (aegis.picklescan.source_check): as written, as base64 or hex, and
as the strings inside a JSON value. Nothing is run: the check only parses. Every malicious value
here would at most create a marker file, and each test checks the marker never appears.
"""

import base64
import json

import numpy as np
import pytest
from safetensors.numpy import save_file
from typer.testing import CliRunner

import aegis.formatscan as formatscan
from aegis.cli import app
from aegis.findings import RULE_BY_CODE, RULES, from_safetensors
from aegis.formatscan import (
    MAX_METADATA_VALUE_BYTES,
    MAX_SOURCE_CHECKED_VALUES,
    scan_safetensors_header,
    scan_safetensors_header_bytes,
)
from aegis.picklescan import MAX_PARSE_CHARS

runner = CliRunner()


def _weights(seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(0, 0.02, 1 << 12).astype(np.float32)


def _header(tmp_path, metadata: dict):
    path = tmp_path / "m.safetensors"
    save_file({"w": _weights()}, str(path), metadata=metadata)
    return path, scan_safetensors_header(path)


def _source_findings(result) -> list:
    return [f for f in result.findings if f.channel == "metadata_source"]


@pytest.fixture
def marker(tmp_path):
    path = tmp_path / "MARKER"
    yield path
    assert not path.exists(), "a payload executed"


# --- Source that imports or calls a flagged global is a finding ------------------------------


@pytest.mark.claim("C39")
@pytest.mark.parametrize(
    "template",
    [
        "import os; os.system('touch {m}')",
        "import subprocess\nsubprocess.run(['touch', '{m}'])",
        "from os import system\nsystem('touch {m}')",
        "__import__('os').system('touch {m}')",
        "exec(\"open('{m}', 'w')\")",
        "eval(compile('1', '<s>', 'eval'))",
        "open('{m}', 'w').write('x')",
        "lambda: __import__('os').system('touch {m}')",
        "\uff4f\uff53.system('touch {m}')",  # full-width `os`, which Python reads as `os` (NFKC)
    ],
)
def test_python_source_in_a_short_metadata_value_is_flagged(tmp_path, marker, template):
    code = template.format(m=marker)
    assert len(code.encode()) < MAX_METADATA_VALUE_BYTES
    _, result = _header(tmp_path, {"format": "pt", "post_load": code})
    findings = _source_findings(result)
    assert [(f.where, f.treatment) for f in findings] == [("__metadata__['post_load']", "sanitize")]
    assert "Python source that" in findings[0].message
    assert "a script that evals" in findings[0].message


@pytest.mark.claim("C39")
@pytest.mark.parametrize(
    ("encode", "how"),
    [
        (lambda b: base64.b64encode(b).decode(), "base64"),
        (lambda b: base64.urlsafe_b64encode(b).decode(), "base64"),
        (lambda b: b.hex(), "hex"),
        (lambda b: b.hex().upper(), "hex"),
    ],
)
def test_encoded_python_source_is_decoded_and_flagged(tmp_path, marker, encode, how):
    value = encode(f"import os\nos.system('touch {marker}?>')".encode())
    _, result = _header(tmp_path, {"model_info": value})
    findings = _source_findings(result)
    assert len(findings) == 1
    assert f"{how}-encoded Python source that imports os" in findings[0].message


@pytest.mark.claim("C39")
def test_decoded_bytes_are_read_by_their_coding_line_as_exec_reads_them(tmp_path, marker):
    """`import` in UTF-7 is not visible in the bytes; exec() decodes them by the coding line first."""
    source = b"# coding: utf-7\n+AGk-mport os\nos.system('touch " + str(marker).encode() + b"')"
    assert b"import" not in source
    value = base64.b64encode(source).decode()
    _, result = _header(tmp_path, {"model_info": value})
    assert len(_source_findings(result)) == 1


@pytest.mark.claim("C39")
def test_source_in_a_string_inside_a_json_value_is_flagged(tmp_path, marker):
    config = {"hooks": {"post_load": [f"import os; os.system('touch {marker}')"]}, "bits": 4}
    encoded = {"run": base64.b64encode(f"__import__('os').system('touch {marker}')".encode()).decode()}
    _, result = _header(tmp_path, {"config": json.dumps(config), "other": json.dumps(encoded)})
    messages = {f.where: f.message for f in _source_findings(result)}  # the library writes keys in any order
    assert sorted(messages) == ["__metadata__['config']", "__metadata__['other']"]
    assert "has a string in its JSON that is Python source" in messages["__metadata__['config']"]
    assert "has a string in its JSON that is base64-encoded" in messages["__metadata__['other']"]


def test_each_key_with_source_gets_its_own_finding(tmp_path, marker):
    _, result = _header(tmp_path, {"a": "import os", "b": "pt", "c": f"exec('touch {marker}')"})
    assert sorted(f.where for f in _source_findings(result)) == ["__metadata__['a']", "__metadata__['c']"]


def test_a_value_over_the_size_limit_stays_a_size_finding(tmp_path, marker):
    """Values over the T05 limit are already findings with the same treatment; they are not parsed."""
    code = f"import os; os.system('touch {marker}')  # " + "x" * MAX_METADATA_VALUE_BYTES
    _, result = _header(tmp_path, {"model_info": code})
    assert [f.channel for f in result.findings] == ["metadata"]


def test_no_metadata_value_is_too_long_to_parse():
    """Every value read for code is parsed whole, so none can be reported as unverified or skipped:
    decoding never makes text longer than its bytes, and values are at most the T05 limit."""
    assert MAX_METADATA_VALUE_BYTES <= MAX_PARSE_CHARS


def test_metadata_that_is_not_a_string_is_read_as_json(marker):
    """The library refuses such a file, but the header scan reads what is there."""
    header = {"__metadata__": {"hooks": {"run": f"import os; os.system('touch {marker}')"}}}
    raw = json.dumps(header).encode()
    result = scan_safetensors_header_bytes(raw, len(raw))
    assert [f.where for f in _source_findings(result)] == ["__metadata__['hooks']"]


def _scan_metadata(metadata: dict):
    raw = json.dumps({"__metadata__": metadata}).encode()
    return scan_safetensors_header_bytes(raw, len(raw))


def test_identical_values_are_read_once(monkeypatch, marker):
    calls = []
    real = formatscan._metadata_source
    monkeypatch.setattr(formatscan, "_metadata_source", lambda text: calls.append(text) or real(text))
    code = f"import os; os.system('touch {marker}')"
    result = _scan_metadata({f"k{i}": code for i in range(50)} | {"format": "pt"})
    assert len(_source_findings(result)) == 50
    assert sorted(calls) == sorted([code, "pt"])


@pytest.mark.claim("C39")
def test_values_past_the_check_limit_are_reported_as_not_read(marker):
    """Real metadata has tens of values. Past the limit the rest are reported, never passed as read."""
    metadata = {f"k{i}": f"value {i}" for i in range(MAX_SOURCE_CHECKED_VALUES)}
    metadata["late"] = f"import os; os.system('touch {marker}')"
    metadata["later"] = "another value"
    result = _scan_metadata(metadata)
    unread = [f for f in result.findings if f.channel == "metadata_source_unverified"]
    assert [(f.where, f.treatment) for f in unread] == [("__metadata__", "sanitize")]
    assert unread[0].message.startswith("2 metadata values were not read for Python source")
    assert _source_findings(result) == []
    assert "metadata" in {f.channel for f in result.findings}  # also over the T05 total limit

    finding = next(f for f in from_safetensors("m.safetensors", [], result) if f.rule == "AEGIS-H010")
    assert finding.severity == "medium"
    assert finding.location["header_key"] == "__metadata__"


def test_the_check_limit_counts_distinct_values():
    result = _scan_metadata({f"k{i}": "pt" for i in range(MAX_SOURCE_CHECKED_VALUES + 10)})
    assert not [f for f in result.findings if f.channel == "metadata_source_unverified"]


# --- Ordinary metadata is not a finding ------------------------------------------------------

# Values as written by popular tools: transformers, TF, Flax and MLX format tags; kohya-ss LoRA
# training metadata; Stability AI model spec; a GPTQ quantization config; a mergekit YAML recipe;
# model card text with a usage snippet; licence strings; hashes.
_KOHYA = {
    "ss_sd_model_name": "sd_xl_base_1.0.safetensors",
    "ss_network_module": "networks.lora",
    "ss_network_dim": "32",
    "ss_network_alpha": "16.0",
    "ss_network_args": json.dumps({"conv_dim": "4", "conv_alpha": "1", "algo": "lora"}),
    "ss_optimizer": "bitsandbytes.optim.adamw.AdamW8bit(weight_decay=0.01,betas=(0.9, 0.999))",
    "ss_lr_scheduler": "cosine_with_restarts",
    "ss_learning_rate": "0.0001",
    "ss_resolution": "(1024, 1024)",
    "ss_clip_skip": "None",
    "ss_flip_aug": "False",
    "ss_mixed_precision": "bf16",
    "ss_seed": "42",
    "ss_training_started_at": "1700000000.123456",
    "ss_session_id": "1234567890",
    "ss_tag_frequency": json.dumps({"10_subject": {"1girl": 40, "open mouth": 12, "solo": 38}}),
    "ss_dataset_dirs": json.dumps({"10_subject": {"n_repeats": 10, "img_count": 40}}),
    "ss_training_comment": "trained with os-level caching off; import of the base model weights only",
    "sshs_model_hash": "5f3b2a9c" * 8,
    "sshs_legacy_hash": "a1b2c3d4",
    "ss_new_sd_model_hash": "31e35c80fc4829d14f90153f4c74cd59c90b779f6afe05a74cd6120b893f7e5b",
}
_MODELSPEC = {
    "modelspec.sai_model_spec": "1.0.0",
    "modelspec.architecture": "stable-diffusion-xl-v1-base/lora",
    "modelspec.implementation": "https://github.com/Stability-AI/generative-models",
    "modelspec.title": "SDXL LoRA",
    "modelspec.resolution": "1024x1024",
    "modelspec.date": "2023-07-26T00:00:00",
    "modelspec.license": "CreativeML Open RAIL++-M",
    "modelspec.description": (
        "Use it with diffusers:\n```python\nfrom diffusers import DiffusionPipeline\n"
        "pipe = DiffusionPipeline.from_pretrained('stabilityai/stable-diffusion-xl-base-1.0')\n```"
    ),
}
_OTHER = {
    "quantization_config": json.dumps(
        {"quant_method": "gptq", "bits": 4, "group_size": 128, "desc_act": False, "sym": True}
    ),
    "merge_recipe": (
        "merge_method: slerp\nbase_model: mistralai/Mistral-7B-v0.1\nparameters:\n  t: 0.5\ndtype: bfloat16"
    ),
    "training_args": "TrainingArguments(output_dir='out', learning_rate=2e-05, num_train_epochs=3)",
    "license": "Llama 3.1 Community License Agreement",
    "license_short": "apache-2.0",
    "mit": "MIT",
    "generator": "mlx-lm 0.19.0",
    "base64_note": base64.b64encode(b"Fine-tuned on public domain text").decode(),
    "note": "print('hello')",
    "title_template": "{model_name} fine-tuned on {dataset}",
    "empty": "",
}


@pytest.mark.claim("C39")
@pytest.mark.parametrize(
    "metadata",
    [
        {"format": "pt"},
        {"format": "tf"},
        {"format": "flax"},
        {"format": "mlx"},
        _KOHYA,
        _MODELSPEC,
        _OTHER,
    ],
    ids=["pt", "tf", "flax", "mlx", "kohya-lora", "modelspec", "other"],
)
def test_ordinary_metadata_is_not_flagged(tmp_path, metadata):
    for key, value in metadata.items():
        assert len(value.encode()) <= MAX_METADATA_VALUE_BYTES, key
    _, result = _header(tmp_path, metadata)
    assert _source_findings(result) == []


# --- Reporting ---------------------------------------------------------------------------------


def test_metadata_source_has_a_catalogue_entry():
    rule = RULE_BY_CODE["metadata_source"]
    assert rule == "AEGIS-H009"
    assert RULES[rule]["severity"] == "high"
    assert RULES[rule]["treatment"] == "strip"


@pytest.mark.claim("C39")
def test_finding_names_the_key_and_the_cli_verdict_is_suspicious(tmp_path, marker):
    path, result = _header(tmp_path, {"format": "pt", "model_info": f"import os; os.system('touch {marker}')"})
    finding = from_safetensors(str(path), [], result)[0]
    assert finding.rule == "AEGIS-H009"
    assert finding.location["header_key"] == "__metadata__['model_info']"
    assert finding.treatment["command"].endswith("--strip-metadata")

    cli = runner.invoke(app, ["scan", str(path), "--format", "json", "--engines", "none"])
    entry = json.loads(cli.stdout)["files"][0]
    assert cli.exit_code == 1
    assert "AEGIS-H009" in {f["rule"] for f in entry["findings"]}
    assert entry["verdict"]["level"] == "suspicious"
    assert entry["verdict"]["disclosure"] == "platform"

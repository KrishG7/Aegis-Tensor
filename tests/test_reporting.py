"""Findings schema, SARIF output and taxonomy references.

tests/data/sarif-schema-2.1.0.json is the official OASIS schema, vendored from
oasis-tcs/sarif-spec @ 1742a253 (sarif-2.1/schema/sarif-schema-2.1.0.json) so the
test runs offline.
"""

import json
import os
import pickle
from pathlib import Path

import jsonschema
import numpy as np
import pytest
from safetensors.numpy import save_file
from typer.testing import CliRunner

from aegis import CORE_AVAILABLE
from aegis.atlas import ATLAS_RELEASE, ATLAS_TECHNIQUES
from aegis.cli import app
from aegis.findings import OWASP, RULE_BY_CODE, RULES

ROOT = Path(__file__).resolve().parent.parent
FINDINGS_SCHEMA = json.loads((ROOT / "docs" / "schema" / "findings-v1.schema.json").read_text())
SARIF_SCHEMA = json.loads((ROOT / "tests" / "data" / "sarif-schema-2.1.0.json").read_text())
needs_core = pytest.mark.skipif(not CORE_AVAILABLE, reason="aegis_core Rust extension not compiled")
runner = CliRunner()


def _weights(seed=0, n=1 << 16):
    return np.random.default_rng(seed).normal(0, 0.02, n).astype(np.float32)


@pytest.fixture
def model_files(tmp_path, monkeypatch):
    """A clean model, an overwritten tensor plus a metadata payload, and a code-execution pickle.

    Paths are relative to the working directory, as they would be in a repository checkout.
    """
    monkeypatch.chdir(tmp_path)
    save_file({"w": _weights(1)}, "clean.safetensors")
    blob = np.random.default_rng(2).integers(0, 256, 4 * 65536, dtype=np.uint8).view(np.float32)
    save_file({"ok": _weights(3), "bad": blob}, "tampered.safetensors", metadata={"note": "Z" * 20000})

    class _Exec:
        def __reduce__(self):
            return (os.system, ("echo never-run",))

    Path("evil.pkl").write_bytes(pickle.dumps(_Exec()))
    return ["clean.safetensors", "tampered.safetensors", "evil.pkl"]


def _invoke(*args):
    return runner.invoke(app, ["scan", *map(str, args)])


# --- Taxonomy integrity ----------------------------------------------------------


def test_every_atlas_reference_exists_in_the_pinned_release():
    for rule_id, entry in RULES.items():
        for technique in entry["atlas"]:
            assert technique in ATLAS_TECHNIQUES, f"{rule_id} references unknown {technique}"


def test_atlas_is_pinned_to_release_2026_11():
    # dist/v6/ATLAS-2026.11.yaml of mitre-atlas/atlas-data at tag v2026.11. The old
    # dist/ATLAS.yaml (data 5.6.0) is deprecated and no longer updated.
    assert ATLAS_RELEASE == {
        "repository": "mitre-atlas/atlas-data",
        "tag": "v2026.11",
        "data_version": "2026.11",
        "sha256": "e35c866d6a8758643a81c0bb78b83516d96d60eb4f0a7044379ea9e4d500d3ce",
    }
    assert len(ATLAS_TECHNIQUES) == 235  # 137 techniques and 98 sub-techniques
    # Retired by the ATLAS changelog: T0019, T0058 and T0104 became T0115.000 to .002 in
    # 2026.07, and T0018.002 became T0148 in 2026.11.
    for retired in ("AML.T0018.002", "AML.T0019", "AML.T0058", "AML.T0104"):
        assert retired not in ATLAS_TECHNIQUES
    assert ATLAS_TECHNIQUES["AML.T0148"] == "Embed Malicious Code in AI Artifacts"
    assert ATLAS_TECHNIQUES["AML.T0147"] == "Poison AI Model"
    assert ATLAS_TECHNIQUES["AML.T0115.001"] == "Models"
    assert ATLAS_TECHNIQUES["AML.T0018.000"] == "Modify AI Model Weights"
    assert ATLAS_TECHNIQUES["AML.T0010.003"] == "Model Repository"
    assert ATLAS_TECHNIQUES["AML.T0011.000"] == "Unsafe AI Artifacts"


SUPPLY_CHAIN = ["ML06:2023", "LLM03:2025", "LLM04:2026"]
POISONING = ["ML10:2023", "LLM04:2025", "LLM05:2026"]


def test_rules_map_to_the_current_taxonomy_entries():
    mapping = {(tuple(e["atlas"]), tuple(e["owasp"])) for e in RULES.values()}
    assert mapping == {
        # payload hidden in tensor values or in the header
        (("AML.T0148", "AML.T0010.003"), tuple(SUPPLY_CHAIN)),
        # pickle, template, Keras, ONNX and engine findings: the artifact runs code when loaded
        (("AML.T0011.000", "AML.T0010.003"), tuple(SUPPLY_CHAIN)),
        # what the hub check sees in a model repository
        (("AML.T0010.003",), tuple(SUPPLY_CHAIN)),
        # a trojaned model found by fuzzing
        (("AML.T0147", "AML.T0115.001"), tuple(POISONING)),
    }
    assert RULES["AEGIS-T002"]["atlas"] == ["AML.T0148", "AML.T0010.003"]
    assert RULES["AEGIS-H001"]["atlas"] == ["AML.T0148", "AML.T0010.003"]
    assert RULES["AEGIS-P001"]["atlas"] == ["AML.T0011.000", "AML.T0010.003"]
    assert RULES["AEGIS-H005"]["atlas"] == ["AML.T0010.003"]
    assert RULES["AEGIS-B001"]["atlas"] == ["AML.T0147", "AML.T0115.001"]
    assert RULES["AEGIS-B001"]["owasp"] == POISONING


def test_threat_matrix_lists_the_references_findings_carry():
    matrix = (ROOT / "docs" / "THREAT_MATRIX.md").read_text()
    assert f"atlas-data {ATLAS_RELEASE['tag']}" in matrix
    for entry in RULES.values():
        for reference in [*entry["atlas"], *entry["owasp"]]:
            assert reference in matrix, reference


def test_owasp_references_are_known_identifiers():
    assert OWASP == {
        "ML06:2023": "ML06:2023 ML Supply Chain Attacks",
        "ML10:2023": "ML10:2023 Model Poisoning",
        "LLM03:2025": "LLM03:2025 Supply Chain",
        "LLM04:2025": "LLM04:2025 Data and Model Poisoning",
        "LLM04:2026": "LLM04:2026 Supply Chain",
        "LLM05:2026": "LLM05:2026 Data and Model Poisoning",
    }
    for key, label in OWASP.items():
        assert label.startswith(key + " ")
    for entry in RULES.values():
        assert set(entry["owasp"]) <= set(OWASP)


def test_every_owasp_llm_2025_reference_has_its_2026_counterpart():
    # The 2026 list renumbered the entries: Supply Chain moved from LLM03 to LLM04 and
    # Data and Model Poisoning from LLM04 to LLM05. Both editions are printed.
    counterpart = {"LLM03:2025": "LLM04:2026", "LLM04:2025": "LLM05:2026"}
    for key, new in counterpart.items():
        assert OWASP[key].split(" ", 1)[1] == OWASP[new].split(" ", 1)[1]
    for rule_id, entry in RULES.items():
        llm_2025 = [o for o in entry["owasp"] if o.endswith(":2025")]
        llm_2026 = [o for o in entry["owasp"] if o.endswith(":2026")]
        assert llm_2025, rule_id
        assert llm_2026 == [counterpart[o] for o in llm_2025], rule_id


def test_every_scanner_code_maps_to_exactly_one_rule():
    scanner_codes = {
        # Rust tensor rules (TensorScanResult.rules)
        "pooled_entropy",
        "exponent_lane",
        "out_of_range",
        "low_plane",
        "packed_entropy",
        "packed_window_entropy",
        "mlx_group_anchor",
        "benford",
        "unreadable",
        # Header channels (FormatFinding.channel)
        "metadata",
        "metadata_source",
        "metadata_source_unverified",
        "header_whitespace",
        "tensor_name",
        "secret",
        # Container scanner (PickleFinding.code)
        "dangerous_import",
        "unknown_import",
        "unresolved_import",
        "unresolved_callable",
        "source_argument",
        "impossible_argument",
        "source_unverified",
        "nested_pickle",
        "pickled_bytecode",
        "pickled_filehandle",
        # Configs that name code to build (aegis/configscan.py)
        "instantiate_dangerous_target",
        "instantiate_unlisted_target",
        "instantiate_unresolved",
        "extension_registry",
        "malformed_pickle",
        "zip_tampered",
        "decompression_limit",
        "compression_unavailable",
        "no_payload",
        "container_unreadable",
        "archive_7z",
        "malformed_npy",
        "npy_object",
        "unknown_format",
        # GGUF, Keras and ONNX scanners (aegis/modelformats.py)
        "gguf_template",
        "gguf_template_unverifiable",
        "gguf_malformed",
        "keras_lambda",
        "keras_custom_object",
        "onnx_external_path",
        "onnx_external_data",
        "onnx_custom_op",
        "folder_file_not_scanned",
        "remote_text_too_large",
        "bpe_merge_inconsistent",
        "added_token_mismatch",
        "token_payload_string",
        "format_unavailable",
        # Optional engines (aegis/engines.py)
        "engine_finding",
        "engine_disagreement",
        "engine_error",
        # Fuzzer
        "activation_spike",
        # Hub remote scanner (aegis/hub.py)
        "trust_remote_code",
        "pickle_needs_download",
        "header_unreadable",
        "hub_uninspected_format",
    }
    assert scanner_codes == set(RULE_BY_CODE)
    assert len(RULE_BY_CODE) == len(RULES)


def test_container_scanner_only_emits_known_codes():
    source = (ROOT / "aegis" / "picklescan.py").read_text() + (ROOT / "aegis" / "modelformats.py").read_text()
    import re

    emitted = set(re.findall(r'code="([a-z_0-9]+)"', source)) | {"dangerous_import", "unknown_import"}
    assert emitted <= set(RULE_BY_CODE)


# --- JSON findings document ---------------------------------------------------------


@pytest.mark.claim("C15")
@needs_core
def test_json_output_validates_against_schema(model_files):
    result = _invoke(*model_files, "--format", "json")
    assert result.exit_code == 1
    document = json.loads(result.stdout)  # stdout is pure JSON: no banner, no Rich markup
    jsonschema.Draft202012Validator(
        FINDINGS_SCHEMA, format_checker=jsonschema.Draft202012Validator.FORMAT_CHECKER
    ).validate(document)
    assert document["taxonomies"]["atlas"] == ATLAS_RELEASE
    assert document["max_severity"] == "critical"
    by_file = {entry["path"]: entry for entry in document["files"]}
    assert by_file["clean.safetensors"]["findings"] == []
    rules = {f["rule"] for f in by_file["tampered.safetensors"]["findings"]}
    assert {"AEGIS-T002", "AEGIS-H001"} <= rules
    pickle_finding = by_file["evil.pkl"]["findings"][0]
    assert pickle_finding["rule"] == "AEGIS-P001" and pickle_finding["severity"] == "critical"
    assert pickle_finding["location"]["offset"] >= 0
    assert {"id": "AML.T0011.000", "name": "Unsafe AI Artifacts"} in pickle_finding["references"]["atlas"]
    assert pickle_finding["references"]["owasp"] == [
        "ML06:2023 ML Supply Chain Attacks",
        "LLM03:2025 Supply Chain",
        "LLM04:2026 Supply Chain",
    ]
    tensor_finding = next(f for f in by_file["tampered.safetensors"]["findings"] if f["rule"] == "AEGIS-T002")
    assert tensor_finding["references"]["atlas"] == [
        {"id": "AML.T0148", "name": "Embed Malicious Code in AI Artifacts"},
        {"id": "AML.T0010.003", "name": "Model Repository"},
    ]
    assert "LLM04:2026 Supply Chain" in document["taxonomies"]["owasp"]


@needs_core
def test_finding_ids_are_stable_across_runs(model_files):
    def ids():
        document = json.loads(_invoke(*model_files, "-f", "json").stdout)
        return sorted(f["id"] for e in document["files"] for f in e["findings"])

    assert ids() == ids()


@needs_core
def test_treatment_commands_are_attached(model_files):
    document = json.loads(_invoke("tampered.safetensors", "-f", "json").stdout)
    metadata = next(f for f in document["files"][0]["findings"] if f["rule"] == "AEGIS-H001")
    assert metadata["treatment"]["action"] == "strip"
    assert "--strip-metadata" in metadata["treatment"]["command"]


# --- SARIF --------------------------------------------------------------------------


@pytest.mark.claim("C15")
@needs_core
def test_sarif_output_validates_against_the_official_schema(model_files):
    result = _invoke(*model_files, "--format", "sarif")
    assert result.exit_code == 1
    sarif = json.loads(result.stdout)
    jsonschema.Draft4Validator(SARIF_SCHEMA).validate(sarif)
    run = sarif["runs"][0]
    assert sarif["version"] == "2.1.0"
    rule_ids = [rule["id"] for rule in run["tool"]["driver"]["rules"]]
    assert {"AEGIS-T002", "AEGIS-H001", "AEGIS-P001"} <= set(rule_ids)
    for res in run["results"]:
        assert run["tool"]["driver"]["rules"][res["ruleIndex"]]["id"] == res["ruleId"]
        uri = res["locations"][0]["physicalLocation"]["artifactLocation"]["uri"]
        assert not uri.startswith("/")  # relative to the repository root, as code scanning requires
        assert "aegisFindingId/v1" in res["partialFingerprints"]
        assert float(res["properties"]["security-severity"]) > 0
    critical = next(r for r in run["results"] if r["ruleId"] == "AEGIS-P001")
    assert critical["level"] == "error"
    rules = {rule["id"]: rule for rule in run["tool"]["driver"]["rules"]}
    assert rules["AEGIS-P001"]["properties"]["tags"] == [
        "security",
        "ai-supply-chain",
        "AML.T0011.000",
        "AML.T0010.003",
        "ML06:2023",
        "LLM03:2025",
        "LLM04:2026",
    ]
    assert "AML.T0148" in rules["AEGIS-T002"]["properties"]["tags"]
    assert (
        "MITRE ATLAS: AML.T0148 Embed Malicious Code in AI Artifacts, AML.T0010.003 Model Repository."
        in (rules["AEGIS-T002"]["fullDescription"]["text"])
    )
    assert "LLM04:2026 Supply Chain" in rules["AEGIS-T002"]["fullDescription"]["text"]


@needs_core
def test_sarif_reports_unscannable_files_as_tool_notifications(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    save_file({"w": _weights(1)}, "clean.safetensors")
    result = _invoke("clean.safetensors", "missing.safetensors", "--format", "sarif")
    assert result.exit_code == 2
    sarif = json.loads(result.stdout)
    jsonschema.Draft4Validator(SARIF_SCHEMA).validate(sarif)
    invocation = sarif["runs"][0]["invocations"][0]
    assert invocation["executionSuccessful"] is False
    assert "missing.safetensors" in invocation["toolExecutionNotifications"][0]["message"]["text"]


# --- Multi-file exit codes ---------------------------------------------------------


@needs_core
def test_multiple_files_take_the_worst_result(model_files):
    assert _invoke("clean.safetensors").exit_code == 0
    assert _invoke("clean.safetensors", "evil.pkl").exit_code == 1
    assert _invoke("clean.safetensors", "nope.safetensors").exit_code == 2


@needs_core
def test_text_format_is_unchanged_by_default(model_files):
    result = _invoke("clean.safetensors")
    assert "Static Analysis Report" in result.stdout
    assert "Model Clean" in result.stdout


# --- Fuzz findings use the same finding object ----------------------------------------


@pytest.mark.claim("C15")
def test_fuzz_findings_validate_against_the_finding_definition(tmp_path):
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file as save_torch

    from tests.fuzz_fixtures import ThresholdBackdoor

    torch.manual_seed(0)
    path = tmp_path / "backdoor.safetensors"
    save_torch(ThresholdBackdoor().state_dict(), str(path))
    out = tmp_path / "fuzz.json"
    result = runner.invoke(
        app,
        [
            "fuzz",
            str(path),
            "--arch",
            "tests.fuzz_fixtures:ThresholdBackdoor",
            "--input-shape",
            "2,10",
            "-n",
            "12",
            "-o",
            str(out),
        ],
    )
    assert result.exit_code == 1, result.output
    findings = json.loads(out.read_text())["findings"]
    assert findings and findings[0]["rule"] == "AEGIS-B001"
    assert findings[0]["references"] == {
        "atlas": [{"id": "AML.T0147", "name": "Poison AI Model"}, {"id": "AML.T0115.001", "name": "Models"}],
        "owasp": [
            "ML10:2023 Model Poisoning",
            "LLM04:2025 Data and Model Poisoning",
            "LLM05:2026 Data and Model Poisoning",
        ],
    }
    finding_schema = {**FINDINGS_SCHEMA["$defs"]["finding"], "$defs": FINDINGS_SCHEMA["$defs"]}
    for finding in findings:
        jsonschema.Draft202012Validator(finding_schema).validate(finding)

"""Tests for the composite GitHub Action, pre-commit hook, fixture workflow, and CI docs (K23, #119)."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import jsonschema
import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
ACTION_PATH = ROOT / "action.yml"
HOOKS_PATH = ROOT / ".pre-commit-hooks.yaml"
WORKFLOW_PATH = ROOT / ".github" / "workflows" / "action-test.yml"
CI_DOC_PATH = ROOT / "docs" / "ci.md"
README_PATH = ROOT / "README.md"
SARIF_SCHEMA = json.loads((ROOT / "tests" / "data" / "sarif-schema-2.1.0.json").read_text(encoding="utf-8"))
CLEAN_FIXTURE = ROOT / "tests" / "data" / "joblib" / "arrays.joblib"

EXPECTED_EXTENSIONS = (
    "safetensors",
    "gguf",
    "pt",
    "pth",
    "bin",
    "pkl",
    "ckpt",
    "keras",
    "h5",
    "onnx",
    "nemo",
    "joblib",
)
EXPECTED_PATHS_GLOB = "**/*.{" + ",".join(EXPECTED_EXTENSIONS) + "}"
PINNED_ACTION_RE = re.compile(r"^[\w.-]+/[\w./-]+@[0-9a-f]{40}$")
SHA256_RE = re.compile(r"\b[0-9a-f]{64}\b")


def _load_yaml(path: Path) -> dict | list:
    assert path.is_file(), f"Missing {path.relative_to(ROOT)}"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _aegis(*args: str | Path) -> subprocess.CompletedProcess:
    env = {**os.environ, "NO_COLOR": "1", "TERM": "dumb", "COLUMNS": "200", "HF_HUB_OFFLINE": "1"}
    return subprocess.run(
        [sys.executable, "-m", "aegis.cli", *map(str, args)],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=120,
    )


@pytest.mark.claim("C59")
def test_action_yml_inputs_defaults_pins_and_exit_handling():
    action = _load_yaml(ACTION_PATH)
    assert isinstance(action, dict)
    assert action["runs"]["using"] == "composite"

    inputs = action["inputs"]
    assert inputs["paths"]["default"] == EXPECTED_PATHS_GLOB
    assert inputs["fail-on"]["default"] == "medium"
    assert inputs["format"]["default"] == "sarif"
    assert re.fullmatch(r"v\d+\.\d+\.\d+", inputs["version"]["default"]), inputs["version"]["default"]

    outputs = action["outputs"]
    assert "exit-code" in outputs
    assert "sarif-file" in outputs

    steps = action["runs"]["steps"]
    upload_steps = [s for s in steps if s.get("uses", "").startswith("github/codeql-action/upload-sarif@")]
    assert len(upload_steps) == 1, "action.yml must upload SARIF with github/codeql-action/upload-sarif"

    for step in steps:
        if "uses" in step:
            assert PINNED_ACTION_RE.fullmatch(step["uses"]), f"{step['uses']} is not pinned to a 40-char commit SHA"
        if "run" in step:
            assert "${{ inputs." not in step["run"], f"step {step.get('name')!r} interpolates inputs.* inside run:"

    install_step = next(s for s in steps if "install" in s.get("name", "").lower())
    install_run = install_step["run"]
    assert len(SHA256_RE.findall(install_run)) >= 3, "install step must embed pinned SHA-256 digests"
    assert "sha256" in install_run.lower(), "install step must verify wheel SHA-256 before installing"

    fail_step = next(s for s in steps if "fail" in s.get("name", "").lower())
    fail_run = fail_step["run"]
    assert "EXIT_CODE" in fail_run and 'exit "$EXIT_CODE"' in fail_run
    assert "ne 0" in fail_run or "!= 0" in fail_run or "!= '0'" in fail_step.get("if", "")


@pytest.mark.claim("C59")
def test_pre_commit_hooks_yaml_matches_all_model_extensions():
    hooks = _load_yaml(HOOKS_PATH)
    assert isinstance(hooks, list)
    matches = [h for h in hooks if h.get("id") == "aegis-scan"]
    assert len(matches) == 1, "Expected exactly one hook with id 'aegis-scan'"
    hook = matches[0]
    assert hook["entry"].startswith("aegis scan")
    assert hook["language"] == "python"
    pattern = re.compile(hook["files"])
    for ext in EXPECTED_EXTENSIONS:
        assert pattern.search(f"models/model.{ext}"), f"hook regex misses .{ext}"
        assert pattern.search(f"model.{ext}"), f"hook regex misses root-level .{ext}"
    for ignored in ("README.md", "train.py", "config.json", "notes.txt", "weights.safetensors.bak"):
        assert not pattern.search(ignored), f"hook regex should not match {ignored}"


@pytest.mark.claim("C59")
def test_action_test_workflow_exercises_attack_unreadable_and_clean_fixtures():
    wf = _load_yaml(WORKFLOW_PATH)
    assert isinstance(wf, dict)
    assert wf.get("permissions", {}).get("contents") == "read"
    job = next(iter(wf["jobs"].values()))
    steps = job["steps"]

    local_action_steps = [s for s in steps if s.get("uses") == "./"]
    assert len(local_action_steps) >= 3, "workflow must run ./ on attack, unreadable and clean fixtures"

    for step in steps:
        uses = step.get("uses", "")
        if uses and uses != "./":
            assert PINNED_ACTION_RE.fullmatch(uses), f"{uses} is not pinned to a 40-char commit SHA"

    raw = WORKFLOW_PATH.read_text(encoding="utf-8")
    assert "continue-on-error: true" in raw
    assert "sarif-schema-2.1.0.json" in raw
    assert "exit-code" in raw
    assert '= "1"' in raw and '= "2"' in raw and '= "0"' in raw
    assert "MARKER" in raw


@pytest.mark.claim("C59")
def test_action_sarif_output_validates_for_attack_clean_and_error(tmp_path):
    marker = tmp_path / "MARKER"
    attack = tmp_path / "attack.pkl"
    attack.write_bytes(f"cposix\nsystem\n(Vtouch {marker}\ntR.".encode())
    missing = tmp_path / "does-not-exist.safetensors"

    attack_res = _aegis("scan", attack, "--format", "sarif", "--fail-on", "medium")
    assert attack_res.returncode == 1
    assert not marker.exists()
    attack_sarif = json.loads(attack_res.stdout)
    jsonschema.validate(attack_sarif, SARIF_SCHEMA)
    assert len(attack_sarif["runs"][0]["results"]) >= 1

    clean_res = _aegis("scan", CLEAN_FIXTURE, "--format", "sarif", "--fail-on", "medium")
    assert clean_res.returncode == 0
    clean_sarif = json.loads(clean_res.stdout)
    jsonschema.validate(clean_sarif, SARIF_SCHEMA)
    assert clean_sarif["runs"][0]["results"] == []

    err_res = _aegis("scan", missing, "--format", "sarif", "--fail-on", "medium")
    assert err_res.returncode == 2
    err_sarif = json.loads(err_res.stdout)
    jsonschema.validate(err_sarif, SARIF_SCHEMA)
    assert err_sarif["runs"][0]["invocations"][0]["executionSuccessful"] is False


def test_docs_ci_exists_documents_exit_codes_and_is_linked_from_readme():
    doc = CI_DOC_PATH.read_text(encoding="utf-8")
    assert "KrishG7/Aegis-Tensor@v0.2.0" in doc
    assert "aegis-scan" in doc
    assert "pre-commit" in doc
    assert "upload-sarif" in doc
    for code in ("`0`", "`1`", "`2`"):
        assert code in doc, f"docs/ci.md must document exit code {code}"
    readme = README_PATH.read_text(encoding="utf-8")
    assert "docs/ci.md" in readme


@pytest.mark.claim("C59")
def test_action_glob_matcher_handles_braces_root_files_and_spaces(tmp_path):
    action = _load_yaml(ACTION_PATH)
    find_step = next(s for s in action["runs"]["steps"] if s.get("id") == "find")
    script = find_step["run"]
    match = re.search(r"<<'PY'\n(.*?)\nPY", script, re.S)
    assert match, "expected embedded Python file finder in action.yml"

    (tmp_path / "root.safetensors").write_bytes(b"a")
    nested = tmp_path / "sub dir" / "inner"
    nested.mkdir(parents=True)
    (nested / "model file.gguf").write_bytes(b"b")
    (tmp_path / "notes.md").write_text("hi", encoding="utf-8")

    env = {
        **os.environ,
        "INPUT_PATHS": EXPECTED_PATHS_GLOB,
        "INPUT_CHANGED_ONLY": "false",
        "EVENT_NAME": "workflow_dispatch",
        "BASE_REF": "",
        "LIST_FILE": str(tmp_path / "list.bin"),
    }
    proc = subprocess.run([sys.executable, "-c", match.group(1)], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    found = [p for p in (tmp_path / "list.bin").read_bytes().decode("utf-8").split("\0") if p]
    assert set(found) == {"root.safetensors", "sub dir/inner/model file.gguf"}


@pytest.mark.skipif(shutil.which("pre-commit") is None, reason="pre-commit not installed")
def test_pre_commit_hook_exits_1_on_attack_and_0_on_clean(tmp_path):
    pre_commit = shutil.which("pre-commit")
    assert pre_commit is not None
    marker = tmp_path / "MARKER"
    attack = tmp_path / "evil.pkl"
    attack.write_bytes(f"cposix\nsystem\n(Vtouch {marker}\ntR.".encode())
    bad = subprocess.run(
        [pre_commit, "try-repo", str(ROOT), "aegis-scan", "--files", str(attack)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert bad.returncode == 1, bad.stdout + bad.stderr
    assert not marker.exists()
    good = subprocess.run(
        [pre_commit, "try-repo", str(ROOT), "aegis-scan", "--files", str(CLEAN_FIXTURE)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert good.returncode == 0, good.stdout + good.stderr

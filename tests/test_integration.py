"""End-to-end tests: the real `aegis` command on files that combine several checks.

Each detector has its own unit tests. These run the installed CLI in a subprocess, as a user or a CI job
runs it, on files where one attack sits inside another format (a payload in a nested pickle in a gzip
stream, a dangerous config target in a gzipped .nemo archive, a payload after joblib arrays in a zlib
file), and check what a user sees: the exit code, the verdict, the JSON report against its schema, and
the SARIF log against the OASIS schema. Attack files are benign rebuilds: the most they could do is
create a marker file in tmp_path, and every test asserts it never appears. No network is used.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import io
import json
import os
import pickle
import subprocess
import sys
import tarfile
import zlib
from pathlib import Path

import jsonschema
import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

from tests.test_pickle_dill_cloudpickle import _consts, _dill_code, _dill_function, _pickle

ROOT = Path(__file__).resolve().parent.parent
FINDINGS_SCHEMA = json.loads((ROOT / "docs" / "schema" / "findings-v1.schema.json").read_text())
SARIF_SCHEMA = json.loads((ROOT / "tests" / "data" / "sarif-schema-2.1.0.json").read_text())
JOBLIB_DATA = ROOT / "tests" / "data" / "joblib"


def aegis(*args: str | Path) -> subprocess.CompletedProcess:
    env = {**os.environ, "NO_COLOR": "1", "TERM": "dumb", "COLUMNS": "200", "HF_HUB_OFFLINE": "1"}
    return subprocess.run(
        [sys.executable, "-m", "aegis.cli", *map(str, args)],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=300,
    )


def scan_json(path: Path) -> tuple[int, dict]:
    result = aegis("scan", path, "--format", "json")
    report = json.loads(result.stdout)
    jsonschema.validate(report, FINDINGS_SCHEMA)
    return result.returncode, report


def rules(report: dict) -> set[tuple[str, str]]:
    return {(f["rule"], f["severity"]) for file in report["files"] for f in file["findings"]}


def check_sarif(path: Path) -> dict:
    result = aegis("scan", path, "--format", "sarif")
    log = json.loads(result.stdout)
    jsonschema.validate(log, SARIF_SCHEMA)
    return log


@pytest.fixture
def marker(tmp_path):
    path = tmp_path / "MARKER"
    yield path
    assert not path.exists(), "a scan ran code from the file it scanned"


def _payload(marker: Path) -> bytes:
    return f"cposix\nsystem\n(Vtouch {marker}\ntR.".encode()


def _nemo(path: Path, config: str, *, gzipped: bool) -> Path:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name, data in (("model_config.yaml", config.encode()), ("model_weights.ckpt", pickle.dumps({"w": 1}))):
            info = tarfile.TarInfo(f"./{name}")
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    raw = buffer.getvalue()
    path.write_bytes(gzip.compress(raw, mtime=0) if gzipped else raw)
    return path


def _safetensors(path: Path, metadata: dict[str, str]) -> Path:
    rng = np.random.default_rng(0)
    save_file({"w": rng.standard_normal((128, 128)).astype(np.float32)}, str(path), metadata=metadata)
    return path


# --- Attacks inside other formats are found, and reported the same way in every output --------------


def test_payload_in_a_base64_pickle_inside_a_gzipped_pickle_is_critical(tmp_path, marker):
    inner = base64.b64encode(_payload(marker)).decode()
    path = tmp_path / "model.pkl.gz"
    path.write_bytes(gzip.compress(pickle.dumps({"weights": [1.0, 2.0], "extra": inner}, protocol=4), mtime=0))
    code, report = scan_json(path)
    assert code == 1
    assert report["verdict"]["level"] == "critical"
    assert ("AEGIS-P001", "critical") in rules(report)
    assert ("AEGIS-P018", "medium") in rules(report)
    check_sarif(path)


def test_dangerous_target_in_a_gzipped_nemo_archive_is_critical(tmp_path, marker):
    path = _nemo(
        tmp_path / "model.nemo", f"model:\n  _target_: os.system\n  _args_: ['touch {marker}']\n", gzipped=True
    )
    code, report = scan_json(path)
    assert code == 1
    assert report["verdict"]["level"] == "critical"
    assert ("AEGIS-I001", "critical") in rules(report)
    messages = [f["message"] for file in report["files"] for f in file["findings"]]
    assert any("os.system" in message and "model._target_" in message for message in messages)
    check_sarif(path)


def test_payload_after_joblib_arrays_in_a_zlib_file_is_critical(tmp_path, marker):
    clean = (JOBLIB_DATA / "arrays.joblib").read_bytes()
    path = tmp_path / "model.joblib"
    path.write_bytes(zlib.compress(clean + _payload(marker), 3))
    code, report = scan_json(path)
    assert code == 1
    assert ("AEGIS-P001", "critical") in rules(report)


def test_dill_function_whose_code_uses_os_is_critical_inside_a_compressed_file(tmp_path, marker):
    body = _dill_function(_dill_code(["os", "system"], _consts(f"touch {marker}")))
    path = tmp_path / "pipeline.pkl.bz2"
    import bz2

    path.write_bytes(bz2.compress(_pickle(body)))
    code, report = scan_json(path)
    assert code == 1
    assert report["verdict"]["level"] == "critical"
    assert any(rule == "AEGIS-P025" for rule, _ in rules(report))


def test_dangerous_metadata_is_flagged_and_strip_metadata_removes_only_it(tmp_path, marker):
    source = _safetensors(
        tmp_path / "model.safetensors",
        {"format": "pt", "note": f"import os; os.system('touch {marker}')", "license": "apache-2.0"},
    )
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    code, report = scan_json(source)
    assert code == 1
    assert any(rule == "AEGIS-H009" for rule, _ in rules(report))

    output = tmp_path / "model.disarmed.safetensors"
    result = aegis("disarm", source, output, "--strip-metadata")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "note" in result.stdout
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before, "disarm changed its input"

    code, report = scan_json(output)
    assert not any(rule == "AEGIS-H009" for rule, _ in rules(report))
    from safetensors import safe_open

    with safe_open(str(output), "np") as handle:
        assert handle.metadata() == {"format": "pt", "license": "apache-2.0"}
    assert load_file(str(output))["w"].shape == (128, 128)


# --- Clean files of every merged format get no finding, and never the word "safe" --------------------


@pytest.mark.parametrize("kind", ["safetensors", "pickle", "nemo", "nemo.gz", "joblib", "joblib-zlib"])
def test_clean_files_have_no_known_findings(tmp_path, kind):
    if kind == "safetensors":
        path = _safetensors(tmp_path / "clean.safetensors", {"format": "pt"})
    elif kind == "pickle":
        path = tmp_path / "clean.pkl"
        path.write_bytes(pickle.dumps({"a": 1, "b": [1.5, "text"]}, protocol=4))
    elif kind.startswith("nemo"):
        config = "model:\n  encoder:\n    _target_: nemo.collections.asr.modules.ConformerEncoder\n    d_model: 256\n"
        path = _nemo(tmp_path / "clean.nemo", config, gzipped=kind.endswith("gz"))
    else:
        path = JOBLIB_DATA / ("arrays_zlib.joblib" if kind == "joblib-zlib" else "arrays.joblib")
    code, report = scan_json(path)
    assert (code, report["verdict"]["level"]) == (0, "no_known_findings"), rules(report)
    text = aegis("scan", path)
    assert text.returncode == 0
    assert "NO KNOWN FINDINGS" in text.stdout
    assert "SAFE" not in text.stdout.upper().replace("SAFETENSORS", "").replace("SAFE_INSTANTIATE", "")
    check_sarif(path)


def test_real_class_in_a_submodule_named_like_a_dangerous_module_passes_and_an_attack_through_it_fails(
    tmp_path, marker
):
    """F2: Lightning's real `launchers.multiprocessing` launcher is cleared; reaching `os` through it is not."""
    launcher = "lightning.pytorch.strategies.launchers.multiprocessing._MultiProcessingLauncher"
    real = _nemo(tmp_path / "real.nemo", f"trainer:\n  launcher:\n    _target_: {launcher}\n", gzipped=True)
    code, report = scan_json(real)
    assert code == 0
    assert report["verdict"]["level"] == "no_known_findings"
    assert "NO KNOWN FINDINGS" in aegis("scan", real).stdout
    attack = launcher.rsplit(".", 1)[0] + ".os.system"
    bad = _nemo(tmp_path / "bad.nemo", f"model:\n  _target_: {attack}\n  _args_: ['touch {marker}']\n", gzipped=True)
    code, report = scan_json(bad)
    assert code == 1
    assert ("AEGIS-I001", "critical") in rules(report)
    pickled = _nemo(
        tmp_path / "artifact.nemo", "io:\n  _target_: nemo.lightning.io.artifact.pickle.PickleArtifact\n", gzipped=False
    )
    code, report = scan_json(pickled)
    assert code == 1
    messages = [f["message"] for file in report["files"] for f in file["findings"]]
    assert any("cloudpickle" in message for message in messages)
    check_sarif(bad)


# --- Several files at once, and files that cannot be scanned -----------------------------------------


def test_several_files_are_counted_by_verdict_and_the_scan_fails_on_the_worst(tmp_path, marker):
    clean = _safetensors(tmp_path / "clean.safetensors", {"format": "pt"})
    bad = tmp_path / "bad.pkl"
    bad.write_bytes(_payload(marker))
    unlisted = _nemo(tmp_path / "model.nemo", "model:\n  _target_: thirdparty.models.Net\n", gzipped=False)
    result = aegis("scan", clean, bad, unlisted, "--format", "json")
    report = json.loads(result.stdout)
    jsonschema.validate(report, FINDINGS_SCHEMA)
    assert result.returncode == 1
    assert report["verdict"]["files"] == {"no_known_findings": 1, "suspicious": 1, "critical": 1}
    log = json.loads(aegis("scan", clean, bad, unlisted, "--format", "sarif").stdout)
    jsonschema.validate(log, SARIF_SCHEMA)


def test_folder_scan_counts_verdicts_and_reports_hidden_entries(tmp_path, marker):
    folder = tmp_path / "repo"
    folder.mkdir()
    _safetensors(folder / "clean.safetensors", {"format": "pt"})
    (folder / "bad.pkl").write_bytes(_payload(marker))
    (folder / "config.json").write_text('{"model_type": "gpt2"}', encoding="utf-8")
    (folder / ".git").mkdir()
    (folder / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")

    code, report = scan_json(folder)
    assert code == 1
    assert report["verdict"]["level"] == "critical"
    assert report["verdict"]["files"]["no_known_findings"] == 2
    assert report["verdict"]["files"]["suspicious"] == 1
    assert report["verdict"]["files"]["critical"] == 1
    assert ("AEGIS-P001", "critical") in rules(report)
    assert ("AEGIS-X004", "medium") in rules(report)
    check_sarif(folder)


def test_clean_and_empty_folder_get_no_known_findings(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    code, report = scan_json(empty)
    assert (code, report["verdict"]["level"]) == (0, "no_known_findings")
    text = aegis("scan", empty)
    assert text.returncode == 0
    assert "NO KNOWN FINDINGS" in text.stdout
    check_sarif(empty)

    clean = tmp_path / "clean_repo"
    clean.mkdir()
    _safetensors(clean / "model.safetensors", {"format": "pt"})
    (clean / "config.json").write_text('{"model_type": "gpt2"}', encoding="utf-8")
    (clean / "model_config.yaml").write_text("name: demo\nlayers: 2\n", encoding="utf-8")
    code, report = scan_json(clean)
    assert (code, report["verdict"]["level"]) == (0, "no_known_findings")
    check_sarif(clean)


def test_folder_yaml_and_disguised_pickle_and_oversized_text(tmp_path, marker, monkeypatch):
    import aegis.repofiles as repofiles

    folder = tmp_path / "yaml_repo"
    folder.mkdir()
    (folder / "bad.yaml").write_text("model:\n  _target_: os.system\n", encoding="utf-8")
    (folder / "disguised.yaml").write_bytes(_payload(marker))
    code, report = scan_json(folder)
    assert code == 1
    found = rules(report)
    assert ("AEGIS-I001", "critical") in found
    assert ("AEGIS-P001", "critical") in found
    assert not marker.exists()

    big_folder = tmp_path / "big_text"
    big_folder.mkdir()
    (big_folder / "big.yaml").write_text("a: 1\n" * 10, encoding="utf-8")
    (big_folder / "config.json").write_text('{"a": "12345678901234567890"}', encoding="utf-8")
    monkeypatch.setattr(repofiles, "MAX_REPO_TEXT_BYTES", 16)
    from typer.testing import CliRunner

    from aegis.cli import app

    res = CliRunner().invoke(app, ["scan", str(big_folder), "--format", "json"])
    assert res.exit_code == 1
    big_report = json.loads(res.stdout)
    jsonschema.validate(big_report, FINDINGS_SCHEMA)
    assert any(f["rule"] == "AEGIS-X004" for entry in big_report["files"] for f in entry["findings"])


def test_folder_scan_handles_hooks_errors_and_text_output(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    import aegis.repofiles as repofiles
    from aegis.cli import app
    from aegis.findings import _make

    folder = tmp_path / "hook_repo"
    folder.mkdir()
    (folder / "config.json").write_text("{}", encoding="utf-8")
    (folder / "model_config.yaml").write_text("name: ok\n", encoding="utf-8")

    monkeypatch.setattr(
        repofiles,
        "REPO_FILE_CHECKS",
        {"config.json": [lambda data, label: [_make("AEGIS-X004", "file hook hit", {"file": label})]]},
    )
    monkeypatch.setattr(
        repofiles,
        "REPO_CHECKS",
        [lambda root, files, texts, label: [_make("AEGIS-X004", "repo hook hit", {"file": label})]],
    )
    res = CliRunner().invoke(app, ["scan", str(folder), "--format", "json"])
    assert res.exit_code == 1
    msgs = [f["message"] for entry in json.loads(res.stdout)["files"] for f in entry["findings"]]
    assert "file hook hit" in msgs
    assert "repo hook hit" in msgs

    text_res = CliRunner().invoke(app, ["scan", str(folder)])
    assert text_res.exit_code == 1
    assert "file hook hit" in text_res.stdout

    # ScanError and OSError inside a folder must produce exit 2 without crashing text output.
    from aegis.cli import ScanError

    monkeypatch.setattr("aegis.cli._scan_file", lambda *a, **k: (_ for _ in ()).throw(ScanError("boom")))
    err_res = CliRunner().invoke(app, ["scan", str(folder)])
    assert err_res.exit_code == 2

    def deny_read(*a, **k):
        raise OSError("read failed")

    monkeypatch.setattr("aegis.cli._read_bounded_text", deny_read)
    monkeypatch.setattr(
        "aegis.cli._scan_file",
        lambda path, *a, **k: {
            "path": str(path),
            "format": "json",
            "kind": "format",
            "findings": [],
            "tensors": [],
            "verdict": {"level": "no_known_findings", "label": "NO KNOWN FINDINGS"},
        },
    )
    os_err_res = CliRunner().invoke(app, ["scan", str(folder), "--fail-on", "critical", "--format", "json"])
    assert os_err_res.exit_code == 2
    assert any(f["rule"] == "AEGIS-X004" for entry in json.loads(os_err_res.stdout)["files"] for f in entry["findings"])


@pytest.mark.skipif(os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0), reason="requires non-root POSIX")
def test_folder_with_unreadable_regular_file_exits_2_even_with_fail_on_critical(tmp_path):
    folder = tmp_path / "perm_repo"
    folder.mkdir()
    (folder / "config.json").write_text('{"model_type": "qwen2"}', encoding="utf-8")
    locked = folder / "unreadable.bin"
    locked.write_bytes(b"secret")
    locked.chmod(0)
    try:
        res = aegis("scan", folder, "--fail-on", "critical", "--format", "json")
        assert res.returncode == 2
        report = json.loads(res.stdout)
        jsonschema.validate(report, FINDINGS_SCHEMA)
        assert any(entry["path"].endswith("unreadable.bin") and entry.get("error") for entry in report["files"])
        assert report["verdict"]["level"] != "no_known_findings"
    finally:
        locked.chmod(0o644)


def test_real_shaped_clean_model_folder_gets_no_known_findings(tmp_path):
    folder = tmp_path / "smollm2_like"
    folder.mkdir()
    _safetensors(folder / "model.safetensors", {"format": "pt"})
    (folder / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen2ForCausalLM"],
                "model_type": "qwen2",
                "hidden_size": 896,
                "num_hidden_layers": 24,
                "vocab_size": 151936,
                "torch_dtype": "bfloat16",
            }
        ),
        encoding="utf-8",
    )
    (folder / "tokenizer_config.json").write_text(
        json.dumps({"bos_token": "<|im_start|>", "eos_token": "<|im_end|>", "tokenizer_class": "Qwen2Tokenizer"}),
        encoding="utf-8",
    )
    (folder / "model_config.yaml").write_text("name: demo\narchitecture: qwen2\n", encoding="utf-8")
    (folder / "chat_template.jinja").write_text(
        "{% for m in messages %}{{ m['role'] + ': ' + m['content'] }}{% endfor %}", encoding="utf-8"
    )
    code, report = scan_json(folder)
    assert (code, report["verdict"]["level"]) == (0, "no_known_findings")
    check_sarif(folder)


def test_folder_scan_checks_chat_templates_and_disguised_jinja(tmp_path, marker):
    evil = "{{ cycler.__init__.__globals__.os.popen('touch " + str(marker) + "').read() }}"
    folder = tmp_path / "tpl_repo"
    extra = folder / "additional_chat_templates"
    extra.mkdir(parents=True)
    (folder / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": [{"name": "tool", "template": evil}]}), encoding="utf-8"
    )
    (folder / "chat_template.jinja").write_text(evil, encoding="utf-8")
    (extra / "agent.jinja").write_text(evil, encoding="utf-8")
    (folder / "chat_template.json").write_text(json.dumps({"chat_template": evil}), encoding="utf-8")
    (folder / "disguised.jinja").write_bytes(_payload(marker))

    code, report = scan_json(folder)
    assert code == 1
    found = rules(report)
    assert ("AEGIS-G001", "critical") in found
    assert ("AEGIS-P001", "critical") in found
    assert not marker.exists()
    check_sarif(folder)
    by_name = {Path(entry["path"]).name: entry for entry in report["files"]}
    assert by_name["tokenizer_config.json"]["findings"][0]["location"]["entry"] == "chat_template[tool]"
    assert by_name["chat_template.json"]["findings"][0]["location"]["entry"] == "chat_template"
    assert by_name["chat_template.jinja"]["findings"]
    assert all(f["rule"] == "AEGIS-G001" for f in by_name["chat_template.jinja"]["findings"])
    assert by_name["agent.jinja"]["findings"]
    assert all(f["rule"] == "AEGIS-G001" for f in by_name["agent.jinja"]["findings"])


def test_direct_single_file_scan_checks_chat_templates(tmp_path, marker):
    evil = "{{ cycler.__init__.__globals__.os.popen('touch " + str(marker) + "').read() }}"
    clean = "{% for m in messages %}{{ m['role'] + ': ' + m['content'] }}{% endfor %}"

    tc = tmp_path / "tokenizer_config.json"
    tc.write_text(json.dumps({"chat_template": evil}), encoding="utf-8")
    code, report = scan_json(tc)
    assert code == 1
    assert ("AEGIS-G001", "critical") in rules(report)
    assert all(f["location"]["entry"] == "chat_template" for f in report["files"][0]["findings"])
    check_sarif(tc)

    evil_jinja = tmp_path / "chat_template.jinja"
    evil_jinja.write_text(evil, encoding="utf-8")
    code, report = scan_json(evil_jinja)
    assert code == 1
    assert ("AEGIS-G001", "critical") in rules(report)

    clean_jinja = tmp_path / "clean.jinja"
    clean_jinja.write_text(clean, encoding="utf-8")
    code, report = scan_json(clean_jinja)
    assert (code, report["verdict"]["level"]) == (0, "no_known_findings")

    extra_dir = tmp_path / "additional_chat_templates"
    extra_dir.mkdir()
    no_ext = extra_dir / "tool_use"
    no_ext.write_text(evil, encoding="utf-8")
    code, report = scan_json(no_ext)
    assert code == 1
    assert ("AEGIS-G001", "critical") in rules(report)

    disguised = tmp_path / "fake.jinja"
    disguised.write_bytes(_payload(marker))
    code, report = scan_json(disguised)
    assert code == 1
    assert ("AEGIS-P001", "critical") in rules(report)
    assert not marker.exists()


def test_folder_with_unreadable_file_exits_2_even_with_fail_on_critical(tmp_path):
    from unittest.mock import patch

    from typer.testing import CliRunner

    from aegis.cli import app

    folder = tmp_path / "repo"
    folder.mkdir()
    (folder / "config.json").write_text("{}", encoding="utf-8")
    locked = folder / "locked_dir"
    locked.mkdir()

    real_scandir = os.scandir

    def deny_locked(path):
        if Path(path) == locked:
            raise PermissionError("permission denied")
        return real_scandir(path)

    with patch("os.scandir", side_effect=deny_locked):
        res = CliRunner().invoke(app, ["scan", str(folder), "--fail-on", "critical", "--format", "json"])
    assert res.exit_code == 2
    report = json.loads(res.stdout)
    jsonschema.validate(report, FINDINGS_SCHEMA)
    assert any(f["rule"] == "AEGIS-X004" for entry in report["files"] for f in entry["findings"])


def test_fail_on_critical_passes_a_suspicious_file_and_still_fails_a_critical_one(tmp_path, marker):
    suspicious = _nemo(tmp_path / "model.nemo", "model:\n  _target_: thirdparty.models.Net\n", gzipped=False)
    critical = tmp_path / "bad.pkl"
    critical.write_bytes(_payload(marker))
    assert aegis("scan", suspicious, "--fail-on", "critical").returncode == 0
    assert aegis("scan", critical, "--fail-on", "critical").returncode == 1


def test_a_missing_file_is_an_error_not_a_pass(tmp_path):
    result = aegis("scan", tmp_path / "does-not-exist.safetensors")
    assert result.returncode == 2

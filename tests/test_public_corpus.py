"""benchmarks/public_corpus.py and claim C37. The samples are real attack files and are not in the
repository, so these tests check the pinned manifest, the committed results and the benign
rebuilds offline; the Aegis column for the rebuilds is re-run here."""

import ast
import json
import pickletools
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from aegis import CORE_AVAILABLE  # noqa: E402
from benchmarks import public_corpus, public_fixtures  # noqa: E402
from benchmarks.fingerprint import detection_fingerprint  # noqa: E402

needs_core = pytest.mark.skipif(not CORE_AVAILABLE, reason="aegis_core Rust extension not compiled")
HEX40 = re.compile(r"[0-9a-f]{40}")
HEX64 = re.compile(r"[0-9a-f]{64}")


def _manifest():
    return public_corpus.load_manifest()


def _results():
    return json.loads(public_corpus.RESULTS_PATH.read_text())


def test_sources_are_pinned_to_full_commits():
    for name, source in public_corpus.SOURCES.items():
        assert HEX40.fullmatch(source["commit"]), name
        assert source["licence"] == "MIT", name


def test_manifest_is_well_formed():
    manifest = _manifest()
    ids = [e["id"] for e in manifest]
    assert len(ids) == len(set(ids))
    for entry in manifest:
        assert entry["corpus"] in public_corpus.SOURCES, entry["id"]
        assert entry["id"] == f"{entry['corpus']}:{entry['path']}"
        assert HEX64.fullmatch(entry["sha256"]), entry["id"]
        assert entry["size"] > 0, entry["id"]
        assert entry["label"] in public_corpus.LABELS, entry["id"]
        assert public_corpus._label(entry["corpus"], entry["path"]) == (entry["label"], entry["note"])


def test_manifest_holds_every_modelaudit_case():
    paths = {e["path"].removeprefix("tests/assets/") for e in _manifest() if e["corpus"] == "modelaudit"}
    assert paths == set(public_corpus.MODELAUDIT_MALICIOUS) | set(public_corpus.MODELAUDIT_BENIGN)


def test_every_source_has_malicious_and_benign_samples():
    manifest = _manifest()
    for corpus in public_corpus.SOURCES:
        labels = {e["label"] for e in manifest if e["corpus"] == corpus}
        assert {"malicious", "benign"} <= labels, corpus


@pytest.mark.parametrize(
    ("path", "data", "expected"),
    [
        ("a.pt", b"PK\x03\x04....archive/data.pkl....", "pickle"),
        ("a.keras", b"PK\x03\x04....", "keras"),
        ("a.zip", b"PK\x03\x04....", "archive"),
        ("a.h5", b"\x89HDF\r\n\x1a\n....", "keras"),
        ("a.pt", b"\x89PNG\r\n\x1a\n....", "other"),
        ("a.safetensors", (12).to_bytes(8, "little") + b'{"a": "b"}  ', "safetensors"),
        ("saved_model.pb", b"\x08\x01\x12", "savedmodel"),
        ("t.jinja", b"{{ x }}", "jinja"),
        ("c.json", b'  {"a": 1}', "json"),
        ("a.pkl", b"\x80\x04\x95", "pickle"),
    ],
)
def test_detect_format(path, data, expected):
    assert public_corpus.detect_format(path, data) == expected


# --- The Fickling rebuilds ---------------------------------------------------------------------------


def test_rebuilds_are_unique_and_cite_their_advisory():
    ids = [r.id for r in public_fixtures.REBUILDS]
    advisories = [r.advisory for r in public_fixtures.REBUILDS]
    assert len(ids) == len(set(ids))
    assert len(advisories) == len(set(advisories))
    assert not set(advisories) & set(public_fixtures.NOT_FILE_TECHNIQUES)
    for rebuild in public_fixtures.REBUILDS:
        assert re.fullmatch(r"GHSA(-[0-9a-z]{4}){3}", rebuild.advisory), rebuild.id
        assert rebuild.cve is None or re.fullmatch(r"CVE-\d{4}-\d{4,}", rebuild.cve), rebuild.id


@pytest.mark.parametrize("rebuild", public_fixtures.REBUILDS, ids=lambda r: r.id)
def test_rebuild_is_a_valid_pickle(rebuild, tmp_path):
    data = rebuild.build(tmp_path / "MARKER")
    opcodes = [op.name for op, _arg, _pos in pickletools.genops(data)]
    assert opcodes[-1] == "STOP"
    assert not (tmp_path / "MARKER").exists()


@needs_core
@pytest.mark.claim("C37")
@pytest.mark.parametrize("rebuild", public_fixtures.REBUILDS, ids=lambda r: r.id)
def test_aegis_flags_every_rebuild_and_no_payload_runs(rebuild, tmp_path):
    from benchmarks.comparison import run_aegis

    marker = tmp_path / "MARKER"
    sample = tmp_path / f"{rebuild.id}.pkl"
    sample.write_bytes(rebuild.build(marker))
    assert run_aegis(sample)["flagged"], rebuild.advisory
    assert not marker.exists()


# --- The committed results ---------------------------------------------------------------------------


@pytest.mark.claim("C37")
def test_committed_results_match_the_manifest_and_the_current_detection_code():
    results = _results()
    assert results["fingerprint"] == detection_fingerprint(), (
        "the detection code changed since the public-corpus benchmark ran: re-run benchmarks/public_corpus.py"
    )
    expected = {e["id"] for e in _manifest()} | {e["id"] for e in public_corpus.rebuild_entries()}
    assert {s["id"] for s in results["samples"]} == expected
    for sample in results["samples"]:
        assert set(sample["results"]) == set(public_corpus.TOOLS), sample["id"]


@pytest.mark.claim("C37")
def test_every_aegis_miss_is_a_known_gap_with_a_strict_xfail():
    misses = {s["id"] for s in public_corpus.aegis_misses(_results())}
    assert misses == set(public_corpus.KNOWN_MISSES)
    strict_xfails = _strict_xfail_tests()
    for sample_id, test in public_corpus.KNOWN_MISSES.items():
        assert test in strict_xfails, f"{sample_id}: no strict xfail test named {test}"


@pytest.mark.claim("C37")
def test_every_benign_file_aegis_flags_has_a_stated_reason():
    flagged = {s["id"] for s in public_corpus.aegis_benign_flags(_results())}
    assert flagged == set(public_corpus.BENIGN_FLAG_REASONS)


def _strict_xfail_tests() -> set[str]:
    """`file::name` of every test function decorated with xfail(strict=True)."""
    found = set()
    for path in (ROOT / "tests").glob("test_*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.FunctionDef):
                continue
            for decorator in node.decorator_list:
                if (
                    isinstance(decorator, ast.Call)
                    and ast.unparse(decorator.func).endswith("xfail")
                    and any(k.arg == "strict" and ast.unparse(k.value) == "True" for k in decorator.keywords)
                ):
                    found.add(f"tests/{path.name}::{node.name}")
    return found


# --- Scoring and report ------------------------------------------------------------------------------


def _fake(rows):
    return {
        "fingerprint": "f",
        "versions": {"aegis": "0", "picklescan": "1", "modelscan": "2", "fickling": "3"},
        "tools_python": "3.12",
        "sources": {"picklescan": {**public_corpus.SOURCES["picklescan"]}},
        "samples": [
            {
                "id": f"picklescan:s{i}",
                "corpus": "picklescan",
                "path": f"s{i}",
                "label": label,
                "note": "",
                "format": fmt,
                "results": {tool: {"flagged": flag, "error": None} for tool, flag in flags.items()},
            }
            for i, (label, fmt, flags) in enumerate(rows)
        ],
    }


ALL = dict.fromkeys(public_corpus.TOOLS, True)
NONE = dict.fromkeys(public_corpus.TOOLS, False)


def test_tools_are_scored_only_on_formats_they_support():
    results = _fake(
        [
            ("malicious", "pickle", ALL),
            ("malicious", "keras", {**ALL, "picklescan": False}),
            ("malicious", "archive", NONE),
            ("malicious", "savedmodel", {**NONE, "modelscan": True}),
            ("benign", "gguf", {**NONE, "fickling": True}),
            ("invalid", "other", ALL),
        ]
    )
    totals = public_corpus.summary(results)
    assert totals["picklescan"]["all"]["malicious"]["total"] == 1  # the Keras file is not counted
    assert totals["modelscan"]["all"]["malicious"] == {"flagged": 3, "total": 3, "errors": 0}  # with SavedModel
    assert totals["fickling"]["all"]["benign"]["total"] == 0  # its GGUF "false alarm" is not applicable
    assert totals["aegis"]["all"]["malicious"]["total"] == 2  # no tool is scored on a generic archive
    assert public_corpus.aegis_misses(results) == []


def test_report_lists_every_file_and_every_miss(tmp_path, monkeypatch):
    monkeypatch.setattr(public_corpus, "REPORT_PATH", tmp_path / "public_corpus.md")
    results = _fake([("malicious", "pickle", {**ALL, "aegis": False}), ("benign", "pickle", NONE)])
    public_corpus.write_report(results)
    text = (tmp_path / "public_corpus.md").read_text()
    assert "| `picklescan:s0` | malicious | pickle | ❌ | ✅ | ✅ | ✅ |" in text
    assert "- `picklescan:s0` (pickle): not tracked yet" in text
    assert "## Benign files Aegis flagged\n\nNone." in text
    assert "| **All** | 2 | 0 of 1 | 1 of 1 | 1 of 1 | 1 of 1 | 0 of 1 | 0 of 1 | 0 of 1 | 0 of 1 |" in text

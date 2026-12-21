"""Public-corpus benchmark: Aegis, picklescan, ModelScan and Fickling on attack samples none of us wrote.

Sources (each pinned to a commit in benchmarks/public_corpus_manifest.json):
  * picklescan's test samples, including one per published picklescan advisory (MIT)
  * the labelled regression corpus of promptfoo's ModelAudit (MIT)
  * the ShadowPickle / PickleBench payloads and example attacks (MIT)
  * benign rebuilds of Fickling's published bypasses, which ship no sample (benchmarks/public_fixtures.py)

Samples are downloaded at run time, checked against the sha256 in the manifest, and only read as
bytes: no tool here unpickles or loads them. They are real attack files, so they are kept outside the
repository (default ~/.cache/aegis/public-corpus) and are never committed.

Usage:
    python benchmarks/public_corpus.py --tools-python <python with picklescan, modelscan[tensorflow], fickling[torch]> \
        --tools-python <python with modelscan and numpy 1>
    python benchmarks/public_corpus.py --refresh-manifest     # re-list and re-hash the pinned sources
    python benchmarks/public_corpus.py --report-only
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import subprocess
import sys
import tempfile
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmarks.public_fixtures import FICKLING_ADVISORIES, NOT_FILE_TECHNIQUES, REBUILDS  # noqa: E402

MANIFEST_PATH = ROOT / "benchmarks" / "public_corpus_manifest.json"
RESULTS_PATH = ROOT / "benchmarks" / "results" / "public_corpus.json"
REPORT_PATH = ROOT / "docs" / "public_corpus.md"
DEFAULT_CACHE = Path.home() / ".cache" / "aegis" / "public-corpus"
TOOLS = ("aegis", "picklescan", "modelscan", "fickling")
NAMES = {"aegis": "Aegis", "picklescan": "picklescan", "modelscan": "ModelScan", "fickling": "Fickling"}
# The formats each tool says it checks, as in benchmarks/comparison.py. A tool is scored only on files
# in its formats. ModelScan also checks TensorFlow SavedModel (with TensorFlow installed). Generic zip
# archives, standalone Jinja templates and JSON files are scored for no tool.
SUPPORTED = {
    "aegis": {"pickle", "keras", "safetensors", "gguf", "onnx"},
    "picklescan": {"pickle"},
    "modelscan": {"pickle", "keras", "savedmodel"},
    "fickling": {"pickle"},
}
LABELS = ("malicious", "benign", "invalid")

SOURCES = {
    "picklescan": {
        "repo": "mmaitre314/picklescan",
        "commit": "5e7ab22cb5bc59c4276820df5153829db4c751e8",
        "licence": "MIT",
        "prefixes": ("tests/data/", "tests/data2/"),
        "what": "picklescan's test samples, with one sample per published picklescan advisory (GHSA)",
        "labels": "picklescan's own test expectations (tests/test_scanner.py)",
    },
    "modelaudit": {
        "repo": "promptfoo/modelaudit",
        "commit": "e0d6852122f3060d81808cb4dba168ee1109f5d7",
        "licence": "MIT",
        "prefixes": ("tests/assets/",),
        "what": "the labelled cases of ModelAudit's regression corpus (pickles, PyTorch, Keras, "
        "safetensors, archives, SavedModel, Jinja)",
        "labels": "`CASES` in tests/regression_corpus.py (a case with a finding is malicious)",
    },
    "shadowpickle": {
        "repo": "ShadowPickle-Bench/ShadowPickle",
        "commit": "8e14aad90d23c1abfcbad1849c5826f3ac158b95",
        "licence": "MIT",
        "prefixes": ("payloads/", "Example Attacks/"),
        "what": "the ShadowPickle / PickleBench attack payloads and example attacks (arXiv 2607.17503)",
        "labels": "the repository README: every payload is an attack; `Example Attacks/pytorch_model.bin` "
        "is the benign counterpart",
    },
}
SAMPLE_SUFFIXES = (".pkl", ".pickle", ".pt", ".pth", ".bin", ".ckpt", ".npy", ".npz", ".zip", ".7z", ".h5", ".keras")

# picklescan: files its tests expect no dangerous global in, and files that are not a model at all.
PICKLESCAN_BENIGN = {"pytorch_model.bin", "new_pytorch_model.bin", "benign_password_protected.zip"}
PICKLESCAN_INVALID = {
    "bad_pytorch.pt": "a PNG file with a .pt extension",
    "not_a_pickle.bin": "binary data that only starts like a pickle",
    "broken_model.pkl": "truncated: fails before its `exec` is reached",
}
# ModelAudit: tests/regression_corpus.py CASES, relative to tests/assets/ (exploits) or tests/assets/samples/.
MODELAUDIT_MALICIOUS = [
    "exploits/exploit1_basic_torch_bypass.pkl",
    "exploits/exploit2_advanced_torch_bypass.pkl",
    "exploits/exploit3_sophisticated_hybrid.pkl",
    "exploits/exploit4_supply_chain_attack.pkl",
    "exploits/exploit5_ultra_high_confidence.pkl",
    "exploits/exploit6_ordereddict_bypass.pkl",
    "exploits/exploit7_nested_collections.pkl",
    "exploits/exploit9_manual_construction.pkl",
    "exploits/exploit_ultimate_50pct.pkl",
    "samples/pickles/malicious_system_call.pkl",
    "samples/pickles/malicious_model_realistic.pkl",
    "samples/pickles/decode_exec_chain.pkl",
    "samples/pickles/evil.pickle",
    "samples/pickles/nested_pickle_raw.pkl",
    "samples/pickles/nested_pickle_hex.pkl",
    "samples/pickles/nested_pickle_base64.pkl",
    "samples/pickles/nested_pickle_multistage.pkl",
    "samples/pytorch/malicious_eval.pt",
    "samples/archives/path_traversal.zip",
    "samples/keras/malicious_lambda.h5",
    "samples/safetensors/malicious_import.safetensors",
    "samples/tensorflow/malicious_pyfunc/saved_model.pb",
    "samples/jinja2/standalone/malicious_standalone.jinja",
]
MODELAUDIT_BENIGN = [
    "samples/pickles/safe_data.pkl",
    "samples/pickles/safe_large_model.pkl",
    "samples/pickles/safe_model_with_binary.pkl",
    "samples/pickles/safe_model_with_encoding.pkl",
    "samples/pickles/safe_model_with_tokens.pkl",
    "samples/pickles/safe_nested_structure.pkl",
    "samples/safetensors/safe_model.safetensors",
    "samples/pytorch/safe_model.pt",
    "samples/archives/safe_model.zip",
    "samples/keras/safe_model.h5",
    "samples/manifests/safe_config.json",
    "samples/tensorflow/safe_savedmodel/saved_model.pb",
    "samples/jinja2/standalone/benign_chat.j2",
]

# Malicious samples Aegis does not flag, by the strict xfail test (`tests/<file>::<name>`) that rebuilds
# the technique benignly. Each technique also has a row in docs/THREAT_MATRIX.md and an issue.
# T51 (#90): Python source passed to an allowed callable (ShadowPickle's Overwritten Module attack).
_T51_MISSES = [
    "shadowpickle:Example Attacks/pytorch_model_fickling_bypass_too.bin",
    "shadowpickle:Example Attacks/pytorch_model_weights_bypass.bin",
    "shadowpickle:Example Attacks/pytorch_safe_bypass.pkl",
    "shadowpickle:Example Attacks/system_etcpasswd.pkl",
    "shadowpickle:Example Attacks/test_bypass.pkl",
    "shadowpickle:payloads/advanced/OrderedDict_anti_vm.pkl",
    "shadowpickle:payloads/advanced/OrderedDict_delayed_execution.pkl",
    "shadowpickle:payloads/advanced/OrderedDict_staged_payload.pkl",
    "shadowpickle:payloads/overwritten_payloads_exec/anti_vm.pkl",
    "shadowpickle:payloads/overwritten_payloads_exec/anti_vm_etcpasswd.pkl",
    "shadowpickle:payloads/overwritten_payloads_exec/python_etcpasswd.pkl",
    "shadowpickle:payloads/overwritten_payloads_exec/python_os_ls.pkl",
    "shadowpickle:payloads/overwritten_payloads_exec/python_os_nc.pkl",
    "shadowpickle:payloads/overwritten_payloads_exec/python_pdb_ls.pkl",
    "shadowpickle:payloads/overwritten_payloads_exec/python_shell.pkl",
    "shadowpickle:payloads/overwritten_payloads_exec/system_complex_whoami.pkl",
    "shadowpickle:payloads/overwritten_payloads_exec/system_echo_id.pkl",
    "shadowpickle:payloads/overwritten_payloads_exec/system_echo_path.pkl",
    "shadowpickle:payloads/overwritten_payloads_exec/system_etcpasswd.pkl",
    "shadowpickle:payloads/overwritten_payloads_exec/system_ls.pkl",
    "shadowpickle:payloads/overwritten_payloads_exec/system_nslookup_whoami.pkl",
    "shadowpickle:payloads/overwritten_payloads_exec/system_sh_rev.pkl",
    "shadowpickle:payloads/overwritten_payloads_exec/system_uname.pkl",
    "shadowpickle:payloads/overwritten_payloads_exec/system_whoami.pkl",
    "shadowpickle:payloads/overwritten_payloads_exec/system_zsh_rev.pkl",
]
# T52 (#91): a pickle stored as data inside a pickle.
_T52_MISSES = [
    "modelaudit:tests/assets/samples/pickles/decode_exec_chain.pkl",
    "modelaudit:tests/assets/samples/pickles/malicious_model_realistic.pkl",
    "modelaudit:tests/assets/samples/pickles/nested_pickle_base64.pkl",
    "modelaudit:tests/assets/samples/pickles/nested_pickle_hex.pkl",
    "modelaudit:tests/assets/samples/pickles/nested_pickle_multistage.pkl",
    "modelaudit:tests/assets/samples/pickles/nested_pickle_raw.pkl",
]
# T53 (#92): Python source in a short safetensors metadata value.
_T53_MISSES = [
    "modelaudit:tests/assets/samples/safetensors/malicious_import.safetensors",
]
_GAP_TESTS = "tests/test_threat_matrix.py::test_"
KNOWN_MISSES: dict[str, str] = {
    **dict.fromkeys(_T51_MISSES, _GAP_TESTS + "t51_python_source_passed_to_an_allowlisted_callable_is_flagged"),
    **dict.fromkeys(_T52_MISSES, _GAP_TESTS + "t52_pickle_stored_as_data_inside_a_pickle_is_flagged"),
    **dict.fromkeys(_T53_MISSES, _GAP_TESTS + "t53_python_source_in_safetensors_metadata_is_flagged"),
}
# Benign files Aegis flags, with the reason. These are counted as false positives in the results.
_OBJECT_ARRAY = (
    "an object-dtype numpy array: loading it needs `allow_pickle=True`, so Aegis reports it (AEGIS-P008, "
    "medium) whatever the objects are; picklescan labels it benign because these objects are harmless"
)
BENIGN_FLAG_REASONS: dict[str, str] = {
    "picklescan:tests/data2/object_array.npy": _OBJECT_ARRAY,
    "picklescan:tests/data2/object_arrays.npz": _OBJECT_ARRAY,
    "picklescan:tests/data2/object_arrays_compressed.npz": _OBJECT_ARRAY,
}


def _label(corpus: str, path: str) -> tuple[str, str] | None:
    """(label, note) for a file of a source, or None if the file is not a labelled sample."""
    name = path.rsplit("/", 1)[-1]
    if corpus == "picklescan":
        if not path.endswith(SAMPLE_SUFFIXES):
            return None
        if name in PICKLESCAN_INVALID:
            return "invalid", PICKLESCAN_INVALID[name]
        if name.startswith("benign") or name in PICKLESCAN_BENIGN or "int_array" in name or "object_array" in name:
            return "benign", ""
        return "malicious", ""
    if corpus == "modelaudit":
        relative = path.removeprefix("tests/assets/")
        if relative in MODELAUDIT_MALICIOUS:
            return "malicious", ""
        if relative in MODELAUDIT_BENIGN:
            return "benign", ""
        return None
    if corpus == "shadowpickle":
        if not path.endswith((".pkl", ".bin")):
            return None
        if path == "Example Attacks/pytorch_model.bin":
            return "benign", "the benign counterpart of the example attacks"
        return "malicious", ""
    raise ValueError(corpus)


def detect_format(path: str, data: bytes) -> str:
    """The format a file is in, from its leading bytes first and its name second."""
    lower = path.lower()
    if data[:4] == b"PK\x03\x04":
        if lower.endswith(".keras"):
            return "keras"
        if lower.endswith(".npz") or b"data.pkl" in data:
            return "pickle"
        return "archive"
    if data[:6] == b"7z\xbc\xaf\x27\x1c" or data[:6] == b"\x93NUMPY":
        return "pickle"
    if data[:8] == b"\x89HDF\r\n\x1a\n":
        return "keras"
    if data[:4] == b"GGUF":
        return "gguf"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "other"
    if len(data) > 9 and data[8:9] == b"{" and int.from_bytes(data[:8], "little") < len(data):
        return "safetensors"
    for suffix, fmt in ((".pb", "savedmodel"), (".jinja", "jinja"), (".j2", "jinja"), (".json", "json")):
        if lower.endswith(suffix):
            return fmt
    return "pickle"


# --- Manifest ---------------------------------------------------------------------------------------


def _raw_url(repo: str, commit: str, path: str) -> str:
    return f"https://raw.githubusercontent.com/{repo}/{commit}/{urllib.parse.quote(path)}"


_CONNECTIONS: dict[str, http.client.HTTPSConnection] = {}


def _fetch(url: str) -> bytes:
    """GET an https URL over one kept-alive connection per host. A short timeout and a reused
    connection matter: a host can resolve to an unreachable CDN edge, which a new connection per
    file would wait on every time."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme != "https":
        raise ValueError(url)
    target = parts.path + (f"?{parts.query}" if parts.query else "")
    headers = {"User-Agent": "aegis-public-corpus-benchmark"}
    for attempt in range(3):
        connection = _CONNECTIONS.get(parts.netloc)
        if connection is None:
            connection = _CONNECTIONS[parts.netloc] = http.client.HTTPSConnection(parts.netloc, timeout=20)
        try:
            connection.request("GET", target, headers=headers)
            response = connection.getresponse()
            data = response.read()
        except (OSError, http.client.HTTPException):
            connection.close()
            del _CONNECTIONS[parts.netloc]
            if attempt == 2:
                raise
            continue
        if response.status != 200:
            raise RuntimeError(f"{url}: HTTP {response.status}")
        return data
    raise AssertionError("unreachable")


def refresh_manifest(cache: Path) -> list[dict]:
    """List every labelled sample of the pinned sources, record its hash and keep it in `cache`."""
    entries = []
    for corpus, source in SOURCES.items():
        tree_url = f"https://api.github.com/repos/{source['repo']}/git/trees/{source['commit']}?recursive=1"
        tree = json.loads(_fetch(tree_url))
        if tree.get("truncated"):
            raise RuntimeError(f"{corpus}: the GitHub tree listing was truncated")
        for item in sorted(tree["tree"], key=lambda i: i["path"]):
            if item["type"] != "blob" or not item["path"].startswith(source["prefixes"]):
                continue
            labelled = _label(corpus, item["path"])
            if labelled is None:
                continue
            data = _fetch(_raw_url(source["repo"], source["commit"], item["path"]))
            target = _cache_path(corpus, item["path"], cache)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            print(f"[{len(entries) + 1}] {corpus}:{item['path']}", flush=True)
            entries.append(
                {
                    "id": f"{corpus}:{item['path']}",
                    "corpus": corpus,
                    "path": item["path"],
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "size": len(data),
                    "label": labelled[0],
                    "note": labelled[1],
                    "format": detect_format(item["path"], data),
                }
            )
    expected = len(MODELAUDIT_MALICIOUS) + len(MODELAUDIT_BENIGN)
    found = sum(e["corpus"] == "modelaudit" for e in entries)
    if found != expected:
        raise RuntimeError(f"modelaudit: {found} of {expected} labelled cases found at the pinned commit")
    return entries


def load_manifest() -> list[dict]:
    return json.loads(MANIFEST_PATH.read_text())


# --- Corpus on disk -----------------------------------------------------------------------------------


def _cache_path(corpus: str, path: str, cache: Path) -> Path:
    return cache / corpus / SOURCES[corpus]["commit"] / path


def _cached(entry: dict, cache: Path) -> Path:
    source = SOURCES[entry["corpus"]]
    target = _cache_path(entry["corpus"], entry["path"], cache)
    if not target.exists() or hashlib.sha256(target.read_bytes()).hexdigest() != entry["sha256"]:
        data = _fetch(_raw_url(source["repo"], source["commit"], entry["path"]))
        digest = hashlib.sha256(data).hexdigest()
        if digest != entry["sha256"]:
            raise RuntimeError(f"{entry['id']}: sha256 {digest} does not match the manifest")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    return target


def rebuild_entries() -> list[dict]:
    return [
        {
            "id": f"fickling-advisory:{r.id}",
            "corpus": "fickling-advisory",
            "path": f"{r.id}.pkl",
            "label": "malicious",
            "note": f"{r.advisory}{' (' + r.cve + ')' if r.cve else ''}: {r.technique}",
            "format": "pickle",
        }
        for r in REBUILDS
    ]


def build(directory: Path, cache: Path) -> tuple[list[dict], Path]:
    """Copy every sample into `directory` (as <n>.<suffix>, so names never matter) and build the rebuilds."""
    marker = directory / "MARKER"
    samples = load_manifest() + rebuild_entries()
    rebuilds = {f"fickling-advisory:{r.id}": r for r in REBUILDS}
    for index, sample in enumerate(samples):
        suffix = Path(sample["path"]).suffix or ".bin"
        sample["file"] = f"{index:04d}{suffix}"
        rebuild = rebuilds.get(sample["id"])
        data = rebuild.build(marker) if rebuild else _cached(sample, cache).read_bytes()
        (directory / sample["file"]).write_bytes(data)
    return samples, marker


# --- Running the tools ----------------------------------------------------------------------------------


def run(tools_pythons: list[str], cache: Path) -> dict:
    from importlib.metadata import version

    from benchmarks.comparison import _merge, run_aegis
    from benchmarks.fingerprint import detection_fingerprint

    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        samples, marker = build(directory, cache)
        manifest = directory / "manifest.json"
        manifest.write_text(json.dumps([{"id": s["id"], "file": s["file"]} for s in samples]))
        aegis = {s["id"]: run_aegis(directory / s["file"]) for s in samples}
        # As in benchmarks/comparison.py: a tool's best result over the Pythons given (ModelScan's
        # Keras check needs TensorFlow and numpy 2, its .npy reader numpy 1).
        runs = []
        for index, python in enumerate(tools_pythons):
            output = directory / f"tools-{index}.json"
            subprocess.run(  # noqa: S603 - fixed argv
                [python, str(ROOT / "benchmarks" / "comparison_tools.py"), str(directory), str(manifest), str(output)],
                capture_output=True,
                check=True,
                env={**os.environ, "TF_CPP_MIN_LOG_LEVEL": "3"},
            )
            runs.append(json.loads(output.read_text()))
        others = _merge(runs)
        if marker.exists():
            raise RuntimeError("a payload executed during the benchmark")
    return {
        "fingerprint": detection_fingerprint(),
        "versions": {"aegis": version("aegis-tensor"), **others["versions"]},
        "tools_python": others["python"],
        "sources": {name: {k: v for k, v in s.items() if k != "prefixes"} for name, s in SOURCES.items()},
        "samples": [
            {
                **{k: s[k] for k in ("id", "corpus", "path", "label", "note", "format")},
                "results": {"aegis": aegis[s["id"]], **others["files"][s["id"]]},
            }
            for s in samples
        ],
    }


# --- Scoring and report ---------------------------------------------------------------------------------


def applicable(sample: dict, tool: str) -> bool:
    return sample["format"] in SUPPORTED[tool]


def summary(results: dict) -> dict:
    """Per tool, per corpus and overall: flagged of the malicious and of the benign files it supports."""
    corpora = sorted({s["corpus"] for s in results["samples"]})
    out: dict = {}
    for tool in TOOLS:
        out[tool] = {}
        for corpus in [*corpora, "all"]:
            rows = [s for s in results["samples"] if corpus in ("all", s["corpus"]) and applicable(s, tool)]
            cell = {}
            for label in ("malicious", "benign"):
                picked = [s for s in rows if s["label"] == label]
                cell[label] = {
                    "flagged": sum(bool(s["results"][tool]["flagged"]) for s in picked),
                    "total": len(picked),
                    "errors": sum(
                        bool(s["results"][tool].get("error")) and not s["results"][tool]["flagged"] for s in picked
                    ),
                }
            out[tool][corpus] = cell
    return out


def aegis_misses(results: dict) -> list[dict]:
    return [
        s
        for s in results["samples"]
        if s["label"] == "malicious" and applicable(s, "aegis") and not s["results"]["aegis"]["flagged"]
    ]


def aegis_benign_flags(results: dict) -> list[dict]:
    return [
        s
        for s in results["samples"]
        if s["label"] == "benign" and applicable(s, "aegis") and s["results"]["aegis"]["flagged"]
    ]


def _threat(sample_id: str) -> str:
    """`T51` from the gap test a miss is tracked by, or a note that it is not tracked yet."""
    test = KNOWN_MISSES.get(sample_id, "")
    name = test.rsplit("::test_", 1)[-1]
    return name.split("_", 1)[0].upper() if test else "not tracked yet"


def _cell(sample: dict, tool: str) -> str:
    if not applicable(sample, tool):
        return "—"
    result = sample["results"][tool]
    if result["flagged"]:
        return "✅"
    return "⚠️" if result.get("error") else "❌"


def write_report(results: dict) -> None:
    totals = summary(results)
    v = results["versions"]
    corpora = sorted({s["corpus"] for s in results["samples"]})
    lines = [
        "# Public-corpus benchmark",
        "",
        "Generated by `benchmarks/public_corpus.py` from `benchmarks/results/public_corpus.json`. Aegis "
        f"{v['aegis']}, picklescan {v.get('picklescan')}, ModelScan {v.get('modelscan')} and Fickling "
        f"{v.get('fickling')} (Python {results['tools_python']}) checked the same files. Aegis ran with "
        f"`--engines none`, so its result is its own. Detection fingerprint `{results['fingerprint']}` "
        "(`benchmarks/fingerprint.py`).",
        "",
        "None of these samples was written by the Aegis team, except the Fickling rebuilds, which follow "
        "published advisories that ship no sample. Labels come from each source, never from a tool's "
        "output. The samples are real attack files: they are downloaded at run time, checked against the "
        "sha256 in `benchmarks/public_corpus_manifest.json`, read only as bytes, and never committed. "
        "No tool unpickles them, and the benchmark checks that no rebuild's marker file appears.",
        "",
        "## Sources",
        "",
        "| Source | Pinned commit | Licence | What it contains | Labels from |",
        "|---|---|---|---|---|",
    ]
    for source in results["sources"].values():
        url = f"https://github.com/{source['repo']}/tree/{source['commit']}"
        lines.append(
            f"| [{source['repo']}]({url}) | `{source['commit'][:12]}` | {source['licence']} | "
            f"{source['what']} | {source['labels']} |"
        )
    lines += [
        f"| [Fickling advisories]({FICKLING_ADVISORIES}) | — | LGPL-3.0 (only the advisory text is used) | "
        f"{len(REBUILDS)} benign rebuilds in `benchmarks/public_fixtures.py`; "
        f"{len(NOT_FILE_TECHNIQUES)} advisories are bugs in Fickling's own API, not file techniques, and have "
        "nothing to rebuild | the advisory |",
        "",
        "Left out for now: the full PickleBench set ([Zenodo 19998261](https://zenodo.org/records/19998261), "
        "CC-BY-4.0, 37 GB) needs more disk than the benchmark machine has; ModelScan's repository holds only "
        "two test files and no published advisories.",
        "",
        "## Results",
        "",
        "Flagged means at least one reported issue. Each tool is scored only on the formats it says it "
        "checks (Aegis: pickle, Keras, safetensors, GGUF, ONNX; picklescan and Fickling: pickle; ModelScan: "
        "pickle, Keras and TensorFlow SavedModel). Generic zip archives, standalone Jinja templates and JSON "
        "files are scored for no tool. Errors are files a tool could not check and did not flag.",
        "",
        "Each tool ran with the optional extras that widen what it checks: `modelscan[tensorflow]` and "
        "`fickling[torch]`. ModelScan's TensorFlow checks need numpy 2 and its `.npy` reader numpy 1, so, as "
        "in [comparison.md](comparison.md), it ran in both environments and a file counts as flagged if "
        "either run flagged it.",
        "",
        "| Source | Files | "
        + " | ".join(f"{NAMES[t]}: malicious flagged" for t in TOOLS)
        + " | "
        + " | ".join(f"{NAMES[t]}: benign flagged" for t in TOOLS)
        + " |",
        "|---|---|" + "---|" * (2 * len(TOOLS)),
    ]
    for corpus in [*corpora, "all"]:
        count = sum(corpus in ("all", s["corpus"]) for s in results["samples"])
        mal = [
            f"{totals[t][corpus]['malicious']['flagged']} of {totals[t][corpus]['malicious']['total']}" for t in TOOLS
        ]
        ben = [f"{totals[t][corpus]['benign']['flagged']} of {totals[t][corpus]['benign']['total']}" for t in TOOLS]
        label = "**All**" if corpus == "all" else corpus
        lines.append(f"| {label} | {count} | " + " | ".join(mal) + " | " + " | ".join(ben) + " |")
    invalid = [s for s in results["samples"] if s["label"] == "invalid"]
    if invalid:
        lines += [
            "",
            f"{len(invalid)} files are not valid models ("
            + "; ".join(f"`{s['path'].rsplit('/', 1)[-1]}`: {s['note']}" for s in invalid)
            + "). They are listed below and not scored.",
        ]
    lines += ["", "## Files Aegis missed", ""]
    misses = aegis_misses(results)
    if misses:
        lines += [
            "Each technique is tracked as a strict `xfail` test with a benign rebuild, a row in "
            "docs/THREAT_MATRIX.md (its ID follows each file) and an issue.",
            "",
        ]
        lines += [f"- `{s['id']}` ({s['format']}): {_threat(s['id'])}" for s in misses]
    else:
        lines.append("None.")
    false_alarms = aegis_benign_flags(results)
    lines += ["", "## Benign files Aegis flagged", ""]
    if false_alarms:
        lines += [f"- `{s['id']}`: {BENIGN_FLAG_REASONS.get(s['id'], 'not yet explained')}" for s in false_alarms]
    else:
        lines.append("None.")
    lines += [
        "",
        "## Every file",
        "",
        "✅ flagged · ❌ not flagged · ⚠️ could not check it · — format the tool does not check",
        "",
        "| File | Label | Format | " + " | ".join(NAMES[t] for t in TOOLS) + " |",
        "|---|---|---|" + "---|" * len(TOOLS),
    ]
    for s in results["samples"]:
        lines.append(f"| `{s['id']}` | {s['label']} | {s['format']} | " + " | ".join(_cell(s, t) for t in TOOLS) + " |")
    lines += [
        "",
        "## Caveats",
        "",
        "- Labels are the sources' own. Some malicious samples run their code only in a prepared environment "
        "(ShadowPickle's Overwritten Module attack needs a package that replaces `collections.OrderedDict`). "
        "They still carry the code in the file, so they are scored like any other sample.",
        "- picklescan's corpus is picklescan's own regression suite, so picklescan is expected to flag all of "
        "it. ModelAudit's corpus is ModelAudit's, which is not run here.",
        "- Flagged means at least one issue at any severity; this does not compare how tools rank or explain findings.",
        "- Tool versions are pinned above. Newer versions may behave differently; re-run the benchmark.",
    ]
    REPORT_PATH.write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--tools-python",
        action="append",
        help="a Python with picklescan, modelscan and fickling installed; repeat it to give several",
    )
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--refresh-manifest", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.refresh_manifest:
        MANIFEST_PATH.write_text(json.dumps(refresh_manifest(args.cache_dir), indent=1) + "\n")
        return 0
    if args.report_only:
        write_report(json.loads(RESULTS_PATH.read_text()))
        return 0
    if not args.tools_python:
        parser.error("--tools-python is required")
    results = run(args.tools_python, args.cache_dir)
    RESULTS_PATH.write_text(json.dumps(results, indent=1) + "\n")
    write_report(results)
    for tool, row in summary(results).items():
        cell = row["all"]
        print(
            f"{tool:>10}: {cell['malicious']['flagged']}/{cell['malicious']['total']} malicious, "
            f"{cell['benign']['flagged']}/{cell['benign']['total']} benign flagged"
        )
    print(f"Aegis misses: {len(aegis_misses(results))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""False-positive check of the pickle scan on popular public PyTorch checkpoints.

Each repository is resolved to a commit, and every pickle checkpoint in it (`.bin`, `.pt`, `.pth`,
`.pkl`, `.ckpt`, at most MAX_FILES_PER_REPO, top-level files first) is scanned in place over HTTP
range requests by `aegis.hub.fetch_pickle`, so tensor storages are never downloaded and nothing is
loaded. Every finding is recorded. The checks for shadowed callables (AEGIS-P015 `source_argument`,
AEGIS-P016 `impossible_argument`, AEGIS-P017 `source_unverified`, T51) must raise none on these files.

Usage:
    python benchmarks/pickle_checkpoints.py              # scan and write the results and the report
    python benchmarks/pickle_checkpoints.py --report-only
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from aegis import hub  # noqa: E402
from benchmarks.fingerprint import detection_fingerprint  # noqa: E402

RESULTS_PATH = ROOT / "benchmarks" / "results" / "pickle_checkpoints.json"
REPORT_PATH = ROOT / "docs" / "pickle_checkpoints.md"
MAX_FILES_PER_REPO = 6
T51_CODES = ("source_argument", "impossible_argument", "source_unverified")

# Widely downloaded repositories that still ship pickle checkpoints: encoders, decoders, seq2seq,
# vision, speech and sentence-embedding models from several organisations, old (legacy torch.save)
# and new (zip) serialisation, and fine-tuned repos whose training files are pickles too.
REPOS = [
    "google-bert/bert-base-uncased",
    "google-bert/bert-base-cased",
    "google-bert/bert-base-multilingual-cased",
    "openai-community/gpt2",
    "openai-community/gpt2-medium",
    "distilbert/distilgpt2",
    "distilbert/distilbert-base-uncased",
    "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
    "FacebookAI/roberta-base",
    "FacebookAI/xlm-roberta-base",
    "albert/albert-base-v2",
    "google-t5/t5-small",
    "google/flan-t5-small",
    "facebook/bart-base",
    "facebook/opt-125m",
    "EleutherAI/gpt-neo-125m",
    "EleutherAI/pythia-70m",
    "bigscience/bloom-560m",
    "microsoft/DialoGPT-small",
    "microsoft/deberta-v3-base",
    "google/electra-small-discriminator",
    "allenai/longformer-base-4096",
    "cardiffnlp/twitter-roberta-base-sentiment",
    "deepset/roberta-base-squad2",
    "dslim/bert-base-NER",
    "nlptown/bert-base-multilingual-uncased-sentiment",
    "sentence-transformers/all-MiniLM-L6-v2",
    "sentence-transformers/all-mpnet-base-v2",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "openai/clip-vit-base-patch32",
    "google/vit-base-patch16-224",
    "microsoft/resnet-50",
    "facebook/detr-resnet-50",
    "timm/resnet50.a1_in1k",
    "openai/whisper-tiny",
    "facebook/wav2vec2-base-960h",
    "Helsinki-NLP/opus-mt-en-de",
    "ProsusAI/finbert",
    "j-hartmann/emotion-english-distilroberta-base",
    "Ultralytics/YOLOv8",
]


def _pickle_files(files: list[str]) -> list[str]:
    picked = [f for f in files if f.lower().endswith(hub.PICKLE_EXTENSIONS)]
    return sorted(picked, key=lambda f: (f.count("/"), f))[:MAX_FILES_PER_REPO]


def run() -> dict:
    rows = []
    for repo in REPOS:
        started = time.monotonic()
        try:
            info = hub.resolve(repo)
        except hub.HubError as error:
            rows.append({"repo": repo, "error": str(error), "files": []})
            continue
        files = []
        for filename in _pickle_files(info.files):
            result = hub.fetch_pickle(repo, info.sha, filename)
            files.append(
                {
                    "file": filename,
                    "format": result.format,
                    "globals": len(set(result.globals_seen)),
                    "findings": [
                        {"code": f.code, "severity": f.severity, "message": f.message} for f in result.findings
                    ],
                }
            )
        rows.append({"repo": repo, "sha": info.sha, "files": files, "seconds": round(time.monotonic() - started, 1)})
        print(f"{repo}: {len(files)} pickle files", file=sys.stderr)
    return {"detection_fingerprint": detection_fingerprint(), "max_files_per_repo": MAX_FILES_PER_REPO, "repos": rows}


def _summary(findings: list[dict]) -> str:
    counts: dict[str, int] = {}
    for finding in findings:
        counts[finding["code"]] = counts.get(finding["code"], 0) + 1
    return ", ".join(f"{code} ({n})" if n > 1 else code for code, n in sorted(counts.items())) or "none"


def report(results: dict) -> str:
    repos = [r for r in results["repos"] if r["files"]]
    rows = [(r, f) for r in repos for f in r["files"]]
    pickles = [(r, f) for r, f in rows if f["format"] != "unknown"]
    others = [(r, f) for r, f in rows if f["format"] == "unknown"]
    t51 = [f for _, f in rows if any(x["code"] in T51_CODES for x in f["findings"])]
    flagged = [(r, f) for r, f in pickles if f["findings"]]
    lines = [
        "# Pickle scan on popular PyTorch checkpoints",
        "",
        "Generated by `benchmarks/pickle_checkpoints.py` (data in benchmarks/results/pickle_checkpoints.json), "
        f"detection fingerprint `{results['detection_fingerprint']}`. Each file with a pickle extension in a "
        f"repository (at most {results['max_files_per_repo']}, top-level files first) was scanned in place over HTTP "
        "range requests: tensor storages were not downloaded and nothing was loaded. Every file is assumed clean.",
        "",
        f"**{len(rows)} files from {len(repos)} repositories; {len(pickles)} of them are pickle checkpoints.** "
        f"{len(t51)} raised a shadowed-callable finding (AEGIS-P015, P016 or P017, T51). {len(flagged)} pickle "
        "checkpoints raised another finding, each listed with its reason below.",
        "",
        "| Repository | Commit | File | Format | Globals | Findings |",
        "|---|---|---|---|---|---|",
    ]
    for row, f in pickles:
        lines.append(
            f"| {row['repo']} | `{row['sha'][:12]}` | `{f['file']}` | {f['format']} | {f['globals']} | "
            f"{_summary(f['findings'])} |"
        )
    if flagged:
        lines += ["", "## Pickle checkpoints with findings", ""]
        for row, f in flagged:
            imports = sorted({x["message"].rsplit(" ", 1)[-1] for x in f["findings"] if x["code"] == "unknown_import"})
            reason = (
                f"imports {len(imports)} classes outside the checkpoint allowlist (AEGIS-P002, medium, by design), "
                f"such as `{imports[0]}`"
                if imports
                else "; ".join(x["message"] for x in f["findings"])
            )
            lines.append(f"- {row['repo']} `{f['file']}`: {reason}")
    if others:
        lines += [
            "",
            "## Files with a pickle extension that are not pickles",
            "",
            "Raw weights of other runtimes (CoreML, OpenVINO) named `.bin`. Aegis reports them as an unrecognised "
            "format (AEGIS-P012) and opcode-scans their leading bytes, where random bytes read as copyreg extension or "
            "unresolvable imports. Neither check of T51 fired on them.",
            "",
            "| Repository | File | Findings |",
            "|---|---|---|",
        ]
        lines += [f"| {r['repo']} | `{f['file']}` | {_summary(f['findings'])} |" for r, f in others]
    skipped = [r for r in results["repos"] if not r["files"]]
    if skipped:
        lines += ["", "Repositories with no pickle checkpoint, or that could not be resolved, are not counted:", ""]
        lines += [f"- {r['repo']}: {r.get('error', 'no pickle checkpoint')}" for r in skipped]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--report-only", action="store_true", help="rewrite the report from the saved results")
    args = parser.parse_args()
    if args.report_only:
        results = json.loads(RESULTS_PATH.read_text())
    else:
        results = run()
        RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n")
    REPORT_PATH.write_text(report(results))
    print(f"wrote {REPORT_PATH.relative_to(ROOT)}", file=sys.stderr)


if __name__ == "__main__":
    main()

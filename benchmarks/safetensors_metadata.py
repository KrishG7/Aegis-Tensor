"""False-positive check of the metadata source check (T53) on real safetensors metadata.

Each repository is resolved to a commit, and its safetensors files (at most MAX_FILES_PER_REPO, top-level
files first) have their header read over HTTP range requests by `aegis.hub.fetch_safetensors_header`, so
no tensor bytes are downloaded and nothing is loaded. Every finding is recorded. The metadata source check
(AEGIS-H009 `metadata_source`, AEGIS-H010 `metadata_source_unverified`) must raise none on these files.

The repositories cover the tools that write metadata: transformers and its format tags, diffusers
components and single-file Stable Diffusion checkpoints, kohya-ss LoRA training metadata, Stability AI's
model spec, MLX, GPTQ, AWQ, bitsandbytes and FP8 quantizers, mergekit merges and sentence-transformers.

Usage:
    python benchmarks/safetensors_metadata.py              # read the headers, write the results and report
    python benchmarks/safetensors_metadata.py --report-only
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
from benchmarks.fingerprint import scan_fingerprint  # noqa: E402

RESULTS_PATH = ROOT / "benchmarks" / "results" / "safetensors_metadata.json"
REPORT_PATH = ROOT / "docs" / "safetensors_metadata.md"
MAX_FILES_PER_REPO = 6
T53_CHANNELS = ("metadata_source", "metadata_source_unverified")

# Widely used repositories, grouped by the tool that wrote their metadata. Gated repositories are left
# out: their headers cannot be read without a token.
REPOS: dict[str, list[str]] = {
    "transformers language models": [
        "openai-community/gpt2",
        "Qwen/Qwen2.5-0.5B-Instruct",
        "Qwen/Qwen2.5-7B-Instruct",
        "Qwen/Qwen3-0.6B",
        "microsoft/phi-2",
        "microsoft/Phi-3-mini-4k-instruct",
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "HuggingFaceTB/SmolLM2-135M-Instruct",
        "EleutherAI/pythia-160m",
        "tiiuae/falcon-7b",
        "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        "allenai/OLMo-2-0425-1B",
        "mistralai/Mistral-7B-v0.1",
    ],
    "transformers encoders, vision and speech": [
        "google-bert/bert-base-uncased",
        "FacebookAI/roberta-base",
        "distilbert/distilbert-base-uncased",
        "microsoft/deberta-v3-base",
        "google-t5/t5-small",
        "facebook/bart-base",
        "openai/clip-vit-base-patch32",
        "google/vit-base-patch16-224",
        "openai/whisper-tiny",
        "facebook/wav2vec2-base-960h",
    ],
    "sentence-transformers": [
        "sentence-transformers/all-MiniLM-L6-v2",
        "sentence-transformers/all-mpnet-base-v2",
        "BAAI/bge-small-en-v1.5",
        "intfloat/e5-base-v2",
    ],
    "diffusers and single-file Stable Diffusion": [
        "stable-diffusion-v1-5/stable-diffusion-v1-5",
        "stabilityai/stable-diffusion-xl-base-1.0",
        "stabilityai/stable-diffusion-xl-refiner-1.0",
        "stabilityai/sdxl-turbo",
        "stabilityai/sd-vae-ft-mse",
        "madebyollin/sdxl-vae-fp16-fix",
        "cagliostrolab/animagine-xl-3.1",
        "SG161222/RealVisXL_V4.0",
        "Lykon/dreamshaper-8",
        "diffusers/controlnet-canny-sdxl-1.0",
        "xinsir/controlnet-union-sdxl-1.0",
        "h94/IP-Adapter",
    ],
    "LoRAs (kohya-ss, model spec, diffusers)": [
        "latent-consistency/lcm-lora-sdxl",
        "ByteDance/SDXL-Lightning",
        "nerijs/pixel-art-xl",
        "goofyai/3d_render_style_xl",
        "CiroN2022/toy-face",
        "ostris/ikea-instructions-lora-sdxl",
        "TheLastBen/Papercut_SDXL",
        "alvdansen/littletinies",
        "artificialguybr/LogoRedmond-LogoLoraForSDXL-V2",
        "XLabs-AI/flux-RealismLora",
        "Shakker-Labs/FLUX.1-dev-LoRA-add-details",
        "multimodalart/flux-tarot-v1",
    ],
    "MLX": [
        "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
        "mlx-community/Llama-3.2-1B-Instruct-4bit",
        "mlx-community/Mistral-7B-Instruct-v0.3-4bit",
        "mlx-community/whisper-tiny",
    ],
    "quantized (GPTQ, AWQ, bitsandbytes, FP8)": [
        "TheBloke/Mistral-7B-Instruct-v0.2-GPTQ",
        "TheBloke/Llama-2-7B-Chat-AWQ",
        "Qwen/Qwen2.5-7B-Instruct-AWQ",
        "Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4",
        "unsloth/Llama-3.2-1B-Instruct-bnb-4bit",
        "hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4",
        "neuralmagic/Meta-Llama-3.1-8B-Instruct-FP8",
    ],
    "mergekit merges": [
        "mlabonne/NeuralHermes-2.5-Mistral-7B",
        "mlabonne/AlphaMonarch-7B",
        "mlabonne/Marcoro14-7B-slerp",
        "mlabonne/Daredevil-8B",
    ],
}


def _safetensors_files(files: list[str]) -> list[str]:
    picked = [f for f in files if f.lower().endswith(".safetensors")]
    return sorted(picked, key=lambda f: (f.count("/"), f))[:MAX_FILES_PER_REPO]


def run() -> dict:
    rows = []
    for group, repos in REPOS.items():
        for repo in repos:
            started = time.monotonic()
            try:
                info = hub.resolve(repo)
            except hub.HubError as error:
                rows.append({"group": group, "repo": repo, "error": str(error), "files": []})
                continue
            files = []
            for filename in _safetensors_files(info.files):
                result = hub.fetch_safetensors_header(repo, info.sha, filename)
                files.append(
                    {
                        "file": filename,
                        "header_bytes": result.header_bytes,
                        "metadata_values": result.metadata_values,
                        "findings": [
                            {"channel": f.channel, "where": f.where, "message": f.message} for f in result.findings
                        ],
                    }
                )
            rows.append(
                {
                    "group": group,
                    "repo": repo,
                    "sha": info.sha,
                    "files": files,
                    "seconds": round(time.monotonic() - started, 1),
                }
            )
            print(f"{repo}: {len(files)} safetensors files", file=sys.stderr)
    return {"scan_fingerprint": scan_fingerprint(), "max_files_per_repo": MAX_FILES_PER_REPO, "repos": rows}


def _summary(findings: list[dict]) -> str:
    counts: dict[str, int] = {}
    for finding in findings:
        counts[finding["channel"]] = counts.get(finding["channel"], 0) + 1
    return ", ".join(f"{code} ({n})" if n > 1 else code for code, n in sorted(counts.items())) or "none"


def report(results: dict) -> str:
    repos = [r for r in results["repos"] if r["files"]]
    rows = [(r, f) for r in repos for f in r["files"]]
    read = [(r, f) for r, f in rows if not any(x["channel"] == "header_unreadable" for x in f["findings"])]
    with_metadata = [(r, f) for r, f in read if f["metadata_values"]]
    values = sum(f["metadata_values"] for _, f in read)
    t53 = [(r, f) for r, f in rows if any(x["channel"] in T53_CHANNELS for x in f["findings"])]
    other = [(r, f) for r, f in rows if f["findings"] and (r, f) not in t53]
    lines = [
        "# Metadata source check on real safetensors metadata",
        "",
        "Generated by `benchmarks/safetensors_metadata.py` (data in benchmarks/results/safetensors_metadata.json), "
        f"scan fingerprint `{results['scan_fingerprint']}`. The safetensors files of each repository (at most "
        f"{results['max_files_per_repo']}, top-level files first) had only their header read over HTTP range "
        "requests: no tensor bytes were downloaded and nothing was loaded. Every file is assumed clean.",
        "",
        f"**{len(rows)} files from {len(repos)} repositories; {len(with_metadata)} of them carry `__metadata__`, "
        f"{values:,} values in all.** {len(t53)} raised a metadata source finding (AEGIS-H009 or AEGIS-H010, T53). "
        f"{len(other)} raised another finding, each listed with its reason below.",
        "",
        "| Group | Repository | Commit | File | Metadata values | Findings |",
        "|---|---|---|---|---|---|",
    ]
    for row, f in rows:
        lines.append(
            f"| {row['group']} | {row['repo']} | `{row['sha'][:12]}` | `{f['file']}` | {f['metadata_values']} | "
            f"{_summary(f['findings'])} |"
        )
    if t53:
        lines += ["", "## Files with a metadata source finding", ""]
        for r, f in t53:
            messages = [x["message"] for x in f["findings"] if x["channel"] in T53_CHANNELS]
            lines.append(f"- {r['repo']} `{f['file']}`: " + "; ".join(messages))
    if other:
        lines += [
            "",
            "## Files with another finding",
            "",
            "These come from the older header rules, not from the metadata source check: a value over the 1 KiB "
            "metadata limit (T05, AEGIS-H001), such as an embedded preview image in `modelspec.thumbnail` or "
            "kohya-ss tag counts in `ss_tag_frequency`, and unexplained padding in the JSON header (T06). "
            "`aegis disarm --strip-metadata` removes those values and keeps every other key.",
            "",
        ]
        lines += [
            f"- {r['repo']} `{f['file']}`: " + "; ".join(f"`{x['where']}`: {x['message']}" for x in f["findings"])
            for r, f in other
        ]
    skipped = [r for r in results["repos"] if not r["files"]]
    if skipped:
        lines += ["", "Repositories with no safetensors file, or that could not be resolved, are not counted:", ""]
        lines += [f"- {r['repo']}: {r.get('error', 'no safetensors file')}" for r in skipped]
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

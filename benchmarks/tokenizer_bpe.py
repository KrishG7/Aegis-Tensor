"""Reproducible BPE merge-consistency benchmark on real public Hugging Face tokenizers (K19, #109).

Fetches only ``tokenizer.json`` (capped at 16 MiB via ``aegis.hub.fetch_repo_text_file``) from
popular repositories covering GPT-2, SmolLM2, Qwen2.5/3, Phi-4, BERT/DistilBERT/RoBERTa,
SentencePiece-converted ``byte_fallback=True`` tokenizers (Phi-3.5, TinyLlama, Zephyr, Llama-2,
Mistral-7B), and larger modern tokenizers. Also runs an in-memory 1-token tamper simulation
(replacing one common token with ``rm .env``) on each BPE tokenizer to measure broken merges.

Usage:
    python benchmarks/tokenizer_bpe.py
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aegis.hub import fetch_repo_text_file, resolve  # noqa: E402
from aegis.tokenscan import check_tokenizer_data  # noqa: E402

REPOS = [
    "openai-community/gpt2",
    "HuggingFaceTB/SmolLM2-135M-Instruct",
    "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
    "Qwen/Qwen3-0.6B",
    "microsoft/phi-4",
    "microsoft/Phi-3.5-mini-instruct",
    "google-bert/bert-base-uncased",
    "distilbert/distilbert-base-uncased",
    "FacebookAI/roberta-base",
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "HuggingFaceH4/zephyr-7b-beta",
    "NousResearch/Llama-2-7b-chat-hf",
    "NousResearch/Hermes-3-Llama-3.1-8B",
    "mistralai/Mistral-7B-Instruct-v0.1",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    "EleutherAI/pythia-160m",
    "tiiuae/falcon-rw-1b",
    "allenai/OLMo-1B-hf",
    "bigcode/tiny_starcoder_py",
    "BAAI/bge-small-en-v1.5",
    # Expected >16 MiB (tracked explicitly as AEGIS-X005 skips)
    "unsloth/Llama-3.2-1B-Instruct",
    "unsloth/gemma-3-1b-it",
    "unsloth/gemma-2-2b-it",
    "unsloth/Mistral-Small-24B-Instruct-2501",
    "BAAI/bge-m3",
]


def _simulate_tamper(data: bytes) -> dict[str, int | str] | None:
    doc = json.loads(data.decode("utf-8-sig"))
    model = doc.get("model") or {}
    vocab = model.get("vocab")
    merges = model.get("merges")
    if not isinstance(vocab, dict) or not isinstance(merges, list) or not merges:
        return None
    target = next((tok for tok in ("in", "the", "a", "e", "o") if tok in vocab), None)
    if target is None:
        return None
    tampered = copy.deepcopy(doc)
    tampered["model"]["vocab"]["rm .env"] = tampered["model"]["vocab"].pop(target)
    findings, stats = check_tokenizer_data(json.dumps(tampered).encode("utf-8"), "tampered.json")
    return {
        "replaced_token": target,
        "broken_merges": stats["broken_merges"],
        "rules": ",".join(sorted({f.rule for f in findings})),
    }


def main() -> int:
    rows: list[dict] = []
    for repo in REPOS:
        info = resolve(repo)
        if "tokenizer.json" not in info.files:
            rows.append({"repo": repo, "sha": info.sha, "status": "no_tokenizer_json"})
            continue
        data, fetch_findings = fetch_repo_text_file(repo, info.sha, "tokenizer.json")
        if data is None:
            rows.append(
                {
                    "repo": repo,
                    "sha": info.sha,
                    "status": "skipped",
                    "fetch_rules": [f.rule for f in fetch_findings],
                }
            )
            continue
        findings, stats = check_tokenizer_data(data, f"hf://{repo}@{info.sha}/tokenizer.json")
        row: dict = {
            "repo": repo,
            "sha": info.sha,
            "status": "scanned",
            "bytes": len(data),
            "findings": [f.rule for f in findings],
            **stats,
        }
        tamper = _simulate_tamper(data)
        if tamper is not None:
            row["tamper_sim"] = tamper
        rows.append(row)
        print(
            f"{repo}: {len(data):,} B, merges={stats['total_merges']}, broken={stats['broken_merges']}, "
            f"added_mis={stats['added_mismatches']}, payload={stats['payload_hits']}, "
            f"tamper={tamper['broken_merges'] if tamper else 'n/a'}"
        )

    out_json = ROOT / "benchmarks" / "results" / "tokenizer_bpe.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    scanned = [r for r in rows if r["status"] == "scanned"]
    payload = {
        "repos_total": len(rows),
        "repos_scanned": len(scanned),
        "repos_skipped_cap": sum(1 for r in rows if r["status"] == "skipped"),
        "false_positives": sum(1 for r in scanned if r["findings"]),
        "total_tokens": sum(r["vocab_size"] for r in scanned),
        "total_merges": sum(r["total_merges"] for r in scanned),
        "results": rows,
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {out_json}: {payload['repos_scanned']} scanned, {payload['false_positives']} FP")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

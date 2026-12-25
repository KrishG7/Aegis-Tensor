# Tokenizer BPE Merge-Consistency Benchmark (K19)

Reproduced by running `python benchmarks/tokenizer_bpe.py`. Raw results are committed in
[benchmarks/results/tokenizer_bpe.json](../benchmarks/results/tokenizer_bpe.json).

## Summary

- **Repos checked:** 27 popular Hugging Face repositories
- **Scanned (`tokenizer.json` ≤ 16 MiB):** 22 (19 BPE including 5 SentencePiece-converted `byte_fallback=True` models, plus 3 WordPiece)
- **Skipped by K16 remote text cap (`AEGIS-X005`):** 5 (`unsloth/Llama-3.2-1B-Instruct`, `unsloth/gemma-3-1b-it`, `unsloth/gemma-2-2b-it`, `unsloth/Mistral-Small-24B-Instruct-2501`, `BAAI/bge-m3`)
- **Total vocabulary tokens inspected:** 1,485,259
- **Total BPE merges inspected:** 1,684,111
- **False positives on clean tokenizers:** **0** (`AEGIS-V001`: 0, `AEGIS-V002`: 0, `AEGIS-V003`: 0)
- **Simulated 1-token tamper (`rm .env`):** detected on **19 / 19** BPE tokenizers (252 to 789 broken merges, `AEGIS-V001` + `AEGIS-V003`)

## Why ID Ordering Is Not Enforced

A preliminary probe checked strict merge-ID ordering (`vocab[left + right] > max(vocab[left], vocab[right])`) across the same 22 repositories. It produced false positives on 7 of 22 clean tokenizers because SentencePiece-converted models, tiktoken-converted Llama-3.1, and RoBERTa assign token IDs differently from merge order:

- `microsoft/Phi-3.5-mini-instruct`, `TinyLlama/TinyLlama-1.1B-Chat-v1.0`, `NousResearch/Llama-2-7b-chat-hf`: 32,814 violations each
- `mistralai/Mistral-7B-Instruct-v0.1`, `HuggingFaceH4/zephyr-7b-beta`: 31,279 violations each
- `NousResearch/Hermes-3-Llama-3.1-8B`: 49,630 violations
- `FacebookAI/roberta-base`: 12,726 violations

Membership consistency (`left`, `right`, and `left + right` all present in `model.vocab`) had **0 violations** on every clean tokenizer while still breaking 252 to 789 merges on a single-token tamper.

## Per-Repository Results

| Repository | Format | `byte_fallback` | Bytes | Merges | Clean findings | Tamper broken merges |
|---|---|---|---:|---:|---|---:|
| `openai-community/gpt2` | str | null | 1,355,256 | 50,000 | 0 | 349 |
| `HuggingFaceTB/SmolLM2-135M-Instruct` | str | false | 2,104,556 | 48,900 | 0 | 344 |
| `HuggingFaceTB/SmolLM2-1.7B-Instruct` | str | false | 2,104,556 | 48,900 | 0 | 344 |
| `Qwen/Qwen2.5-0.5B-Instruct` | str | false | 7,031,645 | 151,387 | 0 | 471 |
| `Qwen/Qwen2.5-7B-Instruct` | str | false | 7,031,645 | 151,387 | 0 | 471 |
| `Qwen/Qwen3-0.6B` | list | false | 11,422,654 | 151,387 | 0 | 471 |
| `microsoft/phi-4` | str | false | 4,253,055 | 100,000 | 0 | 466 |
| `microsoft/Phi-3.5-mini-instruct` | str | true | 1,844,408 | 61,249 | 0 | 309 |
| `google-bert/bert-base-uncased` | WordPiece | null | 466,062 | 0 | 0 | n/a |
| `distilbert/distilbert-base-uncased` | WordPiece | null | 466,062 | 0 | 0 | n/a |
| `FacebookAI/roberta-base` | str | null | 1,355,863 | 50,000 | 0 | 349 |
| `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | str | true | 1,842,767 | 61,249 | 0 | 309 |
| `HuggingFaceH4/zephyr-7b-beta` | str | true | 1,795,303 | 58,980 | 0 | 293 |
| `NousResearch/Llama-2-7b-chat-hf` | str | true | 1,842,764 | 61,249 | 0 | 309 |
| `NousResearch/Hermes-3-Llama-3.1-8B` | str | false | 9,085,140 | 280,147 | 0 | 789 |
| `mistralai/Mistral-7B-Instruct-v0.1` | str | true | 1,795,188 | 58,980 | 0 | 293 |
| `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` | str | false | 7,031,660 | 151,387 | 0 | 471 |
| `EleutherAI/pythia-160m` | str | null | 2,113,710 | 50,009 | 0 | 371 |
| `tiiuae/falcon-rw-1b` | str | false | 2,107,653 | 50,000 | 0 | 349 |
| `allenai/OLMo-1B-hf` | str | false | 2,115,885 | 50,009 | 0 | 371 |
| `bigcode/tiny_starcoder_py` | str | null | 2,057,395 | 48,891 | 0 | 252 |
| `BAAI/bge-small-en-v1.5` | WordPiece | null | 711,396 | 0 | 0 | n/a |

## Known Limits

- A consistent rewrite of both `model.vocab` and `model.merges` evades `AEGIS-V001` (`T74`/`C58`).
- Over `hf://`, tokenizers larger than K16's 16 MiB `MAX_REPO_TEXT_BYTES` limit are reported as `AEGIS-X005` instead of being inspected.
- GGUF tokens and merges are deferred to a follow-up issue so `aegis/modelformats.py` and `src/lib.rs` remain untouched.

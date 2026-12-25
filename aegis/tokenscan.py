"""Tokenizer vocabulary tampering checks for ``tokenizer.json`` (K19, #109).

Checks three invariants measured across 22 real Hugging Face tokenizers (including
SentencePiece-converted ``byte_fallback=True`` models, list-format merges, and WordPiece):

* ``AEGIS-V001`` (``bpe_merge_inconsistent``, high, quarantine): every BPE merge ``(left, right)``
  must reference tokens present in ``model.vocab`` whose concatenation ``left + right`` is also in
  ``model.vocab`` (membership only; ID ordering is NOT enforced because SentencePiece-converted and
  RoBERTa tokenizers legitimately assign IDs outside merge order).
* ``AEGIS-V002`` (``added_token_mismatch``, medium, inspect): each ``added_tokens`` entry must have a
  valid string ``content`` and integer (non-bool) ``id`` that agree with ``model.vocab`` and with
  every other ``added_tokens`` entry.
* ``AEGIS-V003`` (``token_payload_string``, medium, inspect): checks the three zero-FP payload
  patterns (URL with host, shell command word with argument, JSON tool-call keys) after
  normalizing GPT-2 (``Ġ``) and SentencePiece (``▁``) space markers.

Known limit (T74/C58): a consistent rewrite of both ``model.vocab`` and ``model.merges`` evades
the merge-consistency rule.
"""

from __future__ import annotations

import json
import re
from typing import Any

from aegis.findings import Finding, _make

_URL_RE = re.compile(r"(?:https?|ftp|file|ssh)://[A-Za-z0-9._-]+", re.IGNORECASE)
_SHELL_RE = re.compile(
    r"^(?:rm|curl|wget|bash|sh|chmod|chown|nc|netcat|python3?|perl|ruby|powershell|cmd)\s+[-./A-Za-z0-9_]",
    re.IGNORECASE,
)
_TOOL_KEY_RE = re.compile(r'"(?:tool_calls?|function_call|arguments)"\s*:', re.IGNORECASE)

_MAX_SAMPLES = 5


def _parse_merge(entry: Any) -> tuple[str, str] | None:
    if isinstance(entry, str):
        parts = entry.split(" ")
        if len(parts) == 2:
            return parts[0], parts[1]
        return None
    if isinstance(entry, list) and len(entry) == 2 and isinstance(entry[0], str) and isinstance(entry[1], str):
        return entry[0], entry[1]
    return None


def _check_payload_token(token: str) -> str | None:
    normalized = token.replace("\u0120", " ").replace("\u2581", " ").strip()
    if not normalized:
        return None
    if _URL_RE.search(normalized):
        return "URL"
    if _SHELL_RE.search(normalized):
        return "shell command"
    if _TOOL_KEY_RE.search(normalized):
        return "JSON tool-call key"
    return None


def _check_merges(vocab: dict[str, Any], merges: list[Any], label: str) -> tuple[list[Finding], int, str | None]:
    broken = 0
    samples: list[str] = []
    merge_format: str | None = None
    for idx, raw in enumerate(merges):
        if merge_format is None:
            merge_format = "str" if isinstance(raw, str) else "list" if isinstance(raw, list) else "other"
        pair = _parse_merge(raw)
        if pair is None:
            broken += 1
            if len(samples) < _MAX_SAMPLES:
                samples.append(f"merge[{idx}]={raw!r}")
            continue
        left, right = pair
        merged = left + right
        if left not in vocab or right not in vocab or merged not in vocab:
            broken += 1
            if len(samples) < _MAX_SAMPLES:
                samples.append(f"merge[{idx}]:{left!r}+{right!r}->{merged!r}")
    if not broken:
        return [], 0, merge_format
    detail = ", ".join(samples)
    finding = _make(
        "AEGIS-V001",
        f"{broken} of {len(merges)} BPE merge(s) disagree with model.vocab ({detail})",
        {"file": label, "entry": "model.merges"},
        evidence={"broken_merges": broken, "total_merges": len(merges), "samples": samples},
    )
    return [finding], broken, merge_format


def _check_added_tokens(vocab: dict[str, Any], added: Any, label: str) -> tuple[list[Finding], int]:
    if not isinstance(added, list):
        return [], 0
    findings: list[Finding] = []
    id_to_vocab: dict[int, str] = {
        vid: tok
        for tok, vid in vocab.items()
        if isinstance(tok, str) and not isinstance(vid, bool) and isinstance(vid, int)
    }
    seen_ids: dict[int, str] = {}
    seen_content: dict[str, int] = {}
    for idx, entry in enumerate(added):
        if not isinstance(entry, dict):
            continue
        content = entry.get("content")
        token_id = entry.get("id")
        if not isinstance(content, str) or isinstance(token_id, bool) or not isinstance(token_id, int):
            findings.append(
                _make(
                    "AEGIS-V002",
                    f"added_tokens[{idx}] has invalid content or id ({content!r}, {token_id!r})",
                    {"file": label, "entry": f"added_tokens[{idx}]"},
                )
            )
            continue
        if content in vocab and vocab[content] != token_id:
            findings.append(
                _make(
                    "AEGIS-V002",
                    f"added_tokens[{idx}] {content!r} has id {token_id}, but model.vocab maps it to {vocab[content]}",
                    {"file": label, "entry": f"added_tokens[{idx}]"},
                    evidence={"content": content, "added_id": token_id, "vocab_id": vocab[content]},
                )
            )
        elif token_id in id_to_vocab and id_to_vocab[token_id] != content:
            findings.append(
                _make(
                    "AEGIS-V002",
                    f"added_tokens[{idx}] id {token_id} maps to {content!r}, "
                    f"but model.vocab assigns it to {id_to_vocab[token_id]!r}",
                    {"file": label, "entry": f"added_tokens[{idx}]"},
                    evidence={"content": content, "added_id": token_id, "vocab_token": id_to_vocab[token_id]},
                )
            )
        if token_id in seen_ids and seen_ids[token_id] != content:
            findings.append(
                _make(
                    "AEGIS-V002",
                    f"added_tokens id {token_id} maps to both {seen_ids[token_id]!r} and {content!r}",
                    {"file": label, "entry": f"added_tokens[{idx}]"},
                )
            )
        if content in seen_content and seen_content[content] != token_id:
            findings.append(
                _make(
                    "AEGIS-V002",
                    f"added_tokens content {content!r} maps to both id {seen_content[content]} and {token_id}",
                    {"file": label, "entry": f"added_tokens[{idx}]"},
                )
            )
        seen_ids[token_id] = content
        seen_content[content] = token_id
    return findings, len(findings)


def _check_payload_strings(vocab: dict[str, Any], added: Any, label: str) -> tuple[list[Finding], int]:
    hits: list[tuple[str, str, str]] = []
    for token in vocab:
        if isinstance(token, str):
            kind = _check_payload_token(token)
            if kind is not None:
                hits.append(("vocab", kind, token))
    if isinstance(added, list):
        for idx, entry in enumerate(added):
            if isinstance(entry, dict) and isinstance(entry.get("content"), str):
                kind = _check_payload_token(entry["content"])
                if kind is not None:
                    hits.append((f"added_tokens[{idx}]", kind, entry["content"]))
    if not hits:
        return [], 0
    samples = [f"{where} ({kind}): {tok!r}" for where, kind, tok in hits[:_MAX_SAMPLES]]
    entry_name = "added_tokens" if all(w != "vocab" for w, _, _ in hits) else "model.vocab"
    finding = _make(
        "AEGIS-V003",
        f"{len(hits)} token(s) match payload patterns ({', '.join(samples)})",
        {"file": label, "entry": entry_name},
        evidence={"payload_hits": len(hits), "samples": samples},
    )
    return [finding], len(hits)


def check_tokenizer_data(data: bytes, label: str) -> tuple[list[Finding], dict[str, Any]]:
    """Inspect raw ``tokenizer.json`` bytes and return ``(findings, stats)``."""
    stats: dict[str, Any] = {
        "model_type": None,
        "byte_fallback": None,
        "merge_format": None,
        "vocab_size": 0,
        "total_merges": 0,
        "broken_merges": 0,
        "added_mismatches": 0,
        "payload_hits": 0,
    }
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        return (
            [
                _make(
                    "AEGIS-V001",
                    f"tokenizer.json is not valid UTF-8 ({error.reason})",
                    {"file": label},
                )
            ],
            stats,
        )
    dup_keys: list[str] = []
    dup_count = 0

    def _dedup_hook(items: list[tuple[str, Any]]) -> dict[str, Any]:
        nonlocal dup_count
        out: dict[str, Any] = {}
        for k, v in items:
            if k in out:
                dup_count += 1
                if len(dup_keys) < _MAX_SAMPLES:
                    dup_keys.append(k)
            out[k] = v
        return out

    try:
        doc = json.loads(text, object_pairs_hook=_dedup_hook)
    except (ValueError, RecursionError) as error:
        return (
            [
                _make(
                    "AEGIS-V001",
                    f"tokenizer.json could not be parsed ({str(error).splitlines()[0]})",
                    {"file": label},
                )
            ],
            stats,
        )
    if not isinstance(doc, dict):
        return (
            [_make("AEGIS-V001", "tokenizer.json root is not a JSON object", {"file": label})],
            stats,
        )

    findings: list[Finding] = []
    if dup_count:
        findings.append(
            _make(
                "AEGIS-V001",
                f"tokenizer.json contains {dup_count} duplicate key(s) ({', '.join(repr(k) for k in dup_keys)})",
                {"file": label},
                evidence={"duplicate_keys": dup_count, "samples": dup_keys},
            )
        )
    model = doc.get("model")
    if not isinstance(model, dict):
        return findings, stats
    stats["model_type"] = model.get("type")
    stats["byte_fallback"] = model.get("byte_fallback")
    vocab = model.get("vocab")
    if not isinstance(vocab, dict):
        # Unigram tokenizers store vocab as a list of [token, score] pairs.
        return findings, stats
    stats["vocab_size"] = len(vocab)

    merges = model.get("merges")
    if isinstance(merges, list) and merges:
        stats["total_merges"] = len(merges)
        merge_findings, broken, merge_fmt = _check_merges(vocab, merges, label)
        stats["broken_merges"] = broken
        stats["merge_format"] = merge_fmt
        findings.extend(merge_findings)

    added_findings, added_count = _check_added_tokens(vocab, doc.get("added_tokens"), label)
    stats["added_mismatches"] = added_count
    findings.extend(added_findings)

    payload_findings, payload_count = _check_payload_strings(vocab, doc.get("added_tokens"), label)
    stats["payload_hits"] = payload_count
    findings.extend(payload_findings)
    return findings, stats


def scan_tokenizer_json(data: bytes, label: str) -> list[Finding]:
    """``REPO_FILE_CHECKS`` entry point for ``tokenizer.json`` (K19)."""
    findings, _ = check_tokenizer_data(data, label)
    return findings

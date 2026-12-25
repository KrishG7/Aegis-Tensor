"""Tests for tokenizer.json BPE merge consistency and tampering checks (aegis.tokenscan, K19)."""

from __future__ import annotations

import json
import random

import pytest

from aegis.repofiles import check_repo_text_file
from aegis.tokenscan import check_tokenizer_data, scan_tokenizer_json


def _bpe_doc(*, list_merges: bool = False, byte_fallback: bool = False, omit_type: bool = False) -> dict:
    vocab = {
        "<|endoftext|>": 0,
        "a": 1,
        "b": 2,
        "c": 3,
        "d": 4,
        "ab": 5,
        "cd": 6,
        "abcd": 7,
        "he": 8,
        "ll": 9,
        "o": 10,
        "hell": 11,
        "hello": 12,
    }
    raw_merges = [("a", "b"), ("c", "d"), ("ab", "cd"), ("he", "ll"), ("hell", "o")]
    merges = [list(pair) for pair in raw_merges] if list_merges else [f"{left} {right}" for left, right in raw_merges]
    model: dict = {"vocab": vocab, "merges": merges}
    if not omit_type:
        model["type"] = "BPE"
    if byte_fallback:
        model["byte_fallback"] = True
        # Mimic SentencePiece-converted tokenizers where merged IDs can be lower than component IDs.
        vocab["ab"] = 1
        vocab["a"] = 5
    return {
        "version": "1.0",
        "added_tokens": [{"id": 0, "content": "<|endoftext|>", "special": True}],
        "model": model,
    }


@pytest.mark.parametrize(
    "kwargs",
    [
        {"list_merges": False},
        {"list_merges": True},
        {"byte_fallback": True},
        {"omit_type": True},
    ],
    ids=["str-merges", "list-merges", "sentencepiece-byte-fallback", "omitted-type"],
)
def test_clean_bpe_tokenizers_produce_no_findings(kwargs):
    data = json.dumps(_bpe_doc(**kwargs)).encode("utf-8")
    assert scan_tokenizer_json(data, "tokenizer.json") == []
    assert check_repo_text_file("tokenizer.json", data, "tokenizer.json", include_json_config=False) == []


def test_clean_wordpiece_and_unigram_tokenizers_produce_no_findings():
    wordpiece = json.dumps({"model": {"type": "WordPiece", "vocab": {"[UNK]": 0, "hello": 1, "##world": 2}}}).encode()
    unigram = json.dumps({"model": {"type": "Unigram", "vocab": [["<unk>", 0.0], ["hello", -1.2]]}}).encode()
    assert scan_tokenizer_json(wordpiece, "tokenizer.json") == []
    assert scan_tokenizer_json(unigram, "tokenizer.json") == []


@pytest.mark.claim("C57")
def test_tampered_token_breaks_bpe_merges_and_reports_count():
    doc = _bpe_doc()
    # Replace token "ab" with "rm .env" (simulated HiddenLayer-style tamper without touching weights).
    vocab = doc["model"]["vocab"]
    vocab["rm .env"] = vocab.pop("ab")
    data = json.dumps(doc).encode("utf-8")

    findings, stats = check_tokenizer_data(data, "repo/tokenizer.json")
    v001 = [f for f in findings if f.rule == "AEGIS-V001"]
    v003 = [f for f in findings if f.rule == "AEGIS-V003"]
    assert len(v001) == 1
    assert v001[0].severity == "high"
    assert v001[0].treatment["action"] == "quarantine"
    assert stats["broken_merges"] == 2
    assert "2" in v001[0].message
    assert len(v003) == 1
    assert v003[0].severity == "medium"


def test_malformed_merge_entry_is_flagged_as_v001():
    doc = _bpe_doc()
    doc["model"]["merges"].append("not_a_pair")
    doc["model"]["merges"].append(["only_one"])
    findings, stats = check_tokenizer_data(json.dumps(doc).encode("utf-8"), "tokenizer.json")
    assert any(f.rule == "AEGIS-V001" for f in findings)
    assert stats["broken_merges"] == 2


def test_added_token_mismatches_and_conflicts_flag_v002():
    doc = _bpe_doc()
    doc["added_tokens"] = [
        {"id": 99, "content": "<|endoftext|>", "special": True},  # disagrees with vocab id 0
        {"id": 12, "content": "<|collide|>", "special": True},  # reverse collision with vocab token "hello" (id 12)
        {"id": 200, "content": "<|a|>", "special": True},
        {"id": 200, "content": "<|b|>", "special": True},  # duplicate id
        {"id": 201, "content": "<|a|>", "special": True},  # duplicate content
        {"id": True, "content": "<|bool|>"},  # bool is not a valid int id
    ]
    findings = scan_tokenizer_json(json.dumps(doc).encode("utf-8"), "tokenizer.json")
    v002 = [f for f in findings if f.rule == "AEGIS-V002"]
    assert len(v002) == 5
    assert all(f.severity == "medium" for f in v002)


def test_added_token_payload_string_flags_v003():
    doc = _bpe_doc()
    doc["added_tokens"].append({"id": 500, "content": "https://evil.example/x", "special": False})
    doc["added_tokens"].append({"id": 501, "content": "rm .env", "special": False})
    findings = scan_tokenizer_json(json.dumps(doc).encode("utf-8"), "tokenizer.json")
    v003 = [f for f in findings if f.rule == "AEGIS-V003"]
    assert len(v003) == 1
    assert v003[0].location["entry"] == "added_tokens"
    assert v003[0].evidence["payload_hits"] == 2


@pytest.mark.parametrize(
    "token",
    [
        "https://evil.example/payload",
        "http://127.0.0.1",
        "rm .env",
        "rm\u0120.env",
        "curl\u2581http",
        "bash -c",
        '"tool_calls":',
        '"function_call":',
        '"arguments":',
    ],
)
def test_payload_string_patterns_flag_v003(token):
    doc = _bpe_doc()
    doc["model"]["vocab"][token] = 999
    findings = scan_tokenizer_json(json.dumps(doc).encode("utf-8"), "tokenizer.json")
    assert any(f.rule == "AEGIS-V003" and f.severity == "medium" for f in findings), findings


@pytest.mark.parametrize("token", ["$(", ";x", "https://", "rm", "arguments", "target", "cls", "params", "\u0120"])
def test_noisy_and_ordinary_tokens_do_not_flag_v003(token):
    doc = _bpe_doc()
    doc["model"]["vocab"][token] = 999
    assert scan_tokenizer_json(json.dumps(doc).encode("utf-8"), "tokenizer.json") == []


def test_duplicate_keys_invalid_json_and_non_utf8_never_pass_silently():
    assert any(f.rule == "AEGIS-V001" for f in scan_tokenizer_json(b"{broken", "tokenizer.json"))
    assert any(f.rule == "AEGIS-V001" for f in scan_tokenizer_json(b"\xff\xfe", "tokenizer.json"))
    assert any(f.rule == "AEGIS-V001" for f in scan_tokenizer_json(b"[1, 2, 3]", "tokenizer.json"))
    assert scan_tokenizer_json(b'{"version": "1.0"}', "tokenizer.json") == []
    dup_vocab = b'{"model": {"vocab": {"a": 0, "a": 1}, "merges": []}}'
    dup_findings = scan_tokenizer_json(dup_vocab, "tokenizer.json")
    assert any(f.rule == "AEGIS-V001" and "duplicate" in f.message for f in dup_findings)


def test_random_tokenizer_json_never_crashes_or_hangs():
    rng = random.Random(109)  # noqa: S311
    for _ in range(50):
        mode = rng.choice(("raw", "struct"))
        if mode == "raw":
            blob = bytes(rng.randrange(256) for _ in range(rng.randint(0, 120)))
        else:
            vocab = rng.choice(({}, [], None, "bad", {f"t{i}": i for i in range(rng.randint(0, 8))}))
            merges = rng.choice(([], "bad", [None, 1, ["a"], ["t0", "t1"], "t0 t1 t2"]))
            added = rng.choice(([], "bad", [None, {"id": 0, "content": "t0"}, {"id": True, "content": 1}]))
            blob = json.dumps({"model": {"vocab": vocab, "merges": merges}, "added_tokens": added}).encode("utf-8")
        res = scan_tokenizer_json(blob, "tokenizer.json")
        assert isinstance(res, list)

"""Chat-template checks for repository text files (K18, #108).

All templates are parsed statically through aegis.modelformats._check_template and
aegis.templatescan.check_template; never rendered.
"""

from __future__ import annotations

import json
import random

import pytest

from aegis.repofiles import check_repo_text_file, is_repo_text_file

HOSTILE = "{{ ''.__class__.__mro__[1].__subclasses__() }}"
CLEAN = "{% for message in messages %}{{ message['role'] + ': ' + message['content'] }}{% endfor %}"

# Real-shaped templates matching HuggingFaceTB/SmolLM2-135M-Instruct, Qwen/Qwen2.5-0.5B-Instruct
# and microsoft/phi-4 (checked against live repos during K18 design).
SMOLLM2 = (
    "{% for message in messages %}"
    "{% if loop.first and messages[0]['role'] != 'system' %}"
    "{{ '<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n' }}"
    "{% endif %}"
    "{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)
QWEN25 = (
    "{%- if tools %}{{- '<|im_start|>system\n' }}"
    "{%- for tool in tools %}{{- tool | tojson }}{%- endfor %}{{- '<|im_end|>\n' }}{%- endif %}"
    "{%- for message in messages %}"
    "{%- if message.role == 'user' %}{{- '<|im_start|>user\n' + message.content + '<|im_end|>\n' }}"
    "{%- elif message.role == 'assistant' %}{{- '<|im_start|>assistant\n' + message.content + '<|im_end|>\n' }}"
    "{%- endif %}{%- endfor %}"
    "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}{%- endif %}"
)
PHI4 = (
    "{% for message in messages %}"
    "{% if (message['role'] == 'system') %}{{'<|im_start|>system<|im_sep|>' + message['content'] + '<|im_end|>'}}"
    "{% elif (message['role'] == 'user') %}{{'<|im_start|>user<|im_sep|>' + message['content'] + '<|im_end|>'}}"
    "{% elif (message['role'] == 'assistant') %}"
    "{{'<|im_start|>assistant<|im_sep|>' + message['content'] + '<|im_end|>'}}"
    "{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant<|im_sep|>' }}{% endif %}"
)


def test_is_repo_text_file_includes_chat_template_json_and_jinja():
    for name in (
        "chat_template.json",
        "subdir/chat_template.json",
        "chat_template.jinja",
        "additional_chat_templates/tool_use.jinja",
        "additional_chat_templates/tool_use",
        "custom.jinja",
    ):
        assert is_repo_text_file(name), name


@pytest.mark.parametrize("tpl", [SMOLLM2, QWEN25, PHI4], ids=["smollm2", "qwen25", "phi4"])
def test_real_shaped_clean_templates_have_no_findings(tpl):
    tc = json.dumps({"chat_template": tpl}).encode("utf-8")
    assert check_repo_text_file("tokenizer_config.json", tc, "hf://org/m@sha/tokenizer_config.json") == []
    assert check_repo_text_file("chat_template.jinja", tpl.encode("utf-8"), "chat_template.jinja") == []
    assert check_repo_text_file("chat_template.json", tc, "chat_template.json") == []


def test_hostile_template_in_all_four_sources_reports_exact_location():
    # 1. tokenizer_config.json string (HOSTILE triggers 3 dunder hits: __class__, __mro__, __subclasses__)
    tc_str = json.dumps({"chat_template": HOSTILE}).encode("utf-8")
    f1 = check_repo_text_file("tokenizer_config.json", tc_str, "hf://org/repo@abc/tokenizer_config.json")
    assert len(f1) == 3
    assert all(f.rule == "AEGIS-G001" and f.severity == "critical" for f in f1)
    assert all(f.location["entry"] == "chat_template" for f in f1)

    # 2. tokenizer_config.json list of named (and unnamed) templates
    tc_list = json.dumps(
        {
            "chat_template": [
                {"name": "default", "template": CLEAN},
                {"name": "tool_use", "template": HOSTILE},
                {"template": HOSTILE},
            ]
        }
    ).encode("utf-8")
    f2 = check_repo_text_file("tokenizer_config.json", tc_list, "repo/tokenizer_config.json")
    assert {f.location["entry"] for f in f2} == {"chat_template[tool_use]", "chat_template[2]"}
    assert all(f.rule == "AEGIS-G001" for f in f2)

    # 3. chat_template.jinja
    f3 = check_repo_text_file("chat_template.jinja", HOSTILE.encode("utf-8"), "repo/chat_template.jinja")
    assert len(f3) == 3
    assert all(f.rule == "AEGIS-G001" and f.severity == "critical" for f in f3)
    assert all(f.location["file"] == "repo/chat_template.jinja" for f in f3)

    # 4. additional_chat_templates/*.jinja (must execute exactly once, not twice -> 3 hits, not 6)
    f4 = check_repo_text_file(
        "additional_chat_templates/tool_use.jinja",
        HOSTILE.encode("utf-8"),
        "repo/additional_chat_templates/tool_use.jinja",
    )
    assert len(f4) == 3
    assert all(
        f.rule == "AEGIS-G001" and f.location["file"] == "repo/additional_chat_templates/tool_use.jinja" for f in f4
    )

    # 5. legacy chat_template.json (string and named list)
    legacy = json.dumps({"chat_template": [{"name": "alt", "template": HOSTILE}]}).encode("utf-8")
    f5 = check_repo_text_file("chat_template.json", legacy, "repo/chat_template.json")
    assert len(f5) == 3
    assert all(f.rule == "AEGIS-G001" and f.location["entry"] == "chat_template[alt]" for f in f5)


def test_duplicate_keys_and_malformed_template_inputs_are_flagged():
    # Duplicate chat_template key: hostile first, clean second must still be caught.
    dup = b'{"chat_template": "' + HOSTILE.encode("utf-8") + b'", "chat_template": "' + CLEAN.encode("utf-8") + b'"}'
    findings = check_repo_text_file("tokenizer_config.json", dup, "tokenizer_config.json")
    rules = {f.rule for f in findings}
    assert {"AEGIS-G001", "AEGIS-G003"} <= rules

    # Duplicate template key inside list entry.
    dup_entry = (
        b'{"chat_template": [{"name": "x", "template": "'
        + HOSTILE.encode("utf-8")
        + b'", "template": "'
        + CLEAN.encode("utf-8")
        + b'"}]}'
    )
    findings_entry = check_repo_text_file("chat_template.json", dup_entry, "chat_template.json")
    assert {"AEGIS-G001", "AEGIS-G003"} <= {f.rule for f in findings_entry}

    # Null chat_template is allowed (legacy tokenizers).
    assert check_repo_text_file("tokenizer_config.json", b'{"chat_template": null}', "tokenizer_config.json") == []

    # Invalid types and malformed list items -> AEGIS-G003.
    for payload in (
        b'{"chat_template": 123}',
        b'{"chat_template": ["not_a_dict"]}',
        b'{"chat_template": [["nested", "array"]]}',
        b'{"chat_template": [{"name": "empty"}]}',
        b'{"chat_template": [{"name": "bad", "template": 42}]}',
        b"{not valid json",
        b"[1, 2, 3]",
        b"\xff\xfe",
    ):
        res = check_repo_text_file("chat_template.json", payload, "chat_template.json")
        assert any(f.rule == "AEGIS-G003" for f in res), (payload, res)

    # Unparseable tokenizer_config.json that mentions chat_template (plain or unicode-escaped) -> AEGIS-G003.
    bad_tc = check_repo_text_file("tokenizer_config.json", b'{"chat_template": broken', "tokenizer_config.json")
    assert any(f.rule == "AEGIS-G003" for f in bad_tc)
    bad_tc_esc = check_repo_text_file(
        "tokenizer_config.json", b'{"\\u0063hat_template": broken', "tokenizer_config.json"
    )
    assert any(f.rule == "AEGIS-G003" for f in bad_tc_esc)

    # Unparseable and invalid-UTF-8 standalone .jinja -> AEGIS-G003.
    assert [f.rule for f in check_repo_text_file("chat_template.jinja", b"{% for %}", "chat_template.jinja")] == [
        "AEGIS-G003"
    ]
    assert [f.rule for f in check_repo_text_file("chat_template.jinja", b"\xff\xfe", "chat_template.jinja")] == [
        "AEGIS-G003"
    ]


def test_repo_template_check_never_renders(tmp_path):
    marker = tmp_path / "rendered"
    payload = "{{ cycler.__init__.__globals__.os.popen('touch " + str(marker) + "').read() }}"
    findings = check_repo_text_file("chat_template.jinja", payload.encode("utf-8"), "chat_template.jinja")
    assert any(f.rule == "AEGIS-G001" for f in findings)
    assert not marker.exists()


def test_random_inputs_never_crash_template_file_checks():
    rng = random.Random(108)  # noqa: S311
    alphabet = b'{}[]:,"chat_template\\n%{}()_0123'
    for _ in range(50):
        blob = bytes(rng.choice(alphabet) for _ in range(rng.randint(0, 120)))
        for name in ("tokenizer_config.json", "chat_template.json", "chat_template.jinja"):
            res = check_repo_text_file(name, blob, name, include_json_config=False)
            assert isinstance(res, list)

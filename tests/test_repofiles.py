"""Unit and property tests for safe folder walking and repo-file routing (aegis.repofiles, K16)."""

from __future__ import annotations

import contextlib
import os
import random
from pathlib import Path

import pytest

from aegis.findings import _make
from aegis.repofiles import (
    FolderWalkResult,
    check_repo_text_file,
    is_repo_text_file,
    register_file_check,
    register_repo_check,
    run_repo_checks,
    walk_repo_folder,
)


def _make_symlink(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target, target_is_directory=target.is_dir())
    except OSError as error:
        pytest.skip(f"symlinks unavailable on this platform: {error}")


def test_empty_folder_has_no_files_and_no_skips(tmp_path):
    walk = walk_repo_folder(tmp_path)
    assert isinstance(walk, FolderWalkResult)
    assert walk.files == []
    assert walk.skips == []
    assert walk.unreadable is False


def test_clean_folder_lists_regular_files_deterministically(tmp_path):
    (tmp_path / "b.json").write_text("{}", encoding="utf-8")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "a.yaml").write_text("name: ok\n", encoding="utf-8")
    walk = walk_repo_folder(tmp_path)
    assert walk.files == ["b.json", "sub/a.yaml"]
    assert walk.skips == []
    assert walk.unreadable is False


def test_hidden_dirs_git_and_dotfiles_are_reported_not_descended(tmp_path):
    git_dir = tmp_path / ".git"
    git_dir.mkdir()
    (git_dir / "config").write_text("secret", encoding="utf-8")
    cache_dir = tmp_path / ".cache"
    cache_dir.mkdir()
    (cache_dir / "x.pkl").write_bytes(b"ignored")
    (tmp_path / ".env").write_text("TOKEN=123", encoding="utf-8")
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")

    walk = walk_repo_folder(tmp_path)
    assert walk.files == ["config.json"]
    skipped = {s.relpath: s.reason for s in walk.skips}
    assert set(skipped) == {".git", ".cache", ".env"}
    assert all("hidden" in reason.lower() for reason in skipped.values())


def test_symlink_outside_folder_is_reported_and_never_followed(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "secret.pkl"
    secret.write_bytes(b"secret")
    repo = tmp_path / "repo"
    repo.mkdir()
    _make_symlink(repo / "escape.pkl", secret)
    _make_symlink(repo / "escape_dir", outside)

    walk = walk_repo_folder(repo)
    assert walk.files == []
    reasons = {s.relpath: s.reason for s in walk.skips}
    assert "escape.pkl" in reasons and "outside" in reasons["escape.pkl"]
    assert "escape_dir" in reasons and "outside" in reasons["escape_dir"]


def test_symlink_loop_and_broken_symlink_terminate_and_are_reported(tmp_path):
    repo = tmp_path / "repo"
    nested = repo / "sub"
    nested.mkdir(parents=True)
    _make_symlink(nested / "loop", repo)
    _make_symlink(repo / "self_loop", repo / "self_loop")
    _make_symlink(repo / "broken.safetensors", repo / "does-not-exist")
    if os.name != "nt":
        _make_symlink(repo / ".hidden_link", repo / "ok.json")
    (repo / "ok.json").write_text("{}", encoding="utf-8")

    walk = walk_repo_folder(repo)
    assert walk.files == ["ok.json"]
    reasons = {s.relpath: s.reason for s in walk.skips}
    assert "sub/loop" in reasons
    assert "loop" in reasons["self_loop"]
    assert "broken" in reasons["broken.safetensors"]
    if os.name != "nt":
        assert "hidden symlink" in reasons[".hidden_link"]


def test_matching_checks_handles_suffix_and_dir_prefix_and_windows_slashes(monkeypatch):
    import aegis.repofiles as repofiles

    monkeypatch.setattr(repofiles, "REPO_FILE_CHECKS", {})
    hits: list[str] = []

    def rec(data: bytes, label: str):
        hits.append(label)
        return []

    register_file_check("*.yaml", rec)
    register_file_check("additional_chat_templates/", rec)
    register_file_check("sub/config.json", rec)

    check_repo_text_file("nested\\train.YAML", b"k: v\n", "yaml_hit")
    check_repo_text_file("additional_chat_templates/nested/tool.jinja", b"{{ x }}", "tpl_hit")
    check_repo_text_file("sub\\config.json", b"{}", "exact_hit", include_json_config=False)
    assert hits == ["yaml_hit", "tpl_hit", "exact_hit"]


def test_oversized_file_is_reported_not_silently_skipped(tmp_path):
    (tmp_path / "small.json").write_text("{}", encoding="utf-8")
    (tmp_path / "large.bin").write_bytes(b"x" * 100)
    walk = walk_repo_folder(tmp_path, max_file_bytes=32)
    assert walk.files == ["small.json"]
    assert len(walk.skips) == 1
    assert walk.skips[0].relpath == "large.bin"
    assert "size" in walk.skips[0].reason.lower()


def test_unreadable_directory_and_file_set_unreadable_flag(tmp_path, monkeypatch):
    sub = tmp_path / "locked"
    sub.mkdir()
    (tmp_path / "ok.json").write_text("{}", encoding="utf-8")
    real_scandir = os.scandir

    def fake_scandir(path):
        if Path(path) == sub:
            raise PermissionError("permission denied")
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", fake_scandir)
    walk = walk_repo_folder(tmp_path)
    assert walk.files == ["ok.json"]
    assert walk.unreadable is True
    assert any(s.relpath == "locked" and s.unreadable for s in walk.skips)

    missing = walk_repo_folder(tmp_path / "does_not_exist")
    assert missing.unreadable is True
    assert missing.skips[0].relpath == "."

    if hasattr(os, "mkfifo"):
        fifo_dir = tmp_path / "fifo_dir"
        fifo_dir.mkdir()
        os.mkfifo(fifo_dir / "pipe")
        fifo_walk = walk_repo_folder(fifo_dir)
        assert fifo_walk.files == []
        assert any(s.relpath == "pipe" and "special" in s.reason for s in fifo_walk.skips)

    from aegis.repofiles import _is_within

    assert not _is_within(str(tmp_path / "repo"), str(tmp_path / "repo2" / "secret"))
    assert not _is_within("C:\\repo", "D:\\repo\\secret")


def test_is_repo_text_file_matches_expected_names_and_rejects_traversal():
    for name in (
        "config.json",
        "subdir/config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "chat_template.jinja",
        "additional_chat_templates/tool_use.jinja",
        "MLmodel",
        "model_config.yaml",
        "configs/train.yml",
    ):
        assert is_repo_text_file(name), f"should match {name}"
    for name in ("README.md", "model.safetensors", "pytorch_model.bin", "../config.json", "/etc/config.json", "a.py"):
        assert not is_repo_text_file(name), f"should not match {name}"


def test_routing_hook_runs_yaml_config_and_registered_checks(monkeypatch):
    import aegis.repofiles as repofiles

    monkeypatch.setattr(repofiles, "REPO_FILE_CHECKS", {})
    monkeypatch.setattr(repofiles, "REPO_CHECKS", [])

    yaml_findings = check_repo_text_file("model_config.yaml", b"model:\n  _target_: os.system\n", "model_config.yaml")
    assert any(f.rule == "AEGIS-I001" and f.severity == "critical" for f in yaml_findings)

    # Local folder scan skips duplicate JSON configscan when include_json_config=False.
    assert (
        check_repo_text_file("config.json", b'{"_target_": "os.system"}', "config.json", include_json_config=False)
        == []
    )
    assert any(
        f.rule == "AEGIS-I001"
        for f in check_repo_text_file(
            "config.json", b'{"_target_": "os.system"}', "config.json", include_json_config=True
        )
    )
    # Real tokenizers (SmolLM2, Qwen2.5, Phi-4) hold English tokens "target", "cls" and "params"
    # in model.vocab; default Hydra/NeMo configscan must not false-positive on tokenizer.json.
    real_like_tok = b'{"model": {"vocab": {"target": 6999, "cls": 11191, "params": 14021}}}'
    assert check_repo_text_file("tokenizer.json", real_like_tok, "tokenizer.json", include_json_config=True) == []

    seen_calls: list[str] = []

    def custom_file_check(data: bytes, label: str):
        seen_calls.append(label)
        return [_make("AEGIS-X004", "custom check hit", {"file": label})]

    register_file_check("tokenizer.json", custom_file_check)
    routed = check_repo_text_file("tokenizer.json", b"{}", "repo/tokenizer.json")
    assert seen_calls == ["repo/tokenizer.json"]
    assert [f.rule for f in routed] == ["AEGIS-X004"]

    repo_hits: list[tuple[list[str], list[str]]] = []

    def custom_repo_check(root: Path | None, files: list[str], text_files: dict[str, bytes], label: str):
        repo_hits.append((files, sorted(text_files)))
        return []

    register_repo_check(custom_repo_check)
    assert run_repo_checks(None, ["config.json", "model.safetensors"], {"config.json": b"{}"}, "repo") == []
    assert repo_hits == [(["config.json", "model.safetensors"], ["config.json"])]


def test_random_folder_trees_never_hang_or_crash_walker(tmp_path):
    rng = random.Random(106)  # noqa: S311
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "ext.txt").write_text("ext", encoding="utf-8")

    for trial in range(40):
        root = tmp_path / f"tree_{trial}"
        root.mkdir()
        dirs = [root]
        for i in range(12):
            parent = rng.choice(dirs)
            action = rng.choice(("dir", "hidden_dir", "file", "hidden_file", "loop", "escape", "broken"))
            name = f"item_{i}"
            if action == "dir":
                d = parent / name
                d.mkdir(exist_ok=True)
                dirs.append(d)
            elif action == "hidden_dir":
                hd = parent / f".{name}"
                hd.mkdir(exist_ok=True)
                (hd / "inner.txt").write_text("h", encoding="utf-8")
            elif action == "file":
                (parent / f"{name}.json").write_text("{}", encoding="utf-8")
            elif action == "hidden_file":
                (parent / f".{name}").write_text("h", encoding="utf-8")
            elif action == "loop":
                with contextlib.suppress(OSError):
                    (parent / f"loop_{i}").symlink_to(rng.choice(dirs), target_is_directory=True)
            elif action == "escape":
                with contextlib.suppress(OSError):
                    (parent / f"esc_{i}").symlink_to(outside, target_is_directory=True)
            elif action == "broken":
                with contextlib.suppress(OSError):
                    (parent / f"brk_{i}").symlink_to(root / "nonexistent")
        walk = walk_repo_folder(root, max_file_bytes=64)
        assert isinstance(walk.files, list)
        assert isinstance(walk.skips, list)

"""Safe model-directory walking and repository-file routing (K16, #106).

Provides three shared foundations used by `aegis scan <folder>`, `aegis scan hf://`, and
later checks (K17 auto_map, K18 chat templates, K19 tokenizer tampering, K21 MLmodel):

* `walk_repo_folder`: iterative, symlink-safe directory walker that reports hidden
  directories/files, `.git`, symlinks leaving the folder, symlink loops, broken symlinks,
  special files, oversized files, and unreadable entries as explicit skips (AEGIS-X004),
  never dropping them silently.
* `REPO_FILE_CHECKS` / `register_file_check` / `check_repo_text_file`: mapping from repo
  text file names/patterns to check callbacks.
* `REPO_CHECKS` / `register_repo_check` / `run_repo_checks`: extension point for
  repo-level cross-checks (K17 `auto_map` vs local `.py` files, K21 `MLmodel` references).
"""

from __future__ import annotations

import errno
import os
import stat
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from aegis.findings import Finding

# Matches aegis/hub.py MAX_CONFIG_BYTES and aegis/yamlread.py size limit.
MAX_REPO_TEXT_BYTES = 16 * 1024 * 1024
# Default cap for individual files during a local folder walk (large weights are multi-GB).
DEFAULT_MAX_FOLDER_FILE_BYTES = 16 << 30

REPO_TEXT_BASENAMES = frozenset(
    {
        "config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "chat_template.jinja",
        "chat_template.json",
        "MLmodel",
    }
)
REPO_TEXT_SUFFIXES = (".yaml", ".yml")
REPO_TEMPLATE_SUFFIXES = (".jinja",)
REPO_TEXT_DIRS = ("additional_chat_templates",)

RepoFileCheck = Callable[[bytes, str], list[Finding]]
RepoCheck = Callable[[Path | None, list[str], dict[str, bytes], str], list[Finding]]

# Mapping from file name, suffix ("*.yaml"), or dir prefix ("additional_chat_templates/")
# to registered check callbacks. K18 and K19 plug into this via register_file_check().
REPO_FILE_CHECKS: dict[str, list[RepoFileCheck]] = {}
# Extension point for repo-level cross-checks (K17 auto_map, K21 MLmodel).
REPO_CHECKS: list[RepoCheck] = []


@dataclass
class FolderSkip:
    """An entry inside a scanned directory that was not scanned."""

    relpath: str
    reason: str
    unreadable: bool = False


@dataclass
class FolderWalkResult:
    """Output of `walk_repo_folder`."""

    root: Path
    files: list[str] = field(default_factory=list)
    skips: list[FolderSkip] = field(default_factory=list)
    unreadable: bool = False


def register_file_check(pattern: str, check: RepoFileCheck) -> None:
    """Register a check callback for a repo text file pattern."""
    REPO_FILE_CHECKS.setdefault(pattern, []).append(check)


def register_repo_check(check: RepoCheck) -> None:
    """Register a repo-level cross-check callback (extension point for K17 and K21)."""
    REPO_CHECKS.append(check)


def is_repo_text_file(relpath: str) -> bool:
    """True when ``relpath`` is one of the small repo text files K16 fetches and routes."""
    normalized = relpath.replace("\\", "/")
    if not normalized or normalized.startswith("/"):
        return False
    pure = PurePosixPath(normalized)
    if ".." in pure.parts or pure.is_absolute():
        return False
    name = pure.name
    if name in REPO_TEXT_BASENAMES:
        return True
    if name.lower().endswith(REPO_TEXT_SUFFIXES) or name.lower().endswith(REPO_TEMPLATE_SUFFIXES):
        return True
    return any(directory in pure.parts[:-1] for directory in REPO_TEXT_DIRS)


def is_repo_template_file(relpath: str) -> bool:
    """True when ``relpath`` is a standalone Jinja chat-template file (K18)."""
    normalized = relpath.replace("\\", "/")
    if not normalized or normalized.startswith("/"):
        return False
    pure = PurePosixPath(normalized)
    if ".." in pure.parts or pure.is_absolute():
        return False
    if pure.name.lower().endswith(REPO_TEMPLATE_SUFFIXES):
        return True
    return any(directory in pure.parts[:-1] for directory in REPO_TEXT_DIRS)


def _matching_checks(relpath: str) -> list[RepoFileCheck]:
    normalized = relpath.replace("\\", "/")
    pure = PurePosixPath(normalized)
    name = pure.name
    lower = name.lower()
    matched: list[RepoFileCheck] = []
    seen: set[int] = set()
    for pattern, callbacks in REPO_FILE_CHECKS.items():
        if (
            pattern in (normalized, name)
            or (pattern.startswith("*.") and lower.endswith(pattern[1:].lower()))
            or (pattern.endswith("/") and pattern[:-1] in pure.parts[:-1])
        ):
            for callback in callbacks:
                if id(callback) not in seen:
                    seen.add(id(callback))
                    matched.append(callback)
    return matched


def _decode_template_utf8(data: bytes, result: Any, where: str) -> str | None:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        result.add(
            "SUSPICIOUS",
            f"chat template file is not valid UTF-8 ({error.reason})",
            where,
            code="gguf_template_unverifiable",
        )
        return None


class _JsonObject(list[tuple[str, Any]]):
    """Distinguishes JSON objects from JSON arrays while preserving duplicate keys."""


def _check_template_pairs(pairs: _JsonObject, result: Any, file_name: str, key: str = "chat_template") -> None:
    values = [value for k, value in pairs if k == key]
    if not values:
        return
    if len(values) > 1:
        result.add(
            "SUSPICIOUS",
            f"chat template: duplicate {key!r} key in JSON; loaders disagree on which wins",
            f"{file_name}:{key}",
            code="gguf_template_unverifiable",
        )
    from aegis.modelformats import _check_template

    where = f"{file_name}:{key}"
    for value in values:
        if value is None:
            continue
        if isinstance(value, str):
            _check_template(value, result, where)
            continue
        if isinstance(value, list):
            for idx, entry in enumerate(value):
                if not isinstance(entry, _JsonObject):
                    result.add(
                        "SUSPICIOUS",
                        f"chat template entry {idx} is not a JSON object",
                        f"{file_name}:chat_template[{idx}]",
                        code="gguf_template_unverifiable",
                    )
                    continue
                name_val = next(
                    (v for k, v in entry if k == "name" and isinstance(v, str) and v),
                    str(idx),
                )
                entry_where = f"{file_name}:chat_template[{name_val}]"
                templates = [v for k, v in entry if k == "template"]
                if not templates:
                    result.add(
                        "SUSPICIOUS",
                        "chat template entry has no 'template' field",
                        entry_where,
                        code="gguf_template_unverifiable",
                    )
                    continue
                if len(templates) > 1:
                    result.add(
                        "SUSPICIOUS",
                        "chat template: duplicate 'template' key in JSON entry; loaders disagree on which wins",
                        entry_where,
                        code="gguf_template_unverifiable",
                    )
                for tpl in templates:
                    if isinstance(tpl, str):
                        _check_template(tpl, result, entry_where)
                    else:
                        result.add(
                            "SUSPICIOUS",
                            f"chat template entry value is not a string ({type(tpl).__name__})",
                            entry_where,
                            code="gguf_template_unverifiable",
                        )
            continue
        result.add(
            "SUSPICIOUS",
            f"chat template value is not a string or list ({type(value).__name__})",
            where,
            code="gguf_template_unverifiable",
        )


def check_chat_template_json(data: bytes, label: str) -> list[Finding]:
    """Check ``chat_template`` entries in ``tokenizer_config.json`` or ``chat_template.json`` (K18)."""
    import json

    from aegis.findings import from_container
    from aegis.modelformats import ModelFormatResult

    file_name = PurePosixPath(label.replace("\\", "/")).name
    is_legacy = file_name == "chat_template.json"
    result = ModelFormatResult(path=label, format="json")
    text = _decode_template_utf8(data, result, file_name)
    if text is None:
        return from_container(label, result)
    try:
        # Preserve duplicate keys as _JsonObject instances so JSON arrays are never confused with objects.
        parsed = json.loads(text, object_pairs_hook=_JsonObject)
    except (ValueError, RecursionError) as error:
        if is_legacy or "chat_template" in text or ("\\u" in text and "template" in text):
            result.add(
                "SUSPICIOUS",
                f"chat template JSON could not be parsed ({str(error).splitlines()[0]})",
                file_name,
                code="gguf_template_unverifiable",
            )
        return from_container(label, result)
    if not isinstance(parsed, _JsonObject):
        if is_legacy:
            result.add(
                "SUSPICIOUS",
                "chat template JSON root is not an object",
                file_name,
                code="gguf_template_unverifiable",
            )
        return from_container(label, result)
    _check_template_pairs(parsed, result, file_name)
    return from_container(label, result)


def check_chat_template_jinja(data: bytes, label: str) -> list[Finding]:
    """Check a standalone Jinja chat template file (``chat_template.jinja``, ``additional_chat_templates/*``)."""
    from aegis.findings import from_container
    from aegis.modelformats import ModelFormatResult, _check_template

    file_name = PurePosixPath(label.replace("\\", "/")).name
    result = ModelFormatResult(path=label, format="jinja")
    text = _decode_template_utf8(data, result, file_name)
    if text is None:
        return from_container(label, result)
    _check_template(text, result, file_name)
    return from_container(label, result)


# Default K18 chat-template checks. K19 registers tokenizer.json checks here too.
REPO_FILE_CHECKS.update(
    {
        "tokenizer_config.json": [check_chat_template_json],
        "chat_template.json": [check_chat_template_json],
        "*.jinja": [check_chat_template_jinja],
        "additional_chat_templates/": [check_chat_template_jinja],
    }
)


def check_repo_text_file(
    relpath: str,
    data: bytes,
    label: str,
    *,
    include_json_config: bool = True,
) -> list[Finding]:
    """Run default config checks (YAML, and optionally JSON) plus registered repo-file checks."""
    from aegis.configscan import check_config
    from aegis.findings import from_container
    from aegis.picklescan import PickleScanResult

    findings: list[Finding] = []
    pure = PurePosixPath(relpath.replace("\\", "/"))
    lower = pure.name.lower()
    # tokenizer.json holds a word-to-id vocabulary (`model.vocab`), where English tokens
    # "target", "cls" and "params" coexist; running Hydra/NeMo configscan on it produces
    # false AEGIS-I003 findings on real tokenizers (SmolLM2, Qwen2.5, Phi-4). K19 checks it.
    is_tokenizer_vocab = pure.name == "tokenizer.json"
    if lower.endswith(REPO_TEXT_SUFFIXES) or (
        include_json_config and lower.endswith(".json") and not is_tokenizer_vocab
    ):
        result = PickleScanResult(path=label)
        check_config(data, result, label, relpath)
        findings.extend(from_container(label, result))
    for callback in _matching_checks(relpath):
        findings.extend(callback(data, label))
    return findings


def run_repo_checks(
    root: Path | None,
    files: list[str],
    text_files: dict[str, bytes],
    label: str,
) -> list[Finding]:
    """Run all registered repo-level cross-checks (K17 auto_map, K21 MLmodel)."""
    findings: list[Finding] = []
    for callback in REPO_CHECKS:
        findings.extend(callback(root, files, text_files, label))
    return findings


def _is_within(root_real: str, target_real: str) -> bool:
    try:
        return os.path.commonpath([root_real, target_real]) == root_real
    except ValueError:
        return False


def _dir_key(st: os.stat_result | None, real_path: str) -> tuple[Any, ...]:
    if st is not None and st.st_ino:
        return (st.st_dev, st.st_ino)
    return ("path", real_path)


def walk_repo_folder(root: Path, *, max_file_bytes: int = DEFAULT_MAX_FOLDER_FILE_BYTES) -> FolderWalkResult:
    """Walk ``root`` iteratively without following symlinks out of it or looping.

    Hidden directories (including ``.git``), hidden files, symlinks, special files, files
    larger than ``max_file_bytes``, and unreadable entries are recorded in ``result.skips``
    instead of being silently skipped. ``result.unreadable`` is True if any entry could
    not be read.
    """
    root_real = os.path.realpath(root)
    result = FolderWalkResult(root=root)
    try:
        root_stat = os.stat(root_real)
    except OSError as error:
        result.skips.append(FolderSkip(".", f"could not read directory: {error}", unreadable=True))
        result.unreadable = True
        return result

    visited_dirs: set[tuple[Any, ...]] = {_dir_key(root_stat, root_real)}
    stack: list[tuple[str, str]] = [("", str(root))]

    while stack:
        rel_prefix, current_dir = stack.pop()
        try:
            with os.scandir(current_dir) as handle:
                entries = sorted(handle, key=lambda e: e.name)
        except OSError as error:
            rel = rel_prefix or "."
            result.skips.append(FolderSkip(rel, f"could not read directory: {error}", unreadable=True))
            result.unreadable = True
            continue

        subdirs: list[tuple[str, str]] = []
        for entry in entries:
            name = entry.name
            rel = f"{rel_prefix}/{name}" if rel_prefix else name

            if name.startswith("."):
                if _safe_is_symlink(entry):
                    kind = "hidden symlink"
                elif _safe_is_dir(entry):
                    kind = "hidden directory"
                else:
                    kind = "hidden file"
                result.skips.append(FolderSkip(rel, f"not scanned ({kind})"))
                continue

            if _safe_is_symlink(entry):
                try:
                    target_real = os.path.realpath(entry.path)
                except OSError as error:
                    result.skips.append(FolderSkip(rel, f"unresolvable symlink: {error}", unreadable=True))
                    result.unreadable = True
                    continue
                if not _is_within(root_real, target_real):
                    result.skips.append(FolderSkip(rel, "symlink points outside the scanned folder (not followed)"))
                    continue
                try:
                    target_stat = os.stat(target_real)
                except OSError as error:
                    if error.errno == errno.ELOOP:
                        result.skips.append(FolderSkip(rel, "symlink loop (not followed)"))
                    elif error.errno == errno.ENOENT:
                        result.skips.append(FolderSkip(rel, "broken symlink (not followed)"))
                    else:
                        result.skips.append(FolderSkip(rel, f"symlink target unreadable: {error}"))
                    continue
                if stat.S_ISDIR(target_stat.st_mode) and _dir_key(target_stat, target_real) in visited_dirs:
                    result.skips.append(FolderSkip(rel, "symlink loop (not followed)"))
                    continue
                result.skips.append(FolderSkip(rel, "symlink (not followed)"))
                continue

            try:
                st = entry.stat(follow_symlinks=False)
            except OSError as error:
                result.skips.append(FolderSkip(rel, f"could not stat entry: {error}", unreadable=True))
                result.unreadable = True
                continue

            if stat.S_ISDIR(st.st_mode):
                real_sub = os.path.realpath(entry.path)
                key = _dir_key(st, real_sub)
                if key in visited_dirs:
                    result.skips.append(FolderSkip(rel, "directory cycle detected (not followed)"))
                    continue
                visited_dirs.add(key)
                subdirs.append((rel, entry.path))
                continue

            if not stat.S_ISREG(st.st_mode):
                result.skips.append(FolderSkip(rel, "special file (not a regular file; not scanned)"))
                continue

            if st.st_size > max_file_bytes:
                result.skips.append(
                    FolderSkip(rel, f"file size ({st.st_size:,} bytes) exceeds folder limit ({max_file_bytes:,} bytes)")
                )
                continue

            result.files.append(rel)

        # Preserve deterministic ascending traversal order.
        stack.extend(reversed(subdirs))

    result.files.sort()
    result.skips.sort(key=lambda s: s.relpath)
    return result


def _safe_is_symlink(entry: os.DirEntry[str]) -> bool:
    try:
        return entry.is_symlink()
    except OSError:
        return False


def _safe_is_dir(entry: os.DirEntry[str]) -> bool:
    try:
        return entry.is_dir(follow_symlinks=False)
    except OSError:
        return False

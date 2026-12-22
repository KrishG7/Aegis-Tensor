"""Configs that name code for a framework to build: Hydra and OmegaConf `_target_` (T63-T65).

NeMo builds a model from the `model_config.yaml` inside a `.nemo` archive, and Uni2TS from a
`config.json`: every `_target_: some.module.Callable` is imported and called when the model is
loaded (CVE-2025-23304, CVE-2026-22584). The config is read with the safe YAML reader
(aegis.yamlread) or the JSON parser, and every target is judged; nothing is imported or built.

- AEGIS-I001 `instantiate_dangerous_target` (critical): the target is what the pickle scan treats
  as dangerous (its tables decide), reaches such a name as an attribute of another module
  (`nemo.core.classes.common.os.system`, `enum.bltns.eval`: Hydra's blocklist misses both), or is a
  Hydra helper that builds or calls a further target. A real class in a submodule that shares a
  dangerous module's name (Lightning's `strategies.launchers.multiprocessing`) is cleared only by
  its exact name, from a reviewed inventory of the published wheels (REAL_TARGETS).
- AEGIS-I002 `instantiate_unlisted_target` (medium): outside the prefixes NeMo's own
  `safe_instantiate` allows, plus Uni2TS.
- AEGIS-I003 `instantiate_unresolved` (medium): a target the scan cannot judge: built by `${}`
  interpolation, not a string, not a dotted name, a duplicate key, a `!!python/` tag, or a config
  that does not parse (searched as text for target keys instead). A YAML config of any size, depth
  or node count is read whole: past the reader's in-memory bounds it is read as a stream.

Target keys, as NeMo reads them: `_target_` in any mapping; `cls` or `target` in a mapping that
also has `params`; and `target` at the top level. Keys are matched exactly (`alsd_max_target_len`
is an ordinary NeMo key).
"""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Any

from aegis.picklescan import BUILTIN_MODULES, DANGEROUS_BUILTINS, DANGEROUS_MODULES, PickleScanResult, _classify
from aegis.yamlread import YamlIssue, YamlPath, YamlRead, path_text, read_yaml, walk

# NeMo's safe_instantiate prefixes (NVIDIA-NeMo/Speech @a3aa0e8, nemo/core/classes/common.py L70-126),
# plus Uni2TS, whose configs build its own modules, and NVIDIA's NeMo-Aligner, whose model classes
# NVIDIA's own aligned checkpoints name (Nemotron-Mini-4B-Instruct, Mistral-NeMo-Minitron-8B-Instruct).
# The dangerous-name checks in judge_target run first, so an allowed prefix never clears code execution.
ALLOWED_TARGET_PREFIXES = (
    "nemo.collections.",
    "nemo.core.",
    "nemo.utils.",
    "nemo.lightning.",
    "torch.nn.",
    "torch.optim.",
    "torch.utils.data.",
    "torchmetrics.",
    "lightning.pytorch.",
    "omegaconf.",
    "megatron.",
    "uni2ts.",
    "nemo_aligner.",
)
# Real classes and functions in a submodule under an allowed prefix whose name is a dangerous module's,
# such as Lightning's `strategies.launchers.multiprocessing` (F2). benchmarks/module_inventory.py lists
# them from the published wheels without importing anything, and each was reviewed
# (docs/module_inventory.md). Only these exact names are cleared of the rule on such a part: an
# attribute reached through the module, such as `...multiprocessing.os.system`, stays critical.
REAL_TARGETS = frozenset(
    {
        "lightning.pytorch.strategies.launchers.multiprocessing._FakeQueue",
        "lightning.pytorch.strategies.launchers.multiprocessing._GlobalStateSnapshot",
        "lightning.pytorch.strategies.launchers.multiprocessing._MultiProcessingLauncher",
        "lightning.pytorch.strategies.launchers.multiprocessing._WorkerOutput",
        "megatron.core.inference.engines.dynamic.requests.RequestEntry",
        "megatron.core.inference.engines.dynamic.requests.RequestIntakeMixin",
        "megatron.core.inference.engines.dynamic.requests._weight_scoped_salt",
    }
)
# Real targets in such a submodule that do what its name says, reported with what they do.
REAL_DANGEROUS_TARGETS = {
    "lightning.pytorch.__setup__._load_py_module": "imports a Python file named by its path (runs code)",
    "nemo.lightning.io.artifact.pickle.PickleArtifact": "loads its file with cloudpickle (runs code)",
}
# Hydra's own entry points build or call whatever target their arguments name.
HYDRA_HELPER_PREFIXES = ("hydra.utils.", "hydra._internal.")
TARGET_KEY = "_target_"
WATCHED_KEYS = (TARGET_KEY, "target")
# The keys a streamed config keeps of each mapping: the target keys and the `params` that makes
# `cls` and `target` targets.
KEPT_KEYS = (TARGET_KEY, "target", "cls", "params")
# Most bytes of a JSON config parsed; past it the text is searched for target keys.
MAX_JSON_BYTES = 64 << 20
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_PYTHON_TAG = re.compile(r"python/(?:object/apply|object/new|object|name|module):([^\s:]+)")


def strict_part(part: str) -> bool:
    """A later part of a target that the strict rule flags: a dangerous or builtins module, or a dunder."""
    return part in DANGEROUS_MODULES or part in BUILTIN_MODULES or (part.startswith("__") and part.endswith("__"))


def judge_target(target: str) -> tuple[str, str]:
    """("dangerous" | "unlisted" | "unresolved", why), or ("", "") for a target on the allowlist."""
    if "${" in target:
        return "unresolved", "is built by interpolation when the config is loaded"
    name = unicodedata.normalize("NFKC", target)
    parts = name.split(".")
    if not all(_NAME.fullmatch(part) for part in parts):
        return "unresolved", "is not a dotted name, so the scan cannot judge what it imports"
    module, _, attribute = name.rpartition(".")
    severity, message = _classify(module or "builtins", attribute)
    if severity == "CRITICAL":
        return "dangerous", message
    if name in REAL_DANGEROUS_TARGETS:
        return "dangerous", f"is {name}, which {REAL_DANGEROUS_TARGETS[name]}"
    if name not in REAL_TARGETS:
        for part in parts[1:]:
            if strict_part(part):
                return "dangerous", f"reaches {part} as an attribute of {parts[0]} (code execution or system access)"
    if len(parts) > 1 and parts[-1] in DANGEROUS_BUILTINS:
        return "dangerous", f"names {parts[-1]} through {module} (runs code)"
    if name.startswith(HYDRA_HELPER_PREFIXES):
        return "dangerous", "is a Hydra helper that builds or calls a further target from its arguments"
    if name.startswith(ALLOWED_TARGET_PREFIXES):
        return "", ""
    return "unlisted", "is outside the prefixes NeMo's safe_instantiate allows"


_CODES = {
    "dangerous": ("CRITICAL", "instantiate_dangerous_target"),
    "unlisted": ("SUSPICIOUS", "instantiate_unlisted_target"),
    "unresolved": ("SUSPICIOUS", "instantiate_unresolved"),
}


def _report(result: PickleScanResult, location: str, verdict: str, message: str) -> None:
    severity, code = _CODES[verdict]
    result.add(severity, message + "; Hydra or NeMo builds it when the model is loaded", location, code)


def _targets(document: Any) -> list[tuple[str, Any]]:
    """(config path, value) of every target key in a loaded document."""
    mappings: list[tuple[tuple, dict]] = [((), document)] if isinstance(document, dict) else []
    seen = {id(document)}
    for path, key, value in walk(document):
        if isinstance(value, dict) and id(value) not in seen:
            seen.add(id(value))
            mappings.append(((*path, key), value))
    return [found for path, mapping in mappings for found in _mapping_targets(path, mapping)]


def _mapping_targets(path: tuple | YamlPath, mapping: dict) -> list[tuple[str, Any]]:
    """(config path, value) of the target keys of one mapping, found at ``path``."""
    found = []
    for key, value in mapping.items():
        if key == TARGET_KEY or (key in ("cls", "target") and ("params" in mapping or (not path and key == "target"))):
            where = path.child(key) if isinstance(path, YamlPath) else (*path, key)
            found.append((path_text(where), value))
    return found


def _check_read(read: YamlRead, result: PickleScanResult, location: str, kind: str) -> None:
    if not read.parsed and not read.streamed:
        issue = read.issues[0]
        if issue.kind != "unparseable" or read.watched:
            names = ", ".join(read.watched) or "no target key"
            what = issue.message if issue.kind == "unparseable" else f"not read: {issue.message}"
            _report(result, location, "unresolved", f"{kind} config {what}; its text names {names}, not judged")
        return
    if read.streamed:  # each reading of a mapping a merge may give; one finding per target and value
        # A streamed value is a scalar or a Collection, so it can be a dict key.
        targets = list(
            dict.fromkeys(found for path, mapping in read.mappings for found in _mapping_targets(path, mapping))
        )
    else:
        targets = [found for document in read.documents for found in _targets(document)]
    for path, value in targets:
        if not isinstance(value, str):
            _report(result, location, "unresolved", f"config key {path} = {value!r} is not a string")
            continue
        verdict, why = judge_target(value)
        if verdict:
            _report(result, location, verdict, f"config key {path} = {value!r} {why}")
    for issue in read.issues:
        _check_issue(issue, result, location)


def _check_issue(issue: YamlIssue, result: PickleScanResult, location: str) -> None:
    if issue.kind == "duplicate_key":
        at = f" at {issue.where}" if issue.where else ""
        _report(result, location, "unresolved", f"config has a {issue.message}{at}")
    elif issue.kind == "python_tag":
        tag = _PYTHON_TAG.search(issue.message)
        verdict, why = judge_target(tag.group(1)) if tag else ("unresolved", "")
        verdict = "dangerous" if verdict == "dangerous" else "unresolved"
        _report(result, location, verdict, f"config at {issue.where} has a Python tag: {issue.message} {why}".rstrip())


def read_json(data: bytes) -> YamlRead:
    """A JSON config read like a YAML one: duplicate keys reported, the text searched if it is not read."""
    if len(data) > MAX_JSON_BYTES:
        issue = YamlIssue("too_large", "", f"{len(data):,} bytes (limit {MAX_JSON_BYTES:,})")
        return YamlRead([], [issue], parsed=False, watched=_watched(data))
    issues: list[YamlIssue] = []

    def pairs(items: list[tuple[str, Any]]) -> dict:
        seen = set()
        for key, _ in items:
            if key in seen:
                issues.append(YamlIssue("duplicate_key", "", f"duplicate key {key!r}: loaders disagree on which wins"))
            seen.add(key)
        return dict(items)

    try:
        document = json.loads(data, object_pairs_hook=pairs)
    except (ValueError, RecursionError) as error:
        issue = YamlIssue("unparseable", "", f"not valid JSON ({str(error).splitlines()[0]})")
        return YamlRead([], [issue], parsed=False, watched=_watched(data))
    return YamlRead([document], issues)


def _watched(data: bytes) -> list[str]:
    from aegis.yamlread import _watched_in_text

    return _watched_in_text(data, WATCHED_KEYS)


def check_config(data: bytes, result: PickleScanResult, location: str, name: str) -> None:
    """Judge every target in the config ``data`` (YAML or JSON, by ``name``'s suffix)."""
    if name.lower().endswith(".json"):
        _check_read(read_json(bytes(data)), result, location, "JSON")
    else:
        _check_read(read_yaml(data, watch=WATCHED_KEYS, keep=KEPT_KEYS), result, location, "YAML")


def scan_json_config(data, result: PickleScanResult, label: str) -> bool:
    """Read a standalone file that starts like a JSON object; True when it is one, and its targets were judged.

    JSON that does not parse is left to the unknown-format check, after a finding if its text names a target.
    """
    head = bytes(data[:64]).lstrip(b"\xef\xbb\xbf \t\r\n")
    if not head.startswith(b"{"):
        return False
    read = read_json(bytes(data))
    _check_read(read, result, label, "JSON")
    return read.parsed

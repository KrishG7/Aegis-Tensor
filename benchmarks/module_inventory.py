"""Inventory of real module paths that the config-target rule would otherwise flag (F2, decision 35).

AEGIS-I001 treats a target as critical when any later part of its dotted name is a dangerous module
(`nemo.core.classes.common.os.system` reaches `os` through a module that imported it). A few real
submodules under the allowed prefixes share such a name: Lightning's
`lightning.pytorch.strategies.launchers.multiprocessing`, Megatron's
`megatron.core.inference.engines.dynamic.requests`, NeMo's `nemo.lightning.io.artifact.pickle`. Their
classes would be flagged as attacks.

This script lists, for every package an allowed prefix comes from, the module paths in the published
wheels, read in place over HTTP range requests: zipfile reads the central directory at the end of
each wheel, so only file names and the few candidate source files are fetched. Nothing is installed
or imported. A candidate is a module under an allowed prefix with a part the strict rule flags; its
source is parsed with `ast` (never run) for the classes and functions it defines itself, since a name
it imports could be the dangerous module's own (`from multiprocessing import Process`). Each
candidate target then needs a verdict in REVIEWED: "clear" or "dangerous" with the reason. One
without a verdict stays critical and is listed as unreviewed. The verdicts must match
`aegis.configscan.REAL_TARGETS` and `REAL_DANGEROUS_TARGETS` (tests/test_configscan.py).

The releases read are, per package, the newest stable release of each minor version uploaded since
RELEASES_SINCE, plus the newest release. The digest recorded is PyPI's: the wheel is not downloaded
whole, so it is not recomputed.

Usage:
    python benchmarks/module_inventory.py              # fetch, inventory, write the results and the report
    python benchmarks/module_inventory.py --report-only
"""

from __future__ import annotations

import argparse
import ast
import io
import json
import re
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from aegis import hub  # noqa: E402
from aegis.configscan import strict_part  # noqa: E402

RESULTS_PATH = ROOT / "benchmarks" / "results" / "module_inventory.json"
REPORT_PATH = ROOT / "docs" / "module_inventory.md"
RELEASES_SINCE = "2022-01-01"
# The distribution each allowed prefix is published in.
DISTRIBUTIONS = {
    "nemo_toolkit": ("nemo.collections.", "nemo.core.", "nemo.utils.", "nemo.lightning."),
    "torch": ("torch.nn.", "torch.optim.", "torch.utils.data."),
    "torchmetrics": ("torchmetrics.",),
    "lightning": ("lightning.pytorch.",),
    "omegaconf": ("omegaconf.",),
    "megatron-core": ("megatron.",),
    "uni2ts": ("uni2ts.",),
    "nemo_aligner": ("nemo_aligner.",),
}
MAX_SOURCE_BYTES = 4 << 20
_STABLE = re.compile(r"\d+\.\d+(?:\.\d+)*")

# Verdict on each candidate, from reading its source: "clear" (passes like any allowed target),
# "dangerous" (critical, and the reason is what the user is told) or "kept" (stays critical under
# the general rule; the reason is recorded here only).
_LAUNCHERS = "lightning.pytorch.strategies.launchers.multiprocessing."
_REQUESTS = "megatron.core.inference.engines.dynamic.requests."
_SETUP = "lightning.pytorch.__setup__."
_TUNING = "megatron.core.tuning.__main__."
_PACKAGING = "a packaging or command-line function, never a model class"
REVIEWED: dict[str, tuple[str, str]] = {
    _LAUNCHERS + "_MultiProcessingLauncher": (
        "clear",
        "Lightning's launcher for the spawn strategies: construction stores the strategy and start method",
    ),
    _LAUNCHERS + "_WorkerOutput": ("clear", "a NamedTuple of a worker's results"),
    _LAUNCHERS + "_GlobalStateSnapshot": ("clear", "a dataclass of global state; construction captures nothing"),
    _LAUNCHERS + "_FakeQueue": ("clear", "a list with get and put (Lightning 1.8 and 1.9)"),
    _REQUESTS + "RequestEntry": ("clear", "a dataclass of an inference request and its future; not the HTTP library"),
    _REQUESTS + "RequestIntakeMixin": (
        "clear",
        "the inference engine's request scheduling mixin; not the HTTP library",
    ),
    _REQUESTS + "_weight_scoped_salt": ("clear", "returns a cache salt string from two arguments"),
    "nemo.lightning.io.artifact.pickle.PickleArtifact": ("dangerous", "loads its file with cloudpickle (runs code)"),
    _SETUP + "_load_py_module": ("dangerous", "imports a Python file named by its path (runs code)"),
    _SETUP + "_adjust_manifest": ("kept", _PACKAGING),
    _SETUP + "_load_assistant": ("kept", _PACKAGING),
    _SETUP + "_prepare_extras": ("kept", _PACKAGING),
    _SETUP + "_setup_args": ("kept", _PACKAGING),
    _TUNING + "_err": ("kept", _PACKAGING),
    _TUNING + "_load_votes": ("kept", _PACKAGING),
    _TUNING + "_merge": ("kept", _PACKAGING),
    _TUNING + "_out": ("kept", _PACKAGING),
    _TUNING + "_report": ("kept", _PACKAGING),
    _TUNING + "main": ("kept", _PACKAGING),
}


class RangeFile(io.RawIOBase):
    """A remote file read through HTTP range requests, for zipfile."""

    def __init__(self, url: str, size: int) -> None:
        self.url, self.size, self.pos, self.fetched = url, size, 0, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def read(self, n: int = -1) -> bytes:
        n = self.size - self.pos if n is None or n < 0 else min(n, self.size - self.pos)
        if n <= 0:
            return b""
        end = self.pos + n - 1
        status, body = hub._http_get(
            self.url, headers={"Range": f"bytes={self.pos}-{end}", "User-Agent": "aegis-tensor"}, limit=n
        )
        if status != 206 or len(body) != n:
            raise OSError(f"range {self.pos}-{end}: status {status}, {len(body)} bytes")
        self.pos += n
        self.fetched += n
        return body


def _pypi(distribution: str) -> dict:
    status, body = hub._http_get(f"https://pypi.org/pypi/{distribution}/json", headers={"User-Agent": "aegis-tensor"})
    if status != 200:
        raise OSError(f"{distribution}: PyPI status {status}")
    return json.loads(body)


def _key(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def releases(distribution: str) -> list[dict]:
    """The wheel read for each chosen release: the smallest, any platform."""
    info = _pypi(distribution)
    chosen: dict[tuple[int, ...], tuple[str, dict]] = {}
    for version, files in info["releases"].items():
        wheels = [f for f in files if f["packagetype"] == "bdist_wheel" and not f.get("yanked")]
        if not _STABLE.fullmatch(version) or not wheels:
            continue
        if min(f["upload_time_iso_8601"] for f in wheels) < RELEASES_SINCE and version != info["info"]["version"]:
            continue
        minor = _key(version)[:2]
        if minor not in chosen or _key(version) > _key(chosen[minor][0]):
            chosen[minor] = (version, min(wheels, key=lambda f: f["size"]))
    return [
        {"version": v, "wheel": w["filename"], "url": w["url"], "size": w["size"], "sha256": w["digests"]["sha256"]}
        for v, w in sorted(chosen.values(), key=lambda pair: _key(pair[0]))
    ]


def _module(member: str) -> str | None:
    if ".dist-info/" in member or ".data/" in member or not member.endswith(".py"):
        return None
    parts = member[:-3].split("/")
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts) if parts else None


def defined_names(source: bytes) -> list[str]:
    """Classes and functions a module defines at its top level, read with ast and never run."""
    tree = ast.parse(source)
    return sorted(
        node.name for node in tree.body if isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef)
    )


def is_candidate(module: str, prefixes: tuple[str, ...]) -> bool:
    return (module + ".").startswith(prefixes) and any(strict_part(p) for p in module.split(".")[1:])


def inventory(distribution: str, release: dict) -> dict:
    remote = RangeFile(release["url"], release["size"])
    with zipfile.ZipFile(remote) as wheel:
        members = {m: _module(m) for m in wheel.namelist()}
        modules = {m for m in members.values() if m}
        candidates = {}
        for member, module in sorted(members.items()):
            if module and is_candidate(module, DISTRIBUTIONS[distribution]):
                info = wheel.getinfo(member)
                if info.file_size > MAX_SOURCE_BYTES:
                    raise OSError(f"{member}: {info.file_size} bytes, over the source limit")
                candidates[module] = defined_names(wheel.read(member))
    return {
        **{k: release[k] for k in ("version", "wheel", "size", "sha256")},
        "modules": len(modules),
        "bytes_read": remote.fetched,
        "candidates": candidates,
    }


def collect() -> dict:
    jobs = [(d, r) for d in DISTRIBUTIONS for r in releases(d)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        reads = list(pool.map(lambda job: inventory(*job), jobs))
    packages: dict[str, list[dict]] = {d: [] for d in DISTRIBUTIONS}
    targets: dict[str, list[str]] = {}
    for (distribution, _), read in zip(jobs, reads, strict=True):
        packages[distribution].append({k: v for k, v in read.items() if k != "candidates"})
        for module, names in read["candidates"].items():
            for name in names:
                targets.setdefault(f"{module}.{name}", []).append(f"{distribution} {read['version']}")
    rows = []
    for target, seen in sorted(targets.items()):
        verdict, reason = REVIEWED.get(target, ("unreviewed", "no verdict yet: stays critical"))
        rows.append({"target": target, "verdict": verdict, "reason": reason, "releases": seen})
    stale = sorted(set(REVIEWED) - set(targets))
    return {"releases_since": RELEASES_SINCE, "packages": packages, "targets": rows, "reviewed_not_found": stale}


def cleared(results: dict) -> set[str]:
    return {row["target"] for row in results["targets"] if row["verdict"] == "clear"}


def dangerous(results: dict) -> dict[str, str]:
    return {row["target"]: row["reason"] for row in results["targets"] if row["verdict"] == "dangerous"}


def report(results: dict) -> str:
    packages = results["packages"]
    reads = sum(len(v) for v in packages.values())
    lines = [
        "# Real module paths the config-target rule clears",
        "",
        "Generated by `benchmarks/module_inventory.py`; the data is in `benchmarks/results/module_inventory.json`.",
        "",
        "AEGIS-I001 flags a config target when a later part of its dotted name is a dangerous module, because",
        "`nemo.core.classes.common.os.system` reaches `os` through a module that imported it. A few real",
        "submodules under the allowed prefixes have such a name. This inventory lists them from the published",
        "wheels, read in place over HTTP range requests without installing or importing anything, together",
        "with the classes and functions each one defines in its own source (parsed, never run). Each was",
        "reviewed: a cleared target passes like any allowed one, a dangerous one is critical with its reason,",
        "and any other target with a flagged part stays critical.",
        "",
        f"{reads} wheels were read: per package, the newest stable release of each minor version uploaded",
        f"since {results['releases_since']}, plus the newest release.",
        "",
        "| Package | Releases read | Module paths in the newest |",
        "| --- | --- | --- |",
    ]
    for distribution, rows in packages.items():
        versions = ", ".join(row["version"] for row in rows)
        lines.append(f"| {distribution} | {versions} | {rows[-1]['modules'] if rows else 0} |")
    lines += ["", "| Target | Verdict | Why | Releases |", "| --- | --- | --- | --- |"]
    for row in results["targets"]:
        first, last = row["releases"][0], row["releases"][-1]
        span = first if first == last else f"{first} to {last.split(' ', 1)[1]}"
        lines.append(f"| `{row['target']}` | {row['verdict']} | {row['reason']} | {span} ({len(row['releases'])}) |")
    if results["reviewed_not_found"]:
        lines += ["", "Reviewed but not found in any release read: " + ", ".join(results["reviewed_not_found"])]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--report-only", action="store_true", help="rewrite the report from the saved results")
    args = parser.parse_args()
    if args.report_only:
        results = json.loads(RESULTS_PATH.read_text())
    else:
        results = collect()
        RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n")
    REPORT_PATH.write_text(report(results))
    unreviewed = [row["target"] for row in results["targets"] if row["verdict"] == "unreviewed"]
    print(f"wrote {REPORT_PATH.relative_to(ROOT)}; {len(unreviewed)} unreviewed", file=sys.stderr)
    for target in unreviewed:
        print(f"  unreviewed: {target}", file=sys.stderr)


if __name__ == "__main__":
    main()

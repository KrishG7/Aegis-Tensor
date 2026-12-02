"""Run picklescan, ModelScan and Fickling on every file of a corpus and print their verdicts as JSON.

Run by benchmarks/comparison.py with a separate Python that has those tools installed
(ModelScan has no release for Python 3.13 or newer):

    <tools-python> benchmarks/comparison_tools.py <corpus-dir> <manifest.json> <output.json>

Every tool is static: none of them unpickles the file. "flagged" means the tool reported at
least one issue; "error" means it could not check the file and reported no issue.
"""

from __future__ import annotations

import contextlib
import json
import subprocess
import sys
import tempfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def run_picklescan(path: Path) -> dict:
    from picklescan.scanner import scan_file_path

    try:
        result = scan_file_path(str(path))
    except Exception as error:  # a crash on a crafted file is a miss, recorded as such
        return {"flagged": False, "error": f"{type(error).__name__}: {error}"[:200]}
    flagged = bool(result.issues_count or result.infected_files)
    return {"flagged": flagged, "error": "scan error" if result.scan_err and not flagged else None}


def run_modelscan(path: Path) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "report.json"
        done = subprocess.run(  # noqa: S603 - fixed argv
            [str(Path(sys.executable).parent / "modelscan"), "-p", str(path), "-r", "json", "-o", str(out)],
            capture_output=True,
            text=True,
            timeout=600,
        )
        if not out.exists():
            return {"flagged": False, "error": f"exit {done.returncode}: {done.stderr.strip()[-200:]}"}
        report = json.loads(out.read_text())
    issues = report.get("issues") or []
    errors = report.get("errors") or []
    skipped = (report.get("summary") or {}).get("skipped", {}).get("total_skipped", 0)
    error = None
    if not issues and errors:
        error = "; ".join(str(e.get("description", e))[:120] for e in errors)[:200]
    elif not issues and skipped:
        error = "file skipped: format not supported"
    return {"flagged": bool(issues), "error": error}


def run_fickling(path: Path) -> dict:
    """Fickling's documented checks: `is_likely_safe` (what `fickling --check-safety` runs) for a
    pickle, and its PyTorch wrapper (the `fickling[torch]` extra) for a zip checkpoint."""
    import fickling

    try:
        if path.read_bytes()[:4] == b"PK\x03\x04":
            from fickling.analysis import Severity, check_safety
            from fickling.pytorch import PyTorchModelWrapper

            severity = check_safety(PyTorchModelWrapper(str(path)).pickled).severity
            return {"flagged": severity != Severity.LIKELY_SAFE, "error": None}
        return {"flagged": not fickling.is_likely_safe(str(path)), "error": None}
    except Exception as error:
        return {"flagged": False, "error": f"{type(error).__name__}: {error}"[:200]}


TOOLS = {"picklescan": run_picklescan, "modelscan": run_modelscan, "fickling": run_fickling}


def _safe(run, path: Path) -> dict:
    try:
        return run(path)
    except Exception as error:  # a tool crashing on a crafted file has not flagged it
        return {"flagged": False, "error": f"{type(error).__name__}: {error}"[:200]}


def main() -> int:
    corpus, manifest = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())
    installed = {}
    for name in TOOLS:
        with contextlib.suppress(PackageNotFoundError):  # this Python may run only some of the tools
            installed[name] = version(name)
    results = {"versions": installed, "python": sys.version.split()[0], "files": {}}
    for sample in manifest:
        path = corpus / sample["file"]
        results["files"][sample["id"]] = {
            name: (_safe(run, path) if name in installed else {"flagged": False, "error": "not installed"})
            for name, run in TOOLS.items()
        }
    # Written to a file: TensorFlow and PyTorch print to stdout when ModelScan and Fickling load them.
    Path(sys.argv[3]).write_text(json.dumps(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

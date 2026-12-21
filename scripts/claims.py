"""Claims register: render the README's claims section and check it against the evidence.

    python scripts/claims.py            # report problems; exit 1 if any
    python scripts/claims.py --write    # refresh benchmark values in docs/claims.json and the README section

Sources of truth:
  * docs/claims.json: claim IDs and wording. Benchmark claims have a `values` dict.
  * tests marked @pytest.mark.claim("<id>", ...): the evidence for each claim.
  * benchmarks/results/*.json: the evidence for benchmark claims, with the rules
    fingerprint each result was produced under (benchmarks/fingerprint.py).

tests/test_claims.py runs check() in CI, so a claim without passing evidence fails the build.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REGISTER = ROOT / "docs" / "claims.json"
README = ROOT / "README.md"
TESTS = ROOT / "tests"
START, END = "<!-- claims:start -->", "<!-- claims:end -->"
REPO_URL = "https://github.com/KrishG7/Aegis-Tensor/blob/main"


def load_register() -> list[dict]:
    return json.loads(REGISTER.read_text())["claims"]


def collect_markers() -> dict[str, list[tuple[str, str, int]]]:
    """claim id -> [(test file, test name, line)] from @pytest.mark.claim decorators."""
    found: dict[str, list[tuple[str, str, int]]] = {}
    for path in sorted(TESTS.glob("test_*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                continue
            for decorator in node.decorator_list:
                if (
                    isinstance(decorator, ast.Call)
                    and isinstance(decorator.func, ast.Attribute)
                    and decorator.func.attr == "claim"
                ):
                    for arg in decorator.args:
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                            rel = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.name
                            found.setdefault(arg.value, []).append((rel, node.name, node.lineno))
    return found


# --- Benchmark values --------------------------------------------------------------


def _import_benchmark(name: str):
    sys.path.insert(0, str(ROOT))
    import importlib

    return importlib.import_module(f"benchmarks.{name}")


def calibration_values() -> tuple[dict, list[str]]:
    calibrate = _import_benchmark("calibrate")
    fingerprint = _import_benchmark("fingerprint")
    results = json.loads(calibrate.RESULTS_PATH.read_text(encoding="utf-8"))
    lock = json.loads(calibrate.LOCK_PATH.read_text(encoding="utf-8")) if calibrate.LOCK_PATH.exists() else {}
    numbers = calibrate.summary(results, lock=lock)
    current = fingerprint.scan_fingerprint()
    problems = []
    if numbers["unresolved_total"]:
        problems.append(
            f"calibration has {numbers['unresolved_total']} unresolved repo(s) or file(s): re-run "
            "benchmarks/calibrate.py until every pinned model resolves, so C10 covers the whole lock"
        )
    for group in ("safetensors", "mlx", "gguf", "templates"):
        stale = [f for f in numbers[group]["fingerprints"] if f != current]
        if stale:
            problems.append(
                f"calibration {group} results were produced under rules {stale}, current rules are "
                f"{current}: re-run benchmarks/calibrate.py"
            )
    values = {
        "safetensors_flagged": numbers["safetensors"]["flagged"],
        "safetensors_models": numbers["safetensors"]["models"],
        "mlx_flagged": numbers["mlx"]["flagged"],
        "mlx_models": numbers["mlx"]["models"],
        "gguf_flagged": numbers["gguf"]["flagged"],
        "gguf_models": numbers["gguf"]["models"],
        "template_flagged": numbers["templates"]["flagged_files"],
        "template_files": numbers["templates"]["files"],
    }
    return values, problems


def disarm_values() -> tuple[dict, list[str]]:
    impact = _import_benchmark("disarm_impact")
    fingerprint = _import_benchmark("fingerprint")
    from aegis.disarm import DEFAULT_LOW_BITS, default_width

    results = {r["task"]: r for r in json.loads(impact.RESULTS_PATH.read_text(encoding="utf-8"))}
    current = fingerprint.disarm_fingerprint()
    keys = dict(zip(["vit", "bert", "gpt2", "gpt2_f16", "qwen"], impact.TASK_LABELS, strict=True))
    values, problems = {}, []
    for key, label in keys.items():
        task = results.get(label)
        if task is None:
            problems.append(f"disarm benchmark has no result for {label!r}")
            continue
        if task.get("fingerprint") != current:
            problems.append(
                f"disarm result {label!r} was produced under disarm code {task.get('fingerprint')}, "
                f"current is {current}: re-run benchmarks/disarm_impact.py"
            )
        width = default_width(task["dtype"], DEFAULT_LOW_BITS)
        rows = {row["low_bits"]: row for row in task["rows"]}
        metric = next(k for k in task["rows"][0] if k not in ("low_bits", "safe", "bound", "seconds"))
        if width not in rows:
            problems.append(f"disarm result {label!r} has no row at the default width {width}")
            continue
        values[key] = f"{rows[width][metric] - rows[0][metric]:+.2f}"
    return values, problems


def performance_values() -> tuple[dict, list[str]]:
    """C34 from benchmarks/results/performance.json, stale if the scan code changed since."""
    performance = _import_benchmark("performance")
    fingerprint = _import_benchmark("fingerprint")
    problems: list[str] = []
    if not performance.RESULTS_PATH.exists():
        return {}, ["performance benchmark has no results: run benchmarks/performance.py"]
    results = json.loads(performance.RESULTS_PATH.read_text())
    current = fingerprint.scan_fingerprint()
    if results.get("fingerprint") != current:
        problems.append(
            f"performance results were produced under rules {results.get('fingerprint')}, current is "
            f"{current}: re-run benchmarks/performance.py"
        )
    models = {row["repo"]: row for row in results.get("real_models", [])}
    hubs = {row["repo"]: row for row in results.get("hub_repos", [])}
    whisper = models.get("mlx-community/whisper-large-v3-turbo")
    q7, q72 = hubs.get("Qwen/Qwen2.5-7B-Instruct"), hubs.get("Qwen/Qwen2.5-72B-Instruct")
    if whisper is None or q7 is None or q72 is None:
        return {}, [*problems, "performance results lack the real-model or hf:// runs: run benchmarks/performance.py"]
    m, syn = results["machine"], results["synthetic"]
    small, large = syn["sizes"][0], syn["sizes"][-1]
    values = {
        "machine": f"{m['cpu']} ({m['cores']} cores, {m['memory_gib']} GiB)",
        "small_gb": f"{small['bytes'] / 1e9:.2f}",
        "large_gb": f"{large['bytes'] / 1e9:.1f}",
        "mem_small": f"{small['cli_footprint_mb']:.0f}",
        "mem_large": f"{large['cli_footprint_mb']:.0f}",
        "w_gb": f"{whisper['bytes'] / 1e9:.2f}",
        "w_tensors": str(whisper["tensors"]),
        "w_seconds": f"{whisper['cli_seconds']:.1f}",
        "q7_gb": f"{q7['repo_model_bytes'] / 1e9:.1f}",
        "q7_kb": f"{q7['bytes_fetched'] / 1e3:.0f}",
        "q72_gb": f"{q72['repo_model_bytes'] / 1e9:.0f}",
        "q72_kb": f"{q72['bytes_fetched'] / 1e3:.0f}",
        "speedup": f"{syn['threads']['speedup']:.1f}",
        "cores": str(syn["threads"]["cores"]),
        "startup": f"{syn['startup']['cli_seconds']:.2f}",
    }
    return values, problems


def comparison_values() -> tuple[dict, list[str]]:
    """C35 from benchmarks/results/comparison.json. The Aegis column is re-checked against a fresh
    run by its claim test; the other tools' columns are pinned to the versions in the results."""
    comparison = _import_benchmark("comparison")
    if not comparison.RESULTS_PATH.exists():
        return {}, ["comparison benchmark has no results: run benchmarks/comparison.py"]
    totals = comparison.summary(json.loads(comparison.RESULTS_PATH.read_text()))

    def share(tool: str, category: str) -> str:
        cell = totals[tool][category]
        return f"{cell['flagged']} of {cell['total']}"

    return {
        "aegis_all": share("aegis", "all_malicious"),
        "aegis_pickle": share("aegis", "pickle"),
        "picklescan": share("picklescan", "pickle"),
        "modelscan": share("modelscan", "pickle"),
        "fickling": share("fickling", "pickle"),
        "aegis_clean": share("aegis", "clean"),
    }, []


def public_corpus_values() -> tuple[dict, list[str]]:
    """C37 from benchmarks/results/public_corpus.json, stale if the detection code changed since.
    The other tools' columns are pinned to the versions in the results."""
    public_corpus = _import_benchmark("public_corpus")
    fingerprint = _import_benchmark("fingerprint")
    if not public_corpus.RESULTS_PATH.exists():
        return {}, ["public-corpus benchmark has no results: run benchmarks/public_corpus.py"]
    results = json.loads(public_corpus.RESULTS_PATH.read_text())
    problems = []
    current = fingerprint.detection_fingerprint()
    if results.get("fingerprint") != current:
        problems.append(
            f"public-corpus results were produced under detection code {results.get('fingerprint')}, "
            f"current is {current}: re-run benchmarks/public_corpus.py"
        )
    totals = public_corpus.summary(results)

    def share(tool: str, label: str = "malicious") -> str:
        cell = totals[tool]["all"][label]
        return f"{cell['flagged']} of {cell['total']}"

    samples = results["samples"]
    return {
        "samples": str(sum(s["corpus"] in public_corpus.SOURCES for s in samples)),
        "rebuilds": str(sum(s["corpus"] not in public_corpus.SOURCES for s in samples)),
        "aegis": share("aegis"),
        "picklescan": share("picklescan"),
        "modelscan": share("modelscan"),
        "fickling": share("fickling"),
        "aegis_benign": share("aegis", "benign"),
    }, problems


BENCHMARK_VALUES = {
    "C10": calibration_values,
    "C11": disarm_values,
    "C34": performance_values,
    "C35": comparison_values,
    "C37": public_corpus_values,
}


# --- Rendering and checks ----------------------------------------------------------


def render_section(claims: list[dict], markers: dict) -> str:
    lines = [START, "", "| ID | Claim | Evidence |", "|---|---|---|"]
    for kind_label, kinds in (("claim", (None, "benchmark")), ("limit", ("limit",))):
        for claim in claims:
            if claim.get("kind") not in kinds:
                continue
            if claim.get("status") == "pending":
                text = (
                    f"_Pending: not claimed until its benchmark has run under the current code "
                    f"(see [{Path(claim['benchmark']).name}]({claim['benchmark']}))._"
                )
            else:
                text = claim["text"].format(**claim.get("values", {}))
            if claim.get("platform"):
                text += f" _(platform: {claim['platform']})_"
            evidence = []
            if claim.get("benchmark"):
                evidence.append(f"[{Path(claim['benchmark']).name}]({claim['benchmark']})")
            for file, name, _line in markers.get(claim["id"], []):
                evidence.append(f"[`{name}`]({file})")
            prefix = "**Known limit:** " if kind_label == "limit" else ""
            lines.append(f"| {claim['id']} | {prefix}{text} | {'<br>'.join(evidence)} |")
    lines += ["", END]
    return "\n".join(lines)


def check(write: bool = False, benchmarks: bool = True) -> list[str]:
    """Problems with the register, its evidence and the README section. ``benchmarks=False``
    skips re-deriving benchmark values (checked separately by their own claim tests).

    A benchmark claim with ``"status": "pending"`` is rendered as pending and claims nothing;
    ``--write`` clears the status once the results are current."""
    register = json.loads(REGISTER.read_text(encoding="utf-8"))
    claims = register["claims"]
    markers = collect_markers()
    problems = []
    ids = [c["id"] for c in claims]
    if len(ids) != len(set(ids)):
        problems.append("duplicate claim IDs in docs/claims.json")
    for claim in claims:
        if not markers.get(claim["id"]):
            problems.append(f"{claim['id']} has no test marked @pytest.mark.claim({claim['id']!r})")
    for claim_id in sorted(set(markers) - set(ids)):
        problems.append(f"tests mark claim {claim_id}, which is not in docs/claims.json")
    for claim in claims:
        if claim.get("kind") == "benchmark" and (benchmarks or write):
            values, stale = BENCHMARK_VALUES[claim["id"]]()
            if write:
                claim["values"] = values
                if stale:
                    claim["status"] = "pending"
                else:
                    claim.pop("status", None)
            if claim.get("status") == "pending":
                continue  # shown as pending in the README; nothing is claimed yet
            problems += stale
            if not write and claim.get("values") != values:
                problems.append(
                    f"{claim['id']} states {claim.get('values')}, but the results give {values}: "
                    "run `python scripts/claims.py --write`"
                )
    if write:
        REGISTER.write_text(json.dumps(register, indent=2, ensure_ascii=False) + "\n")
    section = render_section(claims, markers)
    readme = README.read_text()
    if START not in readme or END not in readme:
        problems.append("README.md has no claims section markers")
    else:
        current = readme[readme.index(START) : readme.index(END) + len(END)]
        if current != section:
            if write:
                README.write_text(readme.replace(current, section))
            else:
                problems.append("README claims section is out of date: run `python scripts/claims.py --write`")
    return problems


if __name__ == "__main__":
    found = check(write="--write" in sys.argv)
    for problem in found:
        print(f"- {problem}")
    sys.exit(1 if found else 0)

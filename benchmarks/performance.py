"""Performance benchmark: how fast `aegis scan` reads model files, and how much memory it needs.

Measured on the machine it runs on, which the results record:

* synthetic safetensors files of 0.25 to 4 GiB (bfloat16 and float32 weights shaped like a
  transformer's): end-to-end `aegis scan` wall time and peak memory, each run in a fresh
  process (median of three, warm page cache), plus the time of the Rust scan alone;
* the multi-core speedup of the Rust core: the same scan with one thread and with all cores;
* real public models, pinned by commit, scanned file by file (read from the local Hugging Face
  cache when they are there, otherwise downloaded and deleted after the scan);
* `aegis scan hf://` on large repositories (7B and 72B): bytes downloaded against repository size;
* `aegis disarm` on the 1 GiB file.

Usage:
    python benchmarks/performance.py                   # everything (downloads only real models not cached)
    python benchmarks/performance.py --synthetic-only  # no network; keeps real-model results of the same rules
    python benchmarks/performance.py --report-only     # rebuild docs/performance.md from results

Downloaded files are deleted as soon as they are scanned, so the disk needs room for one file.
Files already in the user's Hugging Face cache are read there and never deleted.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from benchmarks.fingerprint import scan_fingerprint  # noqa: E402

RESULTS_PATH = ROOT / "benchmarks" / "results" / "performance.json"
REPORT_PATH = ROOT / "docs" / "performance.md"
CACHE = ROOT / "benchmarks" / ".hf-cache-performance"

GIB = 1 << 30
SYNTHETIC_SIZES_GIB = (0.25, 0.5, 1.0, 2.0, 4.0)
TENSOR_BYTES = 32 << 20  # 32 MiB per large tensor, like a 4096 x 4096 bfloat16 projection
RUNS = 3

# (repo, commit, files) scanned locally. Pinned so the run can be repeated exactly.
REAL_MODELS = [
    ("mlx-community/whisper-large-v3-turbo", "a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb", ["weights.safetensors"]),
    ("mlx-community/Kokoro-82M-bf16", "a71e4d38b236d968966a2002c4c895dbd12b1c3c", ["kokoro-v1_0.safetensors"]),
    ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41", ["model.safetensors"]),
]

# Repositories checked with `aegis scan hf://` only: too large to download for this benchmark,
# which is the case `hf://` is for.
HUB_REPOS = [
    ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"),
    ("bartowski/Qwen2.5-7B-Instruct-GGUF", "8911e8a47f92bac19d6f5c64a2e2095bd2f7d031"),
    ("Qwen/Qwen2.5-72B-Instruct", "495f39366efef23836d0cfae4fbe635880d2be31"),
]


# --- Machine -------------------------------------------------------------------------


def _sysctl(name: str) -> str | None:
    try:
        out = subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, check=True)  # noqa: S603, S607
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def machine() -> dict:
    """CPU, cores, memory and software versions, so every number can be read against them."""
    cpu = _sysctl("machdep.cpu.brand_string") or platform.processor() or platform.machine()
    memory = _sysctl("hw.memsize")
    if memory is None and Path("/proc/meminfo").exists():
        kib = next(
            line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemTotal")
        )
        memory = str(int(kib) * 1024)
        model = [line for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")]
        cpu = model[0].split(":", 1)[1].strip() if model else cpu
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],  # noqa: S607 - git from PATH, like every developer tool
        capture_output=True,
        text=True,
        cwd=ROOT,
    ).stdout.strip()
    return {
        "cpu": cpu,
        "cores": os.cpu_count(),
        "performance_cores": int(_sysctl("hw.perflevel0.physicalcpu") or 0) or None,
        "memory_gib": round(int(memory) / 2**30) if memory else None,
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "commit": commit,
    }


# --- Synthetic models ----------------------------------------------------------------


def _weights(seed: int, count: int, dtype: str) -> bytes:
    import numpy as np

    values = np.random.default_rng(seed).normal(0.0, 0.02, count).astype(np.float32)
    if dtype == "BF16":
        return (values.view(np.uint32) >> 16).astype(np.uint16).tobytes()
    return values.tobytes()


def write_synthetic(path: Path, size_bytes: int) -> int:
    """A safetensors file of about `size_bytes`: 32 MiB bfloat16 and float32 weight tensors
    (three bfloat16 to one float32, cycling through eight distinct blobs per dtype) plus small
    float32 norm vectors. Written blob by blob, so memory stays at one tensor. Returns the tensor count."""
    blobs = {
        dtype: [_weights(seed, TENSOR_BYTES // width, dtype) for seed in range(8)]
        for dtype, width in (("BF16", 2), ("F32", 4))
    }
    norm = _weights(99, 4096, "F32")
    layout, offset, index = [], 0, 0
    while offset < size_bytes:
        dtype = "F32" if index % 4 == 3 else "BF16"
        width = 4 if dtype == "F32" else 2
        layout.append((f"layers.{index}.weight", dtype, [TENSOR_BYTES // width], blobs[dtype][index % 8]))
        layout.append((f"layers.{index}.norm", "F32", [4096], norm))
        offset += TENSOR_BYTES + len(norm)
        index += 1
    header, offset = {}, 0
    for name, dtype, shape, blob in layout:
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(blob)]}
        offset += len(blob)
    head = json.dumps(header, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 8)
    with open(path, "wb") as handle:
        handle.write(struct.pack("<Q", len(head)) + head)
        for _, _, _, blob in layout:
            handle.write(blob)
    return len(layout)


# --- Measuring -----------------------------------------------------------------------


def _max_rss_bytes(usage) -> int:
    # ru_maxrss is bytes on macOS and KiB on Linux.
    return int(usage.ru_maxrss if sys.platform == "darwin" else usage.ru_maxrss * 1024)


# Memory is reported two ways. Resident memory (RSS) counts the pages of the memory-mapped model
# file, which are clean page cache the OS can drop at any time. Peak memory footprint (macOS,
# from `/usr/bin/time -l`) leaves those out: it is what the process itself needs, and what
# Activity Monitor shows as "Memory". Elsewhere only RSS is available.
TIME_L = "/usr/bin/time"
FOOTPRINT = sys.platform == "darwin" and Path(TIME_L).exists()


def run_measured(argv: list[str], env: dict | None = None) -> dict:
    """Run a command in a fresh process: wall time, peak RSS, peak memory footprint (macOS; RSS
    elsewhere), exit code and stdout."""
    environment = {**os.environ, **(env or {})}
    started = time.perf_counter()
    if FOOTPRINT:
        done = subprocess.run([TIME_L, "-l", *argv], capture_output=True, env=environment)  # noqa: S603
        elapsed = time.perf_counter() - started
        stderr = done.stderr.decode("utf-8", "replace")
        rss = _time_field(stderr, "maximum resident set size")
        return {
            "seconds": elapsed,
            "max_rss_bytes": rss,
            "footprint_bytes": _time_field(stderr, "peak memory footprint") or rss,
            "exit_code": done.returncode,
            "stdout": done.stdout.decode("utf-8", "replace"),
        }
    process = subprocess.Popen(  # noqa: S603 - fixed argv built here
        argv, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=environment
    )
    if process.stdout is None:
        raise RuntimeError("no stdout pipe")
    output = process.stdout.read()
    _, status, usage = os.wait4(process.pid, 0)
    elapsed = time.perf_counter() - started
    process.stdout.close()
    rss = _max_rss_bytes(usage)
    return {
        "seconds": elapsed,
        "max_rss_bytes": rss,
        "footprint_bytes": rss,
        "exit_code": os.waitstatus_to_exitcode(status),
        "stdout": output.decode("utf-8", "replace"),
    }


def _time_field(stderr: str, label: str) -> int:
    """A counter from `/usr/bin/time -l` output, such as "peak memory footprint"."""
    for line in stderr.splitlines():
        if line.strip().endswith(label):
            return int(line.split()[0])
    return 0


def cli_scan(paths: list[Path]) -> dict:
    return run_measured(
        [sys.executable, "-m", "aegis.cli", "scan", *map(str, paths), "--format", "json", "--engines", "none"]
    )


CORE_SCAN = """
import json, sys, time
from aegis import scan_safetensors
from aegis.thresholds import DEFAULT_THRESHOLDS as t
started = time.perf_counter()
results = scan_safetensors(sys.argv[1], t["entropy"], t["exponent"], t["plane"],
                           exponent_f16_entropy_threshold=t["exponent_f16"],
                           packed_entropy_thresholds=t["packed_entropy"])
print(json.dumps({"core_seconds": time.perf_counter() - started, "tensors": len(results)}))
"""


def core_scan(path: Path, threads: int | None = None) -> dict:
    """The Rust scan alone (no CLI, findings or report), in a fresh process."""
    env = {"RAYON_NUM_THREADS": str(threads)} if threads else None
    run = run_measured([sys.executable, "-c", CORE_SCAN, str(path)], env=env)
    return {
        **json.loads(run["stdout"]),
        "max_rss_bytes": run["max_rss_bytes"],
        "footprint_bytes": run["footprint_bytes"],
    }


def _median_run(measure, runs: int = RUNS) -> dict:
    samples = [measure() for _ in range(runs)]
    keys = [k for k, v in samples[0].items() if isinstance(v, (int, float)) and not isinstance(v, bool)]
    merged = {k: statistics.median(s[k] for s in samples) for k in keys}
    merged["runs"] = runs
    return merged


def _findings(stdout: str) -> int:
    try:
        return sum(len(f["findings"]) for f in json.loads(stdout)["files"])
    except (ValueError, KeyError, TypeError):
        return -1


def bench_synthetic(workdir: Path) -> dict:
    tiny = workdir / "tiny.safetensors"
    write_synthetic(tiny, 1)
    baseline = _median_run(lambda: cli_scan([tiny]))
    imports = _median_run(lambda: run_measured([sys.executable, "-c", "import aegis.cli"]))
    with_torch = (
        _median_run(lambda: run_measured([sys.executable, "-c", "import aegis.cli, torch"]))
        if importlib.util.find_spec("torch")
        else None
    )
    rows = []
    for gib in SYNTHETIC_SIZES_GIB:
        path = workdir / f"synthetic-{gib}g.safetensors"
        tensors = write_synthetic(path, int(gib * GIB))
        size = path.stat().st_size
        cli_scan([path])  # warm the page cache
        cli = _median_run(lambda path=path: cli_scan([path]))
        core = _median_run(lambda path=path: core_scan(path))
        rows.append(
            {
                "gib": gib,
                "bytes": size,
                "tensors": tensors,
                "cli_seconds": round(cli["seconds"], 3),
                "cli_footprint_mb": round(cli["footprint_bytes"] / 1e6, 1),
                "cli_max_rss_mb": round(cli["max_rss_bytes"] / 1e6, 1),
                "core_seconds": round(core["core_seconds"], 3),
                "core_footprint_mb": round(core["footprint_bytes"] / 1e6, 1),
                "core_gb_per_s": round(size / 1e9 / core["core_seconds"], 2),
                "findings": _findings(cli_scan([path])["stdout"]),
            }
        )
        print(
            f"  {gib:>5} GiB: aegis scan {cli['seconds']:.2f}s, footprint {cli['footprint_bytes'] / 1e6:.0f} MB "
            f"(RSS {cli['max_rss_bytes'] / 1e6:.0f} MB); core {rows[-1]['core_gb_per_s']} GB/s"
        )
        if gib == 1.0:
            disarm = bench_disarm(path, workdir)
        if gib == 2.0:
            threads = bench_threads(path)
        if gib != max(SYNTHETIC_SIZES_GIB):
            path.unlink()
    path.unlink()
    return {
        "startup": {
            "cli_seconds": round(baseline["seconds"], 3),
            "cli_footprint_mb": round(baseline["footprint_bytes"] / 1e6, 1),
            "import_seconds": round(imports["seconds"], 3),
            "import_footprint_mb": round(imports["footprint_bytes"] / 1e6, 1),
            "import_with_torch_seconds": round(with_torch["seconds"], 3) if with_torch else None,
            "import_with_torch_footprint_mb": round(with_torch["footprint_bytes"] / 1e6, 1) if with_torch else None,
        },
        "sizes": rows,
        "threads": threads,
        "disarm": disarm,
    }


def bench_threads(path: Path) -> dict:
    one = _median_run(lambda: core_scan(path, threads=1))
    every = _median_run(lambda: core_scan(path))
    return {
        "file_bytes": path.stat().st_size,
        "one_thread_seconds": round(one["core_seconds"], 3),
        "all_cores_seconds": round(every["core_seconds"], 3),
        "cores": os.cpu_count(),
        "speedup": round(one["core_seconds"] / every["core_seconds"], 2),
    }


def bench_disarm(path: Path, workdir: Path) -> dict:
    out = workdir / "disarmed.safetensors"

    def once() -> dict:
        out.unlink(missing_ok=True)
        return run_measured([sys.executable, "-m", "aegis.cli", "disarm", str(path), str(out)])

    run = _median_run(once)
    out.unlink(missing_ok=True)
    size = path.stat().st_size
    return {
        "file_bytes": size,
        "seconds": round(run["seconds"], 3),
        "gb_per_s": round(size / 1e9 / run["seconds"], 2),
        "footprint_mb": round(run["footprint_bytes"] / 1e6, 1),
    }


# --- Real models ---------------------------------------------------------------------


def _local_file(repo: str, name: str, sha: str) -> tuple[Path, bool]:
    """(path, downloaded): the user's cached copy if there is one, otherwise a fresh download."""
    from huggingface_hub import hf_hub_download, try_to_load_from_cache

    cached = try_to_load_from_cache(repo, name, revision=sha)
    if isinstance(cached, str):
        return Path(cached), False
    return Path(hf_hub_download(repo, name, revision=sha, cache_dir=str(CACHE))), True


def _repo_model_bytes(repo: str, sha: str) -> int:
    from huggingface_hub import HfApi

    from aegis.hub import ALL_MODEL_EXTENSIONS

    siblings = HfApi().model_info(repo, revision=sha, files_metadata=True).siblings
    return sum(s.size or 0 for s in siblings if s.rfilename.lower().endswith(ALL_MODEL_EXTENSIONS))


def bench_real_models() -> list[dict]:
    rows = []
    for repo, sha, files in REAL_MODELS:
        per_file = []
        for name in files:
            local, downloaded = _local_file(repo, name, sha)
            size = local.stat().st_size
            cli_scan([local])  # warm the page cache
            run = _median_run(lambda local=local: cli_scan([local]))
            done = cli_scan([local])
            per_file.append(
                {
                    "file": name,
                    "bytes": size,
                    "tensors": _tensor_count(done["stdout"]),
                    "cli_seconds": round(run["seconds"], 2),
                    "cli_footprint_mb": round(run["footprint_bytes"] / 1e6, 1),
                    "findings": _findings(done["stdout"]),
                }
            )
            print(f"  {repo}/{name}: {run['seconds']:.2f}s, {run['footprint_bytes'] / 1e6:.0f} MB")
            if downloaded:
                shutil.rmtree(CACHE, ignore_errors=True)
        rows.append(
            {
                "repo": repo,
                "sha": sha,
                "files": per_file,
                "bytes": sum(f["bytes"] for f in per_file),
                "tensors": sum(f["tensors"] for f in per_file),
                "cli_seconds": round(sum(f["cli_seconds"] for f in per_file), 2),
                "cli_footprint_mb": max(f["cli_footprint_mb"] for f in per_file),
                "findings": sum(f["findings"] for f in per_file),
            }
        )
    return rows


def bench_hub_repos() -> list[dict]:
    rows = []
    for repo, sha in HUB_REPOS:
        total = _repo_model_bytes(repo, sha)
        hub = bench_hub(repo, sha, total)
        print(f"  hf://{repo}: {hub['bytes_fetched'] / 1e3:.0f} KB of {total / 1e9:.1f} GB")
        rows.append({"repo": repo, "sha": sha, "repo_model_bytes": total, **hub})
    return rows


def _tensor_count(stdout: str) -> int:
    try:
        return sum(len(f.get("tensors") or []) for f in json.loads(stdout)["files"])
    except (ValueError, KeyError, TypeError):
        return -1


def bench_hub(repo: str, sha: str, repo_model_bytes: int) -> dict:
    """`aegis scan hf://repo@sha` in process, counting every byte the Hub sends back. It checks
    every model file in the repository, so the share is of all of them."""
    import aegis.hub as hub

    fetched = {"bytes": 0, "requests": 0}
    real_get = hub._http_get

    def counting_get(*args, **kwargs):
        status, body = real_get(*args, **kwargs)
        fetched["bytes"] += len(body)
        fetched["requests"] += 1
        return status, body

    hub._http_get = counting_get
    try:
        started = time.perf_counter()
        hub.scan_remote_repo(f"hf://{repo}@{sha}")
        seconds = time.perf_counter() - started
    finally:
        hub._http_get = real_get
    return {
        "bytes_fetched": fetched["bytes"],
        "requests": fetched["requests"],
        "seconds": round(seconds, 2),
        "fraction_of_repo": fetched["bytes"] / repo_model_bytes,
    }


# --- Report --------------------------------------------------------------------------


def _gb(n: int) -> str:
    return f"{n / 1e9:.2f} GB"


def write_report(results: dict) -> None:
    m, syn = results["machine"], results["synthetic"]
    lines = [
        "# Performance",
        "",
        "Generated by `benchmarks/performance.py` from `benchmarks/results/performance.json`. Every",
        "number was measured on the machine below, in a fresh process per run (median of "
        f"{RUNS}), with the file already in the page cache.",
        "",
        f"- Machine: {m['cpu']}, {m['cores']} cores"
        + (f" ({m['performance_cores']} performance)" if m.get("performance_cores") else "")
        + f", {m['memory_gib']} GiB memory, {m['os']}, Python {m['python']}",
        f"- Aegis commit `{m['commit']}`; rules fingerprint `{results['fingerprint']}`",
        "",
        "## Scan time and memory against file size",
        "",
        "Synthetic safetensors files of 32 MiB bfloat16 and float32 weight tensors plus small norm",
        "vectors. *aegis scan* is the whole command (start-up, scan, findings, JSON report);",
        "*core* is the Rust scan alone.",
        "",
        "| File | Tensors | aegis scan | Memory (footprint) | Resident incl. mapped file | Core scan "
        "| Core throughput |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in syn["sizes"]:
        lines.append(
            f"| {_gb(row['bytes'])} | {row['tensors']} | {row['cli_seconds']:.2f} s | {row['cli_footprint_mb']:.0f} MB "
            f"| {row['cli_max_rss_mb']:.0f} MB | {row['core_seconds']:.2f} s | {row['core_gb_per_s']:.2f} GB/s |"
        )
    first, last = syn["sizes"][0], syn["sizes"][-1]
    s = syn["startup"]
    lines += [
        "",
        f"**Memory follows the tensor size, not the file size.** From {_gb(first['bytes'])} to "
        f"{_gb(last['bytes'])} ({last['bytes'] / first['bytes']:.0f}x larger) the footprint goes from "
        f"{first['cli_footprint_mb']:.0f} MB to {last['cli_footprint_mb']:.0f} MB. The file is memory-mapped, "
        "so its pages show up in the resident column but are page cache the system can drop at any "
        "time. Most of the footprint is the per-core working buffers: each core holds the tensor it is "
        "analysing.",
        "",
        "Memory footprint is what the process itself needs (macOS `/usr/bin/time -l`, the figure "
        "Activity Monitor shows). On other systems only the resident figure is available.",
        "",
        "## Start-up",
        "",
        f"`aegis scan` on an almost empty file takes {s['cli_seconds']:.2f} s and {s['cli_footprint_mb']:.0f} MB. "
        f"Importing the command alone takes {s['import_seconds']:.2f} s and {s['import_footprint_mb']:.0f} MB.",
    ]
    if s.get("import_with_torch_seconds"):
        lines.append(
            f"PyTorch, which only `aegis fuzz` needs, is not imported by the other commands; importing it "
            f"as well would make that {s['import_with_torch_seconds']:.2f} s and "
            f"{s['import_with_torch_footprint_mb']:.0f} MB."
        )
    lines.append("")
    t = syn["threads"]
    lines += [
        "## Multi-core speedup",
        "",
        f"The Rust core scans tensors in parallel (rayon). On the {_gb(t['file_bytes'])} file: "
        f"{t['one_thread_seconds']:.2f} s on one thread, {t['all_cores_seconds']:.2f} s on all "
        f"{t['cores']} cores, a **{t['speedup']:.1f}x** speedup.",
        "",
    ]
    d = syn["disarm"]
    lines += [
        "## Disarm",
        "",
        f"`aegis disarm` on the {_gb(d['file_bytes'])} file: {d['seconds']:.2f} s "
        f"({d['gb_per_s']:.2f} GB/s), memory footprint {d['footprint_mb']:.0f} MB, including writing the new file.",
        "",
    ]
    if results.get("real_models"):
        lines += [
            "## Real models",
            "",
            f"Public models, pinned by commit, scanned in a fresh process per run (median of {RUNS}, warm page cache).",
            "",
            "| Model | Size | Tensors | aegis scan | Memory (footprint) | Findings |",
            "|---|---|---|---|---|---|",
        ]
        for row in results["real_models"]:
            lines.append(
                f"| [{row['repo']}](https://huggingface.co/{row['repo']}/tree/{row['sha']}) | {_gb(row['bytes'])} "
                f"| {row['tensors']} | {row['cli_seconds']:.2f} s | {row['cli_footprint_mb']:.0f} MB "
                f"| {row['findings']} |"
            )
        lines.append("")
    if results.get("hub_repos"):
        lines += [
            "## Checking a repository before downloading it",
            "",
            "`aegis scan hf://repo@commit` reads only file headers and metadata with HTTP range requests "
            '(README, "Scanning before you download"). Every byte the Hub sent back was counted.',
            "",
            "| Repository | Model files | Downloaded by Aegis | Requests | Time | Share |",
            "|---|---|---|---|---|---|",
        ]
        for row in results["hub_repos"]:
            lines.append(
                f"| [{row['repo']}](https://huggingface.co/{row['repo']}/tree/{row['sha']}) "
                f"| {_gb(row['repo_model_bytes'])} | {row['bytes_fetched'] / 1e3:.1f} KB | {row['requests']} "
                f"| {row['seconds']:.1f} s | {row['fraction_of_repo']:.5%} |"
            )
        lines += [
            "",
            "The time is network latency: the requests go one after another.",
            "",
        ]
    lines += [
        "## Caveats",
        "",
        "- Times are with a warm page cache. A first scan from disk is limited by the disk instead.",
        "- One machine. Numbers on other hardware will differ; re-run the benchmark there.",
        "- Memory figures are for the whole `aegis` process, including Python itself.",
    ]
    REPORT_PATH.write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--synthetic-only", action="store_true", help="skip the downloads")
    parser.add_argument("--report-only", action="store_true", help="rebuild docs/performance.md from results")
    args = parser.parse_args()
    if args.report_only:
        write_report(json.loads(RESULTS_PATH.read_text()))
        return 0
    results = {"machine": machine(), "fingerprint": scan_fingerprint()}
    with tempfile.TemporaryDirectory(dir=ROOT / "benchmarks") as workdir:
        print("synthetic files")
        results["synthetic"] = bench_synthetic(Path(workdir))
    if not args.synthetic_only:
        print("real models")
        results["real_models"] = bench_real_models()
        print("hf:// checks")
        results["hub_repos"] = bench_hub_repos()
    elif RESULTS_PATH.exists():
        # Keep network results measured under the same rules, so the synthetic part can be
        # re-run on its own (for example on an idle machine).
        previous = json.loads(RESULTS_PATH.read_text())
        if previous.get("fingerprint") == results["fingerprint"]:
            for key in ("real_models", "hub_repos"):
                if previous.get(key):
                    results[key] = previous[key]
    RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n")
    write_report(results)
    print(f"results: {RESULTS_PATH}\nreport: {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

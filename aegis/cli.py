"""Aegis-Tensor Command Line Interface.

Unified CLI for static steganography detection and dynamic Trojan fuzzing in AI models.
"""

import contextlib
import sys

# Ensure UTF-8 output encoding across all platforms (including Windows consoles).
# A stream that cannot be reconfigured keeps its encoding; output still works, with replacements.
if hasattr(sys.stdout, "reconfigure"):
    with contextlib.suppress(Exception):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    with contextlib.suppress(Exception):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import json
import zipfile
from dataclasses import asdict
from enum import Enum
from pathlib import Path
from typing import Any

import typer
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

from aegis import (
    CORE_AVAILABLE,
    TORCH_AVAILABLE,
    __version__,
    scan_safetensors,
)
from aegis.disarm import DEFAULT_LOW_BITS, default_disarm_path
from aegis.findings import from_fuzz
from aegis.packedformat import detect_packed_formats
from aegis.severity import EXIT_ERROR, EXIT_FINDINGS, exit_code_for, tensor_severity
from aegis.thresholds import DEFAULT_THRESHOLDS


class FailOn(str, Enum):
    """Severity choices for `aegis scan --fail-on`."""

    low = "low"
    medium = "medium"
    high = "high"
    critical = "critical"


STRUCTURAL_MARKERS = ("overwritten", "structured", "could not be read")


def _is_structural(result) -> bool:
    """True when a tensor shows structural evidence, not only a pooled-entropy hit."""
    return any(marker in reason for reason in result.anomaly_reasons for marker in STRUCTURAL_MARKERS)


def get_risk_badge(level: str) -> str:
    """Return styled security risk badge for terminal display."""
    badges = {
        "CRITICAL": "[bold white on red] [!] CRITICAL MALWARE [/bold white on red]",
        "SUSPICIOUS": "[bold black on yellow] [?] SUSPICIOUS ANOMALY [/bold black on yellow]",
        "CLEAN": "[bold white on green] [OK] CLEAN [/bold white on green]",
    }
    return badges.get(str(level).upper(), level)


app = typer.Typer(
    name="aegis",
    help="Aegis-Tensor: Advanced Adversarial Security Tool for AI Models (.safetensors)",
    add_completion=False,
)
console = Console()

BANNER = r"""[bold cyan]
    ___    ______ _____ _____ _____     _____ _____ _   _ _____ ___________
   / _ \  |  ____|  __ \_   _/ ____|   |_   _|  ___| \ | /  ___|  _  | ___ \
  / /_\ \ | |__  | |  \/ | || (___ ______| | | |__ |  \| \ `--.| | | | |_/ /
  |  _  | |  __| | | __  | | \___ \______| | |  __|| . ` |`--. \ | | |    /
  | | | | | |____| |_\ \_| |_____) |     | | | |___| |\  /\__/ /\ \_/ / |\ \
  \_| |_/ |______|\____/_____|_____/     \_/ \____/\_| \_/\____/ \___/\_| \_|
[/bold cyan]
[dim]Adversarial Threat Scanner: Steganography & Sleeper Agent Trojan Detection[/dim]
"""


def print_banner():
    console.print(BANNER)


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    version: bool = typer.Option(False, "--version", "-v", help="Show Aegis-Tensor version."),
):
    if version:
        console.print(f"[bold cyan]Aegis-Tensor[/bold cyan] version [green]{__version__}[/green]")
        core = (
            "[bold green]Loaded[/bold green]"
            if CORE_AVAILABLE
            else "[bold yellow]Not compiled (run `maturin develop`)[/bold yellow]"
        )
        torch_state = (
            "[bold green]Available[/bold green]" if TORCH_AVAILABLE else "[bold yellow]Not installed[/bold yellow]"
        )
        console.print(f"Rust Core Engine (`aegis_core`): {core}")
        console.print(f"PyTorch Dynamic Engine: {torch_state}")
        raise typer.Exit()

    if ctx.invoked_subcommand is None:
        print_banner()
        console.print("[yellow]Use [bold]aegis --help[/bold] to see available commands.[/yellow]")


def _display_path(path_str: str) -> str:
    """Format file path or hf:// URI for console display."""
    if path_str.startswith("hf://"):
        return path_str
    return str(Path(path_str).resolve())


def _treatment_lines(results, header_result, model_path: Any) -> list[str]:
    """Map each kind of finding to the treatment that addresses it.

    Only treatments that exist in this tool are recommended. Anything else is
    reported as quarantine, meaning the tensor must come from another source.
    """
    lines: list[str] = []
    structured = [r.name for r in results if any("structured" in x for x in r.anomaly_reasons)]
    overwritten = [
        r.name
        for r in results
        if any(m in x for x in r.anomaly_reasons for m in ("overwritten", "encrypted", "could not be read"))
    ]
    header_sanitize = [f for f in header_result.findings if f.treatment == "sanitize"]
    header_quarantine = [f for f in header_result.findings if f.treatment == "quarantine"]
    if str(model_path).startswith("hf://"):
        if structured or header_sanitize:
            lines.append("• Header payload detected in remote model: do not download or load this checkpoint.")
        if overwritten or header_quarantine:
            names = ", ".join(overwritten + [f.where for f in header_quarantine])[:200]
            lines.append(
                f"• Overwritten or unreadable tensors ({names}): quarantine. "
                "Obtain these tensors from the original source."
            )
        if lines:
            lines.append("Do not load this checkpoint until verified.")
        return lines

    disarm_cmd = f"aegis disarm {model_path} {default_disarm_path(Path(model_path))}"

    if structured or header_sanitize:
        flags = " --strip-metadata" if header_sanitize else ""
        lines.append(
            f"• Structured low-order bits or header payload: run `{disarm_cmd}{flags}`, then re-scan the output."
        )
    if overwritten or header_quarantine:
        names = ", ".join(overwritten + [f.where for f in header_quarantine])[:200]
        lines.append(
            f"• Overwritten or unreadable tensors ({names}): quarantine. Rounding cannot repair them. "
            "Obtain these tensors from the original source."
        )
    if lines:
        lines.append("Do not load this checkpoint until the treatment is applied and the re-scan is clean.")
    return lines


class ScanError(Exception):
    """A file could not be scanned (exit code 2)."""


class OutputFormat(str, Enum):
    """Output choices for `aegis scan --format`."""

    text = "text"
    json = "json"
    sarif = "sarif"


def _tensor_record(res) -> dict:
    return {
        "name": res.name,
        "dtype": res.dtype,
        "shape": list(res.shape),
        "num_elements": res.num_elements,
        "entropy": res.entropy,
        "lane_entropies": list(res.lane_entropies),
        "exponent_lane_entropy": res.exponent_lane_entropy,
        "low_plane_entropy": res.low_plane_entropy,
        "out_of_range_fraction": res.out_of_range_fraction,
        "benford_mad": res.benford_mad,
        "rules": list(res.rules),
        "severity": tensor_severity(res),
    }


def _weight_tensor_records(sample) -> list[dict]:
    """JSON records of a remote weight scan: the tensor metrics of what was read, with the real shape, and
    how much of each tensor was read. A tensor not read says why."""
    records = []
    for tensor in sample.tensors:
        count = 1
        for dim in tensor.shape:
            count *= dim
        record = _tensor_record(tensor.result) if tensor.result is not None else {"name": tensor.name}
        record.update(
            dtype=tensor.dtype,
            shape=list(tensor.shape),
            num_elements=count,
            bytes=tensor.nbytes,
            bytes_read=tensor.bytes_read if tensor.skipped is None else 0,
            fraction_read=round(tensor.fraction_read, 6),
        )
        if tensor.result is not None:
            record["elements_read"] = tensor.result.num_elements
        if tensor.skipped is not None:
            record["not_read"] = tensor.skipped
        records.append(record)
    named = {t.name for t in sample.tensors}
    for result in sample.results:  # pooled small tensors, each read whole
        if result.name not in named:
            records.append({**_tensor_record(result), "pooled_from": list(result.pooled_from), "fraction_read": 1.0})
    return records


def _read_bounded_text(path: Path, limit: int) -> tuple[bytes | None, bool]:
    """Read at most ``limit + 1`` bytes. Returns ``(data, too_large)``."""
    with open(path, "rb") as handle:
        data = handle.read(limit + 1)
    if len(data) > limit:
        return None, True
    return data, False


def _folder_outcome(
    path: str,
    fmt: str | None,
    findings: list[Any],
    *,
    error: str | None = None,
) -> dict[str, Any]:
    from aegis.verdict import file_verdict

    entry: dict[str, Any] = {
        "path": path,
        "format": fmt,
        "kind": "format",
        "findings": findings,
        "tensors": [],
        "verdict": file_verdict(path, fmt, findings, error=error),
    }
    if error is not None:
        entry["error"] = error
    return entry


def _scan_repo_entry(
    item: Path, rel: str, thresholds: dict, engine_names: list[str]
) -> tuple[dict[str, Any], bool, bytes | None]:
    """Scan one repo file, routing plain YAML/Jinja directly through ``check_repo_text_file``.

    Returns ``(outcome, errored, text_bytes)`` where ``text_bytes`` is populated for repo text
    files within ``MAX_REPO_TEXT_BYTES`` so folder scans can pass them to ``run_repo_checks``.
    """
    from aegis.findings import _make
    from aegis.modelformats import sniff_format
    from aegis.picklescan import detect_file_format
    from aegis.repofiles import (
        MAX_REPO_TEXT_BYTES,
        REPO_TEXT_SUFFIXES,
        check_repo_text_file,
        is_repo_template_file,
        is_repo_text_file,
    )
    from aegis.verdict import file_verdict

    item_str = str(item)
    is_plain_yaml_ext = rel.lower().endswith(REPO_TEXT_SUFFIXES)
    is_template_ext = is_repo_template_file(rel)
    if is_plain_yaml_ext or is_template_ext:
        text_fmt = "yaml" if is_plain_yaml_ext else "jinja"
        try:
            is_plain_text = detect_file_format(item) == "unknown" and not sniff_format(item)
            if is_plain_text:
                data, too_large = _read_bounded_text(item, MAX_REPO_TEXT_BYTES)
        except OSError as e:
            finding = _make("AEGIS-X004", f"could not read '{rel}': {e}", {"file": item_str})
            return _folder_outcome(item_str, None, [finding], error=str(e)), True, None
        if is_plain_text:
            if too_large or data is None:
                findings = [
                    _make(
                        "AEGIS-X004",
                        f"not scanned: {rel} exceeds {MAX_REPO_TEXT_BYTES:,} byte repo text limit",
                        {"file": item_str},
                    )
                ]
                return _folder_outcome(item_str, text_fmt, findings), False, None
            findings = check_repo_text_file(rel, data, item_str, include_json_config=False)
            return _folder_outcome(item_str, text_fmt, findings), False, data

    try:
        outcome = _scan_file(item, thresholds, engine_names)
    except ScanError as e:
        return _folder_outcome(item_str, None, [], error=str(e)), True, None

    text_bytes: bytes | None = None
    errored = False
    if is_repo_text_file(rel):
        try:
            data, too_large = _read_bounded_text(item, MAX_REPO_TEXT_BYTES)
        except OSError as e:
            errored = True
            outcome["findings"] = outcome["findings"] + [
                _make("AEGIS-X004", f"could not read '{rel}': {e}", {"file": item_str})
            ]
            outcome["error"] = str(e)
            outcome["verdict"] = file_verdict(item_str, outcome["format"], outcome["findings"], error=str(e))
        else:
            if too_large or data is None:
                outcome["findings"] = outcome["findings"] + [
                    _make(
                        "AEGIS-X004",
                        f"not scanned: {rel} exceeds {MAX_REPO_TEXT_BYTES:,} byte repo text limit",
                        {"file": item_str},
                    )
                ]
            else:
                text_bytes = data
                extra = check_repo_text_file(rel, data, item_str, include_json_config=False)
                if extra:
                    outcome["findings"] = outcome["findings"] + extra
                    outcome["repo_findings"] = extra
            outcome["verdict"] = file_verdict(item_str, outcome["format"], outcome["findings"])
    return outcome, errored, text_bytes


def _scan_folder(folder: Path, thresholds: dict, engine_names: list[str]) -> tuple[list[dict[str, Any]], bool]:
    """Walk ``folder`` safely and scan every regular file plus repo-level hooks (K16)."""
    from aegis.findings import _make
    from aegis.repofiles import run_repo_checks, walk_repo_folder

    walk = walk_repo_folder(folder)
    outcomes: list[dict[str, Any]] = []
    text_files: dict[str, bytes] = {}
    errored = walk.unreadable

    for rel in walk.files:
        item = folder / rel
        item_str = str(item)
        if item.is_symlink():
            finding = _make(
                "AEGIS-X004", "not scanned: symlink appeared during scan (not followed)", {"file": item_str}
            )
            outcomes.append(_folder_outcome(item_str, None, [finding]))
            continue

        outcome, entry_errored, data = _scan_repo_entry(item, rel, thresholds, engine_names)
        if entry_errored:
            errored = True
        if data is not None:
            text_files[rel] = data
        outcomes.append(outcome)

    for skip in walk.skips:
        skip_path = str(folder / skip.relpath) if skip.relpath != "." else str(folder)
        finding = _make("AEGIS-X004", f"not scanned: {skip.reason}", {"file": skip_path})
        outcomes.append(_folder_outcome(skip_path, None, [finding], error=skip.reason if skip.unreadable else None))

    repo_findings = run_repo_checks(folder, walk.files, text_files, str(folder))
    if repo_findings:
        outcomes.append(_folder_outcome(str(folder), None, repo_findings))

    if not outcomes:
        empty = _folder_outcome(str(folder), "directory", [])
        empty["verdict"] = {**empty["verdict"], "reason": "empty directory"}
        outcomes.append(empty)
    return outcomes, errored


def _scan_file(path: Path, thresholds: dict, engines: list[str] | None = None) -> dict:
    """Scan one file and attach its verdict. See _scan_file_core for routing."""
    from aegis.engines import run_engines
    from aegis.findings import from_engines
    from aegis.verdict import file_verdict

    outcome = _scan_file_core(path, thresholds, keep_streams=bool(engines))
    if engines:
        container = outcome.get("container")
        streams = (getattr(container, "streams", None) or []) if container is not None else []
        detected = outcome["format"]
        outcome["engines"] = run_engines(engines, path, detected, streams)
        outcome["findings"] = outcome["findings"] + from_engines(str(path), outcome["engines"], outcome["findings"])
    outcome["verdict"] = file_verdict(str(path), outcome["format"], outcome["findings"])
    return outcome


def _scan_file_core(path: Path, thresholds: dict, keep_streams: bool = False) -> dict:
    """Scan one file without rendering anything. Raises ScanError when it cannot run.

    Routing is by magic bytes, never by extension: a pickle renamed to .safetensors still
    gets the opcode scan. Anything that is not safetensors goes to the container scanner,
    which also reports unknown formats and does not need the Rust core.
    """
    from aegis.findings import from_container, from_safetensors
    from aegis.formatscan import scan_safetensors_header
    from aegis.picklescan import detect_file_format, scan_pickle_file

    if not path.exists():
        raise ScanError(f"Model file not found at: {path}")
    from aegis.modelformats import scan_model_format, sniff_format

    try:
        file_format = detect_file_format(path)
        special = sniff_format(path)
    except OSError as e:
        raise ScanError(str(e)) from e
    if special:  # GGUF, Keras, HDF5 or ONNX: format-specific checks plus tensor statistics
        result = scan_model_format(path, special, thresholds)
        return {
            "path": str(path),
            "format": special,
            "kind": "format",
            "container": result,
            "findings": from_container(str(path), result) + from_safetensors(str(path), result.tensor_results),
            "tensors": [_tensor_record(r) for r in result.tensor_results],
        }
    if file_format != "safetensors":
        try:
            container = scan_pickle_file(path, keep_streams=keep_streams)
        except (OSError, zipfile.BadZipFile) as e:
            raise ScanError(str(e)) from e
        return {
            "path": str(path),
            "format": container.format,
            "kind": "container",
            "container": container,
            "findings": from_container(str(path), container),
        }
    if not CORE_AVAILABLE or scan_safetensors is None:
        raise ScanError("the Rust core (aegis_core) is not compiled; run `maturin develop` or `pip install -e .`")
    try:
        tensors = scan_safetensors(
            str(path),
            thresholds["entropy"],
            thresholds["benford"],
            thresholds["exponent"],
            thresholds["plane"],
            exponent_f16_entropy_threshold=thresholds["exponent_f16"],
            packed_formats=detect_packed_formats(path) or None,
            packed_entropy_thresholds=thresholds.get("packed_entropy"),
            packed_window_entropy_thresholds=thresholds.get("packed_window_entropy"),
            mlx_group_anchor_limit=thresholds.get("mlx_group_anchor"),
        )
        header = scan_safetensors_header(path)
    except Exception as e:  # malformed safetensors: core parse error, bad header JSON or encoding
        raise ScanError(str(e)) from e
    return {
        "path": str(path),
        "format": "safetensors",
        "kind": "safetensors",
        "tensor_results": tensors,
        "header": header,
        "findings": from_safetensors(str(path), tensors, header),
        "tensors": [_tensor_record(r) for r in tensors],
    }


_VERDICT_STYLE = {"critical": ("red", "🚨"), "suspicious": ("yellow", "⚠️"), "no_known_findings": ("green", "✅")}


def _render_verdict(outcome: dict) -> None:
    from aegis.verdict import PARTIAL_LABELS

    verdict = outcome["verdict"]
    # A partial read is not a clean result: no green tick.
    color, icon = ("yellow", "🔍") if verdict["label"] in PARTIAL_LABELS else _VERDICT_STYLE[verdict["level"]]
    body = (
        f"[bold {color}]{verdict['label']}[/bold {color}]  [dim]({verdict['reason']})[/dim]\n\n{verdict['next_step']}"
    )
    if verdict.get("command"):
        body += f"\n\n[bold]Next:[/bold] [cyan]{verdict['command']}[/cyan]"
    if verdict["disclosure"] == "platform":
        body += "\n[dim]If confirmed: report to the platform first, never to the uploader (SECURITY.md).[/dim]"
    elif verdict["disclosure"] == "owner":
        body += "\n[dim]If confirmed: tell the owner privately and suggest a fix (SECURITY.md).[/dim]"
    target_name = outcome["path"].split("/")[-1] if outcome["path"].startswith("hf://") else Path(outcome["path"]).name
    console.print(Panel(body, title=f"{icon} Verdict: {target_name}", border_style=color))


def _render_engines(outcome: dict) -> None:
    for result in outcome.get("engines", []):
        if result.error:
            state = f"[yellow]error[/yellow]: {result.error}"
        elif not result.ran:
            state = "[dim]not applicable to this format[/dim]"
        else:
            state = (
                f"[red]{result.worst}[/red] ({len(result.issues)} issue(s))"
                if result.issues
                else "[green]no issues[/green]"
            )
        console.print(f"[dim]Engine[/dim] [bold]{result.engine}[/bold] {result.version or ''}: {state}")


def _render_container_text(outcome: dict) -> None:
    result = outcome["container"]
    console.print(f"[bold]Scanning:[/bold] [cyan]{_display_path(outcome['path'])}[/cyan]")
    table = Table(
        title=f"Aegis-Tensor Container Scan (format: {result.format}, {len(result.globals_seen)} globals referenced)",
        box=box.ROUNDED,
        header_style="bold magenta",
    )
    table.add_column("Severity", justify="center")
    table.add_column("Location", style="cyan", overflow="fold")
    table.add_column("Finding")
    for finding in result.findings:
        color = "red" if finding.severity == "CRITICAL" else "yellow"
        table.add_row(f"[bold {color}]{finding.severity}[/bold {color}]", finding.location, finding.message)
    if result.findings:
        console.print(table)
    else:
        console.print(f"[green]No dangerous imports among {len(result.globals_seen)} referenced globals.[/green]")

    if result.is_critical:
        badge = get_risk_badge("CRITICAL")
        title, border = "🚨 Code-Execution Payload Detected", "red"
        summary = "This checkpoint imports code-execution primitives. Loading it would run them. Do not load it."
    elif result.is_suspicious:
        badge = get_risk_badge("SUSPICIOUS")
        title, border = "⚠️ Unrecognised Pickle Content", "yellow"
        summary = "The checkpoint imports unexpected globals or is malformed. Inspect it before loading."
    else:
        badge = get_risk_badge("CLEAN")
        title, border = "✅ Pickle Clean", "green"
        summary = "Every imported global is on the tensor-checkpoint allowlist."
    console.print(Panel(f"{badge}\n\n{summary}", title=title, border_style=border))


def _render_findings_text(outcome: dict) -> None:
    """Generic text view: one row per finding (used for GGUF, Keras, HDF5, ONNX, and repository checks)."""
    findings = outcome["findings"]
    fmt = outcome.get("format")
    if fmt:
        dim_info = f"[dim](format: {fmt}, {len(outcome.get('tensors', []))} float tensors analysed)[/dim]"
        title = f"Aegis-Tensor {fmt.upper()} Scan"
    else:
        dim_info = "[dim](repository checks)[/dim]"
        title = "Aegis-Tensor REPOSITORY Scan"

    console.print(f"[bold]Scanning:[/bold] [cyan]{_display_path(outcome['path'])}[/cyan] {dim_info}")
    if not findings:
        console.print(Panel(f"{get_risk_badge('CLEAN')}\n\nNo findings.", title="✅ Model Clean", border_style="green"))
        return
    table = Table(title=title, box=box.ROUNDED, header_style="bold magenta")
    table.add_column("Severity", justify="center")
    table.add_column("Rule")
    table.add_column("Location", style="cyan", overflow="fold")
    table.add_column("Finding")
    for f in findings:
        color = "red" if f.severity in ("critical", "high") else "yellow"
        where = f.location.get("tensor") or f.location.get("entry") or f.location.get("file")
        table.add_row(f"[bold {color}]{f.severity.upper()}[/bold {color}]", f.rule, where, f.message)
    console.print(table)


def _metric_cells(res, thresholds: dict) -> tuple[str, str, str, str]:
    """Entropy, exponent-lane and low-bit-plane cells of a tensor result, plus its status."""
    status_text = "[bold red]SUSPICIOUS[/bold red]" if res.is_suspicious else "[bold green]CLEAN[/bold green]"
    entropy_color = "red" if res.entropy > thresholds["entropy"] else "white"
    lane = res.exponent_lane_entropy
    lane_limit = thresholds["exponent_f16"] if res.dtype == "F16" else thresholds["exponent"]
    lane_text = "-" if lane is None else (f"[red]{lane:.4f}[/red]" if lane > lane_limit else f"{lane:.4f}")
    plane = res.low_plane_entropy
    plane_text = (
        "-" if plane is None else (f"[red]{plane:.4f}[/red]" if plane < thresholds["plane"] else f"{plane:.4f}")
    )
    return f"[{entropy_color}]{res.entropy:.4f}[/{entropy_color}]", lane_text, plane_text, status_text


def _render_weight_table(sample, thresholds: dict) -> tuple[int, int]:
    """The tensors of a remote weight scan with how much of each was read. Returns the suspicious and
    structural counts."""
    from aegis.hub import format_size
    from aegis.verdict import percent

    summary = sample.summary()
    read = (
        f"read {format_size(summary['bytes_read'])} of {format_size(summary['tensor_bytes'])} of tensor data "
        f"({percent(summary['fraction_read'])}) in {summary['requests']} range request(s)"
    )
    if sample.mode == "sample":
        console.print(
            f"[bold]Sampled weight scan:[/bold] {read}, seed {summary['seed']}. {summary['tensors_read_whole']} "
            f"tensor(s) read whole, {summary['tensors_sampled']} sampled, {summary['tensors_not_read']} not read."
        )
    else:
        rate = summary["bytes_read"] / summary["seconds"] / (1 << 20) if summary["seconds"] else 0.0
        console.print(
            f"[bold]Full weight scan:[/bold] {read} in {summary['seconds']:.1f} s ({rate:.1f} MiB/s). "
            f"{summary['tensors_read_whole']} tensor(s) read whole, {summary['tensors_not_read']} not read. The "
            f"bytes were staged in a private temporary file of at most {format_size(summary['staged_bytes_max'])}, "
            "deleted after each batch: nothing is kept on disk."
        )
    title = "Sampled Weight Scan" if sample.mode == "sample" else "Full Weight Scan"
    table = Table(title=f"{title} ({len(sample.tensors)} Tensors)", box=box.ROUNDED, header_style="bold magenta")
    table.add_column("Tensor Name", style="cyan", overflow="ellipsis")
    table.add_column("Dtype", justify="center")
    table.add_column("Shape", justify="center")
    table.add_column("Read", justify="right")
    table.add_column("Entropy (Bits)", justify="right")
    table.add_column("Exponent Lane", justify="right")
    table.add_column("Low-Bit Plane", justify="right")
    table.add_column("Status", justify="center")
    suspicious = structural = 0
    for tensor in sample.tensors:
        read = percent(tensor.fraction_read)
        if tensor.result is None:
            status = "NOT SAMPLED" if str(tensor.skipped).startswith("not sampled") else "NOT READ"
            cells: tuple[str, ...] = ("-", "-", "-", f"[yellow]{status}[/yellow]")
        else:
            cells = _metric_cells(tensor.result, thresholds)
            suspicious += tensor.result.is_suspicious
            structural += _is_structural(tensor.result)
        table.add_row(tensor.name, tensor.dtype, str(tensor.shape), read, *cells)
    named = {t.name for t in sample.tensors}
    for res in sample.results:  # pooled small tensors
        if res.name not in named:
            suspicious += res.is_suspicious
            structural += _is_structural(res)
            table.add_row(res.name, res.dtype, str(res.shape), "100%", *_metric_cells(res, thresholds))
    console.print(table)
    skipped = [t for t in sample.tensors if t.skipped is not None]
    for tensor in skipped[:20]:
        console.print(f"[yellow]{tensor.name}[/yellow]: {tensor.skipped}")
    if len(skipped) > 20:
        console.print(f"... and {len(skipped) - 20} more tensor(s) not read (listed in the JSON report).")
    return suspicious, structural


def _render_weight_panel(sample) -> None:
    """The closing panel of a remote weight scan without findings. It never says clean."""
    from aegis.verdict import percent

    summary = sample.summary()
    if summary["complete"]:
        console.print(
            Panel(
                "[bold green]No anomalies in the tensor data.[/bold green] Every tensor was read in full over range "
                "requests.",
                title=f"Weight {'Sample' if sample.mode == 'sample' else 'Scan'}: Every Byte Read",
                border_style="green",
            )
        )
    else:
        console.print(
            Panel(
                f"[bold]No anomalies in the slices read.[/bold] {percent(summary['fraction_read'])} of the tensor "
                f"bytes were read; the rest was not read, and {summary['tensors_not_read']} tensor(s) were not read "
                "at all. A payload between the slices is not seen: this is not a full scan.",
                title="Weight Sample: Partial",
                border_style="yellow",
            )
        )


def _render_safetensors_text(outcome: dict, thresholds: dict) -> None:
    results, header_result = outcome.get("tensor_results", []), outcome["header"]
    model_path = outcome["path"]
    console.print(f"[bold]Scanning:[/bold] [cyan]{_display_path(model_path)}[/cyan]")
    benford = thresholds["benford"]
    benford_note = f"Benford MAD > {benford:.4f}" if benford is not None else "Benford off"
    console.print(
        f"[dim]Thresholds: Entropy > {thresholds['entropy']:.2f} | "
        f"Exponent lane > {thresholds['exponent']:.2f} (float16 > {thresholds['exponent_f16']:.2f}) | "
        f"Low-bit plane < {thresholds['plane']:.2f} | {benford_note}[/dim]\n"
    )

    suspicious_count = 0
    structural_count = 0

    sample = outcome.get("weight_scan")
    if results and sample is None:
        table = Table(
            title=f"Aegis-Tensor Static Analysis Report ({len(results)} Tensors)",
            box=box.ROUNDED,
            header_style="bold magenta",
        )
        table.add_column("Tensor Name", style="cyan", overflow="ellipsis")
        table.add_column("Dtype", justify="center")
        table.add_column("Shape", justify="center")
        table.add_column("Entropy (Bits)", justify="right")
        table.add_column("Exponent Lane", justify="right")
        table.add_column("Low-Bit Plane", justify="right")
        table.add_column("Status", justify="center")

        for res in results:
            suspicious_count += res.is_suspicious
            structural_count += _is_structural(res)
            table.add_row(res.name, res.dtype, str(res.shape), *_metric_cells(res, thresholds))
        console.print(table)
    elif sample is not None:
        suspicious_count, structural_count = _render_weight_table(sample, thresholds)
    elif str(model_path).startswith("hf://"):
        console.print("[dim]Header-only remote inspection (weights not downloaded).[/dim]")

    if header_result.findings:
        header_table = Table(title="Header Channel Findings", box=box.ROUNDED, header_style="bold magenta")
        header_table.add_column("Channel", style="cyan")
        header_table.add_column("Where", overflow="ellipsis")
        header_table.add_column("Finding")
        header_table.add_column("Treatment", justify="center")
        for finding in header_result.findings:
            header_table.add_row(finding.channel, finding.where, finding.message, finding.treatment)
        console.print(header_table)

    treatment_lines = _treatment_lines(results, header_result, model_path)
    if treatment_lines:
        console.print(Panel("\n".join(treatment_lines), title="🔧 Recommended Treatment", border_style="cyan"))

    if suspicious_count > 0 or header_result.is_suspicious:
        # The badge follows the file's verdict, so the panel and the verdict never disagree.
        # Structural evidence (overwritten floats, structured low bits, unreadable data) is a
        # stronger signal than a pooled-entropy hit, but it is not code execution: SUSPICIOUS.
        is_critical = outcome["verdict"]["level"] == "critical"
        badge = get_risk_badge("CRITICAL" if is_critical else "SUSPICIOUS")
        color = "red" if is_critical else "yellow"
        strength = (
            f"{structural_count} of them {'shows' if structural_count == 1 else 'show'} structural evidence, "
            "which is a strong signal."
            if structural_count
            else "None shows structural evidence; whole-tensor entropy alone warrants review."
        )
        tensor_line = f"{suspicious_count} suspicious tensor(s). {strength}\n" if suspicious_count else ""
        header_line = "The safetensors header holds a finding (table above).\n" if header_result.findings else ""
        console.print(
            Panel(
                f"{badge}\n\n"
                f"[bold {color}]Anomaly detected.[/bold {color}] {tensor_line}{header_line}"
                "Signals checked: overwritten floats, structured low-order bits, unreadable data and "
                "whole-tensor entropy. Verify the model's provenance before use.",
                title=("🚨" if is_critical else "⚠️") + " Static Steganography Scan Alert",
                border_style=color,
            )
        )
    elif sample is not None:
        if not sample.findings:
            _render_weight_panel(sample)
    elif str(model_path).startswith("hf://"):
        badge = get_risk_badge("CLEAN")
        console.print(
            Panel(
                f"{badge}\n\n"
                "[bold green]Header inspection clean.[/bold green]\n"
                "No malicious metadata, credentials, or header channels detected in remote header.",
                title="✅ Header Clean",
                border_style="green",
            )
        )
    else:
        badge = get_risk_badge("CLEAN")
        console.print(
            Panel(
                f"{badge}\n\n"
                "[bold green]No steganographic anomalies detected.[/bold green]\n"
                "Entropy, sign/exponent lanes and low-order bit planes all conform to expected "
                "neural network profiles.\n"
                "[dim]Note: a clean result rules out the signals above, not every possible payload. "
                "Low-order bits that look random cannot be checked statistically; `aegis disarm` removes them.[/dim]",
                title="✅ Model Clean",
                border_style="green",
            )
        )
    if sample is not None and sample.findings:
        lines = "\n".join(f"• {f.message}" for f in sample.findings)
        console.print(
            Panel(
                f"[bold yellow]Part of the {'sample' if sample.mode == 'sample' else 'file'} could not be "
                f"read.[/bold yellow]\n{lines}",
                title="⚠️ Weight Sample Incomplete" if sample.mode == "sample" else "⚠️ Weight Scan Incomplete",
                border_style="yellow",
            )
        )


def _render_outcome(outcome: dict, thresholds: dict) -> None:
    if outcome["kind"] == "container":
        _render_container_text(outcome)
        for finding in outcome.get("repo_findings", []):
            color = "red" if finding.severity in ("critical", "high") else "yellow"
            console.print(f"[bold {color}]{finding.severity.upper()}[/bold {color}] {finding.rule}: {finding.message}")
    elif outcome["kind"] == "format":
        _render_findings_text(outcome)
        if outcome.get("weights_not_read"):
            console.print(f"[yellow]{outcome['weights_not_read']}[/yellow]")
    else:
        _render_safetensors_text(outcome, thresholds)
    _render_engines(outcome)
    _render_verdict(outcome)


@app.command(name="scan")
def scan_command(
    model_paths: list[str] = typer.Argument(
        ...,
        help="Model files to scan or hf://org/repo[@revision] repositories. "
        "Each file's format is read from its bytes, not its extension.",
    ),
    entropy_threshold: float = typer.Option(
        DEFAULT_THRESHOLDS["entropy"],
        "--entropy-threshold",
        "-e",
        help="Shannon entropy threshold for flagging encrypted/compressed payloads (max 8.0).",
    ),
    exponent_threshold: float = typer.Option(
        DEFAULT_THRESHOLDS["exponent"],
        "--exponent-threshold",
        help="Sign/exponent byte-lane entropy (bits) above which float32 and bfloat16 values count as "
        "overwritten. Clean weights measure about 2.7.",
    ),
    exponent_threshold_f16: float = typer.Option(
        DEFAULT_THRESHOLDS["exponent_f16"],
        "--exponent-threshold-f16",
        help="Sign/exponent byte-lane entropy (bits) above which float16 values count as overwritten. "
        "Higher than --exponent-threshold because the float16 high byte also holds two mantissa bits.",
    ),
    plane_floor: float = typer.Option(
        DEFAULT_THRESHOLDS["plane"],
        "--plane-floor",
        help="Low mantissa bit-plane entropy (bits) below which the least significant bits count as structured. "
        "Clean weights measure about 8.",
    ),
    benford_threshold: float | None = typer.Option(
        None,
        "--benford-threshold",
        "-b",
        help="Optional Benford's Law MAD threshold. Off by default: it is noisy on small tensors.",
    ),
    fail_on: FailOn = typer.Option(
        FailOn.medium,
        "--fail-on",
        case_sensitive=False,
        help="Lowest severity that makes the scan exit 1. Exit 0 = nothing at or above it, 2 = scan error.",
    ),
    output_format: OutputFormat = typer.Option(
        OutputFormat.text,
        "--format",
        "-f",
        case_sensitive=False,
        help="text (default); json = findings document (docs/schema/findings-v1.schema.json); "
        "sarif = SARIF 2.1.0 for GitHub code scanning. json and sarif are printed to stdout.",
    ),
    json_output: Path | None = typer.Option(
        None,
        "--output-json",
        "-o",
        help="Also write the JSON findings document to this file.",
    ),
    engines: str = typer.Option(
        "auto",
        "--engines",
        envvar="AEGIS_ENGINES",
        help="Optional engines folded into the verdict: auto (every installed one: fickling, modelscan), "
        "none, or a comma-separated list.",
    ),
    weights: str = typer.Option(
        "none",
        "--weights",
        help="hf:// targets only: how much of the tensor data of each remote safetensors file to read. none (the "
        "default): headers, metadata and pickles only. full: every tensor byte, read with parallel HTTP range "
        "requests and judged as a local scan judges it, through a temporary file deleted after each batch; it "
        "downloads as much as the file holds. sample: the fast option, four 64 KiB slices of every float tensor; "
        "a payload between the slices is not seen, so it is always reported as a sample. Local files are always "
        "read in full.",
    ),
):
    """Static security scan of model files.

    .safetensors files get the tensor and header scan (Rust core); pickle-based and other
    files get the container scan. Exit codes: 0 = no finding at or above --fail-on,
    1 = at least one such finding, 2 = a file could not be scanned.
    """
    from aegis.findings import max_severity, to_json_document, to_sarif

    text = output_format == OutputFormat.text
    if text:
        print_banner()
    thresholds = {
        "entropy": entropy_threshold,
        "exponent": exponent_threshold,
        "exponent_f16": exponent_threshold_f16,
        "plane": plane_floor,
        "benford": benford_threshold,
        "packed_entropy": DEFAULT_THRESHOLDS["packed_entropy"],
        "packed_window_entropy": DEFAULT_THRESHOLDS["packed_window_entropy"],
        "mlx_group_anchor": DEFAULT_THRESHOLDS["mlx_group_anchor"],
    }
    from aegis.engines import select
    from aegis.verdict import file_verdict

    try:
        engine_names = select(engines)
    except ValueError as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        raise typer.Exit(code=EXIT_ERROR) from None
    from aegis.hub import WEIGHT_MODES

    weights = weights.lower()
    if weights not in WEIGHT_MODES:
        modes = ", ".join(WEIGHT_MODES)
        console.print(f"[bold red]Error:[/bold red] --weights must be one of {modes}, not {weights!r}")
        raise typer.Exit(code=EXIT_ERROR)

    files: list[dict[str, Any]] = []
    errored = False
    from aegis.hub import HubError, scan_remote_repo

    for target in model_paths:
        target_str = str(target)
        if target_str.startswith("hf://"):
            try:
                for outcome in scan_remote_repo(target_str, weights=weights, thresholds=thresholds):
                    if outcome.get("weight_scan") is not None:
                        outcome["tensors"] = _weight_tensor_records(outcome["weight_scan"])
                    if text and files:
                        console.rule()
                    files.append(outcome)
                    if text:
                        _render_outcome(outcome, thresholds)
            except (HubError, ScanError, ValueError) as e:
                errored = True
                fail_entry: dict[str, Any] = {
                    "path": target_str,
                    "format": None,
                    "findings": [],
                    "error": str(e),
                    "verdict": file_verdict(target_str, None, [], error=str(e)),
                }
                files.append(fail_entry)
                if text:
                    console.print(f"[bold red]Scan failed:[/bold red] {e}")
                    _render_verdict(fail_entry)
            continue

        path = Path(target)
        if path.is_dir():
            dir_outcomes, dir_errored = _scan_folder(path, thresholds, engine_names)
            if dir_errored:
                errored = True
            for outcome in dir_outcomes:
                if text and files:
                    console.rule()
                files.append(outcome)
                if text:
                    _render_outcome(outcome, thresholds)
            continue
        if text and files:
            console.rule()
        from aegis.repofiles import REPO_TEXT_DIRS, is_repo_text_file

        single_rel = f"{path.parent.name}/{path.name}" if path.parent.name in REPO_TEXT_DIRS else path.name
        if path.is_file() and is_repo_text_file(single_rel):
            outcome, entry_errored, _ = _scan_repo_entry(path, single_rel, thresholds, engine_names)
            if entry_errored:
                errored = True
            files.append(outcome)
            if text:
                _render_outcome(outcome, thresholds)
            continue
        try:
            outcome = _scan_file(path, thresholds, engine_names)
        except ScanError as e:
            errored = True
            fail_entry = {
                "path": str(path),
                "format": None,
                "findings": [],
                "error": str(e),
                "verdict": file_verdict(str(path), None, [], error=str(e)),
            }
            files.append(fail_entry)
            if text:
                console.print(f"[bold red]Scan failed:[/bold red] {e}")
                _render_verdict(fail_entry)
            continue
        files.append(outcome)
        if text:
            _render_outcome(outcome, thresholds)

    document = to_json_document(files, fail_on.value, __version__)
    if output_format == OutputFormat.json:
        sys.stdout.write(json.dumps(document, indent=2) + "\n")
    elif output_format == OutputFormat.sarif:
        sys.stdout.write(json.dumps(to_sarif(files, __version__), indent=2) + "\n")
    if json_output:
        try:
            json_output.write_text(json.dumps(document, indent=2) + "\n")
        except OSError as e:
            console.print(f"[bold red]Could not write the report to {json_output}:[/bold red] {e}")
            raise typer.Exit(code=EXIT_ERROR) from None
        if text:
            console.print(f"[dim]Report saved to: {json_output}[/dim]")

    if errored:
        raise typer.Exit(code=EXIT_ERROR)
    level = max_severity([f for entry in files for f in entry["findings"]])
    raise typer.Exit(code=exit_code_for(level, fail_on.value))


def _torch_older_than(version: str, minimum: tuple[int, int]) -> bool:
    """True if a PyTorch version string such as "2.5.1+cpu" is below (major, minor)."""
    import re

    match = re.match(r"(\d+)\.(\d+)", str(version))
    return match is None or (int(match.group(1)), int(match.group(2))) < minimum


def _is_torchscript_archive(path: Path) -> bool:
    """TorchScript archives carry compiled code entries; plain torch.save zips do not."""
    try:
        names = zipfile.ZipFile(path).namelist()
    except (zipfile.BadZipFile, OSError):
        return False
    return any("/code/" in name or name.endswith("constants.pkl") for name in names)


@app.command(name="fuzz")
def fuzz_command(
    model_path: Path = typer.Argument(
        ...,
        help="Path to PyTorch model file (.pt, .pth, or TorchScript) to fuzz.",
    ),
    spike_threshold: float = typer.Option(
        4.0,
        "--spike-threshold",
        "-t",
        help="Activation spike threshold (ratio of fuzzed L_infinity to baseline L_infinity).",
    ),
    iterations: int = typer.Option(
        50,
        "--iterations",
        "-n",
        help="Number of perturbation fuzzing iterations to execute.",
    ),
    input_shape: str | None = typer.Option(
        None,
        "--input-shape",
        "-s",
        help="Comma-delimited input tensor dimensions (e.g. '1,10' or '1,3,224,224'). Derived from image "
        "configs with --hf-config; defaults to 1,10 for --trust-pickle.",
    ),
    vocab_size: int | None = typer.Option(
        None,
        "--vocab-size",
        help="Fuzz with token IDs for language models. Taken from --hf-config when it has a vocabulary.",
    ),
    seq_len: int = typer.Option(32, "--seq-len", help="Token sequence length when fuzzing with token IDs."),
    arch: str | None = typer.Option(
        None,
        "--arch",
        help="Trusted architecture as package.module:ClassName. Weights load from the model file without pickle.",
    ),
    arch_kwargs: str | None = typer.Option(
        None, "--arch-kwargs", help="JSON object of constructor arguments for --arch."
    ),
    hf_config: str | None = typer.Option(
        None,
        "--hf-config",
        help="Hugging Face repo id or local directory whose config.json defines the architecture "
        "(trust_remote_code is off; no weights or code are downloaded).",
    ),
    hf_revision: str | None = typer.Option(None, "--hf-revision", help="Revision (commit hash) for --hf-config."),
    strict_weights: bool = typer.Option(
        False,
        "--strict-weights",
        help="Fail when weight keys do not exactly match the architecture.",
    ),
    seed: int = typer.Option(
        0,
        "--seed",
        help="Random seed for calibration and fuzzing inputs. Fixed by default so reports are reproducible.",
    ),
    trust_pickle: bool = typer.Option(
        False,
        "--trust-pickle",
        help="Unpickle a full nn.Module. It runs code from the file, so it happens in an isolated process "
        "with no network (refused when no sandbox is available). See docs/FUZZ_SAFETY.md.",
    ),
    sandbox_timeout: float = typer.Option(
        1800.0,
        "--sandbox-timeout",
        help="Seconds before the sandboxed process is killed.",
    ),
    json_output: Path | None = typer.Option(
        None,
        "--output-json",
        "-o",
        help="Save full dynamic Trojan fuzzing report to a JSON file.",
    ),
):
    """Run dynamic Trojan backdoor fuzzing on a PyTorch model.

    Exit codes: 0 no layer spiked, 1 a trojan is suspected, 2 the model could not be loaded or fuzzed.
    """
    print_banner()

    # 1. Validate model file existence
    if not model_path.is_file():
        problem = "is a directory, not a file" if model_path.is_dir() else "not found"
        console.print(
            Panel(
                f"[bold red]Model file {problem}:[/bold red] {model_path.resolve()}",
                title="❌ File Not Found",
                border_style="red",
            )
        )
        raise typer.Exit(code=EXIT_ERROR)

    # 2. Refuse files fuzzing cannot load. Detection reads bytes only, so this needs no PyTorch.
    from aegis.picklescan import detect_file_format

    file_format = detect_file_format(model_path)
    if file_format not in ("safetensors", "pickle", "zip", "tar"):
        console.print(
            Panel(
                f"[bold red]Not a model format `aegis fuzz` can load[/bold red] (detected: {file_format}).\n\n"
                "Supported: .safetensors with --arch/--hf-config, PyTorch state dicts, and pickled "
                "modules with --trust-pickle. To inspect the file statically, run "
                f"[bold green]aegis scan {model_path}[/bold green].",
                title="❌ Unsupported File",
                border_style="red",
            )
        )
        raise typer.Exit(code=EXIT_ERROR)

    # Check PyTorch availability
    if not TORCH_AVAILABLE:
        console.print(
            Panel(
                "[bold red]PyTorch Engine is not installed![/bold red]\n\n"
                "Dynamic Trojan fuzzing requires PyTorch to hook forward activations.\n"
                "Install with optional dependencies:\n"
                "  [bold green]pip install -e .[fuzzer][/bold green]",
                title="⚠️ PyTorch Engine Missing",
                border_style="yellow",
            )
        )
        raise typer.Exit(code=EXIT_ERROR)

    try:
        import torch
    except ImportError as error:  # installed but broken (for example a missing native library)
        console.print(f"[bold red]PyTorch is installed but cannot be imported:[/bold red] {error}")
        raise typer.Exit(code=EXIT_ERROR) from None

    # Before PyTorch 2.6, torch.load(weights_only=True) could still run code (CVE-2025-32434).
    # Every non-safetensors path below calls it on the untrusted file, except --trust-pickle,
    # which unpickles inside the sandbox anyway.
    if file_format != "safetensors" and not trust_pickle and _torch_older_than(torch.__version__, (2, 6)):
        console.print(
            Panel(
                f"[bold red]PyTorch {torch.__version__} is too old to load this file safely.[/bold red]\n\n"
                "Before 2.6, torch.load(weights_only=True) can run code from the file (CVE-2025-32434). "
                "Upgrade PyTorch ([bold green]pip install -U 'torch>=2.6'[/bold green]), or convert the weights "
                "to .safetensors.",
                title="❌ Unsafe PyTorch Version",
                border_style="red",
            )
        )
        raise typer.Exit(code=EXIT_ERROR)

    from aegis.modelload import (
        build_from_hf_config,
        build_from_import_path,
        fuzz_model,
        load_safetensors_weights,
        parse_kwargs,
    )

    # 3. Validate threshold and iterations
    if spike_threshold <= 0:
        console.print("[bold red]Error:[/bold red] `--spike-threshold` must be a positive number.")
        raise typer.Exit(code=EXIT_ERROR)
    if iterations <= 0:
        console.print("[bold red]Error:[/bold red] `--iterations` must be a positive integer.")
        raise typer.Exit(code=EXIT_ERROR)

    # 4. Parse input tensor shape (optional: token models use --vocab-size instead)
    shape = None
    if input_shape:
        try:
            shape = tuple(int(dim.strip()) for dim in input_shape.split(",") if dim.strip())
            if not shape or any(d <= 0 for d in shape):
                raise ValueError("All dimensions must be positive integers.")
        except Exception as e:
            console.print(
                Panel(
                    f"[bold red]Invalid input shape format:[/bold red] '{input_shape}'\n\n"
                    "Shape must be comma-separated positive integers, for example:\n"
                    "  --input-shape 1,10\n"
                    "  --input-shape 1,3,224,224\n"
                    f"[dim]Details: {e}[/dim]",
                    title="❌ Invalid Argument",
                    border_style="red",
                )
            )
            raise typer.Exit(code=EXIT_ERROR) from None

    # 5. Obtain the model without running code from the model file wherever possible.
    if file_format == "zip" and _is_torchscript_archive(model_path):
        console.print(
            Panel(
                "[bold red]TorchScript models cannot be fuzzed.[/bold red]\n\n"
                "PyTorch does not support forward hooks on TorchScript modules, so layer activations "
                "cannot be recorded. Export the weights to .safetensors and fuzz them with "
                "[bold green]--arch[/bold green] or [bold green]--hf-config[/bold green].",
                title="ℹ️ Unsupported Model Format",
                border_style="yellow",
            )
        )
        raise typer.Exit(code=EXIT_ERROR)

    console.print(f"[bold]Target Model:[/bold] [cyan]{model_path.resolve()}[/cyan]")

    def run_with_progress(fuzz_call):
        with Progress(
            SpinnerColumn(),
            TextColumn("[bold cyan]{task.description}[/bold cyan]"),
            BarColumn(bar_width=None),
            TaskProgressColumn(),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            task = progress.add_task(f"Fuzzing activations ({iterations} iterations)...", total=iterations)

            def on_step_progress(curr_iter: int, total_iter: int, top_layer: str, max_val: float):
                desc = f"Fuzzing [{curr_iter}/{total_iter}]"
                if top_layer:
                    desc += f" [dim](Peak: {top_layer} = {max_val:.2f})[/dim]"
                progress.update(task, completed=curr_iter, description=desc)

            try:
                return fuzz_call(on_step_progress)
            except Exception as e:
                console.print(f"[bold red]Dynamic fuzzing failed during execution:[/bold red] {e}")
                raise typer.Exit(code=EXIT_ERROR) from None

    if arch or hf_config:
        # Trusted architecture from the user; untrusted weights loaded as plain tensors.
        try:
            config = None
            if hf_config:
                model, config = build_from_hf_config(hf_config, revision=hf_revision)
            elif arch:
                model = build_from_import_path(arch, parse_kwargs(arch_kwargs))
            if file_format == "safetensors":
                keys = load_safetensors_weights(model, model_path, strict=strict_weights)
            else:
                state = torch.load(str(model_path), map_location="cpu", weights_only=True)
                if not isinstance(state, dict):
                    raise ValueError("the file is not a state dict; with --arch/--hf-config it must hold only tensors")
                result = model.load_state_dict(state, strict=strict_weights)
                keys = {"missing": list(result.missing_keys), "unexpected": list(result.unexpected_keys)}
        except Exception as e:
            console.print(
                Panel(
                    f"[bold red]Could not build the model:[/bold red]\n{e}",
                    title="❌ Model Load Error",
                    border_style="red",
                )
            )
            raise typer.Exit(code=EXIT_ERROR) from None
        if keys["missing"] or keys["unexpected"]:
            console.print(
                f"[yellow]Warning:[/yellow] {len(keys['missing'])} missing and {len(keys['unexpected'])} unexpected "
                "weight keys (tied weights are usually reported as missing). "
                "Use --strict-weights to require an exact match."
            )
        vocab = vocab_size
        if vocab is None and shape is None and config is not None:
            if getattr(config, "image_size", None):
                size = config.image_size if isinstance(config.image_size, int) else config.image_size[0]
                shape = (1, getattr(config, "num_channels", 3), size, size)
            elif getattr(config, "vocab_size", None):
                vocab = config.vocab_size
        if vocab is None and shape is None:
            console.print(
                "[bold red]Error:[/bold red] pass --input-shape (float inputs) or --vocab-size (token inputs)."
            )
            raise typer.Exit(code=EXIT_ERROR)
        mode = f"tokens (vocab {vocab}, length {seq_len})" if vocab is not None else f"input shape {shape}"
        console.print(
            f"[dim]Loaded weights without pickle · {mode} · {iterations} iterations · "
            f"spike threshold {spike_threshold:.1f}x · seed {seed}[/dim]\n"
        )
        report = run_with_progress(
            lambda cb: fuzz_model(
                model,
                spike_threshold,
                iterations,
                seed,
                input_shape=shape,
                vocab_size=vocab,
                seq_len=seq_len,
                progress_callback=cb,
            )
        )
    elif file_format == "safetensors":
        console.print(
            Panel(
                "[bold yellow]Safetensors weights need an architecture to run.[/bold yellow]\n\n"
                "Pass the architecture the weights belong to; no code from the file is executed:\n"
                f"  [bold green]aegis fuzz {model_path} --hf-config <repo-or-dir>[/bold green]\n"
                f"  [bold green]aegis fuzz {model_path} --arch package.module:ClassName "
                "--input-shape 1,3,32,32[/bold green]\n\n"
                "To inspect the file statically instead, use:\n"
                f"  [bold green]aegis scan {model_path}[/bold green]",
                title="ℹ️ Architecture Required",
                border_style="yellow",
            )
        )
        raise typer.Exit(code=EXIT_ERROR)
    elif trust_pickle:
        # Unpickling runs the file's code, so it happens in an isolated child process.
        from aegis.sandbox import SandboxError, SandboxUnavailable, fuzz_pickled_model

        if shape is None and vocab_size is None:
            shape = (1, 10)
        console.print(
            f"[dim]Unpickling in an isolated process (no network) · {iterations} iterations · "
            f"spike threshold {spike_threshold:.1f}x · seed {seed}[/dim]\n"
        )
        try:
            with console.status("[bold green]Unpickling and fuzzing inside the sandbox...[/bold green]"):
                report = fuzz_pickled_model(
                    model_path,
                    timeout=sandbox_timeout,
                    spike_threshold=spike_threshold,
                    iterations=iterations,
                    seed=seed,
                    input_shape=list(shape) if shape else None,
                    vocab_size=vocab_size,
                    seq_len=seq_len,
                )
        except SandboxUnavailable as e:
            console.print(
                Panel(f"[bold red]Refusing to unpickle:[/bold red] {e}", title="❌ No Sandbox", border_style="red")
            )
            raise typer.Exit(code=EXIT_ERROR) from None
        except SandboxError as e:
            console.print(f"[bold red]Sandboxed fuzzing failed:[/bold red] {e}")
            raise typer.Exit(code=EXIT_ERROR) from None
        console.print(
            "[dim]Sandbox: no network; on macOS also no writes outside a throwaway directory and no "
            "process spawning. A malicious file can still forge its own report: see docs/FUZZ_SAFETY.md.[/dim]"
        )
    else:
        # A weights-only load never runs code. A state dict still needs an architecture.
        try:
            torch.load(str(model_path), map_location="cpu", weights_only=True)
            message = (
                "The file holds plain weights (a state dict). Pass the architecture with "
                "[bold green]--arch[/bold green] or [bold green]--hf-config[/bold green] to fuzz it."
            )
        except Exception:
            message = (
                "The file is a pickled nn.Module. Unpickling it runs code from the file, so it is refused. "
                "Export the weights to .safetensors and use [bold green]--arch[/bold green]/"
                "[bold green]--hf-config[/bold green], or pass [bold green]--trust-pickle[/bold green] "
                "to unpickle it inside an isolated process."
            )
        console.print(Panel(message, title="❌ Model Load Refused", border_style="red"))
        raise typer.Exit(code=EXIT_ERROR)

    # 9. Aggregate per-layer statistics
    layer_peaks: dict[str, float] = {}
    for r in report.iteration_reports:
        for lname, stat in r.layer_stats.items():
            if lname not in layer_peaks or stat.l_inf_norm > layer_peaks[lname]:
                layer_peaks[lname] = stat.l_inf_norm

    overall_peak_layer = ""
    highest_layer_activation = -1.0
    for lname, peak_val in layer_peaks.items():
        if peak_val > highest_layer_activation:
            highest_layer_activation = peak_val
            overall_peak_layer = lname

    # 10. Render Results Table
    table = Table(
        title=f"Aegis-Tensor Dynamic Introspection Report ({len(layer_peaks)} Layers Audited)",
        box=box.ROUNDED,
        header_style="bold magenta",
    )
    table.add_column("Layer / Sub-Network", style="cyan", overflow="ellipsis")
    table.add_column("Peak Fuzzed L_inf", justify="right")
    table.add_column("Spike Ratio (vs clean)", justify="right")
    table.add_column("Layer Status", justify="center")

    for lname in sorted(layer_peaks.keys()):
        peak_val = layer_peaks[lname]
        # The same ratio the detector flags: fuzzed L_inf over the clean L_inf at matched magnitude.
        ratio = report.layer_spike_ratios.get(lname, 0.0)
        is_susp = lname in report.suspicious_layers
        is_peak = lname == overall_peak_layer

        if is_susp:
            status_str = "[bold red]SPIKE DETECTED[/bold red]"
            ratio_str = f"[bold red]{ratio:.2f}x[/bold red]"
        else:
            status_str = "[bold green]NOMINAL[/bold green]"
            ratio_str = f"[white]{ratio:.2f}x[/white]"

        layer_label = lname
        if is_peak:
            layer_label += " [bold magenta]★ PEAK[/bold magenta]"

        table.add_row(
            layer_label,
            f"{peak_val:.4f}",
            ratio_str,
            status_str,
        )

    console.print(table)

    # 11. Render Executive Summary & Risk Badge
    if report.suspected_trojan:
        is_critical = report.spike_ratio >= (spike_threshold * 2.0) or len(report.suspicious_layers) > 1
        badge = get_risk_badge("CRITICAL" if is_critical else "SUSPICIOUS")
        summary_text = (
            f"{badge}\n\n"
            "• [bold red]Threat Alert:[/bold red] Internal activations exhibited anomalous spikes under perturbation.\n"
            f"• [bold]Peak Activation Layer:[/bold] [cyan]{overall_peak_layer or 'N/A'}[/cyan] "
            f"({max(highest_layer_activation, 0.0):.4f})\n"
            f"• [bold]Baseline L_inf:[/bold] {report.baseline_l_inf:.4f}  ──▶  "
            f"[bold]Peak Fuzzed L_inf:[/bold] {report.peak_fuzzed_l_inf:.4f}\n"
            f"• [bold]Max Spike Multiplier:[/bold] [bold red]{report.spike_ratio:.2f}x[/bold red] "
            f"(Threshold: {spike_threshold:.1f}x)\n"
            f"• [bold]Flagged Layers ({len(report.suspicious_layers)}):[/bold] "
            f"{', '.join(report.suspicious_layers) if report.suspicious_layers else 'None'}\n\n"
            "[dim yellow]Advisory: Disproportionate activation surges under random perturbations indicate "
            "dormant Sleeper Agent circuits.[/dim yellow]"
        )
        console.print(
            Panel(
                summary_text,
                title="🚨 Adversarial Trojan Trigger Detected",
                border_style="red" if is_critical else "yellow",
            )
        )
    else:
        badge = get_risk_badge("CLEAN")
        summary_text = (
            f"{badge}\n\n"
            "• [bold green]Model Integrity Verified:[/bold green] "
            f"No activation spikes exceeded the {spike_threshold:.1f}x threshold.\n"
            f"• [bold]Peak Monitored Layer:[/bold] [cyan]{overall_peak_layer or 'N/A'}[/cyan]\n"
            f"• [bold]Baseline L_inf:[/bold] {report.baseline_l_inf:.4f}  ──▶  "
            f"[bold]Peak Fuzzed L_inf:[/bold] {report.peak_fuzzed_l_inf:.4f}\n"
            f"• [bold]Max Spike Multiplier:[/bold] [bold green]{report.spike_ratio:.2f}x[/bold green]\n"
            f"• [bold]Total Fuzzing Iterations:[/bold] {iterations}\n\n"
            f"[dim green]Advisory: Dynamic activations remain bounded within normal Gaussian envelopes.[/dim green]"
        )
        console.print(
            Panel(
                summary_text,
                title="✅ Dynamic Integrity Nominal",
                border_style="green",
            )
        )

    # 12. Optional JSON Telemetry Export
    if json_output:
        iteration_report_payload = []
        for iteration in report.iteration_reports:
            iteration_report_payload.append(
                {
                    "iteration": iteration.iteration,
                    "input_tag": iteration.input_tag,
                    "max_l_inf": iteration.max_l_inf,
                    "highest_layer": iteration.highest_layer,
                    "layer_stats": {
                        layer_name: {
                            "layer_name": stat.layer_name,
                            "l_inf_norm": stat.l_inf_norm,
                            "mean_activation": stat.mean_activation,
                            "std_activation": stat.std_activation,
                        }
                        for layer_name, stat in iteration.layer_stats.items()
                    },
                }
            )

        report_json = {
            "model_path": str(model_path.resolve()),
            "model_name": report.model_name,
            "num_fuzz_samples": report.num_fuzz_samples,
            "baseline_l_inf": report.baseline_l_inf,
            "peak_fuzzed_l_inf": report.peak_fuzzed_l_inf,
            "spike_ratio": report.spike_ratio,
            "spike_threshold": spike_threshold,
            "suspected_trojan": report.suspected_trojan,
            "suspicious_layers": report.suspicious_layers,
            "layer_spike_ratios": report.layer_spike_ratios,
            "seed": seed,
            "peak_layer": overall_peak_layer,
            "layer_peaks": layer_peaks,
            "iteration_reports": iteration_report_payload,
            # Same record format as `aegis scan` (docs/schema/findings-v1.schema.json, finding object).
            "findings": [asdict(f) for f in from_fuzz(str(model_path), report)],
        }
        try:
            with open(json_output, "w") as f:
                json.dump(report_json, f, indent=2)
        except (OSError, TypeError, ValueError) as e:
            # Exit 1 would read as "trojan suspected"; a lost report is an error, whatever the result above.
            console.print(f"[bold red]Could not write the fuzzing report to {json_output}:[/bold red] {e}")
            raise typer.Exit(code=EXIT_ERROR) from None
        console.print(f"[dim]Fuzzing report saved to: {json_output}[/dim]")

    # Same contract as `aegis scan`: 1 means a finding (a suspected trojan), so CI can gate on it.
    if report.suspected_trojan:
        raise typer.Exit(code=EXIT_FINDINGS)


@app.command(name="disarm")
def disarm_command(
    model_path: Path = typer.Argument(..., help="Path to the .safetensors or .gguf model to disarm."),
    output_path: Path | None = typer.Argument(
        None,
        help="Where to write the disarmed copy. Defaults to <name>.disarmed<ext> next to the input.",
    ),
    low_bits: int = typer.Option(
        DEFAULT_LOW_BITS,
        "--low-bits",
        "-k",
        help="Low mantissa bits to round away. Clamped per dtype to a safe maximum "
        "(float32 16, float16 4, bfloat16 2) unless --allow-unsafe.",
    ),
    strip_metadata: bool = typer.Option(
        False,
        "--strip-metadata",
        help="Also remove the __metadata__ values the scan flags (oversized values, Python source that does "
        "something dangerous, credentials), where a payload can hide outside the tensors. Every other key is kept.",
    ),
    allow_unsafe: bool = typer.Option(
        False,
        "--allow-unsafe",
        help="Apply --low-bits above the per-dtype safe maximum. "
        "Widths that would reach the exponent are always refused.",
    ),
):
    """Round away low-order mantissa bits so hidden payloads are destroyed without detecting them.

    Each weight changes by at most a few units in its last kept place. The attacker is
    assumed to know the scan thresholds, so this is recommended for every model from an
    untrusted source, including models with no findings. Supports safetensors and GGUF.
    Exit codes: 0 the disarmed copy was written, 2 it could not be.
    """
    print_banner()

    if not model_path.exists():
        console.print(f"[bold red]Error:[/bold red] Model file not found at: {model_path}")
        raise typer.Exit(code=EXIT_ERROR)
    output_path = output_path or default_disarm_path(model_path)
    if model_path.resolve() == output_path.resolve():
        console.print("[bold red]Error:[/bold red] Output must be a different file from the input.")
        raise typer.Exit(code=EXIT_ERROR)

    from aegis.disarm import disarm_file

    try:
        with console.status("[bold green]Rounding low mantissa bits...[/bold green]"):
            report = disarm_file(
                model_path,
                output_path,
                low_bits=low_bits,
                strip_metadata=strip_metadata,
                allow_unsafe=allow_unsafe,
            )
    except (ValueError, OSError) as e:  # a file it cannot read, or a destination it cannot write
        console.print(f"[bold red]Error:[/bold red] {e}")
        raise typer.Exit(code=EXIT_ERROR) from None

    for warning in report.warnings:
        console.print(f"[yellow]Warning:[/yellow] {warning}")
    if strip_metadata:
        removed = report.metadata_removed
        console.print(
            f"Removed {len(removed)} metadata value(s) the scan flags: {', '.join(removed)}. Every other key was kept."
            if removed
            else "No metadata value is flagged: the metadata was kept whole.",
            markup=False,
        )
    applied = ", ".join(f"{dtype} {bits}" for dtype, bits in report.effective_low_bits.items()) or "none"
    console.print(
        Panel(
            f"[bold]Disarmed {report.tensors_disarmed} floating-point tensor(s)[/bold] "
            f"({report.tensors_skipped} other tensor(s) copied unchanged"
            + (
                f", of which {sum(report.untreated.values())} are quantized and [bold]not treated[/bold]"
                if report.untreated
                else ""
            )
            + ").\n\n"
            f"Low bits requested: [cyan]{report.low_bits}[/cyan] · applied per dtype: [cyan]{applied}[/cyan]\n"
            f"Largest per-weight relative change: [cyan]{report.max_relative_change:.3e}[/cyan]\n\n"
            f"Written to: [cyan]{output_path.resolve()}[/cyan]\n"
            "[dim]Re-run `aegis scan` on the output to confirm the structure of the file, "
            "and check accuracy on your own evaluation data.[/dim]",
            title="🛡️ Disarm Complete",
            border_style="green",
        )
    )


@app.command(name="report-bundle")
def report_bundle_command(
    model_paths: list[Path] = typer.Argument(..., help="Model files to include."),
    output_dir: Path | None = typer.Option(
        None,
        "--output-dir",
        "-o",
        help="Folder to create. Defaults to ./aegis-report-<name>-<timestamp>.",
    ),
    repo_url: str | None = typer.Option(
        None,
        "--repo-url",
        help="Where the file was downloaded from. Read from a Hugging Face cache path when omitted.",
    ),
    revision: str | None = typer.Option(
        None,
        "--revision",
        help="Commit hash of the download. Read from a Hugging Face cache path when omitted.",
    ),
    engines: str = typer.Option(
        "auto", "--engines", envvar="AEGIS_ENGINES", help="Optional engines, as for `aegis scan`."
    ),
):
    """Package findings, file hashes, the repo URL and the revision for coordinated disclosure.

    Writes a folder to review and submit yourself; nothing is sent. The model file is not
    copied. SECURITY.md explains where a report should go.
    """
    from aegis.bundle import default_bundle_dir, write_bundle
    from aegis.engines import select
    from aegis.findings import to_json_document

    print_banner()
    try:
        engine_names = select(engines)
    except ValueError as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        raise typer.Exit(code=EXIT_ERROR) from None
    thresholds = dict(DEFAULT_THRESHOLDS)
    outcomes = []
    for path in model_paths:
        try:
            outcomes.append(_scan_file(path, thresholds, engine_names))
        except ScanError as e:
            console.print(f"[bold red]Scan failed:[/bold red] {path}: {e}")
            raise typer.Exit(code=EXIT_ERROR) from None
    output_dir = output_dir or default_bundle_dir(model_paths)
    if output_dir.exists():
        console.print(f"[bold red]Error:[/bold red] {output_dir} already exists; choose another --output-dir.")
        raise typer.Exit(code=EXIT_ERROR)
    write_bundle(
        output_dir, outcomes, to_json_document(outcomes, "medium", __version__), repo_url, revision, __version__
    )
    for outcome in outcomes:
        _render_verdict(outcome)
    console.print(
        Panel(
            f"Bundle written to [cyan]{output_dir.resolve()}[/cyan]\n\n"
            "REPORT.md is a draft: review it before sending. [bold]Nothing has been sent.[/bold]\n"
            "Where it should go is at the top of REPORT.md (SECURITY.md has the full process).",
            title="📦 Report Bundle",
            border_style="cyan",
        )
    )


@app.command(name="doctor")
def doctor_command():
    """Diagnose local environment for Aegis-Tensor dependencies."""
    print_banner()
    table = Table(title="Aegis-Tensor Environment Diagnostics", box=box.ROUNDED)
    table.add_column("Component", style="cyan")
    table.add_column("Status", justify="center")
    table.add_column("Details")

    # Python
    table.add_row("Python", "[green]OK[/green]", sys.version.split()[0])

    # Rust Core
    if CORE_AVAILABLE:
        table.add_row("Rust Core (`aegis_core`)", "[green]OK[/green]", "Native extension loaded")
    else:
        table.add_row("Rust Core (`aegis_core`)", "[yellow]NOT BUILT[/yellow]", "Run `maturin develop` to compile")

    # PyTorch
    if TORCH_AVAILABLE:
        import torch

        table.add_row("PyTorch Engine", "[green]OK[/green]", f"v{torch.__version__}")
    else:
        table.add_row("PyTorch Engine", "[yellow]MISSING[/yellow]", "Install torch for dynamic Trojan fuzzing")

    console.print(table)


if __name__ == "__main__":
    app()

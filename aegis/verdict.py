"""One verdict per file, with the next step to take (see SECURITY.md).

  CRITICAL           do not load: a code-execution payload or a file that loads code
  SUSPICIOUS         statistical or structural anomaly: disarm, or get the file elsewhere
  NO KNOWN FINDINGS  nothing known was found; disarm is still recommended, because the
                     rules are public and a payload can be tuned to stay under them

A sampled weight scan of a remote file (`aegis scan hf://... --sample-weights`) that read only
part of the tensor data and found nothing is labelled NO KNOWN FINDINGS IN SAMPLE: its level is
still no_known_findings, but the label and reason say what was not read, so it is never taken
for a full scan.

Each finding also says how a confirmed problem should be disclosed: to the platform
first (clearly malicious: never contact the uploader, who may be the attacker), to the
owner privately (probably accidental), or not at all.
"""

from typing import Any

from aegis.disarm import default_disarm_path

CRITICAL, SUSPICIOUS, NO_KNOWN_FINDINGS = "critical", "suspicious", "no_known_findings"
LABELS = {CRITICAL: "CRITICAL: do not load", SUSPICIOUS: "SUSPICIOUS", NO_KNOWN_FINDINGS: "NO KNOWN FINDINGS"}
SAMPLED_LABEL = "NO KNOWN FINDINGS IN SAMPLE"
DISARMABLE = {"safetensors", "gguf"}
PICKLE_FORMATS = {"pickle", "pytorch-legacy", "zip", "tar", "7z", "npy"}

# How to disclose a confirmed finding, by rule.
PLATFORM, OWNER, NONE = "platform", "owner", "none"
ROUTE = {
    # Code execution, obfuscation and deliberate hiding: the uploader may be the attacker.
    **{
        rule: PLATFORM
        for rule in (
            "AEGIS-P001",
            "AEGIS-P003",
            "AEGIS-P004",
            "AEGIS-P006",
            "AEGIS-P007",
            "AEGIS-G001",
            "AEGIS-K001",
            "AEGIS-X001",
            "AEGIS-T002",
            "AEGIS-T003",
            "AEGIS-T004",
            "AEGIS-H001",
            "AEGIS-H002",
            "AEGIS-H003",
            "AEGIS-B001",
        )
    },
    # Insecure or careless, most likely not malicious.
    **{rule: OWNER for rule in ("AEGIS-H004", "AEGIS-P002", "AEGIS-P008", "AEGIS-K002", "AEGIS-X003")},
}


def route_for(rule: str) -> str:
    return ROUTE.get(rule, NONE)


def percent(fraction: float) -> str:
    """A read fraction for people: never rounded up to 100% or down to 0%."""
    if fraction <= 0:
        return "0%"
    if fraction >= 1:
        return "100%"
    if fraction < 0.001:
        return "<0.1%"
    return f"{min(fraction * 100, 99.9):.1f}%"


def _sampled(sample: dict[str, Any]) -> str:
    return (
        f"sampled scan: {percent(sample['fraction_read'])} of the tensor bytes read, "
        f"{sample['tensors_not_read']} of {sample['tensors']} tensor(s) not read"
    )


def file_verdict(
    path: str,
    file_format: str | None,
    findings: list[Any],
    error: str | None = None,
    sample: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Verdict for one scanned file. ``findings`` are aegis.findings.Finding objects; ``sample`` is the
    WeightSample.summary() of a sampled weight scan."""
    severities = {f.severity for f in findings}
    is_remote = str(path).startswith("hf://")
    disarm = (
        f"aegis disarm {path} {default_disarm_path(path)}" if (file_format in DISARMABLE and not is_remote) else None
    )
    if error:
        return {
            "level": SUSPICIOUS,
            "label": LABELS[SUSPICIOUS],
            "reason": f"the file could not be scanned: {error}",
            "next_step": "Do not load a file Aegis could not read. Get it from another source.",
            "command": None,
            "disclosure": NONE,
        }
    routes = {route_for(f.rule) for f in findings if f.severity != "low"}
    disclosure = PLATFORM if PLATFORM in routes else OWNER if OWNER in routes else NONE
    if "critical" in severities:
        rules = sorted({f.rule for f in findings if f.severity == "critical"})
        cmd = f"aegis report-bundle {path}" if not is_remote else None
        partial = f" ({_sampled(sample)})" if sample and not sample["complete"] else ""
        return {
            "level": CRITICAL,
            "label": LABELS[CRITICAL],
            "reason": f"critical finding(s): {', '.join(rules)}{partial}",
            "next_step": "Do not load this file. Quarantine it (move it out of every model directory) and report "
            "it to the platform, not the uploader (SECURITY.md). `aegis report-bundle` prepares "
            "the report.",
            "command": cmd,
            "disclosure": PLATFORM,
        }
    if severities & {"high", "medium"}:
        rules = sorted({f.rule for f in findings if f.severity in ("high", "medium")})
        if "AEGIS-H008" in rules:
            step = "Format cannot be inspected remotely. Download the file to scan with aegis scan."
        elif disarm:
            step = (
                "Run `aegis disarm`, then scan the output again. If findings remain (overwritten tensors, "
                "tampered structure), get the file from another source."
            )
        else:
            step = "Get the file from another source, or inspect the findings before loading it."
        partial = f" ({_sampled(sample)})" if sample and not sample["complete"] else ""
        return {
            "level": SUSPICIOUS,
            "label": LABELS[SUSPICIOUS],
            "reason": f"finding(s): {', '.join(rules)}{partial}",
            "next_step": step,
            "command": disarm,
            "disclosure": disclosure,
        }
    if is_remote and sample is not None and not sample["complete"]:
        return {
            "level": NO_KNOWN_FINDINGS,
            "label": SAMPLED_LABEL,
            "reason": f"no finding at medium severity or above in the bytes read; the rest of the file was not read "
            f"({_sampled(sample)})",
            "next_step": "This was a sampled scan: a payload between the slices read is not seen. Download the "
            "file and run aegis scan on it before loading it.",
            "command": None,
            "disclosure": disclosure,
        }
    if is_remote and sample is not None:
        step = (
            "Every tensor was read in full over range requests and no known finding was found. The rules are "
            "public and a payload can be tuned to stay under them: download the file and disarm it before loading."
        )
    elif is_remote and file_format in DISARMABLE:
        step = (
            "Header-only inspection found no known findings. Download the file to inspect weights and tensor "
            "statistics."
        )
    elif disarm:
        step = (
            "Disarm recommended: no known payload was found, but the rules are public and a payload can be "
            "tuned to stay under them. Disarming removes anything in the low-order bits."
        )
    elif file_format in PICKLE_FORMATS:
        step = (
            "No dangerous imports found, but pickle files can run code when loaded. Prefer a safetensors or "
            "GGUF version of this model."
        )
    else:
        step = "No known findings. This does not prove the file is safe."
    if disclosure == NONE and file_format in PICKLE_FORMATS - {"npy"}:
        disclosure = OWNER  # an insecure format: suggest a safetensors version to the owner
    return {
        "level": NO_KNOWN_FINDINGS,
        "label": LABELS[NO_KNOWN_FINDINGS],
        "reason": "no finding at medium severity or above",
        "next_step": step,
        "command": disarm,
        "disclosure": disclosure,
    }


def overall(verdicts: list[dict[str, Any]]) -> dict[str, Any]:
    order = [NO_KNOWN_FINDINGS, SUSPICIOUS, CRITICAL]
    worst = max((v["level"] for v in verdicts), key=order.index, default=NO_KNOWN_FINDINGS)
    sampled = worst == NO_KNOWN_FINDINGS and any(v["label"] == SAMPLED_LABEL for v in verdicts)
    return {
        "level": worst,
        "label": SAMPLED_LABEL if sampled else LABELS[worst],
        "files": {level: sum(1 for v in verdicts if v["level"] == level) for level in order},
    }

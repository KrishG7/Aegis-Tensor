"""False-positive check of the config-target rules (AEGIS-I001 to I003, K20) on public NeMo and Uni2TS models.

The most downloaded Hub repositories of the `nemo` library are listed, each resolved to a commit,
and the config members of each `.nemo` archive (at most MAX_FILES_PER_REPO per repository) are read
over HTTP range requests: the tar headers are walked one 512-byte block at a time and only the
YAML, YML and JSON members are fetched, so no checkpoint is downloaded and nothing is loaded. The
`config.json` of Salesforce's Uni2TS (Moirai) models is fetched whole. Each config is checked by
`aegis.configscan.check_config` and every finding is recorded. A gzipped `.nemo` cannot be read in
place and is listed as not read.

Usage:
    python benchmarks/nemo_configs.py              # fetch, check, write the results and the report
    python benchmarks/nemo_configs.py --report-only
"""

from __future__ import annotations

import argparse
import json
import sys
import tarfile
import time
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from aegis import hub  # noqa: E402
from aegis.configscan import check_config, read_json  # noqa: E402
from aegis.picklescan import CONFIG_SUFFIXES, PickleScanResult  # noqa: E402
from aegis.yamlread import read_yaml  # noqa: E402
from benchmarks.fingerprint import detection_fingerprint  # noqa: E402

RESULTS_PATH = ROOT / "benchmarks" / "results" / "nemo_configs.json"
REPORT_PATH = ROOT / "docs" / "nemo_configs.md"
NEMO_REPOS = 60
MAX_FILES_PER_REPO = 2
MAX_TAR_HEADERS = 400
MAX_CONFIG_BYTES = 4 << 20
UNI2TS_REPOS = [
    "Salesforce/moirai-1.0-R-small",
    "Salesforce/moirai-1.0-R-base",
    "Salesforce/moirai-1.0-R-large",
    "Salesforce/moirai-1.1-R-small",
    "Salesforce/moirai-1.1-R-base",
    "Salesforce/moirai-1.1-R-large",
    "Salesforce/moirai-moe-1.0-R-small",
    "Salesforce/moirai-moe-1.0-R-base",
    "Salesforce/moirai-2.0-R-small",
]


def _url(repo: str, sha: str, filename: str) -> str:
    return (
        f"https://huggingface.co/{urllib.parse.quote(repo, safe='/')}/resolve/"
        f"{urllib.parse.quote(sha, safe='')}/{urllib.parse.quote(filename, safe='/')}"
    )


def _range(url: str, start: int, length: int) -> bytes:
    status, body = hub._http_get(url, headers={"Range": f"bytes={start}-{start + length - 1}"}, limit=length)
    if status != 206 or len(body) != length:
        raise OSError(f"range {start}+{length}: status {status}, {len(body)} bytes")
    return body


def nemo_repos(limit: int) -> list[str]:
    url = f"https://huggingface.co/api/models?filter=nemo&sort=downloads&direction=-1&limit={limit}"
    status, body = hub._http_get(url, headers={"User-Agent": "aegis-tensor"})
    if status != 200:
        raise OSError(f"model list: status {status}")
    return [entry["id"] for entry in json.loads(body)]


def tar_configs(url: str) -> tuple[list[tuple[str, bytes]], int, str]:
    """(config members, headers read, note) of the uncompressed tar at ``url``, read through headers only."""
    first = _range(url, 0, 512)
    if first[:2] == b"\x1f\x8b":
        return [], 0, "gzipped: not readable in place"
    configs, offset, headers, block, long_name = [], 0, 0, first, None
    while headers < MAX_TAR_HEADERS:
        if block == b"\0" * 512:
            break
        info = tarfile.TarInfo.frombuf(block, tarfile.ENCODING, "surrogateescape")
        headers += 1
        data_start = offset + 512
        name = long_name or info.name
        long_name = None
        if info.type in (tarfile.GNUTYPE_LONGNAME, b"x", b"g"):
            extra = _range(url, data_start, info.size)
            if info.type == tarfile.GNUTYPE_LONGNAME:
                long_name = extra.rstrip(b"\0").decode("utf-8", "replace")
            else:
                for line in extra.decode("utf-8", "replace").splitlines():
                    if " path=" in line:
                        long_name = line.split(" path=", 1)[1]
        elif info.isfile() and name.lower().endswith(CONFIG_SUFFIXES) and info.size <= MAX_CONFIG_BYTES:
            configs.append((name, _range(url, data_start, info.size) if info.size else b""))
        offset = data_start + -(-info.size // 512) * 512
        try:
            block = _range(url, offset, 512)
        except OSError:
            break  # end of the file
    return configs, headers, ""


def _targets(member: str, data: bytes) -> int:
    read = read_json(data) if member.lower().endswith(".json") else read_yaml(data)
    from aegis.configscan import _targets as targets

    return sum(len(targets(document)) for document in read.documents)


def _check(label: str, member: str, data: bytes) -> dict:
    result = PickleScanResult(path=label)
    check_config(data, result, f"{label}:{member}", member)
    return {
        "member": member,
        "bytes": len(data),
        "targets": _targets(member, data),
        "findings": [{"code": f.code, "severity": f.severity, "message": f.message} for f in result.findings],
    }


def run() -> dict:
    rows = []
    for repo in nemo_repos(NEMO_REPOS):
        started = time.monotonic()
        try:
            info = hub.resolve(repo)
        except hub.HubError as error:
            rows.append({"repo": repo, "kind": "nemo", "error": str(error), "files": []})
            continue
        archives = sorted((f for f in info.files if f.endswith(".nemo")), key=lambda f: (f.count("/"), f))
        files = []
        for filename in archives[:MAX_FILES_PER_REPO]:
            try:
                configs, headers, note = tar_configs(_url(repo, info.sha, filename))
            except (OSError, tarfile.TarError) as error:
                files.append({"file": filename, "note": f"not read: {error}", "configs": []})
                continue
            checked = [_check(filename, member, data) for member, data in configs]
            files.append({"file": filename, "headers": headers, "note": note, "configs": checked})
        rows.append(
            {
                "repo": repo,
                "kind": "nemo",
                "sha": info.sha,
                "files": files,
                "seconds": round(time.monotonic() - started, 1),
            }
        )
        print(f"{repo}: {len(files)} .nemo files", file=sys.stderr)
    for repo in UNI2TS_REPOS:
        try:
            info = hub.resolve(repo)
            status, body = hub._http_get(_url(repo, info.sha, "config.json"), limit=MAX_CONFIG_BYTES)
        except hub.HubError as error:
            rows.append({"repo": repo, "kind": "uni2ts", "error": str(error), "files": []})
            continue
        if status != 200:
            rows.append({"repo": repo, "kind": "uni2ts", "error": f"config.json: status {status}", "files": []})
            continue
        files = [{"file": "config.json", "note": "", "configs": [_check("config.json", "config.json", body)]}]
        rows.append({"repo": repo, "kind": "uni2ts", "sha": info.sha, "files": files})
        print(f"{repo}: config.json", file=sys.stderr)
    return {"detection_fingerprint": detection_fingerprint(), "max_files_per_repo": MAX_FILES_PER_REPO, "repos": rows}


def _summary(findings: list[dict]) -> str:
    counts: dict[str, int] = {}
    for finding in findings:
        counts[finding["code"]] = counts.get(finding["code"], 0) + 1
    return ", ".join(f"{code} ({n})" if n > 1 else code for code, n in sorted(counts.items())) or "none"


def report(results: dict) -> str:
    configs = [
        (row, entry, config) for row in results["repos"] for entry in row["files"] for config in entry["configs"]
    ]
    flagged = [item for item in configs if item[2]["findings"]]
    targets = sum(config["targets"] for _, _, config in configs)
    unread = [(row, entry) for row in results["repos"] for entry in row["files"] if entry.get("note")]
    archives = sum(1 for row in results["repos"] if row["kind"] == "nemo" for _ in row["files"])
    repos = [row for row in results["repos"] if row["files"]]
    by_code: dict[str, int] = {}
    for _, _, config in configs:
        for finding in config["findings"]:
            by_code[finding["code"]] = by_code.get(finding["code"], 0) + 1
    lines = [
        "# Config-target rules on public NeMo and Uni2TS models",
        "",
        "Generated by `benchmarks/nemo_configs.py` (data in benchmarks/results/nemo_configs.json), detection "
        f"fingerprint `{results['detection_fingerprint']}`. The most downloaded Hub repositories of the `nemo` "
        f"library were resolved to a commit, and the YAML, YML and JSON members of each `.nemo` archive (at most "
        f"{results['max_files_per_repo']} per repository) were read over HTTP range requests through the tar headers: "
        "no checkpoint was downloaded and nothing was loaded or built. The `config.json` of Salesforce's Uni2TS "
        "(Moirai) models was fetched whole. Every file is assumed clean.",
        "",
        f"**{len(configs)} configs from {archives} `.nemo` archives and {len(UNI2TS_REPOS)} Uni2TS repositories "
        f"({len(repos)} repositories in all), holding {targets} targets.** "
        + (
            f"{len(flagged)} configs raised a finding: "
            + ", ".join(f"{code} {n}" for code, n in sorted(by_code.items()))
            + ". Each is listed below with its reason."
            if flagged
            else "None raised a finding."
        ),
        "",
        "| Repository | Commit | File | Config | Bytes | Targets | Findings |",
        "|---|---|---|---|---|---|---|",
    ]
    for row, entry, config in configs:
        lines.append(
            f"| {row['repo']} | `{row['sha'][:12]}` | `{entry['file']}` | `{config['member']}` | {config['bytes']:,} | "
            f"{config['targets']} | {_summary(config['findings'])} |"
        )
    if flagged:
        lines += [
            "",
            "## Configs with findings",
            "",
            "A tar may hold several members of the same name (an archive appended to); each is checked, and a "
            "finding repeated across them is listed once with its count.",
            "",
        ]
        counted: dict[str, int] = {}
        for row, entry, config in flagged:
            for finding in config["findings"]:
                line = f"- {row['repo']} `{entry['file']}:{config['member']}`: {finding['message']}"
                counted[line] = counted.get(line, 0) + 1
        lines += [line + (f" (x{n})" if n > 1 else "") for line, n in counted.items()]
    if unread:
        lines += ["", "## Archives not read", ""]
        lines += [f"- {row['repo']} `{entry['file']}`: {entry['note']}" for row, entry in unread]
    skipped = [row for row in results["repos"] if not row["files"]]
    if skipped:
        lines += ["", "Repositories with no `.nemo` archive or `config.json`, or that could not be resolved:", ""]
        lines += [f"- {row['repo']}: {row.get('error', 'no .nemo archive')}" for row in skipped]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--report-only", action="store_true", help="rewrite the report from the saved results")
    args = parser.parse_args()
    if args.report_only:
        results = json.loads(RESULTS_PATH.read_text())
    else:
        results = run()
        RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n")
    REPORT_PATH.write_text(report(results))
    print(f"wrote {REPORT_PATH.relative_to(ROOT)}", file=sys.stderr)


if __name__ == "__main__":
    main()

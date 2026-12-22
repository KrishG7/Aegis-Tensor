"""False-positive check of the Keras rules (AEGIS-K001 to K005, K15) on public Hugging Face models.

Lists the most downloaded Hub repositories with the `keras` tag, resolves each to a commit SHA,
and reads only `config.json` from each `.keras` archive using HTTP range requests over the zip
central directory (no weights are downloaded and nothing is imported or executed). Each config is
parsed with duplicate-key reporting and checked by `aegis.modelformats._check_keras_config`.

Usage:
    python benchmarks/keras_configs.py              # fetch, check, write results and report
    python benchmarks/keras_configs.py --report-only
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import time
import urllib.parse
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from aegis import hub  # noqa: E402
from aegis.modelformats import ModelFormatResult, _check_keras_config, _load_keras_json  # noqa: E402
from benchmarks.fingerprint import detection_fingerprint  # noqa: E402

RESULTS_PATH = ROOT / "benchmarks" / "results" / "keras_configs.json"
REPORT_PATH = ROOT / "docs" / "keras_configs.md"
KERAS_REPOS = 20
MAX_FILES_PER_REPO = 2
MAX_CONFIG_BYTES = 4 << 20
EOCD_TAIL_BYTES = 65557  # 22-byte EOCD + max 65535-byte zip comment


def _url(repo: str, sha: str, filename: str) -> str:
    return (
        f"https://huggingface.co/{urllib.parse.quote(repo, safe='/')}/resolve/"
        f"{urllib.parse.quote(sha, safe='')}/{urllib.parse.quote(filename, safe='/')}"
    )


def _range(url: str, start: int, length: int) -> bytes:
    status, body = hub._http_get(
        url, headers={"Range": f"bytes={start}-{start + length - 1}"}, limit=length, timeout=15
    )
    if status != 206 or len(body) != length:
        raise OSError(f"range {start}+{length}: status {status}, {len(body)} bytes")
    return body


def keras_repos(limit: int) -> list[str]:
    url = f"https://huggingface.co/api/models?filter=keras&sort=downloads&direction=-1&limit={limit}"
    status, body = hub._http_get(url, headers={"User-Agent": "aegis-tensor"})
    if status != 200:
        raise OSError(f"model list: status {status}")
    return [entry["id"] for entry in json.loads(body)]


def read_zip_configs(url: str, file_size: int) -> list[bytes]:
    """Read every ``config.json`` entry from a remote zip archive via HTTP range requests."""
    tail_len = min(file_size, EOCD_TAIL_BYTES)
    tail = _range(url, file_size - tail_len, tail_len)
    eocd_pos = tail.rfind(b"PK\x05\x06")
    if eocd_pos < 0 or eocd_pos + 22 > len(tail):
        raise OSError("zip EOCD signature not found")
    _disk, _cd_disk, _entries_disk, entries, cd_size, cd_offset = struct.unpack_from("<HHHHII", tail, eocd_pos + 4)
    if cd_offset == 0xFFFFFFFF or cd_size == 0xFFFFFFFF or entries == 0xFFFF:
        raise OSError("zip64 archive not read in place")
    cd = _range(url, cd_offset, cd_size)
    pos, found = 0, []
    for _ in range(entries):
        if pos + 46 > len(cd) or cd[pos : pos + 4] != b"PK\x01\x02":
            break
        method = struct.unpack_from("<H", cd, pos + 10)[0]
        comp_size, uncomp_size = struct.unpack_from("<II", cd, pos + 20)
        name_len, extra_len, comment_len = struct.unpack_from("<HHH", cd, pos + 28)
        local_offset = struct.unpack_from("<I", cd, pos + 42)[0]
        name = cd[pos + 46 : pos + 46 + name_len].decode("utf-8", "replace")
        pos += 46 + name_len + extra_len + comment_len
        if name != "config.json":
            continue
        if comp_size > MAX_CONFIG_BYTES or uncomp_size > MAX_CONFIG_BYTES:
            raise OSError(f"config.json exceeds {MAX_CONFIG_BYTES:,} bytes")
        lh = _range(url, local_offset, 30)
        if lh[:4] != b"PK\x03\x04":
            raise OSError("bad local header for config.json")
        lh_name_len, lh_extra_len = struct.unpack_from("<HH", lh, 26)
        raw = _range(url, local_offset + 30 + lh_name_len + lh_extra_len, comp_size)
        if method == 0:
            found.append(raw)
        elif method == 8:
            found.append(zlib.decompress(raw, -zlib.MAX_WBITS, MAX_CONFIG_BYTES + 1)[: MAX_CONFIG_BYTES + 1])
        else:
            raise OSError(f"unsupported zip compression method {method}")
    return found


def run(limit: int) -> dict:
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    entries: list[dict] = []
    skipped: list[dict] = []
    for repo in keras_repos(limit):
        api_url = f"https://huggingface.co/api/models/{urllib.parse.quote(repo, safe='/')}?blobs=true"
        status, body = hub._http_get(api_url, headers={"User-Agent": "aegis-tensor"}, timeout=15)
        if status != 200:
            skipped.append({"repo": repo, "reason": f"api status {status}"})
            continue
        meta = json.loads(body)
        sha = meta.get("sha") or "main"
        keras_files = [
            s for s in meta.get("siblings", []) if s.get("rfilename", "").endswith(".keras") and s.get("size")
        ][:MAX_FILES_PER_REPO]
        if not keras_files:
            skipped.append({"repo": repo, "reason": "no .keras file"})
            continue
        print(f"{repo}: {len(keras_files)} .keras file(s)", flush=True)
        for sibling in keras_files:
            filename = sibling["rfilename"]
            size = int(sibling["size"])
            label = f"{repo}/{filename}"
            try:
                configs = read_zip_configs(_url(repo, sha, filename), size)
            except (OSError, TimeoutError, zlib.error, struct.error) as error:
                print(f"  skipped {filename}: {error}", flush=True)
                skipped.append({"repo": repo, "file": filename, "reason": str(error)})
                continue
            if not configs:
                skipped.append({"repo": repo, "file": filename, "reason": "no config.json"})
                continue
            result = ModelFormatResult(path=label, format="keras")
            for raw in configs:
                config, dup_keys = _load_keras_json(raw)
                if dup_keys:
                    result.add("SUSPICIOUS", f"duplicate key(s): {dup_keys}", label, code="container_unreadable")
                _check_keras_config(config, result, label)
            entries.append(
                {
                    "repo": repo,
                    "sha": sha,
                    "file": filename,
                    "size": size,
                    "findings": [
                        {"code": f.code, "severity": f.severity, "message": f.message, "location": f.location}
                        for f in result.findings
                    ],
                }
            )
    return {
        "generated_at": started,
        "fingerprint": detection_fingerprint(),
        "repos_queried": limit,
        "files_checked": len(entries),
        "files_flagged": sum(1 for e in entries if e["findings"]),
        "entries": entries,
        "skipped": skipped,
    }


def render_report(data: dict) -> str:
    lines = [
        "# Keras Config False-Positive Check (K15)",
        "",
        f"Generated: `{data['generated_at']}` · Detection fingerprint: `{data['fingerprint']}`",
        "",
        f"Checked **{data['files_checked']}** `.keras` files across up to **{data['repos_queried']}** "
        f"popular Hugging Face `keras` repositories over HTTP range requests (no weights downloaded). "
        f"Flagged: **{data['files_flagged']}**.",
        "",
        "| Repo | File | Findings |",
        "|---|---|---|",
    ]
    for entry in data["entries"]:
        summary = ", ".join(f"{f['code']} ({f['severity']})" for f in entry["findings"]) or "none"
        lines.append(f"| `{entry['repo']}` | `{entry['file']}` | {summary} |")
    if data["skipped"]:
        lines.extend(["", "## Skipped", ""])
        for item in data["skipped"]:
            lines.append(f"- `{item['repo']}` {item.get('file', '')}: {item['reason']}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=KERAS_REPOS)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.report_only:
        data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    else:
        data = run(args.limit)
        RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        RESULTS_PATH.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    REPORT_PATH.write_text(render_report(data), encoding="utf-8")
    print(f"checked {data['files_checked']} files, flagged {data['files_flagged']}")


if __name__ == "__main__":
    main()

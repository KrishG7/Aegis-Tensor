"""Remote model inspection via HTTP range requests on Hugging Face Hub.

Allows inspecting model headers, metadata, secrets, and repository structure before
downloading full model checkpoints over the network.
"""

from __future__ import annotations

import http.client
import json
import struct
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from aegis.findings import (
    RULE_BY_CODE,
    Finding,
    _make,
)
from aegis.formatscan import (
    FormatFinding,
    FormatScanResult,
    scan_safetensors_header_bytes,
)
from aegis.picklescan import PickleScanResult, SourceReadStopped, scan_pickle_source

# safetensors format caps the header length at 100 MB.
MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024

# Hard cap for GGUF header inspection via dynamic range growth.
MAX_GGUF_HEADER_BYTES = 64 * 1024 * 1024
INITIAL_GGUF_CHUNK = 1 * 1024 * 1024

# Most bytes a remote pickle scan may fetch. A PyTorch zip checkpoint needs only its index and its
# non-tensor entries (data.pkl is kilobytes to a few megabytes), a legacy one only the pickles before
# its storages. A file that needs more is reported as needing a download, never as clean.
MAX_REMOTE_PICKLE_BYTES = 64 * 1024 * 1024
# Bytes per range request: reads are rounded up to whole blocks and cached, so walking a pickle
# opcode by opcode costs one request per block, not one per opcode.
REMOTE_BLOCK_BYTES = 256 * 1024

INSPECTED_EXTENSIONS = (".safetensors", ".gguf")
PICKLE_EXTENSIONS = (".bin", ".pt", ".pth", ".pkl", ".ckpt")
UNINSPECTED_EXTENSIONS = (
    ".onnx",
    ".keras",
    ".h5",
    ".hdf5",
    ".npy",
    ".npz",
    ".7z",
    ".zip",
    ".tar",
    ".tar.gz",
    ".tgz",
    ".joblib",
    ".msgpack",
)
ALL_MODEL_EXTENSIONS = (*INSPECTED_EXTENSIONS, *PICKLE_EXTENSIONS, *UNINSPECTED_EXTENSIONS)
MODEL_EXTENSIONS = ALL_MODEL_EXTENSIONS


class HubError(ValueError):
    """A Hugging Face repository or file could not be resolved or fetched."""


def _http_get(
    url: str,
    headers: dict[str, str] | None = None,
    limit: int | None = None,
    timeout: float = 30,
) -> tuple[int, bytes]:
    """Single network access gateway for all Hub operations.

    Tests monkeypatch this function and make no live network calls.

    When *limit* is given, at most ``limit + 1`` bytes are read from the
    response body. Reading one byte over the limit lets callers detect when a
    server has ignored the ``Range`` header and is sending the whole file.
    """
    req = urllib.request.Request(url, headers=headers or {})  # noqa: S310
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
            body = resp.read(limit + 1) if limit is not None else resp.read()
            return resp.status, body
    except urllib.error.HTTPError as e:
        try:
            body = e.read(limit + 1) if limit is not None else e.read()
        except (OSError, http.client.HTTPException):
            body = b""
        return e.code, body
    except (OSError, http.client.HTTPException) as e:
        reason = getattr(e, "reason", e)
        return 0, str(reason).encode("utf-8")


@dataclass
class HubRepoInfo:
    repo: str
    sha: str
    revision: str
    files: list[str]
    findings: list[Finding] = field(default_factory=list)


def resolve(repo: str, revision: str = "main") -> HubRepoInfo:
    """Resolve a Hugging Face model repository revision to its commit SHA and file list."""
    encoded_repo = urllib.parse.quote(repo, safe="/")
    encoded_rev = urllib.parse.quote(revision, safe="")
    api_url = f"https://huggingface.co/api/models/{encoded_repo}/revision/{encoded_rev}"
    status, body = _http_get(api_url, headers={"User-Agent": "aegis-tensor"})
    if status != 200:
        if status == 0:
            err = body.decode("utf-8", errors="replace")
            raise HubError(f"could not reach Hugging Face: {err}" if err else "could not reach Hugging Face")
        if status == 404:
            raise HubError(f"Hugging Face API returned status 404 (not found) for {repo}@{revision}")
        raise HubError(f"Hugging Face API returned status {status} for {repo}@{revision}")

    try:
        data = json.loads(body.decode("utf-8"))
    except Exception as e:
        raise HubError(f"invalid JSON response from Hugging Face API: {e}") from e
    sha = data.get("sha", "")
    siblings = data.get("siblings", [])
    files = [s["rfilename"] for s in siblings if isinstance(s, dict) and "rfilename" in s]

    findings: list[Finding] = []

    # Check for trust_remote_code requirement
    has_py_files = any(f.endswith(".py") for f in files)
    auto_map = data.get("config", {}).get("auto_map") if isinstance(data.get("config"), dict) else None

    if has_py_files or auto_map:
        findings.append(
            _make(
                RULE_BY_CODE["trust_remote_code"],
                "model requires trust_remote_code=True (loading it runs custom Python code from the repository)",
                {"file": repo},
            )
        )

    return HubRepoInfo(
        repo=repo,
        sha=sha,
        revision=revision,
        files=files,
        findings=findings,
    )


def _network_or_range_error(filename: str, status: int, body: bytes, stage: str = "header prefix") -> FormatScanResult:
    """Return a finding when an HTTP request fails or does not return 206."""
    result = FormatScanResult(path=filename)
    if status == 0:
        err = body.decode("utf-8", errors="replace")
        message = f"could not reach Hugging Face: {err}" if err else "could not reach Hugging Face"
    else:
        message = f"HTTP range requests not supported by server (status {status})"
    result.findings.append(
        FormatFinding(
            "SUSPICIOUS",
            "header_unreadable",
            "header",
            message,
            "quarantine",
        )
    )
    return result


def fetch_safetensors_header(repo: str, sha: str, filename: str) -> FormatScanResult:
    """Fetch and scan the header of a remote safetensors file using two HTTP range requests."""
    encoded_repo = urllib.parse.quote(repo, safe="/")
    encoded_sha = urllib.parse.quote(sha, safe="")
    encoded_filename = urllib.parse.quote(filename, safe="/")
    file_url = f"https://huggingface.co/{encoded_repo}/resolve/{encoded_sha}/{encoded_filename}"

    # Request 1: 8-byte length prefix
    status, prefix = _http_get(file_url, headers={"Range": "bytes=0-7"}, limit=8)
    if status != 206:
        return _network_or_range_error(filename, status, prefix, stage="header prefix")

    if len(prefix) != 8:
        result = FormatScanResult(path=filename)
        result.findings.append(
            FormatFinding(
                "SUSPICIOUS",
                "header_unreadable",
                "header",
                f"failed to read safetensors header length prefix (got {len(prefix)} bytes)",
                "quarantine",
            )
        )
        return result

    (header_len,) = struct.unpack("<Q", prefix)

    # Refuse zero-length headers without issuing a second request
    if header_len == 0:
        result = FormatScanResult(path=filename, header_bytes=0)
        result.findings.append(
            FormatFinding(
                "SUSPICIOUS",
                "header_unreadable",
                "header",
                "safetensors header length is 0 (refusing to fetch)",
                "quarantine",
            )
        )
        return result

    # Refuse oversized headers without issuing a second request.
    # The length field is attacker-controlled; the safetensors format caps it at 100 MB.
    if header_len > MAX_SAFETENSORS_HEADER_BYTES:
        result = FormatScanResult(path=filename, header_bytes=header_len)
        result.findings.append(
            FormatFinding(
                "SUSPICIOUS",
                "header_unreadable",
                "header",
                f"safetensors header length {header_len} exceeds 100 MB limit (refusing to fetch)",
                "quarantine",
            )
        )
        return result

    # Request 2: header bytes
    status, raw = _http_get(file_url, headers={"Range": f"bytes=8-{7 + header_len}"}, limit=header_len)
    if status != 206:
        result = FormatScanResult(path=filename, header_bytes=header_len)
        if status == 0:
            err = raw.decode("utf-8", errors="replace")
            message = f"could not reach Hugging Face: {err}" if err else "could not reach Hugging Face"
        else:
            message = f"HTTP range requests not supported for header bytes (status {status})"
        result.findings.append(
            FormatFinding(
                "SUSPICIOUS",
                "header_unreadable",
                "header",
                message,
                "quarantine",
            )
        )
        return result

    if len(raw) != header_len:
        result = FormatScanResult(path=filename, header_bytes=header_len)
        result.findings.append(
            FormatFinding(
                "SUSPICIOUS",
                "header_unreadable",
                "header",
                f"failed to read complete safetensors header bytes (expected {header_len}, got {len(raw)})",
                "quarantine",
            )
        )
        return result

    # Validate that raw bytes decode as a valid JSON object.
    # scan_safetensors_header_bytes expects valid JSON dict and will raise otherwise.
    try:
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            result = FormatScanResult(path=filename, header_bytes=header_len)
            result.findings.append(
                FormatFinding(
                    "SUSPICIOUS",
                    "header_unreadable",
                    "header",
                    f"safetensors header is not a JSON object (got {type(parsed).__name__})",
                    "quarantine",
                )
            )
            return result
        return scan_safetensors_header_bytes(raw, header_len, filename)
    except (ValueError, TypeError) as e:
        result = FormatScanResult(path=filename, header_bytes=header_len)
        result.findings.append(
            FormatFinding(
                "SUSPICIOUS",
                "header_unreadable",
                "header",
                f"safetensors header could not be parsed: {e}",
                "quarantine",
            )
        )
        return result


def fetch_gguf_header(repo: str, sha: str, filename: str) -> Any:
    """Fetch and scan the header of a remote GGUF file using growing HTTP range requests."""
    from aegis.modelformats import (
        ModelFormatResult,
        _check_secrets,
        _check_template,
        chat_templates,
        parse_gguf_header,
    )

    result = ModelFormatResult(path=filename, format="gguf")
    encoded_filename = urllib.parse.quote(filename, safe="/")
    file_url = f"https://huggingface.co/{repo}/resolve/{sha}/{encoded_filename}"
    data = b""
    chunk_size = INITIAL_GGUF_CHUNK

    while True:
        offset = len(data)
        if offset >= MAX_GGUF_HEADER_BYTES:
            result.add(
                "SUSPICIOUS",
                f"GGUF header exceeds {MAX_GGUF_HEADER_BYTES // (1024 * 1024)} MB limit",
                filename,
                code="gguf_malformed",
            )
            return result

        fetch_size = min(chunk_size, MAX_GGUF_HEADER_BYTES - offset)
        end_byte = offset + fetch_size - 1
        status, chunk = _http_get(file_url, headers={"Range": f"bytes={offset}-{end_byte}"})
        if status != 206 or not chunk:
            if status == 0:
                err = chunk.decode("utf-8", errors="replace") if chunk else ""
                msg = f"could not reach Hugging Face: {err}" if err else "could not reach Hugging Face"
            elif status == 200:
                msg = "HTTP range requests not supported by server (status 200)"
            else:
                msg = f"failed to read GGUF header bytes (HTTP {status})"
            result.add(
                "SUSPICIOUS",
                msg,
                filename,
                code="header_unreadable",
            )
            return result

        data += chunk

        try:
            metadata, _infos, _end = parse_gguf_header(data)
            break
        except (ValueError, struct.error) as error:
            err_msg = str(error)
            if "truncated" not in err_msg and "past the end" not in err_msg:
                result.add("SUSPICIOUS", f"malformed GGUF ({error})", filename, code="gguf_malformed")
                return result
            if len(chunk) < fetch_size:
                result.add("SUSPICIOUS", f"truncated GGUF file ({error})", filename, code="gguf_malformed")
                return result
            chunk_size = min(chunk_size * 2, 16 * 1024 * 1024)

    for key, value in chat_templates(metadata).items():
        _check_template(value, result, f"{filename}:{key}")
    _check_secrets(metadata, result, filename)
    return result


class RemoteFile:
    """A remote file read through HTTP range requests, for the pickle scanner.

    It looks like a read-only memory map: ``len``, slicing, and ``read``/``seek``/``tell``/
    ``readline`` for ``pickletools`` and ``zipfile``. Reads are fetched in whole blocks and cached.
    Every byte fetched counts against ``budget``; a read that would pass it, a server that ignores
    ``Range`` and a network failure raise ``SourceReadStopped``, which stops the scan with a finding.
    ``skips_storages`` tells the zip scanner not to fetch PyTorch tensor storages.
    """

    skips_storages = True

    def __init__(self, url: str, size: int, budget: int, block: int = REMOTE_BLOCK_BYTES):
        self.url, self.size, self.budget, self.block = url, size, budget, block
        self.fetched = 0
        self.requests = 0
        self._blocks: dict[int, bytes] = {}
        self._pos = 0

    def __len__(self) -> int:
        return self.size

    def _fetch(self, first: int, last: int) -> None:
        """Fetch blocks ``first`` to ``last`` (inclusive) in one range request."""
        start = first * self.block
        end = min((last + 1) * self.block, self.size)
        want = end - start
        if self.fetched + want > self.budget:
            raise SourceReadStopped(
                "pickle_needs_download",
                f"remote scan needs more than {self.budget >> 20} MiB of this file; download it to scan it fully",
            )
        status, body = _http_get(self.url, headers={"Range": f"bytes={start}-{end - 1}"}, limit=want)
        self.requests += 1
        self.fetched += len(body)
        if status != 206 or len(body) != want:
            if status == 0:
                message = "could not reach Hugging Face"
            elif status == 206:
                message = f"server returned {len(body)} bytes for a {want}-byte range"
            else:
                message = f"HTTP range requests not supported by server (status {status})"
            raise SourceReadStopped("header_unreadable", message)
        for index in range(first, last + 1):
            offset = (index - first) * self.block
            self._blocks[index] = body[offset : offset + self.block]

    def _read_at(self, start: int, end: int) -> bytes:
        start, end = max(0, start), min(end, self.size)
        if start >= end:
            return b""
        first, last = start // self.block, (end - 1) // self.block
        index = first
        while index <= last:  # fetch each run of missing blocks with one request
            if index in self._blocks:
                index += 1
                continue
            run_end = index
            while run_end + 1 <= last and run_end + 1 not in self._blocks:
                run_end += 1
            self._fetch(index, run_end)
            index = run_end + 1
        data = b"".join(self._blocks[i] for i in range(first, last + 1))
        return data[start - first * self.block : end - first * self.block]

    def __getitem__(self, key: slice | int) -> bytes | int:
        if isinstance(key, int):
            index = key + self.size if key < 0 else key
            if not 0 <= index < self.size:
                raise IndexError("RemoteFile index out of range")
            return self._read_at(index, index + 1)[0]
        start, stop, step = key.indices(self.size)
        if step != 1:
            raise ValueError("RemoteFile slices must be contiguous")
        return self._read_at(start, stop)

    def __bytes__(self) -> bytes:
        return self._read_at(0, self.size)

    # File interface for pickletools.genops and zipfile.ZipFile.
    def read(self, n: int = -1) -> bytes:
        end = self.size if n is None or n < 0 else min(self.size, self._pos + n)
        data = self._read_at(self._pos, end)
        self._pos += len(data)
        return data

    def readline(self, limit: int = -1) -> bytes:
        line = b""
        while self._pos < self.size and (limit < 0 or len(line) < limit):
            chunk = self._read_at(self._pos, min(self.size, (self._pos // self.block + 1) * self.block))
            cut = chunk.find(b"\n")
            take = chunk if cut < 0 else chunk[: cut + 1]
            if limit >= 0:
                take = take[: limit - len(line)]
            line += take
            self._pos += len(take)
            if take.endswith(b"\n"):
                break
        return line

    def seek(self, offset: int, whence: int = 0) -> int:
        base = {0: 0, 1: self._pos, 2: self.size}[whence]
        self._pos = max(0, base + offset)
        return self._pos

    def tell(self) -> int:
        return self._pos

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True


def _remote_file_size(repo: str, sha: str, filename: str) -> int | None:
    """Size of ``filename`` from the Hub's tree listing of its folder, or None when it is not listed."""
    folder = filename.rsplit("/", 1)[0] if "/" in filename else ""
    encoded_repo = urllib.parse.quote(repo, safe="/")
    url = f"https://huggingface.co/api/models/{encoded_repo}/tree/{urllib.parse.quote(sha, safe='')}"
    if folder:
        url += "/" + urllib.parse.quote(folder, safe="/")
    status, body = _http_get(url, headers={"User-Agent": "aegis-tensor"})
    if status != 200:
        return None
    try:
        entries = json.loads(body.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None
    for entry in entries if isinstance(entries, list) else []:
        if isinstance(entry, dict) and entry.get("path") == filename and isinstance(entry.get("size"), int):
            return entry["size"]
    return None


def fetch_pickle(repo: str, sha: str, filename: str) -> PickleScanResult:
    """Scan a remote pickle checkpoint through HTTP range requests, without downloading its weights.

    The scanner reads the file in place, as it reads a local memory map; only the bytes it reads are
    fetched. For a PyTorch zip checkpoint that is the zip index and every entry except the tensor
    storages; for a legacy checkpoint, the pickles before the storages. Past MAX_REMOTE_PICKLE_BYTES,
    or when the server cannot serve ranges, the scan stops with a finding.
    """
    size = _remote_file_size(repo, sha, filename)
    if size is None:
        result = PickleScanResult(path=filename)
        result.add(
            "SUSPICIOUS",
            f"{filename}: file size not listed by Hugging Face; download the file to scan it",
            filename,
            code="pickle_needs_download",
        )
        return result
    encoded_repo = urllib.parse.quote(repo, safe="/")
    url = (
        f"https://huggingface.co/{encoded_repo}/resolve/{urllib.parse.quote(sha, safe='')}/"
        f"{urllib.parse.quote(filename, safe='/')}"
    )
    return scan_pickle_source(RemoteFile(url, size, MAX_REMOTE_PICKLE_BYTES), filename)


def scan_remote_file(repo: str, sha: str, filename: str) -> Any:
    """Scan a remote repository file without downloading full weights."""
    lower_name = filename.lower()
    if lower_name.endswith(PICKLE_EXTENSIONS):
        return fetch_pickle(repo, sha, filename)

    if lower_name.endswith(".safetensors"):
        return fetch_safetensors_header(repo, sha, filename)

    if lower_name.endswith(".gguf"):
        return fetch_gguf_header(repo, sha, filename)

    if lower_name.endswith(UNINSPECTED_EXTENSIONS):
        result = FormatScanResult(path=filename)
        result.findings.append(
            FormatFinding(
                "SUSPICIOUS",
                "hub_uninspected_format",
                filename,
                f"{filename}: format cannot be inspected remotely; download the file to scan",
                "inspect",
            )
        )
        return result

    return FormatScanResult(path=filename)


def parse_hf_target(target: str) -> tuple[str, str]:
    """Parse 'hf://org/repo[@revision]' into (repo, revision)."""
    raw = target[len("hf://") :] if target.startswith("hf://") else target
    if "@" in raw:
        repo, revision = raw.split("@", 1)
    else:
        repo, revision = raw, "main"
    return repo.strip("/"), revision


def scan_remote_repo(target: str) -> list[dict[str, Any]]:
    """Inspect all remote model files in a Hugging Face repository."""
    from aegis.findings import _make, from_container, from_safetensors
    from aegis.verdict import file_verdict

    repo, revision = parse_hf_target(target)
    hub_info = resolve(repo, revision)
    candidates = [f for f in hub_info.files if f.lower().endswith(ALL_MODEL_EXTENSIONS)]
    repo_findings = [
        _make("AEGIS-H005", f.message, {"file": f"hf://{hub_info.repo}@{hub_info.sha}"}) for f in hub_info.findings
    ]
    if not candidates:
        raise HubError("no model files found in this repository")

    outcomes: list[dict[str, Any]] = []
    if repo_findings:
        repo_path = f"hf://{hub_info.repo}@{hub_info.sha}"
        outcomes.append(
            {
                "path": repo_path,
                "format": None,
                "kind": "format",
                "findings": repo_findings,
                "tensors": [],
                "verdict": file_verdict(repo_path, None, repo_findings),
            }
        )

    for filename in candidates:
        file_path = f"hf://{hub_info.repo}@{hub_info.sha}/{filename}"
        lower_name = filename.lower()
        if lower_name.endswith(".safetensors"):
            res = fetch_safetensors_header(hub_info.repo, hub_info.sha, filename)
            findings = from_safetensors(file_path, [], res)
            outcomes.append(
                {
                    "path": file_path,
                    "format": "safetensors",
                    "kind": "safetensors",
                    "findings": findings,
                    "tensors": [],
                    "header": res,
                    "tensor_results": [],
                    "verdict": file_verdict(file_path, "safetensors", findings),
                }
            )
        elif lower_name.endswith(".gguf"):
            res = fetch_gguf_header(hub_info.repo, hub_info.sha, filename)
            findings = from_container(file_path, res)
            outcomes.append(
                {
                    "path": file_path,
                    "format": "gguf",
                    "kind": "format",
                    "findings": findings,
                    "tensors": [],
                    "container": res,
                    "verdict": file_verdict(file_path, "gguf", findings),
                }
            )
        elif lower_name.endswith(PICKLE_EXTENSIONS):
            container = fetch_pickle(hub_info.repo, hub_info.sha, filename)
            findings = from_container(file_path, container)
            outcomes.append(
                {
                    "path": file_path,
                    "format": container.format,
                    "kind": "container",
                    "findings": findings,
                    "container": container,
                    "verdict": file_verdict(file_path, container.format, findings),
                }
            )
        else:
            ext = next(e for e in UNINSPECTED_EXTENSIONS if lower_name.endswith(e))
            fmt_name = ext.lstrip(".")
            finding = _make(
                "AEGIS-H008",
                f"{filename}: format cannot be inspected remotely; download the file to scan",
                {"file": file_path},
            )
            findings = [finding]
            outcomes.append(
                {
                    "path": file_path,
                    "format": fmt_name,
                    "kind": "format",
                    "findings": findings,
                    "tensors": [],
                    "verdict": file_verdict(file_path, fmt_name, findings),
                }
            )
    return outcomes

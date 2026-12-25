"""Remote model inspection via HTTP range requests on Hugging Face Hub.

Allows inspecting model headers, metadata, secrets, and repository structure before
downloading full model checkpoints over the network.
"""

from __future__ import annotations

import bisect
import http.client
import json
import os
import random
import re
import secrets
import shutil
import struct
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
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

# Weight scans of remote safetensors files (`aegis scan hf://... --weights sample|full`, opt-in; the
# default reads headers only). Tensor bytes are read with HTTP range requests over kept-alive connections
# (`_http_stream`), several at once, and judged by the local tensor rules.
#
# `--weights full` reads every tensor byte and gives the local scan's findings: the bytes are staged in a
# private temporary safetensors file of about STAGE_BYTES (or one tensor, if larger), scanned by the same
# Rust `scan_safetensors` as a local file, with the packed formats of the repo's config, and deleted before
# the next batch. Small float tensors are staged together, so they are pooled as the local scan pools them
# (T19). Memory stays bounded whatever the tensor size: bytes go to the file as they arrive.
#
# `--weights sample` is the fast option: each float tensor is read in SAMPLE_WINDOWS windows, the first at
# the tensor's start, where naive embedders begin, the others at random offsets in equal strata of the
# rest, so an attacker cannot know which bytes are read. The joined windows are judged by the local tensor
# rules, an estimate of the whole-tensor statistics. A tensor no larger than its sample is read whole.
# There is no byte or request cap in either mode; a sample is always reported as a sample.
WEIGHT_MODES = ("none", "sample", "full")
HF_ENDPOINT = "https://huggingface.co"
GGUF_WEIGHTS_NOT_READ = "GGUF weights are not read remotely: download the file to scan its tensors."
SAMPLE_WINDOW_BYTES = 64 * 1024
SAMPLE_WINDOWS = 4
# The dtypes the float tensor rules judge. In a sample, packed and integer tensors need the packed rule and
# the whole tensor, so they are listed as not sampled; the full scan judges them as the local scan does.
SAMPLED_DTYPE_WIDTHS = {"F32": 4, "F16": 2, "BF16": 2}
# Float tensors under this many elements are pooled by dtype, as the local scan pools them (T19).
SAMPLE_POOL_BELOW = 256
# Bits per element of every dtype the safetensors format (crate 0.8) knows. A local scan refuses any other.
DTYPE_BITS = {
    "BOOL": 8, "F4": 4, "F6_E2M3": 6, "F6_E3M2": 6, "U8": 8, "I8": 8, "F8_E5M2": 8, "F8_E4M3": 8,
    "F8_E8M0": 8, "F8_E4M3FNUZ": 8, "F8_E5M2FNUZ": 8, "I16": 16, "U16": 16, "F16": 16, "BF16": 16,
    "I32": 32, "U32": 32, "F32": 32, "F64": 64, "C64": 64, "I64": 64, "U64": 64,
}  # fmt: skip
# Full scan: bytes per range request, parallel connections, target size of one staged file, free disk kept.
FULL_CHUNK_BYTES = 16 * 1024 * 1024
FULL_FETCH_WORKERS = 8
STAGE_BYTES = 256 * 1024 * 1024
STAGE_RESERVE_BYTES = 512 * 1024 * 1024
# Stream gateway: bytes per socket read (the memory one connection holds), attempts per range, redirects.
STREAM_READ_BYTES = 1024 * 1024
STREAM_ATTEMPTS = 3
MAX_REDIRECTS = 5
# The repo config files that decide packed formats (aegis.packedformat), and the most read of one.
PACKED_CONFIGS = ("config.json", "quantize_config.json")
MAX_CONFIG_BYTES = 16 * 1024 * 1024
# Most bytes read for a remote small repo text file (K16: config, tokenizer, template, MLmodel, YAML).
MAX_REPO_TEXT_BYTES = 16 * 1024 * 1024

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
    return _fetch_safetensors_header(repo, sha, filename)[0]


def _fetch_safetensors_header(repo: str, sha: str, filename: str) -> tuple[FormatScanResult, dict[str, Any] | None]:
    """The header scan of a remote safetensors file, and its parsed header when it could be read."""
    encoded_repo = urllib.parse.quote(repo, safe="/")
    encoded_sha = urllib.parse.quote(sha, safe="")
    encoded_filename = urllib.parse.quote(filename, safe="/")
    file_url = f"https://huggingface.co/{encoded_repo}/resolve/{encoded_sha}/{encoded_filename}"

    # Request 1: 8-byte length prefix
    status, prefix = _http_get(file_url, headers={"Range": "bytes=0-7"}, limit=8)
    if status != 206:
        return _network_or_range_error(filename, status, prefix, stage="header prefix"), None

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
        return result, None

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
        return result, None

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
        return result, None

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
        return result, None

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
        return result, None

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
            return result, None
        return scan_safetensors_header_bytes(raw, header_len, filename), parsed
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
        return result, None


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


def format_size(n: int) -> str:
    """Bytes for people: 512 bytes, 64 KiB, 1.5 MiB, 2.3 GiB."""
    if n >= 1 << 30:
        return f"{n / (1 << 30):.1f} GiB"
    if n >= 1 << 20:
        return f"{n / (1 << 20):.1f} MiB"
    if n >= 1024:
        return f"{n / 1024:.0f} KiB"
    return f"{n} bytes"


@dataclass
class TensorRead:
    """What a weight scan read of one tensor: absolute byte ranges ``[start, end)`` of the file."""

    name: str
    dtype: str
    shape: list[int]
    start: int
    nbytes: int
    ranges: list[tuple[int, int]] = field(default_factory=list)
    skipped: str | None = None  # why the tensor was not read, or not judged
    result: Any = field(default=None, repr=False)
    confirmed: bool = False  # a sample flagged it, so it was read whole and judged again

    @property
    def bytes_read(self) -> int:
        return sum(end - start for start, end in self.ranges) if self.skipped is None else 0

    @property
    def whole(self) -> bool:
        return self.skipped is None and self.bytes_read == self.nbytes

    @property
    def fraction_read(self) -> float:
        if self.skipped is not None:
            return 0.0
        return self.bytes_read / self.nbytes if self.nbytes else 1.0

    @property
    def elements(self) -> int:
        count = 1
        for dim in self.shape:
            count *= dim
        return count


@dataclass
class WeightScan:
    """The weight scan of one remote safetensors file: ``mode`` is "sample" or "full"."""

    mode: str
    seed: int | None = None
    window: int = SAMPLE_WINDOW_BYTES
    tensors: list[TensorRead] = field(default_factory=list)
    results: list[Any] = field(default_factory=list, repr=False)
    findings: list[FormatFinding] = field(default_factory=list)
    requests: int = 0
    staged_bytes_max: int = 0
    seconds: float = 0.0

    @property
    def bytes_read(self) -> int:
        return sum(t.bytes_read for t in self.tensors)

    @property
    def tensor_bytes(self) -> int:
        return sum(t.nbytes for t in self.tensors)

    @property
    def complete(self) -> bool:
        """True only when every tensor was read in full and judged, and nothing failed."""
        return not self.findings and all(t.whole for t in self.tensors)

    @property
    def fraction_read(self) -> float:
        if self.tensor_bytes:
            return self.bytes_read / self.tensor_bytes
        return 1.0 if self.complete else 0.0

    def summary(self) -> dict[str, Any]:
        summary: dict[str, Any] = {
            "mode": self.mode,
            "complete": self.complete,
            "requests": self.requests,
            "bytes_read": self.bytes_read,
            "tensor_bytes": self.tensor_bytes,
            "fraction_read": round(self.fraction_read, 6),
            "tensors": len(self.tensors),
            "tensors_read_whole": sum(1 for t in self.tensors if t.whole),
            "tensors_sampled": sum(1 for t in self.tensors if t.skipped is None and not t.whole),
            "tensors_not_read": sum(1 for t in self.tensors if t.skipped is not None),
            "seconds": round(self.seconds, 3),
        }
        if self.mode == "sample":
            summary.update(
                seed=self.seed,
                window_bytes=self.window,
                tensors_confirmed=sum(1 for t in self.tensors if t.confirmed),
            )
        else:
            summary["staged_bytes_max"] = self.staged_bytes_max
        return summary


def _is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _unreadable(where: str, message: str) -> FormatFinding:
    return FormatFinding("SUSPICIOUS", "header_unreadable", where, message, "quarantine")


def _tensor_entry(name: str, entry: Any, data_start: int) -> tuple[TensorRead, str | None]:
    """A header entry as a TensorRead, and what is malformed about it: the checks the safetensors library
    makes before a local scan reads a byte (a local scan refuses such a file; remotely it is reported)."""
    bad = TensorRead(name, "unknown", [], data_start, 0)
    if not isinstance(entry, dict):
        return bad, "entry is not an object"
    dtype, shape, offsets = entry.get("dtype"), entry.get("shape"), entry.get("data_offsets")
    if not isinstance(dtype, str):
        return bad, "invalid dtype"
    bad.dtype = dtype
    if dtype not in DTYPE_BITS:
        return bad, f"unknown dtype {dtype!r}, which a local scan refuses"
    if not isinstance(shape, list) or not all(_is_count(d) for d in shape):
        return bad, "invalid shape"
    bad.shape = list(shape)
    if not (isinstance(offsets, list) and len(offsets) == 2 and all(_is_count(o) for o in offsets)):
        return bad, "invalid data_offsets"
    begin, end = offsets
    if begin > end:
        return bad, "invalid data_offsets"
    tensor = TensorRead(name, dtype, list(shape), data_start + begin, end - begin)
    bits = tensor.elements * DTYPE_BITS[dtype]
    if bits % 8 or bits // 8 != end - begin:
        return bad, (
            f"data_offsets span {end - begin} bytes, which does not match shape {shape} of {dtype} ({bits / 8:g} bytes)"
        )
    return tensor, None


def _read_entries(header: dict[str, Any], data_start: int, scan: WeightScan) -> None:
    """Fill ``scan.tensors`` from the header, in file order; a malformed entry is a finding and not read."""
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        tensor, problem = _tensor_entry(name, entry, data_start)
        if problem is not None:
            tensor.skipped = f"not read: malformed header entry ({problem})"
            scan.findings.append(_unreadable(name, f"tensor '{name}': {problem}; the weight scan cannot read it"))
        scan.tensors.append(tensor)
    scan.tensors.sort(key=lambda t: (t.start, t.name))


def _layout_findings(scan: WeightScan, data_start: int, file_size: int | None) -> list[FormatFinding]:
    """What a local scan would refuse in the layout of the well-formed tensors: a gap or overlap between
    them, bytes after the last one, or a file shorter than its header says. Bytes no tensor covers are
    never judged by the tensor rules, so they are reported."""
    findings, expected = [], data_start
    for tensor in sorted((t for t in scan.tensors if t.dtype in DTYPE_BITS), key=lambda t: (t.start, t.name)):
        if tensor.skipped is not None and tensor.skipped.startswith("not read: malformed"):
            continue
        if tensor.start != expected:
            findings.append(
                _unreadable(
                    tensor.name,
                    f"tensor '{tensor.name}' starts at byte {tensor.start}, but the data before it ends at byte "
                    f"{expected}: a gap or overlap, which a local scan refuses",
                )
            )
        expected = max(expected, tensor.start + tensor.nbytes)
    if file_size is None:
        findings.append(
            _unreadable("", "the file size could not be read, so bytes after the last tensor were not checked")
        )
    elif file_size > expected:
        findings.append(
            _unreadable(
                "",
                f"{file_size - expected:,} bytes after the last tensor: no tensor covers them, and a local scan "
                "refuses such a file",
            )
        )
    elif file_size < expected:
        findings.append(
            _unreadable("", f"the file is shorter than its header says ({file_size:,} of {expected:,} bytes)")
        )
    return findings


def _window_ranges(tensor: TensorRead, windows: int, window: int, rng: random.Random) -> list[tuple[int, int]]:
    """The first window at the tensor's start, then one at a random offset in each equal stratum of the rest.
    Offsets are whole elements, so every window holds whole values."""
    if windows * window >= tensor.nbytes:
        return [(tensor.start, tensor.start + tensor.nbytes)] if tensor.nbytes else []
    width = SAMPLED_DTYPE_WIDTHS[tensor.dtype]
    elements, per_window = tensor.nbytes // width, window // width
    stratum = (elements - per_window) // (windows - 1)  # at least one window: nbytes > windows * window
    offsets = [0]
    for index in range(windows - 1):
        low = per_window + index * stratum
        high = elements - per_window if index == windows - 2 else low + stratum - per_window
        offsets.append(rng.randint(low, high))
    return [(tensor.start + o * width, tensor.start + (o + per_window) * width) for o in offsets]


def plan_weight_sample(header: dict[str, Any], data_start: int, seed: int) -> WeightScan:
    """Which bytes of each tensor a sampled scan reads. Only the header is used, so a plan can be checked
    before any tensor byte is fetched. Every float tensor gets SAMPLE_WINDOWS windows (all of a small one);
    there is no byte or request cap."""
    scan = WeightScan(mode="sample", seed=seed)
    _read_entries(header, data_start, scan)
    rng = random.Random(seed)  # noqa: S311 - positions, not secrets: the seed comes from `secrets`
    for tensor in scan.tensors:  # file order, so the seed alone fixes every window
        if tensor.skipped is not None:
            continue
        if tensor.dtype not in SAMPLED_DTYPE_WIDTHS:
            tensor.skipped = f"not sampled: a sample does not judge {tensor.dtype} tensors (`--weights full` does)"
            continue
        tensor.ranges = _window_ranges(tensor, SAMPLE_WINDOWS, SAMPLE_WINDOW_BYTES, rng)
    return scan


# --- Reading tensor bytes ----------------------------------------------------------------------

_CONTENT_RANGE = re.compile(r"bytes (\d+)-(\d+)/(\d+|\*)")
_NOT_RETRIED = re.compile(r"\(status (?:200|4(?!29)\d\d)\)")


class _Connections:
    """Kept-alive HTTP connections, one per host per thread, and the redirect target of each URL (the Hub
    redirects /resolve/ to its CDN once per file, not per range)."""

    def __init__(self, timeout: float = 30.0):
        self.timeout = timeout
        self._local = threading.local()
        self._lock = threading.Lock()
        self._opened: list[http.client.HTTPConnection] = []
        self._targets: dict[str, str] = {}
        self._resolving = threading.Lock()

    def __enter__(self) -> _Connections:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            for connection in self._opened:
                connection.close()
            self._opened.clear()

    def _connection(self, scheme: str, netloc: str) -> http.client.HTTPConnection:
        cache = self._local.__dict__.setdefault("connections", {})
        connection = cache.get((scheme, netloc))
        if connection is None:
            kind = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
            connection = kind(netloc, timeout=self.timeout)
            cache[(scheme, netloc)] = connection
            with self._lock:
                self._opened.append(connection)
        return connection

    def _drop(self, scheme: str, netloc: str) -> None:
        connection = self._local.__dict__.get("connections", {}).pop((scheme, netloc), None)
        if connection is not None:
            connection.close()

    def read(self, url: str, start: int, end: int, sink) -> tuple[str, int | None, int]:
        if url not in self._targets and end > start:
            # The first read of a URL follows its redirect alone (one byte), so parallel reads do not each
            # resolve it. A failure here is not cached: the read below reports it.
            with self._resolving:
                if url not in self._targets:
                    self._fetch(url, start, start + 1, lambda offset, data: None)
        return self._fetch(url, start, end, sink)

    def _fetch(self, url: str, start: int, end: int, sink) -> tuple[str, int | None, int]:
        target, refreshed = self._targets.get(url, url), False
        for _ in range(MAX_REDIRECTS + 2):
            parts = urllib.parse.urlsplit(target)
            if parts.scheme not in ("http", "https"):
                return f"refused a redirect to a {parts.scheme or 'relative'} URL", None, start
            path = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
            connection = self._connection(parts.scheme, parts.netloc)
            try:
                connection.request(
                    "GET", path, headers={"Range": f"bytes={start}-{end - 1}", "User-Agent": "aegis-tensor"}
                )
                response = connection.getresponse()
            except (OSError, http.client.HTTPException) as error:
                self._drop(parts.scheme, parts.netloc)
                return f"could not reach Hugging Face: {error}", None, start
            if response.status in (301, 302, 303, 307, 308):
                location = response.getheader("Location")
                response.read()
                if not location:
                    return f"redirect without a location (status {response.status})", None, start
                target = urllib.parse.urljoin(target, location)
                continue
            if response.status in (401, 403) and target != url and not refreshed:
                response.read()  # a signed CDN URL that expired: resolve the redirect again
                self._targets.pop(url, None)
                target, refreshed = url, True
                continue
            if response.status != 206:
                self._drop(parts.scheme, parts.netloc)  # never read a whole file that ignored the range
                return f"HTTP range requests not supported by server (status {response.status})", None, start
            match = _CONTENT_RANGE.fullmatch(response.getheader("Content-Range") or "")
            if match is None or int(match[1]) != start or int(match[2]) > end - 1:
                self._drop(parts.scheme, parts.netloc)
                return f"server returned another range ({response.getheader('Content-Range')!r})", None, start
            total = int(match[3]) if match[3] != "*" else None
            with self._lock:
                self._targets[url] = target
            offset = start
            try:
                while offset < end:
                    data = response.read(min(STREAM_READ_BYTES, end - offset))
                    if not data:
                        break
                    sink(offset, data)
                    offset += len(data)
            except (OSError, http.client.HTTPException) as error:
                self._drop(parts.scheme, parts.netloc)
                return f"could not reach Hugging Face: {error}", None, offset
            if offset < end:
                self._drop(parts.scheme, parts.netloc)
                return f"server returned {offset - start} bytes for a {end - start}-byte range", None, offset
            return "", total, offset
        return "too many redirects", None, start


def _http_stream(
    url: str, start: int, end: int, sink, connections: _Connections | None = None
) -> tuple[str, int | None, int]:
    """Network gateway for tensor bytes: one GET of bytes ``[start, end)`` of ``url``, each piece passed to
    ``sink(offset, data)`` as it arrives, so memory holds one socket read, never a range.

    Returns ("", the file size from Content-Range or None, end) on success, else (why not, None, the offset
    reached), so a retry resumes there. Tests monkeypatch this function, as they patch _http_get.
    """
    if connections is not None:
        return connections.read(url, start, end, sink)
    with _Connections() as own:
        return own.read(url, start, end, sink)


def _read_range(url: str, start: int, end: int, sink, connections: _Connections) -> tuple[str, int | None]:
    """Read ``[start, end)`` with up to STREAM_ATTEMPTS attempts, each resuming where the last stopped.
    A server that ignores the range or refuses the file is not asked again."""
    offset, total, error = start, None, ""
    for _ in range(STREAM_ATTEMPTS):
        error, size, offset = _http_stream(url, offset, end, sink, connections=connections)
        total = size if size is not None else total
        if not error:
            return "", total
        if _NOT_RETRIED.search(error):
            break
    return error, total


def _stream_url(repo: str, sha: str, filename: str) -> str:
    return (
        f"{HF_ENDPOINT}/{urllib.parse.quote(repo, safe='/')}/resolve/{urllib.parse.quote(sha, safe='')}/"
        f"{urllib.parse.quote(filename, safe='/')}"
    )


def _fetch_sample(url: str, scan: WeightScan, connections: _Connections) -> tuple[dict[str, bytes], int | None]:
    """Fetch every planned window, joining windows that touch into one request, and return each tensor's
    sampled bytes and the file size the server reported. A tensor any of whose ranges could not be read is
    marked not read, and the file gets one finding."""
    spans: list[list[int]] = []
    for start, end in sorted(r for t in scan.tensors if t.skipped is None for r in t.ranges):
        if spans and spans[-1][1] == start:
            spans[-1][1] = end
        else:
            spans.append([start, end])
    merged = [(start, end) for start, end in spans]

    def fetch(span: tuple[int, int]) -> tuple[bytes | str, int | None]:
        buffer = bytearray(span[1] - span[0])

        def sink(offset: int, data: bytes) -> None:
            buffer[offset - span[0] : offset - span[0] + len(data)] = data

        error, total = _read_range(url, span[0], span[1], sink, connections)
        return (error or bytes(buffer)), total

    with ThreadPoolExecutor(max_workers=FULL_FETCH_WORKERS) as pool:
        replies = list(pool.map(fetch, merged))
    scan.requests = len(merged)
    bodies = [body for body, _ in replies]
    total = next((size for _, size in replies if size is not None), None)
    errors = [body for body in bodies if isinstance(body, str)]
    if errors:
        scan.findings.append(
            _unreadable(
                "",
                f"{len(errors)} of {len(merged)} weight sample range requests failed ({errors[0]}); "
                "the tensors they cover were not read. Download the file to scan it",
            )
        )
    starts = [span[0] for span in merged]
    data: dict[str, bytes] = {}
    for tensor in scan.tensors:
        if tensor.skipped is not None:
            continue
        parts = []
        for start, end in tensor.ranges:
            index = bisect.bisect_right(starts, start) - 1
            body = bodies[index]
            if isinstance(body, str):
                tensor.skipped, tensor.ranges = f"not read: {body}", []
                break
            parts.append(body[start - merged[index][0] : end - merged[index][0]])
        else:
            data[tensor.name] = b"".join(parts)
    return data, total


def _limits(thresholds: dict[str, Any]) -> tuple[Any, ...]:
    return thresholds["entropy"], thresholds["benford"], thresholds["exponent"], thresholds["plane"]


def _judge_sample(scan: WeightScan, data: dict[str, bytes], thresholds: dict[str, Any]) -> None:
    """Apply the local tensor rules (Rust core) to each tensor's sampled bytes."""
    from aegis import scan_small_tensor_pool, scan_tensor_bytes

    if scan_tensor_bytes is None or scan_small_tensor_pool is None:
        raise HubError("the Rust core (aegis_core) is not compiled; run `maturin develop` or `pip install -e .`")
    pools: dict[str, list[tuple[str, bytes]]] = {}
    for tensor in scan.tensors:
        if tensor.skipped is not None:
            continue
        raw = data[tensor.name]
        width = SAMPLED_DTYPE_WIDTHS[tensor.dtype]
        shape = tensor.shape if tensor.whole else [len(raw) // width]
        tensor.result = scan_tensor_bytes(
            tensor.name,
            tensor.dtype,
            shape,
            raw,
            *_limits(thresholds),
            exponent_f16_entropy_threshold=thresholds["exponent_f16"],
        )
        scan.results.append(tensor.result)
        if tensor.whole and 0 < len(raw) // width < SAMPLE_POOL_BELOW:
            pools.setdefault(tensor.dtype, []).append((tensor.name, raw))
    for dtype in SAMPLED_DTYPE_WIDTHS:
        pooled = scan_small_tensor_pool(
            dtype, pools.get(dtype, []), *_limits(thresholds), exponent_f16_entropy_threshold=thresholds["exponent_f16"]
        )
        if pooled is not None:
            scan.results.append(pooled)


def sample_safetensors_weights(
    repo: str,
    sha: str,
    filename: str,
    header: dict[str, Any],
    header_len: int,
    thresholds: dict[str, Any] | None = None,
    seed: int | None = None,
) -> WeightScan:
    """Sampled weight scan of a remote safetensors file whose header has been read (`--weights sample`).

    Reads SAMPLE_WINDOWS windows of every float tensor with HTTP range requests and applies the local tensor
    rules to them. A sample cannot see a payload between its windows: callers must report it as a sample
    (WeightScan.complete is False).
    """
    from aegis.thresholds import DEFAULT_THRESHOLDS

    started = time.monotonic()
    seed = secrets.randbits(63) if seed is None else seed
    data_start = 8 + header_len
    thresholds = thresholds or DEFAULT_THRESHOLDS
    scan = plan_weight_sample(header, data_start, seed)
    url = _stream_url(repo, sha, filename)
    with _Connections() as connections:
        data, total = _fetch_sample(url, scan, connections)
        _judge_sample(scan, data, thresholds)
        _confirm_sampled_findings(scan, url, thresholds, connections)
    size = _remote_file_size(repo, sha, filename)
    scan.findings.extend(_layout_findings(scan, data_start, size if size is not None else total))
    scan.seconds = time.monotonic() - started
    return scan


def _confirm_sampled_findings(
    scan: WeightScan, url: str, thresholds: dict[str, Any], connections: _Connections
) -> None:
    """Read whole every tensor whose sample raised a finding, and keep the whole-tensor result instead.

    The tensor rules are calibrated on whole tensors, and slices joined from far apart can look unlike any
    real tensor (the low-bit-plane rule flags the sampled word embeddings of all-MiniLM-L6-v2 for 199 of 200
    seeds; the whole tensor passes). Reading the flagged tensor whole, through the full scan's staging, gives
    the local scan's result for it: a payload the rules flag stays flagged, and nothing is loosened. If the
    tensor cannot be read whole, the sampled result is kept and the failure is a finding.
    """
    suspects = [t for t in scan.tensors if t.result is not None and t.result.is_suspicious and not t.whole]
    if not suspects:
        return
    with tempfile.TemporaryDirectory(prefix="aegis-weights-") as directory:
        for index, tensor in enumerate(suspects):
            sampled, windows = tensor.result, tensor.ranges
            scan.results.remove(sampled)
            tensor.result = None
            _stage_and_scan(_Batch([tensor]), url, Path(directory), index, {}, thresholds, scan, connections)
            if tensor.result is None:  # not read whole: keep what the sample found
                tensor.result, tensor.ranges, tensor.skipped = sampled, windows, None
                scan.results.append(sampled)
            else:
                tensor.confirmed = True


# --- Full weight scan --------------------------------------------------------------------------


def _scan_staged_file(path: str, packed: dict[str, tuple[str, int]], thresholds: dict[str, Any]) -> list[Any]:
    """The local Rust scan of a staged file, with the arguments `aegis scan` gives it for a local file."""
    from aegis import scan_safetensors

    if scan_safetensors is None:
        raise HubError("the Rust core (aegis_core) is not compiled; run `maturin develop` or `pip install -e .`")
    return scan_safetensors(
        path,
        thresholds["entropy"],
        thresholds["benford"],
        thresholds["exponent"],
        thresholds["plane"],
        exponent_f16_entropy_threshold=thresholds["exponent_f16"],
        packed_formats=packed or None,
        packed_entropy_thresholds=thresholds.get("packed_entropy"),
        packed_window_entropy_thresholds=thresholds.get("packed_window_entropy"),
        mlx_group_anchor_limit=thresholds.get("mlx_group_anchor"),
    )


def _remote_packed_formats(
    repo: str, sha: str, filename: str, header: dict[str, Any], files: list[str] | None, stage: Path, scan: WeightScan
) -> dict[str, tuple[str, int]]:
    """The packed formats a local scan of ``filename`` would use: aegis.packedformat reads the header and the
    config files next to it, so both are copied into ``stage`` (the header without tensor data)."""
    from aegis.packedformat import detect_packed_formats

    folder = filename.rsplit("/", 1)[0] + "/" if "/" in filename else ""
    for name in PACKED_CONFIGS:
        path = folder + name
        if files is not None and path not in files:
            continue
        url = (
            f"https://huggingface.co/{urllib.parse.quote(repo, safe='/')}/resolve/"
            f"{urllib.parse.quote(sha, safe='')}/{urllib.parse.quote(path, safe='/')}"
        )
        status, body = _http_get(url, headers={"Range": f"bytes=0-{MAX_CONFIG_BYTES - 1}"}, limit=MAX_CONFIG_BYTES)
        if status in (200, 206) and len(body) < MAX_CONFIG_BYTES:
            (stage / name).write_bytes(body)
        elif status == 404 and files is None:
            continue
        else:
            reason = "over 16 MiB" if status in (200, 206) else f"status {status}" if status else "network error"
            scan.findings.append(
                _unreadable(
                    "",
                    f"{path} could not be read ({reason}), so packed tensors were judged without the repo's "
                    "quantization config, as the packed rule needs it",
                )
            )
    raw = json.dumps(header).encode("utf-8")
    stub = stage / "header.safetensors"
    stub.write_bytes(struct.pack("<Q", len(raw)) + raw)
    return detect_packed_formats(stub)


@dataclass
class _Batch:
    """Tensors staged and scanned together. Guests are only there for a host to be judged (the `scales` of an
    MLX weight); their bytes are left zero and their results dropped."""

    hosts: list[TensorRead]
    guests: list[TensorRead] = field(default_factory=list)
    small: bool = False


def _batches(tensors: list[TensorRead], packed: dict[str, tuple[str, int]]) -> list[_Batch]:
    readable = [t for t in tensors if t.skipped is None]
    by_name = {t.name: t for t in readable}
    # Small float tensors are pooled by the Rust scan within one file, so they are staged together.
    small = [t for t in readable if t.dtype in SAMPLED_DTYPE_WIDTHS and t.elements < SAMPLE_POOL_BELOW]
    small_names = {t.name for t in small}
    batches: list[_Batch] = []
    current: list[TensorRead] = []
    size = 0
    for tensor in readable:
        if tensor.name in small_names:
            continue
        if current and size + tensor.nbytes > STAGE_BYTES:
            batches.append(_Batch(current))
            current, size = [], 0
        current.append(tensor)
        size += tensor.nbytes
    if current:
        batches.append(_Batch(current))
    for batch in batches:
        names = {t.name for t in batch.hosts}
        for host in batch.hosts:
            scales = host.name.removesuffix(".weight") + ".scales"
            if packed.get(host.name, ("",))[0] == "mlx" and scales in by_name and scales not in names:
                batch.guests.append(by_name[scales])
                names.add(scales)
    if small:
        batches.append(_Batch(small, small=True))
    return batches


def _stage_and_scan(
    batch: _Batch,
    url: str,
    stage: Path,
    index: int,
    packed: dict[str, tuple[str, int]],
    thresholds: dict[str, Any],
    scan: WeightScan,
    connections: _Connections,
) -> int | None:
    """Fetch the batch's tensors into a staged safetensors file, scan it and delete it. Returns the file size
    the server reported."""
    members = sorted(batch.hosts + batch.guests, key=lambda t: (t.start, t.name))
    layout: dict[str, Any] = {}
    position: dict[str, int] = {}
    offset = 0
    for tensor in members:
        span = [offset, offset + tensor.nbytes]
        layout[tensor.name] = {"dtype": tensor.dtype, "shape": tensor.shape, "data_offsets": span}
        position[tensor.name] = offset
        offset += tensor.nbytes
    head = json.dumps(layout, separators=(",", ":")).encode("utf-8")
    head += b" " * ((-len(head)) % 8)
    base, size = 8 + len(head), 8 + len(head) + offset
    free = shutil.disk_usage(stage).free
    if free < size + STAGE_RESERVE_BYTES:
        for host in batch.hosts:
            host.skipped = (
                f"not read: staging it needs {format_size(size + STAGE_RESERVE_BYTES)} of free disk space, "
                f"{format_size(free)} is free"
            )
            scan.findings.append(_unreadable(host.name, f"tensor '{host.name}' was not scanned: {host.skipped[10:]}"))
        return None

    # Hosts next to each other in the file and in the staged file are read together, in ranges of at most
    # FULL_CHUNK_BYTES: (remote start, remote end, staged offset minus remote offset).
    segments: list[list[int]] = []
    for host in sorted(batch.hosts, key=lambda t: t.start):
        shift = base + position[host.name] - host.start
        if not host.nbytes:
            continue
        if segments and segments[-1][1] == host.start and segments[-1][2] == shift:
            segments[-1][1] = host.start + host.nbytes
        else:
            segments.append([host.start, host.start + host.nbytes, shift])
    chunks = [
        (begin, min(begin + FULL_CHUNK_BYTES, end), shift)
        for start, end, shift in segments
        for begin in range(start, end, FULL_CHUNK_BYTES)
    ]
    path = stage / f"batch-{index}.safetensors"
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(fd, struct.pack("<Q", len(head)) + head)
        os.ftruncate(fd, size)  # guests and anything not yet fetched read as zeros

        def fetch(chunk: tuple[int, int, int]) -> tuple[str, int | None]:
            begin, end, shift = chunk
            return _read_range(url, begin, end, lambda at, data: os.pwrite(fd, data, at + shift), connections)

        with ThreadPoolExecutor(max_workers=FULL_FETCH_WORKERS) as pool:
            replies = list(pool.map(fetch, chunks))
        scan.requests += len(chunks)
        failed: dict[str, str] = {}
        for (begin, end, _), (error, _) in zip(chunks, replies, strict=True):
            if not error:
                continue
            for host in batch.hosts:
                if host.start < end and begin < host.start + host.nbytes and host.name not in failed:
                    failed[host.name] = error
        for host in batch.hosts:
            if host.name in failed:
                host.skipped = f"not read: {failed[host.name]}"
                scan.findings.append(
                    _unreadable(
                        host.name,
                        f"tensor '{host.name}' could not be read ({failed[host.name]}), so it was not scanned. "
                        "Download the file to scan it",
                    )
                )
            else:
                host.ranges = [(host.start, host.start + host.nbytes)]
        kept = {h.name: h for h in batch.hosts if h.name not in failed}
        if kept:
            scan.staged_bytes_max = max(scan.staged_bytes_max, size)
            members_named = {t.name for t in members}
            try:
                results = _scan_staged_file(str(path), {k: v for k, v in packed.items() if k in kept}, thresholds)
            except HubError:
                raise
            except Exception as error:  # the staged layout is always valid; anything else fails closed
                for host in kept.values():
                    host.skipped, host.ranges = f"not read: the staged tensors could not be scanned ({error})", []
                    scan.findings.append(_unreadable(host.name, f"tensor '{host.name}' {host.skipped[4:]}"))
                results = []
            for result in results:
                if result.name in kept:
                    kept[result.name].result = result
                    scan.results.append(result)
                elif batch.small and not failed and result.name not in members_named:
                    scan.results.append(result)  # the pool of small tensors, as the local scan reports it
        return next((total for _, total in replies if total is not None), None)
    finally:
        os.close(fd)
        path.unlink(missing_ok=True)


def scan_safetensors_weights(
    repo: str,
    sha: str,
    filename: str,
    header: dict[str, Any],
    header_len: int,
    thresholds: dict[str, Any] | None = None,
    files: list[str] | None = None,
) -> WeightScan:
    """Full weight scan of a remote safetensors file whose header has been read (`--weights full`).

    Every tensor byte is read with parallel range requests over kept-alive connections and judged by the
    local Rust scan, batch by batch through a private temporary file deleted after each batch (see the
    comment at WEIGHT_MODES). ``files`` is the repo's file list, to fetch only config files that exist.
    Any byte that cannot be read, and any layout a local scan refuses, is a finding: the scan is complete
    only when every tensor was read and judged.
    """
    from aegis import scan_safetensors
    from aegis.thresholds import DEFAULT_THRESHOLDS

    if scan_safetensors is None:
        raise HubError("the Rust core (aegis_core) is not compiled; run `maturin develop` or `pip install -e .`")
    started = time.monotonic()
    thresholds = thresholds or DEFAULT_THRESHOLDS
    data_start = 8 + header_len
    scan = WeightScan(mode="full")
    _read_entries(header, data_start, scan)
    url = _stream_url(repo, sha, filename)
    total = None
    with tempfile.TemporaryDirectory(prefix="aegis-weights-") as directory, _Connections() as connections:
        stage = Path(directory)
        packed = _remote_packed_formats(repo, sha, filename, header, files, stage, scan)
        (stage / "header.safetensors").unlink()
        for index, batch in enumerate(_batches(scan.tensors, packed)):
            reported = _stage_and_scan(batch, url, stage, index, packed, thresholds, scan, connections)
            total = reported if reported is not None else total
        for name in PACKED_CONFIGS:
            (stage / name).unlink(missing_ok=True)
    size = _remote_file_size(repo, sha, filename)
    scan.findings.extend(_layout_findings(scan, data_start, size if size is not None else total))
    scan.seconds = time.monotonic() - started
    return scan


def _weight_findings(path: str, scan: WeightScan) -> list[Finding]:
    """Findings of a weight scan. In a sample, a finding in a partly read tensor says how much was read."""
    from aegis.findings import from_safetensors
    from aegis.verdict import percent

    findings = from_safetensors(path, scan.results)
    by_name = {t.name: t for t in scan.tensors}
    for finding in findings:
        tensor = by_name.get(finding.location.get("tensor", ""))
        if tensor is not None and tensor.confirmed:
            finding.message += " (flagged in the sample, then read whole and judged again)"
            finding.evidence.update(confirmed_from_sample=True)
        elif tensor is not None and not tensor.whole:
            finding.message += f" (in a sample of {percent(tensor.fraction_read)} of the tensor)"
            finding.evidence.update(
                bytes_read=tensor.bytes_read, tensor_bytes=tensor.nbytes, fraction_read=round(tensor.fraction_read, 6)
            )
    for problem in scan.findings:
        findings.append(
            _make(RULE_BY_CODE[problem.channel], problem.message, {"file": path, "tensor": problem.where or None})
        )
    return findings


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


def fetch_repo_text_file(
    repo: str,
    sha: str,
    filename: str,
    *,
    max_bytes: int = MAX_REPO_TEXT_BYTES,
) -> tuple[bytes | None, list[Finding]]:
    """Fetch a small repository text file whole, up to ``max_bytes``.

    Files past ``max_bytes`` are never silently skipped: they return ``(None, [AEGIS-X005])``.
    Network or HTTP errors return ``(None, [AEGIS-H007])``.
    """
    label = f"hf://{repo}@{sha}/{filename}"
    norm = filename.replace("\\", "/")
    if not norm or norm.startswith("/") or "\\" in filename or ".." in PurePosixPath(norm).parts:
        return None, [_make("AEGIS-H007", f"refusing unsafe repository path {filename!r}", {"file": label})]
    encoded_repo = urllib.parse.quote(repo, safe="/")
    encoded_sha = urllib.parse.quote(sha, safe="")
    encoded_filename = urllib.parse.quote(norm, safe="/")
    url = f"https://huggingface.co/{encoded_repo}/resolve/{encoded_sha}/{encoded_filename}"
    status, body = _http_get(
        url,
        headers={"User-Agent": "aegis-tensor", "Range": f"bytes=0-{max_bytes}"},
        limit=max_bytes,
    )
    if status == 416:
        status, body = _http_get(url, headers={"User-Agent": "aegis-tensor"}, limit=max_bytes)
    if status not in (200, 206):
        if status == 0:
            err = body.decode("utf-8", errors="replace")
            msg = f"could not reach Hugging Face for {filename}: {err}" if err else "could not reach Hugging Face"
        else:
            msg = f"could not fetch {filename} (HTTP {status})"
        return None, [_make("AEGIS-H007", msg, {"file": label})]
    if len(body) > max_bytes:
        return None, [
            _make(
                "AEGIS-X005",
                f"{filename} exceeds {format_size(max_bytes)} remote text limit (not scanned)",
                {"file": label},
            )
        ]
    return body, []


def fetch_repo_text_files(
    repo: str,
    sha: str,
    files: list[str],
    *,
    max_bytes: int = MAX_REPO_TEXT_BYTES,
) -> dict[str, tuple[bytes | None, list[Finding]]]:
    """Fetch every small repo text file listed in ``files`` matching ``is_repo_text_file``."""
    from aegis.repofiles import is_repo_text_file

    results: dict[str, tuple[bytes | None, list[Finding]]] = {}
    for filename in files:
        if is_repo_text_file(filename):
            results[filename] = fetch_repo_text_file(repo, sha, filename, max_bytes=max_bytes)
    return results


def scan_remote_repo(
    target: str,
    weights: str = "none",
    thresholds: dict[str, Any] | None = None,
    seed: int | None = None,
) -> list[dict[str, Any]]:
    """Inspect all remote model files in a Hugging Face repository.

    ``weights`` is "none" (headers, metadata and pickles only, the default), "sample" or "full": each
    safetensors file whose header could be read also gets that weight scan (sample_safetensors_weights,
    scan_safetensors_weights); its outcome carries ``weight_scan`` and the tensor results, and its verdict
    says how much was read. GGUF weights are not read remotely in any mode (``weights_not_read`` says so).
    """
    if weights not in WEIGHT_MODES:
        raise HubError(f"unknown weights mode {weights!r}: use one of {', '.join(WEIGHT_MODES)}")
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
            res, header = _fetch_safetensors_header(hub_info.repo, hub_info.sha, filename)
            findings = from_safetensors(file_path, [], res)
            outcome: dict[str, Any] = {
                "path": file_path,
                "format": "safetensors",
                "kind": "safetensors",
                "findings": findings,
                "tensors": [],
                "header": res,
                "tensor_results": [],
            }
            scan = None
            if weights != "none" and header is not None:
                if weights == "full":
                    scan = scan_safetensors_weights(
                        hub_info.repo, hub_info.sha, filename, header, res.header_bytes, thresholds, hub_info.files
                    )
                else:
                    scan = sample_safetensors_weights(
                        hub_info.repo, hub_info.sha, filename, header, res.header_bytes, thresholds, seed
                    )
                outcome["weight_scan"] = scan
                outcome["tensor_results"] = scan.results
                outcome["findings"] = findings = findings + _weight_findings(file_path, scan)
            outcome["verdict"] = file_verdict(
                file_path, "safetensors", findings, weights=scan.summary() if scan else None
            )
            outcomes.append(outcome)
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
                    **({"weights_not_read": GGUF_WEIGHTS_NOT_READ} if weights != "none" else {}),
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

    # Small repo text files (K16): fetch whole up to MAX_REPO_TEXT_BYTES and route checks.
    from aegis.repofiles import check_repo_text_file, run_repo_checks

    repo_path = f"hf://{hub_info.repo}@{hub_info.sha}"
    text_results = fetch_repo_text_files(hub_info.repo, hub_info.sha, hub_info.files)
    fetched_bytes: dict[str, bytes] = {}
    for filename, (data, fetch_findings) in text_results.items():
        file_path = f"{repo_path}/{filename}"
        findings = list(fetch_findings)
        if data is not None:
            fetched_bytes[filename] = data
            findings.extend(check_repo_text_file(filename, data, file_path, include_json_config=True))
        fmt_name = Path(filename).suffix.lstrip(".").lower() or "text"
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
    extra_repo_findings = run_repo_checks(None, hub_info.files, fetched_bytes, repo_path)
    if extra_repo_findings:
        outcomes.append(
            {
                "path": repo_path,
                "format": None,
                "kind": "format",
                "findings": extra_repo_findings,
                "tensors": [],
                "verdict": file_verdict(repo_path, None, extra_repo_findings),
            }
        )
    return outcomes

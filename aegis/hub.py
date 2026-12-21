"""Remote model inspection via HTTP range requests on Hugging Face Hub.

Allows inspecting model headers, metadata, secrets, and repository structure before
downloading full model checkpoints over the network.
"""

from __future__ import annotations

import bisect
import http.client
import json
import random
import secrets
import struct
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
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

# Sampled weight scan (`aegis scan hf://... --sample-weights`, opt-in). Each float tensor of a remote
# safetensors file is read in a few windows: the first at the tensor's start, where naive embedders
# begin, the others at random offsets in equal strata of the rest, so an attacker cannot know which
# bytes are read. The windows are joined and judged by the local tensor rules, an estimate of
# the whole-tensor statistics they compute. Two windows are 32,768 float32 values, the floor of the
# low-bit-plane rule; a tensor no larger than the target sample is read whole. Bytes and requests are
# capped per file; a tensor the caps leave out is listed as not read, never as clean.
MAX_REMOTE_SAMPLE_BYTES = 64 * 1024 * 1024
SAMPLE_WINDOW_BYTES = 64 * 1024
SAMPLE_MIN_WINDOWS = 2
SAMPLE_WINDOWS = 4
MAX_SAMPLE_REQUESTS = 4096
SAMPLE_FETCH_WORKERS = 8
# The dtypes the float tensor rules judge. Packed and integer tensors need the packed rule and the
# repo's quantization config, which a sample does not have, so they are listed as not sampled.
SAMPLED_DTYPE_WIDTHS = {"F32": 4, "F16": 2, "BF16": 2}
# Float tensors under this many elements are pooled by dtype, as the local scan pools them (T19).
SAMPLE_POOL_BELOW = 256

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
    """Bytes for people: 512 bytes, 64 KiB, 1.5 MiB."""
    if n >= 1 << 20:
        return f"{n / (1 << 20):.1f} MiB"
    if n >= 1024:
        return f"{n / 1024:.0f} KiB"
    return f"{n} bytes"


@dataclass
class TensorSample:
    """What a sampled weight scan read of one tensor: absolute byte ranges ``[start, end)`` of the file."""

    name: str
    dtype: str
    shape: list[int]
    start: int
    nbytes: int
    ranges: list[tuple[int, int]] = field(default_factory=list)
    skipped: str | None = None  # why the tensor was not read, or not judged
    windows: int = 0
    result: Any = field(default=None, repr=False)

    @property
    def bytes_read(self) -> int:
        return sum(end - start for start, end in self.ranges)

    @property
    def whole(self) -> bool:
        return self.skipped is None and self.bytes_read == self.nbytes

    @property
    def fraction_read(self) -> float:
        if self.skipped is not None:
            return 0.0
        return self.bytes_read / self.nbytes if self.nbytes else 1.0


@dataclass
class WeightSample:
    """The sampled weight scan of one remote safetensors file."""

    budget: int
    window: int
    seed: int
    max_requests: int
    tensors: list[TensorSample] = field(default_factory=list)
    results: list[Any] = field(default_factory=list, repr=False)
    findings: list[FormatFinding] = field(default_factory=list)
    requests: int = 0

    @property
    def bytes_read(self) -> int:
        return sum(t.bytes_read for t in self.tensors if t.skipped is None)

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
        return {
            "complete": self.complete,
            "budget_bytes": self.budget,
            "window_bytes": self.window,
            "max_requests": self.max_requests,
            "requests": self.requests,
            "seed": self.seed,
            "bytes_read": self.bytes_read,
            "tensor_bytes": self.tensor_bytes,
            "fraction_read": round(self.fraction_read, 6),
            "tensors": len(self.tensors),
            "tensors_read_whole": sum(1 for t in self.tensors if t.whole),
            "tensors_sampled": sum(1 for t in self.tensors if t.skipped is None and not t.whole),
            "tensors_not_read": sum(1 for t in self.tensors if t.skipped is not None),
        }


def _is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _tensor_entry(name: str, entry: Any, data_start: int) -> tuple[TensorSample, str | None]:
    """A header entry as a TensorSample, and what is malformed about it (the safetensors library would
    refuse such a file; remotely there is no library check, so the entry is reported)."""
    bad = TensorSample(name, "unknown", [], data_start, 0)
    if not isinstance(entry, dict):
        return bad, "entry is not an object"
    dtype, shape, offsets = entry.get("dtype"), entry.get("shape"), entry.get("data_offsets")
    if not isinstance(dtype, str):
        return bad, "invalid dtype"
    bad.dtype = dtype
    if not isinstance(shape, list) or not all(_is_count(d) for d in shape):
        return bad, "invalid shape"
    bad.shape = list(shape)
    if not (isinstance(offsets, list) and len(offsets) == 2 and all(_is_count(o) for o in offsets)):
        return bad, "invalid data_offsets"
    begin, end = offsets
    if begin > end:
        return bad, "invalid data_offsets"
    tensor = TensorSample(name, dtype, list(shape), data_start + begin, end - begin)
    width = SAMPLED_DTYPE_WIDTHS.get(dtype)
    if width is not None:
        count = 1
        for dim in shape:
            count *= dim
        if count * width != end - begin:
            return bad, (
                f"data_offsets span {end - begin} bytes, which does not match shape {shape} of {dtype} "
                f"({count * width} bytes)"
            )
    return tensor, None


def _cost(tensor: TensorSample, windows: int, window: int) -> tuple[int, int]:
    """Bytes and range requests to read ``windows`` windows of ``tensor`` (the whole of a small one)."""
    if tensor.nbytes == 0:
        return 0, 0
    if windows * window >= tensor.nbytes:
        return tensor.nbytes, 1
    return windows * window, windows


def _window_ranges(tensor: TensorSample, windows: int, window: int, rng: random.Random) -> list[tuple[int, int]]:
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


def plan_weight_sample(
    header: dict[str, Any],
    data_start: int,
    seed: int,
    budget: int | None = None,
    max_requests: int | None = None,
) -> WeightSample:
    """Which bytes of each tensor to read. Only the header is used, so a plan can be checked before any
    tensor byte is fetched.

    Every float tensor first gets the minimum sample (two windows, or all of a small tensor) while the
    byte budget and request cap allow, in a random order, then each is topped up to the full sample.
    """
    budget = MAX_REMOTE_SAMPLE_BYTES if budget is None else budget
    max_requests = MAX_SAMPLE_REQUESTS if max_requests is None else max_requests
    window = SAMPLE_WINDOW_BYTES
    sample = WeightSample(budget=budget, window=window, seed=seed, max_requests=max_requests)
    rng = random.Random(seed)  # noqa: S311 - positions, not secrets: the seed comes from `secrets`
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        tensor, problem = _tensor_entry(name, entry, data_start)
        if problem is not None:
            tensor.skipped = f"not read: malformed header entry ({problem})"
            sample.findings.append(
                FormatFinding(
                    "SUSPICIOUS",
                    "header_unreadable",
                    name,
                    f"tensor '{name}': {problem}; the sampled weight scan cannot read it",
                    "quarantine",
                )
            )
        elif tensor.dtype not in SAMPLED_DTYPE_WIDTHS:
            tensor.skipped = f"not sampled: the float tensor rules do not judge {tensor.dtype} tensors"
        sample.tensors.append(tensor)
    sample.tensors.sort(key=lambda t: (t.start, t.name))

    order = [t for t in sample.tensors if t.skipped is None]
    rng.shuffle(order)
    spent = requests = 0
    for windows in (SAMPLE_MIN_WINDOWS, SAMPLE_WINDOWS):
        for tensor in order:
            if tensor.skipped is not None or (windows > SAMPLE_MIN_WINDOWS and not tensor.windows):
                continue
            had_bytes, had_requests = _cost(tensor, tensor.windows, window) if tensor.windows else (0, 0)
            new_bytes, new_requests = _cost(tensor, windows, window)
            more_bytes, more_requests = new_bytes - had_bytes, new_requests - had_requests
            if spent + more_bytes > budget:
                if not tensor.windows:
                    tensor.skipped = f"not read: the {format_size(budget)} sample budget of this file was spent"
                continue
            if requests + more_requests > max_requests:
                if not tensor.windows:
                    tensor.skipped = f"not read: the request limit of {max_requests} per file was reached"
                continue
            tensor.windows = windows
            spent, requests = spent + more_bytes, requests + more_requests
    for tensor in sample.tensors:  # file order, so the seed alone fixes every window
        if tensor.skipped is None:
            tensor.ranges = _window_ranges(tensor, tensor.windows, window, rng)
    return sample


def _fetch_range(url: str, span: tuple[int, int]) -> bytes | str:
    """The bytes of ``span``, or why they could not be read."""
    start, end = span
    want = end - start
    status, body = _http_get(url, headers={"Range": f"bytes={start}-{end - 1}"}, limit=want)
    if status == 206 and len(body) == want:
        return body
    if status == 0:
        return "could not reach Hugging Face"
    if status == 206:
        return f"server returned {len(body)} bytes for a {want}-byte range"
    return f"HTTP range requests not supported by server (status {status})"


def _fetch_sample(url: str, sample: WeightSample) -> dict[str, bytes]:
    """Fetch every planned range, joining ranges that touch into one request, and return each tensor's
    sampled bytes. A tensor any of whose ranges could not be read is marked not read, and the file gets
    one finding."""
    spans: list[list[int]] = []
    for start, end in sorted(r for t in sample.tensors if t.skipped is None for r in t.ranges):
        if spans and spans[-1][1] == start:
            spans[-1][1] = end
        else:
            spans.append([start, end])
    merged = [(start, end) for start, end in spans]
    with ThreadPoolExecutor(max_workers=SAMPLE_FETCH_WORKERS) as pool:
        bodies = list(pool.map(lambda span: _fetch_range(url, span), merged))
    sample.requests = len(merged)
    errors = [body for body in bodies if isinstance(body, str)]
    if errors:
        sample.findings.append(
            FormatFinding(
                "SUSPICIOUS",
                "header_unreadable",
                "",
                f"{len(errors)} of {len(merged)} weight sample range requests failed ({errors[0]}); "
                "the tensors they cover were not read. Download the file to scan it",
                "quarantine",
            )
        )
    starts = [span[0] for span in merged]
    data: dict[str, bytes] = {}
    for tensor in sample.tensors:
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
    return data


def _judge_sample(sample: WeightSample, data: dict[str, bytes], thresholds: dict[str, Any]) -> None:
    """Apply the local tensor rules (Rust core) to each tensor's sampled bytes."""
    from aegis import scan_small_tensor_pool, scan_tensor_bytes

    if scan_tensor_bytes is None or scan_small_tensor_pool is None:
        raise HubError("the Rust core (aegis_core) is not compiled; run `maturin develop` or `pip install -e .`")
    limits = (thresholds["entropy"], thresholds["benford"], thresholds["exponent"], thresholds["plane"])
    pools: dict[str, list[tuple[str, bytes]]] = {}
    for tensor in sample.tensors:
        if tensor.skipped is not None:
            continue
        raw = data[tensor.name]
        width = SAMPLED_DTYPE_WIDTHS[tensor.dtype]
        shape = tensor.shape if tensor.whole else [len(raw) // width]
        tensor.result = scan_tensor_bytes(
            tensor.name, tensor.dtype, shape, raw, *limits, exponent_f16_entropy_threshold=thresholds["exponent_f16"]
        )
        sample.results.append(tensor.result)
        if tensor.whole and 0 < len(raw) // width < SAMPLE_POOL_BELOW:
            pools.setdefault(tensor.dtype, []).append((tensor.name, raw))
    for dtype in SAMPLED_DTYPE_WIDTHS:
        pooled = scan_small_tensor_pool(
            dtype, pools.get(dtype, []), *limits, exponent_f16_entropy_threshold=thresholds["exponent_f16"]
        )
        if pooled is not None:
            sample.results.append(pooled)


def sample_safetensors_weights(
    repo: str,
    sha: str,
    filename: str,
    header: dict[str, Any],
    header_len: int,
    thresholds: dict[str, Any] | None = None,
    seed: int | None = None,
) -> WeightSample:
    """Sampled weight scan of a remote safetensors file whose header has been read.

    Reads a few windows of every float tensor with HTTP range requests, at most MAX_REMOTE_SAMPLE_BYTES
    and MAX_SAMPLE_REQUESTS per file, and applies the local tensor rules to them. A sample cannot see a
    payload between its windows: callers must report it as a sample (WeightSample.complete is False).
    """
    from aegis.thresholds import DEFAULT_THRESHOLDS

    seed = secrets.randbits(63) if seed is None else seed
    sample = plan_weight_sample(header, 8 + header_len, seed)
    encoded_repo = urllib.parse.quote(repo, safe="/")
    url = (
        f"https://huggingface.co/{encoded_repo}/resolve/{urllib.parse.quote(sha, safe='')}/"
        f"{urllib.parse.quote(filename, safe='/')}"
    )
    _judge_sample(sample, _fetch_sample(url, sample), thresholds or DEFAULT_THRESHOLDS)
    return sample


def _sample_findings(path: str, sample: WeightSample) -> list[Finding]:
    """Findings of a weight sample. A finding in a partly read tensor says how much of it was read."""
    from aegis.findings import from_safetensors
    from aegis.verdict import percent

    findings = from_safetensors(path, sample.results)
    by_name = {t.name: t for t in sample.tensors}
    for finding in findings:
        tensor = by_name.get(finding.location.get("tensor", ""))
        if tensor is not None and not tensor.whole:
            finding.message += f" (in a sample of {percent(tensor.fraction_read)} of the tensor)"
            finding.evidence.update(
                bytes_read=tensor.bytes_read, tensor_bytes=tensor.nbytes, fraction_read=round(tensor.fraction_read, 6)
            )
    for problem in sample.findings:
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


def scan_remote_repo(
    target: str,
    sample_weights: bool = False,
    thresholds: dict[str, Any] | None = None,
    seed: int | None = None,
) -> list[dict[str, Any]]:
    """Inspect all remote model files in a Hugging Face repository.

    With ``sample_weights``, each safetensors file whose header could be read also gets the sampled
    weight scan (sample_safetensors_weights): its outcome carries ``weight_sample`` and the tensor
    results, and its verdict says it was a sample.
    """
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
            sample = None
            if sample_weights and header is not None:
                sample = sample_safetensors_weights(
                    hub_info.repo, hub_info.sha, filename, header, res.header_bytes, thresholds, seed
                )
                outcome["weight_sample"] = sample
                outcome["tensor_results"] = sample.results
                outcome["findings"] = findings = findings + _sample_findings(file_path, sample)
            outcome["verdict"] = file_verdict(
                file_path, "safetensors", findings, sample=sample.summary() if sample else None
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

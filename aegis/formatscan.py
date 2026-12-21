"""Header-level checks for .safetensors files.

The safetensors library already rejects malformed structure: overlapping or
out-of-range offsets, trailing bytes and truncated headers. What it accepts
without complaint is free-form data inside the JSON header: the ``__metadata__``
map, tensor names and whitespace. Each of these can carry a hidden payload, so
this module reads the header directly and checks those channels.
"""

import base64
import binascii
import contextlib
import json
import re
import struct
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from aegis.picklescan import _preview, _source_text, source_check
from aegis.secrets import find_secrets

# Real metadata is a few short strings such as a format tag or a generator name.
MAX_METADATA_VALUE_BYTES = 1024
MAX_METADATA_TOTAL_BYTES = 4096
# Padding for 8-byte alignment is at most 7 bytes. Anything beyond a small slack is unexplained.
MAX_HEADER_SLACK_BYTES = 16
MAX_TENSOR_NAME_BYTES = 256

# T53: loading never runs metadata, but a script that evals a value would. Values within the per-value
# limit are read as Python with the pickle scan's source check (shadowed callables, T51): as written,
# decoded from base64 or hex, and the strings inside a JSON value. No reading is longer than the value,
# which is far under the parse limit (picklescan.MAX_PARSE_CHARS), so each one is parsed whole. Longer
# values are already findings (T05) with the same treatment. Real metadata has tens of values; past this
# many distinct values (far over the T05 total limit) the rest are reported as not read, never passed.
MAX_SOURCE_CHECKED_VALUES = 4096
_BASE64 = re.compile(r"[A-Za-z0-9+/]+={0,2}|[A-Za-z0-9_-]+={0,2}")
_HEX = re.compile(r"(?:[0-9A-Fa-f]{2})+")
# Findings on __metadata__, which `aegis disarm --strip-metadata` treats.
_METADATA_CHANNELS = frozenset({"metadata", "metadata_source", "metadata_source_unverified", "secret"})


@dataclass
class FormatFinding:
    severity: str  # SUSPICIOUS
    channel: str  # metadata | metadata_source[_unverified] | secret | header_whitespace | tensor_name
    where: str  # pinpoints the key, tensor or byte count
    message: str
    treatment: str  # sanitize (strip metadata or rewrite header) | quarantine
    key: str | None = None  # the __metadata__ key of a finding on one value; None for anything else


@dataclass
class FormatScanResult:
    path: str
    header_bytes: int = 0
    findings: list[FormatFinding] = field(default_factory=list)
    metadata_values: int = 0  # values in __metadata__

    @property
    def is_suspicious(self) -> bool:
        return bool(self.findings)


def _strings(value: object) -> Iterator[str]:
    """Every string in a parsed JSON value, keys included."""
    todo = [value]
    while todo:
        item = todo.pop()
        if isinstance(item, str):
            yield item
        elif isinstance(item, dict):
            todo.extend(item.keys())
            todo.extend(item.values())
        elif isinstance(item, list):
            todo.extend(item)


def _decodings(text: str) -> Iterator[tuple[str, str | bytes]]:
    """``text`` as written, then decoded from base64 or hex where it is that and nothing else."""
    yield "", text
    stripped = text.strip()
    if len(stripped) >= 4 and len(stripped) % 4 == 0 and _BASE64.fullmatch(stripped):
        # URL-safe base64 ("-", "_") is read with the standard alphabet; text that is not base64 is refused.
        with contextlib.suppress(binascii.Error):
            yield "base64-encoded ", base64.b64decode(stripped.translate({45: 43, 95: 47}), validate=True)
    if _HEX.fullmatch(stripped):
        yield "hex-encoded ", bytes.fromhex(stripped)


def _readings(text: str) -> Iterator[tuple[str, str | bytes]]:
    """(how, text) for each way a script could turn a metadata value into Python source."""
    for how, reading in _decodings(text):
        yield f"is {how}", reading
    if text.lstrip()[:1] in ("{", "["):
        try:
            parsed = json.loads(text)
        except (ValueError, RecursionError):  # not JSON, or nested deeper than the parser goes
            return
        for string in _strings(parsed):
            for how, reading in _decodings(string):
                yield f"has a string in its JSON that is {how}", reading


def _metadata_source(value: str) -> str:
    """What a metadata value does when run as Python ("is Python source that imports os: ..."), or ""."""
    for how, reading in _readings(value):
        text = reading if isinstance(reading, str) else _source_text(reading)
        if not text:
            continue
        code, detail = source_check(text, dangerous_only=True)
        if code:
            return f"{how}Python source that {detail}: {_preview(text)}"
    return ""


def _metadata_scan(metadata: dict) -> FormatScanResult:
    raw = json.dumps({"__metadata__": metadata}, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return scan_safetensors_header_bytes(raw, len(raw))


def strip_flagged_metadata(metadata: dict) -> tuple[dict, list[str]]:
    """``metadata`` without the values the header scan flags, and the keys removed (sorted).

    A value is removed when it is flagged itself: over the size limit, Python source that does something
    dangerous, or a credential. Every other key is kept. If the rest is still over the total limit, the
    largest values go first until it fits, never the `format` tag that loaders read; values that were not
    read for source (past MAX_SOURCE_CHECKED_VALUES) are read once it fits, and removed if flagged.
    Raises ValueError if the result would still be flagged, which the steps above rule out.
    """
    kept = dict(metadata)
    removed: list[str] = []

    def drop_flagged() -> None:
        for finding in _metadata_scan(kept).findings:
            if finding.key is not None and finding.key in kept:
                del kept[finding.key]
                removed.append(finding.key)

    drop_flagged()
    total = sum(len(str(value).encode("utf-8")) for value in kept.values())
    by_size = sorted((k for k in kept if k != "format"), key=lambda k: (-len(str(kept[k]).encode("utf-8")), k))
    for key in by_size:
        if total <= MAX_METADATA_TOTAL_BYTES and len(set(map(str, kept.values()))) <= MAX_SOURCE_CHECKED_VALUES:
            break
        total -= len(str(kept.pop(key)).encode("utf-8"))
        removed.append(key)
    drop_flagged()
    if any(f.channel in _METADATA_CHANNELS for f in _metadata_scan(kept).findings):
        raise ValueError("metadata is still flagged after the flagged values were removed")
    return kept, sorted(removed)


def scan_safetensors_header_bytes(raw: bytes, header_len: int, label: str = "") -> FormatScanResult:
    """Check parsed safetensors header bytes for data hidden outside tensor bytes."""
    result = FormatScanResult(path=label, header_bytes=header_len)
    full = json.loads(raw)
    header = dict(full)
    metadata = header.pop("__metadata__", None) or {}
    result.metadata_values = len(metadata)

    total = 0
    checked: dict[str, str] = {}  # metadata text -> what it does as Python; identical values are read once
    unread = 0
    for key, value in metadata.items():
        size = len(str(value).encode("utf-8"))
        total += size
        if size > MAX_METADATA_VALUE_BYTES:
            result.findings.append(
                FormatFinding(
                    "SUSPICIOUS",
                    "metadata",
                    f"__metadata__['{key}']",
                    f"metadata value is {size} bytes (limit {MAX_METADATA_VALUE_BYTES}) - possible hidden payload",
                    "sanitize",
                    key,
                )
            )
            continue
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        if text not in checked:
            if len(checked) >= MAX_SOURCE_CHECKED_VALUES:
                unread += 1
                continue
            checked[text] = _metadata_source(text)
        if action := checked[text]:
            result.findings.append(
                FormatFinding(
                    "SUSPICIOUS",
                    "metadata_source",
                    f"__metadata__['{key}']",
                    f"metadata value {action}. Loading the file never runs it; a script that evals the value would",
                    "sanitize",
                    key,
                )
            )
    if unread:
        result.findings.append(
            FormatFinding(
                "SUSPICIOUS",
                "metadata_source_unverified",
                "__metadata__",
                f"{unread:,} metadata values were not read for Python source: the metadata has more than "
                f"{MAX_SOURCE_CHECKED_VALUES:,} distinct values. A script that evals one of them would run it",
                "sanitize",
            )
        )
    if total > MAX_METADATA_TOTAL_BYTES and not any(f.channel == "metadata" for f in result.findings):
        result.findings.append(
            FormatFinding(
                "SUSPICIOUS",
                "metadata",
                "__metadata__",
                f"metadata totals {total} bytes (limit {MAX_METADATA_TOTAL_BYTES})",
                "sanitize",
            )
        )

    for key, value in metadata.items():
        for kind, masked in find_secrets(str(value)):
            result.findings.append(
                FormatFinding(
                    "SUSPICIOUS",
                    "secret",
                    f"__metadata__['{key}']",
                    f"{kind} in metadata ({masked}) - leaked credential; tell the owner privately and have it revoked",
                    "sanitize",
                    key,
                )
            )

    # The canonical header has no whitespace. Any extra bytes are unexplained padding.
    # Re-serialise the parsed header as written, including an empty __metadata__ block.
    # ensure_ascii=False matches the library, which writes UTF-8 without escaping.
    canonical = json.dumps(full, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    slack = header_len - len(canonical)
    if slack > MAX_HEADER_SLACK_BYTES:
        result.findings.append(
            FormatFinding(
                "SUSPICIOUS",
                "header_whitespace",
                "header",
                f"{slack} bytes of unexplained whitespace or padding in the JSON header - a bit-level channel",
                "sanitize",
            )
        )

    for name in header:
        size = len(name.encode("utf-8"))
        if size > MAX_TENSOR_NAME_BYTES:
            result.findings.append(
                FormatFinding(
                    "SUSPICIOUS",
                    "tensor_name",
                    name[:40] + "...",
                    f"tensor name is {size} bytes (limit {MAX_TENSOR_NAME_BYTES}) - possible hidden payload",
                    "quarantine",
                )
            )
    return result


def scan_safetensors_header(path: str | Path) -> FormatScanResult:
    """Check the safetensors header for data hidden outside the tensor bytes."""
    path = Path(path)
    result = FormatScanResult(path=str(path))
    with open(path, "rb") as handle:
        prefix = handle.read(8)
        if len(prefix) < 8:
            return result
        (header_len,) = struct.unpack("<Q", prefix)
        raw = handle.read(header_len)

    return scan_safetensors_header_bytes(raw, header_len, str(path))

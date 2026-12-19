"""Find which tensors of a safetensors file hold packed quantized values.

Only the safetensors header and the repo's small JSON config files are read; no model is
loaded and no tensor data is touched. The answer feeds `scan_safetensors(packed_formats=...)`,
which unpacks those tensors and reports statistics (issue #32).

Formats:
  * GPTQ / AWQ: `*.qweight` int32 tensors, with the bit width from `quantize_config.json`
    (`bits`, or `w_bit` for AWQ) or from `quantization_config` in `config.json`.
  * bitsandbytes 4-bit: a `*.weight` tensor that has `*.weight.quant_state.bitsandbytes__*`
    siblings in the same file.
  * MLX: a U32 `*.weight` tensor with `*.scales` and `*.biases` siblings, when `config.json`
    declares `quantization` (mlx-lm's affine mode, 2, 4 or 8 bits; per-module entries override
    the default width).
  * FP8 needs no hint: the Rust core recognises the dtype.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import TypeGuard

SUPPORTED_BITS = (2, 4, 8)
_BNB_STATE = ".quant_state.bitsandbytes__"


def _header_dtypes(path: Path) -> dict[str, str]:
    """{tensor name: dtype} from the safetensors header."""
    with open(path, "rb") as handle:
        prefix = handle.read(8)
        if len(prefix) < 8:
            return {}
        (length,) = struct.unpack("<Q", prefix)
        if length > 100_000_000:  # a real header is far smaller; do not read an absurd length
            return {}
        header = json.loads(handle.read(length))
    if not isinstance(header, dict):
        return {}
    return {
        name: str(entry.get("dtype")) if isinstance(entry, dict) else ""
        for name, entry in header.items()
        if name != "__metadata__"
    }


# Python 3.10 to 3.12 raise RecursionError, not ValueError, on deeply nested JSON.
_JSON_ERRORS = (OSError, ValueError, RecursionError)


def _read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except _JSON_ERRORS:
        return {}
    return data if isinstance(data, dict) else {}


def _quant_settings(directory: Path) -> tuple[str | None, object]:
    """(method, bits) from quantize_config.json, else config.json's quantization_config."""
    own = _read_json(directory / "quantize_config.json")
    if "w_bit" in own or "bits" in own:
        if "w_bit" in own:
            return "awq", own["w_bit"]
        return str(own.get("quant_method") or "gptq").lower(), own.get("bits")
    nested = _read_json(directory / "config.json").get("quantization_config")
    if isinstance(nested, dict):
        return str(nested.get("quant_method") or "").lower() or None, nested.get("bits", nested.get("w_bit"))
    return None, None


def _valid_bits(bits: object) -> TypeGuard[int]:
    # bool is an int subclass; True would otherwise pass for 1-bit, which is not supported anyway.
    return isinstance(bits, int) and not isinstance(bits, bool) and bits in SUPPORTED_BITS


def _mlx_weights(directory: Path, dtypes: dict[str, str]) -> dict[str, tuple[str, int]]:
    """MLX affine-quantized weights and their width, from config.json's `quantization`."""
    settings = _read_json(directory / "config.json").get("quantization")
    if not isinstance(settings, dict) or settings.get("mode", "affine") != "affine":
        return {}  # other modes (mxfp4, nvfp4) store float codes, not affine integers
    found: dict[str, tuple[str, int]] = {}
    for name, dtype in dtypes.items():
        module = name.removesuffix(".weight")
        if module == name or dtype != "U32" or f"{module}.scales" not in dtypes or f"{module}.biases" not in dtypes:
            continue
        override = settings.get(module)
        bits = override.get("bits") if isinstance(override, dict) else settings.get("bits")
        # 3-, 5- and 6-bit values straddle words and cannot be read one word at a time.
        if _valid_bits(bits):
            found[name] = ("mlx", bits)
    return found


def detect_packed_formats(path: str | Path) -> dict[str, tuple[str, int]]:
    """{tensor name: (format, bits)} for the packed tensors of one safetensors file.

    Never raises: a missing, malformed or unsupported config simply yields no entry, so a
    scan carries on without packed statistics.
    """
    path = Path(path)
    try:
        dtypes = _header_dtypes(path)
    except _JSON_ERRORS:
        return {}
    names = list(dtypes)

    found: dict[str, tuple[str, int]] = {}
    method, bits = _quant_settings(path.parent)
    if method in ("gptq", "awq") and _valid_bits(bits):
        for name in names:
            if name.endswith(".qweight"):
                found[name] = (method, bits)

    states = {name.split(_BNB_STATE)[0] for name in names if _BNB_STATE in name}
    for name in names:
        if name in states and name.endswith(".weight"):
            found[name] = ("bnb4", 4)
    found.update(_mlx_weights(path.parent, dtypes))
    return found

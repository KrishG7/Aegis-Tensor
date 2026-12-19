"""Aegis-Tensor: is this model file safe to load and run?

Reads safetensors, GGUF, PyTorch and other pickle checkpoints, numpy, Keras and ONNX files
without loading them, and gives one verdict with a next step.
"""

import importlib.util
from typing import Any

__version__ = "0.2.0"

# Import compiled Rust core extension if available
try:
    from aegis.aegis_core import (
        TensorScanResult,
        benford_law_mad,
        benford_law_stats,
        mantissa_bit_plane_entropy,
        scan_safetensors,
        scan_small_tensor_pool,
        scan_tensor_bytes,
        shannon_entropy_bytes,
        shannon_entropy_chunked,
    )

    CORE_AVAILABLE = True
except ImportError:
    # Graceful fallback when aegis_core hasn't been compiled yet with maturin
    CORE_AVAILABLE = False
    TensorScanResult = None
    scan_safetensors = None
    scan_small_tensor_pool = None
    scan_tensor_bytes = None
    shannon_entropy_chunked = None
    shannon_entropy_bytes = None
    mantissa_bit_plane_entropy = None
    benford_law_mad = None
    benford_law_stats = None

# PyTorch is needed only by `aegis fuzz`. Checking that it is installed is cheap; importing it
# costs about a second and 170 MB, so the fuzzer module is loaded on first use (PEP 562).
TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None

_FUZZER_NAMES = frozenset(
    {
        "ActivationHookManager",
        "DynamicTrojanFuzzer",
        "LayerActivationStat",
        "LayerAnomaly",
        "LayerBaselineStat",
        "TrojanScanReport",
        "build_auto_fuzz_suite",
        "classify_module_region",
        "generate_boundary_inputs",
        "generate_gaussian_noise",
        "generate_patch_triggers",
        "generate_token_perturbations",
    }
)


def __getattr__(name: str) -> Any:
    if name in _FUZZER_NAMES:
        from aegis import fuzzer

        return getattr(fuzzer, name)
    raise AttributeError(f"module 'aegis' has no attribute {name!r}")


__all__ = [
    "CORE_AVAILABLE",
    "TORCH_AVAILABLE",
    "ActivationHookManager",
    "DynamicTrojanFuzzer",
    "LayerActivationStat",
    "LayerAnomaly",
    "LayerBaselineStat",
    "TensorScanResult",
    "TrojanScanReport",
    "__version__",
    "benford_law_mad",
    "benford_law_stats",
    "build_auto_fuzz_suite",
    "classify_module_region",
    "generate_boundary_inputs",
    "generate_gaussian_noise",
    "generate_patch_triggers",
    "generate_token_perturbations",
    "mantissa_bit_plane_entropy",
    "scan_safetensors",
    "scan_small_tensor_pool",
    "scan_tensor_bytes",
    "shannon_entropy_bytes",
    "shannon_entropy_chunked",
]

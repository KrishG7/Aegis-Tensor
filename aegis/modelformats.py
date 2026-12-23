"""Scanners for GGUF, Keras (.keras and legacy HDF5) and ONNX model files.

Nothing is executed and no model is loaded through its framework:
* GGUF is parsed from its binary layout. Chat templates are checked for Jinja
  template-injection patterns (the class behind CVE-2024-34359 in llama-cpp-python),
  and unquantized tensors get the same statistics as safetensors tensors.
* Keras configs are read as JSON. Lambda layers (which carry marshalled Python
  bytecode) and custom objects outside Keras are flagged. Weights get tensor statistics
  when h5py is installed.
* ONNX graphs are read with `onnx.load(load_external_data=False)`, so external data
  files are never opened. External data paths that leave the model directory and
  custom operator domains are flagged; float initializers get tensor statistics.
"""

import io
import json
import struct
import unicodedata
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from aegis.picklescan import PickleScanResult, _classify

GGUF_MAGIC = b"GGUF"
HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"

# GGUF metadata value types -> struct format (strings and arrays are handled separately).
_GGUF_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
# ggml tensor types that store plain floats, with their safetensors dtype names.
_GGML_FLOAT_TYPES = {0: ("F32", 4), 1: ("F16", 2), 28: ("F64", 8), 30: ("BF16", 2)}
# Jinja patterns that reach Python internals or the OS. Legitimate chat templates do not
# need dunder attributes, the `attr` filter or process/eval calls.
_ONNX_STANDARD_DOMAINS = {"", "ai.onnx", "ai.onnx.ml", "ai.onnx.preview.training", "ai.onnx.training"}


@dataclass
class ModelFormatResult(PickleScanResult):
    """Container-style findings plus per-tensor statistics."""

    tensor_results: list[Any] = field(default_factory=list)
    # Float tensors too small for the lane rules, by dtype, pooled once the file is read.
    small_tensors: dict[str, list[tuple[str, bytes]]] = field(default_factory=dict, repr=False)


def sniff_format(path: str | Path) -> str | None:
    """'gguf', 'hdf5', 'keras' or 'onnx' when the file is one of these formats, else None."""
    path = Path(path)
    with open(path, "rb") as handle:
        head = handle.read(16)
    if head[:4] == GGUF_MAGIC:
        return "gguf"
    if head[:8] == HDF5_MAGIC:
        return "hdf5"
    if head[:4] == b"PK\x03\x04":
        try:
            names = set(zipfile.ZipFile(path).namelist())
        except (zipfile.BadZipFile, OSError):
            return None
        if "config.json" in names and ("metadata.json" in names or any(n.endswith(".h5") for n in names)):
            return "keras"
        return None
    # ONNX has no magic number; a ModelProto starts with field 1 (ir_version), tag 0x08.
    if head[:1] == b"\x08" and path.suffix.lower() == ".onnx":
        return "onnx"
    return None


def scan_model_format(path: str | Path, fmt: str, thresholds: dict[str, Any]) -> ModelFormatResult:
    path = Path(path)
    result = ModelFormatResult(path=str(path), format=fmt)
    {"gguf": _scan_gguf, "hdf5": _scan_hdf5, "keras": _scan_keras, "onnx": _scan_onnx}[fmt](path, result, thresholds)
    _pool_small_tensors(result, thresholds)
    return result


# Below this many elements a tensor is too short for the exponent-lane and bit-plane rules, so
# such tensors are pooled by dtype and checked together, as the Rust core does for safetensors.
_POOL_BELOW = 256
_POOLED_DTYPES = ("F32", "F16", "BF16")


def _tensor_stats(
    result: ModelFormatResult, name: str, dtype: str, shape: list[int], data: bytes, thresholds: dict[str, Any]
) -> None:
    from aegis import scan_tensor_bytes

    if scan_tensor_bytes is None:
        return
    result.tensor_results.append(
        scan_tensor_bytes(
            name,
            dtype,
            list(shape),
            data,
            thresholds["entropy"],
            thresholds["benford"],
            thresholds["exponent"],
            thresholds["plane"],
            exponent_f16_entropy_threshold=thresholds["exponent_f16"],
        )
    )
    count = 1
    for dim in shape:
        count *= dim
    if dtype in _POOLED_DTYPES and 0 < count < _POOL_BELOW:
        result.small_tensors.setdefault(dtype, []).append((name, data))


def _pool_small_tensors(result: ModelFormatResult, thresholds: dict[str, Any]) -> None:
    """Check the small float tensors of each dtype together: a payload split into many tensors,
    each under the floor of the lane rules, is still seen (T19, C22)."""
    from aegis import scan_small_tensor_pool

    pools, result.small_tensors = result.small_tensors, {}
    if scan_small_tensor_pool is None:
        return
    for dtype in _POOLED_DTYPES:
        pooled = scan_small_tensor_pool(
            dtype,
            pools.get(dtype, []),
            thresholds["entropy"],
            thresholds["benford"],
            thresholds["exponent"],
            thresholds["plane"],
            exponent_f16_entropy_threshold=thresholds["exponent_f16"],
        )
        if pooled is not None:
            result.tensor_results.append(pooled)


def _check_template(text: str, result: ModelFormatResult, where: str) -> None:
    from aegis.templatescan import check_template

    for code, message in check_template(text):
        if code == "injection":
            result.add(
                "CRITICAL",
                f"chat template: {message}. An unsandboxed Jinja loader would run code (CVE-2024-34359)",
                where,
                code="gguf_template",
            )
        else:
            result.add("SUSPICIOUS", f"chat template: {message}", where, code="gguf_template_unverifiable")


def _check_secrets(metadata: dict[str, Any], result: ModelFormatResult, label: str) -> None:
    from aegis.secrets import find_secrets

    for key, value in metadata.items():
        if isinstance(value, str):
            for kind, masked in find_secrets(value):
                result.add(
                    "SUSPICIOUS",
                    f"{kind} in metadata ({masked}) - leaked credential; tell the owner privately and have it revoked",
                    f"{label}:{key}",
                    code="secret",
                )


# --- GGUF -------------------------------------------------------------------------


class _Reader:
    def __init__(self, data):
        self.data, self.pos = data, 0

    def take(self, fmt: str):
        size = struct.calcsize(fmt)
        if self.pos + size > len(self.data):
            raise ValueError(f"truncated at byte {self.pos}")
        (value,) = struct.unpack_from(fmt, self.data, self.pos)
        self.pos += size
        return value

    def string(self) -> str:
        length = self.take("<Q")
        if self.pos + length > len(self.data):
            raise ValueError(f"string of {length} bytes runs past the end of the file")
        raw = bytes(self.data[self.pos : self.pos + length])
        self.pos += length
        return raw.decode("utf-8", "replace")

    def value(self, kind: int):
        if kind in _GGUF_SCALARS:
            return self.take(_GGUF_SCALARS[kind])
        if kind == 8:
            return self.string()
        if kind == 9:
            item_kind, count = self.take("<I"), self.take("<Q")
            if item_kind in _GGUF_SCALARS:  # skip fixed-size arrays without materialising them
                size = struct.calcsize(_GGUF_SCALARS[item_kind]) * count
                if self.pos + size > len(self.data):
                    raise ValueError("array runs past the end of the file")
                self.pos += size
                return None
            return [self.value(item_kind) for _ in range(count)]
        raise ValueError(f"unknown GGUF value type {kind}")


def parse_gguf_header(data) -> tuple[dict[str, Any], list[tuple[str, list[int], int, int]], int]:
    """(metadata, tensor infos, end of header). ``data`` may be a prefix of the file;
    ValueError("truncated ...") means more bytes are needed. Fixed-size arrays are skipped."""
    reader = _Reader(data)
    if reader.take("<I") != struct.unpack("<I", GGUF_MAGIC)[0]:
        raise ValueError("not a GGUF file")
    _version, n_tensors, n_kv = reader.take("<I"), reader.take("<Q"), reader.take("<Q")
    metadata = {}
    for _ in range(n_kv):
        key = reader.string()
        metadata[key] = reader.value(reader.take("<I"))
    infos = []
    for _ in range(n_tensors):
        name = reader.string()
        dims = [reader.take("<Q") for _ in range(reader.take("<I"))]
        infos.append((name, dims, reader.take("<I"), reader.take("<Q")))
    return metadata, infos, reader.pos


def chat_templates(metadata: dict[str, Any]) -> dict[str, str]:
    return {k: v for k, v in metadata.items() if k.startswith("tokenizer.chat_template") and isinstance(v, str)}


def _scan_gguf(path: Path, result: ModelFormatResult, thresholds: dict[str, Any]) -> None:
    import mmap

    with open(path, "rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
        try:
            metadata, infos, header_end = parse_gguf_header(data)
        except (ValueError, struct.error) as error:
            result.add("SUSPICIOUS", f"malformed GGUF ({error})", path.name, code="gguf_malformed")
            return
        for key, value in chat_templates(metadata).items():
            _check_template(value, result, f"{path.name}:{key}")
        _check_secrets(metadata, result, path.name)
        alignment = metadata.get("general.alignment") or 32
        data_start = -(-header_end // alignment) * alignment
        for name, dims, ggml_type, offset in infos:
            if ggml_type not in _GGML_FLOAT_TYPES:
                continue  # quantized blocks: statistics for floats do not apply
            dtype, width = _GGML_FLOAT_TYPES[ggml_type]
            count = 1
            for d in dims:
                count *= d
            start, end = data_start + offset, data_start + offset + count * width
            if end > len(data):
                result.add(
                    "SUSPICIOUS",
                    f"tensor {name} points past the end of the file",
                    f"{path.name}:{name}",
                    code="gguf_malformed",
                )
                continue
            _tensor_stats(result, name, dtype, list(reversed(dims)), bytes(data[start:end]), thresholds)


# --- Keras -------------------------------------------------------------------------

# Most bytes of a Keras JSON config (config.json or HDF5 model_config/training_config) parsed.
MAX_KERAS_CONFIG_BYTES = 64 << 20
# Most bytes read from an embedded .h5 file inside a .keras zip (matches pickle zip bomb limit).
MAX_KERAS_H5_BYTES = 2 << 30

# Mirrored verbatim from keras-team/keras @ 4c2a1da8547edf707fcd71bd641fbf5c3b7b2e15
# keras/src/saving/serialization_lib.py lines 35-71.
KERAS_NON_MODELING_APIS = frozenset(
    {
        "keras.backend.clear_session",
        "keras.config.enable_unsafe_deserialization",
        "keras.models.load_model",
        "keras.models.model_from_json",
        "keras.models.save_model",
        "keras.preprocessing.image_dataset_from_directory",
        "keras.preprocessing.image.load_img",
        "keras.preprocessing.image.save_img",
        "keras.preprocessing.text_dataset_from_directory",
        "keras.saving.deserialize_keras_object",
        "keras.saving.load_model",
        "keras.saving.load_weights",
        "keras.saving.register_keras_serializable",
        "keras.saving.save_model",
        "keras.saving.save_weights",
        "keras.saving.serialize_keras_object",
        "keras.utils.audio_dataset_from_directory",
        "keras.utils.clear_session",
        "keras.utils.deserialize_keras_object",
        "keras.utils.get_file",
        "keras.utils.image_dataset_from_directory",
        "keras.utils.load_img",
        "keras.utils.model_to_dot",
        "keras.utils.plot_model",
        "keras.utils.register_keras_serializable",
        "keras.utils.save_img",
        "keras.utils.serialize_keras_object",
        "keras.utils.text_dataset_from_directory",
        "keras.visualization.plot_bounding_box_gallery",
        "keras.visualization.plot_image_gallery",
        "keras.visualization.plot_segmentation_mask_gallery",
    }
)
# Leaf names from KERAS_NON_MODELING_APIS, used to catch internal keras.src.* spellings too.
_NON_MODELING_LEAF_NAMES = frozenset(api.rsplit(".", 1)[1] for api in KERAS_NON_MODELING_APIS)
_KERAS_MODULE_PREFIXES = ("keras", "tf_keras", "tensorflow")
_KERAS_ALIAS_PREFIXES = ("tensorflow.python.keras.", "tensorflow.keras.", "tf_keras.")
_KERAS_CLASS_MODULE_PREFIXES = (
    "keras.layers",
    "keras.models",
    "keras.saving",
    "keras.src.layers",
    "keras.src.models",
    "keras.src.saving",
)
_KERAS_LOOKUP_LAYERS = frozenset({"StringLookup", "IntegerLookup", "TextVectorization"})
_UNSAFE_DESER_API = "keras.config.enable_unsafe_deserialization"


def _load_keras_json(raw: bytes | str) -> tuple[Any, list[str]]:
    """Parse Keras JSON while recording any duplicate object keys (parser-differential guard)."""
    duplicates: list[str] = []

    def pairs_hook(items: list[tuple[str, Any]]) -> dict[str, Any]:
        seen: set[str] = set()
        for key, _ in items:
            if key in seen and key not in duplicates:
                duplicates.append(key)
            seen.add(key)
        return dict(items)

    return json.loads(raw, object_pairs_hook=pairs_hook), duplicates


def _walk_layers(node: Any) -> Iterator[dict[str, Any]]:
    """Iteratively yield every dict containing ``class_name`` (cycle- and depth-safe)."""
    stack: list[Any] = [node]
    seen: set[int] = set()
    while stack:
        current = stack.pop()
        if isinstance(current, dict):
            obj_id = id(current)
            if obj_id in seen:
                continue
            seen.add(obj_id)
            if "class_name" in current:
                yield current
            # Push values in reverse so traversal order matches recursive order.
            stack.extend(reversed(list(current.values())))
        elif isinstance(current, list):
            obj_id = id(current)
            if obj_id in seen:
                continue
            seen.add(obj_id)
            stack.extend(reversed(current))


def _norm(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = unicodedata.normalize("NFKC", value).strip()
    return normalized or None


def _canonical_keras_target(dotted: str) -> str:
    for alias in _KERAS_ALIAS_PREFIXES:
        if dotted.startswith(alias):
            return "keras." + dotted[len(alias) :]
    return dotted


def _split_target(module: str | None, name: str | None) -> tuple[str | None, str | None, str | None]:
    """Return ``(mod, attr, full)`` from possibly dotted module/name fields."""
    if module and name:
        full = f"{module}.{name}"
        mod, _, attr = full.rpartition(".")
        return mod, attr, full
    target = name or module
    if not target:
        return None, None, None
    if "." in target:
        mod, _, attr = target.rpartition(".")
        return mod, attr, target
    return None, target, target


def _target_candidates(module: str | None, name: str | None, registered: str | None) -> list[tuple[str | None, str]]:
    candidates: list[tuple[str | None, str]] = []
    if module or name:
        candidates.append((module, name or ""))
    if registered and ">" in registered:
        reg_mod, _, reg_name = registered.partition(">")
        candidates.append((_norm(reg_mod), _norm(reg_name) or ""))
    return candidates


def _match_non_modeling_api(module: str | None, name: str | None, registered: str | None) -> str | None:
    for mod, attr_name in _target_candidates(module, name, registered):
        resolved_mod, resolved_attr, full = _split_target(mod, attr_name or None)
        if not full:
            continue
        canonical = _canonical_keras_target(full)
        if canonical in KERAS_NON_MODELING_APIS:
            return canonical
        if resolved_mod and resolved_attr in _NON_MODELING_LEAF_NAMES and canonical.startswith("keras."):
            return canonical
    return None


def _match_dangerous_callable(module: str | None, name: str | None, registered: str | None) -> tuple[str, str] | None:
    for mod, attr_name in _target_candidates(module, name, registered):
        resolved_mod, resolved_attr, full = _split_target(mod, attr_name or None)
        if not full or not resolved_attr:
            continue
        severity, message = _classify(resolved_mod or "builtins", resolved_attr)
        if severity == "CRITICAL":
            return full, message
    return None


def _is_keras_module(module: str | None) -> bool:
    if not module:
        return False
    return module.split(".", 1)[0] in _KERAS_MODULE_PREFIXES


def _is_class_like_callable(module: str | None, name: str | None) -> bool:
    resolved_mod, attr, _ = _split_target(module, name)
    if not attr:
        return False
    if attr == "TFSMLayer":
        return True
    mod = _canonical_keras_target(resolved_mod or module or "")
    return bool(mod and mod.startswith(_KERAS_CLASS_MODULE_PREFIXES) and attr[:1].isupper())


def _is_enable_unsafe_deserialization(layer: dict[str, Any]) -> bool:
    mod = _norm(layer.get("module"))
    cls = _norm(layer.get("class_name"))
    reg = _norm(layer.get("registered_name"))
    api = _match_non_modeling_api(mod, cls, reg)
    if api and api.endswith("enable_unsafe_deserialization"):
        return True
    if cls == "Lambda":
        layer_cfg = layer.get("config")
        if isinstance(layer_cfg, dict):
            kind, fn_mod, fn_name, _ = _inspect_lambda_function(layer_cfg.get("function"))
            if kind in ("named", "class"):
                fn_api = _match_non_modeling_api(fn_mod, fn_name, None)
                if fn_api and fn_api.endswith("enable_unsafe_deserialization"):
                    return True
    return False


def _inspect_lambda_function(fn: Any) -> tuple[str, str | None, str | None, str | None]:
    """Classify ``Lambda.config['function']`` into ``(kind, module, name, display)``."""
    if fn is None:
        return "none", None, None, None
    if isinstance(fn, list):
        # Legacy Keras 2 HDF5 stores Lambda bytecode as [base64_code, defaults, closure].
        return "bytecode", None, None, None
    if isinstance(fn, str):
        text = _norm(fn)
        if not text:
            return "none", None, None, None
        mod, attr, full = _split_target(None, text)
        return "named", mod, attr, full
    if isinstance(fn, dict):
        fn_cls = _norm(fn.get("class_name"))
        fn_mod = _norm(fn.get("module"))
        if fn_cls == "__lambda__":
            return "bytecode", None, None, None
        if fn_cls == "function":
            raw_cfg = fn.get("config")
            if isinstance(raw_cfg, dict) and "class_name" in raw_cfg:
                return _inspect_lambda_function(raw_cfg)
            fn_cfg = _norm(raw_cfg)
            if fn_cfg:
                mod, attr, full = _split_target(fn_mod, fn_cfg)
                return "named", mod, attr, full
            return "unknown", fn_mod, None, fn_mod or "function"
        if fn_cls:
            mod, attr, full = _split_target(fn_mod, fn_cls)
            return "class", mod, attr, full
        return "unknown", fn_mod, None, fn_mod or "dict"
    return "unknown", None, None, type(fn).__name__


def _format_non_modeling_message(name: str, api: str, layer_cfg: dict[str, Any], *, from_lambda: bool) -> str:
    prefix = f"Lambda layer '{name}' calls denied Keras API '{api}'" if from_lambda else f"denied Keras API '{api}'"
    args = layer_cfg.get("arguments")
    extract = bool(layer_cfg.get("extract")) or (isinstance(args, dict) and bool(args.get("extract")))
    if api.endswith("get_file") and extract:
        return (
            f"{prefix} with extract=True (downloads and unpacks an archive; "
            "archive path traversal risk, CVE-2025-12060)"
        )
    if api.endswith("enable_unsafe_deserialization"):
        return f"{prefix}, disabling Keras safe_mode deserialization checks (CVE-2025-9906)"
    return f"{prefix} (on Keras NON_MODELING_APIS; bypasses safe_mode, CVE-2025-8747)"


def _check_keras_config(config: Any, result: ModelFormatResult, where: str, *, in_hdf5: bool = False) -> None:
    layers = list(_walk_layers(config))
    unsafe_deser = any(_is_enable_unsafe_deserialization(layer) for layer in layers)
    escalate_lambda = in_hdf5 or unsafe_deser
    handled_fn_ids: set[int] = set()

    for layer in layers:
        if id(layer) in handled_fn_ids:
            continue
        cls = _norm(layer.get("class_name"))
        raw_cfg = layer.get("config")
        layer_cfg = raw_cfg if isinstance(raw_cfg, dict) else {}
        name = str(layer_cfg.get("name", cls or "unknown"))
        module = _norm(layer.get("module"))
        registered = _norm(layer.get("registered_name"))
        location = f"{where}:{name}"

        # 1. Dangerous non-Keras module/builtin/global (CVE-2025-1550) — judged by pickle tables.
        danger = _match_dangerous_callable(module, cls, registered)
        if danger is not None:
            full, why = danger
            result.add(
                "CRITICAL",
                f"Keras config references '{full}' ({why}); bypasses safe_mode (CVE-2025-1550)",
                location,
                code="keras_dangerous_callable",
            )
            continue

        # 2. Keras NON_MODELING_APIS (CVE-2025-8747, CVE-2025-9906, CVE-2025-12060).
        denied_api = _match_non_modeling_api(module, cls, registered)
        if denied_api is not None:
            result.add(
                "CRITICAL",
                _format_non_modeling_message(name, denied_api, layer_cfg, from_lambda=False),
                location,
                code="keras_dangerous_callable",
            )
            continue

        # 3. Lambda layers: distinguish bytecode from named functions and classes.
        if cls == "Lambda":
            fn_obj = layer_cfg.get("function")
            if isinstance(fn_obj, dict):
                handled_fn_ids.add(id(fn_obj))
                inner_cfg = fn_obj.get("config")
                if fn_obj.get("class_name") == "function" and isinstance(inner_cfg, dict) and "class_name" in inner_cfg:
                    handled_fn_ids.add(id(inner_cfg))
            kind, fn_mod, fn_name, fn_display = _inspect_lambda_function(fn_obj)
            fn_reg = _norm(fn_obj.get("registered_name")) if isinstance(fn_obj, dict) else None
            if kind in ("named", "class"):
                fn_danger = _match_dangerous_callable(fn_mod, fn_name, fn_reg)
                if fn_danger is not None:
                    full, why = fn_danger
                    result.add(
                        "CRITICAL",
                        f"Lambda layer '{name}' calls '{full}' ({why}); bypasses safe_mode",
                        location,
                        code="keras_dangerous_callable",
                    )
                    continue
                fn_denied = _match_non_modeling_api(fn_mod, fn_name, fn_reg)
                if fn_denied is not None:
                    result.add(
                        "CRITICAL",
                        _format_non_modeling_message(name, fn_denied, layer_cfg, from_lambda=True),
                        location,
                        code="keras_dangerous_callable",
                    )
                    continue
                if kind == "class" or _is_class_like_callable(fn_mod, fn_name):
                    result.add(
                        "CRITICAL",
                        f"Lambda layer '{name}' names class '{fn_display}' as its function "
                        "(bypasses safe_mode, GHSA-h9wx-xjg7-vr2f)",
                        location,
                        code="keras_dangerous_callable",
                    )
                    continue

            severity = "CRITICAL" if escalate_lambda else "SUSPICIOUS"
            context_note = ""
            if in_hdf5:
                context_note = " (in HDF5, Lambda runs even with safe_mode=True, CVE-2025-9905)"
            elif unsafe_deser:
                context_note = f" (config calls {_UNSAFE_DESER_API}, CVE-2025-9906)"
            elif layer.get("safe_mode") is None and "safe_mode" in layer:
                context_note = " (safe_mode is None, CVE-2026-12481)"

            if kind == "bytecode":
                msg = (
                    f"Lambda layer '{name}' stores Python bytecode that runs when the model is loaded "
                    f"without safe_mode{context_note}"
                )
            elif kind == "named" and fn_display:
                msg = f"Lambda layer '{name}' calls function '{fn_display}' when the model is loaded{context_note}"
            else:
                msg = f"Lambda layer '{name}' executes an unrecognised callable when loaded{context_note}"
            result.add(severity, msg, location, code="keras_lambda")
            continue

        # 4. External model / vocabulary loading layers (CVE-2026-1462, CVE-2025-12058).
        cls_leaf = cls.rsplit(".", 1)[-1] if cls else None
        reg_leaf = registered.rsplit(">", 1)[-1].rsplit(".", 1)[-1] if registered and ">" in registered else None
        if cls_leaf == "TFSMLayer" or reg_leaf == "TFSMLayer":
            filepath = layer_cfg.get("filepath")
            detail = f" from '{filepath}'" if isinstance(filepath, str) and filepath else ""
            result.add(
                "SUSPICIOUS",
                f"TFSMLayer '{name}' loads an external SavedModel{detail} (CVE-2026-1462)",
                location,
                code="keras_external_load",
            )
            continue

        lookup_name = (
            cls_leaf if cls_leaf in _KERAS_LOOKUP_LAYERS else (reg_leaf if reg_leaf in _KERAS_LOOKUP_LAYERS else None)
        )
        if lookup_name is not None:
            for vocab_key in ("vocabulary", "vocabulary_file"):
                vocab = layer_cfg.get(vocab_key)
                if isinstance(vocab, str) and vocab.strip():
                    result.add(
                        "SUSPICIOUS",
                        f"{lookup_name} layer '{name}' reads {vocab_key} from external path or URL '{vocab}' "
                        "(CVE-2025-12058)",
                        location,
                        code="keras_external_load",
                    )

        # 5. Ordinary third-party custom objects (kept as AEGIS-K002 medium).
        custom_module = module is not None and not _is_keras_module(module)
        custom_registration = registered is not None and ">" in registered
        if custom_module or custom_registration:
            result.add(
                "SUSPICIOUS",
                f"custom object '{cls}' from {module or registered} must be imported to load the model",
                location,
                code="keras_custom_object",
            )


def _check_h5_json_attr(handle: Any, attr_name: str, result: ModelFormatResult, label: str) -> None:
    raw = handle.attrs.get(attr_name)
    if raw is None:
        return
    try:
        text = raw.decode("utf-8", "replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
        if len(text.encode("utf-8")) > MAX_KERAS_CONFIG_BYTES:
            result.add(
                "SUSPICIOUS",
                f"HDF5 attribute '{attr_name}' exceeds {MAX_KERAS_CONFIG_BYTES:,} bytes (not parsed)",
                label,
                code="container_unreadable",
            )
            return
        config, dup_keys = _load_keras_json(text)
    except (ValueError, TypeError, RecursionError) as error:
        result.add(
            "SUSPICIOUS",
            f"unreadable Keras '{attr_name}' in HDF5 ({error})",
            label,
            code="container_unreadable",
        )
        return
    if dup_keys:
        result.add(
            "SUSPICIOUS",
            f"Keras '{attr_name}' in HDF5 has duplicate key(s) {dup_keys}: loaders disagree on which wins",
            label,
            code="container_unreadable",
        )
    _check_keras_config(config, result, label, in_hdf5=True)


def _h5_group_id(h5py: Any, obj: Any) -> Any:
    """Object identity for cycle detection across HDF5 hard links."""
    h5o = getattr(h5py, "h5o", None)
    obj_id = getattr(obj, "id", None)
    if h5o is not None and obj_id is not None:
        try:
            return h5o.get_info(obj_id).addr
        except (OSError, ValueError, TypeError, AttributeError):
            pass
    return id(obj)


def _scan_h5_weights(blob: bytes | Path, result: ModelFormatResult, label: str, thresholds) -> None:
    try:
        import h5py
        import numpy as np
    except ImportError:
        result.add("SUSPICIOUS", "HDF5 weights not inspected: install h5py", label, code="format_unavailable")
        return
    dtypes = {np.dtype("float32"): "F32", np.dtype("float16"): "F16", np.dtype("float64"): "F64"}
    source = io.BytesIO(blob) if isinstance(blob, bytes) else blob
    try:
        handle = h5py.File(source, "r")
    except (OSError, ValueError, TypeError) as error:
        result.add("SUSPICIOUS", f"unreadable HDF5 file ({error})", label, code="container_unreadable")
        return
    with handle:
        _check_h5_json_attr(handle, "model_config", result, label)
        _check_h5_json_attr(handle, "training_config", result, label)

        # Iterative link-aware walk: detect ExternalLink without following it, guard hard-link
        # cycles by object address, and check dataset external storage / is_virtual strictly
        # BEFORE reading any dataset bytes.
        stack: list[tuple[str, Any]] = [("", handle)]
        visited_groups: set[Any] = {_h5_group_id(h5py, handle)}
        while stack:
            prefix, group = stack.pop()
            try:
                keys = list(group.keys())
            except (OSError, ValueError, KeyError):
                continue
            for key in keys:
                name = f"{prefix}/{key}" if prefix else key
                where = f"{label}:{name}"
                try:
                    link = group.get(key, getlink=True)
                except (OSError, ValueError, KeyError):
                    continue
                if isinstance(link, h5py.ExternalLink):
                    result.add(
                        "SUSPICIOUS",
                        f"HDF5 external link '{name}' references '{link.filename}:{link.path}' "
                        "(not followed; potential arbitrary file read, CVE-2026-1669)",
                        where,
                        code="keras_hdf5_external",
                    )
                    continue
                if isinstance(link, h5py.SoftLink):
                    continue
                try:
                    obj = group.get(key)
                except (OSError, ValueError, KeyError):
                    continue
                if isinstance(obj, h5py.Group):
                    gid = _h5_group_id(h5py, obj)
                    if gid not in visited_groups:
                        visited_groups.add(gid)
                        stack.append((name, obj))
                elif isinstance(obj, h5py.Dataset):
                    external = getattr(obj, "external", None)
                    if external:
                        files = ", ".join(str(entry[0]) for entry in external)
                        result.add(
                            "SUSPICIOUS",
                            f"HDF5 dataset '{name}' uses external storage ({files}) "
                            "(not read; arbitrary local file read risk, CVE-2026-1669)",
                            where,
                            code="keras_hdf5_external",
                        )
                        continue
                    if getattr(obj, "is_virtual", False):
                        result.add(
                            "SUSPICIOUS",
                            f"HDF5 dataset '{name}' is a virtual dataset referencing external storage "
                            "(not read; arbitrary local file read risk, CVE-2026-1669)",
                            where,
                            code="keras_hdf5_external",
                        )
                        continue
                    if obj.dtype in dtypes and obj.size:
                        array = np.ascontiguousarray(obj[()], dtype=obj.dtype.newbyteorder("<"))
                        _tensor_stats(result, name, dtypes[obj.dtype], list(array.shape), array.tobytes(), thresholds)


def _read_zip_member_bounded(archive: zipfile.ZipFile, info: zipfile.ZipInfo, limit: int) -> bytes | None:
    with archive.open(info) as member:
        raw = member.read(limit + 1)
    return None if len(raw) > limit else raw


def _scan_keras(path: Path, result: ModelFormatResult, thresholds: dict[str, Any]) -> None:
    try:
        archive = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError, RuntimeError) as error:
        result.add("SUSPICIOUS", f"unreadable Keras archive ({error})", path.name, code="container_unreadable")
        return
    with archive:
        config_infos = [info for info in archive.infolist() if info.filename == "config.json"]
        if not config_infos:
            result.add(
                "SUSPICIOUS", "unreadable Keras config (missing config.json)", path.name, code="container_unreadable"
            )
            return
        if len(config_infos) > 1:
            result.add(
                "SUSPICIOUS",
                f"Keras archive has {len(config_infos)} duplicate 'config.json' entries: "
                "loaders disagree on which wins",
                path.name,
                code="container_unreadable",
            )
        for info in config_infos:
            try:
                raw = _read_zip_member_bounded(archive, info, MAX_KERAS_CONFIG_BYTES)
                if raw is None:
                    result.add(
                        "SUSPICIOUS",
                        f"Keras config.json exceeds {MAX_KERAS_CONFIG_BYTES:,} bytes (not parsed)",
                        path.name,
                        code="container_unreadable",
                    )
                    continue
                config, dup_keys = _load_keras_json(raw)
            except (ValueError, TypeError, RecursionError, zipfile.BadZipFile, OSError, RuntimeError) as error:
                result.add("SUSPICIOUS", f"unreadable Keras config ({error})", path.name, code="container_unreadable")
                continue
            if dup_keys:
                result.add(
                    "SUSPICIOUS",
                    f"Keras config.json has duplicate key(s) {dup_keys}: loaders disagree on which wins",
                    path.name,
                    code="container_unreadable",
                )
            _check_keras_config(config, result, path.name)
        for info in archive.infolist():
            if info.filename.endswith(".h5"):
                try:
                    data = _read_zip_member_bounded(archive, info, MAX_KERAS_H5_BYTES)
                except (zipfile.BadZipFile, OSError, RuntimeError) as error:
                    result.add(
                        "SUSPICIOUS",
                        f"unreadable embedded HDF5 '{info.filename}' ({error})",
                        f"{path.name}:{info.filename}",
                        code="container_unreadable",
                    )
                    continue
                if data is None:
                    result.add(
                        "SUSPICIOUS",
                        f"embedded HDF5 '{info.filename}' exceeds {MAX_KERAS_H5_BYTES:,} bytes (not read)",
                        f"{path.name}:{info.filename}",
                        code="container_unreadable",
                    )
                    continue
                _scan_h5_weights(data, result, f"{path.name}:{info.filename}", thresholds)


def _scan_hdf5(path: Path, result: ModelFormatResult, thresholds: dict[str, Any]) -> None:
    _scan_h5_weights(path, result, path.name, thresholds)


# --- ONNX --------------------------------------------------------------------------


def _graphs(graph) -> Iterator[Any]:
    yield graph
    for node in graph.node:
        for attribute in node.attribute:
            if attribute.HasField("g"):
                yield from _graphs(attribute.g)
            for sub in attribute.graphs:
                yield from _graphs(sub)


def _escapes_directory(location: str) -> bool:
    for flavour in (PurePosixPath(location), PureWindowsPath(location)):
        if flavour.is_absolute() or ".." in flavour.parts:
            return True
    return location.startswith("~")


def _scan_onnx(path: Path, result: ModelFormatResult, thresholds: dict[str, Any]) -> None:
    try:
        import onnx
    except ImportError:
        result.add("SUSPICIOUS", "ONNX model not inspected: install onnx", path.name, code="format_unavailable")
        return
    try:
        model = onnx.load(str(path), load_external_data=False)
    except Exception as error:
        result.add("SUSPICIOUS", f"unreadable ONNX model ({error})", path.name, code="container_unreadable")
        return
    float_types = {
        onnx.TensorProto.FLOAT: "F32",
        onnx.TensorProto.FLOAT16: "F16",
        onnx.TensorProto.BFLOAT16: "BF16",
        onnx.TensorProto.DOUBLE: "F64",
    }
    for graph in _graphs(model.graph):
        for tensor in graph.initializer:
            where = f"{path.name}:{tensor.name}"
            if tensor.data_location == onnx.TensorProto.EXTERNAL:
                location = {e.key: e.value for e in tensor.external_data}.get("location", "")
                if _escapes_directory(location):
                    result.add(
                        "SUSPICIOUS",
                        f"external data path '{location}' leaves the model directory "
                        "(a loader would read an arbitrary file)",
                        where,
                        code="onnx_external_path",
                    )
                else:
                    result.add(
                        "SUSPICIOUS",
                        f"tensor stored in external file '{location}' (not scanned)",
                        where,
                        code="onnx_external_data",
                    )
            elif tensor.data_type in float_types and tensor.raw_data:
                _tensor_stats(
                    result, tensor.name, float_types[tensor.data_type], list(tensor.dims), tensor.raw_data, thresholds
                )
        for node in graph.node:
            if node.domain not in _ONNX_STANDARD_DOMAINS:
                result.add(
                    "SUSPICIOUS",
                    f"node '{node.name or node.op_type}' uses custom operator "
                    f"{node.domain}::{node.op_type}, which needs a native library to run",
                    f"{path.name}:{node.name or node.op_type}",
                    code="onnx_custom_op",
                )

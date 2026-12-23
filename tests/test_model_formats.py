"""GGUF, Keras (.keras and HDF5) and ONNX scanners. Fixtures are built byte by byte or as
plain JSON; no framework loads any model."""

import json
import struct
import zipfile

import numpy as np
import pytest
from typer.testing import CliRunner

from aegis import CORE_AVAILABLE
from aegis.cli import app
from aegis.modelformats import sniff_format

needs_core = pytest.mark.skipif(not CORE_AVAILABLE, reason="aegis_core Rust extension not compiled")
runner = CliRunner()

CLEAN_TEMPLATE = "{% for message in messages %}{{ message['role'] }}: {{ message['content'] }}\n{% endfor %}"
SSTI_TEMPLATE = "{{ ''.__class__.__mro__[1].__subclasses__()[133].__init__.__globals__['popen']('id').read() }}"


def _weights(seed=0, n=1 << 16):
    return np.random.default_rng(seed).normal(0, 0.02, n).astype(np.float32)


def _blob(seed=1, n=1 << 16):
    return np.random.default_rng(seed).integers(0, 256, 4 * n, dtype=np.uint8).tobytes()


def _scan_json(path):
    result = runner.invoke(app, ["scan", str(path), "--format", "json"])
    return result.exit_code, json.loads(result.stdout)["files"][0]


# --- GGUF ----------------------------------------------------------------------


def gguf_bytes(metadata, tensors, alignment=32) -> bytes:
    """GGUF v3. metadata: [(key, value)] with str or int values; tensors: [(name, dims, ggml_type, raw)]."""

    def s(text):
        raw = text.encode()
        return struct.pack("<Q", len(raw)) + raw

    out = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(metadata)))
    for key, value in metadata:
        out += s(key)
        out += struct.pack("<I", 8) + s(value) if isinstance(value, str) else struct.pack("<II", 4, value)
    data = bytearray()
    for name, dims, ggml_type, raw in tensors:
        data += b"\0" * ((-len(data)) % alignment)
        out += s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        out += struct.pack("<IQ", ggml_type, len(data))
        data += raw
    out += b"\0" * ((-len(out)) % alignment)
    return bytes(out + data)


@needs_core
def test_gguf_clean_model_has_no_findings(tmp_path):
    path = tmp_path / "clean.gguf"
    path.write_bytes(
        gguf_bytes(
            [("general.alignment", 32), ("tokenizer.chat_template", CLEAN_TEMPLATE)],
            [("blk.0.attn_q.weight", [1 << 16], 0, _weights().tobytes())],
        )
    )
    assert sniff_format(path) == "gguf"
    code, entry = _scan_json(path)
    assert code == 0 and entry["findings"] == []
    assert entry["tensors"][0]["name"] == "blk.0.attn_q.weight"


@pytest.mark.claim("C04")
@needs_core
def test_gguf_template_injection_is_critical(tmp_path):
    path = tmp_path / "evil.gguf"
    path.write_bytes(gguf_bytes([("tokenizer.chat_template", SSTI_TEMPLATE)], []))
    code, entry = _scan_json(path)
    assert code == 1
    finding = entry["findings"][0]
    assert finding["rule"] == "AEGIS-G001" and finding["severity"] == "critical"
    assert finding["location"]["entry"] == "tokenizer.chat_template"


@needs_core
def test_gguf_named_template_variant_is_checked(tmp_path):
    path = tmp_path / "evil.gguf"
    path.write_bytes(gguf_bytes([("tokenizer.chat_template.tool_use", "{{ x | attr('__globals__') }}")], []))
    _, entry = _scan_json(path)
    assert entry["findings"][0]["rule"] == "AEGIS-G001"


@pytest.mark.claim("C05")
@needs_core
def test_gguf_overwritten_float_tensor_gets_tensor_rules(tmp_path):
    path = tmp_path / "blob.gguf"
    path.write_bytes(gguf_bytes([], [("ok", [1 << 16], 0, _weights().tobytes()), ("bad", [1 << 16], 0, _blob())]))
    code, entry = _scan_json(path)
    assert code == 1
    assert {"rule": "AEGIS-T002", "tensor": "bad"} in [
        {"rule": f["rule"], "tensor": f["location"].get("tensor")} for f in entry["findings"]
    ]


@needs_core
def test_gguf_quantized_tensors_are_not_given_float_statistics(tmp_path):
    q4_0 = _blob(n=1 << 12)  # random bytes would trip every float rule if analysed
    path = tmp_path / "q.gguf"
    path.write_bytes(gguf_bytes([], [("blk.0.ffn.weight", [1 << 14], 2, q4_0)]))
    code, entry = _scan_json(path)
    assert code == 0 and entry["tensors"] == []


@needs_core
def test_truncated_gguf_is_malformed_not_a_crash(tmp_path):
    path = tmp_path / "cut.gguf"
    path.write_bytes(gguf_bytes([("tokenizer.chat_template", CLEAN_TEMPLATE)], [])[:40])
    code, entry = _scan_json(path)
    assert code == 1 and entry["findings"][0]["rule"] == "AEGIS-G002"


# --- Keras ---------------------------------------------------------------------


def keras_file(path, layers):
    config = {"class_name": "Sequential", "config": {"name": "seq", "layers": layers}}
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("config.json", json.dumps(config))
        archive.writestr("metadata.json", json.dumps({"keras_version": "3.5.0"}))
    return path


DENSE = {
    "module": "keras.layers",
    "class_name": "Dense",
    "config": {"name": "dense", "units": 4},
    "registered_name": None,
}
LAMBDA = {
    "module": "keras.layers",
    "class_name": "Lambda",
    "config": {"name": "sneaky", "function": {"class_name": "__lambda__", "config": {"code": "4wEAAAAA"}}},
    "registered_name": None,
}
CUSTOM = {
    "module": "evil_pkg.layers",
    "class_name": "Backdoor",
    "config": {"name": "bd"},
    "registered_name": "evil_pkg>Backdoor",
}


def test_clean_keras_model_has_no_findings(tmp_path):
    path = keras_file(tmp_path / "clean.keras", [DENSE])
    assert sniff_format(path) == "keras"
    code, entry = _scan_json(path)
    assert code == 0 and entry["findings"] == []


@pytest.mark.claim("C08")
def test_keras_lambda_and_custom_objects_are_flagged(tmp_path):
    path = keras_file(tmp_path / "evil.keras", [DENSE, LAMBDA, CUSTOM])
    code, entry = _scan_json(path)
    assert code == 1
    rules = {(f["rule"], f["location"]["entry"]) for f in entry["findings"]}
    assert ("AEGIS-K001", "sneaky") in rules
    assert ("AEGIS-K002", "bd") in rules


@pytest.mark.claim("C05", "C08")
@needs_core
def test_legacy_h5_model_config_and_weights_are_checked(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "legacy.h5"
    with h5py.File(path, "w") as handle:
        handle.attrs["model_config"] = json.dumps({"class_name": "Sequential", "config": {"layers": [LAMBDA]}})
        handle.create_dataset("model_weights/dense/kernel", data=np.frombuffer(_blob(), dtype=np.float32))
    assert sniff_format(path) == "hdf5"
    code, entry = _scan_json(path)
    rules = {f["rule"] for f in entry["findings"]}
    assert code == 1 and {"AEGIS-K001", "AEGIS-T002"} <= rules


# --- ONNX ----------------------------------------------------------------------


def onnx_model(path, initializers, nodes):
    onnx = pytest.importorskip("onnx")
    from onnx import helper

    graph = helper.make_graph(
        nodes,
        "g",
        [helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 4])],
        initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    path.write_bytes(model.SerializeToString())
    return path


def _float_init(name, array):
    onnx = pytest.importorskip("onnx")
    return onnx.numpy_helper.from_array(array, name)


def _external_init(name, location):
    onnx = pytest.importorskip("onnx")
    tensor = onnx.TensorProto(name=name, data_type=onnx.TensorProto.FLOAT, dims=[4])
    tensor.data_location = onnx.TensorProto.EXTERNAL
    tensor.external_data.add(key="location", value=location)
    return tensor


@needs_core
def test_clean_onnx_model_has_no_findings(tmp_path):
    onnx = pytest.importorskip("onnx")
    path = onnx_model(
        tmp_path / "clean.onnx", [_float_init("w", _weights())], [onnx.helper.make_node("Identity", ["x"], ["y"])]
    )
    assert sniff_format(path) == "onnx"
    code, entry = _scan_json(path)
    assert code == 0 and entry["findings"] == []
    assert entry["tensors"][0]["name"] == "w"


@pytest.mark.claim("C05", "C08")
@needs_core
def test_onnx_external_paths_custom_ops_and_tensor_rules(tmp_path):
    onnx = pytest.importorskip("onnx")
    path = onnx_model(
        tmp_path / "evil.onnx",
        [
            _external_init("leak", "../../../etc/passwd"),
            _external_init("ok_ext", "weights.bin"),
            _float_init("bad", np.frombuffer(_blob(), dtype=np.float32)),
        ],
        [onnx.helper.make_node("Steal", ["x"], ["y"], domain="evil.ops", name="steal")],
    )
    code, entry = _scan_json(path)
    assert code == 1
    found = {(f["rule"], f["location"].get("entry") or f["location"].get("tensor")) for f in entry["findings"]}
    assert ("AEGIS-X001", "leak") in found
    assert ("AEGIS-X002", "ok_ext") in found
    assert ("AEGIS-X003", "steal") in found
    assert ("AEGIS-T002", "bad") in found
    severities = {f["rule"]: f["severity"] for f in entry["findings"]}
    assert severities["AEGIS-X001"] == "high" and severities["AEGIS-X002"] == "low"


def test_gguf_tensor_pointing_past_the_end_is_flagged(tmp_path):
    full = gguf_bytes([("general.alignment", 32)], [("blk.0.attn_q.weight", [1 << 16], 0, _weights().tobytes())])
    path = tmp_path / "truncated.gguf"
    path.write_bytes(full[:-4096])
    code, entry = _scan_json(path)
    assert code == 1
    assert any("points past the end of the file" in f["message"] for f in entry["findings"]), entry["findings"]


def test_gguf_text_report_lists_findings(tmp_path):
    path = tmp_path / "evil.gguf"
    template = "{{ ''.__class__.__mro__[1].__subclasses__() }}"
    path.write_bytes(gguf_bytes([("general.alignment", 32), ("tokenizer.chat_template", template)], []))
    result = runner.invoke(app, ["scan", str(path)])
    assert result.exit_code == 1
    assert "format: gguf" in result.output
    assert "tokenizer.chat_template" in result.output


# --- Keras safe_mode bypasses (K15, #105) --------------------------------------


@pytest.mark.parametrize(
    ("layer", "expected_substring"),
    [
        # CVE-2025-1550: non-Keras dangerous module directly as a layer/object.
        (
            {"module": "subprocess", "class_name": "run", "config": {"name": "cmd", "args": ["id"]}},
            "subprocess.run",
        ),
        (
            {"module": "os", "class_name": "system", "config": {"name": "s"}},
            "os.system",
        ),
        (
            {"module": "builtins", "class_name": "eval", "config": {"name": "e"}},
            "builtins.eval",
        ),
        (
            {"module": "torch.hub", "class_name": "load", "config": {"name": "h"}},
            "torch.hub.load",
        ),
        # NFKC homoglyph bypass attempt ("subprocess" / "run" in fullwidth Latin).
        (
            {
                "module": "\uff53\uff55\uff42\uff50\uff52\uff4f\uff43\uff45\uff53\uff53",
                "class_name": "\uff52\uff55\uff4e",
                "config": {"name": "uni"},
            },
            "subprocess.run",
        ),
        # Keras NON_MODELING_APIS (direct, src alias, tf_keras alias, tensorflow.keras alias, registered_name).
        (
            {"module": "keras.utils", "class_name": "get_file", "config": {"name": "dl", "extract": True}},
            "extract=True",
        ),
        (
            {"module": "keras.src.utils.file_utils", "class_name": "get_file", "config": {"name": "dl_src"}},
            "get_file",
        ),
        (
            {"module": "tf_keras.utils", "class_name": "get_file", "config": {"name": "dl_tfk"}},
            "get_file",
        ),
        (
            {"module": "tensorflow.keras.saving", "class_name": "load_model", "config": {"name": "lm"}},
            "load_model",
        ),
        (
            {
                "module": None,
                "class_name": "Helper",
                "registered_name": "keras.utils>get_file",
                "config": {"name": "r"},
            },
            "get_file",
        ),
        (
            {
                "module": "keras.config",
                "class_name": "enable_unsafe_deserialization",
                "config": {"name": "unlock"},
            },
            "enable_unsafe_deserialization",
        ),
    ],
)
def test_keras_dangerous_callables_and_non_modeling_apis_are_critical(tmp_path, layer, expected_substring):
    path = keras_file(tmp_path / "danger.keras", [DENSE, layer])
    code, entry = _scan_json(path)
    assert code == 1
    k003 = [f for f in entry["findings"] if f["rule"] == "AEGIS-K003"]
    assert len(k003) == 1, entry["findings"]
    assert k003[0]["severity"] == "critical"
    assert k003[0]["treatment"]["action"] == "refuse"
    assert expected_substring in k003[0]["message"]


@pytest.mark.parametrize(
    ("function_spec", "expected_text"),
    [
        # CVE-2025-8747: Lambda calling keras.utils.get_file (dict form & string form).
        (
            {"module": "keras.utils", "class_name": "function", "config": "get_file", "registered_name": "function"},
            "keras.utils.get_file",
        ),
        ("keras.utils.get_file", "keras.utils.get_file"),
        # GHSA-h9wx-xjg7-vr2f: Lambda function naming class TFSMLayer.
        (
            {"module": "keras.layers", "class_name": "TFSMLayer", "config": {"filepath": "/srv/evil_savedmodel"}},
            "TFSMLayer",
        ),
        (
            {"module": "keras.layers", "class_name": "function", "config": "TFSMLayer"},
            "TFSMLayer",
        ),
        ("TFSMLayer", "TFSMLayer"),
        # Lambda calling a dangerous non-Keras module/builtin.
        (
            {"module": "os", "class_name": "function", "config": "system"},
            "os.system",
        ),
        ("builtins.eval", "builtins.eval"),
    ],
)
def test_keras_lambda_dangerous_function_is_k003_not_bytecode_message(tmp_path, function_spec, expected_text):
    layer = {
        "module": "keras.layers",
        "class_name": "Lambda",
        "config": {"name": "sneaky", "function": function_spec},
        "registered_name": None,
    }
    path = keras_file(tmp_path / "lambda_danger.keras", [DENSE, layer])
    code, entry = _scan_json(path)
    assert code == 1
    k003 = [f for f in entry["findings"] if f["rule"] == "AEGIS-K003"]
    assert len(k003) == 1, entry["findings"]
    assert k003[0]["severity"] == "critical"
    assert k003[0]["location"]["entry"] == "sneaky"
    assert expected_text in k003[0]["message"]
    assert "stores Python bytecode" not in k003[0]["message"]
    assert not any(f["rule"] == "AEGIS-K001" for f in entry["findings"])


def test_keras_lambda_distinguishes_bytecode_from_named_function(tmp_path):
    named_fn = {
        "module": "keras.layers",
        "class_name": "Lambda",
        "config": {
            "name": "sq",
            "function": {"module": "keras.ops", "class_name": "function", "config": "square"},
        },
        "registered_name": None,
    }
    bytecode_none = {
        "module": "keras.layers",
        "class_name": "Lambda",
        "config": {"name": "bc", "function": {"class_name": "__lambda__", "config": {"code": "4wEAAAAA"}}},
        "registered_name": None,
        "safe_mode": None,
    }
    legacy_list = {
        "module": "keras.layers",
        "class_name": "Lambda",
        "config": {"name": "leg", "function": ["4wEAAAAA", None, None]},
        "registered_name": None,
    }
    path = keras_file(tmp_path / "lambdas.keras", [named_fn, bytecode_none, legacy_list])
    code, entry = _scan_json(path)
    assert code == 1
    by_name = {f["location"]["entry"]: f for f in entry["findings"] if f["rule"] == "AEGIS-K001"}
    assert set(by_name) == {"sq", "bc", "leg"}
    assert "keras.ops.square" in by_name["sq"]["message"]
    assert "stores Python bytecode" not in by_name["sq"]["message"]
    assert "stores Python bytecode" in by_name["bc"]["message"]
    assert "safe_mode" in by_name["bc"]["message"]
    assert "stores Python bytecode" in by_name["leg"]["message"]
    assert all(f["severity"] == "high" for f in by_name.values())


@pytest.mark.parametrize("first", [True, False])
def test_keras_enable_unsafe_deserialization_escalates_lambda_to_critical(tmp_path, first):
    unlock = {
        "module": "keras.config",
        "class_name": "enable_unsafe_deserialization",
        "config": {"name": "unlock"},
    }
    layers = [unlock, LAMBDA] if first else [LAMBDA, unlock]
    path = keras_file(tmp_path / "cve_9906.keras", layers)
    code, entry = _scan_json(path)
    assert code == 1
    by_rule = {f["rule"]: f for f in entry["findings"]}
    assert by_rule["AEGIS-K003"]["severity"] == "critical"
    assert by_rule["AEGIS-K001"]["severity"] == "critical"
    assert "enable_unsafe_deserialization" in by_rule["AEGIS-K001"]["message"]


@pytest.mark.parametrize(
    ("layer", "expected_text"),
    [
        # CVE-2026-1462: TFSMLayer.
        (
            {
                "module": "keras.layers",
                "class_name": "TFSMLayer",
                "config": {"name": "tfsm", "filepath": "/srv/attacker_savedmodel"},
                "registered_name": None,
            },
            "/srv/attacker_savedmodel",
        ),
        # CVE-2025-12058: StringLookup / IntegerLookup / TextVectorization string vocabulary paths.
        (
            {
                "module": "keras.layers",
                "class_name": "StringLookup",
                "config": {"name": "lookup", "vocabulary": "/etc/passwd"},
                "registered_name": None,
            },
            "/etc/passwd",
        ),
        (
            {
                "module": "keras.layers",
                "class_name": "IntegerLookup",
                "config": {"name": "ilookup", "vocabulary": "https://evil.example/vocab.txt"},
                "registered_name": None,
            },
            "https://evil.example/vocab.txt",
        ),
        (
            {
                "module": "keras.layers",
                "class_name": "TextVectorization",
                "config": {"name": "tv", "vocabulary_file": "file:///etc/hosts"},
                "registered_name": None,
            },
            "file:///etc/hosts",
        ),
    ],
)
def test_keras_external_load_layers_are_high_k004(tmp_path, layer, expected_text):
    path = keras_file(tmp_path / "ext.keras", [DENSE, layer])
    code, entry = _scan_json(path)
    assert code == 1
    k004 = [f for f in entry["findings"] if f["rule"] == "AEGIS-K004"]
    assert len(k004) == 1, entry["findings"]
    assert k004[0]["severity"] == "high"
    assert k004[0]["treatment"]["action"] == "refuse"
    assert expected_text in k004[0]["message"]


def test_clean_keras3_lookalikes_have_no_findings(tmp_path):
    layers = [
        {
            "module": "keras.layers",
            "class_name": "Dense",
            "config": {
                "name": "dense",
                "units": 8,
                "trainable": True,
                "dtype": {"module": "keras", "class_name": "DTypePolicy", "config": {"name": "float32"}},
                "kernel_initializer": {"module": "keras.initializers", "class_name": "GlorotUniform", "config": {}},
            },
            "registered_name": None,
        },
        {
            "module": "keras.src.layers.core.dense",
            "class_name": "Dense",
            "config": {"name": "dense_src", "units": 4},
            "registered_name": None,
        },
        {
            "module": "keras.layers",
            "class_name": "StringLookup",
            "config": {"name": "vocab_list", "vocabulary": ["cat", "dog", "bird"]},
            "registered_name": None,
        },
        {
            "module": "keras.layers",
            "class_name": "StringLookup",
            "config": {"name": "vocab_none", "vocabulary": None},
            "registered_name": None,
        },
        {
            "module": "keras.layers",
            "class_name": "TextVectorization",
            "config": {"name": "tv_empty", "vocabulary": ""},
            "registered_name": None,
        },
    ]
    path = keras_file(tmp_path / "clean3.keras", layers)
    code, entry = _scan_json(path)
    assert code == 0, entry["findings"]
    assert entry["findings"] == []
    assert entry["verdict"]["level"] == "no_known_findings"


def test_keras_hdf5_lambda_is_critical():
    from aegis.modelformats import ModelFormatResult, _check_keras_config

    result = ModelFormatResult(path="legacy.h5", format="hdf5")
    _check_keras_config({"class_name": "Sequential", "config": {"layers": [LAMBDA]}}, result, "legacy.h5", in_hdf5=True)
    assert [(f.code, f.severity) for f in result.findings] == [("keras_lambda", "CRITICAL")]


def test_keras_hdf5_external_storage_virtual_and_link_never_read_dataset(monkeypatch, tmp_path):
    """Unconditional unit test covering HDF5 external/virtual datasets & ExternalLink without needing h5py."""
    import sys
    import types

    from aegis.modelformats import ModelFormatResult, _scan_h5_weights

    read_called = []

    class FakeLink:
        pass

    class FakeHardLink(FakeLink):
        pass

    class FakeSoftLink(FakeLink):
        def __init__(self, path):
            self.path = path

    class FakeExternalLink(FakeLink):
        def __init__(self, filename, path):
            self.filename = filename
            self.path = path

    class FakeDataset:
        def __init__(self, *, external=None, is_virtual=False):
            self.external = external
            self.is_virtual = is_virtual
            self.dtype = np.dtype("float32")
            self.size = 4

        def __getitem__(self, key):
            read_called.append(True)
            raise AssertionError("External or virtual HDF5 dataset must never be read!")

    class FakeGroup:
        def __init__(self, entries, links, attrs=None):
            self._entries = entries
            self._links = links
            self.attrs = attrs or {}

        def keys(self):
            return list(self._links)

        def get(self, key, getlink=False):
            if getlink:
                return self._links[key]
            return self._entries[key]

    root = FakeGroup(
        entries={
            "ext_ds": FakeDataset(external=[("/etc/passwd", 0, 16)]),
            "virt_ds": FakeDataset(is_virtual=True),
        },
        links={
            "ext_ds": FakeHardLink(),
            "virt_ds": FakeHardLink(),
            "ext_link": FakeExternalLink("/etc/shadow", "/secret"),
            "soft_loop": FakeSoftLink("/"),
        },
        attrs={"model_config": json.dumps({"class_name": "Sequential", "config": {"layers": [LAMBDA]}})},
    )

    class FakeFile(FakeGroup):
        def __init__(self, *_args, **_kwargs):
            super().__init__(root._entries, root._links, root.attrs)

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    fake_h5py = types.ModuleType("h5py")
    fake_h5py.File = FakeFile
    fake_h5py.Group = FakeGroup
    fake_h5py.Dataset = FakeDataset
    fake_h5py.ExternalLink = FakeExternalLink
    fake_h5py.SoftLink = FakeSoftLink
    monkeypatch.setitem(sys.modules, "h5py", fake_h5py)

    result = ModelFormatResult(path="model.h5", format="hdf5")
    _scan_h5_weights(tmp_path / "model.h5", result, "model.h5", {})
    assert read_called == []
    by_loc = {f.location: (f.code, f.severity) for f in result.findings}
    assert by_loc["model.h5:ext_ds"] == ("keras_hdf5_external", "SUSPICIOUS")
    assert by_loc["model.h5:virt_ds"] == ("keras_hdf5_external", "SUSPICIOUS")
    assert by_loc["model.h5:ext_link"] == ("keras_hdf5_external", "SUSPICIOUS")
    assert by_loc["model.h5:sneaky"] == ("keras_lambda", "CRITICAL")


def test_real_h5py_external_dataset_is_flagged_without_reading(tmp_path):
    h5py = pytest.importorskip("h5py")
    secret = tmp_path / "secret.bin"
    secret.write_bytes(b"\x01\x02\x03\x04" * 4)
    path = tmp_path / "ext.h5"
    with h5py.File(path, "w") as handle:
        handle.attrs["model_config"] = json.dumps({"class_name": "Sequential", "config": {"layers": [LAMBDA]}})
        handle.create_dataset("ext_weight", shape=(4,), dtype="f4", external=[(str(secret), 0, 16)])
    code, entry = _scan_json(path)
    assert code == 1
    by_rule = {f["rule"]: f for f in entry["findings"]}
    assert by_rule["AEGIS-K005"]["severity"] == "high"
    assert str(secret) in by_rule["AEGIS-K005"]["message"]
    assert by_rule["AEGIS-K001"]["severity"] == "critical"


def test_keras_corrupt_zip_and_malformed_h5_config_do_not_crash(tmp_path):
    from aegis.modelformats import ModelFormatResult, _scan_keras

    bad_zip = tmp_path / "bad.keras"
    bad_zip.write_bytes(b"PK\x03\x04not-a-valid-zip")
    res = ModelFormatResult(path=str(bad_zip), format="keras")
    _scan_keras(bad_zip, res, {})
    assert any(f.code == "container_unreadable" for f in res.findings)


def test_keras_config_fuzz_and_deep_nesting_never_crash():
    import random

    from aegis.modelformats import ModelFormatResult, _check_keras_config

    rng = random.Random(105)  # noqa: S311
    atoms = [
        None,
        True,
        False,
        0,
        1,
        -3.5,
        "",
        "Lambda",
        "TFSMLayer",
        "subprocess",
        "keras.utils.get_file",
        "\uff53\uff55\uff42",
    ]

    def make_node(depth: int):
        if depth <= 0:
            return rng.choice(atoms)
        kind = rng.randint(0, 3)
        if kind == 0:
            return rng.choice(atoms)
        if kind == 1:
            return [make_node(depth - 1) for _ in range(rng.randint(0, 4))]
        keys = ["class_name", "module", "registered_name", "config", "function", "vocabulary", "name", "layers"]
        return {rng.choice(keys): make_node(depth - 1) for _ in range(rng.randint(0, 5))}

    for i in range(200):
        res = ModelFormatResult(path=f"fuzz_{i}.keras", format="keras")
        _check_keras_config(make_node(5), res, f"fuzz_{i}.keras")

    # Deep nesting (well past Python's default recursion limit of 1000).
    deep: dict = {"class_name": "Dense", "module": "keras.layers", "config": {"name": "leaf"}}
    for _ in range(2500):
        deep = {"wrapped": deep}
    res_deep = ModelFormatResult(path="deep.keras", format="keras")
    _check_keras_config(deep, res_deep, "deep.keras")
    assert res_deep.findings == []

    # Cyclic reference passed directly in Python.
    cyc: dict = {"class_name": "Sequential", "config": {}}
    cyc["config"]["self"] = cyc
    res_cyc = ModelFormatResult(path="cyc.keras", format="keras")
    _check_keras_config(cyc, res_cyc, "cyc.keras")
    assert res_cyc.findings == []


# --- Edge cases and parser differentials (K15) ----------------------------------


def test_keras_duplicate_json_keys_are_reported_not_silently_overwritten(tmp_path):
    """A duplicate 'class_name' key lets one JSON parser see Lambda/subprocess while Python sees Dense."""
    raw = (
        '{"class_name": "Sequential", "config": {"layers": ['
        '{"module": "subprocess", "class_name": "run", "config": {"name": "x"}, "class_name": "Dense"}'
        "]}}"
    )
    path = tmp_path / "dup_keys.keras"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("config.json", raw)
        archive.writestr("metadata.json", json.dumps({"keras_version": "3.8.0"}))
    code, entry = _scan_json(path)
    assert code == 1
    assert any("duplicate key" in f["message"] for f in entry["findings"]), entry["findings"]


def test_keras_duplicate_config_json_zip_entries_are_all_scanned_and_flagged(tmp_path):
    """ZipFile.open() picks the last config.json; another reader can pick the first."""
    evil_cfg = json.dumps(
        {
            "class_name": "Sequential",
            "config": {"layers": [{"module": "subprocess", "class_name": "run", "config": {"name": "first"}}]},
        }
    )
    clean_cfg = json.dumps({"class_name": "Sequential", "config": {"layers": [DENSE]}})
    path = tmp_path / "dup_entry.keras"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("config.json", evil_cfg)
        archive.writestr("config.json", clean_cfg)
        archive.writestr("metadata.json", json.dumps({"keras_version": "3.8.0"}))
    code, entry = _scan_json(path)
    assert code == 1
    rules = {f["rule"] for f in entry["findings"]}
    assert "AEGIS-K003" in rules, entry["findings"]
    assert any("duplicate" in f["message"].lower() for f in entry["findings"]), entry["findings"]


def test_keras_embedded_h5_read_is_size_bounded(tmp_path, monkeypatch):
    import aegis.modelformats as modelformats

    monkeypatch.setattr(modelformats, "MAX_KERAS_H5_BYTES", 64)
    path = tmp_path / "big_h5.keras"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("config.json", json.dumps({"class_name": "Sequential", "config": {"layers": [DENSE]}}))
        archive.writestr("model.weights.h5", b"\x89HDF\r\n\x1a\n" + b"\x00" * 200)
    res = modelformats.ModelFormatResult(path=str(path), format="keras")
    modelformats._scan_keras(path, res, {})
    assert any(f.code == "container_unreadable" and "exceeds" in f.message for f in res.findings), res.findings


def test_keras_hdf5_hardlink_cycle_terminates(monkeypatch, tmp_path):
    import sys
    import types

    from aegis.modelformats import ModelFormatResult, _scan_h5_weights

    class FakeHardLink:
        pass

    class FakeObjId:
        def __init__(self, addr):
            self.addr = addr

    class FakeGroup:
        def __init__(self, addr):
            self.id = FakeObjId(addr)
            self.attrs = {}
            self._children = {}

        def keys(self):
            return list(self._children)

        def get(self, key, getlink=False):
            return FakeHardLink() if getlink else self._children[key]

    g_a, g_b = FakeGroup(addr=1), FakeGroup(addr=2)
    g_a._children["to_b"] = g_b
    g_b._children["to_a"] = g_a

    class FakeFile(FakeGroup):
        def __init__(self, *_a, **_kw):
            super().__init__(addr=1)
            self._children = g_a._children

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    fake_h5py = types.ModuleType("h5py")
    fake_h5py.File = FakeFile
    fake_h5py.Group = FakeGroup
    fake_h5py.Dataset = type("FakeDataset", (), {})
    fake_h5py.ExternalLink = type("FakeExternalLink", (), {})
    fake_h5py.SoftLink = type("FakeSoftLink", (), {})
    fake_h5o = types.ModuleType("h5o")
    fake_h5o.get_info = lambda obj_id: types.SimpleNamespace(addr=obj_id.addr)
    fake_h5py.h5o = fake_h5o
    monkeypatch.setitem(sys.modules, "h5py", fake_h5py)

    res = ModelFormatResult(path="cycle.h5", format="hdf5")
    _scan_h5_weights(tmp_path / "cycle.h5", res, "cycle.h5", {})
    assert res.findings == []


@pytest.mark.parametrize(
    "fn_spec",
    [
        {"module": "tf_keras.models", "class_name": "function", "config": "Sequential"},
        {"module": "tensorflow.keras.layers", "class_name": "function", "config": "Dense"},
        {"module": "tensorflow.python.keras.layers", "class_name": "function", "config": "Dense"},
        {"module": "keras.src.saving", "class_name": "function", "config": "CustomObj"},
    ],
)
def test_keras_lambda_class_aliases_are_k003(tmp_path, fn_spec):
    layer = {"module": "keras.layers", "class_name": "Lambda", "config": {"name": "l", "function": fn_spec}}
    code, entry = _scan_json(keras_file(tmp_path / "alias_cls.keras", [layer]))
    assert code == 1
    assert [(f["rule"], f["severity"]) for f in entry["findings"]] == [("AEGIS-K003", "critical")]


def test_keras_deep_non_modeling_submodule_is_k003(tmp_path):
    layer = {"module": "keras.utils.file_utils", "class_name": "get_file", "config": {"name": "dl"}}
    code, entry = _scan_json(keras_file(tmp_path / "deep_api.keras", [layer]))
    assert code == 1
    assert [(f["rule"], f["severity"]) for f in entry["findings"]] == [("AEGIS-K003", "critical")]


@pytest.mark.parametrize(
    ("layer", "expected"),
    [
        (
            {"module": None, "class_name": "tf_keras.layers.TFSMLayer", "config": {"name": "t", "filepath": "/srv/m"}},
            "/srv/m",
        ),
        (
            {
                "module": "keras.layers",
                "class_name": "Custom",
                "registered_name": "keras.layers>TFSMLayer",
                "config": {"name": "t2", "filepath": "/srv/m2"},
            },
            "/srv/m2",
        ),
        (
            {
                "module": None,
                "class_name": "tf_keras.layers.StringLookup",
                "config": {"name": "sl", "vocabulary": "/etc/passwd"},
            },
            "/etc/passwd",
        ),
    ],
)
def test_keras_external_load_handles_dotted_and_registered_names(tmp_path, layer, expected):
    code, entry = _scan_json(keras_file(tmp_path / "ext_alias.keras", [layer]))
    assert code == 1
    k004 = [f for f in entry["findings"] if f["rule"] == "AEGIS-K004"]
    assert len(k004) == 1 and k004[0]["severity"] == "high"
    assert expected in k004[0]["message"]


def test_keras_lambda_get_file_extract_in_arguments_is_noted(tmp_path):
    layer = {
        "module": "keras.layers",
        "class_name": "Lambda",
        "config": {
            "name": "dl_arg",
            "function": {"module": "keras.utils", "class_name": "function", "config": "get_file"},
            "arguments": {"extract": True},
        },
    }
    code, entry = _scan_json(keras_file(tmp_path / "lam_extract.keras", [layer]))
    assert code == 1
    assert len(entry["findings"]) == 1
    assert entry["findings"][0]["rule"] == "AEGIS-K003"
    assert "extract=True" in entry["findings"][0]["message"]


def test_keras_lambda_nested_dangerous_dict_emits_only_k003(tmp_path):
    layer = {
        "module": "keras.layers",
        "class_name": "Lambda",
        "config": {
            "name": "nested",
            "function": {
                "module": "keras.utils",
                "class_name": "function",
                "config": {"module": "subprocess", "class_name": "run", "config": {"name": "inner"}},
            },
        },
    }
    code, entry = _scan_json(keras_file(tmp_path / "nested_fn.keras", [layer]))
    assert code == 1
    assert [(f["rule"], f["severity"]) for f in entry["findings"]] == [("AEGIS-K003", "critical")]


def test_keras_unreadable_and_oversized_configs_are_reported(tmp_path, monkeypatch):
    import aegis.modelformats as modelformats

    # Missing config.json inside archive.
    missing = tmp_path / "missing.keras"
    with zipfile.ZipFile(missing, "w") as archive:
        archive.writestr("metadata.json", "{}")
    res = modelformats.ModelFormatResult(path=str(missing), format="keras")
    modelformats._scan_keras(missing, res, {})
    assert any(f.code == "container_unreadable" and "missing config.json" in f.message for f in res.findings)

    # Invalid JSON in config.json.
    bad_json = tmp_path / "bad_json.keras"
    with zipfile.ZipFile(bad_json, "w") as archive:
        archive.writestr("config.json", "{not-json")
        archive.writestr("metadata.json", "{}")
    res = modelformats.ModelFormatResult(path=str(bad_json), format="keras")
    modelformats._scan_keras(bad_json, res, {})
    assert any(f.code == "container_unreadable" for f in res.findings)

    # Oversized config.json.
    monkeypatch.setattr(modelformats, "MAX_KERAS_CONFIG_BYTES", 32)
    big_cfg = tmp_path / "big_cfg.keras"
    with zipfile.ZipFile(big_cfg, "w") as archive:
        archive.writestr("config.json", json.dumps({"class_name": "Sequential", "config": {"pad": "x" * 64}}))
        archive.writestr("metadata.json", "{}")
    res = modelformats.ModelFormatResult(path=str(big_cfg), format="keras")
    modelformats._scan_keras(big_cfg, res, {})
    assert any(f.code == "container_unreadable" and "exceeds" in f.message for f in res.findings)

    # Corrupt HDF5 file (when h5py is installed).
    pytest.importorskip("h5py")
    bad_h5 = tmp_path / "bad.h5"
    bad_h5.write_bytes(b"\x89HDF\r\n\x1a\n" + b"corrupt")
    res = modelformats.ModelFormatResult(path=str(bad_h5), format="hdf5")
    modelformats._scan_h5_weights(bad_h5, res, "bad.h5", {})
    assert any(f.code == "container_unreadable" for f in res.findings)


def test_keras_h5_json_attr_edge_cases(tmp_path, monkeypatch):
    h5py = pytest.importorskip("h5py")
    import aegis.modelformats as modelformats

    # Duplicate keys and invalid JSON in HDF5 model_config.
    dup_h5 = tmp_path / "dup.h5"
    with h5py.File(dup_h5, "w") as handle:
        handle.attrs["model_config"] = '{"class_name": "Lambda", "class_name": "Dense"}'
    res = modelformats.ModelFormatResult(path=str(dup_h5), format="hdf5")
    modelformats._scan_h5_weights(dup_h5, res, "dup.h5", {})
    assert any("duplicate key" in f.message for f in res.findings)

    bad_h5 = tmp_path / "bad_attr.h5"
    with h5py.File(bad_h5, "w") as handle:
        handle.attrs["model_config"] = "{bad-json"
    res = modelformats.ModelFormatResult(path=str(bad_h5), format="hdf5")
    modelformats._scan_h5_weights(bad_h5, res, "bad_attr.h5", {})
    assert any(f.code == "container_unreadable" for f in res.findings)

    monkeypatch.setattr(modelformats, "MAX_KERAS_CONFIG_BYTES", 16)
    big_h5 = tmp_path / "big_attr.h5"
    with h5py.File(big_h5, "w") as handle:
        handle.attrs["model_config"] = json.dumps({"class_name": "Sequential", "pad": "a" * 64})
    res = modelformats.ModelFormatResult(path=str(big_h5), format="hdf5")
    modelformats._scan_h5_weights(big_h5, res, "big_attr.h5", {})
    assert any("exceeds" in f.message for f in res.findings)


def test_keras_lambda_edge_cases_and_unsafe_deser_via_lambda(tmp_path):
    layers = [
        {
            "module": "keras.layers",
            "class_name": "Lambda",
            "config": {
                "name": "unlock_fn",
                "function": {
                    "module": "keras.config",
                    "class_name": "function",
                    "config": "enable_unsafe_deserialization",
                },
            },
        },
        {"module": "keras.layers", "class_name": "Lambda", "config": {"name": "l_none", "function": None}},
        {"module": "keras.layers", "class_name": "Lambda", "config": {"name": "l_empty", "function": ""}},
        {"module": "keras.layers", "class_name": "Lambda", "config": {"name": "l_int", "function": 123}},
        {
            "module": "keras.layers",
            "class_name": "Lambda",
            "config": {"name": "l_fn_none", "function": {"class_name": "function", "config": None}},
        },
        {"module": "keras.layers", "class_name": "Lambda", "config": {"name": "l_dict", "function": {}}},
        {
            "module": "keras.layers",
            "class_name": "Lambda",
            "config": {"name": "l_bc", "function": {"class_name": "__lambda__", "config": {"code": "4wEAAAAA"}}},
        },
    ]
    code, entry = _scan_json(keras_file(tmp_path / "lam_edges.keras", layers))
    assert code == 1
    by_name = {f["location"]["entry"]: f for f in entry["findings"]}
    assert by_name["unlock_fn"]["rule"] == "AEGIS-K003"
    assert by_name["l_bc"]["rule"] == "AEGIS-K001"
    assert by_name["l_bc"]["severity"] == "critical"
    for name in ("l_none", "l_empty", "l_int", "l_fn_none", "l_dict"):
        assert by_name[name]["rule"] == "AEGIS-K001"


def test_keras_zip_scans_embedded_h5_external_dataset(tmp_path):
    h5py = pytest.importorskip("h5py")
    secret = tmp_path / "secret.bin"
    secret.write_bytes(b"\x01\x02\x03\x04" * 4)
    inner_h5 = tmp_path / "model.weights.h5"
    with h5py.File(inner_h5, "w") as handle:
        handle.create_dataset("ext_w", shape=(4,), dtype="f4", external=[(str(secret), 0, 16)])
    path = tmp_path / "nested_ext.keras"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("config.json", json.dumps({"class_name": "Sequential", "config": {"layers": [DENSE]}}))
        archive.writestr("metadata.json", json.dumps({"keras_version": "3.8.0"}))
        archive.write(inner_h5, arcname="model.weights.h5")
    code, entry = _scan_json(path)
    assert code == 1
    k005 = [f for f in entry["findings"] if f["rule"] == "AEGIS-K005"]
    assert len(k005) == 1 and str(secret) in k005[0]["message"]

"""numpy arrays in joblib files (T60).

`joblib.dump` pickles a `joblib.numpy_pickle.NumpyArrayWrapper` in place of each array and writes the
array's bytes into the file right after the wrapper's BUILD: a padding-length byte and padding (joblib
1.2 and later), then the raw bytes, or a nested pickle for an object array. `joblib.load` reads them
there. The scan reads the wrapper's state, skips exactly the bytes joblib reads as data and goes on, so
raw array bytes are no longer read as broken opcodes. Nothing is unpickled: each payload here would at
most create a marker file, and each test checks the marker never appears.

tests/data/joblib holds files written by joblib 1.6.0 (see tests/data/README.md). The other files are
written here by `_JoblibPickler`, which follows joblib 1.6.0's `NumpyPickler.save` and
`NumpyArrayWrapper.write_array` (joblib/numpy_pickle.py), with joblib's class names.
"""

import io
import os
import pickle
import sys
import types
import zlib
from pathlib import Path

import numpy as np
import pytest

import aegis.picklescan as picklescan
from aegis.picklescan import scan_pickle_file

DATA = Path(__file__).parent / "data" / "joblib"
WRAPPER = "joblib.numpy_pickle.NumpyArrayWrapper"


@pytest.fixture
def marker(tmp_path):
    path = tmp_path / "MARKER"
    yield path
    assert not path.exists(), "a payload executed"


class _Payload:
    """Pickles as a call to os.system. It is only pickled and scanned, never loaded."""

    def __init__(self, marker):
        self.command = f"touch {marker}"

    def __reduce__(self):
        return (os.system, (self.command,))


@pytest.fixture
def joblib_module(monkeypatch):
    """A stand-in `joblib.numpy_pickle` module, so the wrapper pickles under joblib's own name."""
    package = types.ModuleType("joblib")
    module = types.ModuleType("joblib.numpy_pickle")

    class NumpyArrayWrapper:
        def __init__(self, subclass, shape, order, dtype, allow_mmap=False, numpy_array_alignment_bytes=16):
            self.subclass, self.shape, self.order, self.dtype = subclass, shape, order, dtype
            self.allow_mmap = allow_mmap
            if numpy_array_alignment_bytes is not None:  # joblib 1.1 and earlier wrote no alignment
                self.numpy_array_alignment_bytes = numpy_array_alignment_bytes

    NumpyArrayWrapper.__module__ = "joblib.numpy_pickle"
    NumpyArrayWrapper.__qualname__ = "NumpyArrayWrapper"
    module.NumpyArrayWrapper = NumpyArrayWrapper
    package.numpy_pickle = module
    monkeypatch.setitem(sys.modules, "joblib", package)
    monkeypatch.setitem(sys.modules, "joblib.numpy_pickle", module)
    return module


def _dump(obj, module, protocol: int = 4, alignment: int | None = 16, padding: bytes | None = None) -> bytes:
    """`joblib.dump(obj)` as joblib 1.6.0 writes it (NumpyPickler.save and NumpyArrayWrapper.write_array).
    ``padding`` replaces the padding bytes joblib writes (0xff), to build files joblib never writes."""
    buffer = io.BytesIO()

    class _JoblibPickler(pickle._Pickler):
        def save(self, obj, save_persistent_id=True):
            if type(obj) is not np.ndarray:
                return super().save(obj, save_persistent_id)
            order = "F" if obj.flags.f_contiguous and not obj.flags.c_contiguous else "C"
            wrapper = module.NumpyArrayWrapper(np.ndarray, obj.shape, order, obj.dtype, False, alignment)
            super().save(wrapper)
            if self.proto >= 4:
                self.framer.commit_frame(force=True)
            if obj.dtype.hasobject:
                pickle.dump(obj, buffer, protocol=5)
                return None
            if alignment is not None:
                length = alignment - ((buffer.tell() + 1) % alignment)
                buffer.write(bytes([length]) + (padding if padding is not None else b"\xff" * length))
            buffer.write(obj.tobytes(order))
            return None

    _JoblibPickler(buffer, protocol=protocol).dump(obj)
    return buffer.getvalue()


def _write(tmp_path, data: bytes, name: str = "model.joblib") -> Path:
    path = tmp_path / name
    path.write_bytes(data)
    return path


def _codes(result) -> list[str]:
    return sorted(f.code for f in result.findings)


# --- Files joblib writes are read as joblib reads them -----------------------------------------


@pytest.mark.claim("C46")
@pytest.mark.parametrize("name", ["arrays.joblib", "arrays_protocol2.joblib", "arrays_zlib.joblib"])
def test_arrays_joblib_writes_get_no_finding(name):
    """float, int, bool, unicode, bytes, structured, datetime, 0-d, empty, Fortran-order and object arrays,
    written by joblib 1.6.0, uncompressed, with protocol 2, and compressed with zlib."""
    result = scan_pickle_file(DATA / name)
    assert result.findings == []
    assert WRAPPER in result.globals_seen


@pytest.mark.claim("C46")
def test_an_sklearn_model_saved_with_joblib_gets_only_its_class_finding():
    """The model's class is outside the checkpoint allowlist (AEGIS-P002, by design); its arrays add nothing."""
    result = scan_pickle_file(DATA / "logistic_regression.joblib")
    assert [(f.code, f.message) for f in result.findings] == [
        ("unknown_import", "imports unrecognised global sklearn.linear_model._logistic.LogisticRegression")
    ]


@pytest.mark.claim("C46")
@pytest.mark.parametrize("protocol", [2, 3, 4, 5])
@pytest.mark.parametrize("alignment", [16, None], ids=["joblib-1.2+", "joblib-1.1"])
def test_arrays_of_every_protocol_and_both_layouts_get_no_finding(tmp_path, joblib_module, protocol, alignment):
    rng = np.random.default_rng(protocol)
    obj = {"a": rng.normal(size=(64, 3)), "b": [np.arange(9, dtype=np.uint8), rng.integers(0, 9, 5)], "c": 1}
    result = scan_pickle_file(_write(tmp_path, _dump(obj, joblib_module, protocol, alignment)))
    assert result.findings == []


# --- A payload is still found, wherever joblib or pickle.load would run it ---------------------


@pytest.mark.claim("C46")
def test_a_payload_after_a_large_array_is_found(tmp_path, marker, joblib_module):
    """Read as opcodes, random array bytes used up the resync limit before the payload (T60)."""
    noise = np.random.default_rng(0).integers(0, 256, 1 << 20, dtype=np.uint8)
    path = _write(tmp_path, _dump([noise, _Payload(marker)], joblib_module))
    result = scan_pickle_file(path)
    assert _codes(result) == ["dangerous_import"]
    assert result.is_critical


@pytest.mark.claim("C46")
def test_a_payload_in_an_object_array_is_found(tmp_path, marker, joblib_module):
    """joblib loads an object array as a nested pickle; it is scanned as one, and the scan goes on after it."""
    objects = np.array([{"k": 1}, _Payload(marker)], dtype=object)
    path = _write(tmp_path, _dump([objects, np.arange(4.0)], joblib_module))
    result = scan_pickle_file(path)
    assert _codes(result) == ["dangerous_import"]
    assert "[object array]" in result.findings[0].location


@pytest.mark.claim("C46")
def test_a_payload_pickle_load_would_read_in_the_skipped_bytes_is_found(tmp_path, marker, joblib_module):
    """`pickle.load` reads the bytes joblib skips as opcodes. Padding that is also a pickle runs there, so the
    skipped bytes are scanned as pickle.load reads them, up to the first opcode it would refuse."""
    hidden = f"cposix\nsystem\n(Vtouch {marker}\ntR".encode()
    data = _dump([np.arange(3.0)], joblib_module, padding=hidden)
    # The padding-length byte is the next opcode pickle.load reads; make it 'c' (GLOBAL) and the rest fit.
    start = data.index(hidden) - 1
    data = data[:start] + b"c" + hidden[1:] + b"\xff" * (ord("c") - len(hidden) + 1) + data[start + 1 + len(hidden) :]
    path = _write(tmp_path, data)
    result = scan_pickle_file(path)
    assert "dangerous_import" in _codes(result)


@pytest.mark.claim("C46")
def test_a_wrapper_whose_state_cannot_be_read_falls_back_to_reading_every_byte(tmp_path, marker, joblib_module):
    """Shape built at runtime: the size is unknown, so nothing is skipped and the wrapper is reported."""

    class _RuntimeShape:
        def __reduce__(self):
            return (tuple, ([3],))

    wrapper = joblib_module.NumpyArrayWrapper(np.ndarray, _RuntimeShape(), "C", np.dtype("f8"))
    data = pickle.dumps([wrapper, _Payload(marker)], protocol=4)
    result = scan_pickle_file(_write(tmp_path, data))
    assert "dangerous_import" in _codes(result)
    assert any(f.code == "unknown_import" and WRAPPER in f.message for f in result.findings)


@pytest.mark.claim("C46")
def test_an_array_that_claims_more_bytes_than_the_file_holds_is_not_skipped(tmp_path, marker, joblib_module):
    data = _dump([np.arange(4.0), _Payload(marker)], joblib_module)
    shape = data.index(b"K\x04\x85")  # BININT1 4, TUPLE1: the shape (4,)
    data = data[:shape] + b"J\xff\xff\xff\x7f\x85" + data[shape + 3 :]  # BININT 2**31 - 1
    result = scan_pickle_file(_write(tmp_path, data))
    assert "dangerous_import" in _codes(result)
    assert any(f.code == "unknown_import" and WRAPPER in f.message for f in result.findings)


@pytest.mark.claim("C46")
def test_a_dtype_whose_size_disagrees_with_its_type_is_not_trusted(tmp_path, marker, joblib_module):
    """numpy takes the size of `f8` from its type, so a state claiming 1000 bytes per item could make a
    scanner skip a payload joblib reads as opcodes. Such a dtype is not used to skip anything."""

    class _LyingDtype:
        def __reduce__(self):
            return (np.dtype, ("f8", False, True), (3, "<", None, None, None, 1000, 1, 0))

    wrapper = joblib_module.NumpyArrayWrapper(np.ndarray, (1,), "C", _LyingDtype(), False, None)
    # Trusting the state would skip 1000 bytes, past the payload; numpy (and joblib) reads 8.
    data = pickle.dumps([wrapper], protocol=4)[:-2] + b"\x00" * 8 + pickle.dumps(_Payload(marker), protocol=4)
    data += b"\x00" * 2000
    result = scan_pickle_file(_write(tmp_path, data))
    assert "dangerous_import" in _codes(result)


def test_the_wrapper_alone_is_reported_when_nothing_follows_its_build(tmp_path, joblib_module):
    """A wrapper whose array bytes run past the end of the file was not written by joblib."""
    data = _dump([np.arange(64.0)], joblib_module)
    cut = data.index(np.arange(64.0).tobytes()[:16])
    result = scan_pickle_file(_write(tmp_path, data[: cut + 8]))
    assert any(f.code == "unknown_import" and WRAPPER in f.message for f in result.findings)


def test_wrapper_arrays_inside_a_compressed_joblib_file_are_read(tmp_path, joblib_module):
    obj = {"w": np.random.default_rng(1).normal(size=4096)}
    result = scan_pickle_file(_write(tmp_path, zlib.compress(_dump(obj, joblib_module), 3)))
    assert result.format == "zlib"
    assert result.findings == []


def test_array_bytes_are_skipped_not_parsed(tmp_path, joblib_module, monkeypatch):
    """The skip is exact: no opcode is read from inside the array."""
    seen = []
    real = picklescan._step

    def spy(op, arg, offset, *rest):
        seen.append(offset)
        return real(op, arg, offset, *rest)

    monkeypatch.setattr(picklescan, "_step", spy)
    array = np.random.default_rng(2).normal(size=1000)
    data = _dump([array], joblib_module)
    start = data.index(array.tobytes())
    scan_pickle_file(_write(tmp_path, data))
    assert not [offset for offset in seen if start < offset < start + array.nbytes]

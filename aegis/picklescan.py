"""Static scanner for pickle-based and other non-safetensors model files.

Loading a pickle runs whatever globals it imports, which is how malicious PyTorch
checkpoints execute code. This scanner never executes or unpickles anything. It:

* routes by magic bytes, not by file extension: raw pickle (protocols 0-5),
  PyTorch zip (``data.pkl``), legacy PyTorch tar and legacy concatenated
  pickles, 7z, numpy ``.npy``/``.npz``, and pickles compressed with zlib, gzip,
  bz2, xz or lzma (joblib), which are decompressed with a budget and scanned.
  Unknown formats are a finding.
* simulates the pickle stack and memo statically, so a callable assembled from
  memoized strings (MEMOIZE/PUT then GET then STACK_GLOBAL) is resolved and
  checked against the allowlist.
* continues past malformed opcodes and reports every global it sees, because
  broken pickles have been used to stop scanners before the payload (nullifAI).
* reads zip entries from their local headers, so tampered flag bits or bad CRCs
  are reported instead of crashing the scan.
* scans pickles stored as data inside a pickle (a bytes value, or a string that
  holds one as text, base64 or hex), which code that loads the value would run.
"""

import ast
import base64
import binascii
import bz2
import codecs
import encodings.aliases
import io
import lzma
import math
import mmap
import pickletools
import re
import struct
import tarfile
import tokenize
import unicodedata
import zipfile
import zlib
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, cast

from aegis import bytecode

# Modules whose import alone means arbitrary code execution or system access.
DANGEROUS_MODULES = frozenset(
    {
        "os",
        "posix",
        "nt",
        "subprocess",
        "sys",
        "socket",
        "shutil",
        "pty",
        "runpy",
        "importlib",
        "ctypes",
        "multiprocessing",
        "pickle",
        "_pickle",
        "code",
        "codeop",
        "commands",
        "webbrowser",
        "tempfile",
        "http",
        "urllib",
        "requests",
        "asyncio",
    }
)
# Builtins that run code or reach into the interpreter.
DANGEROUS_BUILTINS = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "open",
        "breakpoint",
        "input",
    }
)
# Older pickle protocols name the builtins module `__builtin__`, so both spellings are treated alike.
BUILTIN_MODULES = frozenset({"builtins", "__builtin__"})
# Parts of torch and numpy that run code, load native code or code from elsewhere, or load another
# pickle without restriction. Checkpoints never import them (tests/test_pickle_allowlist.py).
DANGEROUS_MODULE_PREFIXES = (
    "torch.hub",
    "torch.utils.cpp_extension",
    "torch.jit",
    "torch._C",
    "torch.ops",
    "torch._ops",
    "torch.package",
    "torch.distributed",
    "torch.multiprocessing",
    "torch._dynamo",
    "torch._inductor",
    "torch.compiler",
    "numpy.testing",
    "numpy.f2py",
    "numpy.distutils",
    "numpy.ctypeslib",
)
DANGEROUS_GLOBALS = frozenset(
    {
        "torch.load", "torch.serialization.load", "numpy.load", "numpy.lib.npyio.load",
        # dill evaluates a string with these: _eval_repr(s) is eval(s); _getattr evals part of its repr argument.
        "dill._dill._eval_repr", "dill.dill._eval_repr", "dill._dill._getattr", "dill.dill._getattr",
    }
)  # fmt: skip
# Modules allowed whole: they hold containers and codecs only.
SAFE_MODULE_PREFIXES = ("collections", "_codecs", "copyreg")
# Under torch and numpy only the globals that torch.save and numpy files use are allowed; any
# other name is reported as unrecognised. (Allowing all of torch let torch.hub.load through.)
_TORCH_DTYPE = re.compile(
    r"^(b?float|u?int|complex|qu?int|bits)\d\w*$|^(float|double|half|short|int|long|bool|cfloat|cdouble|chalf)$"
)
_TORCH_NAMES = frozenset(
    {
        "Size",
        "device",
        "strided",
        "sparse_coo",
        "sparse_csr",
        "sparse_csc",
        "sparse_bsr",
        "sparse_bsc",
        "_mkldnn",
        "jagged",
        "per_tensor_affine",
        "per_channel_affine",
        "per_tensor_symmetric",
        "per_channel_symmetric",
        "per_channel_affine_float_qparams",
        "contiguous_format",
        "channels_last",
        "channels_last_3d",
        "preserve_format",
    }
)
_CHECKPOINT_GLOBALS = frozenset(
    {
        "torch.serialization._get_layout",
        "torch.storage.UntypedStorage",
        "torch.storage.TypedStorage",
        "torch.storage._load_from_bytes",
        "torch.nn.parameter.Parameter",
        "torch.nn.parameter.Buffer",
        "torch.nn.parameter.UninitializedParameter",
        "numpy.ndarray",
        "numpy.dtype",
        "numpy.core.multiarray._reconstruct",
        "numpy.core.multiarray.scalar",
        "numpy._core.multiarray._reconstruct",
        "numpy._core.multiarray.scalar",
        # Protocol 5 arrays: _frombuffer(buffer, dtype, shape, order) only views the buffer, and numpy
        # refuses an object dtype there, so it cannot unpickle anything.
        "numpy.core.numeric._frombuffer",
        "numpy._core.numeric._frombuffer",
    }
)


def _checkpoint_global(module: str, name: str) -> bool:
    """True for the torch and numpy globals that legitimate checkpoints import."""
    if f"{module}.{name}" in _CHECKPOINT_GLOBALS:
        return True
    if module == "torch._utils":
        return name.startswith("_rebuild_")  # tensor, parameter, sparse, quantized, nested ... rebuilders
    if module in ("torch", "torch.cuda") and name.endswith("Storage") and name[:1].isupper():
        return True  # legacy typed storages: torch.FloatStorage, torch.cuda.HalfStorage, ...
    if module == "torch":
        return name in _TORCH_NAMES or bool(_TORCH_DTYPE.match(name))
    if module.startswith("torch.nn.modules.") or module == "torch.nn.functional":
        return not name.startswith("_")  # full-module pickles: layer classes and activation functions
    if module == "numpy.dtypes":
        return name.endswith("DType")
    return module == "numpy.random._pickle" and name.endswith("_ctor")


MAX_KEPT_STREAMS = 64
MAX_KEPT_STREAM_BYTES = 64 << 20
# First pickle of a legacy (pre-zip) torch.save file is this magic number.
LEGACY_TORCH_MAGIC = 0x1950A86A20F9469CFC6C
# A legacy file holds five pickles (magic, protocol, sys_info, object, storage keys)
# followed by raw storage bytes, which must not be parsed as opcodes.
LEGACY_TORCH_PICKLES = 5
MAX_NESTING = 3
MAX_RESYNCS = 10_000
# Most bytes one archive entry may inflate to. A deflated zip entry can expand about 1000:1, so
# without a limit a small file could exhaust memory (a decompression bomb).
MAX_UNPACKED_BYTES = 2 << 30
MAX_7Z_UNPACKED_BYTES = MAX_UNPACKED_BYTES
# Archive members read as configs that name code to build (aegis/configscan.py).
CONFIG_SUFFIXES = (".yaml", ".yml", ".json")
# Unknown files get a best-effort opcode scan of this many leading bytes.
BEST_EFFORT_BYTES = 1 << 20
# Compressed pickles (T58, T59). joblib.load, pandas.read_pickle and pickle.load around gzip.open read
# pickles compressed with these; lz4 (joblib, with the lz4 package) is recognised but not readable here.
COMPRESSED_FORMATS = ("gzip", "zlib", "bz2", "xz", "lzma", "joblib-zfile", "lz4")
# Most bytes decompressed from one file, shared by every compressed layer in it, so nesting cannot multiply
# the memory a file takes. bz2 can expand far more than 1000:1, so a small file is a decompression bomb.
MAX_DECOMPRESSED_BYTES = MAX_UNPACKED_BYTES
# Most concatenated streams read from one compressed layer (loaders read them all as one).
MAX_COMPRESSED_STREAMS = 1024
# Compressed input is read in chunks of this size, so a stream never copies more input than this.
COMPRESSED_CHUNK_BYTES = 256 << 10
_BZ2_HEAD = re.compile(rb"BZh[1-9](?:\x31\x41\x59\x26\x53\x59|\x17\x72\x45\x38\x50\x90)")

STRING_OPS = frozenset(
    {
        "STRING",
        "BINSTRING",
        "SHORT_BINSTRING",
        "UNICODE",
        "BINUNICODE",
        "SHORT_BINUNICODE",
        "BINUNICODE8",
    }
)
# Only names that are valid dotted identifiers can be imported. Bytes read while
# resynchronising after a malformed region often look like GLOBAL opcodes with
# garbage operands; those cannot execute anything and are not reported.
_IMPORTABLE = re.compile(r"^[A-Za-z_][\w]*(\.[A-Za-z_][\w]*)*$")
# Protocol 0 and 1 pickles have no PROTO header; they start with one of these opcodes.
_PROTO01_FIRST_BYTES = frozenset(op.code.encode("latin-1") for op in pickletools.opcodes if op.proto <= 1)


@dataclass
class PickleFinding:
    severity: str  # CRITICAL | SUSPICIOUS
    message: str
    location: str = ""
    # Stable machine code: dangerous_import, unknown_import, unresolved_import, unresolved_callable,
    # source_argument, impossible_argument, source_unverified, nested_pickle, pickled_bytecode,
    # pickled_filehandle, extension_registry, malformed_pickle, zip_tampered, no_payload, container_unreadable,
    # decompression_limit, compression_unavailable,
    # archive_7z, malformed_npy, npy_object, unknown_format. See aegis/findings.py.
    code: str = "unknown_format"


@dataclass
class PickleScanResult:
    path: str
    format: str = "unknown"
    findings: list[PickleFinding] = field(default_factory=list)
    globals_seen: list[str] = field(default_factory=list)
    # When a list, every pickle stream found is copied here as (location, bytes), for the
    # optional engines in aegis/engines.py. None (the default) keeps nothing.
    streams: list[tuple[str, bytes]] | None = field(default=None, repr=False, compare=False)
    # Per scan: source checks already made (a memoized string can be passed to many calls), and the bytes
    # produced by computing codec and conversion calls (T51).
    source_checks: dict = field(default_factory=dict, repr=False, compare=False)
    folded_bytes: int = field(default=0, repr=False, compare=False)
    # Bytes decompressed from compressed layers so far (MAX_DECOMPRESSED_BYTES, T59).
    decompressed_bytes: int = field(default=0, repr=False, compare=False)
    # Pickles stored as data (T52). For the pickle being read: values that may hold one, the values it hands
    # to an embedded loader (scanned there, T35), and the codec results computed from a value. Per scan: the
    # nested pickles reported (by length, then content) and the bytes decoded or read for them.
    nested_pending: list = field(default_factory=list, repr=False, compare=False)
    nested_consumed: set = field(default_factory=set, repr=False, compare=False)
    nested_sources: dict = field(default_factory=dict, repr=False, compare=False)
    nested_seen: dict = field(default_factory=dict, repr=False, compare=False)
    nested_bytes: int = field(default=0, repr=False, compare=False)
    nested_spent: bool = field(default=False, repr=False, compare=False)
    # joblib array wrappers (T60): where each was imported, and how many of their arrays were read or not.
    wrapper_imports: list = field(default_factory=list, repr=False, compare=False)
    arrays_read: int = field(default=0, repr=False, compare=False)
    arrays_unread: int = field(default=0, repr=False, compare=False)

    @property
    def is_suspicious(self) -> bool:
        return bool(self.findings)

    @property
    def is_critical(self) -> bool:
        return any(f.severity == "CRITICAL" for f in self.findings)

    def add(self, severity: str, message: str, location: str = "", code: str = "unknown_format") -> None:
        finding = PickleFinding(severity, message, location, code)
        if finding not in self.findings:
            self.findings.append(finding)


class SourceReadStopped(BaseException):
    """A read from a remote source could not be served (byte budget spent, network or range failure).

    It derives from BaseException on purpose. The scanners catch Exception to report malformed bytes
    and keep going; a read that never happened must instead stop the scan, so it cannot be taken for
    malformed input or skipped. ``scan_pickle_source`` turns it into a finding.
    """

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


# --- Format detection ----------------------------------------------------------


def detect_format(data: bytes | mmap.mmap, total_size: int | None = None) -> str:
    """Identify a model container by its leading bytes. Never trusts the extension.

    ``total_size`` is the full file size when ``data`` is only the file's prefix.
    """
    head = bytes(data[:512])
    size = total_size if total_size is not None else len(data)
    if len(head) >= 9:
        (header_len,) = struct.unpack("<Q", head[:8])
        if 0 < header_len <= size - 8 and head[8:9] == b"{":
            return "safetensors"
    if head[:4] in (b"PK\x03\x04", b"PK\x05\x06"):
        return "zip"
    if head[:6] == b"7z\xbc\xaf\x27\x1c":
        return "7z"
    if head[:6] == b"\x93NUMPY":
        return "npy"
    if len(head) > 262 and head[257:262] == b"ustar":
        return "tar"
    if head[:1] == b"\x80" and len(head) > 1 and 2 <= head[1] <= 5:  # PROTO is only emitted for 2+
        return "pickle"
    if head[:1] in _PROTO01_FIRST_BYTES and _parses_as_pickle(bytes(data[:65536])):
        return "pickle"
    kind, start = _compressed_start(head)
    if kind == "lz4" or (kind and _starts_decompressing(bytes(data[:65536]), kind, start)):
        return kind
    return "unknown"


def _compressed_start(head: bytes) -> tuple[str, int]:
    """(kind, offset of the compressed data) when ``head`` starts like a compressed stream, else ("", 0)."""
    if head[:3] == b"\x1f\x8b\x08":
        return "gzip", 0
    if head[:6] == b"\xfd7zXZ\x00":
        return "xz", 0
    if _BZ2_HEAD.match(head):
        return "bz2", 0
    if head[:4] == b"\x04\x22\x4d\x18":
        return "lz4", 0
    if head[:4] == b"ZF0x":  # joblib before 0.10: b"ZF", the length in hex padded to 19 bytes, then zlib
        return "joblib-zfile", 22 if head[21:22] == b" " else 21
    # zlib: deflate with a window of at most 32 KiB, the header check, and no preset dictionary (FLG 0x20).
    if (
        len(head) >= 2
        and head[0] & 0x0F == 8
        and head[0] >> 4 <= 7
        and not head[1] & 0x20
        and not ((head[0] << 8) | head[1]) % 31
    ):
        return "zlib", 0
    if len(head) >= 13 and head[0] == 0x5D:  # lzma "alone" (joblib's "lzma"): properties, dict size, length
        dict_size = int.from_bytes(head[1:5], "little")
        exponent = dict_size.bit_length() - 1
        length = head[5:13]
        if dict_size in (1 << exponent, 3 << (exponent - 1)) and (
            length == b"\xff" * 8 or int.from_bytes(length, "little") < 1 << 48
        ):
            return "lzma", 0
    return "", 0


def _new_decompressor(kind: str):
    if kind == "gzip":
        return zlib.decompressobj(31)
    if kind in ("zlib", "joblib-zfile"):
        return zlib.decompressobj(15)
    if kind == "bz2":
        return bz2.BZ2Decompressor()
    return lzma.LZMADecompressor(lzma.FORMAT_XZ if kind == "xz" else lzma.FORMAT_ALONE)


_DECOMPRESS_ERRORS = (zlib.error, lzma.LZMAError, OSError, EOFError, ValueError)


def _starts_decompressing(head: bytes, kind: str, start: int) -> bool:
    """True when the first bytes decompress: two header bytes alone are not proof of a stream."""
    try:
        _new_decompressor(kind).decompress(head[start:], 1 << 16)
    except _DECOMPRESS_ERRORS:
        return False
    return True


def _gzip_breaks_after_start(data) -> bool:
    """True for gzip data whose header and first block decompress but whose stream then fails: a damaged
    archive, as opposed to bytes that only happen to start with the gzip magic."""
    head = bytes(data[: 1 << 16])
    try:
        zlib.decompressobj(31).decompress(head, 512)
    except zlib.error:
        return False
    return not _starts_decompressing(head, "gzip", 0)


def _parses_as_pickle(data: bytes) -> bool:
    try:
        for opcode, _, _ in pickletools.genops(io.BytesIO(data)):
            if opcode.name == "STOP":
                return True
    except Exception:
        return False
    return False


# --- Global classification -------------------------------------------------------


def _classify(module: str, name: str) -> tuple[str, str]:
    """Return (severity, message) for an imported global, or ("", "") if it is allowed."""
    if module in DANGEROUS_MODULES or module.split(".")[0] in DANGEROUS_MODULES:
        return "CRITICAL", f"imports {module}.{name} (code execution or system access)"
    if module in BUILTIN_MODULES and name in DANGEROUS_BUILTINS:
        return "CRITICAL", f"calls builtins.{name} (runs code)"
    dotted = f"{module}.{name}"
    if dotted in DANGEROUS_GLOBALS or any(
        dotted == prefix or dotted.startswith(prefix + ".") for prefix in DANGEROUS_MODULE_PREFIXES
    ):
        return "CRITICAL", f"imports {dotted} (runs or loads code, or loads an unrestricted pickle)"
    if module in BUILTIN_MODULES or module.startswith(SAFE_MODULE_PREFIXES) or _checkpoint_global(module, name):
        return "", ""
    return "SUSPICIOUS", f"imports unrecognised global {dotted}"


def _record(module: str, name: str, result: PickleScanResult, location: str) -> None:
    if not (_IMPORTABLE.match(module) and _IMPORTABLE.match(name)):
        return
    result.globals_seen.append(f"{module}.{name}")
    if f"{module}.{name}" in JOBLIB_WRAPPERS:  # reported unless every array it wraps is read (T60)
        result.wrapper_imports.append((f"{module}.{name}", location))
        return
    severity, message = _classify(module, name)
    if severity:
        result.add(severity, message, location, code="dangerous_import" if severity == "CRITICAL" else "unknown_import")


# --- Static pickle machine -------------------------------------------------------

_MARK = object()
_UNKNOWN = object()
BYTES_OPS = frozenset({"BINBYTES", "SHORT_BINBYTES", "BINBYTES8", "BYTEARRAY8"})
# Globals whose call loads their bytes argument as another checkpoint, so the bytes are scanned too.
EMBEDDED_LOADERS = frozenset({"torch.storage._load_from_bytes"})
EMBEDDED_TAG = "[embedded]"
# Pickles stored as data (T52): a bytes value, or a string that is one as latin-1 text or holds one in base64 or
# hex (encoded up to MAX_DECODE_LAYERS times). Loading the outer file does not run it; code that loads the value
# does, so it is scanned as a pickle. One that imports nothing cannot call anything and is not reported.
NESTED_TAG = "[nested"
MIN_NESTED_BYTES = 8  # shorter than any pickle that imports and calls a global
MAX_DECODE_LAYERS = 3
# Most bytes taken from one string (a longer one is read in part; a pickle imports before it calls), and most bytes
# decoded or read as nested pickles in one scan. Bytes that are not a pickle stop the read within a few opcodes.
MAX_NESTED_DECODE_BYTES = 64 << 20
MAX_NESTED_TOTAL = 256 << 20
_OPCODE_BYTES = frozenset(op.code.encode("latin-1")[0] for op in pickletools.opcodes)
# Without STACK_GLOBAL (protocol 4 and later), a pickle imports with GLOBAL or INST: the opcode letter, then a module
# line and a name line.
_IMPORT_LINES = re.compile(rb"[ci][A-Za-z_][\w.]*\n[A-Za-z_][\w.]*\n")
_SPACE = re.compile(r"\s")
_SPACE_BYTES = re.compile(rb"\s")
# name: (alphabet, decoder, characters per unit, bytes per unit). Whitespace (as base64.encodebytes writes it) is
# allowed anywhere, base64 padding only at the end.
_WHITESPACE = b" \t\n\r\x0b\x0c"
_LETTERS = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
_TEXT_ENCODINGS = {
    "hex": (b"0123456789ABCDEFabcdef", binascii.unhexlify, 2, 1),
    "base64": (_LETTERS + b"+/", base64.b64decode, 4, 3),
    "base64url": (_LETTERS + b"-_", base64.urlsafe_b64decode, 4, 3),
}
# The characters that can start the text of a pickle: hex 28 to 98, base64 of a byte 0x00 to 0x9b.
_TEXT_FIRST = {
    "hex": "23456789",
    "base64": "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklm",
    "base64url": "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklm",
}
_TEXT_FIRST_CODES = frozenset(ord(c) for c in "".join(_TEXT_FIRST.values()) + " \t\n\r\x0b\x0c")
# Shadowed callables (T51). The allowlist trusts a callable by name, but an installed package can replace
# it: ShadowPickle's Overwritten Module attack swaps collections.OrderedDict for exec or os.system. A
# replaced class runs code wherever the pickle hands it a value: as a call argument, as BUILD state
# (__setstate__) and as items added to it (SETITEM, SETITEMS, APPEND, APPENDS, ADDITEMS). Every such
# value is checked, including strings inside tuples, lists and dicts, bytes decoded as exec() would
# decode them, and strings the pickle builds with an allowed codec or conversion, which the scan
# computes itself. Calls to globals the scan reports are already findings, for the import.
#
# Callables that raise in a clean Python for any non-empty str or bytes first argument.
MAPPING_CONSTRUCTORS = frozenset(
    {"collections.OrderedDict", "collections.defaultdict", "builtins.dict", "__builtin__.dict"}
)
# Longest text parsed as Python. Parsing costs about 0.3 to 0.6 s and 200 to 300 MiB of memory per MiB, so
# longer text that names an import or a flagged global is reported as unverified, never passed unread.
MAX_PARSE_CHARS = 1 << 20
# Most bytes one computed codec or conversion call may produce, and all such calls in one scan.
MAX_FOLD_BYTES = 16 << 20
MAX_FOLD_TOTAL = 256 << 20
# Most strings kept per list, dict or set, and most values checked per sink.
MAX_CONTAINER_ITEMS = 1 << 20
MAX_CHECKED_VALUES = 1 << 21
PREVIEW_CHARS = 60
# joblib arrays (T60). joblib.dump pickles this wrapper in place of each numpy array and writes the array
# right after the wrapper's BUILD: a padding-length byte and padding (joblib 1.2 and later), then the raw
# bytes, or a nested pickle for an object array. joblib.load reads them there; so does the scan.
JOBLIB_WRAPPERS = frozenset(
    {"joblib.numpy_pickle.NumpyArrayWrapper", "sklearn.externals.joblib.numpy_pickle.NumpyArrayWrapper"}
)
DTYPE_GLOBALS = frozenset({"numpy.dtype"})
INT_OPS = frozenset({"INT", "BININT", "BININT1", "BININT2", "LONG", "LONG1", "LONG4"})
# Most keys kept per dict the pickle builds (the wrapper state has six).
MAX_STATE_KEYS = 32
_DTYPE_STR = re.compile(r"[<>|=]?[biufcmMOSUVa][0-9]{1,6}")
# Codecs whose result the scan computes. Any other codec name makes the result unverified.
FOLD_CODECS = frozenset(
    {
        "latin_1", "utf_8", "utf_8_sig", "ascii", "cp1252", "utf_7",
        "utf_16", "utf_16_le", "utf_16_be", "utf_32", "utf_32_le", "utf_32_be",
        "rot_13", "base64_codec", "hex_codec", "zlib_codec", "bz2_codec",
        "unicode_escape", "raw_unicode_escape", "quopri_codec", "uu_codec",
    }
)  # fmt: skip
FOLD_ERRORS = frozenset(
    {"strict", "ignore", "replace", "surrogateescape", "surrogatepass", "backslashreplace", "xmlcharrefreplace"}
)


@dataclass(frozen=True)
class _Global:
    """A global the pickle imported."""

    module: str
    name: str

    def __str__(self) -> str:
        return f"{self.module}.{self.name}"


@dataclass(frozen=True)
class _Call:
    """The value a call returns; only its callable is kept, to name the chain."""

    func: object
    # A string or bytes value built at runtime from values the scan cannot read (T51).
    opaque: bool = False
    # What a dill or cloudpickle helper made (T61): "code", "function", "type:CodeType", "module:os".
    made: str = ""
    # For a numpy.dtype call: [type string, BUILD state], read to size a joblib array (T60).
    detail: list | None = field(default=None, compare=False, hash=False)

    def __str__(self) -> str:
        return f"{self.func if isinstance(self.func, (_Global, _Call)) else 'an unresolved callable'}(...)"

    @property
    def root(self) -> object:
        return self.func.root if isinstance(self.func, _Call) else self.func


class _Container:
    """A list, dict or set the pickle builds with opcodes; only the values that could carry source are kept."""

    __slots__ = ("items", "pairs", "truncated")

    def __init__(self, items: list | None = None):
        self.items: list = []
        self.pairs: dict = {}  # the first MAX_STATE_KEYS string keys of a dict, with their values (T60)
        self.truncated = False
        self.add(items or [])

    def add_pairs(self, items: list) -> None:
        for key, value in zip(items[::2], items[1::2], strict=False):
            if isinstance(key, str) and (key in self.pairs or len(self.pairs) < MAX_STATE_KEYS):
                self.pairs[key] = value

    def add(self, values: list) -> None:
        for value in values:
            if isinstance(value, (str, bytes, bytearray, tuple, _Container)) or (
                isinstance(value, _Call) and value.opaque
            ):
                if len(self.items) >= MAX_CONTAINER_ITEMS:
                    self.truncated = True
                    return
                self.items.append(value)


def _pop(stack: list) -> object:
    return stack.pop() if stack else _UNKNOWN


def _pop_to_mark(stack: list) -> list:
    """Pop down to the topmost MARK and return the items above it, bottom first."""
    items: list = []
    while stack:
        item = stack.pop()
        if item is _MARK:
            break
        items.append(item)
    return items[::-1]


def _dotted(node: ast.expr) -> str:
    """`os.path.join` for the expression os.path.join; "" for anything but names and attributes.

    Iterative, so a long attribute chain cannot exhaust the recursion limit."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return ""
    return ".".join([node.id, *reversed(parts)])


# Every name the parse-based check can act on: `import`, and the first name of every global it flags.
_TRIGGERS = frozenset(
    {"import", *DANGEROUS_MODULES, *DANGEROUS_BUILTINS}
    | {name.split(".")[0] for name in (*DANGEROUS_GLOBALS, *DANGEROUS_MODULE_PREFIXES)}
)
# Where only dangerous source is a finding (metadata a script may eval, T53), source can also reach code
# without importing a flagged module: through the attributes that lead from any object to classes, frames
# and globals (`().__class__.__base__.__subclasses__()`), and through the namespace of the script that
# evals it (`globals()['os']`). Tool metadata never uses either.
ESCAPE_NAMES = frozenset(
    {
        "__builtins__", "__subclasses__", "__globals__", "__code__", "__class__", "__base__", "__bases__",
        "__mro__", "__getattribute__", "__dict__", "__loader__", "__closure__", "__func__", "__self__",
        "__reduce__", "__reduce_ex__",
    }
)  # fmt: skip
NAMESPACE_BUILTINS = frozenset({"globals", "locals", "vars"})
_DANGER_TRIGGERS = _TRIGGERS | ESCAPE_NAMES | NAMESPACE_BUILTINS
_NOT_IDENTIFIER = {c: " " for c in range(128) if not (chr(c).isalnum() or chr(c) == "_")}
# Most alias hops followed when resolving a name (`a = b; b = os.system`).
MAX_ALIAS_HOPS = 16


def _trigger_names(text: str, triggers: frozenset[str] = _TRIGGERS) -> list[str]:
    """The trigger names that appear in ``text`` as whole names, as Python would read them.

    The gate before parsing. It reads the whole text in one pass at C speed (about 10 ms per MiB) and is
    exact in one direction: text without a trigger name cannot import or call anything the parse-based
    check flags. Python reads non-ASCII names in NFKC form (full-width `os` is `os`), so the text is normalised first.
    """
    if not text.isascii():
        text = unicodedata.normalize("NFKC", text)
    return sorted(triggers.intersection(text.translate(_NOT_IDENTIFIER).split()))


def _critical(dotted: str) -> bool:
    module, _, name = dotted.rpartition(".")
    return _classify(module or "builtins", name)[0] == "CRITICAL"


def _dangerous_action(nodes: list[ast.AST]) -> str:
    """What the parsed source does that is dangerous: "imports os", "calls torch.hub.load" (through any
    alias), "passes builtins.exec", "uses __subclasses__"; "" when it imports and calls only harmless names.

    Aliases are read from every import and plain assignment, wherever they are (`import torch as t`,
    `run = eval`), so `t.load(...)` is `torch.load(...)`.
    """
    aliases: dict[str, str] = {}
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _classify(alias.name, "")[0] == "CRITICAL":
                    return f"imports {alias.name}"
                if alias.asname:
                    aliases[alias.asname] = alias.name
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for alias in node.names:
                if _classify(node.module, alias.name)[0] == "CRITICAL":
                    return f"imports {node.module}.{alias.name}"
                aliases[alias.asname or alias.name] = f"{node.module}.{alias.name}"
        elif (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and (target := _dotted(node.value))
        ):
            aliases[node.targets[0].id] = target

    def resolve(dotted: str) -> str:
        for _ in range(MAX_ALIAS_HOPS):
            head, dot, rest = dotted.partition(".")
            if head not in aliases or aliases[head] == head:
                break
            dotted = aliases[head] + dot + rest
        return dotted

    for node in nodes:
        if isinstance(node, ast.Attribute) and node.attr in ESCAPE_NAMES:
            return f"uses {node.attr}"
        if isinstance(node, ast.Name) and node.id in ESCAPE_NAMES:
            return f"uses {node.id}"
        if not isinstance(node, ast.Call):
            continue
        for position, expr in enumerate([node.func, *node.args, *(k.value for k in node.keywords)]):
            dotted = resolve(_dotted(expr))
            if not dotted:
                continue
            bare = "." not in dotted
            verb = "calls" if position == 0 else "passes"
            if position == 0 and bare and dotted in NAMESPACE_BUILTINS:
                return f"calls builtins.{dotted}"
            if _critical(dotted):
                return f"{verb} {'builtins.' + dotted if bare else dotted}"
    return ""


def _parsed_action(text: str, dangerous_only: bool = False) -> str:
    """What ``text`` does when run as Python, from its syntax tree: "imports os", "calls builtins.open";
    "" if it does not parse, or neither imports a module nor calls a global the pickle scan flags.
    With ``dangerous_only``, only what _dangerous_action reports counts: `import torch` is not a finding."""
    try:
        tree = ast.parse(text)
    except Exception:  # SyntaxError, and on hostile input ValueError, RecursionError or MemoryError
        return ""
    if dangerous_only:
        return _dangerous_action(list(ast.walk(tree)))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            return f"imports {node.names[0].name}"
        if isinstance(node, ast.ImportFrom):
            return f"imports from {node.module or '.'}"
        if isinstance(node, ast.Call) and (dotted := _dotted(node.func)):
            module, _, name = dotted.rpartition(".")
            if _classify(module or "builtins", name)[0] == "CRITICAL":
                return f"calls {dotted if module else 'builtins.' + name}"
    return ""


def source_check(text: str, dangerous_only: bool = False) -> tuple[str, str]:
    """("source_argument", what the source does), ("source_unverified", why it was not parsed) or ("", "").

    Every character is read: the gate clears text that names nothing the check acts on, text up to
    MAX_PARSE_CHARS is parsed, and longer text that names a trigger is reported, never skipped.
    ``dangerous_only`` is the metadata check (T53): any import is not enough, see _dangerous_action.
    """
    if "\x00" in text:  # Python refuses source with a null byte
        return "", ""
    names = _trigger_names(text, _DANGER_TRIGGERS if dangerous_only else _TRIGGERS)
    if not names:
        return "", ""
    if len(text) > MAX_PARSE_CHARS:
        return "source_unverified", (
            f"a string of {len(text):,} characters that names {', '.join(names[:6])}, too long to parse "
            f"(limit {MAX_PARSE_CHARS:,})"
        )
    action = _parsed_action(text, dangerous_only)
    return ("source_argument", action) if action else ("", "")


def _source_text(value: str | bytes | bytearray) -> str | None:
    """The text exec() would run for ``value``: bytes are decoded by their coding line or BOM, as compile()
    decodes them (`# coding: utf-7` hides `import` from a search of the raw bytes)."""
    if isinstance(value, str):
        return value
    data = bytes(value)
    if b"\x00" in data:
        return None
    try:
        encoding, _ = tokenize.detect_encoding(io.BytesIO(data).readline)
        return data.decode(encoding)
    except Exception:  # bad coding line, unknown codec or undecodable bytes: compile() refuses it too
        return None


def _checked(value: str | bytes | bytearray, result: PickleScanResult) -> tuple[str, str]:
    key = value if isinstance(value, (str, bytes)) else bytes(value)
    if key not in result.source_checks:
        text = _source_text(value)
        result.source_checks[key] = source_check(text) if text else ("", "")
    return result.source_checks[key]


def _preview(value: str | bytes | bytearray) -> str:
    return repr(value[:PREVIEW_CHARS]) + ("..." if len(value) > PREVIEW_CHARS else "")


def _check_values(func: _Global, values: list | tuple, how: str, result: PickleScanResult, where: str) -> bool:
    """Check the values the pickle hands to an allowed (and possibly replaced) callable; True on a finding.
    Tuples, lists and dicts are walked, each container once."""
    todo, seen, count = list(values), set(), 0
    while todo:
        value = todo.pop()
        count += 1
        if count > MAX_CHECKED_VALUES:
            detail = f"more than {MAX_CHECKED_VALUES:,} values, too many to check"
            return _unverified(func, how, detail, result, where)
        if isinstance(value, (str, bytes, bytearray)):
            code, detail = _checked(value, result)
            if code == "source_argument":
                result.add(
                    "CRITICAL",
                    f"{how} Python source that {detail}: {_preview(value)}. It runs only where an installed "
                    f"package has replaced {func} with code that runs it (shadowed callable)",
                    where,
                    code="source_argument",
                )
                return True
            if code:
                return _unverified(func, how, detail, result, where)
        elif isinstance(value, _Call) and value.opaque:
            detail = f"a value built at runtime by {value.func} from values the scan cannot read"
            return _unverified(func, how, detail, result, where)
        elif isinstance(value, (tuple, _Container)) and id(value) not in seen:
            seen.add(id(value))
            if isinstance(value, _Container) and value.truncated:
                detail = f"a container of more than {MAX_CONTAINER_ITEMS:,} strings, too many to check"
                return _unverified(func, how, detail, result, where)
            todo.extend(value if isinstance(value, tuple) else value.items)
    return False


def _unverified(func: _Global, how: str, detail: str, result: PickleScanResult, where: str) -> bool:
    result.add(
        "SUSPICIOUS",
        f"{how} {detail}. It could hide Python source that runs where an installed package has replaced "
        f"{func} (shadowed callable)",
        where,
        code="source_unverified",
    )
    return True


def _allowed(func: object) -> bool:
    """True for an imported global the allowlist lets through (not junk bytes read while resynchronising)."""
    return (
        isinstance(func, _Global)
        and bool(_IMPORTABLE.match(func.module) and _IMPORTABLE.match(func.name))
        and not _classify(func.module, func.name)[0]
    )


def _check_arguments(func: _Global, args: object, result: PickleScanResult, where: str) -> None:
    """Arguments an allowed callable never gets in a real checkpoint (T51)."""
    if not isinstance(args, tuple) or _check_values(func, args, f"calls {func} with", result, where):
        return
    first = args[0] if args else None
    if str(func) in MAPPING_CONSTRUCTORS and isinstance(first, (str, bytes, bytearray)) and first:
        result.add(
            "CRITICAL",
            f"calls {func} with {_preview(first)}, which fails in a clean Python: it does something only where "
            f"an installed package has replaced {func}, for example with os.system (shadowed callable)",
            where,
            code="impossible_argument",
        )


def _receiver(obj: object) -> _Global | None:
    """The allowed global whose call made ``obj``, if any: such an object may be of a replaced class."""
    return obj.func if isinstance(obj, _Call) and _allowed(obj.func) else None  # type: ignore[return-value]


def _add_items(receiver: object, items: list, result: PickleScanResult, where: str, mapping: bool = False) -> None:
    """SETITEM(S), APPEND(S), ADDITEMS: kept for a container the pickle built, checked for an allowed object."""
    if isinstance(receiver, _Container):
        receiver.add(items)
        if mapping:
            receiver.add_pairs(items)
    elif (func := _receiver(receiver)) is not None:
        _check_values(func, items, f"adds to a {func} object", result, where)


_OPAQUE = object()


def _codec(value: object, encoding: object, errors: object, decode: bool, result: PickleScanResult) -> object:
    """The result of codecs.decode/encode(value, encoding, errors), computed with bounded output, or _OPAQUE."""
    if not (isinstance(value, (str, bytes, bytearray)) and isinstance(encoding, str) and errors in FOLD_ERRORS):
        return _OPAQUE
    normal = encodings.normalize_encoding(encoding).lower()
    name = encodings.aliases.aliases.get(normal, normal)
    if name not in FOLD_CODECS:
        return _OPAQUE
    limit = min(MAX_FOLD_BYTES, MAX_FOLD_TOTAL - result.folded_bytes)
    try:
        if decode and name in ("zlib_codec", "bz2_codec"):
            data = bytes(value) if not isinstance(value, str) else value.encode("latin-1")
            if name == "zlib_codec":
                inflater = zlib.decompressobj()
                out: object = inflater.decompress(data, limit + 1)
            else:
                out = bz2.BZ2Decompressor().decompress(data, max_length=limit + 1)
        else:
            out = (codecs.decode if decode else codecs.encode)(value, name, str(errors))  # type: ignore[arg-type]
    except Exception:  # what the call would raise in a clean Python
        return _OPAQUE
    if not isinstance(out, (str, bytes, bytearray)) or len(out) > limit:
        return _OPAQUE
    result.folded_bytes += len(out)
    return out


def _fold(func: _Global, args: object, result: PickleScanResult) -> object:
    """The str or bytes an allowed codec or conversion call returns, computed statically; _OPAQUE when the
    scan cannot compute it; None for any other call. Nothing is imported or run."""
    module, name = func.module, func.name
    args = args if isinstance(args, tuple) else ()
    if module == "_codecs":
        if name in ("encode", "decode") and 1 <= len(args) <= 3:
            encoding = args[1] if len(args) > 1 else "utf-8"
            return _codec(args[0], encoding, args[2] if len(args) > 2 else "strict", name == "decode", result)
        return _OPAQUE
    if module not in BUILTIN_MODULES:
        return None
    kind = name.split(".")[0]
    if kind not in ("str", "bytes", "bytearray"):
        return None
    if "." in name or len(args) > 3:
        return _OPAQUE
    if not args:
        return {"str": "", "bytes": b"", "bytearray": bytearray()}[kind]
    value = args[0]
    if len(args) > 1:  # str(b, encoding[, errors]) decodes; bytes(s, encoding[, errors]) encodes
        out = _codec(value, args[1], args[2] if len(args) > 2 else "strict", kind == "str", result)
        return bytearray(out) if kind == "bytearray" and isinstance(out, bytes) else out
    if kind == "str":
        return value if isinstance(value, str) else repr(value) if isinstance(value, (bytes, bytearray)) else _OPAQUE
    if isinstance(value, (bytes, bytearray)):
        return bytes(value) if kind == "bytes" else bytearray(value)
    return _OPAQUE


def _call_result(func: object, args: object, result: PickleScanResult) -> object:
    """What a call leaves on the stack: a computed string, or the call itself."""
    first = args[0] if isinstance(args, tuple) and args else None
    if isinstance(func, _Global) and str(func) in DTYPE_GLOBALS and isinstance(first, str):
        return _Call(func, detail=[first, None])  # the type string sizes a joblib array (T60)
    if _allowed(func):
        folded = _fold(func, args, result)  # type: ignore[arg-type]
        if folded is _OPAQUE:
            return _Call(func, opaque=True)
        if folded is not None:
            source = args[0] if isinstance(args, tuple) and args else None
            if source is not None and source is not folded:
                result.nested_sources[id(folded)] = (folded, source)
            return folded
    return _Call(func, made=_made(func, args))


# dill and cloudpickle (T61, T62). They pickle functions by value: the file carries a code object (bytecode,
# constants and the names it uses) that becomes a function when it loads, and helpers that import modules by
# name, look up attributes and open files. Their globals are not allowed (AEGIS-P002); these checks say what
# the calls build. Helper names are matched under any dill or cloudpickle module, old layouts included
# (dill.dill, cloudpickle.cloudpickle_fast). Sources: dill 0.4.1 _dill.py, cloudpickle 3.1.3 cloudpickle.py.
_HELPER_KINDS = {
    "_create_code": "code",
    "_create_function": "function",
    "_make_function": "function",
    "_make_skel_func": "function",
    "_load_type": "type",
    "_builtin_type": "type",
    "_import_module": "module",
    "subimport": "module",
    "_get_attr": "get_attr",
    "_create_type": "create_type",
    "_create_filehandle": "filehandle",
}
_TYPE_KINDS = {"CodeType": "code", "FunctionType": "function", "LambdaType": "function"}
# dill's file mode, in which _create_filehandle opens the file for writing and writes the stored contents.
DILL_FILE_FMODE = 2
MAX_LISTED_NAMES = 12
# Names through which bytecode reaches builtins, globals or classes without naming a dangerous module.
# `__class__` and `__dict__` are left out: ordinary methods use them (super(), self.__dict__).
BYTECODE_ESCAPE_NAMES = frozenset(
    {"__builtins__", "__subclasses__", "__globals__", "__code__", "__getattribute__", "__loader__", "__mro__",
     "__bases__", "__base__", "__reduce__", "__reduce_ex__"}
)  # fmt: skip
# Marshal string records: type byte (with or without the 0x80 reference flag), then the length.
_MARSHAL_SHORT = frozenset(b"zZ\xfa\xda")
_MARSHAL_LONG = frozenset(b"aAtu\xe1\xc1\xf4\xf5")
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _kind(func: object) -> str:
    """What calling ``func`` builds, for the dill and cloudpickle checks: code, function, type, module,
    get_attr, create_type, filehandle or marshal; "" for anything else."""
    if isinstance(func, _Call):
        return _TYPE_KINDS.get(func.made.removeprefix("type:"), "") if func.made.startswith("type:") else ""
    if not isinstance(func, _Global):
        return ""
    if func.module.split(".")[0] in ("dill", "cloudpickle"):
        return _HELPER_KINDS.get(func.name, "")
    if func.module == "types":
        return _TYPE_KINDS.get(func.name, "")
    return "marshal" if (func.module, func.name) == ("marshal", "loads") else ""


def _made(func: object, args: object) -> str:
    kind, first = _kind(func), args[0] if isinstance(args, tuple) and args else None
    if kind == "create_type":
        kind = _kind(first)
    if kind in ("code", "marshal"):
        return "code"
    if kind == "function":
        return "function"
    if kind in ("type", "module") and isinstance(first, str):
        return f"{kind}:{first}"
    return ""


def _label(func: object) -> str:
    if isinstance(func, _Call) and func.made.startswith("type:"):
        return f"{func.func}('{func.made.removeprefix('type:')}')"
    return str(func)


def _dangerous_names(names: set[str]) -> list[str]:
    """The names a code object uses that are dangerous modules or builtins, reach into the interpreter
    (`__builtins__`, `__subclasses__`), or together spell a dangerous global (`torch` and `load`)."""
    hits = sorted(names & (DANGEROUS_MODULES | DANGEROUS_BUILTINS | BYTECODE_ESCAPE_NAMES))
    hits += sorted(d for d in (*DANGEROUS_GLOBALS, *DANGEROUS_MODULE_PREFIXES) if set(d.split(".")) <= names)
    return hits


def _code_names(args: tuple) -> tuple[list[str] | None, list[str]]:
    """(co_names, string constants) of code-object arguments, or (None, []) when the names cannot be read.

    Every layout dill, cloudpickle and types.CodeType use, from Python 2 to 3.13, has the bytecode as the first
    str or bytes after an integer, followed by the constants and the names (dill puts its LNOTAB first)."""
    for index in range(1, len(args) - 2):
        if isinstance(args[index], (bytes, bytearray, str)) and (
            isinstance(args[index - 1], int) or args[index - 1] is _UNKNOWN
        ):
            consts, names = args[index + 1], args[index + 2]
            strings = [c for c in consts if isinstance(c, str)] if isinstance(consts, tuple) else []
            if isinstance(names, tuple) and all(isinstance(n, str) for n in names):
                return list(names), strings
            return None, strings
    return None, []


def _code_description(args: tuple) -> bytecode.Description | None:
    """What code-object arguments do once the function they become is called, read statically (F3)."""
    for index in range(1, len(args) - 2):
        if isinstance(args[index], (bytes, bytearray, str)) and (
            isinstance(args[index - 1], int) or args[index - 1] is _UNKNOWN
        ):
            code = bytecode.from_arguments(args, index, [])
            return bytecode.describe(code) if code is not None else None
    return None


def _marshal_names(data: bytes) -> list[str]:
    """The identifier strings in marshalled data, read from its string records without unmarshalling it."""
    found: set[str] = set()
    for index, byte in enumerate(data):
        if byte in _MARSHAL_SHORT and index + 1 < len(data):
            start, size = index + 2, data[index + 1]
        elif byte in _MARSHAL_LONG and index + 4 < len(data):
            start, size = index + 5, int.from_bytes(data[index + 1 : index + 5], "little")
        else:
            continue
        if 0 < size <= 64 and (text := data[start : start + size].decode("latin-1")) and _IDENTIFIER.fullmatch(text):
            found.add(text)
    return sorted(found)


def _report_code(
    label: str,
    names: list[str] | None,
    strings: list[str],
    how: str,
    result,
    where: str,
    description: bytecode.Description | None = None,
) -> None:
    if names is None:
        result.add(
            "CRITICAL",
            f"builds a Python code object from {how} ({label}) whose names could not be read statically. It runs "
            "once the function it becomes is called",
            where,
            code="pickled_bytecode",
        )
        return
    hits = _dangerous_names(set(names))
    listed = ", ".join(names[:MAX_LISTED_NAMES]) + (", ..." if len(names) > MAX_LISTED_NAMES else "")
    held = ", ".join(_preview(text) for text in strings[:3])
    result.add(
        "CRITICAL" if hits else "SUSPICIOUS",
        f"builds a Python code object from {how} ({label}) that uses "
        + (f"the names {listed}" if names else "no names")
        + (f" and holds {held}" if held else "")
        + (f"; it names {', '.join(hits)}" if hits else "")
        + ". It runs once the function it becomes is called"
        + (
            f". Read statically as {description.python()} bytecode (never run), it {description.text()}"
            if description is not None and description.text()
            else ""
        ),
        where,
        code="pickled_bytecode",
    )


def _check_dill_cloudpickle(func: object, args: object, result: PickleScanResult, where: str) -> None:
    """Calls to dill and cloudpickle helpers, types.CodeType, types.FunctionType and marshal.loads (T61, T62)."""
    kind, label = _kind(func), _label(func)
    args = args if isinstance(args, tuple) else ()
    if kind == "create_type" and args:
        kind, label, args = _kind(args[0]), f"{label} of {_label(args[0])}", args[1:]
    first = args[0] if args else None
    if kind == "code":
        names, strings = _code_names(args)
        _report_code(label, names, strings, "pickled bytecode", result, where, _code_description(args))
    elif kind == "marshal":
        if isinstance(first, (bytes, bytearray)):
            code = bytecode.read_marshal(bytes(first))
            description = bytecode.describe(code) if code is not None else None
            _report_code(label, _marshal_names(bytes(first)), [], "marshalled bytecode", result, where, description)
        else:
            _report_code(label, None, [], "marshalled bytecode", result, where)
    elif kind == "function" and not (isinstance(first, _Call) and first.made == "code"):
        result.add(
            "CRITICAL",
            f"builds a function ({label}) from a code object the scan cannot read. It runs once it is called",
            where,
            code="pickled_bytecode",
        )
    elif kind == "module" and isinstance(first, str):
        module, _, attr = first.rpartition(".")
        if _classify(first, "")[0] == "CRITICAL" or (module and _classify(module, attr)[0] == "CRITICAL"):
            result.add(
                "CRITICAL",
                f"imports {first} through {label}, which imports a module by name when the file loads",
                where,
                code="dangerous_import",
            )
    elif kind == "get_attr" and len(args) > 1 and isinstance(args[1], str):
        owner, name = args[0], args[1]
        if name in DANGEROUS_BUILTINS:
            message = f"gets {name} through {label}, which falls back to builtins.{name}"
        elif isinstance(owner, _Call) and owner.made.startswith("module:"):
            module = owner.made.removeprefix("module:")
            message = f"gets {module}.{name} through {label}" if _classify(module, name)[0] == "CRITICAL" else ""
        else:
            message = ""
        if message:
            result.add("CRITICAL", message, where, code="dangerous_import")
    elif kind == "filehandle":
        _check_filehandle(label, args, result, where)


def _check_filehandle(label: str, args: tuple, result: PickleScanResult, where: str) -> None:
    """dill's _create_filehandle(name, mode, position, closed, open, strictio, fmode, fdata) opens the file
    when the pickle loads. It writes when the mode does, and in its file mode it writes the stored contents."""
    name = args[0] if args and isinstance(args[0], str) else None
    mode = args[1] if len(args) > 1 and isinstance(args[1], str) else None
    fmode = args[6] if len(args) > 6 and isinstance(args[6], int) else None
    writes = mode is None or fmode is None or fmode == DILL_FILE_FMODE or any(c in mode for c in "wax+")
    target = repr(name) if name is not None else "a file the scan cannot name"
    result.add(
        "CRITICAL" if writes else "SUSPICIOUS",
        f"opens {target} in mode {mode!r} when the file loads ({label})"
        + ("; it writes to that file, creating or truncating it" if writes else ""),
        where,
        code="pickled_filehandle",
    )


def _push_call(func: object, args: object, stack: list, result: PickleScanResult, where: str) -> None:
    value = _call_result(func, args, result)
    stack.append(value)
    _note_value(value, result, where)


def _check_call(func: object, args: object, result: PickleScanResult, where: str) -> None:
    """A call the pickle would make when loaded: REDUCE, NEWOBJ, NEWOBJ_EX or OBJ."""
    if _allowed(func):
        _check_arguments(func, args, result, where)  # type: ignore[arg-type]
    if _kind(func):
        _check_dill_cloudpickle(func, args, result, where)
    if isinstance(func, _Call) and isinstance(func.root, _Global):
        # Rooted at a real import, so not junk bytes read while resynchronising.
        result.add(
            "CRITICAL",
            f"calls the result of {func}: a callable built at runtime, which cannot be checked statically",
            where,
            code="unresolved_callable",
        )
    elif isinstance(func, _Global) and str(func) in EMBEDDED_LOADERS:
        payload = args[0] if isinstance(args, tuple) and args else None
        if not isinstance(payload, (bytes, bytearray)):
            return
        _consume(payload, result)
        depth = _nesting(where)
        if depth >= MAX_NESTING:
            result.add("SUSPICIOUS", "embedded pickles nested too deep; not scanned", where, code="unresolved_import")
        else:
            _scan_bytes(bytes(payload), result, f"{where}{EMBEDDED_TAG}", depth + 1)


# --- Pickles stored as data (T52) --------------------------------------------------


def _nesting(where: str) -> int:
    """How many pickles deep ``where`` is: embedded checkpoints (T35) and pickles stored as data (T52)."""
    return where.count(EMBEDDED_TAG) + where.count(NESTED_TAG)


def _has_pickle_start(value: str | bytes | bytearray) -> bool:
    """Cheap test, without copying: a first byte that is an opcode, and a STACK_GLOBAL byte or a line break."""
    if len(value) < MIN_NESTED_BYTES:
        return False
    first = value[0]
    if (ord(first) if isinstance(first, str) else first) not in _OPCODE_BYTES:
        return False
    if isinstance(value, str):
        return "\x93" in value or "\n" in value
    return b"\x93" in value or b"\n" in value


def _first_char(value: str | bytes | bytearray) -> str:
    first = value[0]
    return first if isinstance(first, str) else chr(first)


def _has_space(value: str | bytes | bytearray) -> bool:
    return bool(_SPACE.search(value) if isinstance(value, str) else _SPACE_BYTES.search(value))


def _text_encodings(value: str | bytes | bytearray) -> list[str]:
    """The encodings (hex, base64) that all of ``value`` is written in, when it is long enough to hold a pickle
    and its first character can start one (every first byte of a pickle is an opcode, 0x28 to 0x98)."""
    if len(value) < MIN_NESTED_BYTES * 4 // 3:
        return []
    first = _first_char(value)
    if first.isspace():
        stripped = value.lstrip()
        if not stripped:
            return []
        first = _first_char(stripped)
    names = []
    for name, (_, _, chars, size) in _TEXT_ENCODINGS.items():
        if first not in _TEXT_FIRST[name] or (name == "base64url" and "base64" in names):
            continue  # base64url reads like base64 when it has neither - nor _
        if len(value) < MIN_NESTED_BYTES * chars // size:
            continue
        if len(value) % chars and len(value) <= MAX_NESTED_DECODE_BYTES and not _has_space(value):
            continue  # a whole number of units, unless whitespace breaks the lines
        if _written_in(value, name):
            names.append(name)
    return names


def _written_in(value: str | bytes | bytearray, name: str) -> bool:
    """True when every character of ``value`` is in the alphabet of ``name`` (at C speed, with no backtracking).
    The first 64 characters are tested alone first, so tensor bytes fail without a pass over the whole value."""
    if isinstance(value, str):
        if not value.isascii():
            return False
        value = value.encode("ascii")
    alphabet = _TEXT_ENCODINGS[name][0] + _WHITESPACE
    if name != "hex":
        value = value.rstrip(b"=" + _WHITESPACE)  # padding
    return not value[:64].translate(None, alphabet) and not value.translate(None, alphabet)


def _may_hold_pickle(value: str | bytes | bytearray) -> bool:
    """The test made on every string and bytes value, so the common case (a key, tensor bytes) costs one call."""
    if len(value) < MIN_NESTED_BYTES:
        return False
    first = value[0]
    code = ord(first) if isinstance(first, str) else first
    if code in _OPCODE_BYTES and _has_pickle_start(value):
        return True
    return code in _TEXT_FIRST_CODES and bool(_text_encodings(value))


def _is_header(data: bytes) -> bool:
    """Starts with PROTO 2 to 5, as every pickle of protocol 2 or later does."""
    return len(data) > 1 and data[0] == 0x80 and 2 <= data[1] <= 5


def _budget_spent(result: PickleScanResult, where: str) -> None:
    if not result.nested_spent:
        result.nested_spent = True
        result.add(
            "SUSPICIOUS",
            f"more than {MAX_NESTED_TOTAL:,} bytes of values that may hold a pickle; the rest were not checked",
            where,
            code="nested_pickle",
        )


def _decoded(value: str | bytes | bytearray, name: str, result: PickleScanResult, where: str) -> bytes | None:
    """``value`` decoded from ``name``; its first MAX_NESTED_DECODE_BYTES when longer. None when it is not valid,
    does not start like a pickle or more text, or the scan's budget is spent."""
    _, decoder, chars, size = _TEXT_ENCODINGS[name]
    text = value[: MAX_NESTED_DECODE_BYTES // size * chars]
    truncated = len(text) < len(value)
    if _has_space(text):
        text = "".join(text.split()) if isinstance(text, str) else b"".join(text.split())
    if truncated:
        text = text[: len(text) // chars * chars]
    try:
        head = decoder(text[: 2 * chars])
    except (binascii.Error, ValueError):
        return None
    if not head or not (head[0] in _OPCODE_BYTES or head.isascii()):
        return None
    if result.nested_bytes + len(text) // chars * size > MAX_NESTED_TOTAL:
        if _is_header(head):
            _budget_spent(result, where)
        return None
    try:
        decoded = decoder(text)
    except (binascii.Error, ValueError):
        return None
    result.nested_bytes += len(decoded)
    return decoded


def _as_bytes(value: str | bytes | bytearray) -> bytes | None:
    """The bytes of a value that starts like a pickle: a string is read as latin-1 text, as Python 2 and protocol 0
    write bytes. None for other values."""
    if not _has_pickle_start(value):
        return None
    if isinstance(value, str):
        try:
            data = value[:MAX_NESTED_DECODE_BYTES].encode("latin-1")
        except UnicodeEncodeError:
            return None
    else:
        data = bytes(value)
    return data if b"\x93" in data or _IMPORT_LINES.search(data) else None


def _readings(value: str | bytes | bytearray, result: PickleScanResult, where: str) -> Iterator[tuple[str, bytes]]:
    """(how it was read, bytes) for every reading of ``value`` that may be a pickle that imports something."""
    todo: list[tuple[str, str | bytes | bytearray, int]] = [("text" if isinstance(value, str) else "raw", value, 0)]
    while todo:
        kind, current, layer = todo.pop()
        data = _as_bytes(current)
        if data is not None:
            yield kind, data
        if layer < MAX_DECODE_LAYERS:
            for name in _text_encodings(current):
                decoded = _decoded(current, name, result, where)
                if decoded is not None:
                    todo.append((name if layer == 0 else f"{kind}+{name}", decoded, layer + 1))


def _note_value(value: object, result: PickleScanResult, where: str) -> None:
    """Keep a str or bytes value the pickle builds if it may hold a pickle; it is checked when the pickle ends."""
    if isinstance(value, (str, bytes, bytearray)) and _may_hold_pickle(value):
        result.nested_pending.append((value, where))


@contextmanager
def _one_pickle(result: PickleScanResult) -> Iterator[None]:
    """The scope of one pickle. The values that may hold a pickle are checked once it has been read, when it is
    known which of them it hands to an embedded loader, which scans them as a checkpoint (T35)."""
    outer = result.nested_pending, result.nested_consumed, result.nested_sources
    result.nested_pending, result.nested_consumed, result.nested_sources = [], set(), {}
    stopped: BaseException | None = None
    try:
        yield
    except BaseException as error:
        stopped = error
        raise
    finally:
        pending, consumed = result.nested_pending, result.nested_consumed
        result.nested_pending, result.nested_consumed, result.nested_sources = outer
        # A malformed pickle is still checked up to where it broke; a read that could not be served stops the scan.
        if stopped is None or isinstance(stopped, Exception):
            for value, where in pending:
                if id(value) not in consumed:
                    for kind, data in _readings(value, result, where):
                        _scan_nested(data, kind, where, result)


def _consume(payload: object, result: PickleScanResult) -> None:
    """``payload`` goes to an embedded loader, so it and the values it was computed from are not data."""
    for _ in range(MAX_CHECKED_VALUES):
        result.nested_consumed.add(id(payload))
        link = result.nested_sources.get(id(payload))
        if link is None:
            return
        payload = link[1]


def _scan_nested_one(data: bytes, start: int, result: PickleScanResult, location: str) -> tuple[int, bool, int, int]:
    """Scan the pickle at ``start``: (where reading stopped, whether it reached STOP, and the number of findings and
    of globals once it was read, before the pickles it holds were checked)."""
    stream = io.BytesIO(data)
    stream.seek(start)
    stack: list = []
    memo: dict = {}
    completed = False
    with _one_pickle(result):
        with suppress(Exception):  # pickle.loads stops at a broken opcode too, after running every call before it
            for op, arg, position in pickletools.genops(stream):
                _step(op, arg, 0 if position is None else position, stack, memo, result, location)
                if op.name == "STOP":
                    completed = True
                    break
        end = stream.tell()
        counts = len(result.findings), len(result.globals_seen)
    return end, completed, *counts


def _scan_nested(data: bytes, kind: str, where: str, result: PickleScanResult) -> None:
    """Scan ``data``, a value of the pickle at ``where`` that may be a pickle itself (T52).

    It is reported when it imports a global. Without a PROTO header it must also reach STOP or import something
    critical, so text that only looks like protocol 0 is not taken for a pickle. Its findings carry the outer
    location. A legacy torch.save file (five pickles) is scanned whole and gets no finding of its own: that is how
    torch pickles a storage, so only its contents can be a finding.
    """
    seen = result.nested_seen.get(len(data))
    if seen is not None and data in seen:
        return  # the same pickle again (raw and encoded copies): reported once
    if _nesting(where) >= MAX_NESTING:
        result.add(
            "SUSPICIOUS",
            f"a pickle stored as data ({kind}) is nested too deep (more than {MAX_NESTING} pickles); not scanned",
            where,
            code="nested_pickle",
        )
        return
    remaining = MAX_NESTED_TOTAL - result.nested_bytes
    if remaining <= 0:
        if _is_header(data):
            _budget_spent(result, where)
        return
    view = data if len(data) <= remaining else data[:remaining]
    location = f"{where}{NESTED_TAG} {kind}]"
    legacy = _is_legacy_torch(view[:64])
    ranges, imported, completed, critical, position = [], [], False, False, 0
    for _ in range(LEGACY_TORCH_PICKLES if legacy else 1):
        findings, names = len(result.findings), len(result.globals_seen)
        end, completed, findings_end, names_end = _scan_nested_one(view, position, result, location)
        ranges.append((findings, findings_end, names, names_end))
        imported += result.globals_seen[names:names_end]
        critical = critical or any(f.severity == "CRITICAL" for f in result.findings[findings:findings_end])
        result.nested_bytes += end - position
        position = end
        if not completed or position >= len(view):
            break
    if not imported or not (_is_header(view) or completed or critical):
        for findings, findings_end, names, names_end in reversed(ranges):
            del result.findings[findings:findings_end]
            del result.globals_seen[names:names_end]
        return
    result.nested_seen.setdefault(len(data), set()).add(data)
    _keep_stream(result, location, view, 0, position, False)
    if not legacy:
        unique = sorted(set(imported))
        listed = ", ".join(unique[:4]) + (f" and {len(unique) - 4} more" if len(unique) > 4 else "")
        result.add(
            "SUSPICIOUS",
            f"holds a pickle as data ({kind}) that imports {listed}: loading this file does not run it, but code "
            "that loads that pickle does",
            where,
            code="nested_pickle",
        )


@dataclass(frozen=True)
class _JoblibArray:
    """The bytes joblib reads after a wrapper's BUILD: ``nbytes`` raw bytes (after the padding when
    ``padded``), or a nested pickle for an object array (``nbytes`` -1)."""

    nbytes: int
    padded: bool


def _dtype_size(dtype: object) -> tuple[int, bool] | None:
    """(item size, holds Python objects) of a numpy.dtype the pickle builds, or None when it cannot be read.

    The size comes from the type string, as numpy takes it. A state whose item size disagrees is not trusted:
    a scanner that skipped by it could skip bytes joblib reads as opcodes."""
    if not (isinstance(dtype, _Call) and dtype.detail is not None and _DTYPE_STR.fullmatch(dtype.detail[0])):
        return None
    import numpy as np

    try:
        parsed = np.dtype(dtype.detail[0])
    except (TypeError, ValueError):
        return None
    state = dtype.detail[1]
    elsize = state[5] if isinstance(state, tuple) and len(state) > 5 else None
    flags = state[7] if isinstance(state, tuple) and len(state) > 7 else 0
    if parsed.itemsize <= 0 or (type(elsize) is int and elsize > 0 and elsize != parsed.itemsize):
        return None
    return parsed.itemsize, parsed.hasobject or (type(flags) is int and bool(flags & 1))


def _joblib_array(state: object) -> _JoblibArray | None:
    """The array a joblib wrapper's state describes, or None when its shape, dtype or layout cannot be read."""
    pairs = state.pairs if isinstance(state, _Container) else {}
    shape = pairs.get("shape")
    if not (isinstance(shape, tuple) and all(type(n) is int and n >= 0 for n in shape)):
        return None
    alignment = pairs.get("numpy_array_alignment_bytes", None)
    if "numpy_array_alignment_bytes" in pairs and type(alignment) is not int:
        return None  # joblib reads a padding byte unless the value is None, which the scan does not track
    size = _dtype_size(pairs.get("dtype"))
    if size is None:
        return None
    itemsize, has_objects = size
    if has_objects:
        return _JoblibArray(-1, False)
    return _JoblibArray(math.prod(shape) * itemsize, "numpy_array_alignment_bytes" in pairs)


def _scan_until_stop(stream, data, start: int, result: PickleScanResult, location: str) -> int | None:
    """Scan opcodes from ``start`` as ``pickle.load`` reads them: with a fresh stack, up to STOP (its end is
    returned) or the first opcode it refuses (None). Nothing is resynchronised: pickle.load stops there."""
    stack: list = []
    memo: dict = {}
    stream.seek(start)
    offset = start
    try:
        for op, arg, position in pickletools.genops(stream):
            offset = offset if position is None else position
            _step(op, arg, offset, stack, memo, result, location)
            if op.name == "STOP":
                return stream.tell()
    except Exception:
        return None
    return None


def _read_joblib_array(stream, data, start: int, array: _JoblibArray, result: PickleScanResult, location: str):
    """Where the pickle goes on after the array joblib reads at ``start``, or None when the file does not hold it.

    An object array is a nested pickle, scanned as one. The bytes of any other array are data to joblib, but
    ``pickle.load`` reads them as opcodes, so they are also scanned as it reads them, up to the first opcode
    it refuses: a file can be both."""
    if array.nbytes < 0:
        return _scan_until_stop(stream, data, start, result, f"{location}@{start}[object array]")
    _scan_until_stop(stream, data, start, result, location)
    pos = start
    if array.padded:
        if pos >= len(data):
            return None
        pos += 1 + data[pos]
    end = pos + array.nbytes
    return end if end <= len(data) else None


def _report_wrappers(result: PickleScanResult, first_import: int, unread: int, read: int) -> None:
    """The joblib wrapper is trusted only together with its arrays: reported as before (AEGIS-P002) unless
    every array it wraps in this stream was read and at least one was."""
    imports = result.wrapper_imports[first_import:]
    if imports and (result.arrays_unread > unread or result.arrays_read == read):
        for name, where in imports:
            result.add("SUSPICIOUS", f"imports unrecognised global {name}", where, code="unknown_import")


def _step(op, arg, offset: int, stack: list, memo: dict, result: PickleScanResult, location: str):
    """Apply one opcode to the symbolic stack. Strings, bytes, integers, booleans, tuples, imports and the
    results of calls are tracked; everything else is an unknown value.

    Returns a _JoblibArray when the opcode is the BUILD of a joblib array wrapper whose array can be sized:
    joblib reads the array from the bytes that follow (T60)."""
    name = op.name
    where = f"{location}@{offset}"
    if name in STRING_OPS:
        stack.append(arg if isinstance(arg, str) else _UNKNOWN)
        if isinstance(arg, str) and _may_hold_pickle(arg):
            result.nested_pending.append((arg, where))
    elif name in BYTES_OPS:
        stack.append(arg if isinstance(arg, (bytes, bytearray)) else _UNKNOWN)
        if isinstance(arg, (bytes, bytearray)) and _may_hold_pickle(arg):
            result.nested_pending.append((arg, where))
    elif name in INT_OPS:  # read where a value's meaning depends on it (dill's file mode T62, joblib shapes T60)
        stack.append(arg if type(arg) in (int, bool) and abs(arg) < 1 << 63 else _UNKNOWN)
    elif name in ("NEWTRUE", "NEWFALSE"):
        stack.append(name == "NEWTRUE")
    elif name == "EMPTY_TUPLE":
        stack.append(())
    elif name in ("TUPLE1", "TUPLE2", "TUPLE3"):
        items = [_pop(stack) for _ in range(int(name[-1]))]
        stack.append(tuple(reversed(items)))
    elif name == "TUPLE":
        stack.append(tuple(_pop_to_mark(stack)))
    elif name == "MARK":
        stack.append(_MARK)
    elif name == "MEMOIZE":
        memo[len(memo)] = stack[-1] if stack else _UNKNOWN
    elif name in ("PUT", "BINPUT", "LONG_BINPUT"):
        memo[arg] = stack[-1] if stack else _UNKNOWN
    elif name in ("GET", "BINGET", "LONG_BINGET"):
        stack.append(memo.get(arg, _UNKNOWN))
    elif name == "DUP":
        stack.append(stack[-1] if stack else _UNKNOWN)
    elif name in ("GLOBAL", "INST"):
        module, _, attr = str(arg).partition(" ")
        _record(module, attr, result, where)
        imported = _Global(module, attr)
        if name == "INST":
            inst_args = tuple(_pop_to_mark(stack))
            _check_call(imported, inst_args, result, where)
            _push_call(imported, inst_args, stack, result, where)
        else:
            stack.append(imported)
    elif name in ("REDUCE", "NEWOBJ"):
        args, func = _pop(stack), _pop(stack)
        _check_call(func, args, result, where)
        _push_call(func, args, stack, result, where)
    elif name == "NEWOBJ_EX":
        _kwargs, args, func = _pop(stack), _pop(stack), _pop(stack)
        _check_call(func, args, result, where)
        _push_call(func, args, stack, result, where)
    elif name == "OBJ":
        items = _pop_to_mark(stack)
        func = items[0] if items else _UNKNOWN
        _check_call(func, tuple(items[1:]), result, where)
        _push_call(func, tuple(items[1:]), stack, result, where)
    elif name == "BUILD":
        state = _pop(stack)  # the object being built stays on the stack
        target = stack[-1] if stack else None
        if isinstance(target, _Call) and target.detail is not None and target.detail[1] is None:
            target.detail[1] = state  # numpy.dtype state: byte order, item size, flags
        if isinstance(target, _Call) and str(target.func) in JOBLIB_WRAPPERS and isinstance(target.func, _Global):
            array = _joblib_array(state)
            if array is None:
                result.arrays_unread += 1
            return array
        if (built := _receiver(target)) is not None:
            _check_values(built, [state], f"sets the state of a {built} object to", result, where)
    elif name in ("EMPTY_LIST", "EMPTY_DICT", "EMPTY_SET"):
        stack.append(_Container())
    elif name in ("LIST", "DICT", "FROZENSET"):
        container = _Container(items := _pop_to_mark(stack))
        if name == "DICT":
            container.add_pairs(items)
        stack.append(container)
    elif name == "APPEND":
        item = _pop(stack)
        _add_items(stack[-1] if stack else None, [item], result, where)
    elif name == "SETITEM":
        value, key = _pop(stack), _pop(stack)
        _add_items(stack[-1] if stack else None, [key, value], result, where, mapping=True)
    elif name in ("APPENDS", "SETITEMS", "ADDITEMS"):
        items = _pop_to_mark(stack)
        _add_items(stack[-1] if stack else None, items, result, where, mapping=name == "SETITEMS")
    elif name == "STACK_GLOBAL":
        attr_operand, module_operand = _pop(stack), _pop(stack)
        if isinstance(module_operand, str) and isinstance(attr_operand, str):
            _record(module_operand, attr_operand, result, where)
            stack.append(_Global(module_operand, attr_operand))
        else:
            result.add(
                "SUSPICIOUS",
                "STACK_GLOBAL operands could not be resolved statically (obfuscated import)",
                where,
                code="unresolved_import",
            )
            stack.append(_UNKNOWN)
    elif name.startswith("EXT"):
        result.add(
            "SUSPICIOUS",
            f"{name} resolves a global through the copyreg extension registry",
            where,
            code="extension_registry",
        )
        stack.append(_UNKNOWN)
    else:
        before = op.stack_before
        if pickletools.markobject in before:
            _pop_to_mark(stack)
            for _ in range(before.index(pickletools.markobject)):
                _pop(stack)
        else:
            for _ in before:
                _pop(stack)
        for item in op.stack_after:
            stack.append(_MARK if item is pickletools.markobject else _UNKNOWN)


def _scan_pickle_stream(
    data: bytes | mmap.mmap,
    result: PickleScanResult,
    location: str,
    max_pickles: int | None = None,
    report_malformed: bool = True,
    best_effort: bool = False,
) -> int:
    """Scan concatenated pickles in ``data``. Returns the number of complete pickles.

    A malformed opcode is reported, then scanning resumes at the next byte, so a
    payload placed after (or before) a broken region is still seen. A memory map is
    read in place, so large legacy checkpoints are not copied into memory.

    ``best_effort`` scans bytes that are not known to be a pickle: it reports only
    importable globals, never malformed regions.
    """
    if best_effort:
        report_malformed = False
    # A memory map or a remote source has the file methods genops uses (read, readline, seek, tell),
    # so it is read in place: a large checkpoint is not copied, and a remote one is fetched on demand.
    in_place = not isinstance(data, (bytes, bytearray))
    stream: IO[bytes] = cast(IO[bytes], data) if in_place else io.BytesIO(data)
    pos, complete, resyncs = 0, 0, 0
    counts = (len(result.wrapper_imports), result.arrays_unread, result.arrays_read)
    while pos < len(data):
        if max_pickles is not None and complete >= max_pickles:
            break
        stack: list = []
        memo: dict = {}
        stream.seek(pos)
        last_offset = pos - 1
        try:
            finished, resume = False, None
            with _one_pickle(result):
                while not finished:
                    for op, arg, position in pickletools.genops(stream):
                        # genops reports None only for streams without tell(); both stream types have it.
                        offset = last_offset + 1 if position is None else position
                        last_offset = offset
                        array = _step(op, arg, offset, stack, memo, result, location)
                        if op.name == "STOP":
                            finished = True
                            break
                        if array is not None:  # joblib reads an array here; go on after it, as joblib does
                            resume = _read_joblib_array(stream, data, offset + 1, array, result, location)
                            if resume is None:
                                result.arrays_unread += 1
                                stream.seek(offset + 1)  # not held by the file: read every byte, as before
                                continue
                            result.arrays_read += 1
                            stream.seek(resume)
                            last_offset = resume - 1
                            break
                    else:
                        break
                end = stream.tell()
            if not finished:
                break
            _keep_stream(result, f"{location}@{pos}", data, pos, end, best_effort)
            pos = end
            complete += 1
        except Exception as error:
            if resyncs == 0:
                _keep_stream(result, f"{location}@{pos}", data, pos, len(data), best_effort)
            if report_malformed:
                result.add(
                    "SUSPICIOUS",
                    f"malformed pickle stream ({str(error)[:80]}); scanning continued past it",
                    f"{location}@{last_offset + 1}",
                    code="malformed_pickle",
                )
            resyncs += 1
            if resyncs > MAX_RESYNCS:
                if not best_effort:
                    result.add(
                        "SUSPICIOUS",
                        "too many malformed regions; scan stopped early",
                        location,
                        code="malformed_pickle",
                    )
                break
            pos = max(pos + 1, last_offset + 1)
            report_malformed = False  # one report per stream; later errors are resync noise
    _report_wrappers(result, *counts)
    return complete


def _keep_stream(result: PickleScanResult, location: str, data, start: int, end: int, best_effort: bool) -> None:
    if result.streams is not None and not best_effort and len(result.streams) < MAX_KEPT_STREAMS:
        result.streams.append((location, bytes(data[start : min(end, start + MAX_KEPT_STREAM_BYTES)])))


def _is_legacy_torch(data: bytes) -> bool:
    try:
        for op, arg, _ in pickletools.genops(io.BytesIO(data[:64])):
            if op.name in ("LONG1", "LONG4", "LONG", "INT") and arg == LEGACY_TORCH_MAGIC:
                return True
            if op.name == "STOP":
                return False
    except Exception:
        return False
    return False


# --- Containers ----------------------------------------------------------------


def _read_local_entry(data, header_offset: int, method: int, compressed_size: int) -> tuple[bytes, bool]:
    """Read a zip entry from its local header, ignoring flag bits and CRC like miniz does.

    Returns the bytes and whether they were cut at MAX_UNPACKED_BYTES (a possible decompression bomb).
    """
    header = bytes(data[header_offset : header_offset + 30])
    if header[:4] != b"PK\x03\x04":
        raise ValueError("local file header signature missing")
    name_len, extra_len = struct.unpack("<HH", header[26:30])
    start = header_offset + 30 + name_len + extra_len
    raw = bytes(data[start : start + compressed_size])
    if method == zipfile.ZIP_STORED:
        return raw, False
    if method == zipfile.ZIP_DEFLATED:
        inflater = zlib.decompressobj(-15)
        payload = inflater.decompress(raw, MAX_UNPACKED_BYTES)
        return payload, bool(inflater.unconsumed_tail)
    raise ValueError(f"unsupported compression method {method}")


def _report_capped(result: PickleScanResult, where: str) -> None:
    result.add(
        "SUSPICIOUS",
        f"zip entry inflates beyond {MAX_UNPACKED_BYTES >> 20} MiB (possible decompression bomb); "
        "only that much was read and scanned",
        where,
        code="decompression_limit",
    )


def _is_storage(name: str) -> bool:
    """A PyTorch tensor storage entry: raw bytes, never unpickled."""
    lower = name.lower()
    return "/data/" in f"/{lower}" and not lower.endswith((".pkl", ".npy"))


def _zip_entries(data, result: PickleScanResult, label: str) -> Iterator[tuple[str, bytes]]:
    """Every entry of the zip in ``data``. A remote source (``skips_storages``) does not fetch tensor
    storages: they are never unpickled, so only their CRC check is lost."""
    skip_storages = getattr(data, "skips_storages", False)
    try:
        infos = zipfile.ZipFile(io.BytesIO(data) if isinstance(data, bytes) else data).infolist()
    except (zipfile.BadZipFile, OSError, ValueError) as error:
        result.add(
            "SUSPICIOUS",
            f"zip central directory unreadable ({error}); read local headers instead",
            label,
            code="zip_tampered",
        )
        yield from _zip_local_headers(data, result, label)
        return
    for info in infos:
        where = f"{label}:{info.filename}"
        if skip_storages and _is_storage(info.filename):
            continue
        try:
            payload, capped = _read_local_entry(data, info.header_offset, info.compress_type, info.compress_size)
        except Exception as error:
            result.add("SUSPICIOUS", f"zip entry could not be read ({error})", where, code="zip_tampered")
            continue
        if capped:
            _report_capped(result, where)
        if info.flag_bits & 0x1:
            result.add(
                "SUSPICIOUS",
                "zip entry has the encryption flag set; PyTorch ignores it but Python scanners stop (evasion)",
                where,
                code="zip_tampered",
            )
        if not capped and zlib.crc32(payload) & 0xFFFFFFFF != info.CRC:
            result.add(
                "SUSPICIOUS", "zip entry CRC does not match its contents (tampered archive)", where, code="zip_tampered"
            )
        yield info.filename, payload


def _zip_local_headers(data, result: PickleScanResult, label: str) -> Iterator[tuple[str, bytes]]:
    """Fallback when the central directory is damaged: walk local file headers."""
    blob = bytes(data)
    for match in re.finditer(rb"PK\x03\x04", blob):
        start = match.start()
        if start + 30 > len(blob):
            continue
        flags, method = struct.unpack("<HH", blob[start + 6 : start + 10])
        csize, _ = struct.unpack("<II", blob[start + 18 : start + 26])
        name_len, extra_len = struct.unpack("<HH", blob[start + 26 : start + 30])
        name = blob[start + 30 : start + 30 + name_len].decode("utf-8", "replace")
        body = start + 30 + name_len + extra_len
        if csize == 0 and flags & 0x8:
            nxt = re.search(rb"PK\x03\x04|PK\x01\x02", blob[body:])
            csize = nxt.start() if nxt else len(blob) - body
        try:
            payload, capped = _read_local_entry(blob, start, method, csize)
        except Exception as error:
            result.add("SUSPICIOUS", f"zip entry could not be read ({error})", f"{label}:{name}", code="zip_tampered")
            continue
        if capped:
            _report_capped(result, f"{label}:{name}")
        yield name, payload


def _scan_zip(data, result: PickleScanResult, label: str, depth: int) -> None:
    has_payload = False
    for name, payload in _zip_entries(data, result, label):
        where = f"{label}:{name}"
        lower = name.lower()
        if _is_storage(name):
            continue  # PyTorch tensor storage: raw bytes, never unpickled
        if lower.endswith(".pkl"):
            has_payload = True
            _scan_pickle_stream(payload, result, where)
        elif lower.endswith(".npy"):
            has_payload = True
            _scan_npy(payload, result, where)
        elif depth < MAX_NESTING:
            if _scan_bytes(payload, result, where, depth + 1, report_unknown=False):
                has_payload = True
    if not has_payload:
        result.add("SUSPICIOUS", "zip archive contains no pickle or numpy payload", label, code="no_payload")


def _scan_tar(data, result: PickleScanResult, label: str, depth: int) -> None:
    """Legacy torch.save tar: 'pickle' and 'sys_info' are pickles; 'storages' and
    'tensors' start with pickles followed by raw bytes."""
    try:
        archive = tarfile.open(fileobj=io.BytesIO(bytes(data)), mode="r:")  # noqa: SIM115 - closed below
        members = [m for m in archive.getmembers() if m.isfile()]
    except (tarfile.TarError, OSError) as error:
        result.add("SUSPICIOUS", f"tar archive unreadable ({error})", label, code="container_unreadable")
        return
    with archive:
        for member in members:
            handle = archive.extractfile(member)
            if handle is None:
                continue
            payload = handle.read()  # read into memory; nothing is written to disk
            where = f"{label}:{member.name}"
            if member.name in ("pickle", "sys_info"):
                _scan_pickle_stream(payload, result, where)
            elif member.name in ("storages", "tensors"):
                _scan_legacy_member(payload, result, where, member.name)
            elif member.name.lower().endswith(CONFIG_SUFFIXES):
                # A config that names code to build: NeMo's model_config.yaml (T63-T65).
                from aegis.configscan import check_config

                check_config(payload, result, where, member.name)
            elif depth < MAX_NESTING:
                _scan_bytes(payload, result, where, depth + 1, report_unknown=False)


# Bytes per element of the typed storages a legacy tar `storages` member names.
_LEGACY_STORAGE_BYTES = {
    "DoubleStorage": 8,
    "FloatStorage": 4,
    "HalfStorage": 2,
    "BFloat16Storage": 2,
    "LongStorage": 8,
    "IntStorage": 4,
    "ShortStorage": 2,
    "CharStorage": 1,
    "ByteStorage": 1,
    "BoolStorage": 1,
    "ComplexDoubleStorage": 16,
    "ComplexFloatStorage": 8,
    "QInt8Storage": 1,
    "QUInt8Storage": 1,
    "QInt32Storage": 4,
    "QUInt4x2Storage": 1,
    "QUInt2x4Storage": 1,
}
MAX_LEGACY_NDIM = 64


def _scan_one_pickle(data: bytes, start: int, result: PickleScanResult, location: str) -> int | None:
    """Scan the single pickle at ``start``. Its end offset, or None if it is malformed."""
    stream = io.BytesIO(data)
    stream.seek(start)
    stack: list = []
    memo: dict = {}
    offset = start
    try:
        with _one_pickle(result):
            for op, arg, position in pickletools.genops(stream):
                offset = offset if position is None else position
                _step(op, arg, offset, stack, memo, result, location)
                if op.name == "STOP":
                    end = stream.tell()
                    _keep_stream(result, f"{location}@{start}", data, start, end, False)
                    return end
    except Exception:
        return None
    return None


def _legacy_record_end(data: bytes, end: int, kind: str, imported: list[str]) -> int | None:
    """Where the next record starts, after the binary data that follows a record's pickle."""
    if kind == "storages":
        widths = [
            _LEGACY_STORAGE_BYTES[g.rsplit(".", 1)[-1]]
            for g in imported
            if g.rsplit(".", 1)[-1] in _LEGACY_STORAGE_BYTES
        ]
        if not widths:
            return end  # a pickle without a storage type (the storage views) has no data after it
        if end + 8 > len(data):
            return None
        (count,) = struct.unpack_from("<q", data, end)
        following = end + 8 + count * widths[-1]
        return following if count >= 0 and following <= len(data) else None
    if end + 8 > len(data):
        return None
    (ndim,) = struct.unpack_from("<i", data, end)
    if not 0 <= ndim <= MAX_LEGACY_NDIM:
        return None
    following = end + 8 + 16 * ndim + 8  # ndim and padding, sizes and strides, storage offset
    return following if following <= len(data) else None


def _scan_legacy_member(data: bytes, result: PickleScanResult, where: str, kind: str) -> None:
    """Every pickle in a legacy tar `storages` or `tensors` member, read as torch reads it: a count
    pickle, then one pickle per record with binary data after it, which is skipped by its stated size
    so tensor bytes are never parsed as opcodes. A member that cannot be walked is reported, and the
    rest of it is still scanned for imports."""
    position: int | None = _scan_one_pickle(data, 0, result, where)
    failed_at = 0
    while position is not None and position < len(data):
        failed_at = position
        seen = len(result.globals_seen)
        end = _scan_one_pickle(data, position, result, where)
        position = None if end is None else _legacy_record_end(data, end, kind, result.globals_seen[seen:])
        if end is not None and position is None:
            failed_at = end
    if position is None:
        result.add(
            "SUSPICIOUS",
            f"legacy `{kind}` member could not be read record by record; the rest was scanned for imports",
            f"{where}@{failed_at}",
            code="malformed_pickle",
        )
        _scan_pickle_stream(data[failed_at:], result, f"{where}[from byte {failed_at}]", best_effort=True)


def _scan_7z(data, result: PickleScanResult, label: str, depth: int) -> None:
    result.add(
        "SUSPICIOUS",
        "7z archive: PyTorch does not load 7z, so the file was repackaged (seen in nullifAI)",
        label,
        code="archive_7z",
    )
    try:
        import py7zr
    except ImportError:
        result.add("SUSPICIOUS", "7z contents not inspected: install py7zr to scan inside", label, code="archive_7z")
        return
    try:
        with py7zr.SevenZipFile(io.BytesIO(bytes(data)), mode="r") as archive:
            unpacked = sum(f.uncompressed or 0 for f in archive.list())
            if unpacked > MAX_7Z_UNPACKED_BYTES:
                result.add(
                    "SUSPICIOUS", f"7z archive unpacks to {unpacked} bytes; not inspected", label, code="archive_7z"
                )
                return
            entries = _read_7z(archive)
    except Exception as error:
        result.add("SUSPICIOUS", f"7z archive unreadable ({error})", label, code="container_unreadable")
        return
    for name, payload in entries.items():
        where = f"{label}:{name}"
        if name.lower().endswith(".pkl"):
            _scan_pickle_stream(payload, result, where)
        elif depth < MAX_NESTING:
            _scan_bytes(payload, result, where, depth + 1, report_unknown=False)


def _read_7z(archive) -> dict:
    """Read every 7z member into memory (py7zr's API differs across versions)."""
    if hasattr(archive, "readall"):
        return {name: handle.read() for name, handle in archive.readall().items()}
    import py7zr

    factory = py7zr.io.BytesIOFactory(limit=MAX_7Z_UNPACKED_BYTES)
    # Extracts into in-memory buffers capped at MAX_7Z_UNPACKED_BYTES; nothing is written to disk.
    archive.extractall(factory=factory)  # noqa: S202
    return {name: buffer.read() for name, buffer in factory.products.items()}


def _scan_npy(data, result: PickleScanResult, label: str) -> None:
    """A .npy with object dtype carries a pickle after its header."""
    blob = bytes(data)
    try:
        major = blob[6]
        if major == 1:
            (header_len,) = struct.unpack("<H", blob[8:10])
            start = 10
        else:
            (header_len,) = struct.unpack("<I", blob[8:12])
            start = 12
        header = ast.literal_eval(blob[start : start + header_len].decode("latin-1"))
        descr = str(header.get("descr", ""))
    except Exception as error:
        result.add("SUSPICIOUS", f"malformed .npy header ({error})", label, code="malformed_npy")
        return
    if "O" in descr:
        result.add("SUSPICIOUS", "object-dtype numpy array: loading it requires unpickling", label, code="npy_object")
        _scan_pickle_stream(blob[start + header_len :], result, f"{label}[object data]")


class _Decompressed(io.BytesIO):
    """Decompressed bytes, read in place like a memory map (``len``, slicing, file reads), so the pickle
    scanner does not copy them."""

    def __len__(self) -> int:
        return self.getbuffer().nbytes

    def __getitem__(self, key: slice | int) -> bytes | int:
        item = self.getbuffer()[key]
        return item if isinstance(item, int) else bytes(item)

    def __bytes__(self) -> bytes:
        return self.getvalue()


def _zero_from(data, first: bytes, pos: int) -> bool:
    """True when ``first`` and every byte of ``data`` from ``pos`` are zero (padding after a stream)."""
    if first.strip(b"\x00"):
        return False
    while pos < len(data):
        chunk = bytes(data[pos : pos + COMPRESSED_CHUNK_BYTES])
        if chunk.strip(b"\x00"):
            return False
        pos += len(chunk)
    return True


def _decompress(data, kind: str, start: int, budget: int) -> tuple[_Decompressed, str]:
    """Decompress ``data[start:]``, concatenated streams included, as the loaders read them.

    Returns at most ``budget`` bytes and "" or what ended the read early: "budget", "streams" (more than
    MAX_COMPRESSED_STREAMS), "truncated", "trailing" (bytes after a stream that start no other) or
    "damaged: <error>". Input is read in chunks, so neither the size nor the number of streams can make it
    copy more than a chunk per stream.
    """
    out = _Decompressed()
    pos, feed, streams = start, b"", 0
    while True:
        if not feed:
            feed = bytes(data[pos : pos + COMPRESSED_CHUNK_BYTES])
            pos += len(feed)
        if streams and (not feed or _zero_from(data, feed, pos)):
            return out, ""
        if not feed:
            return out, "truncated"
        if streams >= MAX_COMPRESSED_STREAMS:
            return out, "streams"
        decompressor = _new_decompressor(kind)
        streams += 1
        produced = 0
        while True:
            room = budget - out.tell()
            try:
                piece = decompressor.decompress(feed, room + 1)
            except _DECOMPRESS_ERRORS as error:
                return out, "trailing" if streams > 1 and not produced else f"damaged: {error}"
            out.write(piece)
            produced += len(piece)
            if out.tell() > budget:
                out.truncate(budget)
                return out, "budget"
            if decompressor.eof:
                feed = decompressor.unused_data
                break
            feed = getattr(decompressor, "unconsumed_tail", b"")
            if not feed and getattr(decompressor, "needs_input", True):
                feed = bytes(data[pos : pos + COMPRESSED_CHUNK_BYTES])
                pos += len(feed)
                if not feed:
                    return out, "truncated"


def _scan_compressed(data, result: PickleScanResult, label: str, depth: int, kind: str) -> None:
    """Decompress a compressed pickle (or archive) within the file's budget and scan what it holds (T58).
    Whatever is not read, past the budget, the stream limit, a cut or damage, is reported (T59)."""
    where = f"{label}[{kind}]"
    if kind == "lz4":
        result.add(
            "SUSPICIOUS",
            "compressed with lz4 (joblib writes it when the lz4 package is installed), which Python's standard "
            "library cannot read: the pickle inside was not scanned",
            label,
            code="compression_unavailable",
        )
        return
    if depth >= MAX_NESTING:
        result.add(
            "SUSPICIOUS",
            f"{kind} data nested more than {MAX_NESTING} containers deep: not scanned",
            where,
            code="container_unreadable",
        )
        return
    _, start = _compressed_start(bytes(data[:64]))
    payload, stop = _decompress(data, kind, start, max(0, MAX_DECOMPRESSED_BYTES - result.decompressed_bytes))
    result.decompressed_bytes += len(payload)
    if stop == "budget":
        result.add(
            "SUSPICIOUS",
            f"{kind} data inflates past the {MAX_DECOMPRESSED_BYTES >> 20} MiB decompression budget of a file "
            f"(possible decompression bomb): {len(payload):,} bytes were scanned, the rest was not scanned",
            where,
            code="decompression_limit",
        )
    elif stop == "streams":
        result.add(
            "SUSPICIOUS",
            f"more than {MAX_COMPRESSED_STREAMS} concatenated {kind} streams: the rest was not scanned",
            where,
            code="decompression_limit",
        )
    elif stop:
        problem = {
            "truncated": f"{kind} stream is truncated",
            "trailing": f"bytes after the compressed stream are not a {kind} stream",
        }.get(stop, f"{kind} stream is damaged ({stop.removeprefix('damaged: ')[:80]})")
        result.add(
            "SUSPICIOUS",
            f"{problem}; the {len(payload):,} bytes decompressed before it were scanned",
            where,
            code="container_unreadable",
        )
    if len(payload):
        _scan_bytes(payload, result, where, depth + 1)
    elif not stop:
        result.add("SUSPICIOUS", f"{kind} stream holds no data", where, code="unknown_format")


def _scan_bytes(data, result: PickleScanResult, label: str, depth: int, report_unknown: bool = True) -> bool:
    """Route ``data`` by magic bytes. Returns True when a payload container was recognised."""
    fmt = detect_format(data)
    if depth == 0:
        result.format = fmt
    if fmt == "pickle":
        if _is_legacy_torch(bytes(data[:64])):
            if depth == 0:
                result.format = "pytorch-legacy"
            _scan_pickle_stream(data, result, label, max_pickles=LEGACY_TORCH_PICKLES)
        else:
            _scan_pickle_stream(data, result, label)
        return True
    if fmt == "zip":
        _scan_zip(data, result, label, depth)
        return True
    if fmt == "tar":
        _scan_tar(data, result, label, depth)
        return True
    if fmt == "7z":
        _scan_7z(data, result, label, depth)
        return True
    if fmt == "npy":
        _scan_npy(data, result, label)
        return True
    if fmt in COMPRESSED_FORMATS:
        _scan_compressed(data, result, label, depth, fmt)
        return True
    if fmt == "safetensors":
        return False  # handled by the safetensors scanner; contains no pickle
    if bytes(data[:2]) == b"\x1f\x8b" and _gzip_breaks_after_start(data):
        result.add(
            "SUSPICIOUS",
            "gzip stream unreadable: its first bytes decompress but the rest is damaged, so what it holds "
            "was not scanned",
            label,
            code="container_unreadable",
        )
        return True
    if depth == 0:
        from aegis.configscan import scan_json_config

        if scan_json_config(data, result, label):
            result.format = "json"
            return True
    if report_unknown:
        result.add(
            "SUSPICIOUS",
            "unrecognised file format: not a pickle, PyTorch zip or tar, numpy, 7z or safetensors file",
            label,
            code="unknown_format",
        )
        # The classifier is not the only gate: a malformed protocol-0 payload may not be
        # recognised as a pickle, so unknown bytes still get an opcode scan for imports.
        _scan_pickle_stream(bytes(data[:BEST_EFFORT_BYTES]), result, label, best_effort=True)
    return False


def detect_file_format(path: str | Path) -> str:
    """Format of the file at ``path``, read from its first 64 KiB and its size."""
    path = Path(path)
    size = path.stat().st_size
    with open(path, "rb") as handle:
        prefix = handle.read(65536)
    return detect_format(prefix, total_size=size) if prefix else "unknown"


def scan_pickle_source(source, label: str) -> PickleScanResult:
    """Scan a random-access source (``len``, slicing and file reads, such as ``aegis.hub.RemoteFile``).

    A read the source cannot serve stops the scan with a finding, so a partly read file is never
    reported without one.
    """
    result = PickleScanResult(path=label)
    try:
        if len(source) == 0:
            result.add("SUSPICIOUS", "empty file", label, code="unknown_format")
            return result
        _scan_bytes(source, result, label, depth=0)
    except SourceReadStopped as stopped:
        result.add("SUSPICIOUS", stopped.message, label, code=stopped.code)
    return result


def scan_pickle_file(path: str | Path, keep_streams: bool = False) -> PickleScanResult:
    """Scan a model file without loading it. The format is taken from its bytes.

    ``keep_streams`` copies each pickle stream into ``result.streams`` for the optional engines.
    """
    path = Path(path)
    result = PickleScanResult(path=str(path), streams=[] if keep_streams else None)
    with open(path, "rb") as handle:
        if path.stat().st_size == 0:
            result.add("SUSPICIOUS", "empty file", path.name, code="unknown_format")
            return result
        with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
            _scan_bytes(data, result, path.name, depth=0)
    return result

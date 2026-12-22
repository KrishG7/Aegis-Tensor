"""Say what pickled Python bytecode does, without running or unmarshalling it (T61, F3, decision 36).

dill and cloudpickle store a function as a code object: its bytecode, constants and names. The scan already
reports one (AEGIS-P025) and judges it by the names it uses. This module reads the instructions as well, so
the finding can say what the function would do once called: `os.system('touch x')`, `open('/etc/hosts', 'a')`,
`getattr(__import__('os'), 'system')(...)`.

Nothing is executed and no code object is built: the bytecode is plain bytes read with the opcode table of
each CPython version (aegis/opcodes.py, from CPython's source), and marshalled code is read by the small
reader below, never by `marshal.loads`. The instructions are followed on a symbolic stack that knows
constants, names, imports, attributes, local variables, string concatenation and slicing of constants, and
calls. Any instruction it does not model empties the stack, so what follows is described with less detail,
never wrongly; jumps are not followed. A pickle does not say which Python wrote it, so every version whose
table decodes the bytecode cleanly is tried, and the calls are reported only when all of them agree.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Any

from aegis.opcodes import COMMON_CONSTANTS, OPCODES

# The fields after co_code in the argument layouts dill, cloudpickle and types.CodeType use: 9 for
# Python 3.8 to 3.10, 11 from 3.11 (13 in dill's layout for the 3.11 alphas).
FAMILIES = {
    9: ("3.8", "3.9", "3.10"),
    11: ("3.11", "3.12", "3.13", "3.14", "3.15"),
    13: ("3.11",),
}
MAX_CODE_BYTES = 1 << 20
MAX_CALLS = 8
MAX_TEXT = 160
MAX_CONST_LEN = 4096
MAX_MARSHAL_DEPTH = 64
MAX_MARSHAL_ITEMS = 1 << 20

_PLAIN = (type(None), bool, int, float, complex, str, bytes)
# Instructions with no effect on the stack this reader keeps.
_NO_EFFECT = frozenset(
    {
        "NOP",
        "RESUME",
        "PRECALL",
        "NOT_TAKEN",
        "COPY_FREE_VARS",
        "MAKE_CELL",
        "EXTENDED_ARG",
        "CACHE",
        "SETUP_ANNOTATIONS",
    }
)
_RESETS = frozenset(
    {"RETURN_VALUE", "RETURN_CONST", "RAISE_VARARGS", "RERAISE", "JUMP_FORWARD", "JUMP_ABSOLUTE", "JUMP_BACKWARD",
     "JUMP_BACKWARD_NO_INTERRUPT", "JUMP", "JUMP_NO_INTERRUPT", "JUMP_IF_TRUE_OR_POP", "JUMP_IF_FALSE_OR_POP"}
)  # fmt: skip
_POP_ONE = frozenset({"POP_TOP", "IMPORT_STAR", "PRINT_EXPR", "YIELD_VALUE", "POP_ITER"})
_UNARY = frozenset(
    {"UNARY_POSITIVE", "UNARY_NEGATIVE", "UNARY_NOT", "UNARY_INVERT", "TO_BOOL", "GET_ITER", "GET_LEN",
     "FORMAT_SIMPLE", "CALL_INTRINSIC_1", "GET_AWAITABLE", "GET_YIELD_FROM_ITER", "LIST_TO_TUPLE"}
)  # fmt: skip
_BINARY = frozenset({"COMPARE_OP", "IS_OP", "CONTAINS_OP", "FORMAT_WITH_SPEC", "CALL_INTRINSIC_2"})
# BINARY_OP arguments: + and += (0 and 13 in every version), and subscript (26, from 3.14).
NB_ADD, NB_INPLACE_ADD, NB_SUBSCR = 0, 13, 26


class _Marker:
    def __init__(self, text: str) -> None:
        self.text = text

    def __repr__(self) -> str:
        return self.text


UNKNOWN = _Marker("…")
NULL = _Marker("NULL")


@dataclass(frozen=True)
class Const:
    value: Any


@dataclass(frozen=True)
class Ref:
    """A name the code reaches: a global, builtin, imported module or attribute (`os.system`). An attribute
    of a call's result keeps that call as its origin."""

    text: str
    origin: object = field(default=None, compare=False)


@dataclass(frozen=True)
class Seq:
    """A list, tuple or set display with items that are not all constants."""

    kind: str
    items: tuple


@dataclass(frozen=True)
class Result:
    callee: object
    args: tuple
    kwargs: tuple


@dataclass
class Code:
    """The parts of a code object the description needs, as the scan read them."""

    code: bytes
    consts: tuple
    names: tuple
    versions: tuple[str, ...]
    nested: list[Code] = field(default_factory=list)
    # The names LOAD_DEREF indexes: cellvars then freevars up to 3.10, all locals then cells from 3.11.
    cells: tuple = ()


@dataclass(frozen=True)
class Description:
    versions: tuple[str, ...]
    imports: tuple[str, ...]
    calls: tuple[str, ...]

    def text(self) -> str:
        if not self.imports and not self.calls:
            return ""
        shown = list(self.calls[:MAX_CALLS])
        if len(self.calls) > MAX_CALLS:
            shown.append(f"{len(self.calls) - MAX_CALLS} more")
        parts = []
        if self.imports:
            parts.append("imports " + ", ".join(_safe_name(name) for name in self.imports))
        if shown:
            parts.append("calls " + ", ".join(shown))
        return " and ".join(parts)

    def python(self) -> str:
        if len(self.versions) == 1:
            return f"Python {self.versions[0]}"
        return f"Python {self.versions[0]} to {self.versions[-1]}"


# --- Instructions -------------------------------------------------------------------------------------


def _key(version: str) -> tuple[int, int]:
    major, minor = version.split(".")
    return int(major), int(minor)


def instructions(code: bytes, version: str) -> list[tuple[str, int]] | None:
    """(opname, argument) of each instruction under one version's table, or None if it does not decode."""
    if len(code) % 2 or len(code) > MAX_CODE_BYTES:
        return None
    by_number = {number: name for name, number in OPCODES[version].items()}
    caches = _key(version) >= (3, 11)
    extended = 0
    out = []
    for index in range(0, len(code), 2):
        number, arg = code[index], code[index + 1] | extended
        name = by_number.get(number)
        if name is None:
            return None
        if name == "EXTENDED_ARG":
            extended = arg << 8
            continue
        extended = 0
        if name == "CACHE" and caches:
            continue
        out.append((name, arg))
    return out


def _arg_index(name: str, arg: int, version: tuple[int, int]) -> int:
    """The index into co_names an instruction uses: some versions keep flags in its low bits."""
    if name == "LOAD_GLOBAL" and version >= (3, 11):
        return arg >> 1
    if name in ("LOAD_ATTR", "LOAD_SUPER_ATTR") and version >= (3, 12):
        return arg >> (2 if name == "LOAD_SUPER_ATTR" else 1)
    if name == "IMPORT_NAME" and version >= (3, 15):
        return arg >> 2
    return arg


_NAME_OPS = frozenset(
    {"LOAD_GLOBAL", "LOAD_NAME", "STORE_NAME", "STORE_GLOBAL", "DELETE_NAME", "DELETE_GLOBAL", "LOAD_ATTR",
     "STORE_ATTR", "DELETE_ATTR", "LOAD_METHOD", "IMPORT_NAME", "IMPORT_FROM", "LOAD_SUPER_ATTR",
     "LOAD_FROM_DICT_OR_GLOBALS"}
)  # fmt: skip


# CPython ends every code object with one of these (a return, a re-raise in an exception handler, a jump).
_TERMINATORS = frozenset(
    {"RETURN_VALUE", "RETURN_CONST", "RERAISE", "RAISE_VARARGS", "JUMP_BACKWARD", "JUMP_BACKWARD_NO_INTERRUPT",
     "JUMP_ABSOLUTE", "JUMP_FORWARD", "JUMP", "JUMP_NO_INTERRUPT"}
)  # fmt: skip


def _valid(steps: list[tuple[str, int]], code: Code, version: str) -> bool:
    """Every index an instruction takes into co_names or co_consts is in range, the code ends as CPython
    ends code, and 3.11+ code starts with RESUME (after the cell set-up instructions)."""
    key = _key(version)
    if not steps or steps[-1][0] not in _TERMINATORS:
        return False
    for name, arg in steps:
        if name in _NAME_OPS and _arg_index(name, arg, key) >= len(code.names):
            return False
        if name in ("LOAD_CONST", "RETURN_CONST", "KW_NAMES") and arg >= len(code.consts):
            return False
        if name == "LOAD_COMMON_CONSTANT" and arg >= len(COMMON_CONSTANTS.get(version, ())):
            return False
    if key >= (3, 11):
        head = [name for name, _ in steps[:4] if name not in ("COPY_FREE_VARS", "MAKE_CELL")]
        if not head or head[0] != "RESUME":
            return False
    return True


# --- Following the stack ------------------------------------------------------------------------------


def _plain(value: object) -> bool:
    if isinstance(value, _PLAIN):
        return True
    if isinstance(value, (tuple, frozenset, list)):
        return all(_plain(v) for v in value)
    if isinstance(value, dict):
        return all(_plain(k) and _plain(v) for k, v in value.items())
    return isinstance(value, slice)


def _v(item: Any) -> Any:
    """The value of a Const the caller has checked."""
    return item.value


def _const(value: object) -> object:
    return Const(value) if _plain(value) else UNKNOWN


def _small(value: object) -> bool:
    return not isinstance(value, (str, bytes, tuple, list)) or len(value) <= MAX_CONST_LEN


def _attr(obj: object, name: str) -> object:
    if isinstance(obj, Ref):
        return Ref(f"{obj.text}.{name}")
    if isinstance(obj, Result | Const | Seq):
        return Ref(f"{render(obj)}.{name}", origin=obj)
    return Ref(f"….{name}")


def _safe_name(text: str) -> str:
    """A dotted name as written, or its repr when a part is not an identifier: names come from the file."""
    head, _, tail = text.rpartition(").") if ")." in text else ("", "", text)
    parts = tail.split(".")
    if all(p.isidentifier() or p == "…" for p in parts):
        return text
    return f"{head}).{tail!r}" if head else repr(text)


def _clip(text: str) -> str:
    return text if len(text) <= MAX_TEXT else text[: MAX_TEXT - 1] + "…"


def render(value: object) -> str:
    if isinstance(value, Const):
        return _clip(repr(value.value))
    if isinstance(value, Ref):
        return _safe_name(value.text)
    if isinstance(value, Seq):
        inner = ", ".join(render(v) for v in value.items)
        return {"list": f"[{inner}]", "set": f"{{{inner}}}"}.get(value.kind, f"({inner})")
    if isinstance(value, Result):
        if render(value.callee).startswith("…"):
            return "…"
        args = [render(a) for a in value.args] + [f"{k}={render(v)}" for k, v in value.kwargs]
        return _clip(f"{render(value.callee)}({', '.join(args)})")
    return "…"


class _Machine:
    def __init__(self, code: Code, version: str) -> None:
        self.code, self.version, self.key = code, version, _key(version)
        self.stack: list[object] = []
        self.variables: dict[tuple[str, object], object] = {}
        self.kwnames: tuple = ()
        self.imports: list[str] = []
        self.results: list[Result] = []
        # Pops from an empty stack and instructions not modelled: a reading under the wrong version's table
        # gets more of them, which is how versions that both decode are told apart.
        self.anomalies = 0

    def pop(self, count: int = 1) -> list[object]:
        missing = max(0, count - len(self.stack))
        self.anomalies += missing
        taken = [self.stack.pop() for _ in range(count - missing)] + [UNKNOWN] * missing
        return taken[::-1]

    def calls(self) -> tuple[str, ...]:
        """The calls not already shown inside another one (as its callee, an argument or an attribute owner)."""
        inner: set[int] = set()

        def mark(value: object) -> None:
            if isinstance(value, Result):
                for part in (value.callee, *value.args, *(v for _, v in value.kwargs)):
                    if isinstance(part, Result):
                        inner.add(id(part))
                    mark(part)
            elif isinstance(value, Ref) and isinstance(value.origin, Result):
                inner.add(id(value.origin))
                mark(value.origin)
            elif isinstance(value, Seq):
                for item in value.items:
                    if isinstance(item, Result):
                        inner.add(id(item))
                    mark(item)

        for result in self.results:
            mark(result)
        texts: list[str] = []
        for result in self.results:
            text = render(result)
            if id(result) not in inner and text != "…" and text not in texts:
                texts.append(text)
        return tuple(texts)

    def push(self, *values: object) -> None:
        self.stack.extend(values)

    def call(self, callee: object, args: list[object], kwnames: tuple = ()) -> None:
        split = len(args) - len(kwnames)
        kwargs = tuple(zip(kwnames, args[split:], strict=True)) if kwnames and split >= 0 else ()
        result = Result(callee, tuple(args[:split] if kwargs else args), kwargs)
        self.results.append(result)
        self.push(result)

    def _callee(self, pair: list[object]) -> object:
        """The callable of the two slots under a 3.11+ call: one is NULL (or self) when the other is it."""
        first, second = pair
        if first is NULL:
            return second
        return first

    def _kwnames(self, value: object) -> tuple:
        if isinstance(value, Const) and isinstance(value.value, tuple):
            return tuple(str(k) for k in value.value)
        return ()

    def _binary(self, op: int | None, left: object, right: object) -> object:
        if not (isinstance(left, Const) and isinstance(right, Const)):
            return UNKNOWN
        a, b = left.value, right.value
        try:
            if op in (NB_ADD, NB_INPLACE_ADD) and type(a) is type(b) and isinstance(a, str | bytes | tuple):
                value = a + b
            elif op == NB_SUBSCR and isinstance(a, str | bytes | tuple) and isinstance(b, int | slice):
                value = a[b]
            else:
                return UNKNOWN
        except (IndexError, TypeError, ValueError):
            return UNKNOWN
        return Const(value) if _small(value) else UNKNOWN

    def _sequence(self, kind: str, items: list[object]) -> object:
        if all(isinstance(i, Const) for i in items):
            values = [_v(i) for i in items]
            return Const({"list": values, "tuple": tuple(values)}.get(kind, values))
        return Seq(kind, tuple(items))

    def _name(self, name: str, arg: int) -> str:
        return self.code.names[_arg_index(name, arg, self.key)]

    def _load(self, key: tuple[str, object]) -> object:
        return self.variables.get(key, UNKNOWN)

    def _local(self, arg: int) -> tuple[str, object]:
        return ("fast", arg)

    def _cell(self, arg: int) -> tuple[str, object]:
        return ("fast", arg) if self.key >= (3, 11) else ("cell", arg)

    def step(self, name: str, arg: int) -> None:
        key = self.key
        if name in _NO_EFFECT:
            return
        if name in _RESETS:
            if name == "RETURN_VALUE" and len(self.stack) != 1:
                self.anomalies += 1
            self.stack.clear()
        elif name in _POP_ONE or name.startswith("POP_JUMP_"):
            self.pop()
        elif name == "PUSH_NULL":
            self.push(NULL)
        elif name == "KW_NAMES":
            self.kwnames = self._kwnames(_const(self.code.consts[arg]))
        elif name == "LOAD_CONST":
            self.push(_const(self.code.consts[arg]))
        elif name == "LOAD_SMALL_INT":
            self.push(Const(arg))
        elif name == "LOAD_COMMON_CONSTANT":
            item = COMMON_CONSTANTS[self.version][arg]
            self.push(Const(item["value"]) if isinstance(item, dict) else Ref(item))
        elif name in ("LOAD_GLOBAL", "LOAD_NAME", "LOAD_FROM_DICT_OR_GLOBALS"):
            if name == "LOAD_FROM_DICT_OR_GLOBALS":
                self.pop()
            text = self._name(name, arg)
            value = self.variables.get(("name", text), Ref(text))
            pushes_null = name == "LOAD_GLOBAL" and key >= (3, 11) and arg & 1
            if pushes_null and key < (3, 13):
                self.push(NULL)
            self.push(value)
            if pushes_null and key >= (3, 13):
                self.push(NULL)
        elif name in ("STORE_NAME", "STORE_GLOBAL"):
            (value,) = self.pop()
            self.variables[("name", self._name(name, arg))] = value
        elif name in ("LOAD_FAST", "LOAD_FAST_CHECK", "LOAD_FAST_AND_CLEAR", "LOAD_FAST_BORROW"):
            self.push(self._load(self._local(arg)))
        elif name in ("LOAD_FAST_LOAD_FAST", "LOAD_FAST_BORROW_LOAD_FAST_BORROW"):
            self.push(self._load(self._local(arg >> 4)), self._load(self._local(arg & 15)))
        elif name == "STORE_FAST":
            (self.variables[self._local(arg)],) = self.pop()
        elif name == "STORE_FAST_LOAD_FAST":
            (self.variables[self._local(arg >> 4)],) = self.pop()
            self.push(self._load(self._local(arg & 15)))
        elif name == "STORE_FAST_STORE_FAST":
            (self.variables[self._local(arg >> 4)],) = self.pop()
            (self.variables[self._local(arg & 15)],) = self.pop()
        elif name in ("LOAD_DEREF", "LOAD_CLOSURE", "LOAD_CLASSDEREF"):
            cell = self._cell(arg)
            known = arg < len(self.code.cells) and isinstance(self.code.cells[arg], str)
            self.push(self.variables.get(cell, Ref(self.code.cells[arg]) if known else UNKNOWN))
        elif name == "STORE_DEREF":
            (self.variables[self._cell(arg)],) = self.pop()
        elif name in ("LOAD_ATTR", "LOAD_METHOD"):
            (obj,) = self.pop()
            self.push(_attr(obj, self._name(name, arg)))
            if name == "LOAD_METHOD" or (key >= (3, 12) and arg & 1):
                self.push(NULL)
        elif name == "IMPORT_NAME":
            _, fromlist = self.pop(2)
            module = self._name(name, arg)
            if module not in self.imports:
                self.imports.append(module)
            wants_names = isinstance(fromlist, Const) and fromlist.value is not None
            self.push(Ref(module if wants_names else module.split(".")[0]))
        elif name == "IMPORT_FROM":
            owner = self.stack[-1] if self.stack else UNKNOWN
            self.push(_attr(owner, self._name(name, arg)))
        elif name in ("BUILD_TUPLE", "BUILD_LIST", "BUILD_SET"):
            kind = name.removeprefix("BUILD_").lower()
            self.push(self._sequence(kind, self.pop(arg)))
        elif name in ("LIST_EXTEND", "SET_UPDATE", "LIST_APPEND", "SET_ADD"):
            (item,) = self.pop()
            target = self.stack[-arg] if 0 < arg <= len(self.stack) else UNKNOWN
            if isinstance(target, Const) and isinstance(target.value, list) and isinstance(item, Const):
                extended = [*target.value, *(item.value if name == "LIST_EXTEND" else [item.value])]
                self.stack[-arg] = Const(extended) if _small(extended) else UNKNOWN
            elif 0 < arg <= len(self.stack):
                self.stack[-arg] = UNKNOWN
        elif name == "BUILD_MAP":
            items = self.pop(2 * arg)
            pairs = list(zip(items[::2], items[1::2], strict=True))
            if all(isinstance(k, Const) and isinstance(v, Const) for k, v in pairs):
                self.push(Const({_v(k): _v(v) for k, v in pairs}))
            else:
                self.push(UNKNOWN)
        elif name == "BUILD_CONST_KEY_MAP":
            (keys,) = self.pop()
            values = self.pop(arg)
            if isinstance(keys, Const) and isinstance(keys.value, tuple) and all(isinstance(v, Const) for v in values):
                self.push(Const(dict(zip(keys.value, [_v(v) for v in values], strict=False))))
            else:
                self.push(UNKNOWN)
        elif name == "BUILD_SLICE":
            parts = self.pop(arg)
            if all(isinstance(p, Const) and (p.value is None or isinstance(p.value, int)) for p in parts):
                self.push(Const(slice(*[_v(p) for p in parts])))
            else:
                self.push(UNKNOWN)
        elif name == "BUILD_STRING":
            parts = self.pop(arg)
            if all(isinstance(p, Const) and isinstance(p.value, str) for p in parts):
                self.push(Const("".join(_v(p) for p in parts)))
            else:
                self.push(UNKNOWN)
        elif name == "BINARY_SUBSCR":
            left, right = self.pop(2)
            self.push(self._binary(NB_SUBSCR, left, right))
        elif name == "BINARY_SLICE":
            obj, start, stop = self.pop(3)
            if isinstance(start, Const) and isinstance(stop, Const):
                self.push(self._binary(NB_SUBSCR, obj, Const(slice(start.value, stop.value))))
            else:
                self.push(UNKNOWN)
        elif name in ("BINARY_ADD", "INPLACE_ADD"):
            left, right = self.pop(2)
            self.push(self._binary(NB_ADD, left, right))
        elif name == "BINARY_OP":
            left, right = self.pop(2)
            self.push(self._binary(arg, left, right))
        elif name.startswith(("BINARY_", "INPLACE_")) or name in _BINARY:
            self.pop(2)
            self.push(UNKNOWN)
        elif name in _UNARY:
            self.pop()
            self.push(UNKNOWN)
        elif name == "FORMAT_VALUE":
            self.pop(2 if arg & 4 else 1)
            self.push(UNKNOWN)
        elif name == "DUP_TOP":
            self.push(self.stack[-1] if self.stack else UNKNOWN)
        elif name == "COPY":
            self.push(self.stack[-arg] if 0 < arg <= len(self.stack) else UNKNOWN)
        elif name == "SWAP":
            if 1 < arg <= len(self.stack):
                self.stack[-1], self.stack[-arg] = self.stack[-arg], self.stack[-1]
            else:
                self.stack.clear()
        elif name in ("ROT_TWO", "ROT_THREE", "ROT_FOUR"):
            count = {"ROT_TWO": 2, "ROT_THREE": 3, "ROT_FOUR": 4}[name]
            items = self.pop(count)
            self.push(items[-1], *items[:-1])
        elif name == "CALL_FUNCTION":
            args = self.pop(arg)
            (callee,) = self.pop()
            self.call(callee, args)
        elif name == "CALL_FUNCTION_KW":
            (names,) = self.pop()
            args = self.pop(arg)
            (callee,) = self.pop()
            self.call(callee, args, self._kwnames(names))
        elif name == "CALL_METHOD":
            args = self.pop(arg)
            self.call(self._callee(self.pop(2)), args)
        elif name == "CALL":
            args = self.pop(arg)
            kwnames, self.kwnames = self.kwnames, ()
            self.call(self._callee(self.pop(2)), args, kwnames)
        elif name == "CALL_KW":
            (names,) = self.pop()
            args = self.pop(arg)
            self.call(self._callee(self.pop(2)), args, self._kwnames(names))
        elif name == "CALL_FUNCTION_EX":
            if key >= (3, 14) or arg & 1:
                self.pop()
            (star,) = self.pop()
            callee = self._callee(self.pop(2)) if key >= (3, 11) else self.pop()[0]
            spread = list(star.value) if isinstance(star, Const) and isinstance(star.value, tuple | list) else [star]
            self.call(callee, spread)
        elif name == "MAKE_FUNCTION":
            extra = bin(arg & 0x0F).count("1") if key < (3, 13) else 0
            self.pop(1 + extra + (1 if key < (3, 11) else 0))
            self.push(UNKNOWN)
        elif name == "SET_FUNCTION_ATTRIBUTE":
            self.pop(2)
            self.push(UNKNOWN)
        else:
            self.anomalies += 1
            self.stack.clear()


def _follow(code: Code, version: str) -> tuple[int, tuple[str, ...], tuple[str, ...]] | None:
    steps = instructions(code.code, version)
    if steps is None or not _valid(steps, code, version):
        return None
    machine = _Machine(code, version)
    for name, arg in steps:
        machine.step(name, arg)
    return machine.anomalies, tuple(machine.imports), machine.calls()


def describe(code: Code) -> Description | None:
    """What the code imports and calls, read statically; None when no candidate version decodes it or
    the versions that do disagree. Nested code objects (inner functions) are read with the same version."""
    readings: dict[str, tuple[int, tuple[str, ...], tuple[str, ...]]] = {}
    for version in code.versions:
        parts = [_follow(c, version) for c in _walk(code)]
        if parts[0] is not None:
            anomalies, imports, calls = 0, list[str](), list[str]()
            for part in parts:
                if part is None:
                    anomalies += 1
                    continue
                anomalies += part[0]
                imports.extend(x for x in part[1] if x not in imports)
                calls.extend(x for x in part[2] if x not in calls)
            readings[version] = (anomalies, tuple(imports), tuple(calls))
    if not readings:
        return None
    fewest = min(r[0] for r in readings.values())
    best = {v: r[1:] for v, r in readings.items() if r[0] == fewest}
    if len(set(best.values())) != 1:
        return None
    chosen = next(iter(best.values()))
    # Every version that reads it the same way, also with more anomalies, is named.
    return Description(tuple(v for v, r in readings.items() if r[1:] == chosen), *chosen)


def _walk(code: Code) -> list[Code]:
    found: list[Code] = []
    todo = [code]
    while todo and len(found) < 256:
        current = todo.pop(0)
        found.append(current)
        todo.extend(current.nested)
    return found


def from_arguments(args: tuple, index: int, nested: list[Code]) -> Code | None:
    """The Code of code-object arguments in the layouts dill, cloudpickle and types.CodeType use, given the
    index of co_code; None for a layout this reader has no table for (Python 3.7 and earlier)."""
    versions = FAMILIES.get(len(args) - index - 1)
    if versions is None or index not in (6, 7) or not isinstance(args[index], bytes | bytearray):
        return None
    consts, names, varnames = args[index + 1], args[index + 2], args[index + 3]
    if not isinstance(consts, tuple) or not isinstance(names, tuple):
        return None
    freevars, cellvars = args[-2], args[-1]
    cells: tuple = ()
    if all(isinstance(t, tuple) for t in (varnames, freevars, cellvars)):
        if _key(versions[0]) >= (3, 11):
            cells = (*varnames, *(c for c in cellvars if c not in varnames), *freevars)
        else:
            cells = (*cellvars, *freevars)
    return Code(bytes(args[index]), consts, names, versions, nested, cells)


# --- Marshal ------------------------------------------------------------------------------------------


class MarshalError(ValueError):
    pass


@dataclass
class _MarshalCode:
    code: bytes
    consts: tuple
    names: tuple
    versions: tuple[str, ...]
    cells: tuple


class _MarshalReader:
    """Reads the value types of marshal format 4 and 5 (Python 3.4 and later) into plain values, and code
    objects into _MarshalCode, in the 3.8-3.10 or the 3.11+ field layout. It builds nothing callable."""

    def __init__(self, data: bytes, modern: bool) -> None:
        self.data, self.pos, self.modern = data, 0, modern
        self.refs: list[object] = []
        self.items = 0

    def take(self, size: int) -> bytes:
        if size < 0 or self.pos + size > len(self.data):
            raise MarshalError("truncated")
        chunk = self.data[self.pos : self.pos + size]
        self.pos += size
        return chunk

    def long(self) -> int:
        return struct.unpack("<i", self.take(4))[0]

    def value(self, depth: int = 0) -> object:
        if depth > MAX_MARSHAL_DEPTH:
            raise MarshalError("nested too deep")
        self.items += 1
        if self.items > MAX_MARSHAL_ITEMS:
            raise MarshalError("too many values")
        byte = self.take(1)[0]
        flag, kind = byte & 0x80, chr(byte & 0x7F)
        slot = None
        if flag:
            slot = len(self.refs)
            self.refs.append(UNKNOWN)
        value: object
        if kind in "0NFTS.":
            value = {"0": NULL, "N": None, "F": False, "T": True, "S": UNKNOWN, ".": Ellipsis}[kind]
        elif kind == "i":
            value = self.long()
        elif kind == "I":
            value = struct.unpack("<q", self.take(8))[0]
        elif kind == "l":
            count = self.long()
            if abs(count) > 1000:
                raise MarshalError("long too long")
            digits = struct.unpack(f"<{abs(count)}H", self.take(2 * abs(count)))
            number = sum(d << (15 * i) for i, d in enumerate(digits))
            value = -number if count < 0 else number
        elif kind == "g":
            value = struct.unpack("<d", self.take(8))[0]
        elif kind == "y":
            value = complex(*struct.unpack("<dd", self.take(16)))
        elif kind in "fx":
            parts = [float(self.take(self.take(1)[0])) for _ in range(1 if kind == "f" else 2)]
            value = parts[0] if kind == "f" else complex(*parts)
        elif kind == "s":
            value = self.take(self.long())
        elif kind in "tuaA":
            value = self.take(self.long()).decode("utf-8" if kind in "tu" else "latin-1", "replace")
        elif kind in "zZ":
            value = self.take(self.take(1)[0]).decode("latin-1")
        elif kind in "()[<>":
            count = self.take(1)[0] if kind == ")" else self.long()
            if count < 0 or count > len(self.data):
                raise MarshalError("bad length")
            items = [self.value(depth + 1) for _ in range(count)]
            value = {"[": items, "<": set(map(_hashable, items)), ">": frozenset(map(_hashable, items))}.get(
                kind, tuple(items)
            )
        elif kind == "{":
            pairs: dict = {}
            while (key := self.value(depth + 1)) is not NULL:
                pairs[_hashable(key)] = self.value(depth + 1)
            value = pairs
        elif kind == ":":
            value = slice(self.value(depth + 1), self.value(depth + 1), self.value(depth + 1))
        elif kind == "r":
            index = struct.unpack("<I", self.take(4))[0]
            if index >= len(self.refs):
                raise MarshalError("bad reference")
            return self.refs[index]
        elif kind == "c":
            value = self.code(depth)
        else:
            raise MarshalError(f"unknown type {kind!r}")
        if slot is not None:
            self.refs[slot] = value
        return value

    def code(self, depth: int) -> _MarshalCode:
        for _ in range(5 if self.modern else 6):
            self.long()
        code, consts, names = (self.value(depth + 1) for _ in range(3))
        # 3.11+: localsplusnames, localspluskinds, filename, name, qualname; before: varnames, freevars,
        # cellvars, filename, name. Then firstlineno, and linetable and exceptiontable | lnotab.
        fields = [self.value(depth + 1) for _ in range(5)]
        self.long()
        for _ in range(2 if self.modern else 1):
            self.value(depth + 1)
        if not isinstance(code, bytes) or not isinstance(consts, tuple) or not isinstance(names, tuple):
            raise MarshalError("not a code object")
        if not all(isinstance(n, str) for n in names):
            raise MarshalError("names are not strings")
        versions = FAMILIES[11] if self.modern else FAMILIES[9]
        cells: Any = fields[0]
        if not self.modern:
            cellvars, freevars = fields[2], fields[1]
            cells = (*cellvars, *freevars) if isinstance(cellvars, tuple) and isinstance(freevars, tuple) else ()
        return _MarshalCode(code, consts, names, versions, cells if isinstance(cells, tuple) else ())


def _hashable(value: object) -> object:
    try:
        hash(value)
    except TypeError:
        return repr(value)
    return value


def read_marshal(data: bytes) -> Code | None:
    """The code object in marshalled data (`marshal.dumps(code)`), read without unmarshalling it, or None
    when the data is not one whole code object in a layout this reader knows."""
    for modern in (True, False):
        reader = _MarshalReader(data, modern)
        try:
            value = reader.value()
        except (MarshalError, struct.error, ValueError, UnicodeError, RecursionError):
            continue
        if isinstance(value, _MarshalCode) and reader.pos == len(data):
            return _from_marshal(value)
    return None


def _from_marshal(value: _MarshalCode) -> Code:
    nested = [_from_marshal(c) for c in value.consts if isinstance(c, _MarshalCode)]
    consts = tuple(UNKNOWN if isinstance(c, _MarshalCode) else c for c in value.consts)
    return Code(value.code, consts, value.names, value.versions, nested, value.cells)

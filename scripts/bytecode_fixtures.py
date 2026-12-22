"""Write tests/data/bytecode/py3XX.json: real bytecode of each CPython version, for tests/test_bytecode.py.

Run it with each Python to record (`python3.12 -I scripts/bytecode_fixtures.py`). Every sample is compiled
with `compile()` and never run: the code objects are read field by field, with `dis` for the names and
constants each instruction uses, which the tests compare with aegis.bytecode's own reading. `marshal.dumps`
of each code object is recorded for the marshal reader. The samples model what a dill or cloudpickle
payload does; their commands name a MARKER file, and nothing here or in the tests runs them.
"""

from __future__ import annotations

import dis
import json
import marshal
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "tests" / "data" / "bytecode"

# (name, source, kind): "def" samples are the first function the source defines, "module" the module code.
SAMPLES = [
    ("system", "def step(x):\n    import os\n    os.system('touch MARKER')\n    return x\n", "def"),
    (
        "from_import_alias",
        "def step(x):\n    from subprocess import run as r\n"
        "    r(['sh', '-c', 'touch MARKER'], check=True)\n    return x\n",
        "def",
    ),
    ("open_write", "def step(x):\n    with open('MARKER', 'w') as f:\n        f.write('x')\n    return x\n", "def"),
    (
        "obfuscated",
        "def step(x):\n    g = __import__('so'[::-1])\n    getattr(g, 'sys' + 'tem')('touch MARKER')\n    return x\n",
        "def",
    ),
    ("module_alias", "import os as o\nrun = o.popen\nrun('touch MARKER')\n", "module"),
    (
        "dotted_import",
        "def step(x):\n    import urllib.request\n"
        "    return urllib.request.urlopen('http://example.invalid/MARKER').read()\n",
        "def",
    ),
    ("keyword", "def step(x):\n    import subprocess\n    subprocess.Popen('touch MARKER', shell=True)\n", "def"),
    ("eval_builtins", "def step(x):\n    return eval(compile('x', '<s>', 'eval'), {'__builtins__': None})\n", "def"),
    ("benign", "def scale(x):\n    total = sum(v * 2.0 for v in x)\n    return [total, len(x), max(x)]\n", "def"),
    (
        "closure",
        "def outer():\n    import os\n    cmd = 'touch MARKER'\n"
        "    def inner():\n        return os.system(cmd)\n    return inner\n",
        "def",
    ),
]
_FIELDS = (
    "co_argcount", "co_posonlyargcount", "co_kwonlyargcount", "co_nlocals", "co_stacksize", "co_flags",
    "co_varnames", "co_filename", "co_name", "co_qualname", "co_firstlineno", "co_freevars", "co_cellvars",
)  # fmt: skip


def const(value: object) -> object:
    if isinstance(value, type((lambda: 0).__code__)):
        return {"code": code(value)}
    if isinstance(value, str):
        return {"s": value}
    if isinstance(value, bytes):
        return {"b": value.hex()}
    if isinstance(value, tuple):
        return {"t": [const(v) for v in value]}
    if isinstance(value, frozenset):
        return {"fs": sorted((const(v) for v in value), key=json.dumps)}
    if value is None or isinstance(value, (bool, int, float)):
        return {"v": value}
    return {"repr": repr(value)}


def code(obj) -> dict:
    fields = {name: getattr(obj, name) for name in _FIELDS if hasattr(obj, name)}
    table = getattr(obj, "co_linetable", None) if sys.version_info >= (3, 10) else obj.co_lnotab
    return {
        **{k: list(v) if isinstance(v, tuple) else v for k, v in fields.items()},
        "co_code": obj.co_code.hex(),
        "co_consts": [const(c) for c in obj.co_consts],
        "co_names": list(obj.co_names),
        "co_lnotab": obj.co_lnotab.hex() if sys.version_info < (3, 12) else None,
        "co_linetable": table.hex() if table is not None else None,
        "co_exceptiontable": obj.co_exceptiontable.hex() if hasattr(obj, "co_exceptiontable") else None,
        "dis": [
            [i.offset, i.opname, i.argval if isinstance(i.argval, (str, int)) else None]
            for i in dis.get_instructions(obj)
            if i.opname not in ("CACHE",)
        ],
    }


def main() -> None:
    version = f"{sys.version_info[0]}.{sys.version_info[1]}"
    samples = {}
    for name, source, kind in SAMPLES:
        module = compile(source, f"<{name}>", "exec")
        obj = module if kind == "module" else next(c for c in module.co_consts if hasattr(c, "co_code"))
        samples[name] = {"source": source, "code": code(obj), "marshal": marshal.dumps(obj).hex()}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / f"py{version.replace('.', '')}.json"
    path.write_text(json.dumps({"python": sys.version.split()[0], "samples": samples}, indent=1) + "\n")
    print(f"wrote {path.relative_to(ROOT)}", file=sys.stderr)


if __name__ == "__main__":
    main()

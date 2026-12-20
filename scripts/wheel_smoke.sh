#!/bin/sh
# Install a built wheel into a fresh virtual environment and run it from outside the checkout,
# the way a user gets it: the Rust core must load, the commands must run, a clean model must pass
# and a known payload must be flagged. POSIX sh, so it runs on Linux, macOS, Alpine (musl) and
# Windows (Git Bash) alike.
#
# Usage: sh scripts/wheel_smoke.sh <directory holding the wheel>
set -eu

dist=$(cd "$1" && pwd)
work=$(mktemp -d)
cd "$work"

# `python` first: on Windows `python3` can be the Microsoft Store stub.
py=$(command -v python || command -v python3)
"$py" -m venv venv
if [ -d venv/Scripts ]; then bin=venv/Scripts; else bin=venv/bin; fi
"$bin/python" -m pip install --quiet --upgrade pip
"$bin/python" -m pip install --quiet "$dist"/*.whl

"$bin/python" -c "import aegis, sys; print(aegis.__file__); sys.exit(not aegis.CORE_AVAILABLE)"
"$bin/aegis" --version
"$bin/aegis" doctor

"$bin/python" -c "
import numpy as np
from safetensors.numpy import save_file
save_file({'w': np.random.default_rng(0).normal(0, 0.02, (256, 256)).astype(np.float32)}, 'model.safetensors')
"
"$bin/aegis" scan model.safetensors

# A pickle that would call os.system if it were loaded. Aegis never loads it; the command is harmless.
"$bin/python" -c "open('payload.pkl', 'wb').write(b'\x80\x02cos\nsystem\n\x8c\x0aecho smoke\x85R.')"
set +e
"$bin/aegis" scan payload.pkl
code=$?
set -e
if [ "$code" -eq 1 ]; then
    echo "payload flagged (exit 1), as expected"
else
    echo "expected exit 1 for the payload, got $code" >&2
    exit 1
fi

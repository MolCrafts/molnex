#!/usr/bin/env bash
# The environment of the `test` and `types` checks (.github/ci.toml): a .venv with
# CPU torch, molpy from ../molpy, and molnex itself, editable, its C++ extension
# compiled against that torch. GitHub runs it before each check; run it once to
# get the same environment here.
set -euo pipefail
cd "$(dirname "$0")/.."
# The Python on PATH: on GitHub the one the check asked for.
uv venv --allow-existing --python "$(python3 -c 'import sys; print(sys.executable)')"
uv pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.14"
uv pip install "scikit-build-core>=0.10" "cmake>=4" ninja
# molpy's release profile (codegen-units 1, LTO) is for the published wheel.
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
# molnex needs the installed CPU torch; molpy builds separately with maturin.
CMAKE_PREFIX_PATH=$(.venv/bin/python -c 'import torch; print(torch.utils.cmake_prefix_path)') \
    uv pip install -e ".[dev]" --no-build-isolation-package molnex

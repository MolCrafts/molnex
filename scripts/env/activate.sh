# Use molnex's own uv environment (.venv-<arch>; AGENTS.md, Environment, creates it).
#
#   source scripts/env/activate.sh
#   "${PY}" -m pytest tests/...
#
# Sets PY and PYTHONPATH. PYTHONPATH holds molnex only — never the molpy / molhub
# / molrs working trees, which would shadow the installed copies and undo the
# point of the environment.
# The path of this file under bash (jobs) and zsh (the login shell) alike.
if [ -n "${BASH_SOURCE[0]:-}" ]; then
  _molnex_env_src="${BASH_SOURCE[0]}"
elif [ -n "${ZSH_VERSION:-}" ]; then
  _molnex_env_src="${(%):-%x}"
else
  _molnex_env_src="$0"
fi
MOLNEX="$(cd "$(dirname "${_molnex_env_src}")/../.." && pwd)"
unset _molnex_env_src
# MOLNEX_VENV names another molnex env, e.g. while porting.
PY="${MOLNEX_VENV:-${MOLNEX}/.venv-$(uname -m)}/bin/python"
if [ ! -x "${PY}" ]; then
  echo "no molnex env for $(uname -m): create .venv-$(uname -m) with uv (AGENTS.md, Environment)" >&2
  return 1 2>/dev/null || exit 1
fi
export PY
export PYTHONPATH="${MOLNEX}:${MOLNEX}/src"
# molnex's native op libraries, built out of source from csrc/ (molix and the
# C++ runtime both search this variable).
_molnex_ops="${MOLNEX}/build/csrc-$(uname -m)"
export MOLNEX_OP_LIBRARY_PATH="${_molnex_ops}/molix:${_molnex_ops}/equivariance${MOLNEX_OP_LIBRARY_PATH:+:${MOLNEX_OP_LIBRARY_PATH}}"
# Those libraries need the C++ runtime of the compiler that built them (GCC 14's
# libstdc++, CXXABI_1.3.15), newer than the system one, on the loader path
# before python starts — python loads the system libstdc++ first otherwise. The
# compiler is the one the build recorded, so the runtime always matches it.
# A checkout without a build (a worktree) has no cache: an empty result, never a
# failing substitution, which would end a job that sourced this under set -e.
_molnex_cxx="$(sed -n 's/^CMAKE_CXX_COMPILER:[A-Z]*=//p' "${_molnex_ops}/CMakeCache.txt" 2>/dev/null || true)"
if [ -n "${_molnex_cxx}" ] && [ -d "$(dirname "$(dirname "${_molnex_cxx}")")/lib64" ]; then
  export LD_LIBRARY_PATH="$(dirname "$(dirname "${_molnex_cxx}")")/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi
unset _molnex_ops _molnex_cxx

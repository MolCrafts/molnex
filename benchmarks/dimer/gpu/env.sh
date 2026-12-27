# Shared environment inside the sandbox (personal volume is mounted at the same path).
export MOLNEX=/mdata/lijichen/molcrafts/molnex
export PY=$MOLNEX/.venv-cu128/bin/python
# molpy is a copy taken 2026-12-25: sandbox nodes returned EPERM on recently edited files of the live checkout
export PYTHONPATH=$MOLNEX/src:$MOLNEX/build/tools/molpy-snapshot
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
cd $MOLNEX/benchmarks/dimer
export MOLNEX_OP_LIBRARY_PATH=$MOLNEX/build/csrc-x86_64/molix:$MOLNEX/build/csrc-x86_64/equivariance

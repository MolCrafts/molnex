#!/bin/bash
# 16 resumable single-thread workers; each stops by itself after ~7.5 min. Re-run until all 256 are cached.
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1
PY=/mdata/lijichen/molcrafts/corpora/runtime/qm-venv/bin/python
for p in $(seq 0 15); do $PY -IB orbfit.py $p 16 >> logs/orbfit_$p.log 2>&1 & done
wait

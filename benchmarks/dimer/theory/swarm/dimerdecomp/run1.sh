#!/bin/bash
# launches 16 resumable single-thread workers; each stops by itself after ~8 min
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1
PY=/mdata/lijichen/molcrafts/corpora/runtime/qm-venv/bin/python
NTR=${1:-0}
for s in 1 5; do for p in 0 1 2 3 4 5 6 7; do $PY -IB stage1.py $s $p 8 $NTR >> logs/stage1_${s}_${p}.log 2>&1 & done; done
wait

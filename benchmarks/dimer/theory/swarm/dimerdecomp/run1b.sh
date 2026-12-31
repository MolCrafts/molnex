#!/bin/bash
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1
PY=/mdata/lijichen/molcrafts/corpora/runtime/qm-venv/bin/python
for s in 1 5; do for p in 0 1 2 3 4 5 6; do $PY -IB stage1b.py $s $p 7 ${1:-400} >> logs/stage1b_${s}_${p}.log 2>&1 & done; done
wait

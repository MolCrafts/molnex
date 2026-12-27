#!/bin/bash
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1
PY=/mdata/lijichen/molcrafts/corpora/runtime/qm-venv/bin/python
for p in $(seq 0 15); do $PY -IB stage2.py $p 16 >> logs/stage2_$p.log 2>&1 & done
wait

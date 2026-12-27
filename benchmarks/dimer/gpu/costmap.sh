#!/bin/bash
# Untrained cost map: latency and throughput of MACE shapes on this GPU.
source "$(dirname "$0")/env.sh"
out=runs/costmap.txt; : > $out
for cfg in \
 '{"num_features":32,"r_max":5.0,"l_max":2,"max_hidden_l":1}' \
 '{"num_features":64,"r_max":5.0,"l_max":2,"max_hidden_l":1}' \
 '{"num_features":128,"r_max":5.0,"l_max":2,"max_hidden_l":1}' \
 '{"num_features":64,"r_max":5.0,"l_max":3,"max_hidden_l":1}' \
 '{"num_features":64,"r_max":5.0,"l_max":3,"max_hidden_l":2}' \
 '{"num_features":128,"r_max":5.0,"l_max":3,"max_hidden_l":2}' \
 '{"num_features":64,"r_max":5.0,"l_max":2,"max_hidden_l":0}' \
 '{"num_features":64,"r_max":5.0,"l_max":2,"max_hidden_l":1,"correlation":2}' \
 '{"num_features":128,"r_max":5.0,"l_max":2,"max_hidden_l":1,"num_interactions":1}' \
 '{"num_features":256,"r_max":5.0,"l_max":2,"max_hidden_l":1}' ; do
  echo "== $cfg" | tee -a $out
  $PY bench.py --cfg "$cfg" --batches 1,128,1024 "$@" 2>&1 | grep -E '^(eager|graph)|Error|error' | tee -a $out
done

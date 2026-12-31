#!/bin/bash
# rotate.sh SCRIPT... : move resumable trainings to a fresh sandbox.
# Stops the trainings in the current sandbox, releases it, starts a
# new 4-hour RTX 5090 sandbox with CUDA MPS and runs the given wave scripts.
G=$(cd "$(dirname "$0")" && pwd)
L=/root/.local/share/uv/tools/lavas/bin/python
cd "$G"
$L sandbox.py run --timeout 60 "pkill -f '[t]rain.py --name'; sleep 4" 2>&1 | tail -1
$L sandbox.py down 2>&1 | tail -1
$L sandbox.py up --machine G5090-1T --ttl 14400 2>&1 | tail -1 | cut -c1-80
cmd="nvidia-cuda-mps-control -d; sleep 2"
for s in "$@"; do cmd="$cmd; bash $G/$s"; done
$L sandbox.py run --timeout 200 "$cmd; sleep 60; pgrep -af '[n]ame' | grep -c train.py" 2>&1 | tail -1

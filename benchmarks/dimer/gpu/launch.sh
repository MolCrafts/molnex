#!/bin/bash
# launch.sh NAME ARGS... : start one training detached inside the sandbox.
source "$(dirname "$0")/env.sh"
name=$1; shift
nohup $PY train.py --name "$name" --device cuda --threads 2 "$@" >> runs/"$name".out 2>&1 &
echo "started $name pid $!"

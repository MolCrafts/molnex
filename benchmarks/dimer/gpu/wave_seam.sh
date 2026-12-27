#!/bin/bash
# seam.py (Slater-cloud seam + invariant network), pooled blocks + monomers; resumable.
# Eager step time is ~43 ms whatever the batch (op-count bound), hence batch 1024.
G=$(dirname "$0"); cd "$G/.."
c='--model seam --pool --mono 1.0 --batch 1024 --epochs 300 --we 1.0 --resume --eval-every 10 --fit-offset'
bash $G/launch.sh s2_b1024_lr6 $c --lr 6e-3 --cfg '{}'
bash $G/launch.sh s2_b1024_lr3 $c --lr 3e-3 --cfg '{}'

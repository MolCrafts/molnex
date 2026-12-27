#!/bin/bash
# seam2.py (anisotropic density, linear exchange, fragment-free transfer); resumable.
G=$(dirname "$0"); cd "$G/.."
c='--model seam2 --pool --mono 1.0 --batch 1024 --epochs 300 --we 1.0 --resume --eval-every 10 --fit-offset --lr 6e-3'
bash $G/launch.sh s3_seam2 $c --cfg '{}'
bash $G/launch.sh s3_seam2_ind $c --cfg '{"induction":true}'

#!/bin/bash
# Fast-tier candidates: 16 channels, hidden l=2, 4 A, radial [16,16,16]; all resumable.
G=$(dirname "$0")
c='--pool --mono 1.0 --batch 128 --lr 4e-3 --epochs 300 --we 1.0 --resume --eval-every 10'
b='"num_features":16,"max_hidden_l":2,"r_max":4.0,"radial_mlp":[16,16,16]'
# g16_zab (ZBL + agnesi + 16 Bessel) trailed the others through epoch 40 and was dropped
bash $G/launch.sh g16_zbl $c --cfg "{$b,\"pair_repulsion\":\"zbl\"}"
bash $G/launch.sh g16_we1 $c --cfg "{$b}"
# g16_ft (warm-start fine-tune) plateaued at 0.135 and was dropped

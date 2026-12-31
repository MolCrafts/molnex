#!/bin/bash
# Second seeds of the fast-tier ZBL variants (run-to-run spread is comparable to the gap to B312).
G=$(dirname "$0")
c='--pool --mono 1.0 --batch 128 --lr 4e-3 --epochs 300 --we 1.0 --resume --eval-every 10 --seed 1'
b='"num_features":16,"max_hidden_l":2,"r_max":4.0,"radial_mlp":[16,16,16]'
bash $G/launch.sh g16_zab_s1 $c --cfg "{$b,\"pair_repulsion\":\"zbl\",\"distance_transform\":\"agnesi\",\"num_bessel\":16}"
bash $G/launch.sh g16_zbl_s1 $c --cfg "{$b,\"pair_repulsion\":\"zbl\"}"

#!/bin/bash
# Chemical-role species (data.ROLES) at unchanged cost; all resumable.
G=$(dirname "$0")
c='--pool --mono 1.0 --batch 128 --lr 4e-3 --resume --eval-every 10'
bash $G/launch.sh t16_we1 $c --epochs 300 --we 1.0 --cfg '{"num_features":16,"max_hidden_l":2,"r_max":4.0,"radial_mlp":[16,16,16],"roles":true}'
# t32 finished (dev 0.0917 / 4.08)
bash $G/launch.sh t16_s1 $c --epochs 300 --we 1.0 --seed 1 --cfg '{"num_features":16,"max_hidden_l":2,"r_max":4.0,"radial_mlp":[16,16,16],"roles":true}'

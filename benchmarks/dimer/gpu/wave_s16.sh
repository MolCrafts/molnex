#!/bin/bash
cd /mdata/lijichen/molcrafts/molnex/benchmarks/dimer
pkill -f '[n]ame s14_wm_e300'
c='--model seam --batch 128 --lr 2e-3 --we 1.0 --pool --mono 1.0 --resume --fit-offset --eval-every 10'
bash gpu/launch.sh s16_wm_e250 $c --epochs 250 --cfg '{"electrostatics":false,"exchange":false,"messages":true,"hidden":128,"channels":8}'

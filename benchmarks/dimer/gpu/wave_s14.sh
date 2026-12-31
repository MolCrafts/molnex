#!/bin/bash
cd /mdata/lijichen/molcrafts/molnex/benchmarks/dimer
c='--model seam --batch 128 --lr 3e-3 --we 1.0 --pool --mono 1.0 --resume --fit-offset --eval-every 10'
bash gpu/launch.sh s14_wm_e300 $c --epochs 300 --cfg '{"electrostatics":false,"exchange":false,"messages":true,"hidden":128,"channels":8}'

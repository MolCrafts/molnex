#!/bin/bash
cd /mdata/lijichen/molcrafts/molnex/benchmarks/dimer
c='--model seam --batch 128 --lr 3e-3 --we 1.0 --pool --mono 1.0 --resume --fit-offset --eval-every 5'
bash gpu/launch.sh s13_tm_wide_e200 $c --epochs 200 --cfg '{"electrostatics":false,"exchange":false,"messages":true,"tensor_messages":true,"hidden":128,"channels":8}'
bash gpu/launch.sh s13_tm_wide_exch $c --epochs 100 --cfg '{"electrostatics":false,"messages":true,"tensor_messages":true,"hidden":128,"channels":8}'

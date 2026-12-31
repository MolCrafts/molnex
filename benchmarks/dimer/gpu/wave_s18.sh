#!/bin/bash
cd /mdata/lijichen/molcrafts/molnex/benchmarks/dimer
c='--model seam --batch 128 --lr 2e-3 --we 1.0 --pool --mono 1.0 --resume --fit-offset --eval-every 10 --epochs 250'
bash gpu/launch.sh s18_h128c7 $c --cfg '{"electrostatics":false,"exchange":false,"messages":true,"hidden":128,"channels":7}'
bash gpu/launch.sh s18_h112c7 $c --cfg '{"electrostatics":false,"exchange":false,"messages":true,"hidden":112,"channels":7}'

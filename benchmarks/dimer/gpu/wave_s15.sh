#!/bin/bash
cd /mdata/lijichen/molcrafts/molnex/benchmarks/dimer
c='--model seam --batch 256 --lr 3e-3 --we 1.0 --pool --mono 1.0 --wdip 5 --resume --fit-offset --eval-every 5 --epochs 100'
bash gpu/launch.sh s15_tmw_elst_dip $c --cfg '{"exchange":false,"elst_all":false,"flat_onsite":true,"messages":true,"tensor_messages":true,"hidden":128,"channels":8}'
bash gpu/launch.sh s15_wm_elst_dip $c --cfg '{"exchange":false,"elst_all":false,"flat_onsite":true,"messages":true,"hidden":128,"channels":8}'

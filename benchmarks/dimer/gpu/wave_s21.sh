#!/bin/bash
cd /mdata/lijichen/molcrafts/molnex/benchmarks/dimer
c='--model seam --batch 128 --lr 2e-3 --we 1.0 --pool --mono 1.0 --wdip 5 --resume --fit-offset --eval-every 5 --epochs 100'
p='"elst_all":false,"flat_onsite":true,"messages":true,"tensor_messages":true,"hidden":128,"channels":8'
bash gpu/launch.sh s21_lr_cut5 $c --cfg "{$p}"
bash gpu/launch.sh s21_lr_cut35 $c --cfg "{$p,\"r_cut\":3.5}"

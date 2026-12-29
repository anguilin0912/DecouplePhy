#!/bin/bash
cd /root/work
PCGAT=/root/work/DecouplePhy-main/config/PCGAT.json
OV="--override epochs=10 --override max_train_windows=60000 --override batch_size=256"
(
  for s in 2 3 4 5; do
    python3 run_ids_seed.py --dataset HAI --ids PCGAT --config-template $PCGAT --seeds $s --cpus 1 --tag pcgat10 $OV > runs/pcgat_hai_s${s}.log 2>&1
  done
) &
(
  for s in 2 3 4 5; do
    python3 run_ids_seed.py --dataset SWaT --ids PCGAT --config-template $PCGAT --seeds $s --cpus 1 --tag pcgat10 $OV > runs/pcgat_swat_s${s}.log 2>&1
  done
) &
wait
echo DONE > runs/pcgat_hai_swat_done.log

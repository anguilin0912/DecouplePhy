#!/bin/bash
cd /root/work
MODEL=/root/work/runs/reps5/BATADAL/seed1/model
for v in 0.8 0.9 1.0 1.1 1.2 1.3; do
  python3 run_ids_seed.py --dataset BATADAL --ids DecouplePhy --config-template /root/work/DecouplePhy-main/config/BATADAL.json --seeds 1 --cpus 1 --tag sens_tf_$v --skip-train --reuse-model $MODEL --override threshold_factor=$v >> runs/sensitivity.log 2>&1
done
for v in 1 2 3 4 5; do
  python3 run_ids_seed.py --dataset BATADAL --ids DecouplePhy --config-template /root/work/DecouplePhy-main/config/BATADAL.json --seeds 1 --cpus 1 --tag sens_cf_$v --skip-train --reuse-model $MODEL --override cusum_factor=$v >> runs/sensitivity.log 2>&1
done
echo DONE >> runs/sensitivity.log

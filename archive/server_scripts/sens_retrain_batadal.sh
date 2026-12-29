#!/bin/bash
cd /root/work
CFG=/root/work/DecouplePhy-main/config/BATADAL.json
for spec in "d_model=32:sens_dm32" "d_model=96:sens_dm96" "window_size=8:sens_win8" "window_size=16:sens_win16" "dl_multiplier=0.8:sens_dl08" "dl_multiplier=1.2:sens_dl12" "std_factor=0.5:sens_std05" "std_factor=1.5:sens_std15"; do
  ov=${spec%%:*}; tag=${spec##*:}
  python3 run_ids_seed.py --dataset BATADAL --ids DecouplePhy --config-template $CFG --seeds 1 --cpus 8 --tag $tag --override $ov >> runs/sens_retrain.log 2>&1
done
echo DONE >> runs/sens_retrain.log

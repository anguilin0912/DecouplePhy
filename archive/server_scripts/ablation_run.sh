#!/bin/bash
cd /root/work
CFG=/root/work/DecouplePhy-main/config/BATADAL.json
MODEL=/root/work/runs/reps5/BATADAL/seed1/model
python3 run_ids_seed.py --dataset BATADAL --ids DecouplePhy --config-template $CFG --seeds 1 --cpus 8 --tag abl_track1_batadal --override track2_enabled=false >> runs/ablation.log 2>&1
python3 run_ids_seed.py --dataset BATADAL --ids DecouplePhy --config-template $CFG --seeds 1 --cpus 8 --tag abl_t2only_batadal --skip-train --reuse-model $MODEL --override track1_alert=false >> runs/ablation.log 2>&1
python3 run_ids_seed.py --dataset BATADAL --ids DecouplePhy --config-template $CFG --seeds 1 --cpus 8 --tag abl_notrans_batadal --override transient_tolerance=false >> runs/ablation.log 2>&1
python3 run_ids_seed.py --dataset BATADAL --ids DecouplePhy --config-template $CFG --seeds 1 --cpus 8 --tag abl_maxlen0_batadal --override max_formel_length=0 >> runs/ablation.log 2>&1
python3 run_ids_seed.py --dataset BATADAL --ids DecouplePhy --config-template $CFG --seeds 1 --cpus 8 --tag abl_maxlen2_batadal --override max_formel_length=2 >> runs/ablation.log 2>&1
echo DONE >> runs/ablation.log

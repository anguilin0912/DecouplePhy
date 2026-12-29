#!/bin/bash
cd /root/work
CFG=/root/work/DecouplePhy-main/config/SWaT.json
MODEL=/root/work/runs/reps5/SWaT/seed1/model
python3 run_ids_seed.py --dataset SWaT --ids DecouplePhy --config-template $CFG --seeds 1 --cpus 24 --tag abl_t2only_swat --skip-train --reuse-model $MODEL --override track1_alert=false >> runs/ablation_swat.log 2>&1
python3 run_ids_seed.py --dataset SWaT --ids DecouplePhy --config-template $CFG --seeds 1 --cpus 24 --tag abl_track1_swat --override track2_enabled=false >> runs/ablation_swat.log 2>&1
python3 run_ids_seed.py --dataset SWaT --ids DecouplePhy --config-template $CFG --seeds 1 --cpus 24 --tag abl_notrans_swat --override transient_tolerance=false >> runs/ablation_swat.log 2>&1
python3 run_ids_seed.py --dataset SWaT --ids DecouplePhy --config-template $CFG --seeds 1 --cpus 24 --tag abl_maxlen0_swat --override max_formel_length=0 >> runs/ablation_swat.log 2>&1
echo DONE >> runs/ablation_swat.log

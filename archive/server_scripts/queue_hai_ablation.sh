#!/bin/bash
cd /root/work
while kill -0 125032 2>/dev/null; do sleep 60; done
CFG=/root/work/DecouplePhy-main/config/HAI.json
MODEL=/root/work/runs/testhai/HAI/seed1/model
python3 run_ids_seed.py --dataset HAI --ids DecouplePhy --config-template $CFG --seeds 1 --cpus 24 --tag abl_track1_hai --override track2_enabled=false >> runs/ablation_hai.log 2>&1
python3 run_ids_seed.py --dataset HAI --ids DecouplePhy --config-template $CFG --seeds 1 --cpus 24 --tag abl_t2only_hai --skip-train --reuse-model $MODEL --override track1_alert=false >> runs/ablation_hai.log 2>&1
python3 run_ids_seed.py --dataset HAI --ids DecouplePhy --config-template $CFG --seeds 1 --cpus 24 --tag abl_notrans_hai --override transient_tolerance=false >> runs/ablation_hai.log 2>&1
python3 run_ids_seed.py --dataset HAI --ids DecouplePhy --config-template $CFG --seeds 1 --cpus 24 --tag abl_maxlen0_hai --override max_formel_length=0 >> runs/ablation_hai.log 2>&1
echo DONE >> runs/ablation_hai.log

#!/bin/bash
cd /root/work
CFG=/root/work/DecouplePhy-main/config/GMMLime.json
python3 run_ids_seed.py --dataset HAI --ids GMMLime --config-template $CFG --seeds 1 --cpus 1 --tag gmmlime_hai --override n_components=5 --override threshold_quantile=0.995 > runs/gmmlime_hai.log 2>&1
python3 run_ids_seed.py --dataset SWaT --ids GMMLime --config-template $CFG --seeds 1 --cpus 1 --tag gmmlime_swat --override n_components=10 --override threshold_quantile=0.999 > runs/gmmlime_swat.log 2>&1
echo DONE > runs/gmmlime_done.log

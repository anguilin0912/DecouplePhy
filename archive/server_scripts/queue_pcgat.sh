#!/bin/bash
cd /root/work
CFG=/root/work/DecouplePhy-main/config/PCGAT.json
python3 run_ids_seed.py --dataset HAI --ids PCGAT --config-template $CFG --seeds 1 --cpus 1 --tag pcgat10 --override epochs=10 --override max_train_windows=60000 --override batch_size=256 >> runs/pcgat_hai_swat.log 2>&1
python3 run_ids_seed.py --dataset SWaT --ids PCGAT --config-template $CFG --seeds 1 --cpus 1 --tag pcgat10 --override epochs=10 --override max_train_windows=60000 --override batch_size=256 >> runs/pcgat_hai_swat.log 2>&1
echo DONE >> runs/pcgat_hai_swat.log

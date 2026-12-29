#!/bin/bash
cd /root/work
PCGAT=/root/work/DecouplePhy-main/config/PCGAT.json
python3 run_ids_seed.py --dataset BATADAL --ids PCGAT --config-template $PCGAT --seeds 2,3,4,5 --cpus 1 --tag pcgat5 > runs/pcgat_batadal_s2_5.log 2>&1
echo DONE > runs/pcgat_batadal_done.log
# HAI/SWaT reduced-config seeds 2-5 (long; runs after BATADAL)
python3 run_ids_seed.py --dataset HAI --ids PCGAT --config-template $PCGAT --seeds 2,3,4,5 --cpus 1 --tag pcgat10 --override epochs=10 --override max_train_windows=60000 --override batch_size=256 > runs/pcgat_hai_s2_5.log 2>&1
python3 run_ids_seed.py --dataset SWaT --ids PCGAT --config-template $PCGAT --seeds 2,3,4,5 --cpus 1 --tag pcgat10 --override epochs=10 --override max_train_windows=60000 --override batch_size=256 > runs/pcgat_swat_s2_5.log 2>&1
echo DONE > runs/pcgat_all_done.log

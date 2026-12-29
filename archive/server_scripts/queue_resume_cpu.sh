#!/bin/bash
cd /root/work
GMM=/root/work/DecouplePhy-main/config/GMMLime.json
LSTM=/root/work/DecouplePhy-main/config/LSTMAEOCSVM.json
python3 run_ids_seed.py --dataset BATADAL --ids GMMLime --config-template $GMM --seeds 2,3,4,5 --cpus 1 --tag gmmlime_batadal --override n_components=15 --override threshold_quantile=0.9 >> runs/resume_cpu.log 2>&1
python3 run_ids_seed.py --dataset HAI --ids GMMLime --config-template $GMM --seeds 2,3,4,5 --cpus 1 --tag gmmlime_hai --override n_components=5 --override threshold_quantile=0.995 >> runs/resume_cpu.log 2>&1
python3 run_ids_seed.py --dataset SWaT --ids GMMLime --config-template $GMM --seeds 2,3,4,5 --cpus 1 --tag gmmlime_swat --override n_components=10 --override threshold_quantile=0.999 >> runs/resume_cpu.log 2>&1
python3 run_ids_seed.py --dataset HAI --ids LSTMAEOCSVM --config-template $LSTM --seeds 2,3,4,5 --cpus 1 --tag lstm5 >> runs/resume_cpu.log 2>&1
python3 run_ids_seed.py --dataset SWaT --ids LSTMAEOCSVM --config-template $LSTM --seeds 2,3,4,5 --cpus 1 --tag lstm5 >> runs/resume_cpu.log 2>&1
echo DONE >> runs/resume_cpu.log

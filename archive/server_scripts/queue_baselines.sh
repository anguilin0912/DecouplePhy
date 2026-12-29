#!/bin/bash
cd /root/work
while kill -0 93792 2>/dev/null || kill -0 93793 2>/dev/null; do sleep 60; done
nohup python3 run_ids_seed.py --dataset HAI --ids LSTMAEOCSVM --config-template /root/work/DecouplePhy-main/config/LSTMAEOCSVM.json --seeds 1,2,3,4,5 --cpus 1 --tag lstm5 > runs/hai_lstm5.log 2>&1 < /dev/null
nohup python3 run_ids_seed.py --dataset HAI --ids PCGAT --config-template /root/work/DecouplePhy-main/config/PCGAT.json --seeds 1,2,3,4,5 --cpus 1 --tag pcgat5 > runs/hai_pcgat5.log 2>&1 < /dev/null
nohup python3 run_ids_seed.py --dataset SWaT --ids LSTMAEOCSVM --config-template /root/work/DecouplePhy-main/config/LSTMAEOCSVM.json --seeds 1,2,3,4,5 --cpus 1 --tag lstm5 > runs/swat_lstm5.log 2>&1 < /dev/null
nohup python3 run_ids_seed.py --dataset SWaT --ids PCGAT --config-template /root/work/DecouplePhy-main/config/PCGAT.json --seeds 1,2,3,4,5 --cpus 1 --tag pcgat5 > runs/swat_pcgat5.log 2>&1 < /dev/null

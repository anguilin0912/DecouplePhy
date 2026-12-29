#!/bin/bash
cd /root/work
while kill -0 139519 2>/dev/null; do sleep 60; done
python3 run_ids_seed.py --dataset HAI --ids ITransformer --config-template /root/work/DecouplePhy-main/config/ITransformer.json --seeds 1 --cpus 1 --tag it_hai_test >> runs/itransformer_hai_swat.log 2>&1
python3 run_ids_seed.py --dataset SWaT --ids ITransformer --config-template /root/work/DecouplePhy-main/config/ITransformer.json --seeds 1 --cpus 1 --tag it_swat_test >> runs/itransformer_hai_swat.log 2>&1
echo DONE >> runs/itransformer_hai_swat.log

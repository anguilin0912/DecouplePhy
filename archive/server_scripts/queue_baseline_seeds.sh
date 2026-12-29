#!/bin/bash
cd /root/work
GDNCFG=/root/work/DecouplePhy-main/config/GDN.json
ITCFG=/root/work/DecouplePhy-main/config/ITransformer.json
python3 run_ids_seed.py --dataset BATADAL --ids GDN --config-template $GDNCFG --seeds 2,3,4,5 --cpus 1 --tag gdn5 >> runs/baseline_seeds.log 2>&1
python3 run_ids_seed.py --dataset BATADAL --ids ITransformer --config-template $ITCFG --seeds 2,3,4,5 --cpus 1 --tag it5 >> runs/baseline_seeds.log 2>&1
python3 run_ids_seed.py --dataset HAI --ids ITransformer --config-template $ITCFG --seeds 2,3,4,5 --cpus 1 --tag it5 >> runs/baseline_seeds.log 2>&1
python3 run_ids_seed.py --dataset SWaT --ids ITransformer --config-template $ITCFG --seeds 2,3,4,5 --cpus 1 --tag it5 >> runs/baseline_seeds.log 2>&1
python3 run_ids_seed.py --dataset HAI --ids GDN --config-template $GDNCFG --seeds 2,3,4,5 --cpus 1 --tag gdn5 >> runs/baseline_seeds.log 2>&1
echo DONE >> runs/baseline_seeds.log

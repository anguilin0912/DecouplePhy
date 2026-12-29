#!/bin/bash
cd /root/work
IT=/root/work/DecouplePhy-main/config/ITransformer.json
GDN=/root/work/DecouplePhy-main/config/GDN.json
PCGAT=/root/work/DecouplePhy-main/config/PCGAT.json
python3 run_ids_seed.py --dataset SWaT --ids ITransformer --config-template $IT --seeds 4,5 --cpus 1 --tag it5 >> runs/resume_gpu.log 2>&1
python3 run_ids_seed.py --dataset HAI --ids GDN --config-template $GDN --seeds 2,3,4,5 --cpus 1 --tag gdn5 >> runs/resume_gpu.log 2>&1
python3 run_ids_seed.py --dataset SWaT --ids GDN --config-template $GDN --seeds 2,3,4,5 --cpus 1 --tag gdn5 >> runs/resume_gpu.log 2>&1
python3 run_ids_seed.py --dataset BATADAL --ids PCGAT --config-template $PCGAT --seeds 2,3,4,5 --cpus 1 --tag pcgat5 >> runs/resume_gpu.log 2>&1
python3 run_ids_seed.py --dataset HAI --ids PCGAT --config-template $PCGAT --seeds 2,3,4,5 --cpus 1 --tag pcgat10 --override epochs=10 --override max_train_windows=60000 --override batch_size=256 >> runs/resume_gpu.log 2>&1
python3 run_ids_seed.py --dataset SWaT --ids PCGAT --config-template $PCGAT --seeds 2,3,4,5 --cpus 1 --tag pcgat10 --override epochs=10 --override max_train_windows=60000 --override batch_size=256 >> runs/resume_gpu.log 2>&1
echo DONE >> runs/resume_gpu.log

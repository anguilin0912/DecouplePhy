#!/bin/bash
cd /root/work
PCGAT=/root/work/DecouplePhy-main/config/PCGAT.json
python3 run_ids_seed.py --dataset BATADAL --ids PCGAT --config-template $PCGAT --seeds 3 --cpus 1 --tag pcgat5 > runs/rem_pcgat_BATADAL_s3.log 2>&1 &
python3 run_ids_seed.py --dataset BATADAL --ids PCGAT --config-template $PCGAT --seeds 4 --cpus 1 --tag pcgat5 > runs/rem_pcgat_BATADAL_s4.log 2>&1 &
wait
python3 run_ids_seed.py --dataset BATADAL --ids PCGAT --config-template $PCGAT --seeds 5 --cpus 1 --tag pcgat5 > runs/rem_pcgat_BATADAL_s5.log 2>&1
echo DONE > runs/rem_pcgat_batadal_done.log

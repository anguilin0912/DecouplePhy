#!/bin/bash
cd /root/work
GDN=/root/work/DecouplePhy-main/config/GDN.json
run() { python3 run_ids_seed.py --dataset "$1" --ids GDN --config-template $GDN --seeds "$2" --cpus 1 --tag gdn5 > "runs/gdn_${1}_s${2}.log" 2>&1; }
run HAI 3 &
run HAI 4 &
run HAI 5 &
run SWaT 2 &
run SWaT 3 &
run SWaT 4 &
run SWaT 5 &
wait
echo DONE > runs/gdn_parallel_done.log

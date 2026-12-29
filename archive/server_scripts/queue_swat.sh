#!/bin/bash
cd /root/work
while kill -0 6928 2>/dev/null || kill -0 93188 2>/dev/null || kill -0 93289 2>/dev/null; do sleep 60; done
nohup python3 run_ids_seed.py --dataset SWaT --seeds 1,2,3,4,5 --cpus 24 --tag reps5 > runs/swat_rep.log 2>&1 < /dev/null &

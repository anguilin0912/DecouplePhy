#!/bin/bash
cd /root/work
LSTM=/root/work/DecouplePhy-main/config/LSTMAEOCSVM.json
# Two workers: HAI 3-5 and SWaT 2-5 (each LSTM run is CPU-heavy, about 11-21 min)
(
  for s in 3 4 5; do
    python3 run_ids_seed.py --dataset HAI --ids LSTMAEOCSVM --config-template $LSTM --seeds $s --cpus 1 --tag lstm5 > "runs/lstm_HAI_s${s}.log" 2>&1
  done
) &
(
  for s in 2 3 4 5; do
    python3 run_ids_seed.py --dataset SWaT --ids LSTMAEOCSVM --config-template $LSTM --seeds $s --cpus 1 --tag lstm5 > "runs/lstm_SWaT_s${s}.log" 2>&1
  done
) &
wait
echo DONE > runs/lstm_parallel_done.log

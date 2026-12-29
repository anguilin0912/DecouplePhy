#!/bin/bash
cd /root/work
LSTM=/root/work/DecouplePhy-main/config/LSTMAEOCSVM.json
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python3 run_ids_seed.py --dataset HAI --ids LSTMAEOCSVM --config-template $LSTM --seeds 4 --cpus 1 --tag lstm5 > runs/rem_lstm_HAI_s4.log 2>&1 &
python3 run_ids_seed.py --dataset HAI --ids LSTMAEOCSVM --config-template $LSTM --seeds 5 --cpus 1 --tag lstm5 > runs/rem_lstm_HAI_s5.log 2>&1 &
python3 run_ids_seed.py --dataset SWaT --ids LSTMAEOCSVM --config-template $LSTM --seeds 3 --cpus 1 --tag lstm5 > runs/rem_lstm_SWaT_s3.log 2>&1 &
python3 run_ids_seed.py --dataset SWaT --ids LSTMAEOCSVM --config-template $LSTM --seeds 4 --cpus 1 --tag lstm5 > runs/rem_lstm_SWaT_s4.log 2>&1 &
python3 run_ids_seed.py --dataset SWaT --ids LSTMAEOCSVM --config-template $LSTM --seeds 5 --cpus 1 --tag lstm5 > runs/rem_lstm_SWaT_s5.log 2>&1 &
wait
echo DONE > runs/rem_lstm_done.log

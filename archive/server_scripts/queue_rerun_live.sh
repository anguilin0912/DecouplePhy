#!/bin/bash
cd /root/work
GDN=/root/work/DecouplePhy-main/config/GDN.json
LSTM=/root/work/DecouplePhy-main/config/LSTMAEOCSVM.json
PCGAT=/root/work/DecouplePhy-main/config/PCGAT.json
# GDN trained models: HAI seeds 3-5, SWaT seeds 2-5
for s in 4 5; do
  python3 run_ids_seed.py --dataset HAI --ids GDN --config-template $GDN --seeds $s --cpus 1 --tag gdn5 --skip-train > runs/live_gdn_HAI_s${s}.log 2>&1 &
done
for s in 2 3 4 5; do
  python3 run_ids_seed.py --dataset SWaT --ids GDN --config-template $GDN --seeds $s --cpus 1 --tag gdn5 --skip-train > runs/live_gdn_SWaT_s${s}.log 2>&1 &
done
# LSTM trained models: HAI seed3, SWaT seed2
python3 run_ids_seed.py --dataset HAI --ids LSTMAEOCSVM --config-template $LSTM --seeds 3 --cpus 1 --tag lstm5 --skip-train > runs/live_lstm_HAI_s3.log 2>&1 &
python3 run_ids_seed.py --dataset SWaT --ids LSTMAEOCSVM --config-template $LSTM --seeds 2 --cpus 1 --tag lstm5 --skip-train > runs/live_lstm_SWaT_s2.log 2>&1 &
# PCGAT BATADAL seed2
python3 run_ids_seed.py --dataset BATADAL --ids PCGAT --config-template $PCGAT --seeds 2 --cpus 1 --tag pcgat5 --skip-train > runs/live_pcgat_BATADAL_s2.log 2>&1 &
wait
echo DONE > runs/rerun_live_done.log

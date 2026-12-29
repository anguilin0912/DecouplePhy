#!/bin/bash
cd /root/work
CFG=/root/work/DecouplePhy-main/config/InvariantRules.json
for q in 0.99 0.995 0.999; do
  for c in 5 10 20 30 50; do
    tag=inv_${q}_${c}
    python3 run_ids_seed.py --dataset BATADAL --ids InvariantRules --config-template $CFG --seeds 1 --cpus 1 --tag $tag --override threshold_quantile=$q --override min_violations=$c >> runs/invrule_tune.log 2>&1
  done
done
echo DONE >> runs/invrule_tune.log

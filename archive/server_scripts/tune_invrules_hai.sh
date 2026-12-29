#!/bin/bash
cd /root/work
CFG=/root/work/DecouplePhy-main/config/InvariantRules.json
for spec in "0.999:10" "0.995:10" "0.999:15" "0.995:20"; do
  q=${spec%%:*}; c=${spec##*:}; tag=invhai_${q}_${c}
  python3 run_ids_seed.py --dataset HAI --ids InvariantRules --config-template $CFG --seeds 1 --cpus 1 --tag $tag --override threshold_quantile=$q --override min_violations=$c >> runs/invrule_hai.log 2>&1
done
echo DONE >> runs/invrule_hai.log

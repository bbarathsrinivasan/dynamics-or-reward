#!/usr/bin/env bash
# Calibrated distance penalty on MBPO cheetah (single model, 5 seeds x 20k/50k), Dec 3.
# The threshold is the 90th percentile of the starting policy's own imagined-state distances, so only states
# farther from the data than the frozen model's normal rollouts are penalised.
#   bash scripts/launch_calib.sh
set -u
cd "$(dirname "$0")/.."
export DOR_GPU=none
X="--n_starts 20 --horizon 500"
C5=cheetah_s0,cheetah_s1,cheetah_s2,cheetah_s3,cheetah_s4
for spec in "single_cdist1|1.0" "single_cdist03|0.3"; do
  IFS='|' read -r tag lam <<< "$spec"
  echo "=== $tag ==="
  modal run --detach modal_run.py --mode overtrain --no-wait --ot-runs "$C5" --ot-ks 25 --ot-epochs 20,50 \
    --ot-tag "$tag" --extra "--dyn_elites 1 --rew_elites 1 --dist_penalty $lam --dist_quantile 0.9 $X" || echo "FAILED $tag"
done
echo "Submitted 20 jobs."

#!/usr/bin/env bash
# Overnight runs, Dec 3 (MBPO workspace). Every launch submits its jobs and returns; all jobs run on Modal CPUs.
#   bash scripts/launch_overnight.sh
# 1. Distance-to-data penalty on MBPO cheetah (the Dreamer fix, ported): single model and ensemble, 5 seeds.
# 2. The same distance logged without a penalty, to see whether it rises as the single model is exploited.
# 3. Distance penalty on MBPO walker (2 seeds).
set -u
cd "$(dirname "$0")/.."
export DOR_GPU=none
X="--n_starts 20 --horizon 500"
C5=cheetah_s0,cheetah_s1,cheetah_s2,cheetah_s3,cheetah_s4
SINGLE="--dyn_elites 1 --rew_elites 1"
launch() {  # runs epochs tag extra
  echo "=== $3 on $1 (epochs $2) ==="
  modal run --detach modal_run.py --mode overtrain --no-wait --ot-runs "$1" --ot-ks 25 --ot-epochs "$2" \
    --ot-tag "$3" --extra "$4 $X" || echo "FAILED to launch $3"
}
launch "$C5" 20,50 single_dist10 "$SINGLE --dist_penalty 10"
launch "$C5" 20,50 single_dist3 "$SINGLE --dist_penalty 3"
launch "$C5" 20,50 ens_dist10 "--dist_penalty 10"
launch "$C5" 20,50 single_distlog "$SINGLE --dist_log"
launch walker_s0,walker_s1 20,50 single_dist10 "$SINGLE --dist_penalty 10"
echo "Submitted 44 jobs. Check with: bash scripts/status.sh"

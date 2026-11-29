#!/usr/bin/env bash
# Launch the MBPO fix / detector frozen-model runs on CPU. Each launch submits its jobs and returns.
#   bash scripts/launch_fixes.sh                      # all variants except det_ens (already run)
#   bash scripts/launch_fixes.sh det_single ens_dp1   # only the named tags (det_ens allowed here)
set -u
cd "$(dirname "$0")/.."
export DOR_GPU=none
SPECS=(
  "20,50,100|det_ens|"
  "20,50,100|det_single|--dyn_elites 1 --rew_elites 1"
  "20,50,100|single_dp03|--dyn_elites 1 --rew_elites 1 --dyn_penalty 0.3"
  "20,50,100|single_dp1|--dyn_elites 1 --rew_elites 1 --dyn_penalty 1.0"
  "20,50|single_rp30|--dyn_elites 1 --rew_elites 1 --rew_penalty 30"
  "20,50|single_rp100|--dyn_elites 1 --rew_elites 1 --rew_penalty 100"
  "20,50,100|single_tr02|--dyn_elites 1 --rew_elites 1 --trunc_udyn 0.2"
  "20,30|ens_dp1|--dyn_penalty 1.0"
)
for spec in "${SPECS[@]}"; do
  IFS='|' read -r eps tag extra <<< "$spec"
  if [ $# -eq 0 ]; then
    [ "$tag" = det_ens ] && continue
  else
    printf '%s\n' "$@" | grep -qx "$tag" || continue
  fi
  echo "=== $tag (epochs $eps) ==="
  modal run --detach modal_run.py --mode overtrain --no-wait --ot-runs cheetah_s0,cheetah_s1 --ot-ks 25 \
    --ot-epochs "$eps" --ot-tag "$tag" --extra "$extra --n_starts 20 --horizon 500" || echo "FAILED to launch $tag"
done
echo "Submitted. Check with: modal app list"

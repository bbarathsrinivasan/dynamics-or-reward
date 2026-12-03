#!/usr/bin/env bash
# Wait for the extra shared-layer / size-matched training runs (seeds 3-4) to finish, then launch each one's
# stress test (ensemble, 20k/50k/100k). Keeps checking every 10 minutes for up to 10 hours.
#   caffeinate -i bash scripts/after_p2.sh      # on a Mac: stops it sleeping while this waits (keep the lid open)
set -u
cd "$(dirname "$0")/.."
export DOR_GPU=none
PENDING="cheetahsh_s3 cheetahsh_s4 cheetahsm_s3 cheetahsm_s4"
for i in $(seq 1 60); do
  LEFT=""
  for r in $PENDING; do
    if modal volume ls dor-runs "runs/$r" 2>/dev/null | grep -q "buffer_0100.npz"; then
      echo "$(date '+%H:%M') $r finished training -> launching its stress test"
      modal run --detach modal_run.py --mode overtrain --no-wait --ot-runs "$r" --ot-ks 25 --ot-epochs 20,50,100 \
        --ot-tag det_ens --extra "--n_starts 20 --horizon 500" || echo "FAILED to launch $r"
    else
      LEFT="$LEFT $r"
    fi
  done
  PENDING=$(echo $LEFT)
  [ -z "$PENDING" ] && { echo "All stress tests launched."; exit 0; }
  echo "$(date '+%H:%M') still training:$LEFT"
  sleep 600
done
echo "Gave up waiting; still training: $PENDING"

#!/usr/bin/env bash
# What is running, what has finished, what is missing -- both Modal workspaces.
#   bash scripts/status.sh
# MBPO lives in the bbasavar workspace (volume dor-runs), Dreamer in yousha's (volume deeprl-runs).
MB=${MB_PROFILE:-bbasavar}
DR=${DR_PROFILE:-yousha}
T=$(mktemp -d)

echo "################ RUNNING APPS ################"
for p in "$MB" "$DR"; do
  echo "== workspace profile: $p"
  # --json: the table wraps its columns when piped, which hid running apps from a grep
  MODAL_PROFILE=$p modal app list --json 2>/dev/null | python3 -c '
import json, sys
try:
    apps = json.load(sys.stdin)
except Exception:
    apps = []
def busy(a):  # deployed apps with no tasks (web endpoints, old homework apps) are idle, not runs
    st = str(a.get("State", a.get("state", ""))).lower()
    try:
        n = int(a.get("Tasks", a.get("tasks", 0)) or 0)
    except ValueError:
        n = 0
    return "stopped" not in st and ("ephemeral" in st or n > 0)
live = [a for a in apps if busy(a)]
for a in live:
    print("   " + "  |  ".join(str(v) for v in a.values()))
print("   (nothing running)" if not live else f"   {len(live)} app(s) live")
' 
done

echo
echo "################ MBPO (profile $MB, volume dor-runs) ################"
echo "-- training runs (last epoch / 100, eval files)"
for r in cheetahsm_s0 cheetahsm_s1 cheetahsm_s2; do
  if MODAL_PROFILE=$MB modal volume get --force dor-runs runs/$r/metrics.csv $T/m.csv >/dev/null 2>&1; then
    ep=$(tail -n 1 $T/m.csv | cut -d, -f1)
    nev=$(MODAL_PROFILE=$MB modal volume ls dor-runs runs/$r/eval 2>/dev/null | grep -c "\.json")
    echo "   $r: epoch $ep, eval files $nev"
  else
    echo "   $r: not started"
  fi
done
echo "-- frozen-model runs (snapshots / 11)"
check_ot() {  # run-list epochs tags
  for r in $1; do for e in $2; do for t in $3; do
    d=overtrain/${r}_e${e}_k25_$t
    if MODAL_PROFILE=$MB modal volume get --force dor-runs $d/metrics.csv $T/o.csv >/dev/null 2>&1; then
      n=$(( $(wc -l < $T/o.csv) - 1 )); [ $n -ge 11 ] && s=done || s="running ($n/11)"
    else s=missing; fi
    echo "   $d: $s"
  done; done; done
}
echo "-- training runs, extra seeds (P2)"
for r in cheetahsh_s3 cheetahsh_s4 cheetahsm_s3 cheetahsm_s4; do
  MODAL_PROFILE=$MB modal volume get --force dor-runs runs/$r/metrics.csv $T/m.csv >/dev/null 2>&1 \
    && echo "   $r: epoch $(tail -n 1 $T/m.csv | cut -d, -f1)" || echo "   $r: not started"
done
check_ot "cheetahsh_s3 cheetahsh_s4 cheetahsm_s3 cheetahsm_s4" "20 50 100" "det_ens"
echo "-- distance penalty (overnight Dec 3)"
check_ot "cheetah_s0 cheetah_s1 cheetah_s2 cheetah_s3 cheetah_s4" "20 50" "single_dist10 single_dist3 ens_dist10 single_distlog"
check_ot "walker_s0 walker_s1" "20 50" "single_dist10"

echo
echo "################ DREAMER (profile $DR, volume deeprl-runs) ################"
check_dr() {  # run-prefix seeds steps suffix
  for s in $2; do for st in $3; do
    d=$1_s$s/overtrain_${st}_lr1_cellc$4
    if MODAL_PROFILE=$DR modal volume ls deeprl-runs $d 2>/dev/null | grep -q results.csv; then s2=done
    elif MODAL_PROFILE=$DR modal volume ls deeprl-runs $d >/dev/null 2>&1; then s2="started (no results yet)"
    else s2=missing; fi
    echo "   $d: $s2"
  done; done
}
echo "-- distance penalty (Dec 3)"
check_dr dmc_cheetah_run "0 1 2 3 4" "25024 100000" _dist10
check_dr dmc_cheetah_run "3 4" "500000" _dist10
check_dr dmc_walker_walk "0 1 2" "25024 100000" _dist10
rm -rf $T

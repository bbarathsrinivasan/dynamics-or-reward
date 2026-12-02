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
live = [a for a in apps if "stopped" not in str(a.get("State", a.get("state", ""))).lower()]
for a in live:
    print("   " + "  |  ".join(str(v) for v in a.values()))
print("   (nothing running)" if not live else f"   {len(live)} app(s) live")
' 
done

echo
echo "################ MBPO (profile $MB, volume dor-runs) ################"
echo "-- training runs (last epoch / 100, eval files)"
for r in cheetahsh_s0 cheetahsh_s1 cheetahsh_s2 cheetah_s3 cheetah_s4; do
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
check_ot "walker_s0 walker_s1" "20 50 100" "det_ens det_single"
check_ot "cheetahsh_s0 cheetahsh_s1 cheetahsh_s2" "20 50 100" "det_ens"
check_ot "cheetah_s3 cheetah_s4" "20 50 100" "det_ens det_single single_dp1"

echo
echo "################ DREAMER (profile $DR, volume deeprl-runs) ################"
echo "-- head-error correlation (E2)"
for s in 0 1 2; do for st in 25024 100000 500000; do
  f=dmc_cheetah_run_ens5_s$s/head_corr_$st.json
  MODAL_PROFILE=$DR modal volume ls deeprl-runs dmc_cheetah_run_ens5_s$s 2>/dev/null | grep -q "head_corr_$st.json" && echo "   $f: done" || echo "   $f: missing"
done; done
check_dr() {  # run-prefix seeds steps suffix
  for s in $2; do for st in $3; do
    d=$1_s$s/overtrain_${st}_lr1_cellc$4
    if MODAL_PROFILE=$DR modal volume ls deeprl-runs $d 2>/dev/null | grep -q results.csv; then s2=done
    elif MODAL_PROFILE=$DR modal volume ls deeprl-runs $d >/dev/null 2>&1; then s2="started (no results yet)"
    else s2=missing; fi
    echo "   $d: $s2"
  done; done
}
echo "-- disagreement penalty on the 5-head agent (E3)"
check_dr dmc_cheetah_run_ens5 "0 1 2" "100000 500000" _dp1
echo "-- cheetah seeds 3-4"
check_dr dmc_cheetah_run "3 4" "25024 50016 100000 500000" ""
echo "-- walker-walk"
check_dr dmc_walker_walk "0 1 2" "25024 100000 500000" ""
rm -rf $T

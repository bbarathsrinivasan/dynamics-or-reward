#!/usr/bin/env bash
# One stage of the three-account plan (see EXPERIMENTS.md). Submits jobs, returns, and writes every launch to launch_log.csv.
#   bash scripts/launch_parallel.sh barath 1 | barath 2 | yousha 1 | yousha 2 | friend 1 | friend 2 | friend 3 | friend 4 | friend 5
#   add DRY=1 in front to only print the commands
set -o pipefail
ACC="${1:?account: barath, yousha or friend}"; STAGE="${2:?stage number}"
DOR="$(cd "$(dirname "$0")/.." && pwd)"; DRM="$DOR/../dreamer-exploitation"; LOG="$DOR/launch_log.csv"
case "$ACC" in barath) export MODAL_PROFILE="${P:-bbasavar}";; yousha) export MODAL_PROFILE=yousha;; friend) export MODAL_PROFILE=friend;; *) echo "unknown account $ACC"; exit 1;; esac
if [ -z "${DRY:-}" ]; then
  modal volume list >/dev/null 2>&1 || { echo "Cannot sign in with Modal profile '$MODAL_PROFILE'. Check: modal profile list"; exit 1; }
  if [ -f "$LOG" ] && grep -q ",$ACC,$STAGE,.*,ok," "$LOG" && [ -z "${AGAIN:-}" ]; then
    echo "Stage $STAGE of $ACC was already launched (launch_log.csv). Running it twice would overwrite results. Use AGAIN=1 to repeat."; exit 1; fi
fi
[ -n "${DRY:-}" ] || [ -f "$LOG" ] || echo "time,account,stage,test,status,command" > "$LOG"
go() {  # test label, folder, command...
  local t="$1" d="$2"; shift 2
  echo; echo "== $t: $*"
  [ -n "${DRY:-}" ] && return
  local s=ok; (cd "$d" && "$@") || s=FAILED
  echo "$(date '+%F %T'),$ACC,$STAGE,$t,$s,\"$*\"" >> "$LOG"
}
R10=cheetah_s0,cheetah_s1,cheetah_s2,cheetah_s3,cheetah_s4,cheetah_s5,cheetah_s6,cheetah_s7,cheetah_s8,cheetah_s9
W5=walkerrun_s0,walkerrun_s1,walkerrun_s2,walkerrun_s3,walkerrun_s4
EV="--n_starts 20 --horizon 500 --horizon_eval 100"; ONE="--dyn_elites 1 --rew_elites 1"
frozen() { go "$1" "$DOR" env DOR_GPU=none modal run --detach modal_run.py --mode overtrain --no-wait --ot-runs "$2" --ot-epochs 20,50 --ot-ks 25 --ot-tag "$3" --extra "$4 $EV"; }
train() { go "$1" "$DOR" env DOR_GPU=T4 modal run --detach modal_run.py --mode full --no-wait --tasks "$2" --seeds "$3" "${@:4}"; }
fixed() { go "$1" "$DOR" env DOR_GPU=none modal run --detach modal_run.py --mode fixed --ot-runs "$2"; }
dream() { go "$1" "$DRM" modal run --detach modal_app.py::overnight --tasks "$2" --seed "$3" "${@:4}"; }
case "$ACC$STAGE" in
  barath1)
    frozen T12 $R10 hz_rf100 "$ONE --refit independent --refit_hidden 100"
    frozen T12 $R10 hz_rf350 "$ONE --refit independent --refit_hidden 350"
    frozen T13 $R10 hz_rf200e "--refit independent --refit_hidden 200"
    frozen T13 $R10 hz_rf504e "--refit independent --refit_hidden 504";;
  barath2) fixed T11+T12+T13 $R10,walker_s0,walker_s1,walker_s2,walker_s3,walker_s4;;
  yousha1)
    for s in 0 1 2; do
      dream T15 dmc_walker_walk $s --extra env.train_ratio=256 --run-suffix _tr256
      dream T15 dmc_cheetah_run $s --extra env.train_ratio=256 --run-suffix _tr256
      dream T15 dmc_cheetah_run $s --extra env.train_ratio=1024 --run-suffix _tr1024
    done;;
  yousha2)  # score the new runs; also the cheetah ratio-512 baseline, with the same settings
    for r in dmc_walker_walk_tr256 dmc_cheetah_run_tr256 dmc_cheetah_run_tr1024 dmc_cheetah_run; do for s in 0 1 2; do
      x=(); case $r in *_tr*) x=(--extra "env.train_ratio=${r##*_tr}");; esac
      go T15 "$DRM" modal run --detach modal_app.py::cellc --name ${r}_s$s --task "${r%_tr*}" --steps 25024,50016,100000,250016,500000 --out-name analysis_t15 ${x[@]+"${x[@]}"} &
      sleep 8
    done; done; wait;;
  friend1)
    train T16 walkerrun 5
    train T14 cheetah 10 --run-suffix wide --extra "--model_hidden 504 --rew_hidden 200"
    train T14 walker 5 --run-suffix wide --extra "--model_hidden 504 --rew_hidden 200"
    for s in 3 4; do dream T17 dmc_walker_walk $s; dream T17 dmc_cheetah_run $s; done;;
  friend2)
    frozen T16 $W5 hz_single "$ONE"
    frozen T16 $W5 hz_ens ""
    for t in dmc_walker_walk dmc_cheetah_run; do
      go T17 "$DRM" modal run --detach modal_app.py::overtrain_sweep --task $t --seeds 3,4 --ckpt-steps 25024,100000,500000 --updates 0,500,1000,2000,4000,8000,16000,32000
    done;;
  friend3) fixed T16 $W5;;
  friend4)  # why did the wide cheetah agents collapse? + two really new Dreamer cheetah seeds
    train T18 cheetah 5 --run-suffix ctl
    train T19 cheetah 5 --run-suffix widelow --extra "--model_hidden 504 --rew_hidden 200 --utd 5"
    for s in 5 6; do dream T17 dmc_cheetah_run $s; done;;
  friend5)
    go T17 "$DRM" modal run --detach modal_app.py::overtrain_sweep --task dmc_cheetah_run --seeds 5,6 --ckpt-steps 25024,100000,500000 --updates 0,500,1000,2000,4000,8000,16000,32000;;
  *) echo "no stage $STAGE for $ACC"; exit 1;;
esac
echo; [ -n "${DRY:-}" ] && echo "(dry run, nothing launched)" || { echo "Launched. Recorded in launch_log.csv:"; tail -n 16 "$LOG" | grep ",$ACC,$STAGE," | cut -d, -f1-5; }

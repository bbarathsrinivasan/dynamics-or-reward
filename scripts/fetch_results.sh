#!/usr/bin/env bash
# Download the Dec 1-2 results (small files only, no checkpoints) from both Modal workspaces.
#   bash scripts/fetch_results.sh            # -> results_dec2/
#   bash scripts/fetch_results.sh other_dir
# MBPO: volume dor-runs (profile bbasavar). Dreamer: volume deeprl-runs (profile yousha).
set -u
cd "$(dirname "$0")/.."
MB=${MB_PROFILE:-bbasavar}
DR=${DR_PROFILE:-yousha}
OUT=${1:-results_dec2}
SKIP='\.(pt|pth|ckpt|npz|npy|pkl|mp4|gif)$'   # model checkpoints, buffers, videos stay in the volume
mkdir -p "$OUT"
NOK=0; NFAIL=0

# entries <profile> <volume> <dir> -> lines "file|dir <path from volume root>"
entries() {
  MODAL_PROFILE=$1 modal volume ls --json "$2" "$3" 2>/dev/null | python3 -c '
import json, sys, posixpath
base = sys.argv[1].strip("/")
try:
    items = json.load(sys.stdin)
except Exception:
    sys.exit(0)
for it in items:
    name = str(it.get("Filename", it.get("filename", it.get("path", "")))).strip("/")
    kind = str(it.get("Type", it.get("type", ""))).lower()
    if not name:
        continue
    if not name.startswith(base + "/"):
        name = posixpath.join(base, posixpath.basename(name))
    print(("dir" if "dir" in kind else "file") + " " + name)
' "$3"
}

# fetch <profile> <volume> <dir> <local root> <depth>: every small file under dir, keeping the layout
fetch() {
  local p=$1 v=$2 d=$3 root=$4 depth=$5 kind path
  while read -r kind path; do
    [ -z "$path" ] && continue
    if [ "$kind" = dir ]; then
      [ "$depth" -gt 0 ] && fetch "$p" "$v" "$path" "$root" $((depth - 1))
    elif ! echo "$path" | grep -qE "$SKIP"; then
      mkdir -p "$root/$(dirname "$path")"
      if MODAL_PROFILE=$p modal volume get --force "$v" "$path" "$root/$path" >/dev/null 2>&1; then
        NOK=$((NOK + 1))
      else
        NFAIL=$((NFAIL + 1)); echo "   FAILED: $v/$path"
      fi
    fi
  done < <(entries "$p" "$v" "$d")
}

echo "== MBPO training runs (metrics + evals)"
for r in cheetahsh_s0 cheetahsh_s1 cheetahsh_s2 cheetah_s3 cheetah_s4; do
  echo " $r"; fetch "$MB" dor-runs "runs/$r" "$OUT/mbpo" 2
done

echo "== MBPO stress tests"
entries "$MB" dor-runs overtrain | while read -r kind path; do
  n=$(basename "$path")
  case "$n" in walker_*|cheetahsh_*|cheetah_s3_*|cheetah_s4_*) echo "$path";; esac
done > "$OUT/.mbpo_ot_list"
while read -r path; do
  echo " $(basename "$path")"; fetch "$MB" dor-runs "$path" "$OUT/mbpo" 2
done < "$OUT/.mbpo_ot_list"

echo "== Dreamer (head correlation, penalty, seeds 3-4, walker)"
for r in dmc_cheetah_run_ens5_s0 dmc_cheetah_run_ens5_s1 dmc_cheetah_run_ens5_s2 \
         dmc_cheetah_run_s3 dmc_cheetah_run_s4 dmc_walker_walk_s0 dmc_walker_walk_s1 dmc_walker_walk_s2; do
  echo " $r"
  while read -r kind path; do
    n=$(basename "$path")
    if [ "$kind" = dir ]; then
      case "$n" in overtrain_*) fetch "$DR" deeprl-runs "$path" "$OUT/dreamer" 2;; esac
    else
      case "$n" in head_corr_*|*.json|*.jsonl|*.csv|*.yaml)
        mkdir -p "$OUT/dreamer/$r"
        MODAL_PROFILE=$DR modal volume get --force deeprl-runs "$path" "$OUT/dreamer/$path" >/dev/null 2>&1 \
          && NOK=$((NOK + 1)) || { NFAIL=$((NFAIL + 1)); echo "   FAILED: $path"; };;
      esac
    fi
  done < <(entries "$DR" deeprl-runs "$r")
done
rm -f "$OUT/.mbpo_ot_list"

echo
echo "Downloaded $NOK files, $NFAIL failed, into $OUT/"
du -sh "$OUT" 2>/dev/null

"""How MBPO's exploitation errors grow with horizon, from the per-step JSONs of horizon_eval.py and overtrain.py --horizon_eval.

    python scripts/horizon_scaling_mbpo.py <folder> [<folder> ...] --out results/horizon_scaling_mbpo

Searches each folder for  <run>/horizon/e<epoch>_<ens|single>.json  (normal checkpoints)
and                       <run>_e<epoch>_k<k>_<tag>/horizon/u<updates>.json  (frozen test).
Per run, over H = 3..15 (the window used for Dreamer):
  exp_*  slope of log mean|error of the H-step return| against log H (independent errors: 1.5 dynamics, 0.5 reward; one sign: 2 and 1)
  coh_*  |mean error| / mean |error| over start states at H = 15 (1 = every start has the same sign)
  sgn_*  the same with its sign (+1 = over-optimistic from every start, -1 = pessimistic from every start)
  gap    D - A at H = 100
"""
import argparse, csv, glob, json, os, re
from collections import defaultdict
import numpy as np

p = argparse.ArgumentParser(); p.add_argument("roots", nargs="+"); p.add_argument("--out", default="results/horizon_scaling_mbpo")
a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
h = np.arange(3, 16); rows = []; seen = set()
for root in a.roots:
    for f in sorted(glob.glob(f"{root}/**/horizon/*.json", recursive=True)):
        run, name = f.split(os.sep)[-3], os.path.basename(f)[:-5]
        fr = re.fullmatch(r"([a-z]+)_s(\d+)_e(\d+)_k\d+_(\w+)", run); no = re.fullmatch(r"([a-z]+)_s(\d+)", run)
        if fr and name.startswith("u"):
            r = dict(kind="frozen", task=fr[1], seed=int(fr[2]), epoch=int(fr[3]), model=fr[4], updates=int(name[1:]))
        elif no and (m := re.fullmatch(r"e(\d+)_(\w+)", name)):
            r = dict(kind="normal", task=no[1], seed=int(no[2]), epoch=int(m[1]), model=m[2], updates=0)
        else:
            continue
        if tuple(r.values()) in seen:
            continue
        seen.add(tuple(r.values()))
        A, B, C, D = [np.cumsum(np.array(json.load(open(f))["steps"][c]), 0) for c in "ABCD"]
        for n, e in (("dyn", .5 * ((C - A) + (D - B))), ("rew", B - A)):
            r[f"exp_{n}"] = float(np.polyfit(np.log(h), np.log(np.abs(e[2:15]).mean(1)), 1)[0])
            r[f"coh_{n}"] = float(abs(e[14].mean()) / np.abs(e[14]).mean())
            r[f"sgn_{n}"] = float(e[14].mean() / np.abs(e[14]).mean())
        r["gap"] = float((D - A)[min(99, len(A) - 1)].mean())
        rows.append(r)
if not rows:
    raise SystemExit("no horizon/*.json found under " + ", ".join(a.roots))
with open(f"{a.out}/horizon_scaling_mbpo.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, rows[0].keys()); w.writeheader(); w.writerows(rows)
G = defaultdict(list)
for r in rows:
    G[(r["kind"], r["task"], r["epoch"], r["model"], r["updates"])].append(r)
print(f"{'kind':7s}{'task':9s}{'epoch':>5s} {'model':10s}{'updates':>8s}  n  exp_dyn exp_rew coh_dyn coh_rew     gap")
for k in sorted(G):
    v = [np.mean([r[c] for r in G[k]]) for c in ("exp_dyn", "exp_rew", "coh_dyn", "coh_rew", "gap")]
    print(f"{k[0]:7s}{k[1]:9s}{k[2]:5d} {k[3]:10s}{k[4]:8d} {len(G[k]):2d}  {v[0]:7.2f} {v[1]:7.2f} {v[2]:7.2f} {v[3]:7.2f} {v[4]:+7.2f}")
fz = defaultdict(dict)
for r in rows:
    if r["kind"] == "frozen":
        fz[(r["task"], r["epoch"], r["model"], r["seed"])][r["updates"]] = r
pairs = [(d[min(d)], d[max(d)]) for d in fz.values() if len(d) > 1]
for c in ("exp_dyn", "coh_dyn", "sgn_dyn", "exp_rew", "coh_rew", "sgn_rew") if pairs else ():
    print(f"frozen {c}: start {np.mean([x[c] for x, _ in pairs]):.2f} -> end {np.mean([y[c] for _, y in pairs]):.2f}, "
          f"raised in {sum(y[c] > x[c] for x, y in pairs)}/{len(pairs)}")

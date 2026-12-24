"""Does optimising a policy inside a frozen model turn random model errors into systematic ones?

    python scripts/error_coherence.py --out results/error_coherence

Per start state (Dreamer per_step.parquet), before (0 updates) and after (32k) frozen-model training:
  exponent   slope of log mean|error over the first H steps| against log H, H = 3..15.
             Independent errors predict H^1.5 (dynamics) and H^0.5 (reward); errors of one sign predict H^2 and H^1.
  coherence  |mean error| / mean |error| over start states at H = 15 (1 = every start has the same sign).
dyn_split    dynamics part of the four-cell split
dyn_replay   C - (the model's own actions replayed in the simulator): same actions on both sides, so policy noise cannot matter
rew_real     reward-model error on real states, B - A
"""
import argparse, glob, os, re
from collections import defaultdict
import numpy as np
import pandas as pd

p = argparse.ArgumentParser(); p.add_argument("--root", default="."); p.add_argument("--out", default="results/error_coherence")
a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
runs = {}
for f in sorted(glob.glob(f"{a.root}/results_dec*/dreamer/dmc_*_s[0-9]/overtrain_*_lr1_cellc/u*/per_step.parquet")):
    m = re.search(r"dmc_(cheetah_run|walker_walk|walker_run)_s(\d)/overtrain_(\d+)_lr1_cellc/u(\d+)/", f)
    if m and int(m[4]) in (0, 32000):
        runs[(m[1], int(m[3]), int(m[2]), int(m[4]))] = f
h = np.arange(3, 16)
rows = []
for (t, c, s, u), f in sorted(runs.items()):
    d = pd.read_parquet(f)
    A, B, C, D, Rp = [np.cumsum(d.pivot(index="k", columns="start", values=q).values, 0)
                      for q in ("r_real", "r_hat_post", "r_C_closed", "r_hat_closed", "r_replay_imag")]
    r = dict(task=t, ckpt=c, seed=s, updates=u)
    for n, e in (("dyn_split", .5 * ((C - A) + (D - B))), ("dyn_replay", C - Rp), ("rew_real", B - A)):
        r[f"exp_{n}"] = np.polyfit(np.log(h), np.log(np.abs(e[2:15]).mean(1)), 1)[0]
        r[f"coh_{n}"] = abs(e[14].mean()) / np.abs(e[14]).mean()
        r[f"sgn_{n}"] = e[14].mean() / np.abs(e[14]).mean()  # signed: +1 = the model is over-optimistic from every start
    rows.append(r)
df = pd.DataFrame(rows); df.to_csv(f"{a.out}/error_coherence.csv", index=False)
w = df.pivot(index=["task", "ckpt", "seed"], columns="updates")
print(f"{len(w)} agents")
for n in ("dyn_split", "dyn_replay", "rew_real"):
    for q in ("exp", "coh", "sgn"):
        b, e = w[(f"{q}_{n}", 0)], w[(f"{q}_{n}", 32000)]
        print(f"{q}_{n:11s} before {b.mean():.2f} (sd {b.std():.2f})  after {e.mean():.2f} (sd {e.std():.2f})  raised in {(e > b).sum()}/{len(w)}")

"""How do the dynamics and reward parts of the imagined-real gap grow with the evaluation horizon H?

    python scripts/horizon_scaling.py --out results/horizon_scaling

Reads the per-step cells saved by dreamer-exploitation/analysis/overtrain.py (results_dec*/dreamer/.../per_step.parquet),
accumulates A, B, C, D over the first H agent steps WITHOUT discounting and fits log(part) = a + b log(H).
Prediction: b = 2 for the dynamics part (state error itself grows with k), b = 1 for the reward error on real states (B - A).
The fit window is H = 3..15 (the training horizon); past it the bounded reward saturates the dynamics part.
Intervals: bootstrap over training seeds (only 3-5 seeds, so they are rough).
"""
import argparse, csv, glob, os, re
from collections import defaultdict
import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--root", default=".")
p.add_argument("--out", default="results/horizon_scaling")
p.add_argument("--lo", type=int, default=3)
p.add_argument("--hi", type=int, default=15)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)

runs = {}
for f in sorted(glob.glob(f"{a.root}/results_dec*/dreamer/dmc_*_s[0-9]/overtrain_*_lr1_cellc/u*/per_step.parquet")):
    m = re.search(r"dmc_(cheetah_run|walker_walk|walker_run)_s(\d)/overtrain_(\d+)_lr1_cellc/u(\d+)/", f)
    if m and int(m[4]) in (0, 32000):
        runs[(m[1], int(m[3]), int(m[4]), int(m[2]))] = f  # later result folders overwrite earlier copies
G = defaultdict(list)
for (t, c, u, s), f in sorted(runs.items()):
    d = pd.read_parquet(f).groupby("k")[["r_real", "r_hat_post", "r_C_closed", "r_hat_closed"]].mean()
    A, B, C, D = np.cumsum(d.values, 0).T
    G[(t, c, u)].append(np.stack([.5 * ((C - A) + (D - B)), .5 * ((B - A) + (D - C)), B - A, D - A]))


def slope(y):
    h = np.arange(a.lo, a.hi + 1); v = y[a.lo - 1:a.hi]
    return np.polyfit(np.log(h), np.log(v), 1)[0] if (v > 0).all() else np.nan


rng = np.random.default_rng(0)
rows = []
for k, v in sorted(G.items()):
    x = np.stack(v); n = len(x); r = dict(task=k[0], ckpt=k[1], updates=k[2], seeds=n)
    boots = [x[rng.integers(0, n, n)].mean(0) for _ in range(2000)]
    for name, i in (("dyn", 0), ("rew", 1), ("rew_on_real", 2)):
        b = np.array([slope(z[i]) for z in boots]); ok = np.isfinite(b)
        r[f"exp_{name}"] = slope(x.mean(0)[i])
        r[f"exp_{name}_lo"], r[f"exp_{name}_hi"] = np.percentile(b[ok], [2.5, 97.5]) if ok.mean() > .95 else (np.nan, np.nan)
    m = x.mean(0)
    for H in (5, 15, 30, 60):
        r[f"dyn_H{H}"], r[f"rew_H{H}"], r[f"gap_H{H}"] = m[0][H - 1], m[1][H - 1], m[3][H - 1]
    above = np.where(m[0] < m[1])[0]
    r["crossover_H"] = 1 if len(above) == 0 else (int(above[-1]) + 2 if above[-1] < 59 else np.inf)
    rows.append(r)
with open(f"{a.out}/horizon_scaling.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows:
    print(f"{r['task']:11s} {r['ckpt']:6d} u={r['updates']:5d} n={r['seeds']} | dyn {r['exp_dyn']:.2f} [{r['exp_dyn_lo']:.2f},{r['exp_dyn_hi']:.2f}]"
          f" | rew on real {r['exp_rew_on_real']:.2f} [{r['exp_rew_on_real_lo']:.2f},{r['exp_rew_on_real_hi']:.2f}] | crossover H {r['crossover_H']}"
          f" | dyn@15 {r['dyn_H15']:.2f}")

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 3, figsize=(12, 3.9), sharey=False)
h = np.arange(1, 61); col = {25024: "#9ecae1", 50016: "#6baed6", 100000: "#3182bd", 500000: "#08519c"}
cr = {25024: "#fdbe85", 50016: "#fd8d3c", 100000: "#e6550d", 500000: "#a63603"}
for j, t in enumerate(("cheetah_run", "walker_walk", "walker_run")):
    for (tt, c, u), v in sorted(G.items()):
        if tt == t and u == 32000:
            m = np.stack(v).mean(0)
            ax[j].loglog(h[2:], m[0][2:], color=col[c], lw=2, label=f"dynamics, {round(c/1000)}k")
            ax[j].loglog(h[2:], m[2][2:], color=cr[c], lw=2, ls="--", label=f"reward on real states, {round(c/1000)}k")
    y = ax[j].get_ylim(); ax[j].loglog(h[2:20], .05 * h[2:20] ** 2., "k:", lw=1); ax[j].text(13, .05 * 13 ** 2 * .45, "$H^2$")
    ax[j].loglog(h[2:20], .012 * h[2:20], "k:", lw=1); ax[j].text(13, .012 * 13 * .45, "$H$")
    ax[j].axvline(15, color=".7", lw=.8); ax[j].set_title(t.replace("_", " ")); ax[j].set_xlabel("evaluation horizon H (agent steps)")
    ax[j].set_xticks([3, 5, 10, 15, 30, 60], [3, 5, 10, 15, 30, 60]); ax[j].minorticks_off(); ax[j].spines[["top", "right"]].set_visible(False)
    ax[j].legend(fontsize=6, frameon=False, loc="upper left")
ax[0].set_ylabel("error in return"); fig.tight_layout(); fig.savefig(f"{a.out}/horizon_scaling.png", dpi=160)

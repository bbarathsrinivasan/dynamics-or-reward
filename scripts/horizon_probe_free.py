"""Growth of the dynamics error with horizon, without the probe (DreamerV3, frozen test, 32k updates).

    python3 scripts/horizon_probe_free.py

D - B = learned dynamics minus real dynamics, both scored with the LEARNED reward. It needs no probe. The split used elsewhere,
0.5[(C-A)+(D-B)], needs cell C, and the probe behind C is only validated at 500k (see RESULTS.md, section 8).
Exponent: slope of log |mean error| against log H, H = 3..15, seeds averaged first. nan = the mean error changes sign.
"""
import glob, re
from collections import defaultdict
import numpy as np, pandas as pd

G = defaultdict(dict)
for f in glob.glob("results_dec*/dreamer/dmc_*/overtrain_*_lr1_cellc/u*/per_step.parquet"):
    m = re.search(r"dmc_(cheetah_run|walker_walk|walker_run)_s(\d)/overtrain_(\d+)_lr1_cellc/u(\d+)/", f)
    if m and int(m[4]) in (0, 32000):
        d = pd.read_parquet(f)
        A, B, C, D = [np.cumsum(d.pivot(index="k", columns="start", values=q).values, 0)[:30] for q in ("r_real", "r_hat_post", "r_C_closed", "r_hat_closed")]
        G[m[1], int(m[3]), int(m[4])][int(m[2])] = np.stack([D - B, .5 * ((C - A) + (D - B)), B - A])


def slope(v):
    v = v[2:15]
    return np.polyfit(np.log(np.arange(3, 16)), np.log(np.abs(v)), 1)[0] if (np.sign(v) == np.sign(v[-1])).all() else np.nan


runs = defaultdict(list)
print("after 32k updates                 D-B (no probe)   split (probe)   B-A (reward, no probe)")
for t, c, u in sorted(G):
    s = G[t, c, u]
    m = np.mean([x.mean(-1) for x in s.values()], 0)
    if u:
        print(f"{t:12s}{c:7d} n={len(s)}" + "".join(f"{slope(m[i]):16.2f}" for i in range(3)))
    for k, x in s.items():
        e = x[0][14]; runs[t, k, u].append(e.mean() / np.abs(e).mean())
k = sorted({x[:2] for x in runs}); a = np.array([[np.mean(runs[i + (u,)]) for u in (0, 32000)] for i in k])
print(f"alignment of D-B at H=15: {a[:, 0].mean():+.2f} -> {a[:, 1].mean():+.2f}, up in {(a[:, 1] > a[:, 0]).sum()}/{len(a)} runs")

"""Does the Dreamer alignment result survive without the probe, and on the checkpoints where the probe passed the planted-error test?

    python3 scripts/alignment_probe_free.py

total  D - A   predicted minus real return: no probe, no split
split  dynamics part 0.5[(C-A)+(D-B)], needs the probe (validated at 500k: walker walk slope 0.92-0.94, cheetah 0.48 at H=15, 0.74 at H=30)
"""
import glob, re, itertools
import numpy as np, pandas as pd

R = {}
for f in glob.glob("results_dec*/dreamer/dmc_*/overtrain_*_lr1_cellc/u*/per_step.parquet"):
    m = re.search(r"dmc_(cheetah_run|walker_walk|walker_run)_s(\d)/overtrain_(\d+)_lr1_cellc/u(\d+)/", f)
    if not m or int(m[4]) not in (0, 32000):
        continue
    d = pd.read_parquet(f)
    for st, q in (("all starts", d), ("reset starts", d[d.t0 == 0])):
        for H in (15, 30):
            A, B, C, D = [q[q.k <= H].groupby("start")[c].sum() for c in ("r_real", "r_hat_post", "r_C_closed", "r_hat_closed")]
            for n, e in (("total", D - A), ("split", .5 * ((C - A) + (D - B)))):
                R[(n, st, H, m[1], int(m[2]), int(m[3]), int(m[4]))] = e.mean() / e.abs().mean()
s = pd.Series(R).unstack().dropna()
flip = lambda x: np.mean([abs(np.dot(q, x)) >= abs(x.sum()) - 1e-12 for q in itertools.product([1, -1], repeat=len(x))])  # noqa: E731
print(f"{'error':7s}{'starts':14s}{'H':>3s} {'checkpoints':12s}{'task':13s}{'runs':>5s}{'before':>8s}{'after':>7s}  up     p")
for n in ("total", "split"):
    for st in ("all starts", "reset starts"):
        for H in (15, 30):
            for lab, ck in (("all", None), ("500k only", [500000])):
                w = s.loc[n, st, H]; w = w if ck is None else w[w.index.get_level_values(2).isin(ck)]
                for t in ("all",) + (("cheetah_run", "walker_walk", "walker_run") if ck and st == "all starts" else ()):
                    v = w if t == "all" else w[w.index.get_level_values(0) == t]
                    r = v.groupby(level=[0, 1]).mean(); x = (r[32000] - r[0]).values
                    print(f"{n:7s}{st:14s}{H:3d} {lab:12s}{t:13s}{len(r):5d}{r[0].mean():+8.2f}{r[32000].mean():+7.2f}  {(x > 0).sum()}/{len(x)}  {flip(x):.4f}")

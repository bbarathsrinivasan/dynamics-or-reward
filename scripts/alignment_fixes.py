"""Which fixes stop errors from aligning? Signed alignment (H = 15) at 0 and 32k frozen updates for every Dreamer variant.

    python3 scripts/alignment_fixes.py

Each variant is compared with the plain agent on the same task, checkpoint and seed when it exists; values are averaged per training run.
"""
import glob, re, itertools
import numpy as np, pandas as pd

rows = {}
for f in sorted(glob.glob("results_dec*/dreamer/dmc_*/overtrain_*_lr1_cellc*/u*/per_step.parquet")):
    m = re.search(r"dmc_(cheetah_run|walker_walk|walker_run)(_ens5)?_s(\d)/overtrain_(\d+)_lr1_cellc(_\w+)?/u(\d+)/", f)
    if not m or int(m[6]) not in (0, 32000):
        continue
    d = pd.read_parquet(f)
    A, B, C, D = [np.cumsum(d.pivot(index="k", columns="start", values=q).values, 0) for q in ("r_real", "r_hat_post", "r_C_closed", "r_hat_closed")]
    dy, rw = (.5 * ((C - A) + (D - B)))[14], (B - A)[14]
    rows[((m[2] or "") + (m[5] or "") or "plain", m[1], int(m[4]), int(m[3]), int(m[6]))] = (
        dy.mean() / np.abs(dy).mean(), rw.mean() / np.abs(rw).mean(), (D - A)[14].mean(), A[14].mean())
s = pd.DataFrame.from_dict(rows, orient="index", columns=["dyn", "rew", "gap", "real"])
s.index = pd.MultiIndex.from_tuples(s.index, names=["variant", "task", "ckpt", "seed", "u"])
w = s.unstack("u").dropna()
sf = lambda x: np.mean([abs(np.dot(q, x)) >= abs(x.sum()) - 1e-12 for q in itertools.product([1, -1], repeat=len(x))])  # noqa: E731
for v in w.index.unique("variant"):
    a = w.loc[v]; k = a.index.intersection(w.loc["plain"].index)
    print(f"\n{v}: {len(a)} agents, {len(a.groupby(level=['task','seed']))} runs; ckpts {sorted(set(a.index.get_level_values('ckpt')))}")
    r = a.groupby(level=["task", "seed"]).mean()
    for q in ("dyn", "rew", "gap", "real"):
        print(f"  {q:4s} {r[(q,0)].mean():+.2f} -> {r[(q,32000)].mean():+.2f}", end="")
        if v != "plain" and len(k):
            x = (a.loc[k, (q, 32000)] - w.loc["plain"].loc[k, (q, 32000)]).groupby(level=["task", "seed"]).mean().values
            pr = w.loc["plain"].loc[k].groupby(level=["task", "seed"]).mean()[(q, 32000)].mean()
            print(f"   | plain on the same {len(k)} agents ends at {pr:+.2f}; difference {x.mean():+.2f}, lower in {(x < 0).sum()}/{len(x)} runs, p={sf(x):.3f}", end="")
        print()
print("\nT5: 5 heads sharing one GRU vs plain, by task (dynamics alignment after 32k updates, same checkpoints and seeds)")
if "_ens5" in w.index.unique("variant"):
    a, b = w.loc["_ens5"], w.loc["plain"]; k = a.index.intersection(b.index)
    for t in k.unique("task"):
        kk = k[k.get_level_values("task") == t]
        x = [d.loc[kk, ("dyn", 32000)].groupby(level="seed").mean() for d in (a, b)]
        print(f"  {t:12s} {len(x[0])} runs: 5 heads {x[0].mean():+.2f}, plain {x[1].mean():+.2f}, per run difference " + ", ".join(f"{v:+.2f}" for v in x[0] - x[1]))
    x = (a.loc[k, ("dyn", 32000)] - b.loc[k, ("dyn", 32000)]).groupby(level=["task", "seed"]).mean().values
    print(f"  all {len(x)} runs: difference {x.mean():+.2f}, p={sf(x):.3f}")

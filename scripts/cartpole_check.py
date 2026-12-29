"""T7 / T8 (written Dec 28): does the Dreamer alignment effect hold on cartpole swing-up, and does the distance penalty lower it?

    python3 scripts/cartpole_check.py
Full gap D - A needs no probe. Alignment = mean error / mean |error| over start states.
"""
import glob, re
import numpy as np, pandas as pd

rows = []
for f in glob.glob("results_dec*/dreamer/dmc_*/overtrain_*_lr1_cellc*/u*/per_step.parquet"):
    m = re.search(r"dmc_(cartpole_swingup|cheetah_run|walker_walk|walker_run)_s(\d)/overtrain_(100000|500000)_lr1_cellc(_dist10)?/u(\d+)/", f)
    if not m or int(m[5]) not in (0, 4000, 32000):
        continue
    d = pd.read_parquet(f)
    for st, q in (("all", d), ("reset", d[d.t0 == 0])):
        for H in (15, 30):
            A, B, C, D = [q[q.k <= H].groupby("start")[c].sum() for c in ("r_real", "r_hat_post", "r_C_closed", "r_hat_closed")]
            e, y = D - A, .5 * ((C - A) + (D - B))
            rows.append(dict(task=m[1], pen=bool(m[4]), ck=int(m[3]), seed=int(m[2]), u=int(m[5]), st=st, H=H, al=e.mean() / e.abs().mean(),
                             gap=e.mean(), abs=e.abs().mean(), aldyn=y.mean() / y.abs().mean(), real=A.mean()))
T = pd.DataFrame(rows).drop_duplicates(["task", "pen", "ck", "seed", "u", "st", "H"])
if __name__ == "__main__":
    c = T[T.task == "cartpole_swingup"]
    for st in ("all", "reset"):
        for H in (15, 30):
            print(f"\ncartpole, {st} starts, H={H}")
            print(c[(c.st == st) & (c.H == H)].pivot_table(index=["ck", "seed", "pen"], columns="u", values=["al", "gap", "real"]).round(2).to_string())
    print("\nsize of the error by task (all starts, H=15, no penalty, mean over agents)")
    print(T[(T.st == "all") & (T.H == 15) & ~T.pen].groupby(["task", "ck", "u"])[["al", "aldyn", "gap", "abs", "real"]].mean().round(2).to_string())

"""T15: DreamerV3, NORMAL training, updates per real step (train ratio 256, 512, 1024), walker walk and cheetah run, 3 seeds each.

    python3 scripts/train_ratio.py --build   # needs pandas, pyarrow and the archive in ../results_all: writes data/dreamer_train_ratio.csv
    python3 scripts/train_ratio.py           # prints the tables and tests from that CSV
Gap = imagined return minus real return of the same policy (D - A). Main outcome: gap at H = 15, 500k steps, against log2(ratio), exact
permutation test over the 9 runs of a task. Return = mean of the last 5 evaluations. Walker 512 and 1024 were known before the prediction.
"""
import glob, itertools, json, os, sys
import numpy as np, pandas as pd
OUT = "data/dreamer_train_ratio.csv"; COLS = ["R_real", "R_model", "gap_closed", "dyn_shap_closed", "rew_shap_closed"]
if "--build" in sys.argv:
    S = []
    for task in ("walker_walk", "cheetah_run"):
        for ratio, tag in ((256, "_tr256"), (512, ""), (1024, "_tr1024")):
            for s in range(3):
                d = f"../results_all/yousha/deeprl-runs/dmc_{task}{tag}_s{s}"
                src = "analysis_t15" if os.path.isdir(f"{d}/analysis_t15") else "analysis_cellc"
                t = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{d}/{src}/step_*/per_start.parquet"))])
                ev = [x["episode/eval_score"] for x in map(json.loads, open(f"{d}/metrics.jsonl")) if "episode/eval_score" in x]
                S.append(t[t.H.isin([15, 30])].groupby(["H", "env_step"])[COLS].mean().reset_index().assign(task=task, ratio=ratio, seed=s, final_return=np.mean(ev[-5:]), source=src))
    pd.concat(S).round(4).to_csv(OUT, index=False)
S = pd.read_csv(OUT)


def perm(ratio, y):
    x = np.log2(ratio); x = x - x.mean(); n = len(x); y = np.asarray(y); obs = abs(x @ y); hit = tot = 0
    for a in itertools.combinations(range(n), 3):
        for b in itertools.combinations([i for i in range(n) if i not in a], 3):
            w = np.ones(n); w[list(a)] = -1; w[list(b)] = 0; tot += 1; hit += abs(w @ y) >= obs - 1e-9
    return x @ y / (x @ x), hit / tot


for task in ("walker_walk", "cheetah_run"):
    print(task)
    for H in (15, 30):
        for step in (25024, 50016, 100000, 250016, 500000):
            q = S[(S.task == task) & (S.H == H) & (S.env_step == step)]; b, p = perm(q.ratio.values, q.gap_closed)
            print(f"  gap H={H} {step:6d}: " + "  ".join(f"{k}: {v:+.2f}" for k, v in q.groupby("ratio").gap_closed.mean().items()) + f"   per doubling {b:+.2f}, p={p:.3f}" + ("   <- main" if (H, step) == (15, 500000) else ""))
    q = S[(S.task == task) & (S.H == 15) & (S.env_step == 500000)]; b, p = perm(q.ratio.values, q.final_return)
    print("  final return: " + "  ".join(f"{k}: {v:.0f}" for k, v in q.groupby("ratio").final_return.mean().items()) + f"   per doubling {b:+.0f}, p={p:.3f}")

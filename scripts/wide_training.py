"""T14: does a wider dynamics model (504 instead of 200 units, 5 separate members) help NORMAL MBPO training?

    python3 scripts/wide_training.py
Final return = mean eval_return of the last 10 epochs. Main outcome: cheetah, 10 seeds each, two-sided permutation test on the mean.
"""
import csv, glob, itertools, math, os, re
import numpy as np

ROOTS = ["results_dec23/mbpo/runs", "runs_new/runs", "results_dec2/mbpo/runs"]


def load(tag):
    d = {}
    for root in ROOTS:
        for f in sorted(glob.glob(f"{root}/{tag}_s*/metrics.csv")):
            m = re.fullmatch(tag + r"_s(\d+)", os.path.basename(os.path.dirname(f))); r = list(csv.DictReader(open(f)))
            if m and len(r) >= 100 and int(m[1]) not in d:
                d[int(m[1])] = float(np.mean([float(x["eval_return"]) for x in r[-10:]]))
    return d


def perm(a, b):
    z = np.r_[a, b]; n, obs = len(a), abs(np.mean(a) - np.mean(b))
    if math.comb(len(z), n) < 2e5:
        idx = np.array(list(itertools.combinations(range(len(z)), n)))
    else:
        idx = np.array([np.random.default_rng(i).permutation(len(z))[:n] for i in range(50000)])
    s = z[idx].sum(1); return float(np.mean(np.abs(s / n - (z.sum() - s) / (len(z) - n)) >= obs - 1e-9))


for task in ("cheetah", "walker"):
    a, b = load(task), load(task + "wide")
    for n, d in (("200 units", a), ("504 units", b)):
        print(f"{task:8s}{n}  n={len(d):2d}  mean {np.mean(list(d.values())) if d else float('nan'):.0f}  below 100: {sum(x < 100 for x in d.values())}  " + " ".join(f"s{s}:{x:.0f}" for s, x in sorted(d.items())))
    if a and b:
        x, y = list(b.values()), list(a.values()); print(f"  wide - narrow {np.mean(x) - np.mean(y):+.0f}, permutation p={perm(x, y):.4f}")

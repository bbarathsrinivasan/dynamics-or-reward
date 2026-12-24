"""Shared-layer vs independent dynamics ensemble, cheetah, normal training: final real return per seed. No packages needed.

    python3 scripts/compare_returns.py

Final return = mean of column `eval_return` over the last 10 epochs of metrics.csv. Collapse = below 100.
"""
import csv, glob, math, os, re

COL = "eval_return"
ROOTS = ["runs_new/runs", "results_dec2/mbpo/runs", "results_dec23/mbpo/runs"]


def final(f, col):
    r = list(csv.DictReader(open(f)))
    v = [float(x[col]) for x in r[-10:]]
    return sum(v) / len(v), len(r)


def fisher(a, n, b, m):  # two-sided
    k, N = a + b, n + m
    p = lambda x: math.comb(n, x) * math.comb(m, k - x) / math.comb(N, k)  # noqa: E731
    return sum(p(x) for x in range(max(0, k - m), min(n, k) + 1) if p(x) <= p(a) * (1 + 1e-9))


res = {}
for name, pat in (("independent", r"cheetah_s(\d+)"), ("shared", r"cheetahshw_s(\d+)")):
    d = {}
    for root in ROOTS:
        for f in glob.glob(f"{root}/*/metrics.csv"):
            m = re.fullmatch(pat, os.path.basename(os.path.dirname(f)))
            if m and int(m[1]) not in d:
                d[int(m[1])] = final(f, COL)
    res[name] = d
    print(f"{name:12s} n={len(d)}  " + "  ".join(f"s{s}:{d[s][0]:.0f}" + ("" if d[s][1] >= 100 else f"(only {d[s][1]} epochs)") for s in sorted(d)))
c = {k: sum(x[0] < 100 for x in d.values()) for k, d in res.items()}
n = {k: len(d) for k, d in res.items()}
print(f"collapsed: shared {c['shared']}/{n['shared']}, independent {c['independent']}/{n['independent']}, Fisher two-sided p = "
      f"{fisher(c['shared'], n['shared'], c['independent'], n['independent']):.3f}")

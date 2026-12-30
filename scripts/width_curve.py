"""Model size and ensembling on the same data: how much of the damage does each one prevent?  (cheetah s0-9, 20k and 50k)

    python3 scripts/width_curve.py

T12: single model, width 100, 200, 350, 504. Prediction: real return after frozen training rises with width.
     (200 and 504 were already known when this was written, so the clean test is the "NEW RUNS ONLY" line.)
T13: width (200, 504) x members (1, 5). Prediction: the wide 5-member ensemble keeps the highest real return, and both the width
     effect and the member effect are positive. Main outcome of both tests: real return, averaged over the two checkpoints per run.
"""
import csv, glob, itertools, json, os, re, sys
from collections import defaultdict
import numpy as np

ROOT = sys.argv[1] if len(sys.argv) > 1 else "results_dec23"
flip = lambda x: float(np.mean(np.abs(np.array(list(itertools.product([1., -1.], repeat=len(x)))) @ np.asarray(x)) >= abs(np.sum(x)) - 1e-12))  # noqa: E731
R, acc = defaultdict(dict), {}
for f in glob.glob(f"{ROOT}/fixed_starts/cheetah_s?.csv"):
    for r in csv.DictReader(open(f)):
        R[r["model"], r["run"], int(r["epoch"])][r["policy"], r["starts"]] = r
for f in glob.glob(f"{ROOT}/mbpo_refit/cheetah_s*/config.json"):
    m = re.fullmatch(r"(cheetah_s\d)_e(\d+)_hz_(rf\w+)", os.path.basename(os.path.dirname(f)))
    if m:
        acc[m[3], m[1], int(m[2])] = json.load(open(f))["refit_val_mse_norm"]


def per_run(tag, get):
    out = {}
    for run in sorted({k[1] for k in R if k[0] == tag}):
        if all((tag, run, e) in R for e in (20, 50)):  # both checkpoints, or the run is left out and counted
            out[run] = np.mean([get(tag, run, e) for e in (20, 50)])
    return out


ret = lambda t, r, e: float(R[t, r, e]["adapted", "own"]["policy_return"])  # noqa: E731
old = lambda k: lambda t, r, e: float(R[t, r, e]["adapted", "old"][k])  # noqa: E731
M = {"held-out error": lambda t, r, e: acc.get((t, r, e), np.nan), "real return after": ret, "alignment after": old("align15"),
     "log typical |error|": lambda t, r, e: np.log(old("abs15")(t, r, e))}


def table(tags):
    print(f"{'':9s}{'runs':>5s}" + "".join(f"{k:>21s}" for k in M))
    for t in tags:
        v = [per_run(t, g) for g in M.values()]
        print(f"{t:9s}{len(v[0]):5d}" + "".join(f"{np.mean(list(x.values())) if x else np.nan:21.3f}" for x in v))


def test(name, x):
    x = np.asarray(x)
    print(f"  {name}: {x.mean():+.3f}, above 0 in {(x > 0).sum()}/{len(x)}, p={flip(x):.4f}" if len(x) else f"  {name}: no data yet")


W = {"rf100": 100, "rf200": 200, "rf350": 350, "rf504": 504}
print("T12: single model, four widths, same data"); table(W)
for k, g in M.items():
    v = {t: per_run(t, g) for t in W}; runs = sorted(set.intersection(*(set(x) for x in v.values())))
    test(f"{k}, slope per doubling of width", [np.polyfit(np.log2(list(W.values())), [v[t][r] for t in W], 1)[0] for r in runs])
a, b = per_run("rf350", ret), per_run("rf100", ret)
test("NEW RUNS ONLY, real return, 350 - 100", [a[r] - b[r] for r in sorted(set(a) & set(b))])
F = ("rf200", "rf504", "rf200e", "rf504e")
print("\nT13: width x members, same data (e = all 5 members)"); table(F)
for k, g in M.items():
    v = {t: per_run(t, g) for t in F}; runs = sorted(set.intersection(*(set(x) for x in v.values())))
    d = lambda f: [f(*(v[t][r] for t in F)) for r in runs]  # noqa: E731
    test(f"{k}, wide - narrow", d(lambda n, w, ne, we: (w - n + we - ne) / 2)); test(f"{k}, 5 members - 1", d(lambda n, w, ne, we: (ne - n + we - w) / 2))
    test(f"{k}, wide ensemble - best other cell", d(lambda n, w, ne, we: we - max(n, w, ne)) if k == "real return after" else d(lambda n, w, ne, we: we - ne))
a, b = per_run("rf504e", ret), per_run("rf200e", ret)
test("NEW RUNS ONLY, real return, 5 members: wide - narrow", [a[r] - b[r] for r in sorted(set(a) & set(b))])

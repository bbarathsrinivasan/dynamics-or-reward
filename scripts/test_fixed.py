"""The Dec 24 / Dec 27 predictions again, scored from FIXED start states (scripts/fixed_starts.py). Standard library + numpy.

    python3 scripts/test_fixed.py results_dec23/fixed_starts              # cheetah + walker walk (T1-T6)
    python3 scripts/test_fixed.py results_dec23/fixed_starts walkerrun_   # one task only (T16)
"""
import csv, glob, itertools, sys
from collections import defaultdict
import numpy as np

R = [r for f in glob.glob(f"{sys.argv[1]}/*.csv") for r in csv.DictReader(open(f))]
PRE = tuple(sys.argv[2:]) or ("cheetah", "walker_")  # new tasks are scored on their own, so T1 keeps its original runs
R = [r for r in R if r["run"].startswith(PRE)]
TAGS = ["single", "el2", "el3", "ens", "shared", "shsingle", "dist", "rf100", "rf200", "rf350", "rf504", "rf200e", "rf504e"]


def flip(x):
    x = np.asarray(x); n = len(x)
    s = np.array(list(itertools.product([1, -1], repeat=n))) if n <= 16 else np.random.default_rng(0).choice([1, -1], (100000, n))
    return float(np.mean(np.abs(s @ x) >= abs(x.sum()) - 1e-12))


print(f"{len({(r['run'], r['epoch'], r['model']) for r in R})} frozen tests")
for h in ("15", "30"):
    g = defaultdict(list)
    for r in R:
        g[r["model"], r["policy"], r["starts"], r["run"]].append(float(r[f"align{h}"]))
    v = {k: np.mean(x) for k, x in g.items()}
    get = lambda t, p, s: {k[3]: x for k, x in v.items() if k[:3] == (t, p, s)}  # noqa: E731
    print(f"\n=== {h}-step return\n{'variant':10s}{'runs':>5s}{'original':>10s}{'adapted, fixed':>16s}{'adapted, own':>14s}{'rise on fixed starts':>24s}")
    for t in TAGS:
        o, f, w = get(t, "original", "old"), get(t, "adapted", "old"), get(t, "adapted", "own")
        if o:
            d = [f[k] - o[k] for k in o]
            print(f"{t:10s}{len(o):5d}{np.mean(list(o.values())):+10.2f}{np.mean(list(f.values())):+16.2f}{np.mean(list(w.values())):+14.2f}{np.mean(d):+10.2f} {sum(x > 0 for x in d)}/{len(d)} p={flip(d):.3f}")
    F, O = {t: get(t, "adapted", "old") for t in TAGS}, {t: get(t, "original", "old") for t in TAGS}

    def cmp(name, a, b, rise=False):
        k = sorted(set(F[a]) & set(F[b]))
        if k:
            x = [F[a][i] - F[b][i] - (O[a][i] - O[b][i] if rise else 0) for i in k]
            print(f"  {name}: {np.mean(x):+.2f}, above 0 in {sum(q > 0 for q in x)}/{len(x)}, p={flip(x):.4f}")
    cmp("T1 single minus ensemble, rise", "single", "ens", True)
    if F["shared"]:
        i = [x for k, x in F["ens"].items() if k.startswith("cheetah_")]; s = list(F["shared"].values())
        print(f"  T2 shared {np.mean(s):+.2f} (n={len(s)}) vs independent {np.mean(i):+.2f} (n={len(i)})")
    k = sorted(set(F["single"]) & set(F["el2"]) & set(F["el3"]) & set(F["ens"]))
    if k:
        sl = [np.polyfit(np.log([1, 2, 3, 5]), [F[t][i] for t in ("single", "el2", "el3", "ens")], 1)[0] for i in k]
        print(f"  T3 slope per log(members) {np.mean(sl):+.2f}, negative in {sum(x < 0 for x in sl)}/{len(sl)}, p={flip(sl):.4f}")
    cmp("T4 penalty minus single", "dist", "single")
    cmp("T6 single shared member minus all shared", "shsingle", "shared")
    cmp("T10 same data: wide single minus narrow single, end", "rf504", "rf200")
    cmp("T10 same data: wide minus narrow, rise", "rf504", "rf200", True)

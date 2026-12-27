"""Check the predictions written on Dec 24 (project doc claude/preregistered-tests-dec24.md) for the MBPO frozen tests.

    python3 scripts/test_predictions.py results_dec23/mbpo_frozen

Alignment = mean error / mean |error| of the dynamics part over start states, 15-step return, after 100k frozen updates
(+1 = over-optimistic from every start). Averaged over checkpoints within a training run; tests are over runs.
"""
import glob, itertools, json, os, re, sys
from collections import defaultdict
import numpy as np

root = sys.argv[1] if len(sys.argv) > 1 else "results_dec23/mbpo_frozen"
V, missing = {}, []
for d in sorted(glob.glob(f"{root}/*_k25_hz_*")):
    m = re.fullmatch(r"([a-z]+)_s(\d+)_e(\d+)_k25_hz_(\w+)", os.path.basename(d))
    if not m:
        continue
    f = {int(os.path.basename(x)[1:-5]): x for x in glob.glob(f"{d}/horizon/u*.json")}
    if not {0, 100000} <= set(f):
        missing.append(os.path.basename(d)); continue
    out = []
    for u in (0, 100000):
        A, B, C, D = [np.cumsum(np.array(json.load(open(f[u]))["steps"][c], float), 0) for c in "ABCD"]
        e = (.5 * ((C - A) + (D - B)))[14]
        out += [e.mean() / np.abs(e).mean(), (D - A)[-1].mean(), A[-1].mean()]
    V[(m[4], m[1], int(m[2]), int(m[3]))] = out  # alignment, gap, real reward at 0 and at 100k
print(f"{len(V)} frozen runs read" + (f"; UNFINISHED or missing files: {', '.join(missing)}" if missing else ""))


def by_run(tag, tasks=None, epochs=(20, 50)):
    g = defaultdict(dict)
    for (t, task, s, e), v in V.items():
        if t == tag and (tasks is None or task in tasks) and e in epochs:
            g[(task, s)][e] = v
    return {k: np.mean(list(v.values()), 0) for k, v in g.items() if len(v) == len(epochs)}


def flip(x):
    x = np.asarray(x); n = len(x)
    s = np.array(list(itertools.product([1, -1], repeat=n))) if n <= 16 else np.random.default_rng(0).choice([1, -1], (100000, n))
    return float(np.mean(np.abs(s @ x) >= abs(x.sum()) - 1e-12))


def perm(a, b):
    z, n, o = np.r_[a, b], len(a), abs(np.mean(a) - np.mean(b)); r = np.random.default_rng(0)
    return float((1 + sum(abs(q[:n].mean() - q[n:].mean()) >= o - 1e-12 for q in (r.permutation(z) for _ in range(20000)))) / 20001)


NAME = dict(single="single model", el2="2 members", el3="3 members", ens="5 members", shsingle="single model, shared-size net", shared="5 members, shared layers", dist="single + distance penalty")
print(f"\n{'variant':27s}{'task':10s}{'runs':>5s}{'align before':>14s}{'after':>8s}{'gap H=100':>11s}{'real H=100':>12s}")
for t in NAME:
    for task in sorted({k[1] for k in V if k[0] == t}):
        r = np.array(list(by_run(t, [task]).values()))
        if len(r):
            m = r.mean(0); print(f"{NAME[t]:27s}{task:10s}{len(r):5d}{m[0]:+14.2f}{m[3]:+8.2f}{m[4]:+11.1f}{m[5]:12.1f}")

sg, en = by_run("single"), by_run("ens")
k = sorted(set(sg) & set(en)); new = [x for x in k if (x[0] == "cheetah" and x[1] >= 5) or (x[0] == "walker" and x[1] >= 2)]
print("\nT1 replication: single rises more than the ensemble")
for lab, kk in (("NEW seeds only", new), ("all seeds", k)):
    if kk:
        x = [(sg[i][3] - sg[i][0]) - (en[i][3] - en[i][0]) for i in kk]
        print(f"   {lab}: extra rise {np.mean(x):+.2f}, in {sum(v > 0 for v in x)}/{len(x)} runs, p={flip(x):.4f}")
    else:
        print(f"   {lab}: no data yet")
print("T2 shared layers end more aligned than independent members (cheetah)")
sh = {i[1]: v for i, v in by_run("shared").items()}; ind = {i[1]: v for i, v in en.items() if i[0] == "cheetah"}
for lab, bad in (("all runs", ()), ("without the 3 collapsed runs s0, s1, s4", (0, 1, 4))):
    a = [v[3] for s, v in sh.items() if s not in bad]; b = [v[3] for v in ind.values()]
    if a and b:
        print(f"   {lab}: shared {np.mean(a):+.2f} (n={len(a)}) vs independent {np.mean(b):+.2f} (n={len(b)}), p={perm(a, b):.4f}")
print("T3 more members, less alignment (same runs)")
M = {1: sg, 2: by_run("el2"), 3: by_run("el3"), 5: en}; k = sorted(set.intersection(*[set(v) for v in M.values()]))
if k:
    Y = np.array([[M[n][i][3] for n in M] for i in k]); sl = [np.polyfit(np.log([1, 2, 3, 5]), y, 1)[0] for y in Y]
    print("   alignment after: " + ", ".join(f"{n}: {v:+.2f}" for n, v in zip(M, Y.mean(0))) + f" ({len(k)} runs); slope per log(members) {np.mean(sl):+.2f}, negative in {sum(v < 0 for v in sl)}/{len(sl)}, p={flip(sl):.4f}")
    print("   steps: " + ", ".join(f"{a}->{b} {np.mean(Y[:, i + 1] - Y[:, i]):+.2f} (p={flip(Y[:, i + 1] - Y[:, i]):.3f})" for i, (a, b) in enumerate(((1, 2), (2, 3), (3, 5)))))
else:
    print("   no data yet")
print("T4 distance penalty on the single model ends less aligned")
ds = by_run("dist"); k = sorted(set(ds) & set(sg))
if k:
    x = [ds[i][3] - sg[i][3] for i in k]; g = [ds[i][4] - sg[i][4] for i in k]; q = [ds[i][5] - sg[i][5] for i in k]
    print(f"   alignment {np.mean(x):+.2f}, lower in {sum(v < 0 for v in x)}/{len(x)} runs, p={flip(x):.4f}; gap {np.mean(g):+.1f} (p={flip(g):.3f}); real reward {np.mean(q):+.1f} (p={flip(q):.3f})")
else:
    print("   no data yet")
print("T6 (written Dec 27) control for T2: a single member of the shared-layer network")
ss = by_run("shsingle"); so = by_run("shared"); k = sorted(set(ss) & set(so))
if k:
    x = [ss[i][3] - so[i][3] for i in k]
    print(f"   single {np.mean([ss[i][3] for i in k]):+.2f} vs all 5 shared members {np.mean([so[i][3] for i in k]):+.2f} ({len(k)} runs); single higher in {sum(v > 0 for v in x)}/{len(x)}, p={flip(x):.4f}")
else:
    print("   no data yet")

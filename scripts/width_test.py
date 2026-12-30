"""Model-accuracy test: narrow (200) vs wide (504) single dynamics model refitted on the same data.

    python3 scripts/width_test.py            # T10, cheetah, 10 runs
    python3 scripts/width_test.py walker     # T11, walker, 5 runs (prediction: higher real return with the wide model)
Accuracy: held-out error of the refit (results_dec23/mbpo_refit/*/config.json). Alignment and error size: fixed start states.
"""
import csv, glob, itertools, json, re, sys
from collections import defaultdict
import numpy as np


def flip(x):
    s = np.array(list(itertools.product([1., -1.], repeat=len(x))))
    return float(np.mean(np.abs((s * x).sum(1)) >= abs(np.sum(x)) - 1e-12))


TASK = sys.argv[1] if len(sys.argv) > 1 else "cheetah"
T975 = {4: 2.776, 9: 2.262}  # by degrees of freedom
acc = {}
for f in glob.glob("results_dec23/mbpo_refit/*/config.json"):
    m = re.search(r"(" + TASK + r"_s\d)_e(\d+)_hz_rf(\d+)", f)
    if not m:
        continue
    c = json.load(open(f))
    acc[m[1], int(m[2]), int(m[3])] = (c["refit_val_mse_norm"], c["refit_val_mse_raw"], c["ckpt_error_corr_all_data"])
R = defaultdict(dict)
for f in glob.glob(f"results_dec23/fixed_starts/{TASK}_s?.csv"):
    for r in csv.DictReader(open(f)):
        R[r["run"], int(r["epoch"]), r["model"]][r["policy"], r["starts"]] = {k: float(r[k]) for k in r if re.match(r"(align|err|abs|real)\d+|policy_return", k)}
runs = sorted({k[0] for k in acc if (k[0], 20, "rf504") in R})
if not runs:
    raise SystemExit(f"no refit results for {TASK} yet")


def line(name, w, n):
    d = np.array(w) - np.array(n); h = T975.get(len(d) - 1, float('nan')) * d.std(ddof=1) / len(d) ** .5
    print(f"  {name:44s} narrow {np.mean(n):8.3f}  wide {np.mean(w):8.3f}  wide-narrow {d.mean():+.3f} +- {h:.3f}  wide lower in {(d < 0).sum()}/{len(d)}  p={flip(d):.4f}")


if __name__ == "__main__":
    for ep in ((20, 50), (20,), (50,)):
        print(f"checkpoints {ep}")
        A = lambda w, i: [np.mean([acc[r, e, w][i] for e in ep]) for r in runs]  # noqa: E731
        line("held-out error, normalised", A(504, 0), A(200, 0)); line("held-out error, raw units", A(504, 1), A(200, 1))
        G = lambda t, p, k: [np.mean([R[r, e, t][p, "old"][k] for e in ep]) for r in runs]  # noqa: E731
        for h in ("15", "30"):
            for nm, k in (("alignment", "align"), ("mean error", "err"), ("typical |error|", "abs")):
                line(f"H={h} {nm}, before", G("rf504", "original", k + h), G("rf200", "original", k + h))
                line(f"H={h} {nm}, after", G("rf504", "adapted", k + h), G("rf200", "adapted", k + h))
            for nm, k in (("alignment", "align"), ("mean error", "err")):
                f = lambda t: np.array(G(t, "adapted", k + h)) - np.array(G(t, "original", k + h))  # noqa: E731
                line(f"H={h} {nm}, rise", f("rf504"), f("rf200"))
    print("real return of the adapted policy (own evaluation), before -> after")
    for t in ("single", "rf200", "rf504", "ens"):
        for e in (20, 50):
            b = [R[r, e, t]["original", "old"]["policy_return"] for r in runs]; a = [R[r, e, t]["adapted", "own"]["policy_return"] for r in runs]
            print(f"  {t:7s}{e:3d}k  {np.mean(b):.0f} -> {np.mean(a):.0f} (median {np.median(a):.0f})")
    print("refit vs the checkpoint's own narrow model (single): alignment after, H=15",
          round(np.mean([R[r, e, 'single']['adapted', 'old']['align15'] for r in runs for e in (20, 50)]), 2), round(np.mean([R[r, e, 'rf200']['adapted', 'old']['align15'] for r in runs for e in (20, 50)]), 2))
    print("real return after frozen training, same start policy and data (exploratory)")
    ret = lambda t, e: [R[r, e, t]["adapted", "own"]["policy_return"] for r in runs]  # noqa: E731
    for ep in ((20, 50), (20,), (50,)):
        line(f"{ep} return", np.mean([ret("rf504", e) for e in ep], 0), np.mean([ret("rf200", e) for e in ep], 0))
    print("  per run (20k, 50k) wide - narrow:", [tuple(int(round(ret("rf504", e)[i] - ret("rf200", e)[i])) for e in (20, 50)) for i in range(len(runs))])
    d = [ret("rf200", e)[i] - R[r, e, "rf200"]["original", "old"]["policy_return"] for i, r in enumerate(runs) for e in (20, 50)]
    w = [ret("rf504", e)[i] - R[r, e, "rf504"]["original", "old"]["policy_return"] for i, r in enumerate(runs) for e in (20, 50)]
    m = lambda x: np.array(x).reshape(-1, 2).mean(1)  # noqa: E731
    print(f"  change from the start policy: narrow {np.mean(d):+.0f} (p={flip(m(d)):.3f}), wide {np.mean(w):+.0f} (p={flip(m(w)):.3f})")
    print("error size with the largest outlier visible: |error| before, H=15, 20k:", {t: [round(R[r, 20, t]["original", "old"]["abs15"], 2) for r in runs] for t in ("rf200", "rf504")})
    lg = lambda t, p, h: np.mean([[np.log(R[r, e, t][p, "old"]["abs" + h]) for e in (20, 50)] for r in runs], 1)  # noqa: E731
    for h in ("15", "30"):
        for p in ("original", "adapted"):
            x = lg("rf504", p, h) - lg("rf200", p, h); print(f"  H={h} {p}: typical error ratio wide/narrow (geometric) {np.exp(x.mean()):.2f}, lower in {(x < 0).sum()}/{len(x)}, p={flip(x):.4f}")

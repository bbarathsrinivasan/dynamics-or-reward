"""Compare exploitation fixes and test ensemble disagreement as a simulator-free exploitation detector.

    python scripts/fix_report.py ot_fixes ot_results4/overtrain --out results/fixes

Each argument is a folder of frozen-model overtraining runs named <run>_s<seed>_e<epoch>_k<k>[_<tag>] (the folders
written by modal_run.py --mode overtrain). Runs without a tag (or with the old "n_starts20horizon500" suffix) are
labelled "ensemble".

Per run and start source the script reports, over the evaluation snapshots after update 0:
  median gap D-A, mean of the first / last 3 snapshots (does the gap grow?), Spearman correlation of gap with updates,
  mean real return A and the last A, mean dynamics / reward shares, fraction of snapshots with gap > 50, and the
  fraction of BLOWN-UP snapshots, where the model return D is outside what any real return over the horizon can be
  (DMC rewards are in [0, 1] per step). Blown-up snapshots are excluded from the gap statistics and counted separately.

Detector (runs that logged dis_dyn_* / dis_rew_*): pooled and within-run Spearman correlation between the mean ensemble
disagreement along imagined rollouts and the measured gap, and the AUROC of disagreement for flagging gap > 50.
"""
import argparse
import csv
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

NAME = re.compile(r"^(?P<run>[a-z]+)_s(?P<seed>\d+)_e(?P<epoch>\d+)_k(?P<k>\d+)(?:_(?P<tag>.*))?$")


def rankdata(x):
    x = np.asarray(x, float)
    order = x.argsort(kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(1, len(x) + 1)
    # average ties
    vals, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=r)
    return (sums / cnt)[inv]


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return float("nan")
    return float(np.corrcoef(rankdata(a[ok]), rankdata(b[ok]))[0, 1])


def auroc(score, label):
    score, label = np.asarray(score, float), np.asarray(label, bool)
    ok = np.isfinite(score)
    score, label = score[ok], label[ok]
    npos, nneg = label.sum(), (~label).sum()
    if npos == 0 or nneg == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[label].sum() - npos * (npos + 1) / 2) / (npos * nneg))  # Mann-Whitney U / (n_pos n_neg)


def horizon_of(d):
    for f in glob.glob(os.path.join(d, "eval", "upd_*.json")):
        return int(json.load(open(f))["horizon"])
    return None


def load_runs(folders):
    runs = []
    for root in folders:
        for d in sorted(glob.glob(os.path.join(root, "*"))):
            m = NAME.match(os.path.basename(d))
            f = os.path.join(d, "metrics.csv")
            if not m or not os.path.exists(f):
                continue
            rows = list(csv.DictReader(open(f)))
            if len(rows) < 2:
                continue
            tag = m["tag"] or "ensemble"
            if tag.startswith("n_starts"):
                tag = "ensemble"
            runs.append(dict(dir=d, run=m["run"], seed=int(m["seed"]), epoch=int(m["epoch"]), k=int(m["k"]), tag=tag,
                             rows=rows, horizon=horizon_of(d)))
    return runs


def f(r, k):
    v = r.get(k, "")
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def summarize(run, src):
    rows = run["rows"]
    if f"A_{src}" not in rows[0]:
        return None
    h = run["horizon"] or 1000
    lo, hi = -0.05 * h, 1.05 * h
    upd = np.array([f(r, "updates") for r in rows])
    A = np.array([f(r, f"A_{src}") for r in rows])
    D = np.array([f(r, f"D_{src}") for r in rows])
    dyn = np.array([f(r, f"dynamics_{src}") for r in rows])
    rew = np.array([f(r, f"reward_{src}") for r in rows])
    dis_d = np.array([f(r, f"dis_dyn_{src}") for r in rows])
    dis_r = np.array([f(r, f"dis_rew_{src}") for r in rows])
    blown = ~np.isfinite(D) | (D < lo) | (D > hi)
    g = D - A
    post = upd > 0
    good = post & ~blown
    out = dict(run=run["run"], seed=run["seed"], epoch=run["epoch"], k=run["k"], tag=run["tag"], source=src,
               n_snap=int(post.sum()), frac_blown=float(blown[post].mean()) if post.any() else float("nan"),
               gap_at_0=float(g[~post][0]) if (~post).any() else float("nan"))
    gg = g[good]
    if len(gg):
        out.update(median_gap=float(np.median(gg)), first3=float(gg[:3].mean()), last3=float(gg[-3:].mean()),
                   trend_rho=spearman(upd[good], gg), peak_gap=float(gg.max()), frac_gap_gt50=float((gg > 50).mean()),
                   mean_A=float(A[good].mean()), last_A=float(A[post][-1]), mean_D=float(D[good].mean()),
                   dyn_share=float(dyn[good].mean()), rew_share=float(rew[good].mean()))
    else:
        out.update(median_gap=float("nan"), first3=float("nan"), last3=float("nan"), trend_rho=float("nan"), peak_gap=float("nan"),
                   frac_gap_gt50=float("nan"), mean_A=float("nan"), last_A=float(A[post][-1]) if post.any() else float("nan"),
                   mean_D=float("nan"), dyn_share=float("nan"), rew_share=float("nan"))
    det = dict(upd=upd[~blown], gap=g[~blown], dis_dyn=dis_d[~blown], dis_rew=dis_r[~blown], rew=rew[~blown], dyn=dyn[~blown])
    out["mean_dis_dyn"] = float(np.nanmean(dis_d[good])) if good.any() and np.isfinite(dis_d[good]).any() else float("nan")
    out["detector_rho_within"] = spearman(dis_d[~blown], g[~blown])
    return out, det


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folders", nargs="+")
    p.add_argument("--out", default="results/fixes")
    p.add_argument("--sources", default="reset,buffer")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runs = load_runs(a.folders)
    if not runs:
        raise SystemExit("no runs found")
    rows, dets = [], defaultdict(list)
    for r in runs:
        for src in a.sources.split(","):
            s = summarize(r, src)
            if s is None:
                continue
            rows.append(s[0])
            dets[src].append((r, s[1]))
    keys = list(rows[0])
    with open(os.path.join(a.out, "fix_summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    # ---- table: per (tag, epoch), mean over seeds
    for src in a.sources.split(","):
        print(f"\n=== {src} starts: mean over seeds (blown-up snapshots excluded and counted) ===")
        print(f"{'tag':14s} {'ep':>4s} {'n':>2s} | {'median':>7s} {'first3':>7s} {'last3':>7s} {'trend':>6s} | {'meanA':>6s} {'lastA':>6s} | {'dyn':>6s} {'rew':>6s} | {'>50':>4s} {'blown':>5s} | {'u_dyn':>6s} {'rho':>5s}")
        groups = defaultdict(list)
        for r in rows:
            if r["source"] == src:
                groups[(r["tag"], r["epoch"])].append(r)
        tags = sorted({t for t, _ in groups}, key=lambda t: (t != "ensemble", t != "det_ens", t))
        for t in tags:
            for ep in sorted({e for tt, e in groups if tt == t}):
                g = groups[(t, ep)]
                m = lambda k: np.nanmean([x[k] for x in g]) if any(np.isfinite(x[k]) for x in g) else float("nan")
                print(f"{t:14s} {ep:4d} {len(g):2d} | {m('median_gap'):+7.1f} {m('first3'):+7.1f} {m('last3'):+7.1f} {m('trend_rho'):+6.2f} | "
                      f"{m('mean_A'):6.1f} {m('last_A'):6.1f} | {m('dyn_share'):+6.1f} {m('rew_share'):+6.1f} | {m('frac_gap_gt50'):4.2f} {m('frac_blown'):5.2f} | "
                      f"{m('mean_dis_dyn'):6.3f} {m('detector_rho_within'):+5.2f}")

    # ---- detector
    det_rows = []
    print("\n=== detector: does ensemble disagreement track the measured gap? ===")
    for src, items in dets.items():
        items = [(r, d) for r, d in items if np.isfinite(d["dis_dyn"]).any()]
        if not items:
            continue
        for scope, sel in [("all", items), ("ensemble-sampled", [x for x in items if "single" not in x[0]["tag"]]),
                           ("single-member", [x for x in items if "single" in x[0]["tag"]])]:
            if not sel:
                continue
            gap = np.concatenate([d["gap"] for _, d in sel]); dd = np.concatenate([d["dis_dyn"] for _, d in sel])
            dr = np.concatenate([d["dis_rew"] for _, d in sel]); rw = np.concatenate([d["rew"] for _, d in sel])
            within = [spearman(d["dis_dyn"], d["gap"]) for _, d in sel]
            rec = dict(source=src, scope=scope, n_runs=len(sel), n_snapshots=int(np.isfinite(dd).sum()),
                       rho_dis_dyn_vs_gap=spearman(dd, gap), rho_dis_rew_vs_reward_share=spearman(dr, rw),
                       median_within_run_rho=float(np.nanmedian(within)) if np.isfinite(within).any() else float("nan"),
                       auroc_gap_gt50=auroc(dd, gap > 50))
            det_rows.append(rec)
            print(f"{src:6s} {scope:17s} runs={rec['n_runs']:3d} snaps={rec['n_snapshots']:4d} | rho(u_dyn, gap)={rec['rho_dis_dyn_vs_gap']:+.2f} "
                  f"| within-run median rho={rec['median_within_run_rho']:+.2f} | AUROC(gap>50)={rec['auroc_gap_gt50']:.2f} "
                  f"| rho(u_rew, reward share)={rec['rho_dis_rew_vs_reward_share']:+.2f}")
    if det_rows:
        with open(os.path.join(a.out, "detector.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(det_rows[0]))
            w.writeheader()
            w.writerows(det_rows)

    # ---- figures
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    INK2, GRID = "#52514e", "#e6e5e1"
    pal = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8a5cd1", "#d23f6b", "#3aa6b9", "#7a7a7a"]
    src = a.sources.split(",")[0]
    groups = defaultdict(list)
    for r in rows:
        if r["source"] == src:
            groups[r["tag"]].append(r)
    fig, ax = plt.subplots(figsize=(6.4, 3.2), constrained_layout=True)
    for i, (t, g) in enumerate(sorted(groups.items())):
        eps = sorted({x["epoch"] for x in g})
        med = [np.nanmean([x["median_gap"] for x in g if x["epoch"] == e]) for e in eps]
        ax.plot(eps, med, marker="o", ms=4, lw=1.6, color=pal[i % len(pal)], label=t)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlabel("real transitions in the frozen model (thousands)"); ax.set_ylabel(f"median gap D - A ({src} starts)")
    ax.grid(color=GRID); ax.legend(frameon=False, fontsize=7, ncol=2)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.savefig(os.path.join(a.out, "fix_gap_vs_data.png"), dpi=180)
    plt.close(fig)
    items = [(r, d) for r, d in dets.get(src, []) if np.isfinite(d["dis_dyn"]).any()]
    if items:
        fig, ax = plt.subplots(figsize=(4.6, 3.4), constrained_layout=True)
        tags = sorted({r["tag"] for r, _ in items})
        for i, t in enumerate(tags):
            dd = np.concatenate([d["dis_dyn"] for r, d in items if r["tag"] == t]); gg = np.concatenate([d["gap"] for r, d in items if r["tag"] == t])
            ax.scatter(dd, gg, s=10, alpha=0.6, color=pal[i % len(pal)], label=t)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xlabel("ensemble disagreement along imagined rollouts"); ax.set_ylabel("measured gap D - A")
        ax.grid(color=GRID); ax.legend(frameon=False, fontsize=7)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        fig.savefig(os.path.join(a.out, "detector_scatter.png"), dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    main()

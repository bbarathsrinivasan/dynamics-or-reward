"""Shared attribution script: per-cell return JSONs in, shares + plots out.

  python scripts/attribute.py 'runs/*/eval/ckpt_*.json' --out results

Works for any track that emits the JSON schema in dor/evaluate.py. Groups by task; aggregates over
seeds (mean ± s.e.m. across seeds, each seed's value being the mean over start states).
"""
import argparse
import csv
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dor.attribution import CELLS, attribute

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
COL = {"A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a", "D": "#eda100", "dynamics": "#2a78d6", "reward": "#eb6834", "interaction": "#1baf7a", "total": "#0b0b0b"}


def across(vals):
    v = np.asarray(vals, dtype=float)
    return v.mean(), (v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0)


p = argparse.ArgumentParser()
p.add_argument("pattern")
p.add_argument("--out", default="results")
p.add_argument("--exclude_oracle", action="store_true", default=True)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)

# (task, epoch) -> seed -> {cell/share: value}
data = defaultdict(lambda: defaultdict(dict))
for f in sorted(glob.glob(a.pattern, recursive=True)):
    r = json.load(open(f))
    if r.get("oracle") and a.exclude_oracle:
        continue
    cells = {c: np.mean(r["cells"][c]) for c in CELLS}
    sh = {k: float(np.mean(v)) for k, v in attribute(*(r["cells"][c] for c in CELLS)).items()}  # per-start-state, then averaged
    data[r["task"]][(r["epoch"])][r["seed"]] = {**cells, **sh, "env_steps": r["env_steps"]}
if not data:
    sys.exit("no matching eval json files")

rows = []
for task, by_epoch in data.items():
    epochs = sorted(by_epoch)
    summ = {k: [across([d[k] for d in by_epoch[e].values()]) for e in epochs] for k in (*CELLS, "dynamics", "reward", "interaction", "total")}
    n_seeds = [len(by_epoch[e]) for e in epochs]
    for i, e in enumerate(epochs):
        rows.append({"task": task, "epoch": e, "n_seeds": n_seeds[i], **{f"{k}_mean": summ[k][i][0] for k in summ}, **{f"{k}_sem": summ[k][i][1] for k in summ}})

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for ax, keys, title, ylab in [
        (axes[0], list(CELLS), "Return by cell", "return over horizon"),
        (axes[1], ["dynamics", "reward", "interaction"], "Share of the gap D − A", "return"),
    ]:
        for k in keys:
            m = np.array([s[0] for s in summ[k]]); s_ = np.array([s[1] for s in summ[k]])
            ax.plot(epochs, m, color=COL[k], lw=2, marker="o", ms=4, label=k)
            ax.fill_between(epochs, m - s_, m + s_, color=COL[k], alpha=0.15, lw=0)
        if keys[0] == "dynamics":
            ax.axhline(0, color=INK2, lw=1)
            m = np.array([s[0] for s in summ["total"]])
            ax.plot(epochs, m, color=COL["total"], lw=1.5, ls="--", label="total (D − A)")
        ax.set_title(title, color=INK, loc="left", fontsize=11)
        ax.set_xlabel("epoch", color=INK2); ax.set_ylabel(ylab, color=INK2)
        ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(frameon=False, fontsize=9)
    fig.suptitle(f"{task}  (seeds per point: {min(n_seeds)}–{max(n_seeds)}; band = ±1 s.e.m. across seeds)", color=INK2, fontsize=10, x=0.01, ha="left")
    png = os.path.join(a.out, f"attribution_{task}.png")
    fig.savefig(png, dpi=140)
    print("wrote", png)

with open(os.path.join(a.out, "attribution_summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
print("wrote", os.path.join(a.out, "attribution_summary.csv"))
for r in rows:
    print(f"{r['task']} ep{r['epoch']:>4}: A={r['A_mean']:.1f} B={r['B_mean']:.1f} C={r['C_mean']:.1f} D={r['D_mean']:.1f} | dyn={r['dynamics_mean']:+.1f} rew={r['reward_mean']:+.1f} int={r['interaction_mean']:+.1f}")

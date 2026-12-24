"""Main figure: signed error alignment before and after training inside a frozen model (DreamerV3 and MBPO).

    python3 scripts/error_coherence.py
    python3 scripts/horizon_scaling_mbpo.py results_dec23/mbpo_frozen
    python3 scripts/plot_alignment.py            # -> results/error_alignment.png

One point per training run (checkpoints averaged); squares = mean over runs, bars = 95% t interval over runs.
"""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1] / "results"
D = pd.read_csv(R / "error_coherence/error_coherence.csv")
M = pd.read_csv(R / "horizon_scaling_mbpo/horizon_scaling_mbpo.csv"); M = M[M.kind == "frozen"]
T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131]  # df 1..15


def pairs(d, col, end):
    return d.groupby(["task", "seed", "updates"])[col].mean().unstack()[[0, end]].values


G = [("DreamerV3", "#4C72B0", pairs(D, "sgn_dyn_split", 32000), pairs(D, "sgn_rew_real", 32000))]
for m, l, c in (("hz_single", "MBPO, single\nmodel", "#B5542B"), ("hz_ens", "MBPO, ensemble\n", "#3F7F5F")):
    G.append((l, c, *(pairs(M[M.model == m], q, 100000) for q in ("sgn_dyn", "sgn_rew"))))
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "axes.titlelocation": "left"})
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.1), sharey=True)
fig.subplots_adjust(wspace=.08, left=.1, right=.99, bottom=.24, top=.88)
for ax, j, t in zip(axs, (2, 3), ("Dynamics error", "Reward error")):
    ax.axhline(0, color="#9a9a9a", lw=.8, ls=(0, (4, 3)), zorder=0)
    for i, g in enumerate(G):
        v, c = g[j], g[1]
        for row in v:
            ax.plot([i - .2, i + .2], row, color=c, alpha=.35, lw=.8, marker="o", ms=2.5, mew=0, zorder=1)
        m, e, X = v.mean(0), T975[len(v) - 2] * v.std(0, ddof=1) / len(v) ** .5, np.array([i - .27, i + .27])
        ax.errorbar(X, m, yerr=e, fmt="none", ecolor=c, elinewidth=1.6, capsize=2.5, zorder=3)
        ax.plot(X[0], m[0], "s", ms=6, mfc="white", mec=c, mew=1.5, zorder=4); ax.plot(X[1], m[1], "s", ms=6, color=c, zorder=4)
        print(f"{t:15s} {g[0].split(chr(10))[0]:15s} n={len(v)} before {m[0]:+.2f}+-{e[0]:.2f} after {m[1]:+.2f}+-{e[1]:.2f}")
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{g[0].strip()}{' ' if chr(10) in g[0].strip() else chr(10)}({len(g[2])} runs)" for g in G])
    ax.set_xlim(-.5, 2.5); ax.set_ylim(-1.05, 1.12); ax.set_yticks([-1, -.5, 0, .5, 1]); ax.set_title(t); ax.tick_params(axis="x", length=0)
axs[0].set_ylabel("Error alignment\n(+1 all optimistic, −1 all pessimistic)")
L = plt.Line2D
fig.legend(handles=[L([], [], marker="s", ls="", mfc="white", mec="#444", mew=1.5, ms=6, label="before"),
                    L([], [], marker="s", ls="", color="#444", ms=6, label="after training inside the frozen model"),
                    L([], [], marker="o", color="#444", alpha=.5, lw=.8, ms=2.5, label="one training run")],
           loc="lower center", ncol=3, bbox_to_anchor=(.54, -.02))
fig.savefig(R / "error_alignment.png", dpi=400, bbox_inches="tight")

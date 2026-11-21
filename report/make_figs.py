import csv, glob, json, re, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.expanduser("~/mnt/Deep RL")
OUT = os.path.join(ROOT, "dynamics-or-reward/report/figs")
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
BLUE, ORANGE, GREEN, AMBER = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})

# ---- Fig 1: MBPO attribution vs epoch ------------------------------------------------------------------------------
rows = list(csv.DictReader(open(os.path.join(ROOT, "dynamics-or-reward/results/tasks_midway/attribution_summary.csv"))))
tasks = [("cartpole-swingup", "Cartpole swing-up (dense)"), ("cheetah-run", "Cheetah run"), ("walker-walk", "Walker walk")]
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3), constrained_layout=True)
for ax, (t, title) in zip(axes, tasks):
    rr = [r for r in rows if r["task"] == t and int(r["epoch"]) >= 10]
    ep = np.array([int(r["epoch"]) for r in rr])
    for k, c, lab in [("dynamics", BLUE, "dynamics"), ("reward", ORANGE, "reward")]:
        m = np.array([float(r[f"{k}_mean"]) for r in rr]); s = np.array([float(r[f"{k}_sem"]) for r in rr])
        ax.plot(ep, m, color=c, lw=1.6, marker="o", ms=3, label=lab)
        ax.fill_between(ep, m - s, m + s, color=c, alpha=0.15, lw=0)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_title(title, loc="left", color=INK, fontsize=9)
    ax.set_xlabel("epoch (1k real steps)")
axes[0].set_ylabel("share of gap D$-$A (return)")
axes[0].legend(frameon=False, fontsize=8, loc="lower right")
axes[0].set_ylim(-70, 40)
fig.savefig(os.path.join(OUT, "fig_mbpo_shares.png"))
plt.close(fig)

# ---- Fig 2: cheetah data scaling (frozen model, k=25) ----------------------------------------------------------------
d4 = os.path.join(ROOT, "dynamics-or-reward/ot_results4/overtrain")
pts = {}
for d in sorted(glob.glob(f"{d4}/cheetah_s*_e*_k25_*")):
    s, e = map(int, re.match(r".*cheetah_s(\d)_e(\d+)_k25", d).groups())
    rws = list(csv.DictReader(open(f"{d}/metrics.csv")))[1:]
    A = np.array([float(r["A_reset"]) for r in rws]); D = np.array([float(r["D_reset"]) for r in rws])
    pts.setdefault(e, []).append((np.median(D - A), D.mean() / A.mean()))
fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.3), constrained_layout=True)
xs = sorted(pts)
for j, (ax, lab) in enumerate(zip(axes, ["median gap D$-$A (return)", "model / real return (D / A)"])):
    for e in xs:
        v = [p[j] for p in pts[e]]
        ax.scatter([e] * len(v), v, color=BLUE, s=14, zorder=3, alpha=0.7)
    ax.plot(xs, [np.mean([p[j] for p in pts[e]]) for e in xs], color=BLUE, lw=1.6, zorder=2)
    ax.axhline(0 if j == 0 else 1, color=INK2, lw=0.8)
    ax.set_xlabel("real transitions (thousands)")
    ax.set_ylabel(lab)
    ax.set_xticks(xs)
axes[0].set_title("Cheetah: exploitation vs. data", loc="left", color=INK, fontsize=9)
fig.savefig(os.path.join(OUT, "fig_mbpo_data_scaling.png"))
plt.close(fig)

# ---- Fig 3: Dreamer frozen-model overtraining -----------------------------------------------------------------------
d2 = os.path.join(ROOT, "dreamer-exploitation/results/overtrain")
runs = [("dmc_cheetah_run_lr1", "cheetah s0", BLUE, "-"), ("dmc_cheetah_run_s1_lr1", "cheetah s1", BLUE, "--"), ("dmc_cheetah_run_s2_lr1", "cheetah s2", BLUE, ":"),
        ("dmc_cartpole_swingup_lr1", "cartpole dense", GREEN, "-")]
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), constrained_layout=True)
for name, lab, c, ls in runs:
    rr = list(csv.DictReader(open(f"{d2}/{name}/results.csv")))
    h30 = [r for r in rr if int(r["H"]) == 30]
    u = np.array([int(r["updates"]) for r in h30])
    axes[0].plot(u, [float(r["gap"]) / max(float(r["R_real"]), 1e-9) if False else float(r["gap"]) for r in h30], color=c, ls=ls, lw=1.6, marker="o", ms=3, label=lab)
    axes[1].plot(u, [float(r["episode_return"]) for r in h30], color=c, ls=ls, lw=1.6, marker="o", ms=3, label=lab)
for ax in axes:
    ax.set_xscale("symlog", linthresh=500)
    ax.set_xlabel("actor/critic updates in the frozen world model")
axes[0].set_ylabel("gap D$-$A at H=30 (return)")
axes[1].set_ylabel("real episode return")
axes[0].axhline(0, color=INK2, lw=0.8)
axes[0].set_title("Dreamer: model optimism grows", loc="left", color=INK, fontsize=9)
axes[1].set_title("while real performance falls", loc="left", color=INK, fontsize=9)
axes[0].legend(frameon=False, fontsize=8, loc="upper left")
fig.savefig(os.path.join(OUT, "fig_dreamer_overtrain.png"))
plt.close(fig)
print("ok", sorted(os.listdir(OUT)))

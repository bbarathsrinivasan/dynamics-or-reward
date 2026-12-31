"""Which MBPO agents lost their policy in normal training, and did the critic loss explode first?

    python3 scripts/critic_blowup.py
Collapsed = final return (last 10 epochs) below 30% of the best 5-epoch mean, for agents whose best was above 200. Blow-up = q_loss above 1000 at any epoch.
"""
import csv, glob, os, re
from collections import defaultdict
import numpy as np
runs = {os.path.basename(os.path.dirname(f)): f for f in sorted(glob.glob("data/mbpo_training/*/metrics.csv"))}
G = defaultdict(list)
for n, f in runs.items():
    r = list(csv.DictReader(open(f))); q = np.array([float(x["q_loss"] or "nan") for x in r]); v = np.array([float(x["eval_return"]) for x in r])
    peak = max(v[i:i + 5].mean() for i in range(len(v) - 4)); fin = v[-10:].mean(); hit = np.flatnonzero(q > 1000)
    G[re.sub(r"_s\d+$", "", n)].append((peak, fin, len(hit) > 0, hit[0] if len(hit) else np.nan, peak > 200 and fin < .3 * peak))
print(f"{'agents':14s}{'n':>3s}{'best':>7s}{'final':>7s}{'blow-up':>9s}{'collapsed':>11s}{'median epoch of blow-up':>26s}")
for g, x in sorted(G.items()):
    x = np.array(x, float); e = x[:, 3][~np.isnan(x[:, 3])]
    print(f"{g:14s}{len(x):3d}{x[:, 0].mean():7.0f}{x[:, 1].mean():7.0f}{int(x[:, 2].sum()):9d}{int(x[:, 4].sum()):11d}{np.median(e) if len(e) else float('nan'):26.0f}")

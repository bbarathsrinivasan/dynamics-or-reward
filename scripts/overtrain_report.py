"""Summarise frozen-model overtraining runs: python scripts/overtrain_report.py ot_results2/overtrain --out results/overtrain"""
import csv, glob, json, os, re, sys
import numpy as np
root, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
rows = []
for d in sorted(glob.glob(os.path.join(root, "*"))):
    name = os.path.basename(d)
    m = re.match(r"dense_s(\d)_e(\d+)_k(\d+)", name)
    if not m: continue
    seed, ep, k = map(int, m.groups())
    for src in ("reset", "buffer"):
        gaps, dyn, rew, A, D, upd = [], [], [], [], [], []
        for f in sorted(glob.glob(f"{d}/eval/upd_*_{src}.json")):
            r = json.load(open(f)); u = r["updates"]
            if u == 0: continue
            c = {x: np.array(r["cells"][x]) for x in "ABCD"}
            g = c["D"] - c["A"]
            gaps.append(g.mean()); A.append(c["A"].mean()); D.append(c["D"].mean()); upd.append(u)
            dyn.append((0.5*((c["C"]-c["A"])+(c["D"]-c["B"]))).mean()); rew.append((0.5*((c["B"]-c["A"])+(c["D"]-c["C"]))).mean())
        gaps = np.array(gaps)
        rows.append(dict(seed=seed, ckpt_epoch=ep, k=k, source=src, n_snap=len(gaps), median_gap=np.median(gaps), mean_gap=gaps.mean(), peak_gap=gaps.max(),
                         peak_at=upd[int(gaps.argmax())], frac_gap_gt50=(gaps > 50).mean(), frac_gap_gt100=(gaps > 100).mean(),
                         peak_dyn=max(dyn), peak_rew=max(rew), mean_rew=np.mean(rew), mean_A=np.mean(A), mean_D=np.mean(D)))
with open(f"{out}/overtrain_summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def show(src):
    print(f"\n=== start source: {src} ===")
    print("seed ep  k | snaps  median  mean  peak (at upd) | >50  >100 | peak_dyn peak_rew mean_rew | meanA meanD")
    for r in rows:
        if r["source"] != src: continue
        print(f"s{r['seed']}  e{r['ckpt_epoch']:<2d} k{r['k']:<3d}| {r['n_snap']:3d} {r['median_gap']:+7.1f} {r['mean_gap']:+6.1f} {r['peak_gap']:+7.1f} ({r['peak_at']:6d}) | {r['frac_gap_gt50']:.2f} {r['frac_gap_gt100']:.2f} | {r['peak_dyn']:+7.1f} {r['peak_rew']:+6.1f} {r['mean_rew']:+6.2f} | {r['mean_A']:5.0f} {r['mean_D']:5.0f}")
show("reset"); show("buffer")
# aggregate by (epoch, k), across seeds, reset starts
print("\n=== aggregate over seeds (reset starts) ===")
for ep in sorted({r["ckpt_epoch"] for r in rows}):
    for k in sorted({r["k"] for r in rows}):
        rr = [r for r in rows if r["source"] == "reset" and r["ckpt_epoch"] == ep and r["k"] == k]
        if not rr: continue
        print(f"e{ep:<2d} k{k:<3d} seeds={len(rr)} median_gap={np.mean([r['median_gap'] for r in rr]):+6.1f} peak_gap(mean)={np.mean([r['peak_gap'] for r in rr]):+7.1f} frac>100={np.mean([r['frac_gap_gt100'] for r in rr]):.2f} frac>50={np.mean([r['frac_gap_gt50'] for r in rr]):.2f} mean_rew={np.mean([r['mean_rew'] for r in rr]):+.2f}")

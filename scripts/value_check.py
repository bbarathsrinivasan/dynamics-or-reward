"""Does the critic promise more than the policy earns?  One row per checkpoint of a normally trained MBPO agent.

    python scripts/value_check.py runs/cheetah_s0 --out value_check/cheetah_s0.csv

From states that the policy visits in the real simulator: `value` = the critic's soft value (smaller of the two critics, plus entropy
bonus), `real` = the discounted soft return that the same policy then really earns over H steps (gamma 0.99, so 500 steps leave out
0.7%). over = (value - real) / |real|. Nothing is trained.
"""
import argparse, csv, glob, os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import torch
from dor.env import StateEnv
from dor.features import featurize
from dor.mbpo import load_checkpoint
from dor.overtrain import collect_policy_states

p = argparse.ArgumentParser(); p.add_argument("run"); p.add_argument("--out", required=True)
p.add_argument("--n", type=int, default=100); p.add_argument("--H", type=int, default=500); p.add_argument("--every", type=int, default=5); p.add_argument("--first", type=int, default=20)
a = p.parse_args(); rows = []
for f in sorted(glob.glob(f"{a.run}/ckpt_*.pt")):
    ep = int(re.search(r"ckpt_(\d+)\.pt", f)[1])
    if ep < a.first or ep % a.every:
        continue
    cfg, sac, *_ = load_checkpoint(f, torch.device("cpu")); torch.manual_seed(0); np.random.seed(0)
    S, ret = collect_policy_states(cfg.task, sac.actor, 5, 1000, 50_000)
    S = S[np.random.default_rng(0).choice(len(S), a.n, replace=False)].astype(np.float64)
    env = StateEnv(cfg.task, seed=cfg.seed + 7000); alpha = float(sac.log_alpha.detach().exp())
    feat = lambda s: torch.as_tensor(featurize(s), dtype=torch.float32)  # noqa: E731
    with torch.no_grad():
        x = feat(S); v = []
        for _ in range(16):  # average over the policy's own action noise
            u, lp = sac.actor(x); q = torch.min(sac.q1(torch.cat([x, u], -1)), sac.q2(torch.cat([x, u], -1))).squeeze(-1); v.append(q - alpha * lp)
        v = torch.stack(v).mean(0).double().numpy(); G, R = np.zeros(a.n), np.zeros(a.n)
        for t in range(a.H):
            u, lp = sac.actor(feat(S)); S, r = env.sim_step_batch(S, u.double().numpy())
            G += cfg.gamma ** t * (r - alpha * lp.double().numpy()); R += cfg.gamma ** t * r
    rows.append(dict(run=os.path.basename(a.run.rstrip("/")), epoch=ep, value=v.mean(), real=G.mean(), over=(v.mean() - G.mean()) / abs(G.mean()), share_over=(v > G).mean(), real_reward_only=R.mean(), policy_return=ret, alpha=alpha))
    print({k: (round(z, 3) if isinstance(z, float) else z) for k, z in rows[-1].items()}, flush=True)
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
with open(a.out, "w", newline="") as fh:
    w = csv.DictWriter(fh, rows[0].keys()); w.writeheader(); w.writerows(rows)

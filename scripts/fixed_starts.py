"""Control: is the rise in error alignment only a change of start states?

    python scripts/fixed_starts.py --runs <folder with run dirs> --policies <frozen-test folder> --out results/fixed_starts.csv

The frozen test scores each policy from states that policy visits, so a policy that ends up in a few similar states would look
aligned for that reason alone. Here the original and the adapted policy are scored from the SAME start states, those visited by
the original policy (`old`), and, for comparison, from the adapted policy's own states (`own`).
Policies: <run>_e<epoch>_k25_hz_<tag>/policy_0100000.pt, or flat files <run>_e<epoch>_hz_<tag>.pt
"""
import argparse, csv, dataclasses, glob, os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import torch
from dor.env import StateEnv
from dor.evaluate import run_cells
from dor.mbpo import load_checkpoint
from dor.models import DynamicsModel
from dor.oracle import LearnedDynamics, LearnedReward
from dor.overtrain import collect_policy_states, restrict_elites

p = argparse.ArgumentParser()
p.add_argument("--runs", required=True); p.add_argument("--policies", required=True); p.add_argument("--out", required=True)
p.add_argument("--only", default=""); p.add_argument("--n", type=int, default=1000); p.add_argument("--H", type=int, default=30)
a = p.parse_args()
K = dict(ens=0, single=1, el2=2, el3=3, dist=1, shared=0, shsingle=1, rf100=1, rf200=1, rf350=1, rf504=1, rf200e=0, rf504e=0)  # members in use for each tag (0 = all 5)
dev = torch.device("cpu"); rows = []
files = sorted(glob.glob(f"{a.policies}/*_hz_*.pt") + glob.glob(f"{a.policies}/*_k25_hz_*/policy_0100000.pt"))
for f in files:
    name = os.path.basename(os.path.dirname(f)) if f.endswith("policy_0100000.pt") else os.path.basename(f)[:-3]
    m = re.fullmatch(r"([a-z]+_s\d+)_e(\d+)(?:_k25)?_hz_(\w+)", name)
    if not m or (a.only and a.only != m[1]) or m[3] not in K or not os.path.exists(f"{a.runs}/{m[1]}/ckpt_{int(m[2]):04d}.pt"):
        continue
    cfg, sac, dyn, rew, _ = load_checkpoint(f"{a.runs}/{m[1]}/ckpt_{int(m[2]):04d}.pt", dev)
    rf = os.path.join(os.path.dirname(f), "dyn_refit.pt")
    if m[3].startswith("rf"):  # this test froze a refitted dynamics model, not the checkpoint's
        w = torch.load(rf, map_location="cpu", weights_only=False)
        dyn = DynamicsModel(dataclasses.replace(cfg, model_hidden=w["hidden"], model_shared_layers=w["shared"]), dev)
        dyn.net.load_state_dict(w["net"]); assert dyn.net.n_elites == len(dyn.net.elites)
    if K[m[3]]:
        restrict_elites(dyn.net, K[m[3]]); restrict_elites(rew.net, K[m[3]])
    env = StateEnv(cfg.task, seed=cfg.seed + 5000, episode_len=1000)
    pick = lambda S: S[np.random.default_rng(0).choice(len(S), a.n, replace=False)].astype(np.float64)  # noqa: E731

    def score(starts):
        _, s = run_cells(sac.actor, LearnedDynamics(dyn, dev), LearnedReward(rew, dev), env, starts, a.H, 1.0, 0, False, per_step=True)
        out = {}
        for h in (15, a.H):
            A, B, C, D = [s[c][:h].sum(0) for c in "ABCD"]; e = .5 * ((C - A) + (D - B))
            out[f"align{h}"], out[f"err{h}"], out[f"abs{h}"], out[f"real{h}"] = e.mean() / np.abs(e).mean(), e.mean(), np.abs(e).mean(), A.mean()
        return out

    torch.manual_seed(0); np.random.seed(0)
    S0, r0 = collect_policy_states(cfg.task, sac.actor, 10, 1000, 40_000); old = pick(S0)
    res = {("original", "old"): (score(old), 1.0, r0)}
    sac.load_state_dict(torch.load(f, map_location="cpu", weights_only=False)["sac"])
    torch.manual_seed(0); np.random.seed(0)
    S1, r1 = collect_policy_states(cfg.task, sac.actor, 10, 1000, 40_000); own = pick(S1); sd = S0.std(0) + 1e-6
    res["adapted", "old"] = (score(old), 1.0, r1)
    res["adapted", "own"] = (score(own), float(np.sqrt(((S1.std(0) / sd)[1:] ** 2).mean())), r1)
    for (pol, st), (s, spread, ret) in res.items():
        rows.append(dict(run=m[1], epoch=int(m[2]), model=m[3], policy=pol, starts=st, state_spread=spread, policy_return=ret, **s))
    print(name, " | ".join(f"{k[0]}/{k[1]} {v[0]['align15']:+.2f}" for k, v in res.items()), f"spread {res['adapted','own'][1]:.2f} return {r0:.0f}->{r1:.0f}", flush=True)
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
with open(a.out, "w", newline="") as fh:
    w = csv.DictWriter(fh, rows[0].keys()); w.writeheader(); w.writerows(rows)

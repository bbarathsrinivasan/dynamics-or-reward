"""Per-step cells of normally trained checkpoints (no training).

    python scripts/horizon_eval.py runs/cheetah_s0 --epochs 20,50,100 --dyn_elites 0,1
dyn_elites 0 = the full ensemble, 1 = the best single dynamics + reward model.
Writes <run>/horizon/e<epoch>_<ens|single>.json"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch

from dor.env import StateEnv
from dor.horizon import horizon_cells, save_horizon
from dor.mbpo import load_checkpoint
from dor.oracle import LearnedDynamics, LearnedReward
from dor.overtrain import restrict_elites

p = argparse.ArgumentParser()
p.add_argument("run")
p.add_argument("--epochs", default="20,50,100")
p.add_argument("--dyn_elites", default="0,1")
p.add_argument("--n_starts", type=int, default=100)
p.add_argument("--horizon", type=int, default=100)
p.add_argument("--out", default="")
a = p.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
for e in [int(x) for x in a.epochs.split(",")]:
    for k in [int(x) for x in a.dyn_elites.split(",")]:
        cfg, sac, dyn, rew, meta = load_checkpoint(os.path.join(a.run, f"ckpt_{e:04d}.pt"), dev)
        if k:
            restrict_elites(dyn.net, k); restrict_elites(rew.net, k)
        env = StateEnv(cfg.task, seed=cfg.seed + 5000, episode_len=1000)
        steps, ret = horizon_cells(cfg, sac.actor, LearnedDynamics(dyn, dev), LearnedReward(rew, dev), env, a.n_starts, a.horizon)
        path = os.path.join(a.out or os.path.join(a.run, "horizon"), f"e{e}_{'single' if k else 'ens'}.json")
        save_horizon(path, steps, task=cfg.task, seed=cfg.seed, epoch=e, updates=0, dyn_elites=k, policy_return=ret)
        c = {x: v.sum(0).mean() for x, v in steps.items()}
        print(f"{path}: policy return {ret:.0f} | H={a.horizon} A={c['A']:.2f} D={c['D']:.2f} gap={c['D'] - c['A']:+.2f}", flush=True)

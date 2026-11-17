"""Frozen-model overtraining: the regime where model exploitation should appear.

Take a checkpoint's learned dynamics + reward models (trained on the real data of that epoch), FREEZE them, and keep
training the policy purely inside them (no new real data). Every `eval_every` SAC updates the four-cell evaluation is run, so
the output is a curve: how the gap D - A, and its dynamics / reward split, grow with policy optimisation against a fixed
model. Knobs: which checkpoint (how much real data the model saw), rollout horizon k, real-data ratio, fresh vs warm policy.

Output (run dir): config.json, metrics.csv, eval/upd_<n>_<source>.json (schema of dor/evaluate.py + extras).
"""
import csv
import dataclasses
import json
import os
import time

import numpy as np
import torch

from dor.buffers import ReplayBuffer
from dor.env import StateEnv
from dor.evaluate import get_start_states, run_cells, summarize
from dor.features import featurize
from dor.mbpo import branched_rollouts, build, load_checkpoint
from dor.oracle import LearnedDynamics, LearnedReward


def overtrain(run_dir, epoch, out_dir, k=5, updates=100_000, eval_every=10_000, refresh_every=2_500, rollout_batch=10_000,
              real_ratio=0.0, fresh=False, n_starts=50, horizon=1000, start_sources=("reset", "buffer"), seed=0, device="auto"):
    device = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device))
    torch.manual_seed(seed)
    np.random.seed(seed)
    ckpt = os.path.join(run_dir, f"ckpt_{epoch:04d}.pt")
    cfg, sac, dyn, rew, meta = load_checkpoint(ckpt, device)
    if fresh:  # new policy/critics: "what does a policy trained from scratch in this frozen model do?"
        sac = build(cfg, device)[0]
    cfg = dataclasses.replace(cfg, rollout_batch=rollout_batch)
    d = ReplayBuffer.load_arrays(os.path.join(run_dir, f"buffer_{epoch:04d}.npz"))
    env_buf = ReplayBuffer(len(d["S"]), device)
    env_buf.add(d["S"], d["A"], d["R"], d["S2"])
    model_buf = ReplayBuffer(rollout_batch * k, device)
    true_env = StateEnv(cfg.task, seed=cfg.seed + 5000, episode_len=1000)
    ldyn, lrew = LearnedDynamics(dyn, device), LearnedReward(rew, device)

    os.makedirs(os.path.join(out_dir, "eval"), exist_ok=True)
    info = dict(run_dir=run_dir, epoch=epoch, k=k, updates=updates, real_ratio=real_ratio, fresh=fresh, n_real_transitions=int(env_buf.n),
                rollout_batch=rollout_batch, refresh_every=refresh_every, task=cfg.task, ckpt_seed=cfg.seed)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(info, f, indent=2)
    csv_path = os.path.join(out_dir, "metrics.csv")
    cols = ["updates", "q_loss", "alpha", "imag_reward_mean", "imag_state_absmax", "minutes"] + [f"{c}_{s}" for s in start_sources for c in ("A", "B", "C", "D", "dynamics", "reward", "total")]
    with open(csv_path, "w", newline="") as f:
        csv.writer(f).writerow(cols)

    def evaluate(u, q_loss, alpha, stats):
        row = [u, q_loss, alpha, stats[0], stats[1], (time.time() - t0) / 60]
        line = f"upd {u:7d} "
        for src in start_sources:
            starts = get_start_states(cfg.task, n_starts, 0, src, run_dir, epoch)
            cells = run_cells(sac.actor, ldyn, lrew, true_env, starts, horizon, 1.0, 0, False)
            res = {"track": "state", "task": cfg.task, "seed": cfg.seed, "epoch": u, "env_steps": meta["env_steps"], "horizon": horizon, "gamma": 1.0,
                   "n_starts": n_starts, "oracle": False, "start_source": src, "ckpt_epoch": epoch, "k": k, "updates": u, "cells": {c: v.tolist() for c, v in cells.items()}}
            with open(os.path.join(out_dir, "eval", f"upd_{u:07d}_{src}.json"), "w") as f:
                json.dump(res, f)
            m, sh = summarize(res)
            row += [m["A"], m["B"], m["C"], m["D"], sh["dynamics"][0], sh["reward"][0], sh["total"][0]]
            line += f"| {src}: A={m['A']:7.1f} D={m['D']:7.1f} dyn={sh['dynamics'][0]:+7.1f} rew={sh['reward'][0]:+7.1f} tot={sh['total'][0]:+7.1f} "
        with open(csv_path, "a", newline="") as f:
            csv.writer(f).writerow(row)
        print(line + f"({row[5]:.1f} min)", flush=True)

    t0 = time.time()
    q_loss, alpha, stats = float("nan"), float("nan"), (float("nan"), float("nan"))
    evaluate(0, q_loss, alpha, stats)
    n_real = int(cfg.batch_size * real_ratio)
    for u in range(1, updates + 1):
        if (u - 1) % refresh_every == 0:
            model_buf.n, model_buf.ptr = 0, 0
            branched_rollouts(cfg, sac, dyn, rew, env_buf, model_buf, k)
            Sm, _, Rm, _ = model_buf.all()
            stats = (float(Rm.mean()), float(Sm.abs().max()))
        Sm, Am, Rm, S2m = model_buf.sample(cfg.batch_size - n_real)
        if n_real:
            Sr, Ar, Rr, S2r = env_buf.sample(n_real)
            Sm, Am, Rm, S2m = torch.cat([Sr, Sm]), torch.cat([Ar, Am]), torch.cat([Rr, Rm]), torch.cat([S2r, S2m])
        si = sac.update(featurize(Sm), Am, Rm, featurize(S2m))
        if u % eval_every == 0 or u == updates:
            evaluate(u, float(si["q_loss"]), float(si["alpha"]), stats)

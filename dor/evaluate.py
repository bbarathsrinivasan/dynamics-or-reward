"""Four-cell evaluation of a frozen checkpoint.

A and B share one trajectory (real simulator, policy sees real states); they differ only in which
reward is accumulated along it. C and D share one imagined trajectory (learned dynamics, policy
sees imagined states) in the same way. Policy noise is common across both trajectories so cells
are paired by start state.

Output JSON schema (any track can emit this and feed scripts/attribute.py):
    {"track", "task", "seed", "epoch", "env_steps", "horizon", "gamma", "n_starts",
     "cells": {"A": [N floats], "B": [...], "C": [...], "D": [...]}}
"""
import json
import os

import numpy as np
import torch

from dor.attribution import attribute_paired
from dor.buffers import ReplayBuffer
from dor.env import StateEnv, sample_reset_states
from dor import features as F
from dor.mbpo import load_checkpoint
from dor.oracle import LearnedDynamics, LearnedReward, OracleDynamics, OracleReward


def run_cells(policy, dyn, rew, true_env, starts, horizon, gamma=1.0, seed=0, deterministic=False, per_step=False):
    """policy.act(S, eps, deterministic); dyn.sample(S, A, gen); rew.predict(S, A, S2, gen?).
    per_step=True also returns the undiscounted rewards of every step: (returns, {cell: [horizon, N]})."""
    N = len(starts)
    rng = np.random.default_rng(seed)
    eps = rng.standard_normal((horizon, N, F.ACT_DIM))  # shared policy noise
    gen = None if not hasattr(dyn, "model") else torch.Generator(device=dyn.device).manual_seed(seed)
    ret = {c: np.zeros(N) for c in "ABCD"}
    steps = {c: np.zeros((horizon, N)) for c in "ABCD"}
    s_real, s_imag = starts.copy(), starts.copy()
    for t in range(horizon):
        w = gamma**t
        # real trajectory -> cells A (true reward) and B (reward model)
        a = policy.act(s_real, eps[t], deterministic)
        s2, r_true = true_env.sim_step_batch(s_real, a)
        steps["A"][t] = r_true
        steps["B"][t] = _predict(rew, s_real, a, s2, gen)
        s_real = s2
        # imagined trajectory -> cells C (true reward on imagined state) and D (reward model)
        a = policy.act(s_imag, eps[t], deterministic)
        s2 = dyn.sample(s_imag, a, gen)
        steps["C"][t] = true_env.reward_batch(s2, a)
        steps["D"][t] = _predict(rew, s_imag, a, s2, gen)
        s_imag = s2
        for c in "ABCD":
            ret[c] += w * steps[c][t]
    return (ret, steps) if per_step else ret


def _predict(rew, S, A, S2, gen):
    try:
        return rew.predict(S, A, S2, gen)
    except TypeError:
        return rew.predict(S, A, S2)


def get_start_states(task, n, seed, source, ckpt_dir=None, epoch=None):
    if source == "reset":
        return sample_reset_states(task, n, seed)
    if source == "buffer":
        d = ReplayBuffer.load_arrays(os.path.join(ckpt_dir, f"buffer_{epoch:04d}.npz"))
        idx = np.random.default_rng(seed).choice(len(d["S"]), size=n, replace=False)
        return d["S"][idx].astype(np.float64)
    raise ValueError(source)


def evaluate_checkpoint(ckpt, n_starts=100, horizon=200, gamma=1.0, seed=0, start_source="reset", deterministic=False, oracle=False, device="cpu", out=None):
    cfg, sac, dyn_m, rew_m, meta = load_checkpoint(ckpt, device)
    true_env = StateEnv(cfg.task, seed=cfg.seed + 5000, episode_len=1000)
    starts = get_start_states(cfg.task, n_starts, seed, start_source, os.path.dirname(ckpt), meta["epoch"])
    if oracle:  # sanity mode: the "learned" models are the true simulator
        dyn, rew = OracleDynamics(true_env), OracleReward(true_env)
    else:
        dyn, rew = LearnedDynamics(dyn_m, torch.device(device)), LearnedReward(rew_m, torch.device(device))
    cells = run_cells(sac.actor, dyn, rew, true_env, starts, horizon, gamma, seed, deterministic)
    result = {
        "track": "state", "task": cfg.task, "seed": cfg.seed, "epoch": meta["epoch"], "env_steps": meta["env_steps"],
        "horizon": horizon, "gamma": gamma, "n_starts": n_starts, "oracle": oracle,
        "cells": {k: v.tolist() for k, v in cells.items()},
    }
    if out:
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        with open(out, "w") as f:
            json.dump(result, f)
    return result


def summarize(result):
    means = {c: float(np.mean(v)) for c, v in result["cells"].items()}
    return means, attribute_paired(result["cells"])

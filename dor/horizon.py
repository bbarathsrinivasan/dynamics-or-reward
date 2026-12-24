"""Per-step cells for the horizon-scaling test (how do the dynamics and reward parts grow with the evaluation horizon?).

Start states are visited by the CURRENT policy in the real environment, spread over whole episodes, as in the Dreamer
track. (The standard evaluation starts from reset states, where the reward is close to zero at first.)"""
import json
import os

import numpy as np

from dor.evaluate import run_cells


def horizon_cells(cfg, actor, ldyn, lrew, true_env, n_starts=100, horizon=100, seed=0, n_eps=10):
    from dor.overtrain import collect_policy_states  # here to avoid a circular import
    S, ret = collect_policy_states(cfg.task, actor, n_eps, 1000, 40_000 + seed)
    starts = S[np.random.default_rng(seed).choice(len(S), size=n_starts, replace=False)].astype(np.float64)
    _, steps = run_cells(actor, ldyn, lrew, true_env, starts, horizon, 1.0, seed, False, per_step=True)
    return steps, ret


def save_horizon(path, steps, **meta):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump({**meta, "steps": {c: np.round(v, 6).tolist() for c, v in steps.items()}}, f)

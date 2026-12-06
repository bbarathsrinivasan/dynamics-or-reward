"""The two checks that matter before trusting any result:

1. Oracle sanity: wrap the true simulator as the "learned" dynamics and reward. Then A == B == C == D.
   A mismatch means the eval has a bug (state handling, reward timing, shared-noise pairing...).
2. End-to-end smoke test: tiny MBPO run -> checkpoint -> four-cell eval -> attribution identity.
"""
import dataclasses
import os

import numpy as np
import pytest
import torch

from dor.attribution import attribute
from dor.config import Config
from dor.env import TASKS, StateEnv, sample_reset_states
from dor.evaluate import evaluate_checkpoint, run_cells
from dor.mbpo import train
from dor.oracle import OracleDynamics, OracleReward
from dor.sac import SAC


@pytest.mark.parametrize("task", TASKS)
def test_oracle_makes_all_cells_equal(task):
    cfg = Config(task=task)
    torch.manual_seed(0)
    policy = SAC(cfg, torch.device("cpu")).actor  # random-init policy is enough
    env = StateEnv(task, seed=11)
    # Start near upright: the sparse reward is exactly 0 from the hanging start, which would make
    # "all cells equal" vacuous. Near the top both tasks give non-zero, start-dependent rewards.
    rng = np.random.default_rng(0)
    if task.startswith("cartpole"):
        starts = np.stack([rng.uniform(-0.1, 0.1, 8), rng.uniform(-0.05, 0.05, 8), rng.uniform(-0.1, 0.1, 8), rng.uniform(-0.1, 0.1, 8)], axis=1)
    else:  # other tasks: reset states, jittered
        starts = sample_reset_states(task, 8, 0)
        starts = starts + 0.02 * rng.standard_normal(starts.shape)
    c = run_cells(policy, OracleDynamics(env), OracleReward(env), env, starts, horizon=40, seed=0)
    for k in "BCD":
        np.testing.assert_allclose(c[k], c["A"], atol=1e-9, err_msg=f"cell {k} != A with oracle models")
    assert c["A"].min() >= 0 and np.ptp(c["A"]) > 0  # non-vacuous: rewards are non-zero and differ by start
    o = attribute(c["A"], c["B"], c["C"], c["D"])
    for v in o.values():
        np.testing.assert_allclose(v, 0, atol=1e-9)


def test_tiny_end_to_end(tmp_path):
    cfg = Config(
        task="cartpole-swingup", out_dir=str(tmp_path), epochs=2, epoch_steps=200, episode_len=100, init_steps=100,
        ckpt_every=1, model_train_freq=100, model_max_epochs=2, rollout_batch=200, rollout_len_max=3,
        sac_hidden=32, model_hidden=32, utd=1, batch_size=32, device="cpu",
    )
    train(cfg)
    ck = os.path.join(tmp_path, "ckpt_0002.pt")
    assert os.path.exists(ck) and os.path.exists(os.path.join(tmp_path, "buffer_0002.npz"))
    r = evaluate_checkpoint(ck, n_starts=6, horizon=20, out=os.path.join(tmp_path, "eval", "e.json"))
    for k in "ABCD":
        assert len(r["cells"][k]) == 6 and np.isfinite(r["cells"][k]).all()
    # A and B ride the same real trajectory; the oracle path on the same checkpoint must collapse all cells
    ro = evaluate_checkpoint(ck, n_starts=6, horizon=20, oracle=True)
    for k in "BCD":
        np.testing.assert_allclose(ro["cells"][k], ro["cells"]["A"], atol=1e-9)
    # same eval seed -> identical start states & noise -> A is identical between learned and oracle runs
    np.testing.assert_allclose(r["cells"]["A"], ro["cells"]["A"], atol=1e-9)


def test_resume_continues_from_latest_checkpoint(tmp_path):
    import csv
    import dataclasses
    small = dict(
        task="cartpole-swingup", out_dir=str(tmp_path), epoch_steps=200, episode_len=100, init_steps=100,
        ckpt_every=1, model_train_freq=100, model_max_epochs=2, rollout_batch=200, rollout_len_max=3,
        sac_hidden=32, model_hidden=32, utd=1, batch_size=32, device="cpu",
    )
    train(Config(epochs=2, **small))
    os.remove(os.path.join(tmp_path, "ckpt_0002.pt"))  # as if the job died between checkpoints
    train(Config(epochs=3, resume=1, **small))
    ck = torch.load(os.path.join(tmp_path, "ckpt_0003.pt"), weights_only=False)
    assert ck["env_steps"] == 600 and "opt" in ck
    assert len(np.load(os.path.join(tmp_path, "buffer_0003.npz"))["S"]) == 600
    with open(os.path.join(tmp_path, "metrics.csv")) as f:
        assert [int(r[0]) for r in list(csv.reader(f))[1:]] == [1, 2, 3]


def test_training_with_distance_penalty(tmp_path):
    import csv
    cfg = Config(task="cartpole-swingup", out_dir=str(tmp_path), epochs=2, epoch_steps=200, episode_len=100, init_steps=100,
                 ckpt_every=1, model_train_freq=100, model_max_epochs=2, rollout_batch=200, rollout_len_max=3,
                 sac_hidden=32, model_hidden=32, utd=1, batch_size=32, device="cpu", dist_penalty=1.0, dist_quantile=0.9)
    train(cfg)
    rows = list(csv.DictReader(open(os.path.join(tmp_path, "metrics.csv"))))
    assert len(rows) == 2 and float(rows[-1]["roll_dist"]) > 0 and float(rows[-1]["dist_tau"]) > 0

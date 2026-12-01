import numpy as np
import pytest
from dm_control import suite

from dor.env import TASKS, StateEnv


@pytest.mark.parametrize("task", TASKS)
def test_replay_from_state_reproduces_transition(task):
    """Replaying (s, a) from a saved state gives the same s' and r, exactly."""
    env, oracle = StateEnv(task, seed=0), StateEnv(task, seed=123)
    rng = np.random.default_rng(0)
    s = env.reset()
    for _ in range(300):
        a = rng.uniform(-1, 1, env.act_dim)
        s2, r, _ = env.step(a)
        s2o, ro = oracle.true_step(s, a)
        np.testing.assert_array_equal(s2, s2o)
        assert r == ro
        s = s2


@pytest.mark.parametrize("task", TASKS)
def test_true_reward_matches_env_reward(task):
    env, oracle = StateEnv(task, seed=1), StateEnv(task, seed=2)
    rng = np.random.default_rng(1)
    s = env.reset()
    for _ in range(300):
        a = rng.uniform(-1, 1, env.act_dim)
        s2, r, _ = env.step(a)
        assert oracle.reward(s2, a) == pytest.approx(r, abs=1e-12)


@pytest.mark.parametrize("task", TASKS)
def test_matches_dm_control(task):
    """Our wrapper tracks dm_control's own env.step (same seed, same actions)."""
    domain, name = task.split("-", 1)
    dm = suite.load(domain, name, task_kwargs={"random": 7})
    env = StateEnv(task, seed=7)
    dm.reset()
    s = env.reset()
    np.testing.assert_allclose(s, dm.physics.get_state(), atol=1e-12)
    rng = np.random.default_rng(3)
    for _ in range(200):
        a = rng.uniform(-1, 1, env.act_dim)
        ts = dm.step(a)
        s, r, _ = env.step(a)
        np.testing.assert_allclose(s, dm.physics.get_state(), atol=1e-6)
        assert r == pytest.approx(ts.reward, abs=1e-6)


def test_dense_and_sparse_share_physics():
    d, sp = StateEnv("cartpole-swingup", seed=0), StateEnv("cartpole-swingup_sparse", seed=0)
    s = d.reset(); sp.reset()
    a = np.array([0.7])
    np.testing.assert_array_equal(d.true_step(s, a)[0], sp.true_step(s, a)[0])


def test_reward_batch_survives_blown_up_states_and_nan_actions():
    """Imagined states can explode and the policy can output NaN on them: the true reward must stay finite."""
    env = StateEnv("walker-walk", seed=0)
    S = np.stack([env.reset(), np.full(env.state_dim, 1e6), np.full(env.state_dim, np.nan)])
    A = np.stack([np.zeros(env.act_dim), np.full(env.act_dim, np.nan), np.full(env.act_dim, 1e9)])
    r = env.reward_batch(S, A)
    assert r.shape == (3,) and np.isfinite(r).all()
    r2 = env.reward_batch(S[:1], A[:1])  # a valid state right after invalid ones is still scored normally
    assert np.isfinite(r2).all() and abs(r2[0] - r[0]) < 1e-9

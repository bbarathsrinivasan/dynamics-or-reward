"""Frozen-model overtraining runs end to end, with both start banks (replay buffer and Dreamer-style policy states)."""
import csv
import os

import numpy as np
import pytest

from dor.config import Config
from dor.mbpo import train
from dor.overtrain import collect_policy_states, overtrain


@pytest.fixture(scope="module")
def tiny_run(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("run"))
    cfg = Config(task="cheetah-run", out_dir=d, epochs=1, epoch_steps=200, episode_len=100, init_steps=100, ckpt_every=1,
                 model_train_freq=100, model_max_epochs=2, rollout_batch=200, rollout_len_max=2, sac_hidden=32, model_hidden=32,
                 utd=1, batch_size=32, device="cpu")
    sac, _, _ = train(cfg)
    return d, sac


def test_policy_bank_shape(tiny_run):
    _, sac = tiny_run
    S, ret = collect_policy_states("cheetah-run", sac.actor, n_eps=3, ep_len=20, seed=0)
    assert S.shape == (60, 18) and np.isfinite(S).all() and np.isfinite(ret)


@pytest.mark.parametrize("bank,refresh", [("buffer", 0), ("policy", 0), ("policy", 20)])
def test_overtrain_runs(tiny_run, tmp_path, bank, refresh):
    d, _ = tiny_run
    out = str(tmp_path / "ot")
    overtrain(d, 1, out, k=2, updates=40, eval_every=20, refresh_every=20, rollout_batch=100, n_starts=3, horizon=10,
              start_sources=("reset", "buffer", "bank"), device="cpu", start_bank=bank, bank_refresh=refresh, bank_eps=2, bank_len=30)
    rows = list(csv.DictReader(open(os.path.join(out, "metrics.csv"))))
    assert [int(r["updates"]) for r in rows] == [0, 20, 40]
    assert int(rows[-1]["bank_refreshes"]) == (2 if refresh else 1)
    for r in rows:
        for c in "ABCD":
            assert np.isfinite(float(r[f"{c}_bank"]))


def test_single_member_restricts_sampling(tiny_run, tmp_path):
    """With dyn_elites=rew_elites=1 every imagined step uses the same member, so imagined rollouts are deterministic given noise."""
    import json
    import torch
    from dor.mbpo import load_checkpoint
    from dor.overtrain import restrict_elites
    d, _ = tiny_run
    _, _, dyn, rew, _ = load_checkpoint(os.path.join(d, "ckpt_0001.pt"))
    best = int(dyn.net.elites[0])
    assert restrict_elites(dyn.net, 1, 0) == [best] and dyn.net.n_elites == 1
    assert set(dyn.net.pick_elites(50).tolist()) == {best}
    out = str(tmp_path / "ot1")
    overtrain(d, 1, out, k=2, updates=20, eval_every=20, refresh_every=10, rollout_batch=100, n_starts=3, horizon=10,
              start_sources=("reset",), device="cpu", dyn_elites=1, rew_elites=1)
    cfg = json.load(open(os.path.join(out, "config.json")))
    assert len(cfg["dyn_members"]) == 1 and len(cfg["rew_members"]) == 1


def test_fixes_and_detector(tiny_run, tmp_path):
    """Penalties and truncation run, log rollout and detector statistics, and fixes off reproduce the plain rollout path."""
    import torch
    from dor.mbpo import branched_rollouts, load_checkpoint
    from dor.buffers import ReplayBuffer
    from dor.overtrain import penalized_rollouts
    d, _ = tiny_run
    cfg, sac, dyn, rew, _ = load_checkpoint(os.path.join(d, "ckpt_0001.pt"))
    cfg.rollout_batch = 50
    buf = ReplayBuffer(500, "cpu")
    buf.add(np.random.randn(100, 18), np.random.uniform(-1, 1, (100, 6)), np.zeros(100), np.random.randn(100, 18))
    idx = dyn.net.elites.clone(), rew.net.elites.clone()
    a, b = ReplayBuffer(500, "cpu"), ReplayBuffer(500, "cpu")
    torch.manual_seed(0); branched_rollouts(cfg, sac, dyn, rew, buf, a, 3)
    torch.manual_seed(0); st = penalized_rollouts(cfg, sac, dyn, rew, buf, b, 3, *idx)
    assert a.n == b.n and torch.allclose(a.R[:a.n], b.R[:b.n]) and torch.allclose(a.S2[:a.n], b.S2[:b.n])
    assert st["u_dyn"] > 0 and st["u_rew"] >= 0 and st["trunc_frac"] == 0
    c = ReplayBuffer(500, "cpu")
    torch.manual_seed(0); st2 = penalized_rollouts(cfg, sac, dyn, rew, buf, c, 3, *idx, dyn_penalty=1.0, rew_penalty=1.0, trunc_udyn=1e-9)
    assert st2["trunc_frac"] > 0.99 and c.n == 0
    out = str(tmp_path / "otfix")
    overtrain(d, 1, out, k=2, updates=20, eval_every=20, refresh_every=10, rollout_batch=100, n_starts=3, horizon=10,
              start_sources=("reset", "buffer"), device="cpu", dyn_elites=1, dyn_penalty=0.5, rew_penalty=0.5, trunc_udyn=5.0)
    rows = list(csv.DictReader(open(os.path.join(out, "metrics.csv"))))
    assert float(rows[-1]["roll_udyn"]) > 0 and float(rows[-1]["dis_dyn_reset"]) > 0 and np.isfinite(float(rows[-1]["dis_rew_buffer"]))


def test_bank_distance_units():
    import torch
    from dor import features as F
    from dor.overtrain import BankDistance
    F.set_task("cheetah-run")
    g = torch.Generator().manual_seed(0)
    S = torch.randn(2000, F.STATE_DIM, generator=g)
    bd = BankDistance(S, max_bank=1000)
    near = bd(S[:200] + 1e-4)  # bank points (or their neighbours): about the bank's own spacing or less
    far = bd(S[:200] + 50.0)
    assert float(near.median()) < 1.5 and float(far.min()) > 5.0


def test_distance_penalty_runs_and_logs(tiny_run, tmp_path):
    d, _ = tiny_run
    out = str(tmp_path / "ot_dist")
    overtrain(d, 1, out, k=2, updates=20, eval_every=20, refresh_every=10, rollout_batch=100, n_starts=3, horizon=10,
              device="cpu", dist_penalty=10.0)
    rows = list(csv.DictReader(open(os.path.join(out, "metrics.csv"))))
    assert np.isfinite(float(rows[-1]["roll_dist"])) and float(rows[-1]["roll_dist"]) > 0
    import json
    cfg = json.load(open(os.path.join(out, "config.json")))
    assert cfg["dist_penalty"] == 10.0 and cfg["bank_d0"] > 0


def test_calibrated_distance_penalty(tiny_run, tmp_path):
    d, _ = tiny_run
    out = str(tmp_path / "ot_distq")
    overtrain(d, 1, out, k=2, updates=20, eval_every=20, refresh_every=10, rollout_batch=100, n_starts=3, horizon=10,
              device="cpu", dist_penalty=1.0, dist_quantile=0.9)
    import json
    cfg = json.load(open(os.path.join(out, "config.json")))
    assert cfg["dist_tau"] > 0 and cfg["dist_quantile"] == 0.9
    rows = list(csv.DictReader(open(os.path.join(out, "metrics.csv"))))
    assert np.isfinite(float(rows[-1]["roll_dist"]))


def test_horizon_eval_saves_steps_and_policy(tiny_run, tmp_path):
    import json
    import torch
    d, _ = tiny_run
    out = str(tmp_path / "ot")
    overtrain(d, 1, out, k=2, updates=40, eval_every=30, refresh_every=20, rollout_batch=100, n_starts=3, horizon=10,
              start_sources=("reset",), device="cpu", horizon_eval=7)
    for u in (0, 10, 40):
        r = json.load(open(os.path.join(out, "horizon", f"u{u:07d}.json")))
        assert np.array(r["steps"]["D"]).shape == (7, 100) and np.isfinite(r["steps"]["A"]).all()
        assert torch.load(os.path.join(out, f"policy_{u:07d}.pt"), weights_only=False)["updates"] == u


def test_per_step_rewards_add_up_to_the_returns():
    import torch
    from dor.env import StateEnv, sample_reset_states
    from dor.evaluate import run_cells
    from dor.oracle import OracleDynamics, OracleReward
    from dor.sac import SAC
    cfg = Config(task="cheetah-run")
    env = StateEnv("cheetah-run", seed=1)
    pol = SAC(cfg, torch.device("cpu")).actor
    st = sample_reset_states("cheetah-run", 4, 0)
    ret, steps = run_cells(pol, OracleDynamics(env), OracleReward(env), env, st, 15, per_step=True)
    for c in "ABCD":
        np.testing.assert_allclose(steps[c].sum(0), ret[c], atol=1e-12)


def test_refit_hidden_is_saved_and_reloads(tmp_path):
    """Width comparison: the refitted (wider) model is stored with all its elites and gives the same predictions after loading."""
    import dataclasses
    import torch
    from dor.config import Config
    from dor.models import DynamicsModel
    cfg = dataclasses.replace(Config(), model_hidden=32)
    dyn = DynamicsModel(dataclasses.replace(cfg, model_hidden=48), "cpu")
    torch.save(dict(net=dyn.net.state_dict(), hidden=48, shared=0), tmp_path / "dyn_refit.pt")
    w = torch.load(tmp_path / "dyn_refit.pt", weights_only=False)
    d2 = DynamicsModel(dataclasses.replace(cfg, model_hidden=w["hidden"], model_shared_layers=w["shared"]), "cpu")
    d2.net.load_state_dict(w["net"])
    x = torch.randn(4, d2.net.in_mu.shape[-1])
    assert torch.allclose(dyn.net.predict_all(x)[0], d2.net.predict_all(x)[0]) and len(d2.net.elites) == 5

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

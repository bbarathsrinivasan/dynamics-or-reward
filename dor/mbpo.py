"""State-based MBPO: SAC trained mostly on short branched rollouts of a learned model.

Layout of one run directory:
    config.json, metrics.csv
    ckpt_0005.pt          policy + critics + both ensembles (+ config, env step count)
    buffer_0005.npz       real replay buffer at that epoch
"""
import csv
import dataclasses
import json
import os
import time

import numpy as np
import torch

from dor.buffers import ReplayBuffer
from dor.config import Config
from dor.env import StateEnv
from dor import features as F
from dor.features import featurize
from dor.models import DynamicsModel, RewardModel
from dor.distance import BankDistance, calibrate_bank_distance
from dor.sac import SAC


def get_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def build(cfg, device):
    F.set_task(cfg.task)
    return SAC(cfg, device), DynamicsModel(cfg, device), RewardModel(cfg, device)


def save_checkpoint(path, cfg, sac, dyn, rew, epoch, env_steps):
    torch.save(
        {
            "cfg": dataclasses.asdict(cfg),
            "epoch": epoch,
            "env_steps": env_steps,
            "sac": sac.state_dict(),
            "dyn": dyn.net.state_dict(),
            "rew": rew.net.state_dict(),
            "opt": {k: getattr(sac, k).state_dict() for k in ("opt_a", "opt_q", "opt_alpha")},
        },
        path,
    )


def load_checkpoint(path, device="cpu"):
    """Returns (cfg, sac, dyn, rew, meta). Everything is in eval-ready form."""
    device = torch.device(device)
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = Config(**ck["cfg"])
    sac, dyn, rew = build(cfg, device)
    sac.load_state_dict(ck["sac"])
    dyn.net.load_state_dict(ck["dyn"])
    rew.net.load_state_dict(ck["rew"])
    return cfg, sac, dyn, rew, {"epoch": ck["epoch"], "env_steps": ck["env_steps"]}


def latest_checkpoint(out_dir):
    """(epoch, ckpt path, buffer path) of the newest checkpoint that has its buffer, or None."""
    import glob
    for p in sorted(glob.glob(os.path.join(out_dir, "ckpt_*.pt")), reverse=True):
        ep = int(os.path.basename(p)[5:9])
        b = os.path.join(out_dir, f"buffer_{ep:04d}.npz")
        if os.path.exists(b):
            return ep, p, b
    return None


def rollout_len(cfg, epoch):
    frac = min(1.0, epoch / max(1, cfg.rollout_sched_epochs))
    return int(round(cfg.rollout_len_min + frac * (cfg.rollout_len_max - cfg.rollout_len_min)))


@torch.no_grad()
def branched_rollouts(cfg, sac, dyn, rew, env_buf, model_buf, k, bank_dist=None):
    """MBPO: branch k-step rollouts from real replay states, picking a random elite per step.
    With bank_dist and cfg.dist_penalty > 0, imagined rewards pay the distance-to-data penalty.
    Returns the mean distance of the imagined states to the real data (nan without bank_dist)."""
    S = env_buf.sample(cfg.rollout_batch)[0]
    dsum, n = 0.0, 0
    for _ in range(k):
        feat = featurize(S)
        A, _ = sac.actor(feat)
        S2 = dyn.sample(S, A)
        R = rew.predict(S, A, S2)
        ok = torch.isfinite(S2).all(-1) & (S2.abs().max(-1).values < 1e3)  # drop blown-up imagined states
        if bank_dist is not None and ok.any():
            d = bank_dist(S2[ok])
            dsum, n = dsum + float(d.sum()), n + int(ok.sum())
            if cfg.dist_penalty > 0:
                R = R.clone()
                R[ok] = R[ok] - cfg.dist_penalty * (d - 1).clamp_min(0).to(R.dtype)
        model_buf.add(S[ok], A[ok], R[ok], S2[ok])
        S = S2[ok]
        if len(S) == 0:
            break
    return dsum / n if n else float("nan")


def evaluate_real(cfg, sac, env, episodes):
    rets = []
    for _ in range(episodes):
        s, done, ret = env.reset(), False, 0.0
        while not done:
            a = sac.actor.act(s[None], deterministic=True)[0]
            s, r, done = env.step(a)
            ret += r
        rets.append(ret)
    return float(np.mean(rets))


def train(cfg: Config):
    os.makedirs(cfg.out_dir, exist_ok=True)
    found = latest_checkpoint(cfg.out_dir) if cfg.resume else None
    start_ep = found[0] if found else 0
    if not found:
        with open(os.path.join(cfg.out_dir, "config.json"), "w") as f:
            json.dump(dataclasses.asdict(cfg), f, indent=2)
    seed = cfg.seed + 7919 * start_ep  # a resumed run must not replay the randomness of epochs it already did
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    device = get_device(cfg.device)
    env = StateEnv(cfg.task, seed=seed, episode_len=cfg.episode_len)
    eval_env = StateEnv(cfg.task, seed=cfg.seed + 1000, episode_len=cfg.episode_len)
    sac, dyn, rew = build(cfg, device)
    total = cfg.epochs * cfg.epoch_steps
    env_buf = ReplayBuffer(total + 1, device)
    cycles_per_epoch = max(1, cfg.epoch_steps // cfg.model_train_freq)
    model_buf = ReplayBuffer(cfg.rollout_batch * cfg.rollout_len_max * cycles_per_epoch * cfg.model_retain_epochs, device)

    csv_path = os.path.join(cfg.out_dir, "metrics.csv")
    cols = ["epoch", "env_steps", "train_return", "eval_return", "dyn_val_mse", "rew_val_mse", "rollout_len", "model_buf", "q_loss", "alpha", "minutes", "dyn_err_corr", "roll_dist", "dist_tau"]
    if found:
        ck = torch.load(found[1], map_location=device, weights_only=False)
        sac.load_state_dict(ck["sac"])
        dyn.net.load_state_dict(ck["dyn"])
        rew.net.load_state_dict(ck["rew"])
        for k, sd in ck.get("opt", {}).items():  # checkpoints from before this change have no optimizer state
            getattr(sac, k).load_state_dict(sd)
        b = ReplayBuffer.load_arrays(found[2])
        env_buf.add(b["S"], b["A"], b["R"], b["S2"])
        with open(csv_path) as f:  # keep the rows up to the checkpoint, drop the ones after it
            rows = [r for r in csv.reader(f)]
        with open(csv_path, "w", newline="") as f:
            csv.writer(f).writerows([cols] + [r for r in rows[1:] if r and int(r[0]) <= start_ep])
        print(f"resumed from {found[1]} (epoch {start_ep}, {env_buf.n} transitions)", flush=True)
    else:
        with open(csv_path, "w", newline="") as f:
            csv.writer(f).writerow(cols)

    t0 = time.time()
    s, ep_ret, last_train_ret = env.reset(), 0.0, float("nan")
    dm, rm, sac_info = {"val_mse_raw": float("nan")}, {"val_mse_raw": float("nan")}, {"q_loss": float("nan"), "alpha": float("nan")}
    k = cfg.rollout_len_min
    roll_dist, dist_tau = float("nan"), float("nan")
    for step in range(start_ep * cfg.epoch_steps, total):
        epoch = step // cfg.epoch_steps
        if step >= cfg.init_steps and (step - cfg.init_steps) % cfg.model_train_freq == 0:
            S, A, R, S2 = env_buf.all()
            kw = dict(batch_size=cfg.model_batch, max_epochs=cfg.model_max_epochs, patience=cfg.model_patience)
            dm = dyn.fit(S, A, S2, **kw)
            rm = rew.fit(S, A, S2, R, **kw)
            k = rollout_len(cfg, epoch)
            bank = None
            if cfg.dist_penalty > 0:
                bank = BankDistance(S, seed=cfg.seed + step)
                dist_tau = calibrate_bank_distance(cfg, sac, dyn, env_buf, bank, k, cfg.dist_quantile)
            roll_dist = branched_rollouts(cfg, sac, dyn, rew, env_buf, model_buf, k, bank)

        if step < cfg.init_steps:
            a = rng.uniform(-1, 1, size=F.ACT_DIM)
        else:
            a = sac.actor.act(s[None])[0]
        s2, r, done = env.step(a)
        env_buf.add(s, a, r, s2)
        s, ep_ret = s2, ep_ret + r
        if done:
            last_train_ret, ep_ret = ep_ret, 0.0
            s = env.reset()

        if step >= cfg.init_steps and model_buf.n > 0:
            n_real = int(cfg.batch_size * cfg.real_ratio)
            for _ in range(cfg.utd):
                Sr, Ar, Rr, S2r = env_buf.sample(n_real)
                Sm, Am, Rm, S2m = model_buf.sample(cfg.batch_size - n_real)
                S_, A_, R_, S2_ = torch.cat([Sr, Sm]), torch.cat([Ar, Am]), torch.cat([Rr, Rm]), torch.cat([S2r, S2m])
                sac_info = sac.update(featurize(S_), A_, R_, featurize(S2_))

        if (step + 1) % cfg.epoch_steps == 0:
            ep = (step + 1) // cfg.epoch_steps
            ev = evaluate_real(cfg, sac, eval_env, cfg.eval_episodes)
            row = [ep, step + 1, last_train_ret, ev, dm["val_mse_raw"], rm["val_mse_raw"], k, model_buf.n, float(sac_info["q_loss"]), float(sac_info["alpha"]), (time.time() - t0) / 60, float(dm.get("elite_error_corr", float("nan"))), roll_dist, dist_tau]
            with open(csv_path, "a", newline="") as f:
                csv.writer(f).writerow(row)
            print(f"epoch {ep:4d} step {step + 1:7d} train {last_train_ret:8.1f} eval {ev:8.1f} dyn_mse {dm['val_mse_raw']:.2e} rew_mse {rm['val_mse_raw']:.2e} k {k} ({row[-4]:.1f} min, err corr {row[-3]:.3f}, dist {row[-2]:.2f})", flush=True)
            if ep % cfg.ckpt_every == 0 or ep == cfg.epochs:
                save_checkpoint(os.path.join(cfg.out_dir, f"ckpt_{ep:04d}.pt"), cfg, sac, dyn, rew, ep, step + 1)
                env_buf.save(os.path.join(cfg.out_dir, f"buffer_{ep:04d}.npz"))
    return sac, dyn, rew

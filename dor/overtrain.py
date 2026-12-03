"""Frozen-model overtraining: the regime where model exploitation should appear.

Take a checkpoint's learned dynamics + reward models (trained on the real data of that epoch), FREEZE them, and keep
training the policy purely inside them (no new real data). Every `eval_every` SAC updates the four-cell evaluation is run, so
the output is a curve: how the gap D - A, and its dynamics / reward split, grow with policy optimisation against a fixed
model. Knobs: which checkpoint (how much real data the model saw), rollout horizon k, real-data ratio, fresh vs warm policy.

Where imagined rollouts start (start_bank):
  "buffer"  MBPO default: real replay-buffer states of the checkpoint (mostly visited by older policies).
  "policy"  Dreamer-style: a bank of states visited by the policy itself in the real simulator (bank_eps episodes of
            bank_len steps, stochastic policy). With bank_refresh > 0 the bank is re-collected from the CURRENT policy every
            bank_refresh updates (Dreamer's refresh_every). Only states are taken from these episodes; no real transition
            ever enters the SAC batch unless real_ratio > 0.
Evaluation start states: "reset", "buffer" and "bank" (the current bank).

Ensemble ablation (dyn_elites / rew_elites): MBPO samples a random elite member per imagined step, which averages out any
one member's errors. Setting dyn_elites=1 (and/or rew_elites=1) makes the policy train AND be evaluated against a single
member (the elite of rank elite_rank, 0 = lowest held-out error), like Dreamer's single world model. 0 = keep the
checkpoint's ensemble.

Fixes (applied to the imagined rewards the policy trains on; disagreement is always measured with the checkpoint's FULL
elite set, even when the policy samples a single member):
  dyn_penalty  lambda_d * u_dyn, u_dyn = RMS over state dims of the std across elites of the predicted (normalized) delta
               (MOPO-style uncertainty penalty, using ensemble disagreement)
  rew_penalty  lambda_r * u_rew, u_rew = std across reward elites of the predicted reward
  trunc_udyn   drop imagined transitions (and stop that rollout) once u_dyn exceeds this threshold (0 = off)
Refit (independence test): refit="independent" or "shared" refits the DYNAMICS ensemble from scratch on the checkpoint's
own replay buffer before overtraining (same data, same procedure); "shared" ties the first refit_shared_layers hidden
layers across members (default: all hidden layers, i.e. one shared trunk with per-member output heads, like Dreamer's
ensemble of prior heads). "independent" is the matched control. The elites' error correlation on held-out data is
stored in config.json.
Detector: at every evaluation the mean u_dyn / u_rew along imagined policy rollouts from each start source are logged
(dis_dyn_<src>, dis_rew_<src>), next to the measured gap, so disagreement can be tested as a simulator-free signal.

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
from dor import features as FT
from dor.features import featurize
from dor.mbpo import branched_rollouts, build, load_checkpoint
from dor.oracle import LearnedDynamics, LearnedReward


@torch.no_grad()
def disagreement(dyn, rew, S, A, S2, dyn_idx, rew_idx):
    """Per-sample ensemble disagreement over the given member indices: (u_dyn [B], u_rew [B])."""
    m, _ = dyn.net.predict_all(dyn.inputs(S, A))  # [M, B, D] raw delta
    m = (m[dyn_idx] - dyn.net.out_mu) / dyn.net.out_std  # normalized so all state dims count equally
    u_dyn = m.std(0).pow(2).mean(-1).sqrt()
    r, _ = rew.net.predict_all(rew.inputs(S, A, S2))
    u_rew = r[rew_idx].squeeze(-1).std(0)
    return u_dyn, u_rew


class BankDistance:
    """Distance from (featurized) states to the nearest real state in a bank, in units of the bank's own median
    leave-one-out nearest-neighbour distance (1 = as far from the data as real states are from each other).
    Features are standardised per dimension. Mirrors the Dreamer distance-to-data penalty (dreamer-exploitation
    analysis/overtrain.py), without the PCA step: MBPO states are low-dimensional."""

    def __init__(self, S, max_bank=20_000, chunk=4096, seed=0):
        S = torch.as_tensor(S, dtype=torch.float32)
        if len(S) > max_bank:
            g = torch.Generator(device=S.device).manual_seed(seed)
            S = S[torch.randperm(len(S), generator=g, device=S.device)[:max_bank]]
        Z = featurize(S)
        self.mu = Z.mean(0, keepdim=True)
        self.sd = Z.std(0, keepdim=True).clamp_min(1e-6)
        self.B = (Z - self.mu) / self.sd
        self.b2 = (self.B ** 2).sum(1)
        self.chunk = chunk
        self.d0 = float(self._nn(self.B, exclude_self=True).median().clamp_min(1e-8))

    @torch.no_grad()
    def _nn(self, X, exclude_self=False):
        out = []
        for i in range(0, X.shape[0], self.chunk):
            x = X[i:i + self.chunk]
            d2 = (x ** 2).sum(1, keepdim=True) + self.b2[None] - 2 * x @ self.B.T
            if exclude_self:
                r = torch.arange(x.shape[0], device=X.device)
                d2[r, i + r] = float("inf")
            out.append(d2.min(1).values.clamp_min(0).sqrt())
        return torch.cat(out) if out else torch.zeros(0, device=X.device)

    @torch.no_grad()
    def __call__(self, S):
        return self._nn((featurize(S) - self.mu) / self.sd) / self.d0


@torch.no_grad()
def calibrate_bank_distance(cfg, sac, dyn, start_buf, bank_dist, k, q):
    """Rescale bank_dist so that 1 = the q-quantile of the distance of the STARTING policy's own imagined states.
    The penalty then only hits states farther from the data than the frozen model's normal rollouts already are
    (in MBPO those sit at about 2x the real data's spacing, so the uncalibrated threshold of 1 penalises everything)."""
    S = start_buf.sample(cfg.rollout_batch)[0]
    ds = []
    for _ in range(k):
        A, _ = sac.actor(featurize(S))
        S2 = dyn.sample(S, A)
        ok = torch.isfinite(S2).all(-1) & (S2.abs().max(-1).values < 1e3)
        if not ok.any():
            break
        ds.append(bank_dist(S2[ok]))
        S = S2[ok]
    tau = float(torch.quantile(torch.cat(ds)[:1_000_000], q)) if ds else 1.0
    bank_dist.d0 *= tau
    return tau


@torch.no_grad()
def penalized_rollouts(cfg, sac, dyn, rew, start_buf, model_buf, k, dyn_idx, rew_idx, dyn_penalty=0.0, rew_penalty=0.0, trunc_udyn=0.0,
                       dist_penalty=0.0, bank_dist=None):
    """MBPO branched rollouts (identical to dor.mbpo.branched_rollouts when all fixes are off) with optional
    disagreement penalties on the reward and disagreement-based truncation. Returns rollout statistics."""
    S = start_buf.sample(cfg.rollout_batch)[0]
    ud_sum = ur_sum = dist_sum = 0.0
    n_tot = n_cut = 0
    for _ in range(k):
        A, _ = sac.actor(featurize(S))
        S2 = dyn.sample(S, A)
        R = rew.predict(S, A, S2)
        ok = torch.isfinite(S2).all(-1) & (S2.abs().max(-1).values < 1e3)
        S2c = torch.where(ok.unsqueeze(-1), S2, S)
        u_dyn, u_rew = disagreement(dyn, rew, S, A, S2c, dyn_idx, rew_idx)
        ud_sum += float(u_dyn[ok].sum()); ur_sum += float(u_rew[ok].sum()); n_tot += int(ok.sum())
        if trunc_udyn > 0:
            cut = ok & (u_dyn > trunc_udyn)
            n_cut += int(cut.sum())
            ok = ok & ~cut
        R = R - dyn_penalty * u_dyn - rew_penalty * u_rew
        if bank_dist is not None:
            dist = bank_dist(S2c)
            dist_sum += float(dist[ok].sum())
            if dist_penalty:
                R = R - dist_penalty * (dist - 1).clamp_min(0)
        model_buf.add(S[ok], A[ok], R[ok], S2[ok])
        S = S2[ok]
        if len(S) == 0:
            break
    n = max(n_tot, 1)
    return {"u_dyn": ud_sum / n, "u_rew": ur_sum / n, "trunc_frac": n_cut / n, "dist": dist_sum / n if bank_dist is not None else float("nan")}


@torch.no_grad()
def imagined_disagreement(actor, dyn, rew, starts, horizon, dyn_idx, rew_idx, device, seed=0):
    """Mean ensemble disagreement along imagined policy rollouts (the sampling models) from the given starts."""
    g = torch.Generator(device=device).manual_seed(seed)
    S = torch.as_tensor(starts, dtype=torch.float32, device=device)
    ud, ur, n = 0.0, 0.0, 0
    for _ in range(horizon):
        A, _ = actor(featurize(S))
        S2 = dyn.sample(S, A, g)
        ok = torch.isfinite(S2).all(-1) & (S2.abs().max(-1).values < 1e3)
        if not ok.any():
            break
        S, A, S2 = S[ok], A[ok], S2[ok]
        u_dyn, u_rew = disagreement(dyn, rew, S, A, S2, dyn_idx, rew_idx)
        ud += float(u_dyn.sum()); ur += float(u_rew.sum()); n += len(S)
        S = S2
    return ud / max(n, 1), ur / max(n, 1)


def restrict_elites(net, k, rank=0):
    """Use only k elites of a fitted ProbEnsemble (k=1: the elite of the given rank). Elites are stored best-first."""
    if not k:
        return [int(i) for i in net.elites]
    if k == 1:
        net.elites = net.elites[rank:rank + 1].clone()
    else:
        net.elites = net.elites[:k].clone()
    net.n_elites = len(net.elites)
    return [int(i) for i in net.elites]


@torch.no_grad()
def collect_policy_states(task, actor, n_eps, ep_len, seed):
    """States visited by the (stochastic) policy in the real simulator: (n_eps * ep_len, state_dim), plus mean return."""
    envs = [StateEnv(task, seed=seed + i, episode_len=ep_len) for i in range(n_eps)]
    S = np.stack([e.reset() for e in envs])
    out, ret = [], np.zeros(n_eps)
    for _ in range(ep_len):
        out.append(S.copy())
        A = actor.act(S)
        steps = [e.step(a) for e, a in zip(envs, A)]
        S = np.stack([st[0] for st in steps])
        ret += np.array([st[1] for st in steps])
    return np.concatenate(out), float(ret.mean())


def overtrain(run_dir, epoch, out_dir, k=5, updates=100_000, eval_every=10_000, refresh_every=2_500, rollout_batch=10_000,
              real_ratio=0.0, fresh=False, n_starts=50, horizon=1000, start_sources=("reset", "buffer"), seed=0, device="auto",
              start_bank="buffer", bank_refresh=0, bank_eps=10, bank_len=1000, dyn_elites=0, rew_elites=0, elite_rank=0,
              dyn_penalty=0.0, rew_penalty=0.0, trunc_udyn=0.0, det_horizon=200,
              refit="none", refit_shared_layers=-1, refit_epochs=200, refit_patience=10, dist_penalty=0.0, dist_log=False,
              dist_quantile=0.0):
    device = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device))
    torch.manual_seed(seed)
    np.random.seed(seed)
    ckpt = os.path.join(run_dir, f"ckpt_{epoch:04d}.pt")
    cfg, sac, dyn, rew, meta = load_checkpoint(ckpt, device)
    if fresh:  # new policy/critics: "what does a policy trained from scratch in this frozen model do?"
        sac = build(cfg, device)[0]
    cfg = dataclasses.replace(cfg, rollout_batch=rollout_batch)
    refit_stats = {}
    d0 = ReplayBuffer.load_arrays(os.path.join(run_dir, f"buffer_{epoch:04d}.npz"))
    if refit != "none":
        assert refit in ("independent", "shared"), refit
        from dor.models import DynamicsModel, ProbEnsemble
        Sx, Ax, S2x = (torch.as_tensor(d0[k], dtype=torch.float32, device=device) for k in ("S", "A", "S2"))
        old = dyn
        shared = 0 if refit == "independent" else (cfg.model_layers - 1 if refit_shared_layers < 0 else refit_shared_layers)
        dyn = DynamicsModel(cfg, device)
        dyn.net = ProbEnsemble(FT.FEAT_DIM + FT.ACT_DIM, FT.STATE_DIM, cfg.n_members, cfg.n_elites, cfg.model_hidden, cfg.model_layers,
                               cfg.model_lr, shared_layers=shared).to(device)
        g = torch.Generator(device=device).manual_seed(seed + 77)
        fit = dyn.fit(Sx, Ax, S2x, batch_size=cfg.model_batch, max_epochs=refit_epochs, patience=refit_patience, gen=g)
        # same held-out split for the checkpoint's own model, for reference
        Xh, Yh = old.inputs(Sx, Ax), S2x - Sx
        refit_stats = dict(refit=refit, shared_layers=shared, refit_val_mse_raw=fit["val_mse_raw"], refit_error_corr=fit["elite_error_corr"],
                           ckpt_error_corr_all_data=old.net.error_correlation(Xh, Yh), refit_error_corr_all_data=dyn.net.error_correlation(Xh, Yh))
        print("refit:", refit_stats, flush=True)
    full_dyn_idx, full_rew_idx = dyn.net.elites.clone(), rew.net.elites.clone()
    dyn_members = restrict_elites(dyn.net, dyn_elites, elite_rank)
    rew_members = restrict_elites(rew.net, rew_elites, elite_rank)
    d = d0
    env_buf = ReplayBuffer(len(d["S"]), device)
    env_buf.add(d["S"], d["A"], d["R"], d["S2"])
    model_buf = ReplayBuffer(rollout_batch * k, device)
    bank_dist = BankDistance(env_buf.all()[0], seed=seed) if (dist_penalty or dist_log) else None
    dist_tau = calibrate_bank_distance(cfg, sac, dyn, env_buf, bank_dist, k, dist_quantile) if (bank_dist and dist_quantile > 0) else None
    true_env = StateEnv(cfg.task, seed=cfg.seed + 5000, episode_len=1000)
    ldyn, lrew = LearnedDynamics(dyn, device), LearnedReward(rew, device)
    assert start_bank in ("buffer", "policy"), start_bank
    bank = {"S": None, "ret": float("nan"), "buf": None, "n": 0}

    def refresh_bank():
        S, r = collect_policy_states(cfg.task, sac.actor, bank_eps, min(bank_len, 1000), seed + 10_000 * (bank["n"] + 1))
        buf = ReplayBuffer(len(S), device)
        Z = np.zeros((len(S), FT.ACT_DIM))
        buf.add(S, Z, np.zeros(len(S)), S)
        bank.update(S=S, ret=r, buf=buf, n=bank["n"] + 1)

    if start_bank == "policy" or "bank" in start_sources:
        refresh_bank()

    os.makedirs(os.path.join(out_dir, "eval"), exist_ok=True)
    info = dict(run_dir=run_dir, epoch=epoch, k=k, updates=updates, real_ratio=real_ratio, fresh=fresh, n_real_transitions=int(env_buf.n),
                rollout_batch=rollout_batch, refresh_every=refresh_every, task=cfg.task, ckpt_seed=cfg.seed,
                start_bank=start_bank, bank_refresh=bank_refresh, bank_eps=bank_eps, bank_len=bank_len, start_sources=list(start_sources),
                dyn_elites=dyn_elites, rew_elites=rew_elites, elite_rank=elite_rank, dyn_members=dyn_members, rew_members=rew_members,
                dyn_penalty=dyn_penalty, rew_penalty=rew_penalty, trunc_udyn=trunc_udyn, det_horizon=det_horizon,
                dist_penalty=dist_penalty, dist_log=dist_log, dist_quantile=dist_quantile, dist_tau=dist_tau,
                bank_d0=bank_dist.d0 if bank_dist else None,
                full_dyn_elites=[int(i) for i in full_dyn_idx], full_rew_elites=[int(i) for i in full_rew_idx], **refit_stats)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(info, f, indent=2)
    csv_path = os.path.join(out_dir, "metrics.csv")
    cols = ["updates", "q_loss", "alpha", "imag_reward_mean", "imag_state_absmax", "minutes", "bank_return", "bank_refreshes",
                                                                                          "roll_udyn", "roll_urew", "roll_trunc_frac", "roll_dist"] + [f"{c}_{s}" for s in start_sources for c in ("A", "B", "C", "D", "dynamics", "reward", "total", "dis_dyn", "dis_rew")]
    with open(csv_path, "w", newline="") as f:
        csv.writer(f).writerow(cols)

    def evaluate(u, q_loss, alpha, stats):
        row = [u, q_loss, alpha, stats[0], stats[1], (time.time() - t0) / 60, bank["ret"], bank["n"],
               rstats.get("u_dyn", float("nan")), rstats.get("u_rew", float("nan")), rstats.get("trunc_frac", float("nan")), rstats.get("dist", float("nan"))]
        line = f"upd {u:7d} "
        for src in start_sources:
            if src == "bank":
                starts = bank["S"][np.random.default_rng(0).choice(len(bank["S"]), size=n_starts, replace=False)]
            else:
                starts = get_start_states(cfg.task, n_starts, 0, src, run_dir, epoch)
            cells = run_cells(sac.actor, ldyn, lrew, true_env, starts, horizon, 1.0, 0, False)
            res = {"track": "state", "task": cfg.task, "seed": cfg.seed, "epoch": u, "env_steps": meta["env_steps"], "horizon": horizon, "gamma": 1.0,
                   "n_starts": n_starts, "oracle": False, "start_source": src, "ckpt_epoch": epoch, "k": k, "updates": u, "cells": {c: v.tolist() for c, v in cells.items()}}
            m, sh = summarize(res)
            dd, dr = imagined_disagreement(sac.actor, dyn, rew, starts, min(det_horizon, horizon), full_dyn_idx, full_rew_idx, device)
            res["dis_dyn"], res["dis_rew"] = dd, dr
            with open(os.path.join(out_dir, "eval", f"upd_{u:07d}_{src}.json"), "w") as f:
                json.dump(res, f)
            row += [m["A"], m["B"], m["C"], m["D"], sh["dynamics"][0], sh["reward"][0], sh["total"][0], dd, dr]
            line += f"| {src}: A={m['A']:7.1f} D={m['D']:7.1f} dyn={sh['dynamics'][0]:+7.1f} rew={sh['reward'][0]:+7.1f} tot={sh['total'][0]:+7.1f} u_dyn={dd:.3f} "
        with open(csv_path, "a", newline="") as f:
            csv.writer(f).writerow(row)
        print(line + f"({row[5]:.1f} min)", flush=True)

    t0 = time.time()
    q_loss, alpha, stats = float("nan"), float("nan"), (float("nan"), float("nan"))
    rstats = {}
    evaluate(0, q_loss, alpha, stats)
    n_real = int(cfg.batch_size * real_ratio)
    for u in range(1, updates + 1):
        if bank_refresh and u > 1 and (u - 1) % bank_refresh == 0:
            refresh_bank()
        if (u - 1) % refresh_every == 0:
            model_buf.n, model_buf.ptr = 0, 0
            rstats = penalized_rollouts(cfg, sac, dyn, rew, env_buf if start_bank == "buffer" else bank["buf"], model_buf, k,
                                        full_dyn_idx, full_rew_idx, dyn_penalty, rew_penalty, trunc_udyn,
                                        dist_penalty, bank_dist)
            Sm, _, Rm, _ = model_buf.all()
            stats = (float(Rm.mean()), float(Sm.abs().max()))
        Sm, Am, Rm, S2m = model_buf.sample(cfg.batch_size - n_real)
        if n_real:
            Sr, Ar, Rr, S2r = env_buf.sample(n_real)
            Sm, Am, Rm, S2m = torch.cat([Sr, Sm]), torch.cat([Ar, Am]), torch.cat([Rr, Rm]), torch.cat([S2r, S2m])
        si = sac.update(featurize(Sm), Am, Rm, featurize(S2m))
        if u % eval_every == 0 or u == updates:
            evaluate(u, float(si["q_loss"]), float(si["alpha"]), stats)

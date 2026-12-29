"""Freeze the models of one checkpoint and keep optimising the policy inside them.

  python scripts/overtrain.py runs/dense_s0 --epoch 10 --k 25 --updates 100000 --out_dir runs/overtrain/dense_s0_e10_k25
  # Dreamer-style imagination: start from states the current policy visits (bank refreshed every 5k updates)
  python scripts/overtrain.py runs/cheetah_s0 --epoch 20 --k 25 --start_bank policy --bank_refresh 5000 --start_sources reset,buffer,bank ...
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dor.overtrain import overtrain

p = argparse.ArgumentParser()
p.add_argument("run_dir")
p.add_argument("--epoch", type=int, required=True, help="checkpoint epoch whose models are frozen")
p.add_argument("--out_dir", required=True)
p.add_argument("--k", type=int, default=5, help="imagined rollout horizon during training")
p.add_argument("--updates", type=int, default=100_000)
p.add_argument("--eval_every", type=int, default=10_000)
p.add_argument("--refresh_every", type=int, default=2_500)
p.add_argument("--rollout_batch", type=int, default=10_000)
p.add_argument("--real_ratio", type=float, default=0.0)
p.add_argument("--fresh", action="store_true", help="re-initialise policy and critics")
p.add_argument("--n_starts", type=int, default=50)
p.add_argument("--horizon", type=int, default=1000)
p.add_argument("--start_sources", default="reset,buffer")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--start_bank", choices=["buffer", "policy"], default="buffer", help="where imagined rollouts start (see dor/overtrain.py)")
p.add_argument("--bank_refresh", type=int, default=0, help="re-collect the policy-state bank every N updates (0 = fixed bank)")
p.add_argument("--bank_eps", type=int, default=10)
p.add_argument("--bank_len", type=int, default=1000)
p.add_argument("--dyn_elites", type=int, default=0, help="1 = train/evaluate against a single dynamics member (0 = full elite set)")
p.add_argument("--rew_elites", type=int, default=0, help="1 = single reward-model member (0 = full elite set)")
p.add_argument("--elite_rank", type=int, default=0, help="which elite when *_elites=1 (0 = best held-out error)")
p.add_argument("--dyn_penalty", type=float, default=0.0, help="fix A2: subtract lambda * dynamics-ensemble disagreement from imagined rewards")
p.add_argument("--rew_penalty", type=float, default=0.0, help="fix B1: subtract lambda * reward-ensemble disagreement from imagined rewards")
p.add_argument("--trunc_udyn", type=float, default=0.0, help="fix A3: stop imagined rollouts once dynamics disagreement exceeds this (0 = off)")
p.add_argument("--det_horizon", type=int, default=200, help="steps of imagined rollout used to log the disagreement detector")
p.add_argument("--refit", choices=["none", "independent", "shared"], default="none",
               help="refit the dynamics ensemble on the checkpoint's buffer: independent members (control) or a shared trunk")
p.add_argument("--refit_shared_layers", type=int, default=-1, help="hidden layers tied across members for --refit shared (-1 = all)")
p.add_argument("--refit_epochs", type=int, default=200)
p.add_argument("--refit_patience", type=int, default=10)
p.add_argument("--refit_hidden", type=int, default=0, help="hidden width of the refitted dynamics model (0 = as in the checkpoint)")
p.add_argument("--dist_penalty", type=float, default=0.0,
               help="fix A4: subtract lambda * max(d - 1, 0) from imagined rewards, d = distance of the imagined state to the "
                    "nearest real buffer state in units of the buffer's own nearest-neighbour spacing")
p.add_argument("--dist_log", action="store_true", help="log that distance (roll_dist) without penalising")
p.add_argument("--dist_quantile", type=float, default=0.0,
               help="calibrate: 1 = this quantile of the starting policy's imagined-state distances (0 = real-data spacing)")
p.add_argument("--horizon_eval", type=int, default=0,
               help="H > 0: save per-step cells over H steps from policy-visited states, and the policy, at 0, 1/4 and all updates")
p.add_argument("--device", default="auto")
a = p.parse_args()
overtrain(a.run_dir, a.epoch, a.out_dir, a.k, a.updates, a.eval_every, a.refresh_every, a.rollout_batch, a.real_ratio, a.fresh,
          a.n_starts, a.horizon, tuple(a.start_sources.split(",")), a.seed, a.device,
          a.start_bank, a.bank_refresh, a.bank_eps, a.bank_len, a.dyn_elites, a.rew_elites, a.elite_rank,
          a.dyn_penalty, a.rew_penalty, a.trunc_udyn, a.det_horizon, a.refit, a.refit_shared_layers, a.refit_epochs, a.refit_patience,
          a.dist_penalty, a.dist_log, a.dist_quantile, a.horizon_eval, a.refit_hidden)

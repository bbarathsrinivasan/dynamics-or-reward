"""Freeze the models of one checkpoint and keep optimising the policy inside them.

  python scripts/overtrain.py runs/dense_s0 --epoch 10 --k 25 --updates 100000 --out_dir runs/overtrain/dense_s0_e10_k25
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
p.add_argument("--device", default="auto")
a = p.parse_args()
overtrain(a.run_dir, a.epoch, a.out_dir, a.k, a.updates, a.eval_every, a.refresh_every, a.rollout_batch, a.real_ratio, a.fresh,
          a.n_starts, a.horizon, tuple(a.start_sources.split(",")), a.seed, a.device)

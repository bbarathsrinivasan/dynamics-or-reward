"""Four-cell eval of frozen checkpoints.

  python scripts/eval.py runs/dense_s0/ckpt_0050.pt            # one checkpoint
  python scripts/eval.py runs/dense_s0                          # every checkpoint in the run
  python scripts/eval.py runs/dense_s0 --oracle                 # sanity: true simulator as the "learned" models

Writes runs/<run>/eval/<name>.json (schema in dor/evaluate.py) and prints cell means + shares.
"""
import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dor.evaluate import evaluate_checkpoint, summarize

p = argparse.ArgumentParser()
p.add_argument("path", help="checkpoint file or run directory")
p.add_argument("--n_starts", type=int, default=100)
p.add_argument("--horizon", type=int, default=200)
p.add_argument("--gamma", type=float, default=1.0)
p.add_argument("--seed", type=int, default=0, help="eval seed (start states + policy noise); keep fixed across checkpoints")
p.add_argument("--start_source", choices=["reset", "buffer"], default="reset")
p.add_argument("--deterministic", action="store_true")
p.add_argument("--oracle", action="store_true")
p.add_argument("--device", default="cpu")
a = p.parse_args()

ckpts = sorted(glob.glob(os.path.join(a.path, "ckpt_*.pt"))) if os.path.isdir(a.path) else [a.path]
run_dir = a.path if os.path.isdir(a.path) else os.path.dirname(a.path)
for ck in ckpts:
    name = os.path.basename(ck).replace(".pt", "") + ("_oracle" if a.oracle else "")
    res = evaluate_checkpoint(ck, a.n_starts, a.horizon, a.gamma, a.seed, a.start_source, a.deterministic, a.oracle, a.device, os.path.join(run_dir, "eval", name + ".json"))
    means, sh = summarize(res)
    print(f"{name}: " + " ".join(f"{c}={v:8.2f}" for c, v in means.items()) + " | " + " ".join(f"{k}={m:+.2f}±{s:.2f}" for k, (m, s) in sh.items()), flush=True)

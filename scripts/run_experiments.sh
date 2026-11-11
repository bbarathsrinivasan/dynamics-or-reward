#!/usr/bin/env bash
# Dense + sparse cartpole, 3 seeds each, then eval every checkpoint and plot.
# Midway-report target: one clean 2x2 (cells A-D) on dense and sparse.
#   bash scripts/run_experiments.sh            # full
#   EPOCHS=30 bash scripts/run_experiments.sh  # shorter
set -euo pipefail
cd "$(dirname "$0")/.."
. .venv/bin/activate
EPOCHS=${EPOCHS:-100}
for task in cartpole-swingup cartpole-swingup_sparse; do
  tag=$([ "$task" = cartpole-swingup ] && echo dense || echo sparse)
  for seed in 0 1 2; do
    python scripts/train.py --task "$task" --seed "$seed" --epochs "$EPOCHS" --out_dir "runs/${tag}_s${seed}"
    python scripts/eval.py "runs/${tag}_s${seed}"
    python scripts/eval.py "runs/${tag}_s${seed}" --oracle   # sanity: must print A=B=C=D
  done
done
python scripts/attribute.py 'runs/*/eval/ckpt_*.json' --out results

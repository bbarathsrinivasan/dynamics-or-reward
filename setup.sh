#!/usr/bin/env bash
# Create .venv and install everything. Run from the repo root:  bash setup.sh
set -euo pipefail
python3 -m venv .venv
. .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
# --no-deps: avoids the labmaze build failure on Python >= 3.13 (labmaze is only used by the maze tasks)
pip install --no-deps dm_control==1.0.28
python - <<'EOF'
from dm_control import suite
import torch
for t in ("swingup", "swingup_sparse"):
    e = suite.load("cartpole", t)
    e.reset()
    print(t, "state:", e.physics.get_state().shape)
print("torch", torch.__version__, "| cuda:", torch.cuda.is_available())
EOF
echo "OK. Next:  source .venv/bin/activate && pytest -q"

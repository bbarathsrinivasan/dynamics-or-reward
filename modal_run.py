"""Run Track 1 on Modal: one container per (task, seed), results on a persistent volume.

    pip install modal && modal setup                 # once, on your machine

    modal run modal_run.py --mode check             # install check: pytest + oracle sanity (CPU, ~minutes)
    modal run modal_run.py --mode smoke             # 3-epoch run on dense seed 0, evaluated end to end
    modal run modal_run.py --mode full              # dense + sparse x 3 seeds, 100 epochs each, in parallel
    modal run modal_run.py --mode full --epochs 60 --extra "--utd 5"

    modal volume get dor-runs results ./results     # attribution_*.png + attribution_summary.csv
    modal volume get dor-runs runs ./runs           # run dirs: metrics.csv, checkpoints, eval/*.json

Env: DOR_GPU=T4 (default) | L4 | A10G | none   -> GPU type for training jobs ("none" = CPU only).
"""
import os
import subprocess
import sys

import modal

GPU = os.environ.get("DOR_GPU", "T4")
TASKS = ["cartpole-swingup", "cartpole-swingup_sparse"]
TAG = {"cartpole-swingup": "dense", "cartpole-swingup_sparse": "sparse"}
REPO = "/root/repo"
VOL_PATH = "/vol"

app = modal.App("dynamics-or-reward")
vol = modal.Volume.from_name("dor-runs", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy", "torch", "mujoco", "dm_control", "matplotlib", "pytest")
    .add_local_dir(
        os.path.dirname(os.path.abspath(__file__)),
        REPO,
        ignore=[".venv", ".git", "runs", "results", "__pycache__", ".pytest_cache", "*.tar.gz"],
    )
)


def sh(cmd, **kw):
    """Run a command in the repo, streaming output; raise on failure."""
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=REPO, check=True, env={**os.environ, "PYTHONWARNINGS": "ignore"}, **kw)


@app.function(image=image, cpu=2, timeout=1800)
def check():
    """Same checks as locally: all tests, which include the oracle sanity (A=B=C=D)."""
    sh([sys.executable, "-m", "pytest", "-q", "-W", "ignore"])
    return "tests passed"


@app.function(image=image, gpu=None if GPU.lower() == "none" else GPU, cpu=4, timeout=8 * 3600, volumes={VOL_PATH: vol})
def run_job(task: str, seed: int, epochs: int, extra: str = "", n_starts: int = 100, horizon: int = 200):
    """Train one (task, seed), then evaluate every checkpoint (+ oracle sanity) into the volume."""
    run_dir = f"{VOL_PATH}/runs/{TAG[task]}_s{seed}"
    train = [sys.executable, "scripts/train.py", "--task", task, "--seed", str(seed), "--epochs", str(epochs), "--out_dir", run_dir]
    sh(train + extra.split())
    vol.commit()  # training result is safe even if eval fails
    ev = [sys.executable, "scripts/eval.py", run_dir, "--n_starts", str(n_starts), "--horizon", str(horizon)]
    sh(ev)
    sh(ev + ["--oracle"])  # every oracle line must show A=B=C=D
    vol.commit()
    return f"{TAG[task]}_s{seed}: done"


@app.function(image=image, cpu=2, timeout=1800, volumes={VOL_PATH: vol})
def attribute():
    vol.reload()
    os.makedirs(f"{VOL_PATH}/results", exist_ok=True)
    sh([sys.executable, "scripts/attribute.py", f"{VOL_PATH}/runs/*/eval/ckpt_*.json", "--out", f"{VOL_PATH}/results"])
    vol.commit()


@app.local_entrypoint()
def main(mode: str = "full", epochs: int = 100, seeds: int = 3, extra: str = ""):
    if mode == "check":
        print(check.remote())
        return
    if mode == "smoke":
        jobs = [(TASKS[0], 0, 3, "--ckpt_every 1 " + extra, 20, 100)]
    elif mode == "full":
        jobs = [(t, s, epochs, extra, 100, 200) for t in TASKS for s in range(seeds)]
    else:
        raise SystemExit("--mode must be check | smoke | full")
    for r in run_job.starmap(jobs):
        print(r)
    attribute.remote()
    print("results in volume 'dor-runs':  modal volume get dor-runs results ./results")

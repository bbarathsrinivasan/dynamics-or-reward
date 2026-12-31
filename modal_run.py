"""Run Track 1 on Modal: one container per (task, seed), results on a persistent volume.

    pip install modal && modal setup                 # once, on your machine

    modal run modal_run.py --mode check              # install check: pytest + oracle sanity (CPU, minutes)
    modal run modal_run.py --mode smoke              # 3-epoch dense run, evaluated end to end
    modal run modal_run.py --mode full               # dense (100 ep) + sparse (200 ep) x 3 seeds, in parallel
    modal run modal_run.py --mode full --tasks dense --seeds 1          # dense only, one seed
    modal run modal_run.py --mode full --epochs 60 --sparse_epochs 120 --extra "--utd 5"
    modal run --detach modal_run.py --mode full --no-wait   # submit and return: jobs keep running with your laptop OFF

    modal run modal_run.py --mode eval               # (re)evaluate every run already on the volume, then attribute
    modal run modal_run.py --mode attribute          # just rebuild the plots/CSV from existing eval JSONs

    # frozen-model overtraining (results in the volume under overtrain/<run>_e<epoch>_k<k>_<tag>)
    modal run --detach modal_run.py --mode overtrain --no-wait --ot-runs cheetah_s0,cheetah_s1 --ot-epochs 20,100 --ot-ks 25 \
        --ot-tag polbank_r5k --extra "--start_bank policy --bank_refresh 5000 --start_sources reset,buffer,bank --n_starts 20 --horizon 500"

    # per-step cells for the horizon-scaling test: normal checkpoints / frozen test (also saves the adapted policy)
    modal run --detach modal_run.py --mode horizon --ot-runs cheetah_s0,cheetah_s1 --ot-epochs 20,50,100
    modal run --detach modal_run.py --mode overtrain --no-wait --ot-runs cheetah_s0 --ot-epochs 20,50 --ot-ks 25 --ot-tag hz_ens --extra "--n_starts 20 --horizon 500 --horizon_eval 100"

    # control: original and adapted policy scored from the same start states, for every hz_* frozen test of a run
    modal run --detach modal_run.py --mode fixed --ot-runs cheetah_s0,walker_s0

    modal app list                                   # status of running/finished apps (or modal.com -> Apps)
    modal app logs <app-id>                          # live logs from any machine; modal app stop <app-id> to cancel
    modal volume get dor-runs results ./results      # attribution_*.png + attribution_summary.csv
    modal volume get dor-runs runs ./runs            # run dirs: metrics.csv, checkpoints, eval/*.json
    modal volume get dor-runs runs/sparse_s0/metrics.csv ./m.csv     # peek at a run in progress

Training jobs commit the volume every 10 minutes, so metrics.csv and checkpoints are visible (and survive
a timeout) while a job is still running. If a job dies, `--mode eval` evaluates whatever checkpoints exist.

Env: DOR_GPU=T4 (default) | L4 | A10G | none   -> GPU type for training jobs ("none" = CPU only).
Physics is pinned to the same MuJoCo / dm_control versions as the DreamerV3 track, so the two are comparable.
"""
import glob
import os
import subprocess
import sys

import modal

GPU = os.environ.get("DOR_GPU", "T4")
TASKS = ["cartpole-swingup", "cartpole-swingup_sparse", "acrobot-swingup", "cheetah-run", "walker-walk", "hopper-hop",
         "walker-run", "hopper-stand"]
TAG = {"cartpole-swingup": "dense", "cartpole-swingup_sparse": "sparse", "acrobot-swingup": "acrobot", "cheetah-run": "cheetah",
       "walker-walk": "walker", "hopper-hop": "hopper", "walker-run": "walkerrun", "hopper-stand": "hopstand"}
REPO = "/root/repo"
VOL_PATH = "/vol"
COMMIT_EVERY_S = 600
# SAC updates (~86% of train time) are single-thread / kernel-launch bound: more cores or a bigger GPU do not help.
# 2 cores + 8 GiB is enough next to a T4; CPU-only runs get 4 cores because the model fits then run on CPU.
CPU = 4 if GPU.lower() == "none" else 2

app = modal.App("dynamics-or-reward")
vol = modal.Volume.from_name("dor-runs", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy", "torch", "mujoco==3.3.0", "dm_control==1.0.28", "matplotlib", "pytest")
    .add_local_dir(
        os.path.dirname(os.path.abspath(__file__)),
        REPO,
        ignore=[".venv", ".git", "runs", "results", "__pycache__", ".pytest_cache", "*.tar.gz", "*.tgz", "runs_new", "results_dec*", "ot_*", "report"],
    )
)


def sh(cmd, commit_every=None):
    """Run a command in the repo, streaming output; raise on failure.
    With commit_every (seconds), commit the volume periodically while the command runs."""
    print("+", " ".join(cmd), flush=True)
    env = {**os.environ, "PYTHONWARNINGS": "ignore"}
    if not commit_every:
        subprocess.run(cmd, cwd=REPO, check=True, env=env)
        return
    p = subprocess.Popen(cmd, cwd=REPO, env=env)
    while True:
        try:
            rc = p.wait(timeout=commit_every)
            break
        except subprocess.TimeoutExpired:
            vol.commit()
            print("[volume committed]", flush=True)
    if rc:
        raise subprocess.CalledProcessError(rc, cmd)


def evaluate_run(run_dir, n_starts, horizon):
    """Four-cell eval of every checkpoint in run_dir, then the oracle sanity (every line must show A=B=C=D)."""
    ev = [sys.executable, "scripts/eval.py", run_dir, "--n_starts", str(n_starts), "--horizon", str(horizon)]
    sh(ev)
    sh(ev + ["--oracle"])


@app.function(image=image, cpu=2, timeout=1800)
def check():
    """Same checks as locally: all tests, which include the oracle sanity (A=B=C=D)."""
    sh([sys.executable, "-m", "pytest", "-q", "-W", "ignore"])
    return "tests passed"


@app.function(image=image, gpu=None if GPU.lower() == "none" else GPU, cpu=CPU, memory=8192, timeout=24 * 3600, volumes={VOL_PATH: vol})
def run_job(task: str, seed: int, epochs: int, extra: str = "", n_starts: int = 50, horizon: int = 1000, run_suffix: str = ""):
    """Train one (task, seed), then evaluate every checkpoint (+ oracle sanity) into the volume.
    run_suffix (letters only, e.g. "sh") -> runs/<task tag><suffix>_s<seed>, so variants never overwrite the base runs."""
    run_dir = f"{VOL_PATH}/runs/{TAG[task]}{run_suffix}_s{seed}"
    train = [sys.executable, "scripts/train.py", "--task", task, "--seed", str(seed), "--epochs", str(epochs),
             "--out_dir", run_dir, "--ckpt_every", str(max(5, epochs // 25))]
    sh(train + extra.split(), commit_every=COMMIT_EVERY_S)  # `extra` comes last, so it can override --ckpt_every etc.
    vol.commit()  # training result is safe even if eval fails
    evaluate_run(run_dir, n_starts, horizon)
    vol.commit()
    return f"{TAG[task]}{run_suffix}_s{seed}: done"


@app.function(image=image, cpu=2, timeout=600, volumes={VOL_PATH: vol})
def list_runs():
    vol.reload()
    return sorted(os.path.basename(p) for p in glob.glob(f"{VOL_PATH}/runs/*") if os.path.isdir(p))


@app.function(image=image, cpu=4, timeout=6 * 3600, volumes={VOL_PATH: vol})
def eval_run(name: str, n_starts: int = 50, horizon: int = 1000):
    """Evaluate every checkpoint already on the volume for one run (use after a timeout or crash)."""
    vol.reload()
    evaluate_run(f"{VOL_PATH}/runs/{name}", n_starts, horizon)
    vol.commit()
    return f"{name}: evaluated"


@app.function(image=image, gpu=None if GPU.lower() == "none" else GPU, cpu=CPU, memory=8192, timeout=6 * 3600, volumes={VOL_PATH: vol})
def overtrain_job(run: str, epoch: int, k: int, updates: int = 100000, extra: str = "", tag: str = ""):
    """Freeze the models of runs/<run>/ckpt_<epoch>, keep training the policy inside them, evaluate the 4 cells along the way."""
    vol.reload()
    suffix = tag or (extra.replace("--", "").replace(" ", "") if extra else "")
    out = f"{VOL_PATH}/overtrain/{run}_e{epoch}_k{k}" + ("_" + suffix if suffix else "")
    cmd = [sys.executable, "scripts/overtrain.py", f"{VOL_PATH}/runs/{run}", "--epoch", str(epoch), "--k", str(k),
           "--updates", str(updates), "--out_dir", out]
    sh(cmd + extra.split(), commit_every=COMMIT_EVERY_S)
    vol.commit()
    return f"{out}: done"


@app.function(image=image, cpu=2, timeout=3 * 3600, volumes={VOL_PATH: vol})
def horizon_job(run: str, epochs: str = "20,50,100", extra: str = ""):
    """Per-step cells of normally trained checkpoints -> runs/<run>/horizon/*.json (no training)."""
    vol.reload()
    sh([sys.executable, "scripts/horizon_eval.py", f"{VOL_PATH}/runs/{run}", "--epochs", epochs] + extra.split())
    vol.commit()
    return f"{run}: horizon eval done"


@app.function(image=image, cpu=2, timeout=10 * 3600, volumes={VOL_PATH: vol})
def fixed_job(run: str):
    """Fixed-start control for every hz_* frozen test of one run -> fixed_starts/<run>.csv (no training)."""
    vol.reload()
    sh([sys.executable, "scripts/fixed_starts.py", "--runs", f"{VOL_PATH}/runs", "--policies", f"{VOL_PATH}/overtrain",
        "--only", run, "--out", f"{VOL_PATH}/fixed_starts/{run}.csv"])
    vol.commit()
    return f"{run}: fixed starts done"


@app.function(image=image, cpu=2, timeout=3 * 3600, volumes={VOL_PATH: vol})
def value_job(run: str):
    """Critic's value against the return the policy really earns, every 5th epoch from 20 -> value_check/<run>.csv (no training)."""
    vol.reload()
    sh([sys.executable, "scripts/value_check.py", f"{VOL_PATH}/runs/{run}", "--out", f"{VOL_PATH}/value_check/{run}.csv"])
    vol.commit()
    return f"{run}: value check done"


@app.function(image=image, cpu=2, timeout=1800, volumes={VOL_PATH: vol})
def attribute():
    vol.reload()
    os.makedirs(f"{VOL_PATH}/results", exist_ok=True)
    sh([sys.executable, "scripts/attribute.py", f"{VOL_PATH}/runs/*/eval/ckpt_*.json", "--out", f"{VOL_PATH}/results"])
    vol.commit()


@app.local_entrypoint()
def main(mode: str = "full", epochs: int = 100, sparse_epochs: int = 200, seeds: int = 3, seed_start: int = 0, tasks: str = "dense,sparse",
         extra: str = "", n_starts: int = 50, horizon: int = 1000, wait: bool = True,
         ot_runs: str = "dense_s0", ot_epochs: str = "10,20", ot_ks: str = "5,25,100", ot_updates: int = 100000, ot_tag: str = "",
         run_suffix: str = ""):
    by_tag = {v: k for k, v in TAG.items()}
    if mode == "check":
        print(check.remote())
        return
    if mode == "attribute":
        attribute.remote()
        return
    if mode == "eval":
        names = list_runs.remote()
        print("runs on volume:", names)
        for r in eval_run.starmap([(n, n_starts, horizon) for n in names]):
            print(r)
        attribute.remote()
        return
    if mode == "horizon":
        calls = [horizon_job.spawn(r, ot_epochs, extra) for r in ot_runs.split(",")]
        print("submitted:", [c.object_id for c in calls])
        return
    if mode == "fixed":
        print("submitted:", [fixed_job.spawn(r).object_id for r in ot_runs.split(",")])
        return
    if mode == "value":
        print("submitted:", [value_job.spawn(r).object_id for r in ot_runs.split(",")])
        return
    if mode == "overtrain":
        jobs = [(r, int(e), int(k), ot_updates, extra, ot_tag) for r in ot_runs.split(",") for e in ot_epochs.split(",") for k in ot_ks.split(",")]
        print(f"launching {len(jobs)} overtrain job(s):", [j[:3] for j in jobs])
        if not wait:
            print("submitted:", [c.object_id for c in [overtrain_job.spawn(*j) for j in jobs]])
            return
        for r in overtrain_job.starmap(jobs):
            print(r)
        return
    if mode == "smoke":
        jobs = [(TASKS[0], 0, 3, "--ckpt_every 1 " + extra, 20, 100)]
    elif mode == "full":
        bad = [t for t in tasks.split(",") if t not in by_tag]
        if bad:
            raise SystemExit(f"--tasks entries must be from {sorted(by_tag)}, got {bad}")
        if run_suffix and not run_suffix.isalpha():
            raise SystemExit("--run-suffix must be letters only (it becomes part of the run name)")
        jobs = [(by_tag[t], s, sparse_epochs if t == "sparse" else epochs, extra, n_starts, horizon, run_suffix)
                for t in tasks.split(",") for s in range(seed_start, seed_start + seeds)]
    else:
        raise SystemExit("--mode must be check | smoke | full | eval | attribute | overtrain | horizon | fixed | value")
    print(f"launching {len(jobs)} job(s):", [(TAG[j[0]], j[1], j[2]) for j in jobs])
    if not wait:
        # Fire and forget: submit the jobs and return. Together with `modal run --detach` the jobs keep running
        # on Modal after this process exits, so you can close the laptop. Jobs evaluate themselves when training
        # ends; build the plots later with `--mode attribute`.
        calls = [run_job.spawn(*j) for j in jobs]
        print("submitted:", [(TAG[j[0]] + run_suffix, j[1], c.object_id) for j, c in zip(jobs, calls)])
        print("Safe to close your laptop. Later: modal run modal_run.py --mode attribute")
        return
    for r in run_job.starmap(jobs):
        print(r)
    attribute.remote()
    print("results in volume 'dor-runs':  modal volume get dor-runs results ./results")

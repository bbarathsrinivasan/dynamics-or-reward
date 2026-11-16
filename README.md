# Dynamics or Reward — Track 1: state-based MBPO on DMC cartpole

Question: when a policy exploits a learned world model, is the exploitable gap coming from the
**dynamics** model or the **reward** model? Track 1 answers it cleanly with full physics state,
where both the true dynamics and the true reward can be queried exactly.

## Setup

```bash
bash setup.sh                 # venv + deps (see note on dm_control / labmaze inside)
source .venv/bin/activate
pytest -q                     # env tests, attribution math, oracle sanity, tiny end-to-end run
```

CPU works (slow for full runs); a CUDA GPU is picked up automatically (`--device auto`).

## Layout

| Path | What |
|---|---|
| `dor/env.py` | `StateEnv`: DMC cartpole, full-state `set_state`/`get_state`, exact `true_step(s,a)` and `reward(s',a)` |
| `dor/models.py` | Probabilistic ensembles: dynamics (predicts Δstate) and a **separate** reward ensemble on `(s,a,s')` |
| `dor/sac.py`, `dor/mbpo.py` | SAC + MBPO loop (branched rollouts, model/real mix, checkpoints) |
| `dor/evaluate.py` | Four-cell eval of a frozen checkpoint |
| `dor/attribution.py` | The shares: the only math the tracks share |
| `scripts/train.py`, `eval.py`, `attribute.py` | CLIs |
| `scripts/run_experiments.sh` | dense + sparse × 3 seeds → eval → plots |
| `tests/` | env determinism/reward consistency, attribution identities, oracle sanity, smoke test |

## Running on Modal

```bash
pip install modal && modal setup                       # once
modal run modal_run.py --mode check                    # pytest + oracle sanity inside the Modal image
modal run modal_run.py --mode smoke                    # 3-epoch dense run, trained + evaluated end to end
modal run --detach modal_run.py --mode full            # dense (100 ep) + sparse (200 ep) x 3 seeds, in parallel
modal run modal_run.py --mode full --tasks dense --seeds 1   # subset
modal run modal_run.py --mode eval                     # (re)evaluate every run already on the volume, then attribute
modal volume get dor-runs results ./results
modal volume get dor-runs runs ./runs
```

One container per (task, seed). Each trains, then evaluates every checkpoint at `--horizon 1000` (`--n_starts 50`) and runs the
`--oracle` sanity. Results live on the `dor-runs` volume, which training jobs commit every 10 minutes, so you can watch
`runs/<run>/metrics.csv` and checkpoints while a job is still running, and `--mode eval` recovers a job that timed out.
GPU defaults to T4 (`DOR_GPU=L4|A10G|none`). Override training args with
`--epochs N --sparse_epochs M --extra "--utd 5 --model_max_epochs 5"`. Training has no resume.
Sparse gets more epochs by default because sparse swingup sits at ~0 return for a long time before it takes off
(DreamerV3 took ~275k steps); 200 epochs is a guess. Physics is pinned (mujoco 3.3.0, dm_control 1.0.28) to match the DreamerV3 track.

## Workflow (maps to the plan)

1. **Env + tests** — `pytest tests/test_env.py`. Replaying `(s,a)` from a saved state reproduces `(s',r)` exactly; the true-reward function matches the env's reward at every step; the wrapper tracks dm_control's own `env.step`.
2. **Plain MBPO on dense cartpole, until it learns** —
   `python scripts/train.py --task cartpole-swingup --seed 0 --out_dir runs/dense_s0`
   Watch `runs/dense_s0/metrics.csv` (`eval_return` is the deterministic policy on the real env). Do not move on until this climbs. If it struggles, check reward scale first.
3. **Checkpoints** — every `--ckpt_every` epochs: `ckpt_XXXX.pt` (policy, critics, both ensembles) and `buffer_XXXX.npz` (real replay).
4. **Eval** — `python scripts/eval.py runs/dense_s0` → `runs/dense_s0/eval/ckpt_XXXX.json`.
5. **Attribution + plots** — `python scripts/attribute.py 'runs/*/eval/ckpt_*.json' --out results`.
6. **Sparse + 3 seeds** — `bash scripts/run_experiments.sh`.

**Sanity check before trusting any number:** `python scripts/eval.py runs/dense_s0 --oracle`.
This wraps the true simulator as the "learned" dynamics and reward; A, B, C, D must then be equal. (Also enforced in `tests/test_sanity_and_smoke.py`.)

## The four cells

| Cell | Next states from | Reward from | Policy sees |
|---|---|---|---|
| A | real sim | true function | real states |
| B | real sim | reward ensemble on `(s,a,s')` | real states |
| C | dynamics ensemble (random elite per step, sampled) | true function on the imagined state | imagined states |
| D | dynamics ensemble | reward ensemble | imagined states |

- Dynamics share = ½[(C−A) + (D−B)] · Reward share = ½[(B−A) + (D−C)] · they sum to D−A · interaction = D−B−C+A.
- Cells are paired by start state, and policy noise is shared across the real and imagined trajectories, so shares are computed per start state and then averaged (s.e.m. over start states). A/B share one real trajectory; C/D share one imagined trajectory.
- Return = sum of rewards over `--horizon` steps (default 200; `--gamma` to discount). Start states come from the env's reset distribution by default (`--start_source buffer` branches from the checkpoint's replay buffer, as MBPO does). Keep `--seed` fixed across checkpoints so they are comparable.

## Shared interface for the DreamerV3 track

Each track writes one JSON per (run, checkpoint) and `scripts/attribute.py` does the rest:

```json
{"track": "state", "task": "cartpole-swingup", "seed": 0, "epoch": 50, "env_steps": 50000,
 "horizon": 200, "gamma": 1.0, "n_starts": 100,
 "cells": {"A": [N floats], "B": [...], "C": [...], "D": [...]}}
```

## Design notes / things worth knowing

- **Exact oracle.** MuJoCo's solver warm start is not in `physics.get_state()`; we zero it before every step so a transition is a pure function of `(s, a)`. This is what makes cells A–C exact and the replay test bit-for-bit.
- **Reward timing.** DMC scores the *next* state and the applied control, so the reward model's input is `(s,a,s')`, and `StateEnv.reward(s',a)` sets the sim to `s'`, sets the control, then calls the task's reward.
- **Action repeat is 1.** With action repeat the reward would depend on intermediate states, not just `(s,a,s')`, and the oracle would no longer be a clean function.
- **No terminals.** Cartpole has none; the 1000-step limit is treated as truncation (always bootstrap).
- **Reward model prediction** uses the mean of a random elite (rewards are deterministic, so the learned variance is noise); dynamics are *sampled*, as in MBPO.
- Imagined states that go non-finite or exceed |1e3| are dropped from model rollouts during training, and clipped before the true-reward call in cell C.
- Compute defaults (`epochs=100`, `utd=10`, `rollout_batch=10000`) are unmeasured guesses. On CPU, lower `--epochs`/`--utd`. Hyperparameters follow MBPO conventions but are not tuned.
- Not implemented here: resuming training from a checkpoint, and Track 2 (DreamerV3 + latent probe).

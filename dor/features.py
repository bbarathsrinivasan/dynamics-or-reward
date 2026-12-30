"""State featurization shared by the policy and the learned models, per task.

The model state is the full MuJoCo state (qpos, qvel). Features = [non-angle qpos (minus dropped
coordinates), sin/cos of each angle coordinate, qvel]:
  - hinge angles that can wrap (pole, torso pitch, acrobot joints) are given as sin/cos
  - the forward-translation coordinate of locomotion tasks (rootx) is dropped from the inputs (translation invariance); it is
    still part of the state and the predicted delta.
For cartpole this is [x, sin(theta), cos(theta), xdot, thetadot], identical to the original featurization, so old checkpoints load.

Dimensions depend on the task and are module globals: call set_task(task) once the task is known (StateEnv and build() do).
"""
import numpy as np
import torch

# nq, nv, act_dim, angle coordinates (qpos indices), dropped qpos indices
TASK_SPECS = {
    "cartpole-swingup": dict(nq=2, nv=2, na=1, angles=(1,), drop=()),
    "cartpole-swingup_sparse": dict(nq=2, nv=2, na=1, angles=(1,), drop=()),
    "acrobot-swingup": dict(nq=2, nv=2, na=1, angles=(0, 1), drop=()),
    "cheetah-run": dict(nq=9, nv=9, na=6, angles=(2,), drop=(0,)),
    "walker-walk": dict(nq=9, nv=9, na=6, angles=(2,), drop=(1,)),
    "walker-run": dict(nq=9, nv=9, na=6, angles=(2,), drop=(1,)),
    "hopper-stand": dict(nq=7, nv=7, na=4, angles=(2,), drop=(0,)),
    "hopper-hop": dict(nq=7, nv=7, na=4, angles=(2,), drop=(0,)),
}

STATE_DIM, ACT_DIM, FEAT_DIM = 4, 1, 5
_spec = TASK_SPECS["cartpole-swingup"]


def set_task(task):
    global STATE_DIM, ACT_DIM, FEAT_DIM, _spec
    _spec = TASK_SPECS[task]
    nq, nv = _spec["nq"], _spec["nv"]
    STATE_DIM, ACT_DIM = nq + nv, _spec["na"]
    n_plain = nq - len(_spec["drop"]) - len(_spec["angles"])
    FEAT_DIM = n_plain + 2 * len(_spec["angles"]) + nv


def featurize(s):
    """(..., STATE_DIM) -> (..., FEAT_DIM). Accepts numpy arrays or torch tensors."""
    nq = _spec["nq"]
    plain = [i for i in range(nq) if i not in _spec["drop"] and i not in _spec["angles"]]
    is_t = isinstance(s, torch.Tensor)
    if not is_t:
        s = np.asarray(s)
    sin, cos, cat = (torch.sin, torch.cos, lambda xs: torch.cat(xs, -1)) if is_t else (np.sin, np.cos, lambda xs: np.concatenate(xs, -1))
    parts = [s[..., plain]]
    if _spec["angles"]:
        ang = s[..., list(_spec["angles"])]
        parts += [sin(ang), cos(ang)]
    parts.append(s[..., nq:])
    return cat(parts)

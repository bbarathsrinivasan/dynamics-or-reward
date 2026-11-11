"""State featurization shared by the policy and the learned models.

The model state is the full MuJoCo state (qpos, qvel). For cartpole that is
[cart position, pole angle, cart velocity, pole angular velocity].
The pole angle is an unwrapped hinge angle, so the networks see sin/cos of it.
"""
import numpy as np
import torch

STATE_DIM = 4
ACT_DIM = 1
FEAT_DIM = 5  # [x, sin(theta), cos(theta), xdot, thetadot]


def featurize(s):
    """(..., 4) state -> (..., 5) features. Accepts numpy arrays or torch tensors."""
    if isinstance(s, torch.Tensor):
        x, th, xd, thd = s.unbind(-1)
        return torch.stack([x, torch.sin(th), torch.cos(th), xd, thd], dim=-1)
    s = np.asarray(s)
    x, th, xd, thd = s[..., 0], s[..., 1], s[..., 2], s[..., 3]
    return np.stack([x, np.sin(th), np.cos(th), xd, thd], axis=-1)

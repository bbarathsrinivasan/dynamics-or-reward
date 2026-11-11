"""Adapters with one interface for both learned models and the true simulator.

dyn.sample(S, A, gen) -> next states     (numpy in, numpy out)
rew.predict(S, A, S2) -> rewards         (numpy in, numpy out)

Wrapping the true simulator as the "learned" models is the sanity check:
cells A, B, C, D must then all agree.
"""
import numpy as np
import torch


class OracleDynamics:
    def __init__(self, env):
        self.env = env

    def sample(self, S, A, gen=None):
        S2, _ = self.env.sim_step_batch(S, A)
        return S2


class OracleReward:
    def __init__(self, env):
        self.env = env

    def predict(self, S, A, S2):
        return self.env.reward_batch(S2, A)


class LearnedDynamics:
    def __init__(self, model, device):
        self.model, self.device = model, device

    def sample(self, S, A, gen=None):
        S_t = torch.as_tensor(S, dtype=torch.float32, device=self.device)
        A_t = torch.as_tensor(A, dtype=torch.float32, device=self.device)
        return self.model.sample(S_t, A_t, gen).cpu().numpy().astype(np.float64)


class LearnedReward:
    def __init__(self, model, device):
        self.model, self.device = model, device

    def predict(self, S, A, S2, gen=None):
        t = lambda x: torch.as_tensor(x, dtype=torch.float32, device=self.device)
        return self.model.predict(t(S), t(A), t(S2), gen).cpu().numpy().astype(np.float64)

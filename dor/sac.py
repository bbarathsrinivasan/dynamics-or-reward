"""Compact SAC (twin critics, automatic temperature) acting on featurized states."""
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dor import features as FT
from dor.features import featurize


def mlp(i, o, hidden=256, layers=2):
    mods, d = [], i
    for _ in range(layers):
        mods += [nn.Linear(d, hidden), nn.ReLU()]
        d = hidden
    mods.append(nn.Linear(d, o))
    return nn.Sequential(*mods)


class Actor(nn.Module):
    def __init__(self, hidden=256):
        super().__init__()
        self.net = mlp(FT.FEAT_DIM, 2 * FT.ACT_DIM, hidden)

    def forward(self, feat, eps=None, deterministic=False):
        mu, log_std = self.net(feat).chunk(2, dim=-1)
        log_std = log_std.clamp(-5.0, 2.0)
        std = log_std.exp()
        if deterministic:
            return torch.tanh(mu), None
        if eps is None:
            eps = torch.randn_like(mu)
        u = mu + std * eps
        a = torch.tanh(u)
        logp = (-0.5 * eps**2 - log_std - 0.5 * np.log(2 * np.pi)).sum(-1) - (2 * (np.log(2) - u - F.softplus(-2 * u))).sum(-1)
        return a, logp

    @torch.no_grad()
    def act(self, S, eps=None, deterministic=False):
        """numpy states [B,4] -> numpy actions [B,1]; `eps` lets callers share policy noise across rollouts."""
        dev = next(self.parameters()).device
        feat = featurize(torch.as_tensor(np.asarray(S), dtype=torch.float32, device=dev))
        e = None if eps is None else torch.as_tensor(eps, dtype=torch.float32, device=dev)
        a, _ = self(feat, e, deterministic)
        return a.cpu().numpy().astype(np.float64)


class SAC(nn.Module):
    def __init__(self, cfg, device):
        super().__init__()
        FT.set_task(cfg.task)
        self.actor = Actor(cfg.sac_hidden)
        self.q1, self.q2 = mlp(FT.FEAT_DIM + FT.ACT_DIM, 1, cfg.sac_hidden), mlp(FT.FEAT_DIM + FT.ACT_DIM, 1, cfg.sac_hidden)
        self.q1_t, self.q2_t = copy.deepcopy(self.q1), copy.deepcopy(self.q2)
        self.log_alpha = nn.Parameter(torch.tensor(0.0))
        self.to(device)
        self.gamma, self.tau, self.target_entropy = cfg.gamma, cfg.tau, -float(FT.ACT_DIM)
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=cfg.sac_lr)
        self.opt_q = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=cfg.sac_lr)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=cfg.sac_lr)

    def update(self, feat, a, r, feat2):
        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():  # no terminal states in cartpole; time-limit is truncation, so always bootstrap
            a2, logp2 = self.actor(feat2)
            x2 = torch.cat([feat2, a2], -1)
            target = r + self.gamma * (torch.min(self.q1_t(x2), self.q2_t(x2)).squeeze(-1) - alpha * logp2)
        x = torch.cat([feat, a], -1)
        q_loss = F.mse_loss(self.q1(x).squeeze(-1), target) + F.mse_loss(self.q2(x).squeeze(-1), target)
        self.opt_q.zero_grad()
        q_loss.backward()
        self.opt_q.step()

        a_new, logp = self.actor(feat)
        xn = torch.cat([feat, a_new], -1)
        pi_loss = (alpha * logp - torch.min(self.q1(xn), self.q2(xn)).squeeze(-1)).mean()
        self.opt_a.zero_grad()
        pi_loss.backward()
        self.opt_a.step()

        alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.opt_alpha.zero_grad()
        alpha_loss.backward()
        self.opt_alpha.step()

        with torch.no_grad():
            for net, tgt in ((self.q1, self.q1_t), (self.q2, self.q2_t)):
                for p, pt in zip(net.parameters(), tgt.parameters()):
                    pt.mul_(1 - self.tau).add_(self.tau * p)
        # Detached tensors, not floats: .item() forces a GPU sync on every one of the ~10 updates per env step.
        return {"q_loss": q_loss.detach(), "pi_loss": pi_loss.detach(), "alpha": alpha}

"""Probabilistic ensembles: one for dynamics, a separate one for reward.

Dynamics: input (featurize(s), a)            -> target s' - s   (Gaussian, per-dim variance)
Reward:   input (featurize(s), a, featurize(s')) -> target r    (Gaussian; mean used at rollout time)

The two ensembles share nothing. Inputs and targets are normalized with
statistics from the training split. After each fit the `n_elites` members with
the lowest held-out error are kept; rollouts pick a random elite per sample.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from dor import features as FT
from dor.features import featurize


class EnsembleLinear(nn.Module):
    def __init__(self, n_members, in_dim, out_dim):
        super().__init__()
        std = 1.0 / (2.0 * math.sqrt(in_dim))
        w = torch.empty(n_members, in_dim, out_dim)
        nn.init.trunc_normal_(w, std=std, a=-2 * std, b=2 * std)
        self.weight = nn.Parameter(w)
        self.bias = nn.Parameter(torch.zeros(n_members, 1, out_dim))

    def forward(self, x):  # x: [E, B, in]
        return torch.baddbmm(self.bias, x, self.weight)


class SharedLinear(nn.Module):
    """One weight matrix used by every ensemble member (same init scale as EnsembleLinear)."""

    def __init__(self, n_members, in_dim, out_dim):
        super().__init__()
        self.n_members = n_members
        std = 1.0 / (2.0 * math.sqrt(in_dim))
        w = torch.empty(1, in_dim, out_dim)
        nn.init.trunc_normal_(w, std=std, a=-2 * std, b=2 * std)
        self.weight = nn.Parameter(w)
        self.bias = nn.Parameter(torch.zeros(1, 1, out_dim))

    def forward(self, x):  # x: [E, B, in]
        E = x.shape[0]
        return torch.baddbmm(self.bias.expand(E, -1, -1), x, self.weight.expand(E, -1, -1))


class ProbEnsemble(nn.Module):
    """shared_layers = number of leading hidden layers whose weights are tied across members (0 = fully independent
    members, the standard MBPO ensemble; n_layers - 1 = one shared trunk with per-member output heads, like an
    ensemble of prediction heads on a shared representation)."""

    def __init__(self, in_dim, out_dim, n_members=7, n_elites=5, hidden=200, n_layers=4, lr=1e-3, weight_decay=1e-4, shared_layers=0):
        super().__init__()
        self.in_dim, self.out_dim = in_dim, out_dim
        self.n_members, self.n_elites = n_members, n_elites
        self.shared_layers = int(shared_layers)
        dims = [in_dim] + [hidden] * (n_layers - 1)
        self.hidden_layers = nn.ModuleList([(SharedLinear if i < self.shared_layers else EnsembleLinear)(n_members, dims[i], dims[i + 1])
                                            for i in range(len(dims) - 1)])
        self.out_layer = EnsembleLinear(n_members, hidden, 2 * out_dim)
        self.max_logvar = nn.Parameter(torch.full((1, out_dim), 0.5))
        self.min_logvar = nn.Parameter(torch.full((1, out_dim), -10.0))
        for name, shape in [("in_mu", in_dim), ("in_std", in_dim), ("out_mu", out_dim), ("out_std", out_dim)]:
            self.register_buffer(name, torch.zeros(1, shape) if "mu" in name else torch.ones(1, shape))
        self.register_buffer("elites", torch.arange(n_elites))
        self.lr, self.weight_decay = lr, weight_decay
        self.opt = None

    def _forward_norm(self, xn):  # xn: [E, B, in] normalized -> mean, logvar in normalized target space
        h = xn
        for layer in self.hidden_layers:
            h = F.silu(layer(h))
        mean, lv = self.out_layer(h).chunk(2, dim=-1)
        lv = self.max_logvar - F.softplus(self.max_logvar - lv)
        lv = self.min_logvar + F.softplus(lv - self.min_logvar)
        return mean, lv

    @torch.no_grad()
    def predict_all(self, x):
        """x: [B, in] raw -> mean, logvar in raw target units, each [E, B, out]."""
        xn = ((x - self.in_mu) / self.in_std).unsqueeze(0).expand(self.n_members, -1, -1)
        mean, lv = self._forward_norm(xn)
        return mean * self.out_std + self.out_mu, lv + 2.0 * torch.log(self.out_std)

    @torch.no_grad()
    def pick_elites(self, batch, gen=None):
        dev = self.elites.device
        j = torch.randint(self.n_elites, (batch,), device=dev, generator=gen)
        return self.elites[j]

    def fit(self, X, Y, holdout_ratio=0.1, batch_size=256, max_epochs=20, patience=5, gen=None):
        """Bootstrapped training with held-out early stopping. X: [N, in], Y: [N, out] tensors on the model device."""
        dev = X.device
        n = len(X)
        perm = torch.randperm(n, device=dev)
        n_val = max(1, int(n * holdout_ratio))
        va, tr = perm[:n_val], perm[n_val:]
        Xtr, Ytr, Xva, Yva = X[tr], Y[tr], X[va], Y[va]
        self.in_mu.copy_(Xtr.mean(0, keepdim=True))
        self.in_std.copy_(Xtr.std(0, keepdim=True).clamp_min(1e-6))
        self.out_mu.copy_(Ytr.mean(0, keepdim=True))
        self.out_std.copy_(Ytr.std(0, keepdim=True).clamp_min(1e-6))
        Xtr_n, Xva_n = (Xtr - self.in_mu) / self.in_std, (Xva - self.in_mu) / self.in_std
        Ytr_n, Yva_n = (Ytr - self.out_mu) / self.out_std, (Yva - self.out_mu) / self.out_std
        if self.opt is None:
            self.opt = torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        layers = list(self.hidden_layers) + [self.out_layer]
        snap = [(l.weight.detach().clone(), l.bias.detach().clone()) for l in layers]
        best = torch.full((self.n_members,), float("inf"), device=dev)
        stall, n_tr = 0, len(Xtr)
        for _ in range(max_epochs):
            order = torch.argsort(torch.rand(self.n_members, n_tr, device=dev, generator=gen), dim=1)
            for i in range(0, n_tr, batch_size):
                idx = order[:, i : i + batch_size]
                mean, lv = self._forward_norm(Xtr_n[idx])
                nll = (((mean - Ytr_n[idx]) ** 2) * torch.exp(-lv) + lv).mean(dim=(1, 2)).sum()
                reg = 0.01 * (self.max_logvar.sum() - self.min_logvar.sum())
                self.opt.zero_grad()
                (nll + reg).backward()
                self.opt.step()
            with torch.no_grad():
                mean, _ = self._forward_norm(Xva_n.unsqueeze(0).expand(self.n_members, -1, -1))
                val = ((mean - Yva_n) ** 2).mean(dim=(1, 2))
                if self.shared_layers:  # tied layers cannot be snapshotted per member: early-stop on the ensemble mean
                    improved = ((best.mean() - val.mean()) / best.mean().clamp_min(1e-12) > 0.01) | torch.isinf(best).any()
                    improved = improved.expand(self.n_members).clone()
                    if improved.all():
                        for l, (w, b) in zip(layers, snap):
                            w.copy_(l.weight.data)
                            b.copy_(l.bias.data)
                else:
                    improved = (best - val) / best.clamp_min(1e-12) > 0.01
                    improved |= torch.isinf(best)
                    for l, (w, b) in zip(layers, snap):
                        w[improved] = l.weight.data[improved]
                        b[improved] = l.bias.data[improved]
                best = torch.where(improved, val, best)
            stall = 0 if improved.any() else stall + 1
            if stall >= patience:
                break
        with torch.no_grad():
            for l, (w, b) in zip(layers, snap):
                l.weight.data.copy_(w)
                l.bias.data.copy_(b)
            self.elites.copy_(torch.argsort(best)[: self.n_elites])
            mean, _ = self.predict_all(Xva)
            raw_mse = ((mean - Yva) ** 2).mean(dim=(1, 2))
            corr = self.error_correlation(Xva, Yva)
        return {
            "val_mse_norm": best[self.elites].mean().item(),
            "val_mse_raw": raw_mse[self.elites].mean().item(),
            "n_train": n_tr,
            "elite_error_corr": corr,
        }

    @torch.no_grad()
    def error_correlation(self, X, Y):
        """Mean pairwise Pearson correlation between elites' prediction errors on (X, Y), in normalized target units,
        computed per output dimension over samples and averaged. 1 = all members make the same mistakes."""
        mean, _ = self.predict_all(X)
        err = ((mean - Y) / self.out_std)[self.elites]  # [K, N, D]
        err = err - err.mean(1, keepdim=True)
        err = err / err.std(1, keepdim=True).clamp_min(1e-8)
        K = err.shape[0]
        c = torch.einsum("ind,jnd->ijd", err, err) / (err.shape[1] - 1)  # [K, K, D]
        off = ~torch.eye(K, dtype=torch.bool, device=err.device)
        return float(c[off].mean())


class DynamicsModel:
    """Predicts the state change; s' = s + delta, delta ~ N(mean, var) of a random elite."""

    def __init__(self, cfg, device):
        self.device = device
        self.net = ProbEnsemble(FT.FEAT_DIM + FT.ACT_DIM, FT.STATE_DIM, cfg.n_members, cfg.n_elites, cfg.model_hidden, cfg.model_layers, cfg.model_lr,
                                shared_layers=getattr(cfg, "model_shared_layers", 0)).to(device)

    @staticmethod
    def inputs(S, A):
        return torch.cat([featurize(S), A], dim=-1)

    def fit(self, S, A, S2, **kw):
        return self.net.fit(self.inputs(S, A), S2 - S, **kw)

    @torch.no_grad()
    def sample(self, S, A, gen=None):
        mean, lv = self.net.predict_all(self.inputs(S, A))
        e = self.net.pick_elites(len(S), gen)
        ar = torch.arange(len(S), device=S.device)
        m, v = mean[e, ar], lv[e, ar]
        noise = torch.randn(m.shape, device=S.device, generator=gen)
        return S + m + torch.exp(0.5 * v) * noise


class RewardModel:
    """Separate reward ensemble on (s, a, s'). Returns the mean of a random elite."""

    def __init__(self, cfg, device):
        self.device = device
        self.net = ProbEnsemble(2 * FT.FEAT_DIM + FT.ACT_DIM, 1, cfg.n_members, cfg.n_elites, getattr(cfg, "rew_hidden", 0) or cfg.model_hidden,
                                cfg.model_layers, cfg.model_lr).to(device)

    @staticmethod
    def inputs(S, A, S2):
        return torch.cat([featurize(S), A, featurize(S2)], dim=-1)

    def fit(self, S, A, S2, R, **kw):
        return self.net.fit(self.inputs(S, A, S2), R.unsqueeze(-1), **kw)

    @torch.no_grad()
    def predict(self, S, A, S2, gen=None):
        mean, _ = self.net.predict_all(self.inputs(S, A, S2))
        e = self.net.pick_elites(len(S), gen)
        return mean[e, torch.arange(len(S), device=S.device)].squeeze(-1)

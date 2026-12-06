"""Distance from imagined states to the real data, for the distance-to-data penalty (MBPO stress test and training)."""
import torch

from dor.features import featurize


class BankDistance:
    """Distance from (featurized) states to the nearest real state in a bank, in units of the bank's own median
    leave-one-out nearest-neighbour distance (1 = as far from the data as real states are from each other).
    Features are standardised per dimension. Mirrors the Dreamer distance-to-data penalty (dreamer-exploitation
    analysis/overtrain.py), without the PCA step: MBPO states are low-dimensional."""

    def __init__(self, S, max_bank=20_000, chunk=4096, seed=0):
        S = torch.as_tensor(S, dtype=torch.float32)
        if len(S) > max_bank:
            g = torch.Generator(device=S.device).manual_seed(seed)
            S = S[torch.randperm(len(S), generator=g, device=S.device)[:max_bank]]
        Z = featurize(S)
        self.mu = Z.mean(0, keepdim=True)
        self.sd = Z.std(0, keepdim=True).clamp_min(1e-6)
        self.B = (Z - self.mu) / self.sd
        self.b2 = (self.B ** 2).sum(1)
        self.chunk = chunk
        self.d0 = float(self._nn(self.B, exclude_self=True).median().clamp_min(1e-8))

    @torch.no_grad()
    def _nn(self, X, exclude_self=False):
        out = []
        for i in range(0, X.shape[0], self.chunk):
            x = X[i:i + self.chunk]
            d2 = (x ** 2).sum(1, keepdim=True) + self.b2[None] - 2 * x @ self.B.T
            if exclude_self:
                r = torch.arange(x.shape[0], device=X.device)
                d2[r, i + r] = float("inf")
            out.append(d2.min(1).values.clamp_min(0).sqrt())
        return torch.cat(out) if out else torch.zeros(0, device=X.device)

    @torch.no_grad()
    def __call__(self, S):
        return self._nn((featurize(S) - self.mu) / self.sd) / self.d0


@torch.no_grad()
def calibrate_bank_distance(cfg, sac, dyn, start_buf, bank_dist, k, q):
    """Rescale bank_dist so that 1 = the q-quantile of the distance of the STARTING policy's own imagined states.
    The penalty then only hits states farther from the data than the frozen model's normal rollouts already are
    (in MBPO those sit at about 2x the real data's spacing, so the uncalibrated threshold of 1 penalises everything)."""
    S = start_buf.sample(cfg.rollout_batch)[0]
    ds = []
    for _ in range(k):
        A, _ = sac.actor(featurize(S))
        S2 = dyn.sample(S, A)
        ok = torch.isfinite(S2).all(-1) & (S2.abs().max(-1).values < 1e3)
        if not ok.any():
            break
        ds.append(bank_dist(S2[ok]))
        S = S2[ok]
    tau = float(torch.quantile(torch.cat(ds)[:1_000_000], q)) if ds else 1.0
    bank_dist.d0 *= tau
    return tau

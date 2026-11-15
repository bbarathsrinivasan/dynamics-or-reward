import numpy as np
import torch

from dor.features import ACT_DIM, STATE_DIM


class ReplayBuffer:
    """Circular buffer of raw transitions (s, a, r, s') on the training device."""

    def __init__(self, capacity, device):
        self.cap, self.device = int(capacity), device
        self.S = torch.zeros(self.cap, STATE_DIM, device=device)
        self.A = torch.zeros(self.cap, ACT_DIM, device=device)
        self.R = torch.zeros(self.cap, device=device)
        self.S2 = torch.zeros(self.cap, STATE_DIM, device=device)
        self.n, self.ptr = 0, 0

    def _to_tensor(self, x):
        # Tensors (possibly on GPU) must never round-trip through numpy.
        if isinstance(x, torch.Tensor):
            return x.to(device=self.device, dtype=torch.float32)
        return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=self.device)

    def add(self, S, A, R, S2):
        S, A, R, S2 = [self._to_tensor(x) for x in (S, A, R, S2)]
        S, A, R, S2 = S.reshape(-1, STATE_DIM), A.reshape(-1, ACT_DIM), R.reshape(-1), S2.reshape(-1, STATE_DIM)
        b = len(S)
        idx = (torch.arange(b, device=self.device) + self.ptr) % self.cap
        self.S[idx], self.A[idx], self.R[idx], self.S2[idx] = S, A, R, S2
        self.ptr = (self.ptr + b) % self.cap
        self.n = min(self.n + b, self.cap)

    def sample(self, b):
        i = torch.randint(self.n, (b,), device=self.device)
        return self.S[i], self.A[i], self.R[i], self.S2[i]

    def all(self):
        return self.S[: self.n], self.A[: self.n], self.R[: self.n], self.S2[: self.n]

    def save(self, path):
        S, A, R, S2 = [x.cpu().numpy() for x in self.all()]
        np.savez_compressed(path, S=S, A=A, R=R, S2=S2)

    @staticmethod
    def load_arrays(path):
        d = np.load(path)
        return {k: d[k] for k in ("S", "A", "R", "S2")}

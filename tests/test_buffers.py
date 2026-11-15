import numpy as np
import torch

from dor.buffers import ReplayBuffer


def test_add_never_converts_tensors_through_numpy(monkeypatch):
    """Regression: on a CUDA device, np.asarray(tensor) raises. Simulate that on CPU by making
    Tensor.__array__ fail, then check add() still works for tensor inputs (the model-rollout path)."""
    buf = ReplayBuffer(100, torch.device("cpu"))
    S, A, R, S2 = torch.randn(7, 4), torch.rand(7, 1), torch.randn(7), torch.randn(7, 4)

    def boom(self, *a, **k):
        raise TypeError("can't convert cuda tensor to numpy")

    monkeypatch.setattr(torch.Tensor, "__array__", boom)
    buf.add(S, A, R, S2)
    assert buf.n == 7
    assert torch.allclose(buf.S[:7], S) and torch.allclose(buf.R[:7], R)


def test_add_accepts_numpy_and_wraps():
    buf = ReplayBuffer(5, torch.device("cpu"))
    buf.add(np.ones((4, 4)), np.zeros((4, 1)), np.arange(4.0), np.ones((4, 4)))
    buf.add(np.ones((3, 4)) * 2, np.zeros((3, 1)), np.arange(3.0), np.ones((3, 4)))
    assert buf.n == 5 and buf.ptr == 2

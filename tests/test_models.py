"""Shared-trunk ensembles (independence test): tied layers, training, error correlation."""
import torch

from dor.models import EnsembleLinear, ProbEnsemble, SharedLinear


def _data(n=600, d_in=5, d_out=3):
    g = torch.Generator().manual_seed(0)
    X = torch.randn(n, d_in, generator=g)
    Y = torch.stack([X[:, 0] * X[:, 1], torch.sin(X[:, 2]), X[:, 3] - X[:, 4]], -1) + 0.05 * torch.randn(n, d_out, generator=g)
    return X, Y


def test_shared_layers_are_tied_and_fit():
    X, Y = _data()
    ind = ProbEnsemble(5, 3, n_members=4, n_elites=3, hidden=32, n_layers=3)
    sh = ProbEnsemble(5, 3, n_members=4, n_elites=3, hidden=32, n_layers=3, shared_layers=2)
    assert all(isinstance(l, EnsembleLinear) for l in ind.hidden_layers)
    assert all(isinstance(l, SharedLinear) for l in sh.hidden_layers) and sh.hidden_layers[0].weight.shape[0] == 1
    for net in (ind, sh):
        out = net.fit(X, Y, max_epochs=15, patience=5, gen=torch.Generator().manual_seed(1))
        assert out["val_mse_raw"] < Y.var(0).mean() and -1.0 <= out["elite_error_corr"] <= 1.0
    # identical members -> correlation 1
    mean, _ = sh.predict_all(X)
    assert mean.shape == (4, len(X), 3)


def test_error_correlation_of_identical_members_is_one():
    X, Y = _data(200)
    net = ProbEnsemble(5, 3, n_members=3, n_elites=3, hidden=16, n_layers=2)
    with torch.no_grad():
        for l in list(net.hidden_layers) + [net.out_layer]:
            l.weight.copy_(l.weight[:1].expand_as(l.weight))
            l.bias.copy_(l.bias[:1].expand_as(l.bias))
    assert abs(net.error_correlation(X, Y) - 1.0) < 1e-4

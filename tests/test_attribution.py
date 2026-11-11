import numpy as np

from dor.attribution import attribute


def test_shares_sum_to_total_gap():
    rng = np.random.default_rng(0)
    A, B, C, D = rng.normal(size=(4, 50))
    o = attribute(A, B, C, D)
    np.testing.assert_allclose(o["dynamics"] + o["reward"], D - A)
    np.testing.assert_allclose(o["interaction"], D - B - C + A)


def test_known_numbers():
    o = attribute(100.0, 110.0, 130.0, 170.0)  # dyn: .5[(30)+(60)]=45, rew: .5[(10)+(40)]=25
    assert o["dynamics"] == 45 and o["reward"] == 25 and o["total"] == 70 and o["interaction"] == 30


def test_pure_dynamics_error():
    o = attribute(100.0, 100.0, 150.0, 150.0)
    assert o["reward"] == 0 and o["interaction"] == 0 and o["dynamics"] == 50

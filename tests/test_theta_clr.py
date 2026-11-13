import numpy as np

from theta_clr import clr


def test_clr_is_centred_and_invertible():
    theta = np.random.default_rng(0).dirichlet([1, 1, 1, 1], 50)
    z = clr(theta)
    assert np.allclose(z.sum(1), 0)
    assert np.allclose(np.exp(z) / np.exp(z).sum(1, keepdims=True), theta)

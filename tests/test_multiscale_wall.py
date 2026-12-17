"""Multiscale filtering must distinguish a stationary edge from narrow stripes."""

import numpy as np
import pytest

from bm3dornl import bm3d_rust


@pytest.mark.parametrize("precision", [np.float32, np.float64])
@pytest.mark.parametrize("sigma", [0.0, 0.01, 0.1])
def test_wall_and_stripes(precision, sigma):
    x = np.ones((64, 160), dtype=precision)
    x[:, :88] = 0.7
    x[:, 89] -= 0.04
    x[:, 102] -= 0.05
    x[:, 114] += 0.05
    x += np.random.default_rng(5).normal(0, 0.01, x.shape)
    remove = (
        bm3d_rust.multiscale_bm3d_streak_removal_2d
        if precision == np.float32
        else bm3d_rust.multiscale_bm3d_streak_removal_2d_f64
    )
    y = remove(x, num_scales=3, sigma_random=sigma)
    profile = y.mean(axis=0)
    assert profile[88] - profile[87] > 0.28
    np.testing.assert_allclose(profile[[89, 102, 114]], 1, atol=0.01)

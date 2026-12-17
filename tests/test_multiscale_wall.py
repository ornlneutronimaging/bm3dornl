"""Multiscale filtering must distinguish a stationary edge from narrow stripes."""

import numpy as np
import pytest

from bm3dornl import bm3d_rust


@pytest.fixture(params=[np.float32, np.float64])
def kernel(request):
    if request.param == np.float32:
        return request.param, bm3d_rust.multiscale_bm3d_streak_removal_2d
    return request.param, bm3d_rust.multiscale_bm3d_streak_removal_2d_f64


@pytest.mark.parametrize("sigma", [0.0, 0.01, 0.1])
def test_wall_and_stripes(kernel, sigma):
    precision, remove = kernel
    x = np.ones((64, 160), dtype=precision)
    x[:, :88] = 0.7
    x[:, 89] -= 0.04
    x[:, 102] -= 0.05
    x[:, 114] += 0.05
    x += np.random.default_rng(5).normal(0, 0.01, x.shape)
    y = remove(x, num_scales=3, sigma_random=sigma)
    profile = y.mean(axis=0)
    assert profile[88] - profile[87] > 0.28
    np.testing.assert_allclose(profile[[89, 102, 114]], 1, atol=0.01)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("gap", [1, 2, 4])
def test_wide_band_next_to_weak_edge(kernel, reverse, gap):
    precision, remove = kernel
    x = np.ones((64, 256), dtype=precision)
    x[:, :128] = 0.95
    x[:, 128 + gap : 136 + gap] -= 0.035
    x += np.random.default_rng(101).normal(0, 0.01, x.shape)
    if reverse:
        x = x[:, ::-1].copy()
    filtered = remove(x, num_scales=3)
    if reverse:
        filtered = filtered[:, ::-1]
        x = x[:, ::-1]
    np.testing.assert_allclose(
        filtered[:, 127 : 128 + gap], x[:, 127 : 128 + gap], atol=1e-6
    )
    np.testing.assert_allclose(
        filtered[:, 128 + gap : 136 + gap].mean(axis=0), 1.0, atol=0.008
    )


def test_can_wall_survives_as_a_separate_layer(kernel):
    precision, remove = kernel
    x = np.zeros((64, 256), dtype=precision)
    x[:, 126:129] = -0.6
    x[:, 129:] = -0.2
    filtered = remove(x, num_scales=3, sigma_random=0.1, log_domain_input=True)
    np.testing.assert_array_equal(filtered[:, 120:140], x[:, 120:140])

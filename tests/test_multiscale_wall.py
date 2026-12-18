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


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("second_stripe", [-0.035, -0.055])
def test_pair_of_stripes_near_wall_does_not_fill_the_gap(
    kernel, reverse, second_stripe
):
    precision, remove = kernel
    x = np.zeros((64, 256), dtype=precision)
    x[:, :128] = 0.2
    x[:, 140:144] -= 0.035
    x[:, 146:150] += second_stripe
    x += np.random.default_rng(17).normal(0, 0.01, x.shape)
    if reverse:
        x = x[:, ::-1].copy()
    filtered = remove(x, num_scales=3, log_domain_input=True)
    if reverse:
        filtered = filtered[:, ::-1]
        x = x[:, ::-1]
    np.testing.assert_allclose(filtered[:, 144:146], x[:, 144:146], atol=1e-6)
    np.testing.assert_allclose(filtered[:, 140:144].mean(axis=0), 0.0, atol=0.008)
    np.testing.assert_allclose(filtered[:, 146:150].mean(axis=0), 0.0, atol=0.008)


def test_weak_stripe_with_vertical_binning_is_corrected_near_wall(kernel):
    precision, remove = kernel
    x = np.zeros((1200, 256), dtype=precision)
    x[:, :128] = 0.05
    x[:, 138:140] -= 0.01
    x += np.random.default_rng(23).normal(0, 0.03, x.shape)
    filtered = remove(x, num_scales=3, log_domain_input=True)
    profile = filtered.mean(axis=0)
    assert profile[127] - profile[128] > 0.045
    assert np.abs(profile[138:140]).mean() < 0.004

"""Positive controls and weak-scan regressions for single-scale streak removal."""

import numpy as np

from benchmarks.streak_center import (
    center_scores,
    low_frequency,
    observe,
    reconstruct,
    rms,
    shell,
)
from bm3dornl import bm3d_rust
from bm3dornl.bm3d import bm3d_ring_artifact_removal


def test_centered_detector_error_is_visible_after_back_projection():
    residual = np.zeros((48, 65))
    residual[:, 32] = 0.01
    image = reconstruct(residual, 0)
    _, peak, scatter = center_scores(image)
    assert np.unravel_index(image.argmax(), image.shape) == (32, 32)
    assert peak > 3 * scatter


def test_low_frequency_separates_constant_bias_and_stripes():
    x = np.arange(64)
    residual = np.tile(0.1 + 0.04 * np.cos(2 * np.pi * x / 64), (16, 1))
    np.testing.assert_allclose(low_frequency(residual), [0.1, 0.02])


def test_dark_neighbors_do_not_brighten_the_middle_column():
    x = np.zeros((32, 65), dtype=np.float32)
    x[:, [31, 33]] = -0.01
    out_2d = bm3d_ring_artifact_removal(x)
    out_3d = bm3d_ring_artifact_removal(x[None])
    assert out_2d[:, 32].mean() <= 0.0
    assert out_3d[0, :, 32].mean() <= 0.0
    np.testing.assert_allclose(out_3d[0], out_2d, atol=1e-6)


def test_weak_shell_does_not_gain_column_bias_and_matches_3d_and_f64():
    truth = shell(0.0)
    noisy = observe(truth, 200, 100)
    gain = np.random.default_rng(77).normal(0, 0.004, truth.shape[1])
    gain[[75, 198]] += [0.018, -0.018]
    striped32 = (noisy + gain).astype(np.float32)
    striped64 = (noisy + gain).astype(np.float64)

    out_2d = bm3d_ring_artifact_removal(striped32, mode="streak")
    out_3d = bm3d_ring_artifact_removal(striped32[None], mode="streak")
    out_64 = bm3d_rust.bm3d_ring_artifact_removal_2d_f64(striped64, "streak")

    in_bias = rms((striped32 - noisy).mean(axis=0))
    out_bias_32 = rms((out_2d - noisy).mean(axis=0))
    out_bias_64 = rms((out_64 - noisy).mean(axis=0))
    assert out_bias_32 <= in_bias
    assert out_bias_64 <= in_bias
    assert abs((out_2d[:, 75] - noisy[:, 75]).mean()) < abs(gain[75])
    np.testing.assert_allclose(out_3d[0], out_2d, atol=1e-5)
    assert rms(out_64 - out_2d) < 1e-4
    np.testing.assert_allclose(out_64, out_2d, atol=2e-3)

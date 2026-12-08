"""Tests for volumetric BM4D through the Python API."""

import numpy as np
import pytest

from bm3dornl import bm4d_denoise


def test_bm4d_precision_parity_and_slabs():
    noisy = np.random.default_rng(42).normal(2.0, 0.2, (9, 8, 7))[:, ::-1, :]
    options = dict(sigma=0.2, search_window=3, max_matches=4, profile="modified")
    single = bm4d_denoise(noisy, **options)
    double = bm4d_denoise(noisy, precision="float64", **options)
    assert single.dtype == np.float32
    assert double.dtype == np.float64
    assert single.shape == noisy.shape
    np.testing.assert_allclose(single, double, atol=1e-5, rtol=0)
    np.testing.assert_array_equal(single, bm4d_denoise(noisy, slab_depth=2, **options))


def test_bm4d_estimates_sigma_with_default_signal_range_and_reports_progress():
    noisy = np.random.default_rng(7).normal(2.0, 0.1, (8, 8, 8))
    updates = []
    denoised = bm4d_denoise(
        noisy,
        search_window=3,
        progress=lambda completed, total: updates.append((completed, total)),
    )
    assert np.isfinite(denoised).all()
    assert denoised.var() < noisy.var()
    assert updates[-1] == (54, 54)
    assert [current for current, _ in updates] == sorted({current for current, _ in updates})
    assert all(total == 54 for _, total in updates)


def test_bm4d_uses_percentile_endpoints_through_public_api():
    noisy = np.random.default_rng(28).integers(10, 18, size=(8, 8, 8)).astype(np.float64)
    noisy[0, 0, 0] = -100
    noisy[-1, -1, -1] = 100
    options = dict(sigma=1.0, search_window=3, precision="float64")
    inferred = bm4d_denoise(noisy, **options)
    percentile_scaled = bm4d_denoise(noisy - 10, signal_range=7, **options) + 10
    full_span = bm4d_denoise(noisy + 100, signal_range=200, **options) - 100
    np.testing.assert_array_equal(inferred, percentile_scaled)
    assert np.max(np.abs(inferred - full_span)) > 1e-3


@pytest.mark.parametrize(
    ("volume", "options", "message"),
    [
        (np.zeros((4, 4)), {}, "3D"),
        (np.zeros((3, 4, 4)), {}, "volume dimensions"),
        (np.zeros((4, 4, 4)), {"profile": "modified"}, "volume dimensions"),
        (np.full((4, 4, 4), np.nan), {}, "finite"),
        (np.full((4, 4, 4), np.inf), {}, "finite"),
        (np.zeros((4, 4, 4), dtype=complex), {}, "real"),
        (np.zeros((4, 4, 4)), {"precision": "float16"}, "precision"),
        (np.zeros((4, 4, 4)), {"profile": "unknown"}, "profile"),
    ],
)
def test_bm4d_rejects_invalid_volume_or_mode(volume, options, message):
    with pytest.raises(ValueError, match=message):
        bm4d_denoise(volume, **options)


@pytest.mark.parametrize(
    ("parameter", "value"),
    [
        ("cube_size", 3),
        ("step_size", 0),
        ("step_size", 5),
        ("step_size", 2.5),
        ("search_window", 4),
        ("max_matches", 0),
        ("sigma", -1),
        ("threshold", np.nan),
        ("signal_range", 0),
        ("slab_depth", -1),
        ("progress", None),
    ],
)
def test_bm4d_rejects_invalid_parameters(parameter, value):
    with pytest.raises(ValueError, match=parameter):
        bm4d_denoise(np.zeros((4, 4, 4)), **{parameter: value})


def test_bm4d_propagates_progress_interrupt():
    def interrupt(completed, total):
        raise KeyboardInterrupt

    noisy = np.arange(64).reshape((4, 4, 4))
    with pytest.raises(KeyboardInterrupt):
        bm4d_denoise(noisy, sigma=1.0, progress=interrupt)

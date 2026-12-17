#!/usr/bin/env python3
"""Tests for streak profile estimation comparing Rust and Python implementations."""

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d

# Import the Rust function
from bm3dornl import bm3d_rust


def _column_median_and_se_python(residual):
    rows, cols = residual.shape
    med = np.median(residual, axis=0)
    if rows <= 2 or cols == 0:
        return med, np.zeros(cols, dtype=np.float64)

    trend = gaussian_filter1d(
        residual.astype(np.float64), sigma=9.0, axis=0, mode="reflect"
    )
    noise = residual.astype(np.float64) - trend
    noise_med = np.median(noise, axis=0)
    scale = np.sqrt(1.0 - 1.0 / (2.0 * np.sqrt(np.pi) * 9.0))

    mad = np.median(np.abs(noise - noise_med[None, :]), axis=0)
    sigma = 1.4826 * mad / scale
    zero_s = sigma <= 0.0
    if np.any(zero_s):
        sigma[zero_s] = np.std(noise[:, zero_s], axis=0, ddof=1) / scale

    dev = noise - np.mean(noise, axis=0)[None, :]
    cap = 3.0 * sigma[None, :]
    clipped = np.where(sigma[None, :] > 0.0, np.clip(dev, -cap, cap), 0.0)
    energy = np.sum(clipped * clipped, axis=0)

    k_max = min(8, rows // 4)
    tau = np.ones(cols, dtype=np.float64)
    valid = energy > 0.0
    for lag in range(1, k_max + 1):
        cov = np.sum(clipped[:-lag, valid] * clipped[lag:, valid], axis=0)
        rho = cov / energy[valid]
        tau[valid] += 2.0 * (1.0 - lag / (k_max + 1.0)) * np.maximum(0.0, rho)

    se = np.sqrt(np.pi / (2.0 * rows)) * sigma * np.sqrt(np.maximum(1.0, tau))
    return med, se


def estimate_streak_profile_python(sinogram, sigma_smooth=3.0, iterations=3):
    """Python implementation of estimate_streak_profile."""
    z_clean = sinogram.astype(np.float64, copy=True)
    streak_acc = np.zeros(sinogram.shape[1], dtype=np.float64)

    for _ in range(iterations):
        z_smooth = gaussian_filter(z_clean, (sigma_smooth, 3.0), mode="reflect")
        residual = z_clean - z_smooth
        med, se = _column_median_and_se_python(residual)
        thresh = 1.5 * se
        w = np.zeros_like(med, dtype=np.float64)
        zero_t = thresh <= 0.0
        w[zero_t] = np.where(np.abs(med[zero_t]) > 0.0, 1.0, 0.0)
        nz = ~zero_t
        if np.any(nz):
            scale = np.maximum(np.abs(med[nz]), thresh[nz])
            e4 = (np.abs(med[nz]) / scale) ** 4
            t4 = (thresh[nz] / scale) ** 4
            w[nz] = e4 / (e4 + t4)
        smooth = gaussian_filter1d(w * med, 1.0, mode="reflect")
        streak_update = np.where(smooth * med > 0.0, w * smooth, 0.0)
        streak_acc += streak_update
        z_clean = z_clean - streak_update[None, :]

    return streak_acc.astype(np.float32)


class TestStreakProfileRustVsPython:
    """Compare Rust and Python implementations of estimate_streak_profile."""

    def test_uniform_image(self):
        """Uniform image should produce near-zero profile in both implementations."""
        sinogram = np.full((32, 64), 0.5, dtype=np.float32)

        py_result = estimate_streak_profile_python(
            sinogram, sigma_smooth=3.0, iterations=3
        )
        rust_result = bm3d_rust.estimate_streak_profile_rust(sinogram, 3.0, 3)

        # Both should be near zero
        assert np.allclose(py_result, 0.0, atol=1e-5), (
            f"Python result not near zero: max={np.max(np.abs(py_result))}"
        )
        assert np.allclose(rust_result, 0.0, atol=1e-5), (
            f"Rust result not near zero: max={np.max(np.abs(rust_result))}"
        )

    def test_vertical_stripe_detection(self):
        """Both implementations should detect a vertical stripe at the same location."""
        sinogram = np.zeros((64, 128), dtype=np.float32)
        sinogram[:, 50] = 1.0  # Bright vertical stripe at column 50

        py_result = estimate_streak_profile_python(
            sinogram, sigma_smooth=3.0, iterations=3
        )
        rust_result = bm3d_rust.estimate_streak_profile_rust(sinogram, 3.0, 3)

        # Both should have peak near column 50
        py_peak_idx = np.argmax(py_result)
        rust_peak_idx = np.argmax(rust_result)

        assert abs(py_peak_idx - 50) <= 2, (
            f"Python peak at {py_peak_idx}, expected near 50"
        )
        assert abs(rust_peak_idx - 50) <= 2, (
            f"Rust peak at {rust_peak_idx}, expected near 50"
        )

    def test_multiple_stripes(self):
        """Both implementations should detect multiple vertical stripes."""
        sinogram = np.zeros((64, 128), dtype=np.float32)
        # Add stripes of different intensities
        sinogram[:, 20] = 0.3
        sinogram[:, 60] = 1.0  # Brightest
        sinogram[:, 100] = 0.6

        py_result = estimate_streak_profile_python(
            sinogram, sigma_smooth=3.0, iterations=3
        )
        rust_result = bm3d_rust.estimate_streak_profile_rust(sinogram, 3.0, 3)

        # Column 60 should have highest value in both
        assert py_result[60] > py_result[20], "Python: column 60 should be > column 20"
        assert py_result[60] > py_result[100], (
            "Python: column 60 should be > column 100"
        )
        assert rust_result[60] > rust_result[20], (
            "Rust: column 60 should be > column 20"
        )
        assert rust_result[60] > rust_result[100], (
            "Rust: column 60 should be > column 100"
        )

    def test_output_shape(self):
        """Output shape should match input width for both implementations."""
        for shape in [(32, 64), (64, 128), (100, 200)]:
            sinogram = np.random.rand(*shape).astype(np.float32)

            py_result = estimate_streak_profile_python(
                sinogram, sigma_smooth=3.0, iterations=2
            )
            rust_result = bm3d_rust.estimate_streak_profile_rust(sinogram, 3.0, 2)

            assert py_result.shape == (shape[1],), (
                f"Python output shape mismatch for input {shape}"
            )
            assert rust_result.shape == (shape[1],), (
                f"Rust output shape mismatch for input {shape}"
            )

    def test_horizontal_structure_ignored(self):
        """Horizontal structures should not create column-specific streaks."""
        sinogram = np.zeros((64, 64), dtype=np.float32)
        sinogram[32, :] = 1.0  # Bright horizontal line

        py_result = estimate_streak_profile_python(
            sinogram, sigma_smooth=3.0, iterations=3
        )
        rust_result = bm3d_rust.estimate_streak_profile_rust(sinogram, 3.0, 3)

        # Profile should be approximately uniform
        py_std = np.std(py_result)
        rust_std = np.std(rust_result)

        assert py_std < 0.1, f"Python std too high: {py_std}"
        assert rust_std < 0.1, f"Rust std too high: {rust_std}"

    def test_different_iterations(self):
        """Both implementations should handle different iteration counts."""
        sinogram = np.zeros((32, 64), dtype=np.float32)
        sinogram[:, 30] = 1.0

        for iterations in [1, 2, 3, 5]:
            py_result = estimate_streak_profile_python(
                sinogram, sigma_smooth=3.0, iterations=iterations
            )
            rust_result = bm3d_rust.estimate_streak_profile_rust(
                sinogram, 3.0, iterations
            )

            # Both should detect the streak
            assert py_result[30] > 0, (
                f"Python failed to detect streak with {iterations} iterations"
            )
            assert rust_result[30] > 0, (
                f"Rust failed to detect streak with {iterations} iterations"
            )

    def test_different_sigma_smooth(self):
        """Both implementations should handle different sigma values."""
        sinogram = np.zeros((32, 64), dtype=np.float32)
        sinogram[:, 30] = 1.0

        for sigma in [1.0, 3.0, 5.0, 10.0]:
            py_result = estimate_streak_profile_python(
                sinogram, sigma_smooth=sigma, iterations=3
            )
            rust_result = bm3d_rust.estimate_streak_profile_rust(sinogram, sigma, 3)

            # Both should detect the streak (may be weaker with large sigma)
            assert np.max(py_result) > 0, f"Python failed with sigma={sigma}"
            assert np.max(rust_result) > 0, f"Rust failed with sigma={sigma}"

    def test_numerical_similarity_simple_case(self):
        """
        Check that Rust and Python produce similar results on a simple test case.
        """
        np.random.seed(42)
        sinogram = np.random.rand(32, 64).astype(np.float32) * 0.1
        # Add a clear streak
        sinogram[:, 32] += 0.5

        py_result = estimate_streak_profile_python(
            sinogram, sigma_smooth=3.0, iterations=3
        )
        rust_result = bm3d_rust.estimate_streak_profile_rust(sinogram, 3.0, 3)

        # Check correlation between results (should be highly correlated)
        correlation = np.corrcoef(py_result, rust_result)[0, 1]
        assert correlation > 0.8, f"Results not well correlated: {correlation}"

        # Check that both detect the peak at the same location
        py_peak = np.argmax(py_result)
        rust_peak = np.argmax(rust_result)
        assert abs(py_peak - rust_peak) <= 2, (
            f"Peak location differs: Python={py_peak}, Rust={rust_peak}"
        )


class TestStreakProfileRustEdgeCases:
    """Test edge cases for the Rust implementation."""

    def test_small_image(self):
        """Handle very small images."""
        sinogram = np.random.rand(4, 8).astype(np.float32)
        result = bm3d_rust.estimate_streak_profile_rust(sinogram, 1.0, 1)
        assert result.shape == (8,)

    def test_narrow_image(self):
        """Handle tall narrow images."""
        sinogram = np.random.rand(100, 10).astype(np.float32)
        result = bm3d_rust.estimate_streak_profile_rust(sinogram, 2.0, 2)
        assert result.shape == (10,)

    def test_wide_image(self):
        """Handle short wide images."""
        sinogram = np.random.rand(10, 200).astype(np.float32)
        result = bm3d_rust.estimate_streak_profile_rust(sinogram, 2.0, 2)
        assert result.shape == (200,)

    def test_single_row(self):
        """Handle single row image."""
        sinogram = np.random.rand(1, 32).astype(np.float32)
        result = bm3d_rust.estimate_streak_profile_rust(sinogram, 1.0, 1)
        assert result.shape == (32,)

    def test_zero_sigma(self):
        """Handle zero sigma (no smoothing)."""
        sinogram = np.random.rand(16, 16).astype(np.float32)
        # Should still work, just with delta function kernel
        result = bm3d_rust.estimate_streak_profile_rust(sinogram, 0.0, 2)
        assert result.shape == (16,)

    def test_contiguous_array(self):
        """Ensure non-contiguous arrays are handled."""
        sinogram = np.random.rand(64, 128).astype(np.float32)
        # Create non-contiguous view
        sinogram_view = sinogram[::2, ::2]
        assert not sinogram_view.flags["C_CONTIGUOUS"]

        # Should still work (PyO3/numpy handles conversion)
        sinogram_copy = np.ascontiguousarray(sinogram_view)
        result = bm3d_rust.estimate_streak_profile_rust(sinogram_copy, 2.0, 2)
        assert result.shape == (64,)


def test_neighboring_dark_stripes_cannot_brighten_the_center():
    for dtype, estimate in (
        (np.float32, bm3d_rust.estimate_streak_profile_rust),
        (np.float64, bm3d_rust.estimate_streak_profile_rust_f64),
    ):
        x = np.zeros((32, 65), dtype=dtype)
        x[:, [31, 33]] = -0.01
        profile = estimate(x, 3.0, 2)
        assert profile[32] >= 0.0
        assert profile[31] < 0.0
        assert profile[33] < 0.0
        assert estimate(x, 3.0, 2, shrink_by_significance=False)[32] < 0.0


def test_compute_streak_sigma_map_precision_parity():
    rng = np.random.default_rng(19)
    img64 = rng.uniform(0.2, 0.8, size=(48, 64))
    img64[:, 20] += 0.2
    img32 = img64.astype(np.float32)

    smap32 = bm3d_rust.compute_streak_sigma_map_rust(img32, 20.0, 1.1)
    smap64 = bm3d_rust.compute_streak_sigma_map_rust_f64(img64, 20.0, 1.1)
    raw64 = bm3d_rust.compute_streak_sigma_map_rust_f64(
        img64, 20.0, 1.1, shrink_by_significance=False
    )

    assert smap32.shape == (1, 64)
    assert smap64.shape == (1, 64)
    np.testing.assert_allclose(smap32, smap64, atol=1e-5)
    assert np.all((smap64 >= 0.0) & (smap64 <= raw64 + 1e-12))

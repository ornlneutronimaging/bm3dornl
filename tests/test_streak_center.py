"""Positive controls and weak-scan regressions for single-scale streak removal."""

import numpy as np
from scipy.ndimage import shift
from skimage.transform import iradon

from bm3dornl import bm3d_rust
from bm3dornl.bm3d import bm3d_ring_artifact_removal


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)))


def observe(truth, counts, seed):
    rng = np.random.default_rng(seed)
    photons = rng.poisson(counts * np.exp(-truth))
    return -np.log(np.maximum(photons, 0.5) / counts)


def reconstruct(sinogram, offset):
    aligned = shift(sinogram, (0, -offset), order=1, mode="nearest")
    return iradon(
        aligned.T, theta=np.arange(len(sinogram)), filter_name="ramp", circle=True
    )


def center_scores(error):
    y, x = np.indices(error.shape)
    radius = np.hypot(y - error.shape[0] // 2, x - error.shape[1] // 2)
    background = error[(radius >= 10) & (radius < 22)]
    centered = error - background.mean()
    radial = [centered[np.rint(radius) == i].mean() for i in range(7)]
    return centered[radius <= 3].mean(), max(radial), background.std()


def ring_error(error):
    y, x = np.indices(error.shape)
    r_bin = np.rint(np.hypot(y - error.shape[0] // 2, x - error.shape[1] // 2)).astype(
        int
    )
    limit = error.shape[0] // 2
    inside = r_bin < limit
    bins = r_bin[inside]
    counts = np.bincount(bins, minlength=limit)
    sums = np.bincount(bins, weights=error[inside], minlength=limit)
    radial_mean = np.divide(
        sums, counts, out=np.zeros(limit, dtype=np.float64), where=counts > 0
    )
    return float(np.sqrt(np.mean(radial_mean[bins] ** 2)))


def low_frequency(error):
    spectrum = np.fft.rfft(error.mean(axis=0), norm="forward")
    return spectrum[0].real, np.linalg.norm(spectrum[1:6])


def shell(offset):
    x = np.arange(256) - 128 - offset
    angles = np.deg2rad(np.arange(360))[:, None]

    def chord(radius):
        d = (x - 3 * np.cos(angles)) / radius
        return np.sqrt(np.maximum(0, 1 - d**2))

    return 0.18 * (chord(85) - chord(81) * 81 / 85)


def _unrestricted_2d_f32(sinogram_f32, sigma_random=0.0):
    d_min = np.float32(sinogram_f32.min())
    d_max = np.float32(sinogram_f32.max())
    rng32 = np.float32(d_max - d_min)
    if float(rng32) <= 1e-10:
        return np.full_like(sinogram_f32, d_min)
    z = np.ascontiguousarray((sinogram_f32 - d_min) / rng32, dtype=np.float32)
    smap = bm3d_rust.compute_streak_sigma_map_rust(
        z, 20.0, 1.1, shrink_by_significance=False
    )
    prof = bm3d_rust.estimate_streak_profile_rust(
        z, 3.0, 2, shrink_by_significance=False
    )
    z_sub = np.ascontiguousarray(z - prof[None, :], dtype=np.float32)
    sig = (
        float(bm3d_rust.estimate_noise_sigma_rust(z_sub))
        if sigma_random <= 1e-6
        else float(sigma_random)
    )
    freq = np.minimum(np.arange(8), 8 - np.arange(8))
    psd = np.tile(
        np.exp(-0.5 * (freq / 0.6) ** 2)[:, None].astype(np.float32),
        (1, 8),
    )
    ht = bm3d_rust.bm3d_hard_thresholding(
        z_sub, z_sub, psd, smap, sig, 2.7, 8, 4, 24, 16, search_step=4
    )
    wf = bm3d_rust.bm3d_wiener_filtering(
        z_sub, ht, psd, smap, sig, 8, 4, 24, 16, search_step=4
    )
    return wf * rng32 + d_min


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


def _unrestricted_3d_f32(stack_f32):
    d_min = float(stack_f32.min())
    d_max = float(stack_f32.max())
    z = ((stack_f32 - d_min) / (d_max - d_min)).astype(np.float32)
    smap = np.repeat(
        bm3d_rust.compute_streak_sigma_map_rust(
            z[0], 20.0, 1.1, shrink_by_significance=False
        ),
        z.shape[1],
        axis=0,
    )[None]
    smap = np.ascontiguousarray(smap, dtype=np.float32)
    prof = bm3d_rust.estimate_streak_profile_rust(
        z[0], 3.0, 2, shrink_by_significance=False
    )
    z_sub = np.ascontiguousarray(z - prof[None, None, :], dtype=np.float32)
    sig = float(bm3d_rust.estimate_noise_sigma_rust(z_sub[0]))
    freq = np.minimum(np.arange(8), 8 - np.arange(8))
    psd = np.tile(
        np.exp(-0.5 * (freq / 0.6) ** 2)[:, None].astype(np.float32),
        (1, 8),
    )
    ht = bm3d_rust.bm3d_hard_thresholding_stack(
        z_sub, z_sub, psd, smap, sig, 2.7, 8, 4, 24, 16, search_step=4
    )
    wf = bm3d_rust.bm3d_wiener_filtering_stack(
        z_sub, ht, psd, smap, sig, 8, 4, 24, 16, search_step=4
    )
    return wf * (d_max - d_min) + d_min


def test_clear_stripes_match_unrestricted_pipeline_bit_for_bit():
    angles = np.linspace(0, np.pi, 96, endpoint=False)[:, None]
    cols = np.arange(64)[None, :]
    clean = 0.35 + 0.25 * np.sin(angles) * np.cos(cols / 9.0)
    stripes = np.zeros(64, dtype=np.float64)
    stripes[[12, 28, 45, 56]] = [0.12, -0.10, 0.14, -0.11]
    sino32 = np.ascontiguousarray(clean + stripes[None, :], dtype=np.float32)

    d_min = np.float32(sino32.min())
    rng32 = np.float32(sino32.max()) - d_min
    z_norm = np.ascontiguousarray((sino32 - d_min) / rng32, dtype=np.float32)
    prof, rest = bm3d_rust.estimate_streak_profile_and_restore_rust(z_norm, 3.0, 2)
    unres_prof = bm3d_rust.estimate_streak_profile_rust(
        z_norm, 3.0, 2, shrink_by_significance=False
    )
    assert np.array_equal(prof, unres_prof)
    assert np.all(rest == 0.0)

    ref_2d = _unrestricted_2d_f32(sino32)
    ref_3d = _unrestricted_3d_f32(sino32[None])
    out_2d = bm3d_ring_artifact_removal(sino32, mode="streak")
    out_3d = bm3d_ring_artifact_removal(sino32[None], mode="streak")
    out_k0 = bm3d_ring_artifact_removal(
        sino32,
        mode="streak",
        multiscale=True,
        num_scales=0,
        log_domain_input=True,
        threshold=2.7,
    )
    assert np.array_equal(out_3d, ref_3d)
    assert np.array_equal(out_2d, out_k0)
    np.testing.assert_allclose(out_2d, ref_2d, rtol=0.0, atol=2e-7)


def test_weak_shell_reduces_truth_column_and_ring_error_and_matches_3d_and_f64():
    truth = shell(0.0)
    target = reconstruct(truth, 0.0)
    noisy = observe(truth, 200, 100)
    gain = np.random.default_rng(77).normal(0, 0.004, truth.shape[1])
    gain[[75, 198]] += [0.018, -0.018]
    striped32 = (noisy + gain).astype(np.float32)
    striped64 = (noisy + gain).astype(np.float64)

    out_2d = bm3d_ring_artifact_removal(striped32, mode="streak")
    out_3d = bm3d_ring_artifact_removal(striped32[None], mode="streak")
    out_64 = bm3d_rust.bm3d_ring_artifact_removal_2d_f64(striped64, "streak")
    out_unres = _unrestricted_2d_f32(striped32)

    in_col_truth = rms((striped32 - truth).mean(axis=0))
    unres_col_truth = rms((out_unres - truth).mean(axis=0))
    out_col_truth_32 = rms((out_2d - truth).mean(axis=0))
    out_col_truth_64 = rms((out_64 - truth).mean(axis=0))
    assert out_col_truth_32 <= in_col_truth
    assert out_col_truth_64 <= in_col_truth
    assert out_col_truth_32 < unres_col_truth

    in_ring = ring_error(reconstruct(striped32, 0.0) - target)
    out_ring = ring_error(reconstruct(out_2d, 0.0) - target)
    assert out_ring < in_ring

    assert abs((out_2d[:, 75] - truth[:, 75]).mean()) < abs(gain[75])
    np.testing.assert_allclose(out_3d[0], out_2d, atol=1e-5)
    assert rms(out_64 - out_2d) < 1e-4
    np.testing.assert_allclose(out_64, out_2d, atol=2e-3)


def test_short_scan_correlated_views_and_moving_edge_over_stripe():
    rng = np.random.default_rng(515)

    # Short scan (24 views)
    short_truth = shell(0.0)[::15]
    short_noisy = observe(short_truth, 200, 31).astype(np.float32)
    short_out = bm3d_ring_artifact_removal(short_noisy, mode="streak")
    short_unres = _unrestricted_2d_f32(short_noisy)
    assert rms((short_out - short_truth).mean(axis=0)) <= rms(
        (short_unres - short_truth).mean(axis=0)
    )

    # Long-range angular correlation beyond lag 8 (AR(1) with phi = 0.85)
    corr_truth = shell(0.0)
    eps = rng.normal(0.0, 0.03, size=corr_truth.shape)
    ar = np.zeros_like(eps)
    ar[0] = eps[0]
    step_scale = np.sqrt(1.0 - 0.85**2)
    for r in range(1, len(eps)):
        ar[r] = 0.85 * ar[r - 1] + step_scale * eps[r]
    corr_sino = (corr_truth + ar).astype(np.float32)
    corr_out = bm3d_ring_artifact_removal(corr_sino, mode="streak")
    corr_unres = _unrestricted_2d_f32(corr_sino)
    assert rms((corr_out - corr_truth).mean(axis=0)) <= rms(
        (corr_unres - corr_truth).mean(axis=0)
    )

    # Moving sharp pin boundary crossing a static stripe at column 78
    angles = np.linspace(0, 2 * np.pi, 180, endpoint=False)[:, None]
    cols = np.arange(128)[None, :]
    d = (cols - (64.0 + 28.0 * np.cos(angles))) / 10.0
    pin_truth = 0.5 * np.sqrt(np.maximum(0.0, 1.0 - d**2))
    pin_sino = (pin_truth + rng.normal(0.0, 0.02, size=pin_truth.shape)).astype(
        np.float32
    )
    pin_sino[:, 78] += 0.04
    pin_out = bm3d_ring_artifact_removal(pin_sino, mode="streak")
    assert abs((pin_out[:, 78] - pin_truth[:, 78]).mean()) < 0.015

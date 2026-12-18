#!/usr/bin/env python3
"""Tests for streak profile estimation comparing Rust and Python implementations."""

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d

from bm3dornl import bm3d_rust


def estimate_streak_profile_unrestricted_python(
    sinogram, sigma_smooth=3.0, iterations=3
):
    """Independent Python implementation of unrestricted iterative streak estimation."""
    z_clean = sinogram.astype(np.float64, copy=True)
    streak_acc = np.zeros(sinogram.shape[1], dtype=np.float64)

    for _ in range(iterations):
        z_smooth = gaussian_filter(
            z_clean, (sigma_smooth, 3.0), mode="reflect", truncate=4.0
        )
        residual = z_clean - z_smooth
        med = np.median(residual, axis=0)
        streak_update = gaussian_filter1d(med, 1.0, mode="reflect", truncate=4.0)
        streak_acc += streak_update
        z_clean = z_clean - streak_update[None, :]

    return streak_acc


def _discrete_gaussian_kernel(sigma):
    if sigma <= 0.0:
        return np.array([1.0], dtype=np.float64)
    radius = int(np.ceil(4.0 * sigma))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return k / np.sum(k)


def _reflect_idx(idx, n):
    if idx < 0:
        return min(-idx - 1, n - 1)
    if idx >= n:
        return max(n - 2 - (idx - n), 0)
    return idx


def _blur_1d_axis(arr, sigma, axis=-1):
    k = _discrete_gaussian_kernel(sigma)
    r = len(k) // 2
    if r == 0:
        return arr.astype(np.float64, copy=True)
    moved = np.moveaxis(np.asarray(arr, dtype=np.float64), axis, -1)
    n = moved.shape[-1]
    src_idx = [_reflect_idx(i, n) for i in range(-r, n + r)]
    padded = moved[..., src_idx]
    out = np.zeros_like(moved)
    for j, w in enumerate(k):
        out += w * padded[..., j : j + n]
    return np.moveaxis(out, -1, axis)


def _blur_2d_exact(arr, sigma_y, sigma_x):
    return _blur_1d_axis(_blur_1d_axis(arr, sigma_x, axis=1), sigma_y, axis=0)


def _geyer_tau_python(clipped, energy, cap_scale=0.0, b_shift=0.0, rows_fin=0):
    rows = len(clipped)
    if rows <= 2 or energy <= 1e-20 * rows * cap_scale * cap_scale:
        return 1.0
    rf = float(rows_fin if rows_fin > 0 else rows)
    denom_scale = max(1.0 - b_shift, 0.45)
    max_lag = rows // 2
    tau = 1.0
    prev_pair = np.inf
    lag = 1
    while lag <= max_lag:
        rho1 = float(np.dot(clipped[:-lag], clipped[lag:])) / energy
        if b_shift > 0.0:
            rho1 = (rho1 + b_shift * max(0.0, 1.0 - lag / rf)) / denom_scale
        if lag + 1 <= max_lag:
            l2 = lag + 1
            rho2 = float(np.dot(clipped[:-l2], clipped[l2:])) / energy
            if b_shift > 0.0:
                rho2 = (rho2 + b_shift * max(0.0, 1.0 - l2 / rf)) / denom_scale
        else:
            rho2 = 0.0
        pair_sum = min(rho1 + rho2, prev_pair)
        if pair_sum <= 0.0:
            break
        prev_pair = pair_sum
        tau += 2.0 * pair_sum
        lag += 2
    return max(1.0, tau)


def _smoothstep_python(val_abs, scale, z_lo, z_hi):
    if not np.isfinite(val_abs) or not np.isfinite(scale) or scale <= 0.0:
        return 0.0
    snr = val_abs / scale
    if snr <= z_lo:
        return 0.0
    if snr >= z_hi:
        return 1.0
    t = (snr - z_lo) / (z_hi - z_lo)
    return float(t * t * (3.0 - 2.0 * t))


def _propagate_1d_python(delta, iterations):
    cols = len(delta)
    if iterations == 0 or cols == 0:
        return np.zeros(cols, dtype=np.float64)
    u1 = _blur_1d_axis(delta, 1.0)
    acc = u1.copy()
    rem = delta - u1
    for _ in range(1, iterations):
        r = rem - _blur_1d_axis(rem, 3.0)
        u = _blur_1d_axis(r, 1.0)
        acc += u
        rem = rem - u
    return acc


def estimate_streak_profile_python(sinogram, sigma_smooth=3.0, iterations=3):
    """Python implementation of significance-shrunk streak profile estimation."""
    rows, cols = sinogram.shape
    if iterations == 0 or rows == 0 or cols == 0:
        return np.zeros(cols, dtype=np.float32)

    z_clean = sinogram.astype(np.float64, copy=True)
    prof0 = np.zeros(cols, dtype=np.float64)
    for _ in range(iterations):
        res = z_clean - _blur_2d_exact(z_clean, sigma_smooth, 3.0)
        upd = _blur_1d_axis(np.median(res, axis=0), 1.0)
        prof0 += upd
        z_clean -= upd[None, :]

    if rows <= 2:
        return np.zeros(cols, dtype=np.float32)

    sino64 = sinogram.astype(np.float64)
    res0 = sino64 - _blur_2d_exact(sino64, sigma_smooth, 3.0)
    hp_sigma = max(6.0, 2.0 * float(sigma_smooth))
    use_hp = rows >= 24
    if use_hp:
        k_hp = _discrete_gaussian_kernel(hp_sigma)
        h_hp = -k_hp.copy()
        h_hp[len(h_hp) // 2] += 1.0
        hp_autocov = np.array(
            [float(np.dot(h_hp[: len(h_hp) - d], h_hp[d:])) for d in range(len(h_hp))],
            dtype=np.float64,
        )
        f_var = max(hp_autocov[0], 1e-12)
        f_std = float(np.sqrt(f_var))
        f_skew = max(float(np.sum(h_hp**3)), 1e-12)
        hp = res0 - _blur_1d_axis(res0, hp_sigma, axis=0)
    else:
        hp_autocov = np.array([1.0], dtype=np.float64)
        f_var = 1.0
        f_std = 1.0
        f_skew = 1.0
        hp = res0.copy()

    med_hp = np.median(hp, axis=0)
    mad = np.median(np.abs(hp - med_hp[None, :]), axis=0)
    sigma = 1.4826 * mad / f_std
    zero_s = sigma <= 0.0
    if np.any(zero_s) and rows > 1:
        sigma[zero_s] = np.std(hp[:, zero_s], axis=0, ddof=1) / f_std

    pos = sigma[sigma > 0.0]
    med_sigma = float(np.median(pos)) if len(pos) > 0 else 0.0
    sigma_floor = max(0.5 * med_sigma, 1e-5 * float(np.max(np.abs(res0))), 1e-12)
    sigma_eff = np.maximum(sigma, sigma_floor)

    cap_w = 3.5 * sigma_eff * (f_std if use_hp else 1.0)
    hp_clip = np.clip(hp, (med_hp - cap_w)[None, :], (med_hp + cap_w)[None, :])
    raw_diff = med_hp - np.mean(hp_clip, axis=0)

    if rows >= 180:
        hw = 73
        win = float(2 * hw + 1)
        idx1 = [_reflect_idx(i, rows) for i in range(-hw, rows + hw)]
        cs1 = np.vstack([np.zeros((1, cols)), np.cumsum(res0[idx1], axis=0)])
        p1 = (cs1[2 * hw + 1 :] - cs1[: -(2 * hw + 1)]) / win
        cs2 = np.vstack([np.zeros((1, cols)), np.cumsum(p1[idx1], axis=0)])
        ac_res = res0 - (cs2[2 * hw + 1 :] - cs2[: -(2 * hw + 1)]) / win
        w_tri = np.maximum(0.0, win - np.abs(np.arange(-(2 * hw), 2 * hw + 1))) / (
            win * win
        )
        w_det = float(np.sum(w_tri * w_tri)) + 0.5 / rows
    else:
        ac_res = res0 - np.median(res0, axis=0)[None, :]
        w_det = 0.0
    ac_centered = ac_res - np.mean(ac_res, axis=0)[None, :]

    se_med = np.empty(cols, dtype=np.float64)
    se_prop = np.empty(cols, dtype=np.float64)
    tau_col = np.empty(cols, dtype=np.float64)
    for c in range(cols):
        cap_ac = 2.5 * sigma_eff[c]
        clipped = np.clip(ac_centered[:, c], -cap_ac, cap_ac)
        tau1 = _geyer_tau_python(clipped, float(np.dot(clipped, clipped)), cap_ac)
        if use_hp and tau1 > 1.0:
            phi = np.clip((tau1 - 1.0) / (tau1 + 1.0), 0.0, 0.995)
            d_idx = np.arange(1, len(hp_autocov), dtype=np.float64)
            var_c = hp_autocov[0] + 2.0 * float(np.dot(hp_autocov[1:], phi**d_idx))
            f_corr = float(np.sqrt(max(var_c, 0.04 * hp_autocov[0])))
            sig_c = max(sigma_eff[c] * (f_std / f_corr), sigma_floor)
        else:
            sig_c = sigma_eff[c]
        if tau1 > 2.0 and (not use_hp or sig_c > 1.15 * sigma_eff[c]):
            cap_ac2 = 3.5 * sig_c
            clipped2 = np.clip(ac_centered[:, c], -cap_ac2, cap_ac2)
            unclip2 = float(np.mean(np.abs(ac_centered[:, c]) < cap_ac2))
            uc_w = _smoothstep_python(unclip2, 1.0, 0.65, 0.85)
            b_sh = min((tau1 - 1.0) * w_det, 0.30) * uc_w
            e2 = float(np.dot(clipped2, clipped2))
            tau = _geyer_tau_python(clipped2, e2, cap_ac2, b_sh, rows)
            if tau > 5.0 and w_det * uc_w > 0.0 and rows > 18:
                b_sh2 = min((tau - 1.0) * (w_det * uc_w), 0.35)
                tau = _geyer_tau_python(clipped2, e2, cap_ac2, b_sh2, rows)
            if use_hp:
                phi = np.clip((tau - 1.0) / (tau + 1.0), 0.0, 0.995)
                d_idx = np.arange(1, len(hp_autocov), dtype=np.float64)
                var_c = hp_autocov[0] + 2.0 * float(np.dot(hp_autocov[1:], phi**d_idx))
                f_corr = float(np.sqrt(max(var_c, 0.04 * hp_autocov[0])))
                sig_c = max(sigma_eff[c] * (f_std / f_corr), sigma_floor)
        else:
            tau = tau1
        tau_col[c] = tau
        n_eff = rows / tau
        se_prop[c] = np.sqrt(np.pi / (2.0 * max(n_eff, 1.0))) * sig_c
        if n_eff <= 2.0:
            se_med[c] = (
                np.inf
                if rows >= 16
                else np.sqrt(np.pi / (2.0 * rows)) * sig_c * np.sqrt(tau) * 3.0
            )
        else:
            se_med[c] = (
                np.sqrt(np.pi / (2.0 * rows))
                * sig_c
                * np.sqrt(tau)
                * np.sqrt(n_eff / (n_eff - 2.0))
            )

    if np.all(~np.isfinite(se_med)):
        return prof0.astype(np.float32)

    spike = np.zeros(65, dtype=np.float64)
    spike[32] = 1.0
    h = _propagate_1d_python(spike, iterations)
    rad = int(np.max(np.abs(np.flatnonzero(np.abs(h) > 1e-7) - 32)))
    h_taps = h[32 - rad : 32 + rad + 1]
    se_base = np.where(np.isfinite(se_med), se_med, se_prop)
    se_prof = np.empty(cols, dtype=np.float64)
    for c in range(cols):
        if not np.isfinite(se_med[c]):
            se_prof[c] = np.inf
            continue
        w_col = np.zeros(cols, dtype=np.float64)
        for j, w in enumerate(h_taps):
            w_col[_reflect_idx(c + j - rad, cols)] += w
        se_prof[c] = float(np.sqrt(np.dot(w_col * w_col, se_base * se_base)))

    p_med = float(np.median(prof0))
    weights = np.array(
        [
            _smoothstep_python(abs(prof0[c] - p_med), se_prof[c], 1.2, 2.4)
            for c in range(cols)
        ],
        dtype=np.float64,
    )
    dc_weights = np.array(
        [
            _smoothstep_python(abs(prof0[c] - p_med), se_prof[c], 2.0, 2.4)
            for c in range(cols)
        ],
        dtype=np.float64,
    )

    fin_se = np.isfinite(se_prof)
    if np.all((~fin_se) | (weights >= 1.0)):
        return prof0.astype(np.float32)

    fin_tau = tau_col[np.isfinite(tau_col)]
    med_tau = float(np.median(fin_tau)) if len(fin_tau) else np.inf
    rows_rel = _smoothstep_python(float(rows), 1.0, 50.0, 90.0)
    rel_scan = (1.0 - _smoothstep_python(med_tau, 1.0, 1.15, 1.55)) * rows_rel

    med_raw_diff = float(np.median(raw_diff))
    # Approximate inverse high-pass skew scale (1.1592 at sigma = 6 vs first-order
    # weakly skewed f_var / f_skew = 1.1267).
    skew_dc = iterations * (
        med_raw_diff / (0.5 * (f_var + f_skew)) if use_hp else med_raw_diff
    )
    med_se_prof = float(np.median(se_prof[fin_se]))
    frac_nonclear = float(np.sum((1.0 - dc_weights)[fin_se])) / cols
    w_unc = _smoothstep_python(frac_nonclear, 1.0, 0.77, 0.85)
    w_sk = _smoothstep_python(abs(skew_dc), med_se_prof, 0.45, 0.85)
    dc_remove = rel_scan * w_unc * w_sk * skew_dc

    ac_scale = f_std if use_hp else 1.0
    rel_col = rel_scan * np.array(
        [
            0.0
            if (not fin_se[c] or not np.isfinite(tau_col[c]))
            else (1.0 - _smoothstep_python(tau_col[c], 1.0, 1.15, 1.75))
            for c in range(cols)
        ],
        dtype=np.float64,
    )
    excess_ac = _propagate_1d_python(
        rel_col * (raw_diff - med_raw_diff) / ac_scale, iterations
    )

    restore = np.zeros(cols, dtype=np.float64)
    for c in range(cols):
        if fin_se[c] and weights[c] < 1.0:
            restore[c] = dc_remove + 0.75 * (1.0 - weights[c]) * excess_ac[c]

    return (prof0 - restore).astype(np.float32)


class TestStreakProfileRustVsPython:
    """Compare Rust and Python implementations of estimate_streak_profile."""

    def test_unrestricted_matches_independent_python_reference(self):
        """Unrestricted streak profile matches independent scipy implementation."""
        rng = np.random.default_rng(1234)
        sino64 = np.full((96, 128), 0.4, dtype=np.float64)
        sino64[24:-24, 36:-36] += rng.normal(0.0, 0.08, size=(48, 56))
        sino64[:, [54, 74]] += [0.15, -0.11]
        sino32 = sino64.astype(np.float32)

        for iterations in (1, 2):
            py_ref = estimate_streak_profile_unrestricted_python(
                sino64, sigma_smooth=3.0, iterations=iterations
            )
            rust64 = bm3d_rust.estimate_streak_profile_rust_f64(
                sino64, 3.0, iterations, shrink_by_significance=False
            )
            rust32 = bm3d_rust.estimate_streak_profile_rust(
                sino32, 3.0, iterations, shrink_by_significance=False
            )
            np.testing.assert_allclose(rust64[36:-36], py_ref[36:-36], atol=1e-12)
            np.testing.assert_allclose(rust32[36:-36], py_ref[36:-36], atol=1e-5)
            np.testing.assert_allclose(rust64, py_ref, atol=1e-3)

    def test_uniform_image(self):
        """Uniform image should produce near-zero profile in both implementations."""
        sinogram = np.full((32, 64), 0.5, dtype=np.float32)

        py_result = estimate_streak_profile_python(
            sinogram, sigma_smooth=3.0, iterations=3
        )
        rust_result = bm3d_rust.estimate_streak_profile_rust(sinogram, 3.0, 3)

        assert np.allclose(py_result, 0.0, atol=1e-5), (
            f"Python result not near zero: max={np.max(np.abs(py_result))}"
        )
        assert np.allclose(rust_result, 0.0, atol=1e-5), (
            f"Rust result not near zero: max={np.max(np.abs(rust_result))}"
        )

    def test_vertical_stripe_detection(self):
        """Both implementations should detect a vertical stripe at the same location."""
        sinogram = np.zeros((64, 128), dtype=np.float32)
        sinogram[:, 50] = 1.0

        py_result = estimate_streak_profile_python(
            sinogram, sigma_smooth=3.0, iterations=3
        )
        rust_result = bm3d_rust.estimate_streak_profile_rust(sinogram, 3.0, 3)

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
        sinogram[:, 20] = 0.3
        sinogram[:, 60] = 1.0
        sinogram[:, 100] = 0.6

        py_result = estimate_streak_profile_python(
            sinogram, sigma_smooth=3.0, iterations=3
        )
        rust_result = bm3d_rust.estimate_streak_profile_rust(sinogram, 3.0, 3)

        assert py_result[60] > py_result[20]
        assert py_result[60] > py_result[100]
        assert rust_result[60] > rust_result[20]
        assert rust_result[60] > rust_result[100]

    def test_output_shape(self):
        """Output shape should match input width for both implementations."""
        for shape in [(32, 64), (64, 128), (100, 200)]:
            sinogram = np.random.rand(*shape).astype(np.float32)

            py_result = estimate_streak_profile_python(
                sinogram, sigma_smooth=3.0, iterations=2
            )
            rust_result = bm3d_rust.estimate_streak_profile_rust(sinogram, 3.0, 2)

            assert py_result.shape == (shape[1],)
            assert rust_result.shape == (shape[1],)

    def test_horizontal_structure_ignored(self):
        """Horizontal structures should not create column-specific streaks."""
        sinogram = np.zeros((64, 64), dtype=np.float32)
        sinogram[32, :] = 1.0

        py_result = estimate_streak_profile_python(
            sinogram, sigma_smooth=3.0, iterations=3
        )
        rust_result = bm3d_rust.estimate_streak_profile_rust(sinogram, 3.0, 3)

        assert np.std(py_result) < 0.1
        assert np.std(rust_result) < 0.1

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

            assert py_result[30] > 0
            assert rust_result[30] > 0

    def test_different_sigma_smooth(self):
        """Both implementations should handle different sigma values."""
        sinogram = np.zeros((32, 64), dtype=np.float32)
        sinogram[:, 30] = 1.0

        for sigma in [1.0, 3.0, 5.0, 10.0]:
            py_result = estimate_streak_profile_python(
                sinogram, sigma_smooth=sigma, iterations=3
            )
            rust_result = bm3d_rust.estimate_streak_profile_rust(sinogram, sigma, 3)

            assert np.max(py_result) > 0
            assert np.max(rust_result) > 0

    def test_numerical_equivalence_to_python_reference(self):
        """Rust significance-gated profile matches the Python reference."""
        rng = np.random.default_rng(42)
        sinogram = (rng.uniform(0.0, 0.1, size=(64, 64))).astype(np.float32)
        sinogram[:, 32] += 0.5

        py_result = estimate_streak_profile_python(
            sinogram, sigma_smooth=3.0, iterations=2
        )
        rust_result = bm3d_rust.estimate_streak_profile_rust(sinogram, 3.0, 2)

        np.testing.assert_allclose(rust_result, py_result, atol=2e-5)


class TestStreakProfileRustEdgeCases:
    """Test edge cases for the Rust implementation."""

    def test_small_image(self):
        sinogram = np.random.rand(4, 8).astype(np.float32)
        result = bm3d_rust.estimate_streak_profile_rust(sinogram, 1.0, 1)
        assert result.shape == (8,)

    def test_narrow_image(self):
        sinogram = np.random.rand(100, 10).astype(np.float32)
        result = bm3d_rust.estimate_streak_profile_rust(sinogram, 2.0, 2)
        assert result.shape == (10,)

    def test_wide_image(self):
        sinogram = np.random.rand(10, 200).astype(np.float32)
        result = bm3d_rust.estimate_streak_profile_rust(sinogram, 2.0, 2)
        assert result.shape == (200,)

    def test_single_and_two_rows_never_subtract_nonzero_medians(self):
        for rows in (1, 2):
            sinogram = np.zeros((rows, 32), dtype=np.float32)
            sinogram[:, 10] = 0.4
            if rows == 2:
                sinogram[1, 10] = 0.45
            result = bm3d_rust.estimate_streak_profile_rust(sinogram, 3.0, 2)
            assert result.shape == (32,)
            assert np.all(result == 0.0)
            prof, rest = bm3d_rust.estimate_streak_profile_and_restore_rust(
                sinogram, 3.0, 2
            )
            assert np.array_equal(prof, rest)

    def test_zero_sigma(self):
        sinogram = np.random.rand(16, 16).astype(np.float32)
        result = bm3d_rust.estimate_streak_profile_rust(sinogram, 0.0, 2)
        assert result.shape == (16,)

    def test_contiguous_array(self):
        sinogram = np.random.rand(64, 128).astype(np.float32)
        sinogram_view = sinogram[::2, ::2]
        assert not sinogram_view.flags["C_CONTIGUOUS"]
        sinogram_copy = np.ascontiguousarray(sinogram_view)
        result = bm3d_rust.estimate_streak_profile_rust(sinogram_copy, 2.0, 2)
        assert result.shape == (64,)


def test_clear_stripes_match_unrestricted_bit_for_bit():
    for dtype, estimate, estimate_pair in (
        (
            np.float32,
            bm3d_rust.estimate_streak_profile_rust,
            bm3d_rust.estimate_streak_profile_and_restore_rust,
        ),
        (
            np.float64,
            bm3d_rust.estimate_streak_profile_rust_f64,
            bm3d_rust.estimate_streak_profile_and_restore_rust_f64,
        ),
    ):
        x = np.zeros((64, 65), dtype=dtype)
        x[:, [20, 44]] = [0.25, -0.18]
        gated = estimate(x, 3.0, 2)
        unres = estimate(x, 3.0, 2, shrink_by_significance=False)
        prof, rest = estimate_pair(x, 3.0, 2)
        assert np.array_equal(gated, unres)
        assert np.array_equal(prof, unres)
        assert np.all(rest == 0.0)


def test_compute_streak_sigma_map_precision_parity():
    rng = np.random.default_rng(19)
    img64 = rng.exponential(scale=0.12, size=(128, 64))
    img64[:, 20] += 0.40
    img32 = img64.astype(np.float32)

    smap32 = bm3d_rust.compute_streak_sigma_map_rust(img32, 20.0, 1.1)
    smap64 = bm3d_rust.compute_streak_sigma_map_rust_f64(img64, 20.0, 1.1)
    raw64 = bm3d_rust.compute_streak_sigma_map_rust_f64(
        img64, 20.0, 1.1, shrink_by_significance=False
    )
    shr32 = bm3d_rust.compute_streak_sigma_map_rust(
        img32, 20.0, 1.1, shrink_by_significance=True
    )
    shr64 = bm3d_rust.compute_streak_sigma_map_rust_f64(
        img64, 20.0, 1.1, shrink_by_significance=True
    )

    assert smap32.shape == (1, 64)
    assert smap64.shape == (1, 64)
    np.testing.assert_allclose(smap32, smap64, atol=1e-5)
    np.testing.assert_allclose(shr32, shr64, atol=1e-5)
    assert np.array_equal(smap64, raw64)
    assert not np.array_equal(shr64, raw64)
    assert float(shr64[0, 20]) > 0.08

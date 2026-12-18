"""Single-scale stack reference sharing the Rust profile, noise and filtering helpers."""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from bm3dornl import bm3d_rust


def stack_reference(
    stack,
    mode="streak",
    *,
    sigma_random=0.0,
    patch_size=8,
    step_size=4,
    search_window=24,
    max_matches=16,
    threshold=2.7,
    streak_sigma_smooth=3.0,
    streak_iterations=2,
    sigma_map_smoothing=20.0,
    streak_sigma_scale=1.1,
    psd_width=0.6,
    sigma_map=None,
    search_step=None,
):
    """Filter each plane with stack-wide normalization and explicit kernel inputs."""
    dtype = stack.dtype
    suffix = "_f64" if dtype == np.float64 else ""
    profile = getattr(bm3d_rust, "estimate_streak_profile_rust" + suffix)
    profile_pair = getattr(
        bm3d_rust, "estimate_streak_profile_and_restore_rust" + suffix
    )
    estimate = getattr(bm3d_rust, "estimate_noise_sigma_rust" + suffix)
    hard = getattr(bm3d_rust, "bm3d_hard_thresholding_stack" + suffix)
    wiener = getattr(bm3d_rust, "bm3d_wiener_filtering_stack" + suffix)
    low, high = float(stack.min()), float(stack.max())
    data = stack.copy()
    if high > low:
        data = (data - low) / (high - low)
    psd = np.zeros((1, 1), dtype=dtype)
    if mode == "streak":
        freq = np.arange(patch_size)
        distance = np.minimum(freq, patch_size - freq)
        weights = np.exp(-0.5 * (distance / psd_width) ** 2)
        psd = np.tile(weights[:, None], (1, patch_size)).astype(dtype)
    geometry = dict(
        patch_size=patch_size,
        step_size=step_size,
        search_window=search_window,
        max_matches=max_matches,
        search_step=search_step or (1 if mode == "generic" else step_size),
    )
    result = np.empty_like(data)
    for i, plane in enumerate(data):
        if sigma_map is None:
            rough = profile(plane, 5.0, 1, shrink_by_significance=False)
            noise = np.abs(rough - gaussian_filter1d(rough, sigma_map_smoothing))
            local_map = np.tile(noise * streak_sigma_scale, (1, plane.shape[0], 1))
        elif sigma_map.shape == (1, 1, 1):
            local_map = sigma_map
        else:
            local_map = sigma_map[i : i + 1]
        restore = None
        if mode == "streak" and plane.shape[0] > 2:
            unrestricted, restore = profile_pair(
                plane, streak_sigma_smooth, streak_iterations
            )
            plane -= unrestricted
        sigma = dtype.type(sigma_random)
        if sigma <= dtype.type(1e-6):
            sigma = estimate(plane)
        noisy = plane[None]
        pilot = hard(noisy, noisy, psd, local_map, sigma, threshold, **geometry)
        result[i] = wiener(noisy, pilot, psd, local_map, sigma, **geometry)[0]
        if restore is not None and high > low:
            cols = np.flatnonzero(restore)
            result[i][:, cols] += restore[None, cols]
    if high > low:
        result = result * (high - low) + low
    return result


def assert_stack_reference(actual, expected, smoothing=20.0):
    """Check float32 bits and bound double-precision rounding in normalized data."""
    if expected.dtype == np.float32:
        assert actual.tobytes() == expected.tobytes()
    else:
        # Scalar and vector exponentials and multiply-adds can round differently per Gaussian tap.
        taps = 2 * int(4 * smoothing + 0.5) + 1
        np.testing.assert_allclose(
            actual, expected, rtol=0, atol=taps * np.finfo(np.float64).eps
        )

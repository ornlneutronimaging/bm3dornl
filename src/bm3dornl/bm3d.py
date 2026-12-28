#!/usr/bin/env python3
"""Denoising functions using Rust backend."""

import numpy as np
from . import bm3d_rust
from .bm3d_rust import estimate_streak_profile_rust

DEFAULT_SINGLE_SCALE_THRESHOLD = 2.7
AUTO_SIGMA_MAX = np.float32(1e-6)


def estimate_streak_profile(sinogram, sigma_smooth=3.0, iterations=3):
    """
    Estimate the vertical streak profile iteratively.

    The profile reduces weak column corrections according to uncertainty
    across views. Offsets clearly above their angular standard error retain
    the full smoothed column-median estimate. With one or two views, the
    profile is zero.

    Parameters
    ----------
    sinogram : np.ndarray
        Two-dimensional sinogram. Values are converted to contiguous float32.
    sigma_smooth : float
        Sigma for vertical Gaussian smoothing (default 3.0).
    iterations : int
        Number of refinement iterations (default 3).

    Returns
    -------
    np.ndarray
        Float32 streak profile of length W.
    """
    # Ensure float32 for Rust compatibility
    sinogram_f32 = np.ascontiguousarray(sinogram, dtype=np.float32)
    return estimate_streak_profile_rust(sinogram_f32, sigma_smooth, iterations)


def bm3d_ring_artifact_removal(
    sinogram: np.ndarray,
    mode: str = "streak",
    sigma_random: float = 0.0,
    patch_size: int = 8,
    step_size: int = 4,
    search_window: int = 24,
    max_matches: int = 16,
    batch_size: int = 32,
    threshold: float | None = None,
    streak_sigma_smooth: float = 3.0,
    streak_iterations: int = 2,
    sigma_map_smoothing: float = 20.0,
    streak_sigma_scale: float = 1.1,
    psd_width: float = 0.6,
    sigma_map: np.ndarray | None = None,
    multiscale: bool = False,
    num_scales: int | None = None,
    filter_strength: float = 1.0,
    debin_iterations: int = 30,
    log_domain_input: bool = False,
    progress=False,
    search_step: int | None = None,
) -> np.ndarray:
    """Remove ring artifacts (streaks) from a sinogram or a stack of sinograms.

    BM3D means block-matching and three-dimensional filtering. This function
    supports a two-dimensional sinogram or a three-dimensional stack.

    A two-dimensional input runs entirely in Rust. Python batches a
    three-dimensional input across Rust kernels. Values are converted to
    contiguous float32 before Rust processing. Integers above 2**24 in
    magnitude are rounded to the nearest float32 value.

    NaN marks missing pixels. They are filled from valid views of the same column,
    or from neighboring columns, before filtering and are NaN again in the result.
    A single-scale stack takes its range from the valid pixels.

    Parameters
    ----------
    sinogram : np.ndarray
        Input with shape ``(H, W)`` or ``(N, H, W)``.
    mode : str, optional
        Case-insensitive. ``"streak"`` (default) subtracts a column profile
        before BM3D. Single-scale processing reduces weak corrections after
        Wiener filtering and skips subtraction for one or two views.
        ``"generic"`` handles white noise. ``"fourier_svd"`` applies Fourier-SVD
        then BM3D per image.
    sigma_random : float, optional
        Random-noise standard deviation. Values at or below 1e-6 estimate it
        from each sinogram; the estimate is the column-to-column streak
        amplitude, which suits streak removal and is too low to denoise white
        noise in ``"generic"`` mode. For single-scale processing a larger
        value is in units of the data range (max - min). Generic and streak
        stacks use the whole stack range. Fourier-SVD uses each image's range.
        This also denoises the sinogram itself. A value above the true noise
        level removes sample detail. For multiscale it
        is in the units of the log-domain data and sets the streak-detection
        thresholds; when multiscale runs with zero scales it is used as in
        single-scale processing, on the log-domain data. Default: 0.0.
    patch_size : int, optional
        Patch size for block matching. Default: 8.
    step_size : int, optional
        Stride between reference patches. It must not exceed ``patch_size``.
        Default: 4.
    search_window : int, optional
        Positive block-matching search window. Default: 24.
    max_matches : int, optional
        Maximum similar patches in each group. Default: 16.
    batch_size : int, optional
        Positive chunk size for single-scale generic and streak stacks.
        Other stack modes process one slice at a time. The default is 32.
    threshold : float | None, optional
        Nonnegative hard-threshold coefficient. ``None`` uses 2.7 for single-scale BM3D.
        It uses 3.5 for multiscale BM3D.
    streak_sigma_smooth : float, optional
        Gaussian smoothing width for streak estimation. Default: 3.0.
    streak_iterations : int, optional
        Streak-estimation iterations. Default: 2.
    sigma_map_smoothing : float, optional
        Smoothing width for the local noise map. A single-scale generic or
        streak stack without an explicit map requires a finite positive width.
        Default: 20.0.
    streak_sigma_scale : float, optional
        Multiplier for the streak noise estimate. Default: 1.1.
    psd_width : float, optional
        Gaussian width for the power spectral density (PSD) model. PSD
        describes noise power across frequencies. Default: 0.6.
    sigma_map : np.ndarray | None, optional
        Single-scale streak map of shape ``(N, H, W)`` or ``(N, 1, W)``.
        ``(1, 1, 1)`` disables it. Generic stacks validate shape. Multiscale
        and Fourier-SVD ignore it. ``None`` estimates the map per slice.
    multiscale : bool, optional
        Enable experimental multiscale processing. It reduces narrow stripes,
        and wider ones in some scenes. Wide bands can stay. Default: ``False``.
    num_scales : int | None, optional
        Override the multiscale depth. ``None`` selects
        ``min(3, max(0, floor(log2(width / 40))))``.
    filter_strength : float, optional
        Multiscale filtering multiplier. Default: 1.0.
    log_domain_input : bool, optional
        Set ``True`` when multiscale input already contains logarithmic
        attenuation values. This skips the internal logarithm and exponential.
    debin_iterations : int, optional
        Iterations used to expand each binned correction to its original width.
        Default: 30.
    progress : bool or callable, optional
        Progress reporting for stack processing. ``False`` disables reporting.
        ``True`` displays a tqdm progress bar. Install it with the ``progress``
        extra. A callable receives ``(current, total)`` after each slice.
        Two-dimensional processing ignores this option. Default: ``False``.
    search_step : int | None, optional
        Stride between candidate positions in the block-matching search.
        ``None`` uses 1 (every position) in ``"generic"`` mode and
        ``step_size`` in the other modes, including multiscale.
        Default: ``None``.

    Returns
    -------
    np.ndarray
        Denoised data with the input shape. Single-scale generic and streak
        stacks keep a floating-point input dtype. All other results, including
        those of integer and boolean stacks, are float32.

    Raises
    ------
    TypeError
        If mode is not a str.
    ValueError
        For unsupported modes, multiscale outside streak mode, invalid map
        shape, negative sigma_random or threshold, zero step_size, search_step
        or search_window, or step_size above patch_size. Stack batch_size and
        sigma_map_smoothing for estimated stack maps must be positive.
    """
    if not isinstance(mode, str):
        raise TypeError(f"mode must be a str, got {type(mode).__name__}")
    mode_arg = mode
    mode = mode.lower()

    if not sigma_random >= 0:
        raise ValueError("sigma_random must be >= 0")

    # Validate multiscale + mode combination
    if multiscale and mode != "streak":
        raise ValueError(
            f"multiscale=True only supports mode='streak', got mode='{mode_arg}'"
        )

    is_stack = sinogram.ndim == 3
    fourier = mode in ("fourier_svd", "fouriersvd")
    if is_stack:
        if batch_size <= 0:
            raise ValueError("batch_size must be > 0 for stacks")
        if mode not in ("streak", "generic") and not fourier:
            raise ValueError(
                f"Invalid stack mode {mode_arg!r}. Expected 'streak', 'generic' or 'fourier_svd'."
            )

    def filter_image(image):
        sinogram_f32 = np.ascontiguousarray(image, dtype=np.float32)
        missing = np.isnan(sinogram_f32)
        if missing.any():
            output = filter_image(bm3d_rust.fill_nan_rust(sinogram_f32))
            output[missing] = np.nan
            return output
        if multiscale:
            return bm3d_rust.multiscale_bm3d_streak_removal_2d(
                sinogram_f32,
                num_scales=num_scales,
                filter_strength=filter_strength,
                threshold=threshold,
                debin_iterations=debin_iterations,
                patch_size=patch_size,
                step_size=step_size,
                search_window=search_window,
                max_matches=max_matches,
                sigma_random=float(sigma_random),
                log_domain_input=log_domain_input,
                search_step=search_step,
            )
        else:
            # Single-scale BM3D
            return bm3d_rust.bm3d_ring_artifact_removal_2d(
                sinogram_f32,
                mode,
                sigma_random=float(sigma_random),
                patch_size=patch_size,
                step_size=step_size,
                search_window=search_window,
                max_matches=max_matches,
                threshold=threshold,
                streak_sigma_smooth=streak_sigma_smooth,
                streak_iterations=streak_iterations,
                sigma_map_smoothing=sigma_map_smoothing,
                streak_sigma_scale=streak_sigma_scale,
                psd_width=psd_width,
                search_step=search_step,
            )

    if not is_stack:
        return filter_image(sinogram)

    # Resolve progress callback for 3D processing
    _progress_cb = None
    _progress_bar = None
    if progress is True:
        try:
            from tqdm.auto import tqdm
        except ImportError:
            raise ImportError(
                "tqdm is required for progress=True. "
                "Install it with: pip install tqdm  (or: pip install bm3dornl[progress])"
            )
        # tqdm bar will be created when total is known
        _use_tqdm = True
    elif callable(progress):
        _progress_cb = progress
        _use_tqdm = False
    elif progress is not False:
        raise TypeError(
            f"Unsupported value for 'progress': {progress!r}. "
            "Expected True, False, or a callable."
        )
    else:
        _use_tqdm = False

    if multiscale or fourier:
        n_slices = sinogram.shape[0]
        output_result = np.empty_like(sinogram, dtype=np.float32)

        if _use_tqdm:
            label = "BM3D multiscale" if multiscale else "BM3D Fourier-SVD"
            _progress_bar = tqdm(total=n_slices, desc=label, unit="slice")

        try:
            for i in range(n_slices):
                output_result[i] = filter_image(sinogram[i])
                if _progress_bar is not None:
                    _progress_bar.update(1)
                elif _progress_cb is not None:
                    _progress_cb(i + 1, n_slices)
        finally:
            if _progress_bar is not None:
                _progress_bar.close()
        return output_result

    if search_step is None:
        search_step = 1 if mode == "generic" else step_size

    # 1. Global Stats (Min/Max)
    d_min = sinogram.min()
    d_max = sinogram.max()
    has_nan = np.isnan(d_min)
    if has_nan:
        d_min = np.fmin.reduce(sinogram, axis=None)
        d_max = np.fmax.reduce(sinogram, axis=None)
    output_dtype = sinogram.dtype
    if output_dtype.kind in "biu":
        output_dtype = np.dtype(np.float32)
        # Bounds must round like the pixels, which integers above 2**24 do.
        d_min, d_max = np.float32(d_min), np.float32(d_max)
    d_min, d_max = float(d_min), float(d_max)

    if mode == "streak" and psd_width <= 0:
        raise ValueError("psd_width must be > 0")

    # Output allocation
    output_result = np.empty_like(sinogram, dtype=output_dtype)

    n_slices = sinogram.shape[0]

    # Validate sigma_map if provided (before creating progress bar)
    sigma_map_full = None
    map_is_off = False
    if sigma_map is not None:
        sigma_map_full = np.ascontiguousarray(sigma_map, dtype=np.float32)
        if sigma_map_full.ndim != 3:
            raise ValueError("sigma_map must be 3D for stack input")
        map_is_off = sigma_map_full.shape == (1, 1, 1)
        stack_shape = sinogram.shape
        allowed = [stack_shape, (stack_shape[0], 1, stack_shape[2])]
        if not map_is_off and sigma_map_full.shape not in allowed:
            raise ValueError(
                f"sigma_map must have shape {allowed[0]}, {allowed[1]} or (1, 1, 1), "
                f"got {sigma_map_full.shape}"
            )

    # Create tqdm bar for batch path (after validation)
    if _use_tqdm:
        _progress_bar = tqdm(total=n_slices, desc="BM3D", unit="slice")

    try:
        for i in range(0, n_slices, batch_size):
            end = min(i + batch_size, n_slices)
            chunk_map = sigma_map_full
            if chunk_map is not None and not map_is_off:
                chunk_map = chunk_map[i:end]

            callback = None
            if _progress_bar is not None:

                def callback(done, total):
                    _progress_bar.update(1)
            elif _progress_cb is not None:

                def callback(done, total, start=i):
                    _progress_cb(start + done, n_slices)

            chunk = np.ascontiguousarray(sinogram[i:end], dtype=np.float32)
            if has_nan:
                missing = np.isnan(chunk)
                chunk = np.stack([bm3d_rust.fill_nan_rust(image) for image in chunk])

            output_result[i:end] = bm3d_rust.filter_stack(
                chunk,
                (d_min, d_max),
                mode == "streak",
                sigma_random=sigma_random,
                patch_size=patch_size,
                step_size=step_size,
                search_window=search_window,
                max_matches=max_matches,
                threshold=threshold,
                streak_sigma_smooth=streak_sigma_smooth,
                streak_iterations=streak_iterations,
                sigma_map_smoothing=sigma_map_smoothing,
                streak_sigma_scale=streak_sigma_scale,
                psd_width=psd_width,
                search_step=search_step,
                sigma_map=chunk_map,
                progress_callback=callback,
            )
            if has_nan:
                output_result[i:end][missing] = np.nan
    finally:
        if _progress_bar is not None:
            _progress_bar.close()
    return output_result

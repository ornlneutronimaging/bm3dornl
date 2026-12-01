#!/usr/bin/env python3
"""Denoising functions using Rust backend."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from . import bm3d_rust
from .bm3d_rust import estimate_streak_profile_rust

DEFAULT_SINGLE_SCALE_THRESHOLD = 2.7
# sigma_random at or below this value, in float32, is estimated from the data.
AUTO_SIGMA_MAX = np.float32(1e-6)


def estimate_streak_profile(sinogram, sigma_smooth=3.0, iterations=3):
    """
    Estimate the vertical streak profile iteratively.

    This is a wrapper that calls the Rust implementation.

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
    contiguous float32 before Rust processing.

    Parameters
    ----------
    sinogram : np.ndarray
        Input with shape ``(H, W)`` or ``(N, H, W)``.
    mode : str, optional
        Use ``"generic"`` for white noise. Use ``"streak"`` to estimate and
        subtract a vertical streak profile before BM3D. Case-insensitive.
        Default: ``"streak"``.
    sigma_random : float, optional
        Random-noise standard deviation. Values at or below 1e-6 estimate it
        from each sinogram; the estimate is the column-to-column streak
        amplitude, which suits streak removal and is too low to denoise white
        noise in ``"generic"`` mode. For single-scale processing a larger
        value is in units of the data range (max - min, of the whole stack
        for 3D input); it also denoises the sinogram itself, and a value
        above the true noise level removes sample detail. For multiscale it
        is in the units of the log-domain data and sets the streak-detection
        thresholds; when multiscale runs with zero scales it is used as in
        single-scale processing, on the log-domain data. Default: 0.0.
    patch_size : int, optional
        Patch size for block matching. Default: 8.
    step_size : int, optional
        Stride between reference patches. It must not exceed ``patch_size``.
        Default: 4.
    search_window : int, optional
        Block-matching search window. Default: 24.
    max_matches : int, optional
        Maximum similar patches in each group. Default: 16.
    batch_size : int, optional
        Stack slices processed together. Default: 32.
    threshold : float | None, optional
        Hard-threshold coefficient. ``None`` uses 2.7 for single-scale BM3D.
        It uses 3.5 for multiscale BM3D.
    streak_sigma_smooth : float, optional
        Gaussian smoothing width for streak estimation. Default: 3.0.
    streak_iterations : int, optional
        Streak-estimation iterations. Default: 2.
    sigma_map_smoothing : float, optional
        Smoothing width for the local noise map. Default: 20.0.
    streak_sigma_scale : float, optional
        Multiplier for the streak noise estimate. Default: 1.1.
    psd_width : float, optional
        Gaussian width for the power spectral density (PSD) model. PSD
        describes noise power across frequencies. Default: 0.6.
    sigma_map : np.ndarray | None, optional
        Map of local streak-noise estimates for single-scale stack
        processing, of shape ``(N, H, W)`` or ``(N, 1, W)``. Shape
        ``(1, 1, 1)`` turns the local map off for every slice. Multiscale
        ignores it. Default: ``None``, computed from each slice.
    multiscale : bool, optional
        Enable multiscale processing for wide streaks. Default: ``False``.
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
        Denoised data with the input shape. Two-dimensional and multiscale
        results use float32. Three-dimensional single-scale results use the
        input dtype.

    Raises
    ------
    TypeError
        If mode is not a str.
    ValueError
        If multiscale=True with mode other than "streak", if step_size is 0
        or exceeds patch_size, if search_step is 0, or if sigma_random is
        negative, or if sigma_map has the wrong shape.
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

    # Check Dimension
    is_stack = sinogram.ndim == 3

    if not is_stack:
        # =====================================================================
        # 2D Case: Rust implementation
        # =====================================================================
        sinogram_f32 = np.ascontiguousarray(sinogram, dtype=np.float32)

        if multiscale:
            # Multi-scale BM3D (streak mode only, validated above)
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

    # =========================================================================
    # 3D Case: Python-orchestrated batch processing
    # =========================================================================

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

    # Handle 3D + multiscale: process slice-by-slice
    if multiscale:
        n_slices = sinogram.shape[0]
        output_result = np.empty_like(sinogram, dtype=np.float32)

        if _use_tqdm:
            _progress_bar = tqdm(total=n_slices, desc="BM3D multiscale", unit="slice")

        try:
            for i in range(n_slices):
                slice_f32 = np.ascontiguousarray(sinogram[i], dtype=np.float32)
                output_result[i] = bm3d_rust.multiscale_bm3d_streak_removal_2d(
                    slice_f32,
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
    d_min = float(sinogram.min())
    d_max = float(sinogram.max())

    # --- Spatially Adaptive BM3D Setup Helpers ---
    def compute_slice_map(slice_img):
        streak_profile_rough = estimate_streak_profile(
            slice_img, sigma_smooth=5.0, iterations=1
        )
        profile_smooth = gaussian_filter1d(streak_profile_rough, sigma_map_smoothing)
        streak_signal = streak_profile_rough - profile_smooth
        sigma_streak_1d = np.abs(streak_signal).astype(np.float32)
        return np.tile(sigma_streak_1d * streak_sigma_scale, (slice_img.shape[0], 1))

    # Prepare PSD (Shared)
    sigma_psd = np.zeros((1, 1), dtype=np.float32)
    if mode == "streak" and patch_size > 0:
        if psd_width <= 0:
            raise ValueError("psd_width must be > 0")
        sigma_psd = np.zeros((patch_size, patch_size), dtype=np.float32)
        y_coords = np.arange(patch_size)
        freq_dist = np.minimum(y_coords, patch_size - y_coords)
        psd_profile = np.exp(-0.5 * (freq_dist / psd_width) ** 2)
        for x in range(patch_size):
            sigma_psd[:, x] = psd_profile
        sigma_psd = sigma_psd.astype(np.float32)

    # Output allocation
    output_result = np.empty_like(sinogram)

    n_slices = sinogram.shape[0]

    # Validate sigma_map if provided (before creating progress bar)
    sigma_map_full = None
    map_is_off = False
    auto_sigma = np.float32(sigma_random) <= AUTO_SIGMA_MAX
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

    def denoise_chunk(z, sigma_map_chunk, sigma, first_slice):
        """Run both BM3D passes on `z` at one sigma; `first_slice` is its stack index."""
        yhat_ht = bm3d_rust.bm3d_hard_thresholding_stack(
            z,
            z,
            sigma_psd,
            sigma_map_chunk,
            sigma,
            DEFAULT_SINGLE_SCALE_THRESHOLD if threshold is None else threshold,
            patch_size,
            step_size,
            search_window,
            max_matches,
            search_step=search_step,
        )

        rust_cb = None
        if _progress_bar is not None:

            def rust_cb(current, total, _bar=_progress_bar):
                _bar.update(1)
        elif _progress_cb is not None:

            def rust_cb(current, total, _cb=_progress_cb, _bs=first_slice, _n=n_slices):
                _cb(_bs + current, _n)

        return bm3d_rust.bm3d_wiener_filtering_stack(
            z,
            yhat_ht,
            sigma_psd,
            sigma_map_chunk,
            sigma,
            patch_size,
            step_size,
            search_window,
            max_matches,
            progress_callback=rust_cb,
            search_step=search_step,
        )

    # Process in batches to control memory usage
    try:
        for i in range(0, n_slices, batch_size):
            end = min(i + batch_size, n_slices)

            # 1. Extract and Normalize Chunk
            chunk = sinogram[i:end].astype(np.float32)

            z_chunk = chunk
            # Normalize
            if d_max > d_min:
                z_chunk = (chunk - d_min) / (d_max - d_min)

            # 2. Sigma Map Chunk
            if sigma_map_full is not None:
                chunk_map = sigma_map_full if map_is_off else sigma_map_full[i:end]
            else:
                # Compute per slice
                c_n, c_h, c_w = z_chunk.shape
                chunk_map = np.zeros((c_n, c_h, c_w), dtype=np.float32)
                for k in range(c_n):
                    chunk_map[k] = compute_slice_map(z_chunk[k])

            chunk_map = np.ascontiguousarray(chunk_map, dtype=np.float32)

            # 3. Streak Pre-Subtraction
            if mode == "streak":
                for k in range(z_chunk.shape[0]):
                    prof = estimate_streak_profile(
                        z_chunk[k],
                        sigma_smooth=streak_sigma_smooth,
                        iterations=streak_iterations,
                    )
                    corr = np.tile(prof, (z_chunk[k].shape[0], 1))
                    z_chunk[k] -= corr

            # 4. Run Rust Stack Processing
            if auto_sigma:
                yhat_final_chunk = np.empty_like(z_chunk)
                for k in range(z_chunk.shape[0]):
                    slice_k = np.ascontiguousarray(z_chunk[k : k + 1])
                    sigma_k = float(bm3d_rust.estimate_noise_sigma_rust(slice_k[0]))
                    map_k = chunk_map if map_is_off else chunk_map[k : k + 1]
                    result = denoise_chunk(slice_k, map_k, sigma_k, i + k)
                    yhat_final_chunk[k] = result[0]
            else:
                yhat_final_chunk = denoise_chunk(z_chunk, chunk_map, sigma_random, i)

            # 5. Denormalize and Store
            if d_max > d_min:
                yhat_final_chunk = yhat_final_chunk * (d_max - d_min) + d_min

            output_result[i:end] = yhat_final_chunk

            # Clean up large temps
            del z_chunk
            del chunk_map
            del yhat_final_chunk
    finally:
        if _progress_bar is not None:
            _progress_bar.close()
    return output_result

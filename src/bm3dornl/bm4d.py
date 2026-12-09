"""Volumetric denoising for additive white Gaussian noise."""

from operator import index

import numpy as np

from . import bm3d_rust


def bm4d_denoise(
    volume,
    sigma=None,
    profile="normal",
    cube_size=None,
    step_size=3,
    search_window=11,
    max_matches=None,
    threshold=None,
    signal_range=None,
    slab_depth=None,
    precision="float32",
    progress=False,
):
    """Denoise a 3D volume by matching and filtering cubes with CPU BM4D.

    Parameters
    ----------
    volume : array_like
        Finite real intensities on a 3D grid. Each axis must fit the largest
        cube used by the selected profile.
    sigma : float or None
        White-noise standard deviation in data units. None or zero estimates
        sigma from the volume. A zero estimate leaves the volume unchanged.
    profile : {"normal", "modified"}
        Selects the stage defaults from Table I of Maggioni et al. (2013).
    cube_size : int or None
        Cube edge length for both stages, a power of two. None uses 4 for
        both normal stages and 4 and 5 for the modified stages.
    step_size : int
        Reference cube spacing, from 1 through the smallest stage cube size.
    search_window : int
        Positive odd edge length of the search cube.
    max_matches : int or None
        Positive cap on group size. None uses the selected profile's caps.
    threshold : float or None
        Nonnegative hard-threshold multiplier. None uses the profile default.
    signal_range : float or None
        Positive intensity span in data units, anchored at zero. With None,
        the 1st and 99th percentiles set the normalization endpoints.
        When normalization falls back to the full span, it subtracts the volume minimum.
    slab_depth : int or None
        Positive number of planes per axis-0 slab. None uses 32 planes.
    precision : {"float32", "float64"}
        Floating-point precision of the calculation and returned array.
    progress : bool or callable
        True displays a tqdm progress bar (requires the progress extra).
        A callable receives completed and total reference counts.

    Returns
    -------
    numpy.ndarray
        Denoised volume with the input shape and selected floating dtype.
    """
    if precision == "float32":
        denoise = bm3d_rust.bm4d_denoise_3d
    elif precision == "float64":
        denoise = bm3d_rust.bm4d_denoise_3d_f64
    else:
        raise ValueError("precision must be 'float32' or 'float64'")

    volume = np.asarray(volume)
    if volume.ndim != 3:
        raise ValueError("volume must be 3D")
    if np.iscomplexobj(volume):
        raise ValueError("volume must contain real values")
    volume = volume.astype(precision, copy=False)

    geometry = {
        "cube_size": cube_size,
        "step_size": step_size,
        "search_window": search_window,
        "max_matches": max_matches,
        "slab_depth": slab_depth,
    }
    for name, value in geometry.items():
        if value is None and name in ("cube_size", "max_matches", "slab_depth"):
            continue
        try:
            geometry[name] = index(value)
        except TypeError:
            raise ValueError(f"{name} must be a positive integer") from None
        if geometry[name] <= 0:
            raise ValueError(f"{name} must be a positive integer")

    bar = None
    if progress is True:
        from tqdm.auto import tqdm

        bar = tqdm(desc="BM4D", unit="cube")

        def callback(completed, total):
            bar.total = total
            bar.update(completed - bar.n)

    elif progress is False:
        callback = None
    elif callable(progress):
        callback = progress
    else:
        raise ValueError("progress must be a bool or callable")
    try:
        return denoise(
            volume,
            sigma=sigma,
            profile=profile,
            threshold=threshold,
            signal_range=signal_range,
            progress_callback=callback,
            **geometry,
        )
    finally:
        if bar is not None:
            bar.close()

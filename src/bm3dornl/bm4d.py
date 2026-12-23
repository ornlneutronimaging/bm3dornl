"""Volumetric denoising for additive Gaussian noise."""

import json
import warnings
from concurrent.futures import CancelledError
from decimal import Decimal
from mmap import mmap
from numbers import Real
from operator import index
from os.path import samefile

import numpy as np

from . import bm3d_rust


def _backing_memmap(array):
    """Find the file mapping or confirm that the backing buffer is in memory."""
    mapping = None
    while isinstance(array, (np.ndarray, memoryview)):
        if isinstance(array, np.memmap) and array.filename is not None:
            mapping = array
        array = array.obj if isinstance(array, memoryview) else array.base

    if array is None or isinstance(array, (bytes, bytearray)):
        return None
    if (
        isinstance(array, mmap)
        and mapping is not None
        and array is mapping._mmap
        and not array.closed
    ):
        return mapping
    raise ValueError("cannot establish the backing file of the input or output buffer")


def bm4d_denoise(
    volume,
    sigma=None,
    profile="normal",
    cube_size=None,
    step_size=3,
    search_window=None,
    max_matches=None,
    threshold=None,
    signal_range=None,
    slab_depth=None,
    precision="float32",
    progress=False,
    *,
    out=None,
    cancel=None,
    detail=0.0,
    strength=1.0,
    return_info=False,
    rounded_integers=False,
):
    """Denoise a 3D volume by matching and filtering cubes with CPU BM4D.

    Unless a rounded_integers estimate is accepted, the normal profile can
    first filter and store a 2×
    binned volume if each input axis spans ≥32 voxels, both stage cubes fit
    after binning and each binned plane holds ≥256 disjoint 4×4 blocks.

    Parameters
    ----------
    volume : array_like
        Finite real 3D grid fitting both cubes. Keep input unchanged.
        Memmaps stream by slab. Other inputs may load fully.
        Column detection requires 88 axis-0 planes. A RuntimeWarning
        precedes filtering if available RAM is unknown or appears insufficient.
    sigma : float or None
        Noise SD in data units. None or zero estimates the noise level,
        spatial variation and 3D spectrum, using a scalar Haar white-noise
        estimate for short volumes. Accepted rounded_integers uses a scalar
        white level. A zero estimate returns the input unchanged.

        Compact clusters of about five or more voxels at an existing intensity
        can look like real inclusions and go unfiltered. Supply a positive
        sigma in input units to bypass estimation.

        A positive value means independent noise with equal variance in every
        voxel. Each 2× binned level divides it by √8. A value above the real
        noise can fade small features.
    profile : {"normal", "modified"}
        Selects the stage defaults from Table I of Maggioni et al. (2013).
        For strength-scaled correlated noise SD ≥ 0.08 of the working span,
        the normal profile can soften weak detail near noisy columns
        along axis 0.
    cube_size : int or None
        Power-of-two edge for both stages. None selects 4 and 5 for modified,
        or 4 and 4 for normal. Normal raises the second edge to 5 for
        correlated noise with unscaled SD ≥ 0.14 of the working span in the
        smoother filter.
    step_size : int
        Reference cube spacing, from 1 through the smallest stage cube size.
    search_window : int or None
        Positive odd edge length of the search cube on every level. None uses
        11, and 7 on levels that build a binned guide. The finer filter of a
        positive sigma builds none.
    max_matches : int or None
        Positive group cap. None selects 16 and 32 for normal, raising the
        first cap to 32 at normalized sigma ≥ 0.08 before strength scaling.
        Modified uses 32 twice.
    threshold : float or None
        Nonnegative hard-threshold multiplier. None uses the profile default
        (2.7 for normal, rising to 2.8 when unscaled sigma reaches 0.08
        of the working span, and 2.8 for modified).
    signal_range : float or None
        Positive zero-anchored span (one validation scan). None uses percentiles
        1–99 (up to four float32 or eight float64 scans), falling back to
        minimum–maximum for coincident endpoints or ≤100 voxels.
    slab_depth : int or None
        Positive number of planes per axis-0 slab. None uses 32 planes.
    precision : {"float32", "float64"}
        Floating-point precision of the calculation and returned array.
    progress : bool or callable
        True displays a tqdm progress bar (requires the progress extra).
        A callable receives completed and total reference cube counts
        across scales after initial scans. Exceptions propagate.
    out : numpy.memmap or None
        Writable C- or Fortran-contiguous mapping matching input shape and
        selected dtype. Input backing stores must be identifiable.
        Use separate files and keep paths unchanged.
        Interrupted runs can leave partial output. Call out.flush() to save.
    cancel : callable or None
        Zero-argument predicate checked at slab reads, writes and progress
        updates. Return true to stop.
    detail : float or int
        From 0 (default smoothing) to 1 (more fine detail and more grain).
        Intermediate settings run both filters and weight the finer
        output by detail squared. They need more time and slab memory.
    strength : float
        Finite positive multiplier for estimated noise SD at every frequency
        and scale. Lower values usually smooth less. Above 1, increasing
        strength can leave more noise. A positive sigma requires strength=1.
    return_info : bool
        Include settings and global noise SD before strength or detail scaling.
        Metadata records the working precision and the effective values
        of supplied sigma, strength, threshold and signal_range after rounding
        to that precision.
    rounded_integers : bool
        Use for smooth, noiseless data rounded to integers 0-255. Noisy
        integers can pass without warning and read low or high. With
        automatic sigma, finite values outside that integer grid in working
        precision trigger a RuntimeWarning and ordinary estimation.

    Returns
    -------
    numpy.ndarray or tuple of (numpy.ndarray, dict)
        Denoised volume with the input shape and selected floating dtype.
        Returns out itself when supplied.

        With return_info=True, returns (volume, info) with settings, version,
        method, unscaled sigma in input units and sigma_source (estimated,
        supplied or rounding), plus rounded_integers and any rounding_fallback
        when requested.

        Adaptive options use "auto" alongside effective full-resolution
        settings when filtering runs. To repeat an estimated run, leave
        sigma unset. Supplying a positive recorded SD selects white noise.

        To repeat a rounding run, keep sigma automatic and reuse
        rounded_integers and strength. A positive sigma overrides the
        request without a fallback warning.

    Raises
    ------
    TypeError
        If return_info or rounded_integers is not a Python or NumPy boolean.
    ValueError
        If the input, parameters or output mapping are invalid.
    concurrent.futures.CancelledError
        If cancel requests a stop.
    ImportError
        If progress is True and tqdm is unavailable.

    Examples
    --------
    >>> import numpy as np
    >>> from bm3dornl import bm4d_denoise
    >>> volume, info = bm4d_denoise(np.ones((8, 8, 8)), return_info=True)
    >>> info["sigma"], info["sigma_source"]
    (0.0, 'estimated')
    """
    if not isinstance(return_info, (bool, np.bool_)):
        raise TypeError("return_info must be a bool")
    return_info = bool(return_info)
    if not isinstance(rounded_integers, (bool, np.bool_)):
        raise TypeError("rounded_integers must be a bool")
    rounded_integers = bool(rounded_integers)
    if precision == "float32":
        denoise = bm3d_rust.bm4d_denoise_3d
    elif precision == "float64":
        denoise = bm3d_rust.bm4d_denoise_3d_f64
    else:
        raise ValueError("precision must be 'float32' or 'float64'")

    if isinstance(detail, np.ndarray) and detail.ndim == 0:
        detail = detail[()]
    if (
        isinstance(detail, (bool, np.timedelta64))
        or not isinstance(detail, (Real, Decimal))
        or (isinstance(detail, Decimal) and not detail.is_finite())
        or not 0 <= detail <= 1
    ):
        raise ValueError("detail must be a real number between 0 and 1")
    if isinstance(strength, np.ndarray) and strength.ndim == 0:
        strength = strength[()]
    if (
        isinstance(strength, (bool, np.timedelta64))
        or not isinstance(strength, (Real, Decimal))
        or (isinstance(strength, Decimal) and not strength.is_finite())
        or not 0 < strength <= np.finfo(precision).max.item()
    ):
        raise ValueError(
            "strength must be finite and positive in the selected precision"
        )
    if sigma is not None and sigma > 0 and strength != 1:
        raise ValueError("strength must be 1 with a positive sigma")
    if cancel is not None and not callable(cancel):
        raise ValueError("cancel must be a callable or None")
    if not (progress is True or progress is False or callable(progress)):
        raise ValueError("progress must be a bool or callable")

    def check_cancel():
        if cancel is not None and cancel():
            raise CancelledError("BM4D cancelled")

    check_cancel()
    if np.ma.isMaskedArray(volume):
        raise ValueError("volume must not be a masked array")
    volume = np.asarray(volume)
    if volume.ndim != 3:
        raise ValueError("volume must be 3D")
    if volume.dtype.kind not in "biuf":
        raise ValueError("volume must contain real values")

    geometry = {
        "cube_size": cube_size,
        "step_size": step_size,
        "search_window": search_window,
        "max_matches": max_matches,
        "slab_depth": slab_depth,
    }
    for name, value in geometry.items():
        if value is None and name != "step_size":
            continue
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{name} must be a positive integer")
        try:
            geometry[name] = index(value)
        except TypeError:
            raise ValueError(f"{name} must be a positive integer") from None
        if geometry[name] <= 0:
            raise ValueError(f"{name} must be a positive integer")
        if geometry[name] > np.iinfo(np.uintp).max:
            raise ValueError(f"{name} is too large")

    warning = bm3d_rust.bm4d_memory_warning(
        volume.shape,
        precision,
        profile,
        detail,
        out is None,
        geometry["step_size"],
        sigma,
        bm3d_rust.available_memory(),
        geometry["slab_depth"],
        geometry["search_window"],
        geometry["cube_size"],
        geometry["max_matches"],
        rounded_integers,
    )
    if warning:
        warnings.warn(warning, RuntimeWarning, stacklevel=2)
    if out is None:
        out = np.empty(volume.shape, dtype=precision)
    else:
        if not isinstance(out, np.memmap):
            raise ValueError("out must be a NumPy memmap")
        if not (out.flags.c_contiguous or out.flags.f_contiguous):
            raise ValueError("out must be C- or Fortran-contiguous")
        destination = _backing_memmap(out)
        if (
            destination is None
            or not out.flags.writeable
            or destination.mode not in ("r+", "w+")
        ):
            raise ValueError("out must be a writable memmap backed by a writable file")
        if out.shape != volume.shape or out.dtype != np.dtype(precision):
            raise ValueError("out must match the input shape and selected dtype")
        if np.may_share_memory(volume, out):
            raise ValueError("out must use a separate file from the input")
        source = _backing_memmap(volume)
        if source is not None:
            try:
                overlaps = samefile(source.filename, destination.filename)
            except OSError as exc:
                raise ValueError(
                    "cannot establish that input and out use separate files"
                ) from exc
            if overlaps:
                raise ValueError("out must use a separate file from the input")

    def read_slab(start, stop):
        check_cancel()
        if bar is not None and bar.total is None:
            bar.update(stop - start)
        return np.asarray(volume[start:stop], dtype=precision, order="C")

    def write_slab(start, stop, slab):
        check_cancel()
        out[start:stop] = slab

    bar = None
    if progress is True:
        try:
            from tqdm.auto import tqdm
        except ImportError as exc:
            raise ImportError(
                "Use bm3dornl[progress] or pass a progress callback"
            ) from exc
        bar = tqdm(desc="BM4D scanning", unit="plane")

    def callback(completed, total):
        check_cancel()
        if bar is not None:
            if bar.total is None:
                bar.unit = "cube"
                bar.set_description("BM4D", refresh=False)
                bar.reset(total=total)
            bar.update(completed - bar.n)
        elif callable(progress):
            progress(completed, total)
            check_cancel()

    try:
        info = denoise(
            volume.shape,
            sigma=sigma,
            profile=profile,
            threshold=threshold,
            signal_range=signal_range,
            progress_callback=callback
            if progress is not False or cancel is not None
            else None,
            slab_io=(read_slab, write_slab),
            return_info=return_info,
            detail=detail,
            strength=strength,
            rounded_integers=rounded_integers,
            **geometry,
        )
        return (out, json.loads(info)) if return_info else out
    finally:
        if bar is not None:
            bar.close()

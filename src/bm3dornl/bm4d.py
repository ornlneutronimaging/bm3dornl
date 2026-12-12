"""Volumetric denoising for additive Gaussian noise."""

from mmap import mmap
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
):
    """Denoise a 3D volume by matching and filtering cubes with CPU BM4D.

    With estimated sigma, the normal profile first filters and stores a 2×
    binned volume if each input axis spans ≥32 voxels, both stage cubes fit
    after binning and each binned plane holds ≥256 disjoint 4×4 blocks.

    Parameters
    ----------
    volume : array_like
        Finite real intensities on a 3D grid. Each axis must fit the largest
        cube used by the selected profile. NumPy memmaps are read by slab.
        Keep the input unchanged until filtering completes. When using out,
        the backing store of any input buffer must be identifiable.
    sigma : float or None
        Noise SD in data units. None or zero estimates the noise level,
        spatial variation and 3D spectrum, using a scalar Haar white-noise
        estimate for short volumes. A zero estimate returns the input unchanged.
    profile : {"normal", "modified"}
        Selects the stage defaults from Table I of Maggioni et al. (2013).
        For estimated correlated noise ≥ 0.08 of the working span,
        the normal profile can soften weak detail near noisy columns
        along axis 0.
    cube_size : int or None
        Power-of-two edge for both stages. None selects 4 and 5 for modified,
        or 4 and 4 for normal. Normal raises the second edge to 5 for
        correlated noise with SD ≥ 0.14 of the working span.
    step_size : int
        Reference cube spacing, from 1 through the smallest stage cube size.
    search_window : int or None
        Positive odd edge length of the search cube. None uses 11, and 7
        where the 2x binned volume is filtered first.
    max_matches : int or None
        Positive cap on group size. None uses the profile caps (16 and 32 for
        normal, raising stage one to 32 when sigma over the working intensity
        span reaches 0.08; 32 for both modified stages).
    threshold : float or None
        Nonnegative hard-threshold multiplier. None uses the profile default
        (2.7 for normal, rising to 2.8 when sigma over the working intensity
        span reaches 0.08; 2.8 for modified). With estimated correlated
        noise, normal retains attenuated subthreshold coefficients unless
        an explicit threshold selects hard rejection.
    signal_range : float or None
        Positive intensity span in data units, anchored at zero. With None,
        the 1st and 99th percentiles set the normalization endpoints.
        If the percentiles coincide or the volume has at most 100 voxels,
        normalization subtracts the volume minimum and uses the full span.
        Percentile selection scans the input up to four times for float32
        or eight times for float64. A supplied span needs just one validation scan.
    slab_depth : int or None
        Positive number of planes per axis-0 slab. None uses 32 planes.
    precision : {"float32", "float64"}
        Floating-point precision of the calculation and returned array.
    progress : bool or callable
        True displays a tqdm progress bar (requires the progress extra).
        A callable receives completed and total reference counts.
    out : numpy.memmap or None
        Writable C- or Fortran-contiguous mapping with the input shape and
        selected dtype.
        Use a separate file from the input and keep the backing file paths
        unchanged during filtering. An error or interruption may leave
        earlier slabs written.
        Call out.flush() to save pending writes to disk.

    Returns
    -------
    numpy.ndarray
        Denoised volume with the input shape and selected floating dtype.
        Returns out itself when supplied.
    """
    if precision == "float32":
        denoise = bm3d_rust.bm4d_denoise_3d
    elif precision == "float64":
        denoise = bm3d_rust.bm4d_denoise_3d_f64
    else:
        raise ValueError("precision must be 'float32' or 'float64'")

    if np.ma.isMaskedArray(volume):
        raise ValueError("volume must not be a masked array")
    volume = np.asarray(volume)
    if volume.ndim != 3:
        raise ValueError("volume must be 3D")
    if np.iscomplexobj(volume):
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
        return np.asarray(volume[start:stop], dtype=precision, order="C")

    def write_slab(start, stop, slab):
        out[start:stop] = slab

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
        denoise(
            volume.shape,
            sigma=sigma,
            profile=profile,
            threshold=threshold,
            signal_range=signal_range,
            progress_callback=callback,
            slab_io=(read_slab, write_slab),
            **geometry,
        )
        return out
    finally:
        if bar is not None:
            bar.close()

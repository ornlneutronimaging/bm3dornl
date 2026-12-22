Denoising a reconstructed volume
================================

Choose BM4D or slice-wise Generic mode to reduce random noise in a reconstructed
volume. BM3D matches patches within each 2D plane. Slices are filtered independently, so
the choice of plane determines which neighbouring voxels contribute.

For Generic BM3D, Python normalizes a 3D input by the range of the whole volume, while the GUI
normalizes each processing slice by its own range. The GUI's **≤** hint
multiplies sigma by the volume range, giving an upper bound on the sigma
applied to any slice in data units.

Slice-wise BM3D in Python
-------------------------

Python processes a 3D array along its first axis. A volume stored as
``[z, y, x]`` already gives one XY plane per slice. For a different layout,
move the desired slice axis to the front and move it back after filtering.

Estimate the noise standard deviation in a uniform region in the original
data units. Divide by the intensity range of the **whole volume** for
``sigma_random``. For example, 20 units of noise over a range of 4000 gives
``0.005``. A constant volume needs no denoising.

.. code-block:: python

    import numpy as np
    from bm3dornl import bm3d_ring_artifact_removal

    volume = np.load("reconstruction.npy").astype(np.float32)
    if not np.isfinite(volume).all():
        raise ValueError("The reconstruction contains NaN or infinite values.")
    slice_axis = 0  # z in [z, y, x]
    planes = np.moveaxis(volume, slice_axis, 0)
    span = float(planes.max()) - float(planes.min())
    noise_std = 20.0  # replace with the measured standard deviation
    if span > 0:
        planes = bm3d_ring_artifact_removal(
            planes, mode="generic", sigma_random=noise_std / span
        )
    denoised = np.moveaxis(planes, 0, slice_axis)

Volumetric BM4D
---------------

Use :func:`~bm3dornl.bm4d.bm4d_denoise` for white or spatially correlated
Gaussian noise on a volume with isotropic voxel spacing. BM4D matches cubes
across all three axes, which can help when independent slice filtering leaves
seams in perpendicular views. Use Generic mode to filter a chosen plane.

.. _bm4d-limits:

.. note::

   **Known limitations.** BM4D is a prototype in this release. It reduces
   random noise in reconstructed volumes and removes streaks and rings
   less well than BM3D.

   At 0.5 s exposure, BM4D can remove pores and
   small inclusions less than about 10 voxels across in noisy regions.
   It can also soften fine detail inside broad noisy regions.
   Check the original volume before measuring small features.

   Bright echoes can remain beside strong dark streaks. The filter may
   reduce them less where a streak fades gradually. With automatic sigma,
   these echoes occur mostly within four planes of the streak and reached
   about 11% of its strength in one test scan. Check those planes in the
   original volume.

The CPU filter accepts sigma in the original data units and estimates it from
the volume when omitted. The ordinary estimate follows changes of the noise level along
axis 0 and across the volume, such as the higher noise inside a strongly
attenuating sample in a CT reconstruction, and columns along axis 0 whose
noise stands out, such as the rotation axis.

**Column detection requires at least 88 planes along axis 0.** Each complete
group of four planes contributes three differences. The detector needs at
least 64 differences, so 87 planes give only 63. Below 88, BM4D still runs
but skips the column map and its targeted correction. This limit concerns
the input depth, independent of slab depth. Meeting it does not guarantee
detection. The estimator also needs enough active in-plane blocks and
evidence of excess noise. A positive manual sigma or an accepted
``rounded_integers`` estimate bypasses detection.

Column detection compares
adjacent-plane differences with the local median in 16 × 16 neighborhoods.
A broad stripe can raise that median and escape detection. The model
assumes the excess noise is fully correlated across affected cubes in
one plane and independent between planes.

BM4D uses local differences to reduce the influence of smooth intensity
changes on the noise estimate. Some periodic structures can still
inflate the estimate.
On a smooth gradient with weak correlated noise, BM4D can fall back to
a white-noise model.

On quantized volumes the estimator looks for jumps within flat regions.
Rounding confined to material boundaries can give a zero estimate and
leave the input unchanged. A small noisy region in a mostly flat volume
can also go undetected.

For integers from 0 to 255 rounded from a smooth, noiseless volume, set
``rounded_integers=True`` in ``bm4d_denoise`` or
``bm3d_rust.estimate_noise_sigma_3d_rust``, or check **Rounded integer
data** in the GUI. Automatic sigma then becomes the SD of unit-step rounding
on the voxels off plateau levels and their neighbors, and BM4D filters at
most one level without binning or column detection. Real noise, rings, gradients,
fractional plateaus or hidden structure can make it read low or high, so
leave the option off for measured data. The check tests only the working
values, so noisy integers can pass without warning. With
automatic sigma, finite values outside that integer grid in working
precision trigger a ``RuntimeWarning`` and ordinary estimation. A float64
value of 255.000001 becomes 255 in float32.
`docs/rounding-contract.md <https://github.com/ornlneutronimaging/bm3dornl/blob/next/docs/rounding-contract.md>`_
defines the estimate.

Compact clusters of about five or more voxels at an intensity already
present in the volume can look like real material inclusions. Automatic
estimation can then return zero and leave the clusters unfiltered.
To bypass estimation, supply a positive ``sigma`` in the input's intensity
units.

With estimated sigma, the normal profile can smooth weak detail in
low-contrast regions near noisy columns. When the strength-scaled SD
of correlated noise reaches 8% of the working span, averaging can extend
into neighboring cells where block means also vary unusually strongly
between planes.
If fewer than half of the cells in a 7 × 7 neighborhood show this
excess, the filter smooths along axis 0 over six planes on either side.
The axial step preserves the mean at each pixel but can slightly overshoot
at a boundary. Where excess noise covers most of the neighborhood,
the spatial mean can also attenuate detail spanning several planes.

With the ordinary estimate or a positive ``sigma``, the normal profile can
filter a 2× binned volume first. This supplies scales of two voxels and above to reduce noise
correlated beyond the search window. Each binning step requires at least
32 voxels per input axis. The resulting volume must fit both stage cubes
and have at least 256 disjoint 4 × 4 blocks per plane. For square planes
this requires an input width of at least 128 voxels for the first step
and 256 voxels in the original volume to reach the 4× binned plane.

At full resolution the filter omits a coarse correction if the fine
estimate spans more than half the working range within a bin and the
correction exceeds one sixteenth of the range in magnitude. Both limits
scale with the working range, normally the span from the 1st to the 99th
percentile or the supplied ``signal_range``. This reduces bright or dark
echoes in adjacent planes where a feature ends.

**Strength.** To adjust smoothing, leave Sigma on auto and try
``bm4d_denoise(volume, strength=0.85)``. In GUI Expert mode, check
**Strength** and enter the same value. Strength must be finite and
positive. The default remains 1. Lower values usually smooth less.
Check the result above 1, since increasing strength can leave more noise.

With the default detail setting, strength scales the measured noise SD
at every frequency in both stages and at each binned level. It keeps
the spectral shape and the automatic choice of coarse levels.
The unscaled estimate selects the group limit, hard threshold multiplier
and Wiener cube size. Column correction uses the strength-scaled SD,
so reducing strength can switch it off. Run information records sigma
before strength or detail scaling and lists strength separately.

The pore study used 64-plane slabs from two objects, an iron nail and
a concrete sample. These slabs were too shallow to exercise column
correction. At similar noise levels in uniform regions, small pores
looked less distinct with reduced strength at default detail than with
a supplied white-noise sigma, which then filtered a single scale.
The study does not establish a general setting for pore recovery.

With ``detail=1``, you can try ``strength=0.95`` alongside the default
``strength=1``. Compare the same pores and a uniform region in both
results with the original volume.

Use a positive ``sigma`` when you know the SD of white noise in input units.
It requires ``strength=1``. The smoother filter uses the same binned levels
and search width as automatic estimation. The mean of 2 × 2 × 2 voxels divides the SD of white
noise by √8, so each binned level takes the SD of the level above over √8.
This holds only for independent noise with equal variance in every voxel.
Correlated noise falls more slowly, so more of it remains on the binned
levels. Detail can still scale the supplied SD.

A ``sigma`` above the real noise fades small features. Compare a few pores
or inclusions with the original volume before you raise it. In synthetic
volumes with independent noise, raising ``detail`` kept pores sharper and
left more grain. It did not help pores in correlated noise.

Versions up to 0.15.0 filtered a supplied ``sigma`` at a single scale with an
11-voxel search. On volumes large enough for a binned level, Python and
the GUI cannot repeat such a run. Install the version named in its run
information, or in Rust set ``Bm4dAdaptation::binned_levels`` to 0.
The modified profile, smaller volumes and ``detail=1`` give the same result
as before.

**Detail.** The default (``detail=0``) uses the full noise model. Raise
``detail`` if fine structures look too smooth and more grain is acceptable. At
``detail=1``, the filter uses a flat spectrum and omits coarse recomposition.
It uses 90% of the strength-scaled noise SD or, if you supply a positive
``sigma``, 90% of that value. For example, with ``sigma=10`` the smoother
filter uses 10 and the finer filter uses 9.

With a positive ``sigma``, the finer filter works at a single scale and keeps
the 11-voxel search. Raising ``detail`` is then slower than the default.

With the ordinary automatic estimate, both filters keep relative plane levels
and use the binned guide to locate noisy columns. The smoother filter spares
large deviations from the local mean in quiet patches. The finer filter
can suppress even strong features inside a flagged column to avoid
isolated specks. Check those regions as detail rises. Grain and differences
in noise between slices can also become more apparent.

Intermediate values combine the two results at each voxel, with weight
``detail**2`` on the finer result. At 0.5 the finer result contributes
25%, so expect most of the change in the upper half of the slider.
The filters share a guide and stream slabs together. Running both takes
more time and holds two sets of pilot planes in memory.

**RAM and disk space.** Before filtering, BM4D estimates the RAM it will
add and warns if less appears to be available. The estimate counts noise
estimation, the binned levels, overlapping slab planes, accumulators and
per-thread workspaces, adds 20% for freed buffers that the memory
allocator keeps, and adds the full output when ``out`` is not given.

Each DCT spectrum estimate samples at most 65,536 cubes. The RAM estimate
depends on volume shape, precision, slab depth and worker count.

On a synthetic 64 × 256 × 256 float32 volume, this step held 49.5 MiB of
noisy data and 83.1 MiB of sparse Poisson counts.

For a volume of size *V* bytes at the selected precision, budget about *V*/8 each
for the 2× binned input and its estimate. A second level adds about *V*/64
each for its input and estimate. For a 32 GiB float32 volume this means
8 GiB for the first pair and another 1 GiB for the second pair.
Allow extra RAM for full-width overlapping slabs, intermediate estimates
and per-thread workspaces. A small slab depth reduces only part of that
cost. A shallow input can fit entirely inside the overlap.

Pages of a memory-mapped input or output count toward the resident set
size (RSS) of the process, so peak RSS can approach the input plus output
size. These pages belong to the file cache: Linux writes changed output
pages back to the file and reclaims cached pages when memory runs short,
so the estimate leaves them out.

On Linux with 4 worker threads, denoising a synthetic 2048 × 256 × 256
float32 volume (512 MiB) from a mapped file into a mapped output with all
defaults took 166.67 s including the output flush. Peak RSS was 1248.3 MiB.
Anonymous memory grew by 211.9 MiB, against an estimate of 241.04 MiB.
With RAM including file cache limited to 384 MiB, the same run took
160.71 s and wrote identical output. Memory use varies with shape,
precision and thread count.

If you know the noise standard deviation, a positive ``sigma`` in input
units skips the noise fields and column detection. This changes how BM4D
treats spatially varying noise. The binned levels still need their RAM.

Each Python output file needs four bytes per voxel for float32 or eight
for float64, in addition to the source. Without a mapped destination the
full output is allocated in RAM. The GUI also uses temporary files for
input and processing results. See :doc:`gui` for disk requirements.

The normal profile searches 7 voxels wide on each level large enough to be
binned and 11 elsewhere, unless ``search_window`` is given. With a positive
``sigma``, the finer filter always searches 11 voxels wide by default. The output defaults to float32. Automatic intensity
normalization uses the 1st and 99th percentiles. If they coincide or the
volume has 100 voxels or fewer, normalization subtracts the volume minimum
and divides by the full intensity span. A supplied ``signal_range`` sets the
span with zero as the origin.

BM4D reads NumPy memmaps along axis 0 and can write to a separate writable
memmap supplied as ``out``. The destination must match the volume shape and
the selected floating-point dtype. Call ``out.flush()`` to save pending
writes to disk. Automatic percentiles scan the input up to four times
for float32 or eight times for float64. Supplying ``signal_range`` replaces
percentile selection with one validation scan.

.. code-block:: python

    import numpy as np
    from bm3dornl import bm4d_denoise

    z, y, x = np.ogrid[-8:8, -8:8, -8:8]
    clean = (z**2 + y**2 + x**2 <= 25).astype(np.float32)
    sigma = 0.1
    noisy = clean + np.random.default_rng(42).normal(0, sigma, clean.shape)
    denoised = bm4d_denoise(noisy, sigma=sigma, search_window=5)

In the GUI, choose **BM4D** and click **Process**. See :doc:`gui` for
disk space and cancellation, and :doc:`api` for mapped Python output.

Slice-wise BM3D in the GUI
--------------------------

1. Open the HDF5 dataset or TIFF stack and select **Generic** under **Method**.
2. Open **Advanced** and change **Process Axis** from its default of **1**
   to **0** for XY planes in a ``[z, y, x]`` volume. The default suits
   projection stacks stored as ``[angle, y, x]``. In a reconstruction, axis 1
   filters XZ planes and axis 2 filters YZ planes. The display axis controls
   which plane you inspect.
3. Clear **Auto** and enter a manual **Sigma**. Auto estimates streak noise.
   Divide the measured noise standard deviation by the range of a representative
   processing slice. The same setting corresponds to fewer data units on
   narrower-range slices.
4. Click **Process**. Inspect the **Difference** panel for sample structures
   removed by the filter. If edges appear there, lower sigma and compare again.

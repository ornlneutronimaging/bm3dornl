Parameter Reference
===================

BM4D volume settings
--------------------

Use :func:`~bm3dornl.bm4d.bm4d_denoise` or the GUI's **BM4D** method for a
reconstruction with similar spacing along all axes. Generic BM3D filters
planes independently. BM4D spends more CPU time searching a 3D neighborhood.
Check low-contrast structures for excessive smoothing.

.. list-table::
   :header-rows: 1
   :widths: 25 20 55

   * - Python argument
     - Default
     - Meaning
   * - ``profile``
     - ``"normal"``
     - Adaptive two-stage filtering. ``"modified"`` uses wider match thresholds,
       cube edges 4 and 5, group caps of 32 and multiplier 2.8.
   * - ``detail``
     - 0.0
     - If the default of 0 smooths fine features too much, increase toward
       1 and expect more grain. The finer result gets weight ``detail**2``,
       or 25% at 0.5.
       Expect most of the change above 0.5. Even strong features can fade
       inside a detected noisy column. Intermediate settings run both filters.
       At 0.5, expect about twice the processing time of the default setting,
       and more with a positive ``sigma``.
   * - ``sigma``
     - ``None``
     - Estimate noise, as for zero. A positive value specifies white noise
       standard deviation in input units, equal in every voxel, and skips
       column detection. A value above the real noise can fade small features.
       The finer filter uses 90% of this value.
       Below 88 planes on axis 0, even automatic estimates omit column
       detection. BM4D still runs.
   * - ``strength``
     - 1.0
     - Finite positive multiplier for automatically estimated noise SD.
       A positive ``sigma`` requires ``strength=1``.
   * - ``rounded_integers``
     - ``False``
     - Use for smooth, noiseless data rounded to integers 0-255: automatic
       sigma becomes the rounding error on voxels off plateau levels and their
       face neighbors. Noisy integers can pass without warning and read low or
       high. With automatic sigma, finite
       values outside that integer grid in working precision trigger a
       ``RuntimeWarning`` and ordinary estimation. A float64 value of
       255.000001 becomes 255 in float32. A positive ``sigma`` overrides the
       request without a fallback warning.
   * - ``signal_range``
     - ``None``
     - Use percentiles 1 and 99, with full-range fallback. An explicit
       positive span starts at zero.
   * - ``cube_size``, ``step_size``
     - ``None``, 3
     - Normal starts with edge 4 in both stages. For correlated noise in
       the smoother filter, the second edge grows to 5 if it fits and
       normalized SD reaches 0.14. An explicit power of two sets both.
       Step cannot exceed the smaller edge.
   * - ``search_window``
     - ``None``
     - Odd edge 11, reduced to 7 on levels that build a binned guide. The finer
       filter of a positive ``sigma`` builds none. A given width applies to both
       filters on every level.
   * - ``max_matches``, ``threshold``
     - Both ``None``
     - Normal starts at 16 and 32 matches and multiplier 2.7. At normalized
       SD ≥ 0.08 the first cap rises to 32 and the multiplier to 2.8.
       An explicit cap applies to both stages.
   * - ``slab_depth``, ``precision``
     - 32 planes, float32
     - Smaller slabs reduce working memory but repeat overlapping work.
       Python also offers float64 at twice the bytes per voxel.
   * - ``progress``, ``cancel``, ``out``
     - ``False``, ``None``, ``None``
     - Optional progress bar or callback, stop predicate and separate output
       memmap. See :doc:`api`.
   * - ``return_info``
     - ``False``
     - Return ``(volume, info)`` with the run settings, software version
       and noise estimate or supplied sigma in input units.

Explicit overrides pin their corresponding settings. See :doc:`generic-volume`
for binning requirements, memory costs and limitations.

BM3D parameters
---------------

This page describes every ``bm3d_ring_artifact_removal`` parameter. BM3D means
block-matching and three-dimensional filtering.

Mode Selection
--------------

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - Parameter
     - Default
     - Description
   * - ``mode``
     - ``"streak"``
     - Use ``"generic"`` for white noise or ``"streak"`` for ring artifacts.
       ``"fourier_svd"`` applies Fourier-SVD preprocessing and BM3D
       independently to each sinogram, with its own intensity range.
       An unknown stack mode raises ``ValueError``.

.. note::

   Use ``mode="streak"`` for ring artifacts in tomography sinograms. It targets
   vertical artifacts from detector response variations.

Noise Parameters
----------------

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - Parameter
     - Default
     - Description
   * - ``sigma_random``
     - ``0.0``
     - Random-noise standard deviation in units of the data range (max - min).
       Generic and streak stacks use the whole stack range. Fourier-SVD uses
       each plane's range. ``0.0`` estimates the noise from each sinogram.

**The automatic estimate:**

The estimate is the column-to-column streak amplitude. It suits streak
removal. It is too low to denoise white noise, so ``"generic"`` mode needs a
value set by hand.

**Setting sigma_random by hand:**

In single-scale processing a value above zero also denoises the sinogram
itself. A value above the true noise level removes sample detail and blurs the
reconstruction. In multiscale processing the value is in the units of the
log-domain data and sets the streak-detection thresholds.

.. tip::

   Check the difference image (input - output). In streak mode it should show
   vertical stripes and fine pixel noise. Sample structure in it means
   ``sigma_random`` is too high.

Block Matching Parameters
-------------------------

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - Parameter
     - Default
     - Description
   * - ``patch_size``
     - ``8``
     - Size of patches for block matching. Use 7 or 8.
   * - ``step_size``
     - ``4``
     - Stride between reference patches. Lower values can improve quality but take longer.
       It must not exceed ``patch_size``; a larger value raises ``ValueError``.
   * - ``search_window``
     - ``24``
     - Maximum search distance for finding similar patches. A zero window
       raises ``ValueError``.
   * - ``max_matches``
     - ``16``
     - Maximum number of similar patches per 3D group.
   * - ``search_step``
     - ``None``
     - Stride between candidate positions in the block-matching search.
       ``None`` uses 1 (every position) in generic mode and ``step_size`` in
       streak and multiscale modes.

**Quality vs Speed Tradeoffs:**

- Faster processing: ``step_size=6-8``, ``max_matches=8``
- Higher quality: ``step_size=2-3``, ``max_matches=32``
- Generic mode searches every position by default.

Streak Mode Parameters
----------------------

Streak estimation and the PSD model apply in ``"streak"`` mode. Both
single-scale stack modes prepare a noise map. Only streak filtering applies it.

.. list-table::
   :header-rows: 1
   :widths: 25 20 55

   * - Parameter
     - Default
     - Description
   * - ``streak_sigma_smooth``
     - ``3.0``
     - Sigma for Gaussian smoothing in streak profile estimation.
   * - ``streak_iterations``
     - ``2``
     - Number of iterations for robust streak estimation.
   * - ``sigma_map_smoothing``
     - ``20.0``
     - Smoothing width for the noise map. The estimated map stores one value
       per detector column. When estimating it for single-scale generic or
       streak stacks, a nonpositive or nonfinite width raises ``ValueError``.
   * - ``streak_sigma_scale``
     - ``1.1``
     - Scale factor for streak sigma estimation.
   * - ``psd_width``
     - ``0.6``
     - Gaussian width of the power spectral density (PSD) model. PSD describes
       how noise power varies across frequencies.

Weak scans and column uncertainty
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Single-scale ``mode="streak"`` is the default for 2D sinograms and 3D stacks.
The same column uncertainty adjustment applies to the GUI **Streak** method,
the zero-scale fallback for ``multiscale=True`` and ``estimate_streak_profile``.
In C, ``BM3DORNL_STREAK`` enables it for ``bm3dornl_image_f32``,
``bm3dornl_image_f64``, ``bm3dornl_stack_f32`` and ``bm3dornl_stack_f64``.

A column median over ``N`` views carries an uncertainty set by the
angular spread of the high-pass residual and its
positive correlation across projection angles. On low-count scans that
uncertainty can rival or exceed real detector gain offsets, and log-converted
Poisson counts become skewed; subtracting raw column medians writes excess
median variance and skew into constant column offsets, which ramp-filtered back
projection concentrates into rings and spots near the rotation axis.

Each slice estimates every column's standard error from the data itself, using
positive autocorrelation pairs up to half the view count, with local-mean
debiasing when applicable, a strictly positive pooled noise floor across
columns, an approximate high-pass skew
correction on weak scans, and finite-sample degrees-of-freedom guards: scans
with two or fewer actual views skip column subtraction, whereas in longer scans
any column with two or fewer effective views (whether isolated or across every
column in the slice) keeps its unrestricted subtraction, and isolated columns
propagate a finite noise-scale proxy so adjacent detector stripes are still
removed. Collaborative filtering runs after subtracting the full unrestricted
profile, and restoration is added only after Wiener filtering on columns whose
absolute deviation from the median smoothed offset is below ``2.4`` propagated
standard errors. Columns at or
above ``2.4`` standard errors receive zero restoration and match the
unrestricted output bit for bit, even in mixed scans where surrounding weak
columns are adjusted; restoration also scales down by view count (reaching full
weight at ``90`` views and zero at ``50`` or fewer) and by estimated inter-view
correlation. A zero restoration weight leaves the unrestricted correction in
place for scans with more than two views. BM3D still runs. This adjustment
needs no extra setting and does not apply to generic mode, Fourier-SVD or
active pyramid levels.

Advanced Parameters
-------------------

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - Parameter
     - Default
     - Description
   * - ``threshold``
     - ``None``
     - A negative hard threshold raises ``ValueError``. ``None`` selects
       ``2.7`` for single-scale BM3D and ``3.5`` for multi-scale BM3D.
   * - ``batch_size``
     - ``32``
     - Number of slices per chunk for single-scale generic and streak stacks.
       Fourier-SVD and multiscale process one slice at a time.
       A zero or negative stack batch size raises ``ValueError``.
   * - ``sigma_map``
     - ``None``
     - Optional local noise map for single-scale streak stacks. Generic
       stacks check its shape but use scalar noise.

Multiscale Mode (Experimental)
------------------------------

.. warning::

   Multiscale mode is experimental. It may over-process regular sinograms.
   Wide bands can stay in the result.

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - Parameter
     - Default
     - Description
   * - ``multiscale``
     - ``False``
     - Enable multi-scale BM3D. Only works with ``mode="streak"``. See
       :ref:`which stripes it reduces <multiscale-limits>`.
   * - ``num_scales``
     - ``None``
     - Override automatic scale selection. ``None`` uses
       ``min(3, max(0, floor(log2(width / 40))))``.
   * - ``filter_strength``
     - ``1.0``
     - Multiplier for BM3D filtering intensity.
   * - ``debin_iterations``
     - ``30``
     - Iterations used to expand each binned correction to the original width.

.. _multiscale-limits:

Which stripes it reduces
~~~~~~~~~~~~~~~~~~~~~~~~

Multiscale mode reduces narrow stripes. Wide bands can stay, also in scenes
where nothing moves. The coarse levels leave a group of neighboring columns
alone when one column in it varies strongly over the views. A moving object
edge or strong pixel noise can cause such variation. The filter gives no
warning.

The table shows how much of a band's depth stayed in one test on synthetic
data: 480 views, 720 columns, 5,000 counts, 1% column gain noise and bands of
5%, mean of two noise seeds.

.. list-table::
   :header-rows: 1
   :widths: 25 25 25 25

   * - Scene and band width
     - Single scale
     - Multiscale, automatic scales
     - Multiscale, ``num_scales=5``
   * - Moving object, 4 pixels
     - 0.30
     - 0.31
     - 0.31
   * - Moving object, 16 pixels
     - 0.78
     - 0.79
     - 0.79
   * - Centered still disc, 4 pixels
     - 0.31
     - 0.33
     - 0.83
   * - Centered still disc, 16 pixels
     - 0.77
     - 0.77
     - 0.97
   * - Flat field, 4 pixels
     - 0.22
     - 0.16
     - 0.16
   * - Flat field, 16 pixels
     - 0.79
     - 0.52
     - 0.52

Compare the input and the result as well as their difference. A band that
stays does not appear in the difference.

Walls and nearby stripes
~~~~~~~~~~~~~~~~~~~~~~~~

A straight, nearly stationary wall can look like a wide streak. The filter
uses the median signal over the views to look for a step that persists over
a coarse patch. A jump must stand out from the local slope and exceed twice
the larger typical angular scatter of the two sides after vertical binning.
Changes in the supplied ``sigma_random`` do not change this test.

Near such a step, a stripe must leave a level and return to it, or rejoin
the same slope. The departure must stand out from column-median noise (about
four standard deviations of adjacent median differences after vertical
binning) and exceed any excess angular scatter above twice the flanking noise
variance. The filter keeps a multi-column BM3D correction that agrees with
that trend within the measured noise; otherwise it estimates the missing
level from the two flanks. A coarse patch spans ``patch_size`` times two to
the power of the number of active scales. Within half a coarse patch of a
detected wall, intervals that fail either test—stripes weaker than the
column-median noise tolerance or features with elevated angular variance—do
not fall back to the ordinary BM3D estimate; they are left as the input so
the wall cannot smear, and blend linearly back to the ordinary multiscale
correction between half a coarse patch and a full coarse patch from the
wall. A thin layer between different levels, a stripe touching a wall and
a stripe cut off by the detector boundary may be indistinguishable. The
filter leaves ambiguous transitions alone.

With an eight-column patch and three active scales, a coarse patch spans
64 detector columns. Protection is strongest within 32 columns of the
detected step and fades to zero by 64. The local estimate covers bands up
to half a coarse patch wide. Wider bands can themselves resemble objects.
Objects narrower than half a coarse patch may disappear from the step
detector. Motion, a gradual boundary or strong variation across views can
also hide a wall. A slope opposite to the step can make the step look
smaller in the coarse median. If that step falls below the scatter limit,
protection does not activate and the ordinary multiscale correction runs
unchanged, which can still smear the edge.

A thin static feature surrounded by matching levels can look exactly like
a stripe. If a single stripe matches the other side's level within the
median noise tolerance, the shorter of the two intervals is treated as the
stripe—which can fill a narrower clean gap next to the wall—and equal
lengths are left alone. Chains of three or more alternating intervals are
resolved against their outer background when both ends share that trend,
and left alone when the outer background is ambiguous. Inspect these cases
in the original data.

Choosing the multiscale threshold
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use **3.5** as a starting point. The coefficient multiplies the estimated
standard deviation of each transformed noise coefficient.
`Mäkinen, Marchesini and Foi (2021) <https://doi.org/10.1107/S1600577521001910>`_
define this multiplier in equation (8) without prescribing its numeric value,
and Section 4.1 describes the filtering profile and scale selection.

The sweep used commit ``1e0e04a575bed49ef20e970ffc1e34f6f404c97c`` (release build, ``--data``, seeds 0–3, 12 Rayon threads).
This commit includes multiscale wall protection added after version 0.14.0.

The 24 paired cases cover a Shepp–Logan phantom and stationary and moving
discs at 500 and 5,000 incident counts, with ten thresholds from 2 to 10.
Raising the threshold from 3.5 to 5 reduced mean phantom sinogram root mean
square error (RMSE) from 0.024066 to 0.023998. RMSE increased in 8 of 24
cases, including 6 at 500 counts.

Compared with 3.5, thresholds 4, 4.5 and 5 each reduced the injected stripe
residual at all six placements on three measured slices. On slice 10 at
placement 160/390, the residual RMS rose from 0.007770 at 5 to 0.016767 at
6 and exceeded 0.0225 at 8 and 10. The small, uneven phantom gains and
limited measured evidence support keeping **3.5** as the default.

The sweep pairs striped and unstriped projections with shared Poisson noise
and scores overall column bias, near-wall and far-from-wall injected bands,
and disturbance on unstriped controls. Build the extension at the cited
commit with ``pixi run build``, then run the 480-call phantom sweep with
``pixi run python benchmarks/multiscale_threshold.py`` (or summarize saved
output with ``--summary``). For the 130 additional calls, set ``--data`` to
a directory containing both ``sino.npy`` and ``tomostack_small.h5``. These
scan fixtures are separate from the repository.

Example Usage
-------------

**Basic streak removal:**

.. code-block:: python

    from bm3dornl import bm3d_ring_artifact_removal

    denoised = bm3d_ring_artifact_removal(
        sinogram,
        mode="streak",
    )

**High quality processing:**

.. code-block:: python

    denoised = bm3d_ring_artifact_removal(
        sinogram,
        mode="streak",
        step_size=2,
        max_matches=32,
    )

**Fast processing for large datasets:**

.. code-block:: python

    denoised = bm3d_ring_artifact_removal(
        sinogram_stack,
        mode="streak",
        step_size=6,
        max_matches=8,
        batch_size=16,  # Reduce memory usage
    )

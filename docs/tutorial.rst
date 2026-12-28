Tutorial
========

Use this tutorial to remove ring artifacts from a synthetic sinogram.

For an interactive version of this tutorial, see the Jupyter notebook:
`notebooks/tutorial.ipynb <https://github.com/ornlneutronimaging/bm3dornl/blob/main/notebooks/tutorial.ipynb>`_

Overview
--------

Detector response variations can cause rings in reconstructed tomography images.
These artifacts appear as vertical streaks in a sinogram. BM3DORNL targets those
streaks while preserving image structure.

Generating Test Data
--------------------

BM3DORNL includes a phantom module for generating synthetic test data:

.. code-block:: python

    import numpy as np
    from bm3dornl.phantom import (
        shepp_logan_phantom,
        generate_sinogram,
        simulate_detector_gain_error,
        get_synthetic_noise,
    )

    # Generate Shepp-Logan phantom
    phantom = shepp_logan_phantom(size=256)

    # Create sinogram via Radon transform
    clean_sinogram, angles = generate_sinogram(phantom, scan_step=0.5)

    # Add detector gain errors (causes ring artifacts)
    noisy_sinogram, gain = simulate_detector_gain_error(
        clean_sinogram,
        detector_gain_range=(0.95, 1.05),
        detector_gain_error=0.02,
    )

    # Add synthetic noise
    noise = get_synthetic_noise(
        image_size=noisy_sinogram.shape,
        streak_kernel_width=1,
        streak_kernel_length=100,
        white_noise_intensity=0.02,
        streak_noise_intensity=0.03,
    )
    noisy_sinogram = noisy_sinogram + noise.astype(np.float32)

Basic Usage
-----------

The main function is ``bm3d_ring_artifact_removal``:

.. code-block:: python

    from bm3dornl import bm3d_ring_artifact_removal

    # Use streak mode for ring artifacts
    denoised = bm3d_ring_artifact_removal(
        noisy_sinogram,
        mode="streak",
    )

Denoise a reconstructed volume with BM4D
----------------------------------------

For nearly cubic voxels with additive Gaussian noise, BM4D can use similar
structures in neighboring planes. Choose slice-wise Generic BM3D if planes
are unrelated, spacing is strongly anisotropic or you need a faster preview.
Use streak removal on sinograms before reconstruction.

.. code-block:: python

    import numpy as np
    from bm3dornl import bm4d_denoise

    z, y, x = np.ogrid[-8:8, -8:8, -8:8]
    clean = (z**2 + y**2 + x**2 <= 25).astype(np.float32)
    noisy = clean + np.random.default_rng(42).normal(0, 0.05, clean.shape)
    result = bm4d_denoise(noisy)
    removed = noisy - result

This uses the normal profile, automatic noise estimation and float32 output.
This 16-plane example runs without column detection, which requires at
least 88 planes along axis 0. For known white noise in this example, pass
``sigma=0.05`` in the same units as the input. Compare the removed signal in
two perpendicular views. Weak
features near noisy columns can be smoothed away. Test a representative
crop before a long CPU run. A crop can change the noise estimate and the
number of scales. See :doc:`api` for disk-backed output and cancellation.

Start with the default ``detail=0``. If fine structures look too smooth,
compare higher settings on the same crop at a fixed display range.
Increasing ``detail`` can leave more grain and does not guarantee that
small pores will survive. See :ref:`known limitations <bm4d-limits>`.

.. code-block:: python

    middle = bm4d_denoise(noisy, detail=0.5)
    fine = bm4d_denoise(noisy, detail=1.0)

.. figure:: bm4d-detail.png
   :alt: Synthetic dark and bright spheres at detail 0, 0.5 and 1
   :width: 720px

   One slice of a noisy synthetic volume with spheres of increasing radius.
   Higher detail retains more contrast in small features and leaves more
   visible grain. The middle setting uses 75% of the smoother result and
   25% of the finer one. Check neighboring slices before interpreting a spot.

Generic vs Streak Mode
----------------------

BM3D means block-matching and three-dimensional filtering.
The two single-scale BM3D modes differ in the noise they target.

- **generic:** Standard BM3D for white random noise
- **streak:** Processing for vertical streak artifacts

Use ``mode="streak"`` for vertical ring-artifact streaks. This mode preserves
horizontal angular information.

.. code-block:: python

    # Generic mode needs a manual noise level: the random-noise standard
    # deviation divided by the data range, measured here in detector columns
    # with no sample
    air = noisy_sinogram[..., :20]
    noise_level = air.std(axis=-2).mean() / (noisy_sinogram.max() - noisy_sinogram.min())
    denoised_generic = bm3d_ring_artifact_removal(
        noisy_sinogram,
        mode="generic",
        sigma_random=noise_level,
    )

    denoised_streak = bm3d_ring_artifact_removal(
        noisy_sinogram,
        mode="streak",
    )

    # Compare the modes on your data

Parameter Tuning
----------------

``sigma_random`` is the random-noise level in units of the data range. The
default, ``0.0``, estimates it from each sinogram. A value set by hand also
denoises the sinogram itself, and a value above the true noise level removes
sample detail:

.. code-block:: python

    # Default: noise level estimated from the data
    denoised = bm3d_ring_artifact_removal(sinogram, mode="streak")

    # Manual: the random-noise standard deviation divided by the data range,
    # measured here in detector columns with no sample
    air = sinogram[..., :20]
    noise_level = air.std(axis=-2).mean() / (sinogram.max() - sinogram.min())
    denoised_manual = bm3d_ring_artifact_removal(
        sinogram, mode="streak", sigma_random=noise_level
    )

Adjust ``step_size`` to trade speed for quality:

.. code-block:: python

    # Higher quality (slower)
    denoised = bm3d_ring_artifact_removal(
        sinogram, mode="streak", step_size=2
    )

    # Faster processing (slightly lower quality)
    denoised = bm3d_ring_artifact_removal(
        sinogram, mode="streak", step_size=6
    )

Processing 3D Stacks
--------------------

Pass a three-dimensional array to process a sinogram stack:

.. code-block:: python

    # stack_3d has shape (N, H, W) - N slices
    denoised_stack = bm3d_ring_artifact_removal(
        stack_3d,
        mode="streak",
        batch_size=32,  # Control memory usage
    )

Integer and boolean stacks give a float32 result, so fractions and values
below zero are kept. Integers above 2\ :sup:`24` in magnitude are rounded to
the nearest float32 value first. In single-scale streak and generic mode,
float32 and float64 stacks keep their type. Multiscale and Fourier-SVD stacks
always give float32.

Evaluating Results
------------------

Inspect the difference image for removed signal:

.. code-block:: python

    import matplotlib.pyplot as plt

    difference = noisy_sinogram - denoised

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(noisy_sinogram, cmap='gray')
    axes[0].set_title('Input')
    axes[1].imshow(denoised, cmap='gray')
    axes[1].set_title('Denoised')
    axes[2].imshow(difference, cmap='bwr')
    axes[2].set_title('Removed (should show vertical streaks)')
    plt.show()

The difference should contain vertical streaks and fine pixel noise. If it
shows sample structure and ``sigma_random`` was set by hand, lower it or return
to the default.

Best Practices
--------------

1. **Use streak mode** for ring artifacts in sinograms.

2. **Keep the original value range.** Single-scale processing normalizes
   nonconstant data to [0, 1] internally. It restores the original range.
   Multiscale mode expects linear transmission data unless
   ``log_domain_input=True``. Python converts values to ``float32`` before Rust
   processing.

3. **Keep the default ``sigma_random``.** Set it by hand only to add denoising.

4. **Check the difference image.** Confirm that it contains artifacts.

5. **Set ``batch_size``** to control memory for large stacks.

6. **Compare both modes** on your data.

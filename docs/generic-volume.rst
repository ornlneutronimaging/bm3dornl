Denoising a reconstructed volume
================================

Choose Generic mode to reduce random noise in a reconstructed volume. BM3D
matches patches within each 2D plane. Slices are filtered independently, so
the choice of plane determines which neighbouring voxels contribute.

Python normalizes a 3D input by the range of the whole volume, while the GUI
normalizes each processing slice by its own range. The GUI's **≤** hint
multiplies sigma by the volume range, giving an upper bound on the sigma
applied to any slice in data units.

Python
------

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

GUI
---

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

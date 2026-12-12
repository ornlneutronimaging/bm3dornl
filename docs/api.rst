API Reference
=============

Main API
--------

.. automodule:: bm3dornl.bm3d
   :members:
   :undoc-members:
   :show-inheritance:

Volumetric BM4D
---------------

Use BM4D for additive Gaussian noise on a nearly isotropic reconstruction.
The default normal profile estimates noise. Check faint detail in the
residual, especially along noisy columns. With fewer than 88 planes on
axis 0, filtering continues without column detection. Slice-wise Generic BM3D is a
faster option for unrelated planes. See :doc:`parameters` for defaults.

For volumes too large for two in-memory arrays, map the source read-only
and reserve a **new, separate** file for the output. The example uses raw
float32 output in C order. Repeated scans, overlapping slabs and binning
add CPU time, disk traffic and memory overhead. Reserve four bytes per
voxel for float32 output or eight for float64. With automatic noise
estimation, coarse inputs and estimates can stay in RAM even with small
slabs. See :doc:`generic-volume` for a memory budget.

.. code-block:: python

    from pathlib import Path
    from threading import Event

    import numpy as np
    from bm3dornl import bm4d_denoise

    source = np.load("reconstruction.npy", mmap_mode="r")
    stop = Event()

    def report(done, total):
        print(f"{done} of {total} reference cubes")

    with Path("filtered.f32").open("x+b") as file:
        target = np.memmap(file, mode="w+", shape=source.shape, dtype=np.float32)
        bm4d_denoise(source, out=target, progress=report, cancel=stop.is_set)
        target.flush()

A controller in another thread can call ``stop.set()``. Cancellation raises
``concurrent.futures.CancelledError`` at a callback boundary. Only use the
output after a successful return. Progress starts after the input scans
and reports counts across scales. The optional bar (``progress=True``)
also counts plane reads during preparation.

.. autofunction:: bm3dornl.bm4d.bm4d_denoise

Fourier-SVD Streak Removal
--------------------------

FFT-guided SVD destriping algorithm using magnitude gating for structure preservation.

.. automodule:: bm3dornl.fourier_svd
   :members:
   :undoc-members:
   :show-inheritance:

Utilities
---------

Diagnostic and advanced functions for noise characterization.

.. automodule:: bm3dornl.utils
   :members:
   :undoc-members:
   :show-inheritance:

Phantom Generation
------------------

Utilities for generating synthetic test data with ring artifacts.

.. automodule:: bm3dornl.phantom
   :members:
   :undoc-members:
   :show-inheritance:

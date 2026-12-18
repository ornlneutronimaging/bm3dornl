BM3D ORNL Documentation
========================

BM3DORNL denoises reconstructed volumes and removes detector streaks from
neutron-imaging sinograms before reconstruction. Use :doc:`generic-volume`
for noise in reconstructed volumes or the :doc:`tutorial` for streaks that
would otherwise appear as rings in the reconstruction.

Both workflows are available in Python and in the standalone :doc:`gui`.

`Source code <https://github.com/ornlneutronimaging/bm3dornl>`_

Features
--------

- **BM4D:** Denoise reconstructed volumes across all three axes.
- **Generic denoising:** Reduce white noise within reconstructed image planes.
- **Streak removal:** Remove detector streaks from sinograms before reconstruction.
- **Stack processing:** Filter reconstructed volumes and sinogram stacks one plane at a time.
- **GUI application:** Load HDF5 or TIFF data and compare original and filtered slices.

Installation
------------

Use pip for published packages:

.. code-block:: bash

    # Core library only
    pip install bm3dornl

    # With GUI application
    pip install "bm3dornl[gui]"

For a clone, use Pixi. Follow the README's
`How to install <https://github.com/ornlneutronimaging/bm3dornl#how-to-install>`_
section.
This project's Pixi environment supports Linux x86_64 and macOS ARM64.
See :doc:`installation` for the Windows build steps.

**Supported Platforms**

- Linux x86_64
- macOS ARM64 (Apple Silicon)
- Windows x64
- Windows ARM64

Quick Start
-----------

.. code-block:: python

    from bm3dornl import bm3d_ring_artifact_removal
    import numpy as np

    # Load sinogram data - 2D (H, W) or 3D stack (N, H, W)
    sinogram = np.load("sinogram.npy")

    # Streak artifact removal (recommended for ring artifacts)
    denoised = bm3d_ring_artifact_removal(
        sinogram,
        mode="streak",
    )

    # With custom parameters
    denoised = bm3d_ring_artifact_removal(
        sinogram,
        mode="streak",
        patch_size=8,
        step_size=4,
        search_window=24,
        max_matches=16,
    )

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   installation
   c-api
   parameters
   gui
   generic-volume
   tutorial
   api

Citing
------

Cite the software using the Zenodo concept DOI
`10.5281/zenodo.18226145 <https://doi.org/10.5281/zenodo.18226145>`_
(all versions) and the JOSS paper
`10.21105/joss.11132 <https://doi.org/10.21105/joss.11132>`_.

For BM4D, also cite M. Maggioni, V. Katkovnik, K. Egiazarian and A. Foi,
`Nonlocal transform-domain filter for volumetric data denoising and reconstruction
<https://doi.org/10.1109/TIP.2012.2210725>`_,
*IEEE Transactions on Image Processing* 22(1), 119–133 (2013).

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`

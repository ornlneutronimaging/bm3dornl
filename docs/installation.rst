Installation
============

Requirements
------------

- Python 3.12 or later
- NumPy, SciPy, scikit-image (installed automatically)

Wheels are built for Python 3.12, 3.13 and 3.14. On a newer Python, pip builds
the library from the source distribution, which needs a Rust toolchain. On
Windows it also needs the Visual Studio C++ build tools.

Installing from PyPI
--------------------

Install the core library:

.. code-block:: bash

    pip install bm3dornl

Install the library and the released GUI:

.. code-block:: bash

    pip install bm3dornl[gui]

To install only the released GUI, run:

.. code-block:: bash

    pip install bm3dornl-gui

Supported Platforms
-------------------

+----------+-----------------------+---------+-----+
| Platform | Architecture          | Library | GUI |
+==========+=======================+=========+=====+
| Linux    | x86_64                | Yes     | Yes |
+----------+-----------------------+---------+-----+
| macOS    | ARM64 (Apple Silicon) | Yes     | Yes |
+----------+-----------------------+---------+-----+
| Windows  | x86_64                | Yes     | Yes |
+----------+-----------------------+---------+-----+
| Windows  | ARM64                 | Yes     | Yes |
+----------+-----------------------+---------+-----+

Windows Standalone GUI
----------------------

Releases after 0.12.1 also have a portable GUI zip per architecture,
``bm3dornl-<version>-windows-x64.zip`` and
``bm3dornl-<version>-windows-arm64.zip``. Unzip it and run ``bm3dornl.exe``.
No install or admin rights are needed.

The Windows build is not code-signed yet, so the first launch shows "Windows
protected your PC". Click **More info**, then **Run anyway**. Windows remembers
the choice for that file. If Smart App Control is on, Windows may block the
file with no Run anyway option until the build is signed.

Working in a Clone
------------------

Use Pixi for all commands in a clone. Follow the README's
`How to install <https://github.com/ornlneutronimaging/bm3dornl#how-to-install>`_
section.

.. code-block:: bash

    git clone https://github.com/ornlneutronimaging/bm3dornl.git
    cd bm3dornl
    pixi run build      # build the Rust extension
    pixi run test       # run the Rust and Python tests
    pixi run gui        # run the clone's GUI

Each ``pixi run`` command installs the environment on demand. Run
``pixi install`` first only to create the environment separately.

Pixi in this repository supports only Linux x86_64 and macOS ARM64, so these
steps do not work on Windows. On Windows, follow
`Building on a Windows machine by hand <https://github.com/ornlneutronimaging/bm3dornl/blob/next/docs/windows-build.md#building-on-a-windows-machine-by-hand>`_
to build the GUI. To build the library, run ``pip install .`` in the clone from a
Developer PowerShell for Visual Studio with Rust installed.

Verifying the Installation
--------------------------

After a pip install, start Python with ``python``. In a clone, use
``pixi run python``. Then run:

.. code-block:: python

    import bm3dornl
    print(bm3dornl.__version__)

    # Test basic functionality
    from bm3dornl import bm3d_ring_artifact_removal
    import numpy as np

    test_image = np.random.rand(100, 100).astype(np.float32)
    result = bm3d_ring_artifact_removal(test_image, mode="generic", sigma_random=0.1)
    print(f"Input shape: {test_image.shape}, Output shape: {result.shape}")

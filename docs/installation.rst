Installation
============

Standalone GUI
--------------

Windows and Apple Silicon Macs can run the GUI without Python. Download
the file for your computer from the **Assets** list on the
`BM3DORNL releases page <https://github.com/ornlneutronimaging/bm3dornl/releases>`_.
The Windows downloads are unsigned. The macOS app has no Apple Developer ID
signature and is not notarized. If the release lists a SHA-256
digest, compare it with the output of ``Get-FileHash <filename>`` in PowerShell
or ``shasum -a 256 <filename>`` in Terminal on macOS. Stop if they differ.
Only continue past a warning
if you trust the source and your organization's policy permits it.

Windows
~~~~~~~

In **Settings → System → About**, check **System type**. Choose ``x64``
for an x64-based processor (Intel or AMD) or ``arm64`` for an ARM-based
processor. Both options below work without administrator rights.

* **Installer** (releases after 0.14.0). Run
  ``bm3dornl-<version>-windows-<arch>-setup.exe``. It installs in
  ``%LOCALAPPDATA%\Programs\BM3DORNL`` for your account. Open **BM3DORNL**
  from Start. To upgrade, close the app and run the newer installer.
  To remove it, close the app and choose **Settings → Apps →
  Installed apps → BM3DORNL → Uninstall**.
* **Portable zip** (releases after 0.12.1). Use **Extract All** on
  ``bm3dornl-<version>-windows-<arch>.zip``. In the destination, open the
  inner ``bm3dornl-<version>-windows-<arch>`` folder and run
  ``bm3dornl.exe``. To remove it, move out any files you saved in that
  inner folder, then delete only that folder.

SmartScreen may say **Windows protected your PC** for the installer or
the app. Check the filename under **More info** before choosing **Run
anyway**. If Smart App Control or a managed policy blocks the file and
there is no override, leave the protection enabled and contact IT.

macOS (Apple Silicon)
~~~~~~~~~~~~~~~~~~~~~

* **Disk image**. Open ``bm3dornl-<version>-macos-arm64.dmg``, drag
  ``bm3dornl.app`` into **Applications**, eject the disk image and open the
  app from **Applications**.
* **Homebrew**. The project cask installs the same app. Its installation
  script removes quarantine attributes from the app, so review the
  `cask <https://github.com/ornlneutronimaging/homebrew-bm3dornl/blob/main/Casks/bm3dornl.rb>`_
  before installing.

  .. code-block:: bash

      brew install --cask ornlneutronimaging/bm3dornl/bm3dornl

If macOS says it cannot verify the app, close the alert without moving the app
to the Trash, then go to
**System Settings → Privacy & Security** and scroll down to **Security**.
Choose **Open Anyway** for bm3dornl, then confirm and enter your login password.
The button appears for about an hour after you try to open the app. If a managed
Mac does not show it, contact IT. See
`Apple's guidance on opening apps <https://support.apple.com/en-us/102445>`_.

Disk images up to 0.15.0 contain an incomplete app signature, so macOS can
report that the app is damaged and offer no **Open Anyway** button. Use a later
disk image. If macOS reports damage in a later release, or malware in any
release, stop and check the download with IT.

Python requirements
-------------------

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

    pip install "bm3dornl[gui]"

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

License notices
---------------

In releases after 0.15.0 these packages hold ``THIRD-PARTY-NOTICES.txt``. It lists the
libraries and fonts built into bm3dornl, with their license texts.

* **Python packages**, library and GUI: in the ``licenses`` folder of the installed
  ``.dist-info`` folder. ``pip show -f bm3dornl`` and ``pip show -f bm3dornl-gui`` list
  the paths.
* **macOS app**: Control-click the app, choose **Show Package Contents** and open
  ``Contents/Resources``.
* **Windows zip and installer**: beside ``bm3dornl.exe``. The installed app also has
  ``NSIS-LICENSE.txt`` for the installer itself.
* **C library**, with CMake or Conan: in ``share/licenses/bm3dornl``.

The ``bm3d_core`` crate on crates.io does not hold the file.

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

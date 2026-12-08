GUI Application
===============

BM3DORNL includes a standalone GUI for processing tomography data.

Installation
------------

Install a released binary for Linux x86_64, macOS Apple Silicon, or Windows x64
and ARM64:

.. code-block:: bash

    # Install with the main package
    pip install bm3dornl[gui]

    # Or install separately
    pip install bm3dornl-gui

On Windows, releases after 0.12.1 also have a portable zip that needs no Python.
See :doc:`installation`.

For a clone, use Pixi. Follow the README's
`How to install <https://github.com/ornlneutronimaging/bm3dornl#how-to-install>`_
section.
Pixi does not run on Windows; :doc:`installation` gives the Windows build steps.

.. code-block:: bash

    pixi run gui

Launching
---------

The released binary installs a ``bm3dornl-gui`` command:

.. code-block:: bash

    bm3dornl-gui

Features
--------

**Data Loading**

- Load HDF5 files with interactive tree browser for dataset selection
- Load TIFF files (single images or stacks)
- Support for 2D and 3D datasets
- Automatic data type detection

**Visualization**

- Interactive slice viewer with a slice slider and scroll-wheel zoom
- The histogram shows pixel counts by default. **Log** plots log10(1 + count).
  **Normalized** scales the tallest bar to one after any log transform.
- Vertical lines mark the display limits. **95%**, **98%** and **99%** set
  the window to the central interval of the slice or selected ROI. Compare
  uses the original slice for this interval. **Auto** restores the full range.
- The Difference panel uses symmetric limits around zero. **Difference |Δ|**
  selects the percentile of absolute differences across the whole slice.
  The default is 95% so a few extreme differences do not hide smaller ones.
- Side-by-side comparison of original and processed images

**Processing**

- Adjust parameters before starting processing
- Support for both ``generic`` and ``streak`` modes
- View the processed result after the run finishes

**ROI Selection**

- Shift+drag to select a region of interest
- Histogram updates to show ROI statistics
- Useful for evaluating local noise characteristics

**Export**

- Export processed data to TIFF format
- Export to HDF5 format
- Batch export of full stacks

Keyboard Shortcuts
------------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Shortcut
     - Action
   * - Cmd+O (Ctrl+O on Linux and Windows)
     - Open a file
   * - Cmd+S (Ctrl+S on Linux and Windows)
     - Save
   * - Cmd+Enter (Ctrl+Enter on Linux and Windows)
     - Process with the current parameters
   * - Esc
     - Cancel processing
   * - Left / Right arrow
     - Previous / next slice
   * - Scroll wheel
     - Zoom in and out
   * - Drag
     - Pan image
   * - Shift + Drag
     - Select ROI for histogram

Workflow
--------

1. **Load data:** Click "Open" and select an HDF5 or TIFF file. For HDF5,
   select a dataset in the tree browser.

2. **Adjust the view:** Use the window and level controls for contrast. Use the
   slice slider for a three-dimensional stack. Use the scroll wheel to zoom.

3. **Select parameters:** Set the denoising parameters before processing.

   - Mode: ``streak`` for ring artifacts, ``generic`` for random noise
   - Sigma: Leave "Auto" on for the streak modes. ``generic`` mode needs a
     manual value, because "Auto" measures streak amplitude. In ``streak``
     and ``generic`` mode a manual value also denoises the image, and too
     high a value removes sample detail; check the Difference panel. In
     ``multiscale streak`` mode a manual value sets the streak-detection
     thresholds
   - Other parameters: Start with the defaults

4. **Process:** Click "Process" to apply denoising. Results appear after the run
   finishes.

5. **Evaluate:** Compare the result with the original in split view. Select a
   region of interest with Shift+drag to inspect local noise statistics.

6. **Export:** Save the result as TIFF or HDF5.

Input Data
----------

The Multiscale Streak method asks what the loaded data holds. Check the
open-beam background in the image. Choose **Transmission (background ≈ 1)**,
the default, for normalized I/I0 data with a dark sample. The pipeline takes
the logarithm itself and removes detector-gain streaks as multiplicative
errors, so the Difference panel follows the sample's shape: stripes are strong
in the bright background and fade inside dense regions. Choose **Attenuation
(background ≈ 0)** for -ln(I/I0) data with a bright sample; the logarithm is
skipped. Attenuation chosen for transmission data removes the streaks as
additive offsets: the Difference panel shows clean uniform stripes, but dense
regions are over-corrected and rings appear after reconstruction. Transmission
chosen for attenuation data takes a second logarithm and the output is
unusable.

Tips
----

- **Use streak mode:** Choose ``mode="streak"`` for ring artifacts.

- **Check the histogram:** A narrower histogram can indicate less noise.

- **Use ROI selection:** Select flat regions to evaluate noise reduction.

- **Inspect the difference:** In streak mode, removed content should be mainly
  vertical streaks. Horizontal structure may indicate signal loss. With
  Transmission input, the streaks fade inside dense regions; see `Input Data`_.

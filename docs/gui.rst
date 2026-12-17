GUI Application
===============

BM3DORNL includes a standalone GUI for processing tomography data.

Installation
------------

See :doc:`installation` for the Windows installer and portable zip, the
Apple Silicon disk image and Homebrew cask, and unsigned app warnings.
These standalone options work without Python.

For Linux x86_64, macOS Apple Silicon, or Windows x64 and ARM64, you can
also install the GUI with Python.

.. code-block:: bash

    # Install with the main package
    pip install "bm3dornl[gui]"

    # Or install separately
    pip install bm3dornl-gui

For a clone, use Pixi. Follow the README's
`How to install <https://github.com/ornlneutronimaging/bm3dornl#how-to-install>`_
section.
The project's Pixi environment targets Linux and macOS.
See :doc:`installation` for Windows build steps.

.. code-block:: bash

    pixi run gui

Launching
---------

The Python wheel installs a ``bm3dornl-gui`` command:

.. code-block:: bash

    bm3dornl-gui

For TIFF input, a launcher can specify the detector explicitly:

.. code-block:: bash

    bm3dornl-gui --detector qhy scan.tif
    bm3dornl-gui --detector qhy folder-of-slices

A folder argument opens a TIFF sequence in natural filename order.
The viewer remembers the identity of each loaded file so a rename or
retargeted symbolic link cannot turn the original into an export target.

The setting applies to every TIFF stack or sequence opened in that session.
Names are case-insensitive. **timepix** transposes each page, **ccd** rotates
it 180 degrees, and **qhy** rotates it 90 degrees counterclockwise before
display and processing. Omit the option or use **as-is** to keep page order
and orientation unchanged. A missing or unknown name exits with code 2.
HDF5 input is unaffected. Exports, including HDF5 returns to the launcher,
restore the input file's orientation.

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
  the window to the central interval of the slice or selected ROI.
  **Auto** restores the full range.
- **Link windows** starts on for each dataset. Compare uses Original for
  shared intervals. Uncheck it to adjust Original and Processed independently.
  In Compare, select the image beside **Adjust**. Each image has its own
  colorbar. Original limits use solid lines and Processed limits use dashed
  lines when the ranges differ. Linking again keeps the selected manual
  limits. In Compare, linked Auto follows Original on the current slice.
  A rerun keeps the selection in Compare and shows Processed in Single.
  Display limits never affect export.
- The Difference panel uses symmetric limits around zero. **Difference |Δ|**
  selects the percentile of absolute differences across the whole slice.
  The default is 95% so a few extreme differences do not hide smaller ones.
- Side-by-side comparison of original and processed images

**Processing**

- Adjust parameters before starting processing
- Denoise volumes with BM4D, process individual planes with Generic BM3D or remove streaks
- View the processed result after the run finishes

**ROI Selection**

- Shift+drag to select a region of interest
- Histogram updates to show ROI statistics
- Useful for evaluating local noise characteristics

**Export**

- Export a TIFF stack or a TIFF sequence of individual slices
- Export to HDF5 format
- Batch export of full stacks

BM4D for reconstructed volumes
------------------------------

1. Open a 3D HDF5 dataset, TIFF stack or TIFF sequence. Select **BM4D**
   under **Method** and click **Process**. The normal profile estimates
   Gaussian noise automatically. Axis mapping only changes the view.
   With fewer than 88 slices along the first axis, BM4D runs without
   column-noise detection. Increasing slab depth cannot enable it.
   If available RAM is unknown or may be insufficient, choose **Cancel**
   or **Run anyway**.
2. The first scan shows planes read and the total number of planes.
   Repeat scans count plane reads without a known total. Filtering then
   counts reference cubes across both stages and all scales. **Cancel** or
   Esc requests a stop at the next slab or progress update. A batch can take time.
   A cancelled or failed run keeps the last completed result. Open
   **Details** on an error to see the full diagnostic.
3. **Last result** shows the estimated or supplied sigma in input units.
   Use **Compare** to check for loss of weak features near noisy columns.
   Try **Generic** for independent planes or strongly unequal voxel spacing.
   BM4D can be substantially slower. It uses all three axes.
4. The slider defaults to **Smoother** (0). If fine structures look too
   smooth, turn on **Expert mode** and move the slider toward **More detail**
   (1). Its accessible name is **Detail**. Compare small structures in two views.
   Grain and changes in noise between slices can become
   more visible. Check strong features inside detected noisy columns,
   where increasing detail can suppress them. The finer result gets the
   slider value squared as its weight, or 25% at 0.5. Most of the change
   happens in the upper half. Intermediate settings run both filters.
   At 0.5, expect about twice the processing time of the default setting.
5. Check the box beside any numerical override you want to set.
   Sigma is in input units. **Reset BM4D defaults** clears overrides.
   The cube and search menus offer powers of two and odd widths respectively.
   If the cube edge is smaller than the default step of 3, check **Step**
   and choose a spacing that fits before processing. Hiding the controls
   retains overrides. See :doc:`parameters`.

Test a region
-------------

Choose the method and settings, then click **Test region…**. The three
views average finite input values along D0, D1 and D2. Large projections
group voxels into display pixels. The calculation runs in the background
and reports planes read. **Cancel** or Esc closes the projection dialog.
Completed projections are reused until you load another dataset.

Drag a rectangle or resize its edges to update the visible axes. The other
views show the same box. For an exact selection, tab to **First** and
**Last** on each axis. Both endpoints are included and count from 1.
Moving First beyond Last advances Last to the same slice.
The dimensions underneath give the crop size in voxels. **Reset** restores
the centered box. **Whole volume** selects all slices. These coordinates
refer to the input after any detector orientation, independent of the
viewer's axis mapping.

Click **Process region** or press Cmd+Enter (Ctrl+Enter on Linux and
Windows). Plane methods filter the complete planes of the selected slices
with the same gray range and scales as a full run.

BM4D uses the full volume's gray range at full resolution. With automatic
sigma, it estimates noise from the selected region and its neighbors.
Coarser scales also measure their gray range locally, so a preview can
differ from a full run. BM4D aligns the box to the reference and binning
grids and expands it to retain the full run's scales. This can require
much of a small volume. The preview trims the extra voxels before display
and export.

The **Region preview** compares the cropped original, processed result and
difference. **Save crop…** or Cmd+S (Ctrl+S) exports only the selection.
**Edit region** returns to the box. **Back to full volume** leaves the
full result unchanged. Reopen **Test region…** to try another method with
the same box. The preview shows the slice position in input coordinates.
Esc asks before discarding an unsaved preview. Loading another dataset
clears the selection.

TIFF image descriptions and HDF5 dataset attributes include run settings
and bounds for each axis. For example, D0 slices 3 through 7 are stored
as ``region_start_d0 = 2`` and ``region_end_d0 = 7``. All stored bounds
are zero-based with an exclusive end. ``context_start_d0`` and
``context_end_d0`` include the extra voxels used for filtering.
``disk_offset_d0`` and ``disk_end_d0`` locate the saved crop in the
original file orientation. TIFF sequences retain the selected source names.
The ``scale_count`` field counts filtered scales including full resolution.
A BM4D pass that skips filtering records zero.

Temporary storage and saving
----------------------------

For every method and source data type, the GUI stores the input as float32
in the temporary folder, using 4 bytes per voxel. BM4D needs another 4 bytes
per voxel for output, plus 4 more if you keep a result during a retry.
Slab buffers, overlapping planes and binned levels still need RAM.
See :doc:`generic-volume` for a memory budget.

Choose **Save** → **TIFF sequence** → **Save folder…** and enter a new
folder name in the save dialog. Each file holds one 32-bit float plane in
source order, regardless of the display axes. Sequence input keeps the
original filenames, including gaps and extensions. Other inputs use
``slice_000000.tif``, ``slice_000001.tif``, and so on, widening the numbers
together if needed. Each BM4D result or difference slice includes the run
settings in its TIFF image description.

The folder appears only when all slices are ready. Choose a new name
outside the input folder. The save never replaces a folder, file or
symbolic link at that name, even one created while the slices are written.
Some drives, such as exFAT and some network drives, cannot move a folder
without risking replacement. There the GUI leaves the destination untouched,
keeps every slice in the staging folder it shows, and you rename that folder.
On Unix the kept folder stays private after you rename it, so change its
permissions if others need to read it. On Windows it inherits the access of
the folder that contains it.
Cancellation or an incomplete write discards staged slices.
If publication fails, the error shows the visible recovery folder.
**Details** includes both the requested and recovery paths.
On Unix the finished folder inherits normal creation permissions and group
rules from its parent. If you are not in the group of a folder that passes
its group to new files, the sequence save stops. Single-file saves and launcher
returns also reject overwriting an input file. This includes renamed inputs,
their replacements and HDF5 files supplying linked or virtual datasets.
An HDF5 input also reserves the filenames declared by external links,
virtual datasets and external raw storage, even if a file is missing.
Choose a different name for the output, sequence folder and each slice.
The check ignores case and applies in every folder, including launcher
returns. This prevents a new file from changing what the input reads.
If a link chain or search prefix leaves file identities uncertain, choose
a new destination. If a nested source cannot be traced or its name is a
pattern, saving is disabled until you open the data file directly.

**Save** writes in the background and counts planes. **Difference** subtracts
one plane at a time. Allow space in the destination folder for a full new
float32 file plus format overhead. The original destination remains in place
until the new file is ready. **Cancel export** or Esc stops between planes.
For single files, saving finishes once all planes are written. A pending export also blocks
closing a minimized window. Use a regular file path for single-file exports and
``--called-from-app``. Both reject symbolic links before writing.
When replacing an existing file, reopen the path to read the new data.
An open handle still refers to the old file.

If the final permission change or rename fails, or the destination changes
during export, BM3DORNL keeps the finished file separately. Open **Details**
for the recovery path. A failed launcher return also leaves the viewer open.
On Unix, new files follow the usual creation permissions. Replacements keep
the selected file's mode and group. If the system denies a group change,
the original file stays in place.

BM4D export settings
--------------------

**Processed** and **Difference** exports record the completed BM4D run.
In HDF5, look at the scalar attributes of the dataset selected in **Save**
(default ``/data``). In TIFF and BigTIFF, read the JSON object in the first
page's ``ImageDescription`` tag (270). **Original** and BM3D exports omit
these settings.

* ``method`` is ``BM4D``. ``version`` identifies the software release and
  ``precision`` is the calculation type (``float32`` in the GUI).
* ``output`` is ``Processed`` for the denoised values or ``Difference`` for
  the original values minus the denoised values.
* ``profile`` selects the ``normal`` or ``modified`` stage defaults. ``detail``
  is the slider value from 0 to 1.
* ``sigma`` is the global noise standard deviation in ``sigma_units``
  (``input intensity``). ``sigma_source`` is ``estimated`` or ``supplied``.
  To repeat an estimated run, keep automatic estimation on. Entering
  the recorded value manually selects a white noise model.
* ``step_size`` is the spacing between reference cubes in voxels.
  ``slab_depth`` counts planes per slab on axis 0.

The following settings contain an override or ``auto`` for automatic selection.

* ``signal_range`` is the intensity span used for normalization.
* ``threshold`` is the hard-threshold multiplier.
* ``cube_size`` and ``search_window`` are the block and search cube edge
  lengths in voxels. ``max_matches`` limits the number of cubes per group.

When filtering runs, the record also gives the full-resolution settings
for the primary filter (the smoother filter when blending).

* ``hard_cube_size`` and ``wiener_cube_size`` give the cube edge in voxels
  for the hard-threshold and Wiener stages, respectively.
* ``hard_max_matches`` and ``wiener_max_matches`` give the corresponding
  group limits.
* ``effective_threshold`` is the hard-threshold multiplier used and
  ``effective_search_window`` is the search cube edge in voxels.
* ``fine_wiener_cube_size`` gives the finer filter's Wiener cube edge in
  voxels only when the run blends both filters (0 < detail < 1).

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

   - Method: Streak for ring artifacts, Generic for separate planes or BM4D for a volume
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

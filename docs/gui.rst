GUI Application
===============

BM3DORNL includes a standalone GUI for processing tomography data.

Installation
------------

See :doc:`installation` for the Windows installer and portable zip, the
Apple Silicon disk image and Homebrew cask, and security warnings.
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

The setting applies to subsequent TIFF stacks and sequences until you load
settings with a different detector.
Names are case-insensitive. **timepix** transposes each page, **ccd** rotates
it 180 degrees, and **qhy** rotates it 90 degrees counterclockwise before
display and processing. Omit the option or use **as-is** to keep page order
and orientation unchanged. A missing or unknown name exits with code 2.
HDF5 input is unaffected. Exports, including HDF5 returns to the launcher,
restore the input file's orientation.

Error logs and crash reports
----------------------------

In the top bar, open **Diagnostics** and choose **On** under **Save error
logs and crash reports**. This shared setting starts off and persists across launches.
If the menu says recording is off here, choose **Start in this window**.
The same setting applies to windowless batch runs.
Reproduce the problem, then choose **Diagnostics** → **Open log folder**.

- Windows uses ``%LOCALAPPDATA%\bm3dornl\logs``.
- macOS uses ``~/Library/Application Support/bm3dornl/logs``.
- Linux uses ``$XDG_DATA_HOME/bm3dornl/logs`` or ``~/.local/share/bm3dornl/logs``.

Each session writes a ``gui-*.log`` file of about 1 MiB at most with the
version, OS, processor model when available, estimated parallelism, detected
instruction sets, volume shape, processing settings, save and region results
and error summaries. A Rust panic also writes a ``crash-*.txt`` report with the
source location and backtrace. Messages that could include private data are withheld.

On Windows, the app tries to record a crash in the diagnostic log. If the log
rotates during a crash, the crash entry may be lost even after it was written.
An unhandled native fault such as an illegal instruction or access violation
adds a ``CRASH`` line with the exception code and, when available, the faulting
module's file name and offset. The line can be missing if the fault leaves the process unable
to write it, and other abrupt terminations may leave only the log.

The files contain no input paths or file contents. The app does not upload diagnostics.
Review the files before sharing them. Choose **Off** to stop recording
in all copies of the GUI that share this folder. If a write is in progress,
recording stops in this window and a warning asks you to choose **Off**
again to stop the others. A write already underway can finish.

While diagnostics are on, every launch leaves a separate log, including
batch runs, dry runs and help requests. Files stay until you delete them.
The size limit applies to each log, so check the folder after repeated runs.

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
3. **Last result** shows the estimated, supplied or rounding sigma in input
   units, with a note when **Rounded integer data** could not apply.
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
   At 0.5, expect about twice the processing time of the default setting,
   and more with a manual Sigma.
5. Check the box beside any numerical override you want to set.
   Sigma is in input units. A value above the real noise can fade small features.
   **Reset BM4D defaults** clears overrides.
   With automatic sigma, **Rounded integer data** takes the noise as the
   rounding error of smooth, noiseless data rounded to integers 0-255.
   Noisy integers pass its check without warning and can read low or high,
   so leave it off for measured data. A positive manual sigma overrides it.
   The cube and search menus offer powers of two and odd widths respectively.
   If the cube edge is smaller than the default step of 3, check **Step**
   and choose a spacing that fits before processing. Hiding the controls
   retains overrides. See :doc:`parameters`.

Noise level for Generic and Streak
----------------------------------

Uncheck **Auto** to type the noise standard deviation (SD) as **Sigma**.
With **Data units**, the default, it is in the units of the loaded values.
Typing 3000 for 16-bit counts filters each eligible slice for a noise SD of
3000. The filter scales each slice to its own gray range, so the GUI divides
sigma by the range of each slice along the process axis. The rules below say
which slices are copied instead. **Volume range** shows the maximum minus the
minimum of the whole volume for comparison.

**Fraction of slice range** in the same menu takes 0 or a value above 1e-6
up to 0.5 instead, so the noise level follows the range of each slice.
The menu keeps one value for each unit and never converts between them. Zero
estimates the level in either unit, like **Auto**. That estimate measures
streaks, so set a positive sigma to remove white noise with Generic.

A rejected entry leaves the last valid value in place, says which values
are allowed and holds **Process**, **Test region…** and **Save settings…**
until you correct it. A nonzero entry never turns into the estimate.
These rules apply to data units:

- **Sigma over half the volume range:** Refused. Values within a range cannot
  show an SD above half of it. This limits what the data can show, not the
  real noise, which can be larger if the detector clipped it.
  The value is kept if you open a dataset with a smaller range,
  and **Process** waits for a new one. Batch runs refuse such an input
  before writing output, and settings with such a value do not load over
  an open volume.
- **Sigma more than half a slice's range:** That slice is copied. Filtering
  would pull it toward its minimum.
- **Sigma at most one millionth of a slice's range:** That slice is copied.
  The filter would replace so small a value with an estimate.
- **Constant slice:** Copied. A range of 1e-10 data units or less counts as
  constant, as it does in the filter.
- **Infinite values:** The run stops and names the slice, counted from 1.
  A fraction run does not check for them.
- **Log-transformed data:** Sigma is still in the units of the loaded
  values, so for attenuation data enter the SD of the attenuation.

After a run, a note counts the slices that sigma left unfiltered, gives the
reason and says whether to lower or raise sigma. It stays with the result
until another run completes. Constant slices are not counted. With Streak,
streaks in the copied slices are not removed.

NaN marks :ref:`missing pixels <missing-pixels>` with every method except
**BM4D** and with every sigma setting. The filter fills them, and they are NaN
again in the result. A note gives the number of NaN pixels in the processed
slices. BM4D stops with an error. In region and batch runs the error gives the
position of the first NaN or infinite value.

**Multiscale Streak** has no units menu. It works on the logarithm of
Transmission data, where one SD in data units has no single equivalent. Its
sigma is in log units, which are the input units for Attenuation data. With
automatic **Scales**, planes under 80 pixels wide have no coarse scale. The
method then runs Streak on the logged plane, and sigma is a fraction of that
plane's range.
The method reduces narrow stripes. Wide bands can stay; see
:ref:`which stripes it reduces <multiscale-limits>`.
**Fourier-SVD** does not use sigma. **BM4D** always takes sigma in input units.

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
and export. With **Rounded integer data**, a crop can pass or fail the
integer check differently from the full volume. The context shows an upper
bound on scales: an accepted estimate filters at most one, and a binned level
with constant values is skipped even with a fixed **Signal range**.

The **Region preview** compares the cropped original, processed result and
difference. **Save crop…** or Cmd+S (Ctrl+S) exports only the selection.
**Edit region** returns to the box. **Back to full volume** leaves the
full result unchanged. Reopen **Test region…** to try another method with
the same box. The preview shows the slice position in input coordinates.
Esc asks before discarding an unsaved preview. Loading another dataset
clears the selection.

Region crops and batch outputs record their settings. Full-volume exports of
the plane methods from the main window do not.
TIFF image descriptions and HDF5 dataset attributes include run settings
and bounds for each axis. For example, D0 slices 3 through 7 are stored
as ``region_start_d0 = 2`` and ``region_end_d0 = 7``. All stored bounds
are zero-based with an exclusive end. ``context_start_d0`` and
``context_end_d0`` include the extra voxels used for filtering.
``disk_offset_d0`` and ``disk_end_d0`` locate the saved crop in the
original file orientation. TIFF sequences retain the selected source names.
Generic and Streak runs with a positive sigma in data units record ``sigma``
with ``sigma_units`` set to ``input intensity``. Other runs of these methods
record ``sigma_random`` as a fraction of the slice range, or 0 when it was
estimated. Multiscale Streak records the value entered for that method. ``unchanged_slices``
counts selected slices copied because sigma did not suit their range. It
leaves out constant slices and is omitted when there are none.
The ``scale_count`` field counts filtered scales including full resolution.
It is zero when a BM4D pass skips filtering or when a sigma in data units
left every selected slice copied, including constant slices.

Settings and batch processing
-----------------------------

**Save settings…** writes a UTF-8 TOML file. **Load settings…** checks the
whole file, including inactive methods, before changing any controls.
A rejected field leaves the current settings and results intact. Display
options, filenames and dataset paths stay out of the file. A completed
result keeps the settings used to produce it. Settings saves also protect
the open volume's input files. If replacement is blocked, choose a new TOML
filename. Some unresolved HDF5 sources prevent all settings saves while the
volume is open.
New settings files inherit the usual folder permissions for a new file.
On Unix, replacing a file keeps its mode and group. If the selected
destination changes during saving, the error gives the recovery path.

Load settings before opening a TIFF if you want to change its detector
orientation. You can load settings with a volume open when the orientation
matches. HDF5 always uses stored axes. The last test box is saved if one
exists. Loading settings before opening data carries the box into the first
volume only if it fits. Otherwise the box is cleared.

A minimal version 1 file uses fixed defaults for omitted parameters::

   version = 1
   method = "generic"
   processing_axis = 1
   detector = "as-is"

Use ``generic``, ``streak``, ``multiscale-streak``, ``fourier-svd`` or
``bm4d``. The processing axis is 0, 1 or 2. The detector is ``as-is``,
``timepix``, ``ccd`` or ``qhy``. A saved file also contains:

* ``[plane]`` with ``auto_sigma``, ``sigma_random``, ``sigma_data``, ``patch_size``,
  ``search_window``, ``max_matches``, ``use_hadamard_fast_mode``,
  ``fft_alpha``, ``notch_width``, ``num_scales`` (0 for automatic)
  and ``log_domain_input``. Version 1 defaults to automatic sigma, a
  manual sigma of 0, patch size 8, search width 24, 16 matches,
  FFT alpha 1, notch width 2 and automatic scales. Fast mode and
  log-domain input are off.
  For a manual sigma in ``generic`` or ``streak``, set ``auto_sigma = false``.
  Then either set a positive ``sigma_data`` for data units, or remove
  ``sigma_data`` and set ``sigma_random`` for the fraction. With
  ``sigma_data = 0.0`` left in the file the noise is still estimated.
  For ``multiscale-streak``, set ``auto_sigma = false`` and ``sigma_random``.
  ``sigma_random`` is a fraction of the slice range, or in log units for
  ``multiscale-streak`` with a coarse scale. The optional ``sigma_data`` is
  in data units and replaces ``sigma_random`` in ``generic`` and ``streak``,
  even at 0. A file without it always uses the fraction. The GUI writes it
  when Generic or Streak is saved with **Data units** selected, also with
  **Auto** on, and keeps ``sigma_random`` beside it. Version 0.15.0 and
  earlier cannot read a file that contains it. A ``sigma_random`` of 1e-6 or
  less selects the estimate. A nonzero sigma that float32 rounds to 0 is
  refused.
* ``[bm4d]`` with ``profile`` (``normal`` or ``modified``), ``detail``
  and ``sigma``, ``signal_range``, ``threshold``,
  ``cube_size``, ``step_size``, ``search_window``, ``max_matches``
  and ``slab_depth``. Version 1 selects the normal profile, detail 0
  and automatic overrides by default. Saved overrides use ``"auto"``
  to retain profile adaptation or a number to pin the value. The optional
  ``strength`` multiplier defaults to 1 and is omitted when unset. A positive
  ``sigma`` requires strength 1. ``rounded_integers = true`` selects the
  rounding noise model and is omitted when off.
* An optional ``[region]`` with ``start`` and ``end`` arrays in D0, D1, D2
  order, zero-based with an exclusive end.

To check a folder of HDF5 scans and then run them without a display in
a shell that expands wildcards::

   bm3dornl-gui --batch settings.toml --output filtered --dataset /scan --dry-run scans/*.h5
   bm3dornl-gui --batch settings.toml --output filtered --dataset /scan scans/*.h5

Each input can be a TIFF stack, a directory containing one TIFF sequence,
or an HDF5 file. Without ``--dataset``, each HDF5 file must contain exactly
one 3D dataset. When several soft links lead to the same dataset, specify
its direct path, for example ``--dataset /entry/data/scan``. This skips
tree discovery and avoids following a chain of aliases.

A stack named ``scan.tif`` produces ``scan_processed.tiff``,
a sequence named ``scan`` produces a ``scan_processed`` folder and
``scan.h5`` produces ``scan_processed.h5`` with dataset ``/data``.
Use a separate output directory. Existing outputs and duplicate names
are rejected. The default processes the full input, even with a saved
box. Add ``--use-region`` to save only the filtered box. Filtering uses the
same surrounding data as **Test region**.

Preflight reads one volume at a time and checks shapes and destinations.
It rejects unresolved HDF5 sources, including missing virtual sources,
and any overlap with planned outputs. Each input reserves its declared
HDF5 target names across the whole batch, including individual output
slices. BM4D warns per input if its estimated memory use exceeds
available RAM or capacity is unknown.
Any preflight error stops the batch before it writes output. A dry run
leaves the output directory untouched and does not check write access.
A real run checks write access before filtering, then reads each input
again and verifies its source files and shape. Each read stages one
float32 volume in temporary storage, or 32 GiB for 2048³ voxels. A runtime
failure leaves completed outputs in place and processing continues with
the next input. Ctrl-C stops at a cancellation point and cleans up the
unfinished export. Progress and the summary print as plain text. A closed
progress or error stream leaves processing and exit status unaffected. Exit
codes are 0 for success, 1 for failure, 2 for usage errors and 130 for
interruption.

On Windows the executable attaches to the calling console for batch work.
For shells that launch graphical executables asynchronously, run it from
a command script or use ``start "" /wait bm3dornl-gui.exe`` with the same
arguments in Command Prompt, then check ``%ERRORLEVEL%``.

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
If the move to the requested name fails, the error identifies the folder
holding the slices or says it cannot be located, and **Details** includes the
requested and staging paths. On Unix, if the staging folder is replaced before
the move, the save stops and reports that nothing was published.
On Unix the finished folder inherits normal creation permissions and group
rules from its parent. If you are not in the group of a folder that passes
its group to new files, the sequence save stops. Single-file saves and launcher
returns also reject overwriting an input file. This includes renamed inputs,
their replacements and HDF5 files supplying linked or virtual datasets.
An HDF5 input also reserves the filenames declared by external links,
virtual datasets and external raw storage, even if a file is missing.
Choose a different name for the output, sequence folder and each slice.
The check ignores case and applies in every folder, including launcher
returns and settings files. This prevents a new file from changing what
the input reads.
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
page's ``ImageDescription`` tag (270). Full-volume **Original** exports and
BM3D exports omit BM4D settings. Region crops, including **Original**, carry
the run and region fields described in *Test a region*.

* ``method`` is ``BM4D``. ``version`` identifies the software release and
  ``precision`` is the calculation type (``float32`` in the GUI).
* ``output`` is ``Processed``, ``Difference`` or, for a region crop, ``Original``.
* ``profile`` selects the ``normal`` or ``modified`` stage defaults. ``detail``
  is the slider value from 0 to 1.
* ``sigma`` is the global noise standard deviation in ``sigma_units``
  (``input intensity``). ``sigma_source`` is ``estimated``, ``supplied`` or
  ``rounding``. With **Rounded integer data**, ``rounded_integers`` is
  ``true`` in TIFF metadata and 1 in HDF5 attributes, and
  ``rounding_fallback`` gives the reason when the option could not apply.
  Entering a positive recorded value manually selects a white noise model.
  Versions up to 0.15.0 filtered a supplied sigma at one scale. To repeat such
  a run with detail below 1 on a volume large enough for a binned level, use
  the recorded ``version``.
  The recorded ``sigma`` precedes strength and detail scaling. To repeat an
  estimated run, keep automatic estimation on and reuse the recorded
  ``strength``. To repeat a rounding run, also check **Rounded integer
  data** and reuse the other recorded settings.
* ``strength`` multiplies the estimated noise standard deviation and defaults
  to 1.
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
* ``scale_count`` counts the scales that ran, including full resolution.
* ``fine_wiener_cube_size`` gives the finer filter's Wiener cube edge in
  voxels only when the run blends both filters (0 < detail < 1).
* ``fine_search_window`` gives the finer filter's search cube edge for the
  same runs. With a supplied sigma it can exceed ``effective_search_window``.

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
     manual value, because "Auto" measures streak amplitude. Enter the noise
     SD in the units of your data. In ``streak``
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

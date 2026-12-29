# Changelog

## 0.17.0 - 2026-12-29

### Changed

- The README, the documentation, the docstrings and the GUI no longer promise
  that Multiscale removes wide streaks. It reduces narrow stripes, and wider
  ones in some scenes. Wide bands can stay, also when nothing moves: the coarse
  levels skip groups with a column that varies strongly over the views. The
  filter is unchanged.
- The docstrings of the multiscale functions in `bm3d_rust` say that the input
  is linear transmission data unless `log_domain_input=True`.

### Fixed

- **Behavior change** — `bm3d_ring_artifact_removal` returns float32 for
  integer and boolean 3D stacks in single-scale streak and generic mode, as it
  already did for 2D input, multiscale and Fourier-SVD. The result used to be
  converted back to the input type. For integers that cut off fractions, and in
  unsigned types it turned results of -1 or below into values near the type's
  maximum, 65535 for uint16. For booleans every result other than zero became
  true. Results equal those of the same stack converted to float32 first.
  `fourier_svd_removal` changes in the same way. Filter integer and boolean
  stacks again if you kept results from an earlier version.
- The result of a uint8 or uint16 stack takes four or two times the memory of
  the input. Code that needs integers must round and clip the result itself.
  Assigning it into an integer array still cuts off fractions and can wrap.
- float32 and float64 stacks keep their values. In single-scale streak and
  generic mode they also keep their type. Multiscale and Fourier-SVD stacks
  return float32, as before.
- **Behavior change** — NaN in a Python sinogram or stack marks a missing
  pixel in every mode and in `fourier_svd_removal`. It is filled from the valid
  views of its column before filtering and is NaN again in the result. One NaN
  used to switch off the scaling of a whole single-scale stack, so a
  `sigma_random` set by hand filtered every slice far too weakly or too
  strongly. Pixels near a NaN stayed without denoising, Fourier-SVD returned
  the whole slice as NaN, and multiscale could replace NaN with a number.
  Filter such data again if you kept results from an earlier version. Data
  without NaN gives the same result. The image and stack filters of the
  `bm3d_core` crate treat NaN in the same way.
- **Behavior change** — The GUI and batch runs treat NaN like the Python
  functions with Generic, Streak, Multiscale Streak and Fourier-SVD, for every
  sigma setting, and a note gives the number of NaN pixels. A sigma in data
  units used to stop the run. With Auto or a fraction, pixels near a NaN stayed
  without denoising, Fourier-SVD saved whole slices of NaN and Multiscale
  Streak replaced NaN with a number, all without a warning. Process such files
  again. BM4D and the C library still refuse NaN.
- In single-scale modes, columns without a valid pixel do not enter the
  automatic noise estimate. Beside a wide region of NaN the result can still be
  less clean than without it. On synthetic images with values from about 0.4 to
  1, these shares of NaN columns gave a larger rms error than 0.16.0:
  - Streak, 19 to 28% split between both edges, where the region ends close to a
    sharp object border. Largest loss at 25%: 0.0126 instead of 0.0092.
  - Streak, 60 to 70% in the middle. Largest loss at 65%: 0.0183 instead of
    0.0124. With sigma set by hand, both ranges start one percentage point lower.
  - Multiscale, 4 to 6% and 22 to 29% split between both edges. Largest loss at
    23%: 0.0210 instead of 0.0144. That is also worse than the unfiltered image,
    0.0158.
- A single-scale stack that holds both NaN and infinity stops with the same
  error as one that holds only infinity. It used to run without scaling.
- On macOS and Linux, turning error logs off in the GUI could fail with
  "Diagnostics are busy" while the program was starting another one.

## 0.16.0 - 2026-12-25

### Added

- Install the C and C++ library with Conan 2 from an archive on the GitHub
  release, without Rust or a clone. Archives for Linux x86_64 (run with glibc
  2.28 and 2.34), macOS ARM64, Windows x64 and Windows ARM64 (#197). The Linux
  archive needs glibc; Conan refuses it on musl systems such as Alpine.
- `THIRD-PARTY-NOTICES.txt` includes license texts for libraries and fonts built into
  bm3dornl. The `bm3dornl` and `bm3dornl-gui` packages on
  PyPI, the macOS app, the Windows zip and installer, and the C library with CMake
  or Conan carry it. The `bm3d_core` crate on crates.io does not. The GUI wheels and
  the macOS app also carry the bm3dornl license.
- Type the noise standard deviation in the units of your data for the GUI's
  **Generic** and **Streak** methods (#193). Entering 3000 filters each
  eligible slice at 3000, whatever its gray range. A slice is copied, and a
  note says why, when sigma is more than half its range or at most one
  millionth of it. NaN or infinite values stop the run. **Fraction of slice
  range** stays available in the units menu.
- Settings store the value as `plane.sigma_data`, also with **Auto** on when
  Generic or Streak is saved with **Data units** selected. 0.15.0 and earlier
  cannot read such a file. For Generic and Streak, files without the key keep
  their meaning and results. Region crops and batch outputs record the value
  and its units.

### Changed

- **Behavior change** — BM4D results with a hand-set sigma change at detail
  below 1 on volumes large enough for a binned level: at least 32 voxels on
  every axis and, for square planes, 128 pixels wide. The smoother filter now
  uses the same binned levels and search widths as automatic estimation, with
  a white-noise model. At the default detail it is about two to three times
  faster, and often cleaner. A sigma set above the real noise can fade small
  features more than before. The finer filter keeps one scale and the
  11-voxel search, so raising detail with a hand-set sigma is slower than the
  default detail. The filtered values are unchanged at `detail=1`, for
  automatic sigma, accepted `rounded_integers` data, the modified profile and
  smaller volumes, and for Rust calls without `Bm4dAdaptation` (#239).
- To repeat a run with a hand-set sigma and detail below 1 from 0.15.0 or
  earlier, install the recorded version. Rust callers can set
  `Bm4dAdaptation::binned_levels` to 0.
- **Behavior change** — the GUI's **Sigma** field for **Generic** and
  **Streak** now starts in **Data units**. It was a fraction of the slice
  range. To enter a fraction such as 0.05 as before, choose **Fraction of slice
  range** in the units menu; in data units the same number can be too small to
  filter anything.
- BM4D run information gives the finer filter's search width as
  `fine_search_window` when a run blends both filters.
- The BM4D memory warning also counts the larger groups that a strong hand-set
  sigma can select, the longest passes of a detail blend and the planes kept
  for column correction, so it can appear for smaller volumes than before.
- Rust: `Bm4dRun` has the new public fields `fine_search_window` and `scales`.
- A plane-method sigma outside its limits keeps the last valid value and
  explains the limit. It no longer jumps to 0.5, and a nonzero entry no longer
  selects the automatic estimate. Settings files with a nonzero sigma that
  float32 rounds to 0 are refused.
- Slice numbers in the GUI's processing errors count from 1 in the full volume.

### Security

- Opening a crafted HDF5 file in the GUI or a batch run could crash the program
  or run code from the file (RUSTSEC-2026-0719). It affected files that hold an
  enum type wider than 8 bytes. The update makes reading these unsupported types
  safe: loading such data reports an error. If you open files from sources you do
  not trust, update from 0.15.0 or earlier. The GUI bundles HDF5 2.3 in place of
  2.2.

### Fixed

- `scale_count` in files saved by the GUI and batch runs counts only the BM4D
  scales that ran. It included binned levels skipped for constant values or a
  zero noise estimate. The region preview shows the planned number as an
  upper bound.
- A detail blend of an odd number of planes in single-plane slabs reserves
  enough memory. Its buffer grew during the run. The filtered values were
  correct.
- The app in the macOS disk image has a complete ad hoc signature, so macOS can
  offer **Open Anyway** instead of reporting that a downloaded copy is damaged.
  The app still has no Apple Developer ID and is not notarized (#192).
- On Linux, a program that the GUI opens during a save or load could keep the
  HDF5 file locked until it closed. Opening the file then failed with "unable
  to lock file".

## 0.15.0 - 2026-12-21

### Added

- Turn on **Diagnostics** in the GUI to save local error logs and Rust
  panic reports for GUI and batch runs. Logs name the processor model when
  available and its instruction sets. On Windows the app attempts to record
  unhandled native faults with the exception code and, when available, the
  module. The app never uploads these files.
  The Windows BM4D crash (#230) is not confirmed fixed.
- Adjust BM4D smoothing with `strength` in Python or **Strength** in GUI
  Expert mode while keeping automatic noise estimation. The default is 1.
- Opt in to a rounding noise model with `rounded_integers=True` in
  `bm4d_denoise` and `bm3d_rust.estimate_noise_sigma_3d_rust`,
  `Bm4dOptions::rounded_integers` and `estimate_noise_sigma_3d_with` in
  Rust, or **Rounded integer data** in GUI Expert mode. Use it for smooth,
  noiseless data rounded to integers 0-255: automatic sigma then becomes the
  rounding error of voxels off plateau levels and their face neighbors, or of
  the whole volume without a plateau. The check tests only the working
  values, so noisy integers can pass without warning and read low or high.
  Rings or gradients can read low, and small crops can read high. With
  automatic sigma, finite values outside that integer grid in working
  precision trigger ordinary estimation, a warning in Python and a
  `rounding_fallback` reason on Rust's `NoiseEstimate` and `Bm4dRun`;
  filtering still rejects empty or non-finite volumes. A positive sigma
  overrides the request without a fallback warning. To repeat a rounding
  run, keep sigma automatic and reuse the option and strength. Results
  without the option are unchanged.
- Save and load versioned TOML settings in the GUI or run the same filters over many inputs with `--batch`, `--dry-run` and optional `--use-region`.
- **Test region** lets you choose a box on three mean projections, compare a filtered preview and save the crop with its input coordinates.
- The GUI can adjust Original and Processed contrast separately, save float TIFF slices with their original names, and orient TIFF input with `--detector`.

- Windows x64 and ARM64 users can install BM3DORNL for their account without
  administrator rights, launch it from Start and remove it from Installed apps.
- C and C++ programs can filter strided sinograms and stacks in float32 or
  float64 through shared or static libraries with CMake and Conan 2 support.
- A multiscale threshold sweep scores residual stripes near walls and far
  from walls alongside unstriped controls, retaining the 3.5 default (#116).

### Changed

- Rust: `Bm4dOptions` and `Bm4dConfig` have new public fields `strength` and
  `rounded_integers`, and `Bm4dRun` has `rounding` and `rounding_fallback`.
  Exhaustive struct literals and patterns must add them or use `..`.
- The GUI refuses to save over an input file, including a renamed or replaced
  input and HDF5 files that supply linked or virtual datasets. It also keeps
  the file names those links declare free, and disables saving when a nested
  HDF5 source cannot be traced.

- BM4D runs about 8 to 9% faster with the same output (#223).
- BM4D frees each slab before combining scales, lowering peak memory by up
  to 66 MiB on a 512³ float64 volume with the same output.
- The BM4D memory warning estimates the RAM a run adds, including noise
  estimation, plus 20% for freed buffers the allocator keeps, instead of
  121% of the volume. Memory-mapped input and output pages no longer count
  toward it.
- Single-scale generic and streak stacks raise `ValueError` for negative
  `threshold`, zero `search_window`, nonpositive `sigma_map_smoothing` when estimating
  a noise map, or an intensity range too wide for float32. Ctrl-C is checked after every plane, even without progress reporting.
- **Behavior change** — Single-scale `mode="streak"` (the default for 2D
  sinograms and 3D stacks) adjusts weak column corrections. This also applies
  to the zero-scale multiscale fallback, `estimate_streak_profile` and the C
  image and stack functions `bm3dornl_image_f32`, `bm3dornl_image_f64`,
  `bm3dornl_stack_f32` and `bm3dornl_stack_f64` in `BM3DORNL_STREAK` mode.
  The filter estimates each column's uncertainty from the data
  using positive autocorrelation pairs up to half the view count, with
  local-mean debiasing when applicable, a positive pooled noise floor, and
  two-view scan protection, shrinking only column
  corrections that are not clearly larger than their uncertainty and backing off
  automatically by view count (full weight at 90 views, zero at 50 or fewer) and
  estimated inter-view correlation (#103). Clear columns
  and few-effective-view columns in longer scans keep the unrestricted
  output bit for bit. In weak low-photon scans with more than 50 views,
  the adjustment can reduce column error and central rings after ramp back
  projection.

### Fixed

- The viewer reports where it kept a completed TIFF or HDF5 export after
  publication failed, including for launcher returns. If it cannot locate a
  sequence folder, it reports that separately.

- The BM4D editor keeps the last valid Sigma and blocks Process, Test region
  and Save settings after an invalid entry. Returning to the field, resetting,
  switching methods, loading valid settings or selecting automatic estimation
  clears the warning.
- `bm4d_denoise` identifies `return_info` in the error message when the value
  is not a Python or NumPy boolean.
- Python stack calls reject unknown modes and nonpositive `batch_size` values
  before allocating output. The `fourier_svd` mode applies Fourier-SVD and BM3D
  to each sinogram independently.
- Multiscale streak removal protects detected walls and thin layers between
  different levels. It corrects nearby stripes that return to the same
  level or slope within half a coarse patch. Weak or touching stripes can
  remain, and a noisy slope can hide a wall (#167).

## 0.14.0 - 2026-12-16

> **BM4D is a prototype in this release.** It reduces random noise in
> reconstructed volumes and removes streaks and rings less well than BM3D. For
> streaks and rings, use the BM3D **Streak** or **Multiscale Streak** method.
> BM4D can leave bright lines within about four planes of strong dark streaks,
> up to about 11% of the streak's strength in one test scan. Check those planes
> in the original volume. BM4D is also slower (about 2 to 4 times in our tests)
> and can remove very small pores or soften fine detail in very noisy scans. Its
> results and settings may change in later releases.

### Added

- BM4D denoises reconstructed volumes across all three axes. Rust offers
  reference and parallel filters, and Python exposes `bm4d_denoise` (#199, #203).
- BM4D processes volumes in slabs and supports memory-mapped NumPy input
  and output (#204).
- BM4D estimates spatially varying and correlated noise. With fewer than
  88 planes along axis 0, filtering runs without column-noise detection (#207).
- The GUI offers BM4D under **Method**. Both the GUI and Python report
  progress and support cancellation (#208).
- GUI saves run in the background and can be cancelled between planes. If
  another file appears at the destination or replaces the selected file,
  the GUI saves the export separately (#208).
- BM4D’s `detail` setting in Rust, Python and GUI Expert mode trades smoothing
  for finer structure and more grain. The default is zero. Intermediate
  settings run both filters and take longer (#213).
- BM4D records settings, noise level and software version in HDF5 and TIFF
  exports of results and differences. Python callers can request this
  information with `return_info=True`. The GUI shows the estimated or
  supplied sigma in input units (#216).
- BM4D warns before a run if available RAM is unknown or may be insufficient.
  The GUI lets you choose whether to continue and shows the number of planes
  read out of the total for the first scan (#216).
- The volume denoising guide explains how to choose a processing axis
  and set sigma in Python and the GUI (#201).

### Changed

- **Behavior change** — **Save** and `--called-from-app` reject symbolic
  links and other non-regular destinations. They replace an existing file
  by renaming it and putting the completed export in its place. Readers
  with an open handle must reopen the path to see the new data (#208).
- **Behavior change** — Opening a volume in the GUI requires 4 bytes per
  voxel in the temporary folder for every method and source data type.
  A 2048³ volume needs 32 GiB just to open (#208).
- **Behavior change** — GUI histograms default to raw counts and the
  difference view defaults to the 95th percentile of absolute differences.
  Optional peak normalization, log scaling, window markers and 95%, 98%
  and 99% display intervals help inspect contrast (#202).
- The GUI labels sigma in fractions of the slice range for Generic and
  Streak and in log-data units for Multiscale Streak. Generic warns that
  Auto estimates streak noise (#200).

### Fixed

- With automatic sigma, BM4D reduces bright echoes it can introduce beside
  strong dark streaks. Some echoes remain; see Known limitations in the guide
  "Denoising a reconstructed volume" (#218).
- BM4D reduces errors in automatic noise estimates near flat regions,
  smooth gradients and boundaries between materials (#209, #212).
- Python validates BM4D `detail` values. The GUI applies pending edits
  before processing or leaving Expert mode and labels the slider for
  screen readers (#214).

### Internal

- CI runs GUI and I/O tests and checks that the GUI compiles on Windows (#211).
- Windows CI tests BM4D and temporary volume storage. Linux CI checks BM4D
  determinism across thread counts and noise estimation on smooth signals (#216).

## 0.13.0 - 2026-12-07

### Added

- Windows builds for x86_64 and ARM64: `bm3dornl` wheels for Python 3.12 to
  3.14, the `bm3dornl-gui` wheel, and a portable GUI zip per architecture on
  each GitHub release. HDF5 thread safety is off on Windows, where HDF5 does
  not support it with a static build; the HDF5 crate already serializes every
  call (#190).
- Windows GUI: the exe carries the bm3dornl icon and version information, and
  opens no console window. Run from a terminal, `--help` and argument errors
  still print there, and closing that terminal does not close the GUI (#190).
- GUI: TIFF stacks and TIFF sequences with 16-bit float pixels load, in the
  usual BlackIsZero layout (#185).
- GUI keyboard shortcuts: Cmd+O opens a file, Cmd+S saves, Cmd+Enter
  processes, Esc cancels processing, and the left and right arrows step
  through slices. Linux and Windows use Ctrl in place of Cmd. Button tooltips show the
  shortcuts (#186).
- GUI: error messages say what to do next. A load or return error also has
  the full message behind a Details toggle, a Copy button that writes the
  home folder as `~`, and a dismiss button. The HDF5 dataset tooltip names
  the data type (#186).
- GUI: setting `RUST_LOG` writes log records to stderr, for example
  `RUST_LOG=egui_wgpu=debug` names the graphics backend and adapter. Logging
  is off when `RUST_LOG` is unset (#190).

### Changed

- **Behavior change:** `sigma_random` defaults to `0.0` in Python and in
  `Bm3dConfig`, which estimates the noise level from each sinogram. The old
  default, `0.1`, also denoised the sinogram itself and removed sample
  detail on measured data. Pass `sigma_random=0.1` for the old single-scale
  output (#189).
  - The estimate is the column-to-column streak amplitude. Generic mode
    needs a manual `sigma_random` to denoise white noise.
  - Multiscale takes its streak-detection thresholds from the estimate in
    place of fixed values derived from 0.1.
- **Behavior change:** a single-scale 3D stack estimates the noise level for
  each slice when `sigma_random` is at or below `1e-6`. It used the value as
  given before, without an estimate. A negative `sigma_random` raises
  `ValueError` for stacks, as it does for 2D input (#189).
- **Behavior change:** automatic noise estimation runs its vertical filter
  in double precision. In single precision it overestimated the level on
  sinograms taller than about 1000 rows, increasingly with height. Estimates
  for shorter float32 sinograms change in the third digit. This affects
  streak mode with automatic sigma, multiscale and the GUI (#189).
- GUI: the Sigma tooltip explains that a manual value also denoises the
  image and that too high a value removes sample detail. A manual value of 0
  is labeled as estimated (#189).
- **Breaking for Rust users:** `bm3d_core` uses `ndarray` 0.17. Crates that
  pass arrays to it need `ndarray` 0.17 as well. Python and GUI output are
  unchanged (#188).
- GUI: the window draws through wgpu, which uses Metal on macOS and Vulkan or
  OpenGL on Linux, instead of OpenGL on every platform. If the window fails
  to open on a Linux display, `WGPU_BACKEND=opengl bm3dornl-gui` forces
  OpenGL (#185).
- GUI: success, warning and error text uses colors with at least 4.5:1
  contrast in the light and dark themes. The "Viewing" label in the top bar
  is plain text (#186).

### Fixed

- A `sigma_map` of shape `(1, 1, 1)`, which turns the local map off,
  applies to every slice and batch of a stack. It failed after the first
  batch. Any other `sigma_map` shape than `(N, H, W)` or `(N, 1, W)` raises
  `ValueError` before processing (#189).
- A NaN in the input no longer aborts automatic noise estimation (#189).
- `sigma_random` values that round to `1e-6` in float32 are estimated for
  stacks, as they are for 2D input (#189).

### Documentation

- The README, tutorial, parameter and GUI pages use the default
  `sigma_random` in their examples and describe how to recognize a value
  that is too high. The numeric `sigma_random` guidelines are removed, in
  the tutorial notebook too (#189).
- The GUI page describes the Multiscale Streak input data choice,
  Transmission or Attenuation, and the result of choosing the wrong one
  (#179).
- The README and installation page list the Windows platforms, the
  standalone GUI zip and how to start it past SmartScreen. The installation
  page says Pixi does not support Windows and links the Windows build notes,
  `docs/windows-build.md` (#190).

### Internal

- CI and `pixi run lint` fail when `bm3d_core` gains a dependency outside
  the allowlist in `scripts/check_core_deps.py` (#187).
- `pixi run test-rust` clears `HDF5_DIR`, so the GUI tests link the bundled
  HDF5 and pass on macOS (#187).
- The GUI workflow names the macOS disk image correctly when it runs on a
  branch whose name contains `/` (#187).
- Python bindings: `pyo3` and `numpy` 0.29 to 0.30. The GUI uses the
  workspace `ndarray` version (#188).
- GUI: unused code is removed, and the crate builds without blanket
  `#[allow]` attributes (#186).
- GUI dependencies: `eframe` 0.29 to 0.37, `egui_plot` 0.29 to 0.38, `rfd`
  0.15 to 0.18, `tiff` 0.9 to 0.11 and `hdf5-metno` 0.11 to 0.15
  (`hdf5-metno-sys` 0.10 to 0.12). The GUI bundles HDF5 2.2 in place of
  1.14; h5py with HDF5 1.14 reads its exports. Building the GUI from source
  needs CMake 3.26 or newer. A unit test round-trips an HDF5 export through
  the loader (#185).
- CI builds the Windows wheels and GUI on x86_64 and ARM64 runners, smoke
  tests each library wheel under its own Python, and checks the version,
  architecture and static linking of the Windows exe (#190).
- CI action updates: `Swatinem/rust-cache` 2.9.2 to 2.9.3,
  `pypa/gh-action-pypi-publish` 1.14.2 to 1.14.3, `prefix-dev/setup-pixi`
  0.11.2 to 0.11.3 and `softprops/action-gh-release` 3.0.3 to 3.0.4 (#181,
  #182, #183, #184).

## 0.12.1 - 2026-10-23

This release changes no library API, default or output.

### Changed

- GUI: the Multiscale Streak panel asks for the input data as
  "Transmission (background ≈ 1)" or "Attenuation (background ≈ 0)" instead
  of an "Input is already log-transformed (attenuation)" checkbox (#178). The
  tooltips describe the result of choosing the wrong one. Transmission data
  marked as attenuation has its streaks removed as additive offsets. The
  Difference panel looks cleaner, but dense regions are over-corrected and
  rings appear after reconstruction. The default and `log_domain_input` are
  unchanged.

### Documentation

- The README shows the JOSS paper badge, and a `CITATION.cff` file cites the
  JOSS paper (#176, #177).
- Code comments and docstrings keep standard API documentation, equations and
  citations only (#175). The `bm3d_core` README gives full references for
  the two Mäkinen et al. papers.

### Internal

- `pixi run lint`, pre-commit and CI run a documentation wording lint,
  `scripts/doc_lint.py` (#175).
- CI action update raised `prefix-dev/setup-pixi` from 0.11.0 to 0.11.2
  (#173).

## 0.12.0 - 2026-10-15

### Changed

- **Behavior change:** generic mode, the general-purpose BM3D denoiser, now
  tests every candidate position in the block-matching search window (#163).
  The search used to step by `step_size`, the stride
  between reference patches. Generic output changes. Generic processing takes
  2 to 3 times as long at the default `search_window`, and more with a larger
  window (about 5 to 6 times at `search_window=64`).
- New `search_step` parameter: the stride between candidate positions in the
  block-matching search (#163). `None`, the default, uses 1 in generic mode
  and `step_size` in streak, multiscale and Fourier-SVD modes, so their
  search does not change. Pass `search_step=step_size` to restore the old
  generic output. `search_step=0` raises a `ValueError`.
- `bm3d_ring_artifact_removal` takes `search_step` as its last parameter. The
  `bm3d_rust` bindings take it as a last keyword argument. In the low-level
  kernel bindings (`bm3d_hard_thresholding`, `bm3d_wiener_filtering` and their
  stack and f64 variants), `None` means `step_size`.
- Rust core: `Bm3dConfig` has a new field `search_step: Option<usize>` and
  `Bm3dKernelConfig` a new field `search_step: usize`. Struct literals of
  `Bm3dKernelConfig`, and of `Bm3dConfig` without `..Default::default()`, must
  set it.
- **Behavior change:** a `step_size` larger than `patch_size` is now refused
  with `ValueError: step_size (s) must not exceed patch_size (p)` on every
  path (#166). `step_size` equal to `patch_size` stays valid. In the Rust core,
  `Bm3dConfig::validate`, `run_bm3d_step` and `run_bm3d_step_stack` return
  the same error. The two kernels also return an error for a `step_size` or
  `search_step` of 0.

### Fixed

- The bottom and right edges of the image are now filtered in generic and
  streak modes (2D and 3D input) and in Fourier-SVD mode (2D input) (#163).
  Reference patches sat only at multiples of `step_size`. When the
  image size minus `patch_size` was not a multiple of `step_size` (at the
  defaults, any size not divisible by 4), the last rows or columns came back
  unfiltered, with all of their noise. For example, a 720 x 725 sinogram lost
  its last column. One extra reference row and column now reach each edge.
  Where the grid already reaches both edges, streak and Fourier-SVD output,
  and generic output with `search_step=step_size`, stay bit-identical.
- Multiscale output can also change, because its internal scales often have
  sizes off the reference grid. The change is usually small (at most 6.1e-3
  in our tests). On some inputs, though, it
  changes the decision of the multiscale wall gate, which keeps straight
  object edges from being removed as stripes. In a synthetic test with
  `sigma_random` set to the true noise level, the gate then missed a straight
  object edge more often, and that edge came out smeared (RMSE 0.0105 to
  0.0123). The gate is tracked in #167.
- `mode` in `bm3d_ring_artifact_removal` is now case-insensitive on every
  path, as it already was for 2D single-scale input. In 3D, `mode="Streak"`
  used to run generic processing, and `multiscale=True` refused `"Streak"`. A
  `mode` that is not a string now raises `TypeError` on every path.
- An image smaller than `patch_size` in either dimension now raises
  `ValueError: Image size (rows, cols) is smaller than patch_size p` on every
  path, as 2D input already did (#165). The 3D stack path, the low-level
  kernel bindings and the `test_block_matching_rust` debug bindings used to
  panic with `pyo3_runtime.PanicException`. Multiscale processing used to
  return an image with fewer rows than `patch_size` unfiltered. The Rust kernels `run_bm3d_step` and
  `run_bm3d_step_stack` return the same error, from the new public check
  `bm3d_core::pipeline::check_image_size`.
- Input arrays that are not C-contiguous now give the same output as C-order
  input (#164). The Rust fast paths read pixel data in memory order but
  indexed it as row-major, so a Fortran-order or negative-stride array was
  read with rows and columns, or the column order, mixed up. This affected 3D
  stacks with F-contiguous slices (for example a `transpose(0, 2, 1)` view, or
  `np.asfortranarray` of a one-slice stack), the `bm3d_rust` bindings,
  `fourier_svd_removal` and `estimate_noise_sigma`. 2D input to `bm3d_ring_artifact_removal` was
  not affected. The bindings now convert input to C order, so every layout
  gives the C-order output exactly. In the Rust core, the fast paths take
  only standard-layout arrays; other layouts take the indexed path, which
  agrees with the standard-layout result to rounding.

### Documentation

- The README DOI badge now points at the Zenodo concept DOI (#162).

### Internal

- CI action updates raised `softprops/action-gh-release` from 3.0.2 to 3.0.3,
  `prefix-dev/setup-pixi` from 0.10.2 to 0.11.0, `actions/download-artifact`
  from 8.0.1 to 8.0.2 and `actions/upload-artifact` from 7.0.1 to 7.0.2
  (#161, #170, #171, #172).

## 0.11.0 - 2026-09-03

### Fixed

- GUI HDF5 volumes now load about 16 times faster on the 591-slice gzip test.
  The progress reader added after 0.10.0 had read
  slice by slice, repeatedly decompressing chunks. Chunk-aligned reads now cover
  every chunked dataset, decompress each chunk once, and preserve visible
  progress.
- Loaded HDF5 values remain identical to the previous reader. A test covers a
  short final block.
- Optional notebook data now clones anonymously over HTTPS, so recursive clones
  no longer require an ORNL account or registered SSH key (#132). The README
  explains that tests and builds do not need this 1.4 GB Git LFS submodule.
- Fresh test-data submodule checkouts now succeed. The pointer now uses the
  correct full commit hash.
- Fourier-SVD now removes streaks from flat-background sinograms through
  `fourier_svd_removal` and `FourierSvd` mode (#133). Rescue starts when the old
  threshold falls below 1e-6 of the largest deviation. Scale is then estimated
  from deviations above rounding noise.
- Fourier-SVD controls now affect flat-background output. Its magnitude gate
  removes detail below its threshold and protects detail above it. Flat air
  drove its median absolute deviation, the median distance from the median, to
  about 1e-11, protecting all detail and disabling both `fft_alpha` and
  `notch_width`.
- Unsafe Fourier-SVD rescues now return the input unchanged. Rescue requires
  informative values in at least one-quarter of columns and never fewer than
  16 columns. It declines when correction would exceed 10% of input energy.
- Outside this degenerate case, Fourier-SVD output remains byte-identical to
  0.10.0. Output-for-output checks covered the full measured CG-1D volume and
  noise-bearing synthetic cases. Of 540 measured sinograms, 533 remain
  byte-identical.
- Seven CG-1D sinograms with zero median absolute deviation now return
  unchanged. A median filter can make most details exactly zero on a smooth
  profile, leaving no scale to estimate.
- The GUI now processes logged attenuation sinograms correctly in multiscale
  mode. The Multiscale Streak panel adds an "Input is already log-transformed
  (attenuation)" toggle that sets `log_domain_input`.
- Canceling GUI processing now returns the app to a ready state (#136).
  Previously, cancellation joined the worker and stopped reading its progress
  channel. The lost final message left progress and Process stuck until another
  file loaded.
- Cancellation now drains messages after the worker exits. A just-finished
  result survives, while normal cancellation reaches the existing canceled
  state and enables Process. A worker panic without a result becomes an error;
  a clean exit without a final result becomes canceled.
- Compare-view titles now center above their image panels (#137). Original,
  Processed, and Difference previously clustered at the upper left. The layout
  reserved panel-wide cells but advanced only by each label's width.
- GUI patch sizes now include every integer from 4 through 16 (#135). The old
  menu offered only 4, 8, and 16; size 7 is now selectable. All
  sizes use the core's regular path; only 8-by-8 patches offer the optional
  Hadamard fast transform.
- Multiscale streak removal now follows Mäkinen et al. (2021). It
  denoises logarithmic attenuation data. For taller inputs, it first averages
  adjacent sinogram rows.
- Multiscale denoising now processes overlapping horizontal segments. Each
  segment gets a local noise estimate. Each processing scale gets the frequency
  profile of its remaining noise.
- Automatic multiscale noise estimation now measures streak amplitude. Flat air
  previously drove estimates near zero. This silently disabled all correction.
- Multiscale processing now expects linear transmission unless
  `log_domain_input=True` or the matching GUI toggle is set. It logs and restores
  linear data; unflagged attenuation data is logged twice and becomes unusable.
  Varying data without positive values is rejected with a message naming the
  flag, while a constant blank slice passes through unchanged.
- Single-scale streak and generic processing remain unchanged by the multiscale
  rework. Fourier-SVD also remains unchanged by that rework. The Fourier-SVD
  fix above is separate.

### Changed

- The GUI now accepts a volume or TIFF sequence on its command line.
  `-d` or `--dataset` selects an HDF5 dataset; a file containing one 3D dataset
  opens it automatically. Other HDF5 files open the dataset browser, while TIFF
  stacks and sequences load directly.
- Every volume loads on a background thread. Known HDF5 slice totals show
  exact progress; unknown totals use an animated bar.
- `--called-from-app FILE` adds a return button that saves the processed volume
  as HDF5 dataset `/data`, then closes the GUI.
- The GUI now explains the selected algorithm in a collapsible "About this
  method" panel (#156). It covers Generic BM3D, Streak, Multiscale Streak, and
  Fourier-SVD.
- Each method view explains how and when to use it, then links its GitHub source
  and related literature (#156). References cover Dabov (2007), Mäkinen (2020,
  2021), Münch (2009), and Vo (2018).
- The MIT license now credits 2024-2026 UT-Battelle, LLC (Oak Ridge National
  Laboratory), replacing "Neutron Scattering Software."
- `bm3dornl.plot`, which contained only `compute_cdf`, has been removed (#138).
  The old import now fails; use
  `from bm3dornl.utils import compute_cdf`. The function still computes an
  image's cumulative distribution and is otherwise unchanged.
- Saved Fourier-SVD quality values now reflect corrected flat-background
  output. These outputs were previously almost identical to their inputs. On
  the benchmark phantom, structural similarity rises from 0.9510 to 0.9737;
  the unprocessed input scores 0.9510.

### Security

- Continuous integration and release workflows now reduce supply-chain risk by
  pinning every GitHub Action to a full commit SHA (#118, #121). Pins retain
  version comments, and Dependabot maintains them.
- Pure continuous-integration workflows now grant only read access to repository
  contents (#118). Rust toolchain steps explicitly request stable. The pinning itself changed no action versions or
  workflow behavior.

### Documentation

- Installation instructions now separate releases from source clones. The
  `[gui]` extra installs the released GUI binary from PyPI. For clones, use Pixi
  for builds, tests, and the GUI; `pip install -e .` is unsupported, and
  `pixi run gui` starts the GUI.
- Contributor setup now uses supported Pixi tasks. The previous instructions
  named a missing micromamba file. They also ran tests outside Pixi.
- `estimate_noise_sigma` documentation now describes vertical streak amplitude
  (#134). The example now uses vertical streak noise, and tests cover both
  noise cases.
- Noise-estimation documentation now states that `sigma_random <= 1e-6`,
  including 0.0, enables automatic estimation. Python docstrings, Rust comments,
  and the crate README now describe this behavior. Runtime behavior is
  unchanged.
- Optional test-data documentation now records the measured data's provenance
  (#140). `tomostack_small.h5` comes from a CG-1D acquisition, raw file
  `2023_08_11_1D_redo`.
- `clean_tomostack` is the same acquisition denoised by the closed-source
  reference (#140). `sino.npy` is a simulated Shepp-Logan sinogram.
- Every notebook now names its extra prerequisites (#139, #144). The tutorial
  adds `matplotlib`; real-data notebooks add `matplotlib`, `h5py`, and commands
  to fetch optional test data.
- The real-data notebooks also note anonymous HTTPS access and the approximately
  1.4 GB Git LFS download (#139, #144).
- The README now links the full documentation and names its installation,
  tutorial, parameters, GUI, and API sections (#141, #144). It also links the
  contributing instructions and Code of Conduct.
- Support guidance now directs defects and requests to Issues and usage questions
  to Discussions (#141, #144). The maintainer email link now works.
- The API reference now renders docstrings for all 10 public functions (#143,
  #144). Its environment now installs runtime dependencies and continues mocking
  the compiled extension. Previously, five imports failed and the page contained
  only headers.
- The Fourier-SVD formula is now valid reStructuredText, leaving the documentation
  build warning-free (#143, #144). The GUI guide now says the scroll wheel zooms
  and the slice slider navigates stacks.

### Known limitation

- Fourier-SVD can still under-correct streaks stronger than background noise
  when noisy background fills most columns. The spread estimate then measures
  background noise. These outputs remain byte-identical to 0.10.0; a future fix
  needs reliable separation of sample and background columns.

### Internal

- Source clones now require Pixi 0.68 or newer because `pixi.lock` uses format
  7. The lock preserves prior package URLs and changes only file layout.
  Continuous integration moved from Pixi 0.62.2 to 0.78.0, which generated the
  lock.
- GUI maintenance keeps builds clean on newer stable Rust versions (#122, #127).
  Nine ambiguous floats now use explicit `f32` literals. The command-line
  loading code now follows rustfmt and Clippy without behavior changes.
- CI action updates raised `actions/checkout` from 6 to 7.0.1,
  `prefix-dev/setup-pixi` from 0.9.6 to 0.10.2, and
  `softprops/action-gh-release` from 3.0.1 to 3.0.2. They also raised
  `pypa/gh-action-pypi-publish` from 1.14.0 to 1.14.2 and refreshed
  `Swatinem/rust-cache` v2 (#119, #120, #123, #124, #125, #128, #129, #130,
  #151).

## 0.10.0 - 2026-06-17

### Changed

- Python: the default `mode` for `bm3d_ring_artifact_removal` changed from `"generic"` to `"streak"` (#115).
- Python: the `threshold` parameter default changed from `2.7` to `None`. When `None`, the backend default is applied automatically: `2.7` for single-scale BM3D and `3.5` for multi-scale BM3D. Pass an explicit value to override (#115).
- Rust core: the default `RingRemovalMode` changed from `MultiscaleStreak` to `Streak`, and the default `sigma_random` changed from `0.0` (auto-estimate) to `0.1`; the multi-scale default debinning iterations increased from 10 to 30 (#115).
- GUI: BM3D parameter defaults are now derived from the Rust `Bm3dConfig`/`MultiscaleConfig` defaults (mode now defaults to Streak; `sigma_random` to 0.1; `max_matches` to 16) (#115).
- Docs/README: corrected the parameter reference table to match the actual backend defaults (`step_size` 3→4, `search_window` 39→24, `streak_sigma_smooth` 1.0→3.0) and documented the new `threshold=None` / dual-default behavior (#115).

### Fixed

- GUI: large TIFF stack exports that exceed the classic TIFF ~4 GiB offset limit are now written as BigTIFF automatically (with a 64 MiB safety margin), fixing failures when saving large volumes; payload size is computed with checked arithmetic and slices are written via borrowed memory where possible (#115, closes #113).

### Security

- Bumped pyo3 and the Rust `numpy` crate from 0.25 to 0.29 to clear two Dependabot advisories: a HIGH-severity out-of-bounds read in `nth`/`nth_back` for `PyList`/`PyTuple`, and a MEDIUM-severity missing `Sync` bound on `PyCFunction::new_closure` closures (#112).
- Bumped the transitive `rand` crate (0.8.5→0.8.6 and 0.9.2→0.9.3) to resolve a soundness advisory, GHSA-cq8v-f236-94qc (#111).

### Internal

- Rust: upgraded the workspace from edition 2021 to edition 2024 and applied the resulting `cargo fix`/clippy migrations (#95, #107).
- Rust: finished the edition-2024 `unsafe_op_in_unsafe_fn` migration in `bm3d_core` by wrapping the SSE2/AVX2 SIMD bodies in explicit `unsafe {}` blocks with SAFETY notes and removing the `#[allow(...)]` shims (#110).
- GUI: re-enabled tests for the `bm3dornl-gui` binary (removed `test = false`) and added unit/round-trip tests for the TIFF/BigTIFF export path (#115).
- Tests: added `tests/test_defaults.py` covering the new Python default `mode`/`threshold` behavior (#115).
- CI/docs: bumped `prefix-dev/setup-pixi` (0.9.4→0.9.5→0.9.6) and `softprops/action-gh-release` (v2→v3), and upgraded the Read the Docs build image to ubuntu-24.04 (#104, #105, #106, #108).

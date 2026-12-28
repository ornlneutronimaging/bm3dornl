<!-- Badges -->

[![Build Status](https://github.com/ornlneutronimaging/bm3dornl/actions/workflows/test.yml/badge.svg?branch=next)](https://github.com/ornlneutronimaging/bm3dornl/actions/workflows/test.yml?query=branch?next)
[![OpenSSF Best Practices](https://www.bestpractices.dev/projects/11811/badge)](https://www.bestpractices.dev/projects/11811)
[![Documentation Status](https://readthedocs.org/projects/bm3dornl/badge/?version=latest)](https://bm3dornl.readthedocs.io/en/latest/?badge=latest)
[![PyPI](https://img.shields.io/pypi/v/bm3dornl)](https://pypi.org/project/bm3dornl/)
[![Crates.io](https://img.shields.io/crates/v/bm3d_core)](https://crates.io/crates/bm3d_core)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.18226145.svg)](https://doi.org/10.5281/zenodo.18226145)
[![DOI](https://joss.theoj.org/papers/10.21105/joss.11132/status.svg)](https://doi.org/10.21105/joss.11132)

<!-- End Badges -->
BM3D ORNL
=========

BM3D ORNL denoises reconstructed volumes with BM4D across all three axes or
with BM3D slice by slice. It also removes ring-producing streaks from
neutron-imaging sinograms.
BM3D means block-matching and three-dimensional filtering.

The BM3D algorithm was proposed by K. Dabov, A. Foi, V. Katkovnik, and K. Egiazarian in the paper "Image Denoising by Sparse 3D Transform-Domain Collaborative Filtering" (2007).

The library provides a Python API backed by Rust. Features include:

- **Generic denoising** reduces white noise in each image plane.
- **Streak removal** targets vertical detector artifacts.
- **Multiscale processing** (experimental) reduces narrow stripes, and wider
  ones in some scenes where the object stays still. Wide bands can stay when
  the object moves with the angle.
- **Fourier-SVD** combines frequency detection with rank-one matrix decomposition.
- **Stack processing** batches three-dimensional sinogram data.
- **Rust processing** accelerates block matching and transforms.

Documentation
-------------

Full documentation: <https://bm3dornl.readthedocs.io>

The docs cover installation, volume denoising, streak removal and the API.

How to install
--------------

For the standalone GUI, download an asset from
[Releases](https://github.com/ornlneutronimaging/bm3dornl/releases).
See the [installation guide](https://bm3dornl.readthedocs.io/en/latest/installation.html)
for security warnings. Use pip for Python packages and
[Pixi](https://prefix.dev) for a clone.

Do not run `pip install -e .` in a clone. It is unsupported. `pixi run build`
compiles the Rust extension and installs the package in editable mode.

The `[gui]` extra installs the separate `bm3dornl-gui` binary wheel from PyPI.
Run the clone's GUI with `pixi run gui`.

**Using Pip (released packages)**

```bash
# Core library only
pip install bm3dornl

# With GUI application
pip install "bm3dornl[gui]"
```

**Supported Platforms**

| Platform | Architecture | Library | GUI |
|----------|--------------|---------|-----|
| Linux | x86_64 | ✅ | ✅ |
| macOS | ARM64 (Apple Silicon) | ✅ | ✅ |
| Windows | x86_64 | ✅ | ✅ |
| Windows | ARM64 | ✅ | ✅ |

**Windows standalone GUI**

Check **Settings → System → About → System type** and download `x64` or `arm64` to match.
Releases after 0.14.0 include `bm3dornl-<version>-windows-<arch>-setup.exe`.
Run it to install **BM3DORNL** for your account and launch it from Start.
Uninstall from **Settings → Apps → Installed apps**. For a portable copy, extract
`bm3dornl-<version>-windows-<arch>.zip` and run `bm3dornl.exe`.
Neither option requires Python or administrator rights.

**macOS standalone GUI (Apple Silicon)**

Open `bm3dornl-<version>-macos-arm64.dmg` and drag `bm3dornl.app` to Applications,
or use `brew install --cask ornlneutronimaging/bm3dornl/bm3dornl`.
The [cask](https://github.com/ornlneutronimaging/homebrew-bm3dornl/blob/main/Casks/bm3dornl.rb)
removes quarantine attributes from the app.

The Windows builds are unsigned, and the macOS app has no Apple Developer ID
signature. If the release shows a SHA-256 digest, compare it with your download
and stop if they differ. Only proceed for a trusted download if your policy
permits it. For SmartScreen, choose **More info → Run anyway**
if offered. For an unverified Mac developer, try opening the app first,
then use **System Settings → Privacy & Security → Open Anyway**.
If blocked by policy or warned about malware or damage, stop and contact IT.
Disk images up to 0.15.0 can report damage because their app signature is
incomplete. Use a later one.

Usage
-----

### BM4D for reconstructed volumes

Use BM4D for 3D reconstructions with nearly cubic voxels and Gaussian noise,
especially when the noise is correlated across slices. BM4D matches similar
cubes across the volume and estimates the noise level automatically.

```python
import numpy as np
from bm3dornl import bm4d_denoise

volume = np.load("reconstruction.npy", mmap_mode="r")
denoised = bm4d_denoise(volume)
```

In the GUI, open a 3D HDF5 dataset or TIFF stack, choose **Method → BM4D**
and click **Process**. See the
[volume guide](https://bm3dornl.readthedocs.io/en/latest/generic-volume.html)
for memory requirements and known limitations, and the
[parameter reference](https://bm3dornl.readthedocs.io/en/latest/parameters.html)
for noise and detail settings.

### BM3D for images and sinograms

```python
from bm3dornl import bm3d_ring_artifact_removal
import numpy as np

# Load sinogram data - 2D (H, W) or 3D stack (N, H, W)
sinogram = np.load("sinogram.npy")

# Standard BM3D denoising (generic white noise): give the noise level, the
# random-noise standard deviation divided by the data range
air = sinogram[..., :20]  # detector columns with no sample
noise_level = air.std(axis=-2).mean() / (sinogram.max() - sinogram.min())
denoised = bm3d_ring_artifact_removal(sinogram, mode="generic", sigma_random=noise_level)

# Streak artifact removal (recommended for ring artifacts)
denoised = bm3d_ring_artifact_removal(sinogram, mode="streak")

# With custom parameters
denoised = bm3d_ring_artifact_removal(
    sinogram,
    mode="streak",
    patch_size=8,           # Patch size (7 or 8 recommended)
    step_size=4,            # Stride between reference patches
    search_window=40,       # Max search distance
    max_matches=64,         # Similar patches per 3D group
    batch_size=32,          # Batch size for stack processing
)

# Multi-scale BM3D (experimental, v0.7.0+): reduces narrow stripes; wide bands
# can stay when the object moves with the angle
denoised = bm3d_ring_artifact_removal(
    sinogram,
    mode="streak",
    multiscale=True,        # Enable multi-scale pyramid processing
    num_scales=None,        # Auto-detect (or set explicitly)
    filter_strength=1.0,    # Filtering intensity multiplier
)
```

### Fourier-SVD Method (v0.7.0+)

For an alternative streak-removal method:

```python
from bm3dornl.fourier_svd import fourier_svd_removal

# Fourier-guided streak removal
denoised = fourier_svd_removal(
    sinogram,
    fft_alpha=1.0,          # Weight for detected vertical-frequency energy
    notch_width=2.0,        # Gaussian notch width in frequency bins
)
```

Performance
-----------

Processing time for one 720×725 sinogram, mean of 100 runs (measured
2026-08-31 and 2026-09-02):

| Method | Linux x86_64, 24-core Threadripper | Apple M2 Max laptop |
|--------|------------------------------------|---------------------|
| bm3dornl, streak mode | 0.094 s | 0.20 s |
| bm3dornl, Fourier-SVD | 0.017 s | 0.022 s |
| bm3d-streak-removal (x86_64 only) | 31.8 s | not available |

The Rust backend runs in parallel across cores with Rayon. The benchmark study
behind these numbers, including the TomoPy comparison, lives on the
`feature/joss-paper` branch under `study/`. A smaller comparison notebook is
`notebooks/evaluation_performance.ipynb`.

Optimizations:
- Integral image pre-screening for block matching
- Early termination in distance calculations
- Pre-computed FFT plans
- Fast Walsh-Hadamard transform for 8×8 patches

Development
-----------

Use Pixi 0.84 or newer in a clone. CI pins Pixi 0.86.0. See [How to install](#how-to-install)
for the install policy. Pixi supplies Python, Maturin, HDF5, and the other
build dependencies. It does not supply Rust: install a stable Rust toolchain
with [rustup](https://rustup.rs) first, so that `cargo` is on your PATH.

| Task | Command |
|------|---------|
| Create the environment without running a task (optional) | `pixi install` |
| Build the Rust extension | `pixi run build` |
| Run all tests (Rust and Python) | `pixi run test` |
| Lint (rustfmt and clippy) | `pixi run lint` |
| Run the clone's GUI | `pixi run gui` (release build) or `pixi run gui-debug` |
| Run the benchmarks | `pixi run bench` |

Clone the repository, enter its directory, then run `pixi run build`,
`pixi run test`, and `pixi run gui`, in that order.

```bash
# Prerequisites: Pixi 0.84 or newer and a stable Rust toolchain (rustup)
git clone https://github.com/ornlneutronimaging/bm3dornl.git
cd bm3dornl
pixi run build
pixi run test
pixi run gui
```

Each `pixi run` command installs the environment on demand. Run `pixi install`
first only when you want to create the environment separately.

The first `pixi run gui` compiles the GUI application, which takes a few
minutes; later runs start immediately.

After a version bump, run `pixi lock`, `pixi run build` and `pixi lock --check`.
Review the GUI pin in `pixi.lock` and the workspace versions in
`src/rust_core/Cargo.lock`. Stage both locks with the release metadata.

### Optional: test-data submodule

`tests/bm3dornl-data` is a Git submodule with notebook reference data. It is
not required to build the package or run tests. The clone command above is
enough for `pixi run build` and `pixi run test`.

Fetch it only if you want to run the notebooks:

```bash
git submodule update --init tests/bm3dornl-data
git -C tests/bm3dornl-data lfs pull
```

The submodule is hosted on `code.ornl.gov`. It clones anonymously over HTTPS.
The `tomostack_small.h5` file is about
1.4 GB. It uses Git Large File Storage (Git LFS). Without Git LFS, the file
remains a small text pointer. The `lfs pull` step can take time.

GUI Application
---------------

The standalone GUI offers BM4D for whole volumes, Generic BM3D for independent
planes and streak removal for sinograms.

### Installation

For the Windows installer, portable zip, macOS disk image or Homebrew cask,
see [How to install](#how-to-install). Python users on Linux x86_64, macOS
Apple Silicon and Windows x64 or ARM64 can install both packages together.

```bash
pip install "bm3dornl[gui]"
```

Or install the GUI separately:

```bash
pip install bm3dornl-gui
```

In a clone, run the GUI through Pixi. See [How to install](#how-to-install).

```bash
pixi run gui
```

### Launching

The Python wheel installs a `bm3dornl-gui` command:

```bash
bm3dornl-gui
```

### Features

- Load HDF5 files with tree browser for dataset selection
- Interactive slice viewer with histogram
- Side-by-side comparison of original and processed images
- Adjust parameters before processing
- View the processed result after processing finishes
- ROI selection for histogram (Shift+drag to select region)
- Export processed data to TIFF or HDF5

### Keyboard Shortcuts

| Shortcut | Action |
|----------|--------|
| Shift+Drag | Select ROI for histogram |
| Scroll | Zoom in/out on image |
| Drag | Pan image |

Parameter Reference
-------------------

| Parameter | Default | Description |
|-----------|---------|-------------|
| `mode` | `"streak"` | `"generic"` for white noise, `"streak"` for ring artifacts |
| `sigma_random` | `0.0` | Random-noise standard deviation in units of the data range. `0.0` estimates the streak amplitude from each sinogram, which suits streak removal; generic mode needs a manual value. A manual value also denoises the sinogram, and too large a value removes sample detail |
| `patch_size` | `8` | Patch size (7 or 8 recommended) |
| `step_size` | `4` | Stride between reference patches. It must not exceed `patch_size` |
| `search_window` | `24` | Maximum search distance for similar patches |
| `max_matches` | `16` | Maximum similar patches per 3D group |
| `search_step` | `None` | Stride between candidate positions in the block-matching search. `None` uses 1 (every position) in generic mode and `step_size` in streak and multiscale modes. |
| `batch_size` | `32` | Batch size for stack processing |
| `streak_sigma_smooth` | `3.0` | Smoothing for streak mode (streak mode only) |
| `multiscale` | `False` | Enable multi-scale processing (experimental). It reduces narrow stripes, and wider ones in some still scenes; wide bands can stay when the object moves with the angle |
| `num_scales` | `None` | Number of scales (`None` selects it automatically) |
| `filter_strength` | `1.0` | Filtering strength multiplier for multi-scale |
| `debin_iterations` | `30` | Cubic-spline expansion iterations for multiscale corrections |

### Fourier-SVD Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `fft_alpha` | `1.0` | Weight for detected vertical-frequency energy |
| `notch_width` | `2.0` | Gaussian notch width in frequency bins |

Contributing and Support
------------------------

- **Contributing**: see [CONTRIBUTING.md](CONTRIBUTING.md) for setup, coding
  standards, testing, and pull requests. Participation follows our
  [Code of Conduct](CODE_OF_CONDUCT.md).
- **Reporting issues**: open an issue at
  <https://github.com/ornlneutronimaging/bm3dornl/issues>. Please include your
  platform, the bm3dornl version, and a minimal reproduction.
- **Getting support**: for usage questions, start a
  [GitHub Discussion](https://github.com/ornlneutronimaging/bm3dornl/discussions)
  or email the maintainer at <zhangc@ornl.gov>.

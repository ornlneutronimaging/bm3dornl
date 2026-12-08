# BM3D GUI

Denoise reconstructed volumes with Generic mode or remove ring-producing streaks
from neutron-imaging sinograms. For slice orientation and noise settings, see
[Denoising a reconstructed volume](https://bm3dornl.readthedocs.io/en/latest/generic-volume.html).

## Installation

```bash
pip install bm3dornl-gui
```

Or install together with the bm3dornl library:

```bash
pip install bm3dornl[gui]
```

## Usage

After installation, run:

```bash
bm3dornl-gui
```

## Features

- Load HDF5 and TIFF volume data
- Interactive slice viewing with adjustable window/level
- Multiple colormaps (Grayscale, Viridis, Plasma, etc.)
- BM3D processing with configurable parameters
- Side-by-side comparison of original and processed data
- Histogram analysis with ROI selection
- Export results to HDF5 or TIFF format

## Requirements

- Linux x86_64, macOS ARM64, Windows x64 or Windows ARM64
- No additional dependencies (HDF5 is bundled)

## License

MIT License - see the main [bm3dornl repository](https://github.com/ornlneutronimaging/bm3dornl).

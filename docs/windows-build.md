# Windows builds (x86-64 and ARM64)

Working notes for shipping bm3dornl on Windows: the GUI (`bm3dornl-gui.exe`), the
`bm3dornl-gui` bin wheel, and the `bm3dornl` Python library wheel. Status as of
2026-12-05, written while surveying the port. First native CI run (both arches, all
jobs green): https://github.com/ornlneutronimaging/bm3dornl/actions/runs/47579798577 Not part of the Sphinx docs.

## TL;DR

1. Targets: `x86_64-pc-windows-msvc` and `aarch64-pc-windows-msvc`. Use MSVC, not GNU,
   for releases (Python wheels must be MSVC-ABI and it is what Windows users expect).
2. One code change was required: HDF5 refuses `threadsafe` with a static build on
   Windows. `bm3d_gui_egui/Cargo.toml` now enables `threadsafe` only off Windows.
   Safe because the `hdf5-metno` crate wraps every HDF5 call in its own global lock.
3. Build natively on GitHub's free runners: `windows-latest` (x64) and
   `windows-11-arm` (ARM64). No cross-compiling in CI.
4. Link the MSVC runtime statically (`+crt-static` plus
   `CMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded`) so users need no VC++ Redistributable.
5. Ship a portable zip per arch first; add an installer and code signing after testers
   confirm it runs.

## What was verified, and how

| Check | Target | Result | Where |
|---|---|---|---|
| `cargo check -p bm3d_core` | x64 msvc, arm64 msvc | compiles | Linux, cross |
| `cargo check -p bm3d_python` (`PYO3_CROSS_PYTHON_VERSION=3.12`) | x64 msvc, arm64 msvc | compiles | Linux, cross |
| `cargo check -p bm3d_gui_egui` | x64 gnu | **failed** in HDF5 CMake: `thread-safety option not supported with static library` | Linux + mingw-w64 |
| same, after the Cargo.toml fix | x64 gnu | compiles (HDF5 2.2.0 and zlib built with mingw) | Linux + mingw-w64 |
| `cargo build -p bm3d_gui_egui --release` | x64 gnu | links: 26.7 MB PE32+ exe, imports only system DLLs | Linux + mingw-w64 |
| eframe 0.37 + wgpu 30 + rfd 0.18 + tiff + image + bm3d_core (probe crate, same lockfile) | arm64 msvc | compiles | Linux, cross |
| Native GUI build, `--help` runs | x64 msvc | builds in CI; 43.7 MB exe, 11 MB zip | `windows-latest` (Windows Server 2025, VS 2026, Rust 1.100.1, CMake 4.5.0) |
| Native GUI build incl. HDF5 + zlib, `--help` runs | arm64 msvc | builds in CI in 10 min; 42.4 MB exe, 10 MB zip | `windows-11-arm` (Windows 11 26200, VS 2026, CMake 4.5.1) |
| `bm3dornl` wheels cp312 to cp315, `bm3dornl-gui` bin wheel | x64 + arm64 msvc | build in CI (`win_amd64`, `win_arm64`) | same runners |
| Fresh wheels installed in a 3.12 venv, 64x256 denoise, `bm3dornl-gui --help` | x64 + arm64 msvc | pass | same runners, run 47581314471 |
| GUI on Linux after the change | x86_64 linux | clippy clean, 17 tests pass, `threadsafe` still on | Linux native |
| Opening a window, GPU, HDF5 files | any | **not tried**: CI runners have no interactive desktop; Wine 9 crashed in the build container | your two machines |

Local cross commands used (Linux host):

```bash
rustup target add x86_64-pc-windows-msvc aarch64-pc-windows-msvc x86_64-pc-windows-gnu
cd src/rust_core
cargo check -p bm3d_core --release --target aarch64-pc-windows-msvc
PYO3_CROSS_PYTHON_VERSION=3.12 cargo check -p bm3d_python --release --target aarch64-pc-windows-msvc
sudo apt-get install -y mingw-w64          # x86_64-w64-mingw32-gcc
cargo build -p bm3d_gui_egui --release --target x86_64-pc-windows-gnu
x86_64-w64-mingw32-objdump -p target/x86_64-pc-windows-gnu/release/bm3dornl-gui.exe | grep "DLL Name"
```

Why the MSVC GUI build can't be finished from Linux here: `libz-sys` and the HDF5 CMake
build need an MSVC-compatible C compiler plus the Windows SDK headers and libs.
`cargo-xwin` can download those, but it requires accepting the Microsoft SDK license,
which was not done on your behalf. An ARM64 GNU build would need the llvm-mingw toolchain,
which isn't packaged by Ubuntu.

## Dependency audit

Only two dependencies compile C code; everything else is pure Rust.

| Crate | Windows x64 | Windows ARM64 | Notes |
|---|---|---|---|
| `bm3d_core` (ndarray, rayon, rustfft, num-traits) | ok | ok | SIMD paths are gated on `target_arch`; aarch64 uses NEON, x86-64 runtime-detects AVX2/SSE2. Same code as macOS ARM64. |
| `pyo3` / `numpy` 0.30 | ok | ok | Python 3.12+ has official ARM64 Windows builds. |
| `eframe` 0.37 (wgpu renderer by default) | ok | ok | wgpu 30 compiled with DX12, Vulkan and GLES backends. |
| `rfd` 0.18 | ok | ok | Native Win32 file dialogs via windows-rs. |
| `tiff`, `image` (png) | ok | ok | Pure Rust. |
| `libz-sys` (via `hdf5-metno-sys`, `zlib` feature) | builds from source | expected ok | Set `LIBZ_SYS_STATIC=1` so it never links a vcpkg zlib DLL. |
| `hdf5-metno-src` 0.10.5 (HDF5 2.2.0, CMake, `static`) | builds (mingw, verified) | **unverified** | Needs CMake + MSVC ARM64 tools. Native build avoids HDF5's `try_run` cross-compile problems. `threadsafe` must stay off on Windows. |

## The HDF5 change

```toml
hdf5-metno-sys = { version = "0.12", features = ["static", "zlib"] }

[target.'cfg(not(windows))'.dependencies]
hdf5-metno-sys = { version = "0.12", features = ["threadsafe"] }
```

HDF5's top-level `CMakeLists.txt` stops with a fatal error when `HDF5_ENABLE_THREADSAFE`
is on with static libraries under `WIN32`, and `HDF5_ALLOW_UNSUPPORTED` does not override
it. The GUI reads HDF5 on background threads, but all access goes through `hdf5-metno`,
whose `sync()` holds a process-wide reentrant mutex around each call, so the C library's
own thread-safety is not needed for correctness. Linux and macOS keep `threadsafe`.

## Renderer and GPU

- eframe 0.37 uses wgpu only (glow is not enabled). egui-wgpu asks wgpu for
  `PRIMARY | GL` backends, so on Windows it can pick D3D12, Vulkan or OpenGL.
- Override at runtime with `WGPU_BACKEND=dx12|vulkan|gl`, and see the chosen adapter
  with `RUST_LOG=wgpu_core=info,egui_wgpu=info`.
- Parallels on Apple silicon: Parallels' KB says 3D acceleration is "DirectX 11.1 and
  OpenGL 4.3"; it does not mention D3D12 or Vulkan. Expect wgpu to land on OpenGL there,
  or on WARP (Microsoft's software D3D12 rasterizer, slow). Test both (see test plan).
- ROG Ally (AMD Z1, RDNA3): native D3D12 and Vulkan drivers; should pick D3D12.
- Fallback if Parallels misbehaves: build with eframe's `glow` feature as an alternative
  renderer, or set `WGPU_BACKEND=gl` in a launcher shortcut.

## Console window

The exe is a console-subsystem binary, so double-clicking it opens a terminal next to
the GUI. Options:

- Add `#![cfg_attr(windows, windows_subsystem = "windows")]` to `main.rs`. Then
  `--help` prints nothing when run from a terminal, unless `main` first calls
  `AttachConsole(ATTACH_PARENT_PROCESS)` (windows-sys) on Windows. Recommended for the
  zip/installer build.
- Keep the console for the pip-installed `bm3dornl-gui` entry point if `--called-from-app`
  integration relies on stdout/stderr.

## Explorer icon and metadata

The window icon is set at runtime from the embedded PNG. The exe file itself has no icon
or version resource. Add a `bm3dornl.ico` (16 to 256 px) to `resources/` and a Windows-only
`build.rs` using the `winresource` (or `embed-resource`) crate to embed the icon, product
name, version and copyright.

## CI (draft: `.github/workflows/windows.yml`)

Runs on manual dispatch and on pushes to the survey branch. Two jobs, each a matrix over
`windows-latest` / `x86_64-pc-windows-msvc` and `windows-11-arm` /
`aarch64-pc-windows-msvc`:

- **gui**: `cargo build -p bm3d_gui_egui --release --target <t>`, `--help` smoke test,
  zip `bm3dornl-<ver>-windows-<arch>.zip`, upload artifact.
- **wheels**: `maturin build` for `bm3dornl` and for `bm3dornl-gui` (bin wheel), then a
  Python 3.12 venv installs the fresh wheels and runs a small denoise and `bm3dornl-gui --help`.
  `--find-interpreter` also picked up the runner's CPython 3.15; for releases pass
  `-i python3.12 python3.13 python3.14` to match `build.yml`, or decide to add 3.15.

Critical environment for every Windows job:

```yaml
env:
  LIBZ_SYS_STATIC: "1"
  RUSTFLAGS: "-C target-feature=+crt-static"
  CMAKE_MSVC_RUNTIME_LIBRARY: MultiThreaded
```

If the Rust side and the HDF5 CMake build disagree about the runtime, the link fails with
`LNK2038: mismatch detected for 'RuntimeLibrary'`.

### Folding into the release later

1. In `gui.yml`: add the `gui` matrix as `build-windows`, add it to
   `upload-release-assets.needs`, and download `gui-windows-*` artifacts there.
2. In `gui.yml`: add Windows bin wheels to `publish-pypi` (`gui-wheel-windows-*`).
3. In `build.yml`: add the library wheels job so `release.yml` publishes `win_amd64` and
   `win_arm64` wheels. Today Windows users of `pip install bm3dornl` fall back to the sdist
   and need a Rust toolchain.
4. Update `pyproject.toml` classifiers for both packages with
   `Operating System :: Microsoft :: Windows` and `Environment :: Win32 (MS Windows)`.
5. Drop the `push: branches:` trigger from the draft workflow.
6. Add signing (below) before the first public Windows release if possible.

## Packaging options

| Option | Effort | Pros | Cons |
|---|---|---|---|
| Portable zip per arch | low (in draft CI) | No install, no admin, easy to test | User picks the right arch; no Start menu entry |
| `bm3dornl-gui` wheel (`pip install bm3dornl[gui]`) | low (in draft CI) | Same channel as Linux/macOS today | Needs Python |
| Inno Setup installer | medium | Per-user install, Start menu, one installer can carry both arches (`ArchitecturesAllowed`) | Script to maintain |
| MSI via cargo-wix | medium | Standard for IT-managed machines | One MSI per arch, WiX toolchain |
| MSIX | high | Clean install/uninstall | Must be signed; awkward outside the Store |
| winget | after an installer exists | `winget install bm3dornl` | Manifest PR to microsoft/winget-pkgs; better with signed binaries |

Recommendation: zip now for testers; Inno Setup or MSI once the zip is confirmed on both
machines; winget after signing.

## Code signing and SmartScreen

- Unsigned downloads show "Windows protected your PC" and need "More info > Run anyway".
  On Windows 11 with Smart App Control on, unsigned files with no reputation can be
  blocked outright. That matters for European facility PCs.
- Microsoft's current guidance: EV certificates no longer bypass SmartScreen; signed
  apps still start "unrecognized" but show a verified publisher and build reputation
  across versions signed with the same identity.
- Options: ORNL's institutional code-signing service (ask IT first: ORNL owns the
  software), Azure Artifact Signing (from $9.99/month, needs identity validation, has a
  GitHub Action), or an OV certificate on a cloud HSM.
- Sign the exe inside the zip and the installer itself.

## Test plan

Both machines get the same zip from the CI artifact (or a local build).

### Parallels, Windows 11 ARM64

1. Confirm the VM is ARM64: `echo %PROCESSOR_ARCHITECTURE%` prints `ARM64`.
2. Unzip `bm3dornl-dev-windows-arm64.zip`, run `bm3dornl.exe --help` in a terminal.
3. Double-click `bm3dornl.exe`; note the SmartScreen prompt and whether a console opens.
4. Renderer: run in a terminal with `set RUST_LOG=wgpu_core=info,egui_wgpu=info` and note
   the backend and adapter. Then repeat with `set WGPU_BACKEND=gl` and
   `set WGPU_BACKEND=dx12`. Note which start, and whether panning/zooming feels smooth
   (software WARP will be visibly slow).
5. Open a known HDF5 sinogram (one you use on macOS), browse the tree, pick the dataset.
6. Run BM3D with default parameters; compare the result with the macOS build on the same
   file (same parameters should give the same output, to rounding).
7. Open and save a TIFF stack; reopen the saved file.
8. Paths with spaces and non-ASCII characters (for example `C:\Users\<you>\Données\`).
9. Also try the x64 zip under Prism emulation, to know what happens if a user grabs the
   wrong one.

### ROG Ally, Windows 11 x86-64 (desktop mode)

1. `echo %PROCESSOR_ARCHITECTURE%` prints `AMD64`.
2. Steps 2 to 8 above with `bm3dornl-dev-windows-x64.zip`. Expect D3D12 on the AMD GPU.
3. Check the 1080p 7-inch screen at 150% scaling: text size and layout (egui follows the
   Windows DPI setting).
4. Timing: process the same volume as on the Mac and note wall time (AVX2 path on Zen 4).
5. Try the arm64 zip: it should refuse to start on x64 (expected).

### Python wheels (either machine)

```powershell
py -3.12 -m venv .venv; .venv\Scripts\activate
pip install <path>\bm3dornl-*-win_*.whl <path>\bm3dornl_gui-*-win_*.whl
python -c "import bm3dornl, numpy as np; print(bm3dornl.bm3d_ring_artifact_removal(np.random.rand(64,64).astype('float32')).shape)"
bm3dornl-gui --help
```

## Building on a Windows machine by hand

1. Install Visual Studio 2022 Build Tools with "Desktop development with C++". On ARM64,
   include the "MSVC ARM64/ARM64EC build tools" component.
2. Install CMake (VS ships one; or `winget install Kitware.CMake`), Git, and rustup.
3. In a "Developer PowerShell for VS" (ARM64 one on the Parallels VM):

```powershell
git clone https://github.com/ornlneutronimaging/bm3dornl
cd bm3dornl; git checkout claude/project-thread-uuxvp0
$env:LIBZ_SYS_STATIC = "1"
$env:RUSTFLAGS = "-C target-feature=+crt-static"
$env:CMAKE_MSVC_RUNTIME_LIBRARY = "MultiThreaded"
cd src\rust_core
cargo build -p bm3d_gui_egui --release
.\target\release\bm3dornl-gui.exe --help
dumpbin /dependents .\target\release\bm3dornl-gui.exe   # expect no VCRUNTIME140.dll
```

The first build compiles HDF5 from source and takes several minutes.

## Sources

- Repo: `Cargo.toml` files, `.github/workflows/{build,gui,release}.yml`, `pyproject.toml`.
- HDF5 static/threadsafe rule: bundled `hdf5-metno-src-0.10.5/ext/hdf5/CMakeLists.txt`.
- hdf5-metno global lock: `hdf5-metno-0.15.3/src/sync.rs`.
- eframe/wgpu defaults: `eframe-0.37.0/Cargo.toml`, `egui-wgpu-0.37.0/src/setup.rs`.
- Windows ARM64 runners GA and free for public repos: GitHub changelog, 2025-08-07.
- Parallels graphics on Apple silicon: Parallels KB 129497 and 115487.
- SmartScreen and Artifact Signing: Microsoft Learn, "SmartScreen reputation".

# Windows builds (x86-64 and ARM64)

Notes for shipping bm3dornl on Windows: the GUI (`bm3dornl-gui.exe`), the
`bm3dornl-gui` bin wheel, and the `bm3dornl` Python library wheel. Not part of the
Sphinx docs.

## TL;DR

1. Targets: `x86_64-pc-windows-msvc` and `aarch64-pc-windows-msvc`. Use MSVC, not GNU,
   for releases (Python wheels must be MSVC-ABI and it is what Windows users expect).
2. HDF5 refuses `threadsafe` with a static build on Windows.
   `bm3d_gui_egui/Cargo.toml` enables `threadsafe` only off Windows. This is safe
   because the `hdf5-metno` crate wraps every HDF5 call in its own global lock.
3. The exe has the bm3dornl icon and version information, and opens no console
   window (see below).
4. Build natively on GitHub's free runners: `windows-latest` (x64) and
   `windows-11-arm` (ARM64). No cross-compiling in CI.
5. Link the MSVC runtime statically (`+crt-static` plus
   `CMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded`) so users need no VC++ Redistributable.
6. Each architecture has a per-user installer, a portable zip, the
   `bm3dornl-gui` wheel and the `bm3dornl` wheels. The builds are unsigned.

## What CI verifies

| Check | x64 | ARM64 |
|---|---|---|
| `bm3dornl` wheels cp312 to cp314 build, and each runs a 64x64 denoise under its own Python | pass | pass |
| `bm3dornl-gui` wheel builds; its exe runs `--help` and passes the PE check below | pass | pass |
| The installed GUI wheel runs `--help` | pass | pass |

Runners: `windows-latest` (Windows Server 2025, VS 2026) for x64 and `windows-11-arm`
(Windows 11) for ARM64. The Linux GUI still builds with `threadsafe` on, and its clippy
and tests pass.

These results are from builds with `hdf5-metno-src` 0.10.5 (HDF5 2.2.0).

CI runners have no interactive desktop, so opening a window, the GPU path and real
HDF5 files are checked by hand (test checklist below).

## Dependency audit

Only two dependencies compile C code; everything else is pure Rust.

| Crate | Windows x64 | Windows ARM64 | Notes |
|---|---|---|---|
| `bm3d_core` (ndarray, rayon, rustfft, num-traits) | ok | ok | SIMD paths are gated on `target_arch`; aarch64 uses NEON, x86-64 runtime-detects AVX2/SSE2. Same code as macOS ARM64. |
| `pyo3` / `numpy` 0.30 | ok | ok | Python 3.12+ has official ARM64 Windows builds. |
| `eframe` 0.37 (wgpu renderer by default) | ok | ok | wgpu 30 compiled with DX12, Vulkan and GLES backends. |
| `rfd` 0.18 | ok | ok | Native Win32 file dialogs via windows-rs. |
| `tiff`, `image` (png) | ok | ok | Pure Rust. |
| `libz-sys` (via `hdf5-metno-sys`, `zlib` feature) | ok | ok | Set `LIBZ_SYS_STATIC=1` and `ZLIB_NO_VCPKG=1`. libz-sys tries vcpkg first on Windows, even with `LIBZ_SYS_STATIC`. |
| `hdf5-metno-src` 0.10.6 (HDF5 2.3.0, CMake, `static`) | not checked | not checked | 0.10.5 (HDF5 2.2.0) was ok on both. Needs CMake and the MSVC tools for the target. Built natively, which avoids HDF5's `try_run` cross-compile problems. `threadsafe` must stay off on Windows. |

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
- Override at runtime with `WGPU_BACKEND=dx12|vulkan|gl`. To see the chosen adapter,
  set `RUST_LOG=egui_wgpu=debug` and redirect stderr to a file
  (`bm3dornl.exe 2> log.txt`). The GUI has no console, so log output only reaches a
  redirected stream. Logging is off when `RUST_LOG` is unset.
- Parallels on Apple silicon: Parallels' KB says 3D acceleration is "DirectX 11.1 and
  OpenGL 4.3"; it does not mention D3D12 or Vulkan. Expect wgpu to land on OpenGL there,
  or on WARP (Microsoft's software D3D12 rasterizer, slow). Test both (see test plan).
- ROG Ally (AMD Z1, RDNA3): native D3D12 and Vulkan drivers; should pick D3D12.
- Fallback if Parallels misbehaves: build with eframe's `glow` feature as an alternative
  renderer, or set `WGPU_BACKEND=gl` in a launcher shortcut.

## Console window

The exe is built as a GUI-subsystem binary (`windows_subsystem = "windows"` in
`main.rs`), so double-clicking it opens no console.

`--help` and argument errors call `AttachConsole(ATTACH_PARENT_PROCESS)` right before
they print, so the text appears in the terminal that started the exe. The terminal does
not wait for a GUI program, so the prompt may come back before the text. A running GUI
is never attached to a terminal: closing the terminal or pressing Ctrl+C in it does not
end the GUI. Redirected output (pipes, files, `--called-from-app` callers) goes where the
caller sent it.

## Explorer icon and version information

`resources/bm3dornl.ico` (16 to 256 px) is made from the same artwork as the macOS
icon. `bm3d_gui_egui/build.rs` embeds it, with the product name, version and copyright,
using the `winresource` crate, for Windows targets only. The window and taskbar icon is
still set at runtime from the embedded PNG.

To rebuild the `.ico` after the artwork changes:

```bash
python3 -c "
from PIL import Image
im = Image.open('resources/bm3dornl_icon.png').convert('RGBA')
n = max(im.size); sq = Image.new('RGBA', (n, n))
sq.paste(im, ((n - im.width) // 2, (n - im.height) // 2), im)
sq.resize((256, 256), Image.LANCZOS).save('resources/bm3dornl.ico',
    sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])"
```

CI checks every Windows exe with `.github/scripts/check_windows_exe.py`: GUI subsystem,
icon and version resources, a FileVersion that matches the Cargo workspace version, the
CPU architecture of the job, and no imports of the C runtime, zlib or HDF5 DLLs.

## Release CI

Windows is built by the same workflows as Linux and macOS. Both run on a `v*` tag and
can be started by hand (`workflow_dispatch`) on any branch.

| Workflow | Job | Runners | Produces | Goes to |
|---|---|---|---|---|
| `build.yml` (called by `release.yml`) | `windows` | `windows-latest` x64, `windows-11-arm` ARM64 | `bm3dornl` wheels cp312 to cp314, `win_amd64` / `win_arm64` | PyPI, GitHub release |
| `gui.yml` | `build-windows` | same | `bm3dornl-<ver>-windows-<arch>.zip` and the `bm3dornl-gui` wheel | both to GitHub, wheel to PyPI |
| `gui.yml` | `build-installers` | same | `bm3dornl-<ver>-windows-<arch>-setup.exe` | GitHub release |

The GUI job builds once with maturin. The zip, installer and wheel ship the same stripped exe.
Each job smoke-tests what it built: each library wheel runs a small denoise under its own
Python, and the exe and the installed GUI wheel run `--help`.

`build.yml` picks Python 3.12, 3.13 and 3.14 by path from the tool cache. The runner
image also carries a newer Python, which `--find-interpreter` would pick up.

Critical environment for the GUI job (job level, never workflow level, because
`+crt-static` would break the Linux and macOS builds):

```yaml
env:
  LIBZ_SYS_STATIC: "1"
  ZLIB_NO_VCPKG: "1"
  RUSTFLAGS: "-C target-feature=+crt-static"
  CMAKE_MSVC_RUNTIME_LIBRARY: MultiThreaded
```

If the Rust side and the HDF5 CMake build disagree about the runtime, the link fails with
`LNK2038: mismatch detected for 'RuntimeLibrary'`.

To build test zips without a release, run "GUI Build" from the Actions tab on the branch
(or `gh api -X POST repos/ornlneutronimaging/bm3dornl/actions/workflows/gui.yml/dispatches -f ref=<branch>`)
and download the `gui-windows-x64` / `gui-windows-arm64` artifacts. The publish and
release-upload jobs only run on a tag.

## Per-user installer

The `gui-installer-windows-x64` and `gui-installer-windows-arm64` artifacts
contain NSIS installers. The installer runs as a 32-bit Unicode program and
checks the native Windows architecture before unpacking the matching GUI.
The GUI itself runs natively. NSIS and its zlib compressor use the
[zlib/libpng license](https://nsis.sourceforge.io/License).

Both jobs verify the SHA-256 of NSIS 3.13 before installing it. Packaging
uses the executable from the portable zip. The PR check uses a native Windows
executable as a fixture. Both run silent install, upgrade and removal checks,
including locked files, unrelated user data and a redirected shortcut.
Installer upload waits for the GUI release assets on GitHub. Installer
failures do not block those assets, PyPI or Homebrew.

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

## Test checklist

Get the installers and zips from the build artifacts or release. On each
architecture, use a standard account and record the results.

- [ ] Check the unsigned download prompt and confirm that the wrong-architecture installer stops before writing files.
- [ ] Install without elevation, launch BM3DORNL from Start and open a small synthetic TIFF.
- [ ] Close the app, reinstall and check for one shortcut and one Installed apps entry.
- [ ] Uninstall from Settings. Check that the shortcut and program files are gone and saved user files remain.
- [ ] Extract the portable zip and launch the GUI independently.

### Parallels, Windows 11 ARM64 (`bm3dornl-<ver>-windows-arm64.zip`)

- [ ] `echo %PROCESSOR_ARCHITECTURE%` prints `ARM64`.
- [ ] `bm3dornl.exe --help` in a terminal prints usage.
- [ ] Double-click: the window opens with no console window. Note the SmartScreen prompt.
- [ ] Explorer shows the bm3dornl icon on the exe, and the taskbar shows it while it runs. Properties > Details shows the product name and version.
- [ ] GPU: in a terminal, `set RUST_LOG=egui_wgpu=debug`, then `bm3dornl.exe 2> log.txt`. Close the window and note the backend and adapter in `log.txt`. Repeat with `set WGPU_BACKEND=gl` and `set WGPU_BACKEND=dx12`. Note which start and whether pan and zoom are smooth (WARP software rendering is slow).
- [ ] Real HDF5 file: open a sinogram you use on macOS, browse the tree, pick the dataset, run BM3D with defaults. The result should match the macOS build on the same file and parameters, to rounding.
- [ ] TIFF stack: open, process, save, reopen the saved file.
- [ ] Run BM4D on a small reconstructed volume with automatic noise estimation. Check scan and cube progress, then the estimated sigma in input units. Save the result as HDF5 and TIFF, reopen both and compare with the processed view.
- [ ] A path with spaces and non-ASCII characters (for example `C:\Users\<you>\Données\`).
- [ ] Start `bm3dornl.exe` from a terminal, then close the terminal: the GUI stays open.
- [ ] Start it from a terminal again and press Ctrl+C in that terminal: the GUI stays open.
- [ ] Close the window: the process exits (Task Manager shows no bm3dornl left).

### ROG Ally, Windows 11 x64, desktop mode (`bm3dornl-<ver>-windows-x64.zip`)

- [ ] `echo %PROCESSOR_ARCHITECTURE%` prints `AMD64`.
- [ ] The same lines as Parallels. Expect D3D12 on the AMD GPU.
- [ ] 7-inch screen at 150% scaling: text size and layout are usable.
- [ ] Time one volume you also ran on the Mac.
- [ ] The arm64 zip refuses to start on x64 (expected).

### Python wheels (either machine)

```powershell
py -3.12 -m venv .venv; .venv\Scripts\activate
$arch = if ($env:PROCESSOR_ARCHITECTURE -eq 'ARM64') { 'win_arm64' } else { 'win_amd64' }
$lib = Get-ChildItem <path>\bm3dornl-*-cp312-cp312-$arch.whl
$gui = Get-ChildItem <path>\bm3dornl_gui-*-py3-none-$arch.whl
pip install $lib.FullName $gui.FullName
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
cd bm3dornl; git checkout v<version>   # the release tag under test
$env:LIBZ_SYS_STATIC = "1"
$env:ZLIB_NO_VCPKG = "1"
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
- HDF5 static/threadsafe rule: bundled `hdf5-metno-src-0.10.6/ext/hdf5/CMakeLists.txt`.
- hdf5-metno global lock: `hdf5-metno-0.15.5/src/sync.rs`.
- eframe/wgpu defaults: `eframe-0.37.0/Cargo.toml`, `egui-wgpu-0.37.0/src/setup.rs`.
- Windows ARM64 runners GA and free for public repos: GitHub changelog, 2025-08-07.
- Parallels graphics on Apple silicon: Parallels KB 129497 and 115487.
- SmartScreen and Artifact Signing: Microsoft Learn, "SmartScreen reputation".

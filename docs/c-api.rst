C and C++ API
=============

Use the C ABI for standard streak removal, multiscale streak removal and
generic image denoising. BM4D is a prototype whose settings may change.
It is outside this interface. The library has no Python or GUI runtime dependency.

Install with Conan
------------------

From release 0.16.0 on, the `releases page
<https://github.com/ornlneutronimaging/bm3dornl/releases>`_ has one Conan 2 archive
per system. It holds the shared and the static library, so you need no Rust and no
clone. Download only the archive for your system.

=============================================== ======================================
Archive                                         Tested with
=============================================== ======================================
``bm3dornl-<version>-conan-linux-x86_64.tgz``   GCC 11, 14 and 15, Clang 22
``bm3dornl-<version>-conan-macos-arm64.tgz``    Apple Clang 21, Clang 23, GCC 16
``bm3dornl-<version>-conan-windows-x64.tgz``    Visual Studio 2026, ``/MD`` and ``/MDd``
``bm3dornl-<version>-conan-windows-arm64.tgz``  Visual Studio 2026, ``/MD`` and ``/MDd``
=============================================== ======================================

On Linux the newest glibc symbol in the shared library is 2.28, and programs using
the shared and the static library ran in a manylinux_2_28 container. Conan cannot
detect an older glibc: the install succeeds, and linking or starting your program may
fail. In a native build with neither ``os.libc`` nor ``tools.gnu:host_triplet`` set,
Conan asks ``ldd`` for the C library. It refuses the archive on musl systems such as
Alpine, and where ``ldd`` does not identify glibc. On a glibc system without ``ldd``,
set ``tools.gnu:host_triplet``, for example to ``x86_64-linux-gnu``. When you
cross-build for musl, name it there or in ``os.libc``, because Conan cannot see it
otherwise. The macOS archive targets macOS 11. On Windows, Conan accepts Visual Studio
2017 and newer, but only 2026 has been tested.

You need these tools:

* Conan 2.35.0, the tested version. Conan does not promise that other versions
  can read an archive, although 2.4.1 and 2.36.0 did.
* A C++ compiler with Make: GCC or Clang on Linux, or the Xcode command line
  tools on macOS. On Windows install Visual Studio with the C++ workload.
* CMake 3.23 or newer for the presets. Visual Studio 2026 needs CMake 4.2 or newer.

**1. Check the download.** Compare the archive's SHA-256 with the value the releases
page shows for that file, and restore it only if they match. Use ``sha256sum``
on Linux, ``shasum -a 256`` on macOS or ``Get-FileHash`` in PowerShell.

**2. Choose the linkage.** Put this ``conanfile.txt`` beside your
``CMakeLists.txt``. Set ``shared`` to ``False`` for the static library. Version 0.16.0
is an example here and below.

.. code-block:: ini

    [requires]
    bm3dornl/0.16.0

    [options]
    bm3dornl/*:shared=True

    [generators]
    CMakeToolchain

    [layout]
    cmake_layout

**3. Link the target** in ``CMakeLists.txt``.

.. code-block:: cmake

    cmake_minimum_required(VERSION 3.23)
    project(my_program LANGUAGES CXX)
    add_executable(my_program main.cpp)
    find_package(bm3dornl CONFIG REQUIRED)
    target_link_libraries(my_program PRIVATE bm3dornl::bm3dornl)

**4. Restore, install and build.** Skip ``conan profile detect`` if you already
have a default profile.

.. code-block:: bash

    pip install conan==2.35.0
    conan profile detect
    conan cache restore bm3dornl-0.16.0-conan-linux-x86_64.tgz
    conan install . --no-remote
    cmake --preset conan-release
    cmake --build --preset conan-release

``--no-remote`` keeps the install offline, so check and restore the archive of each
new version before you change ``conanfile.txt`` to it.

Your cache can hold several builds of one version. ``conan install`` prints the one it
uses as ``bm3dornl/0.16.0#<recipe revision>:<package id>#<package revision>``. Compare
both revisions with those that ``conan cache restore`` printed. If the recipe revision
differs, pin the restored one in ``[requires]`` as ``bm3dornl/0.16.0#<recipe revision>``.
If only the package revision differs, Conan uses another build of the same recipe and
sources, and pinning cannot choose between them.

For a debug build add ``-s build_type=Debug`` to ``conan install`` and use the
``conan-debug`` presets. After changing the version or the linkage, delete the
``build`` folder and start again from ``conan install``.

With Visual Studio the configure preset is ``conan-default``. Use the dynamic
runtime (``/MD`` or ``/MDd``). Windows looks for the DLL beside the program, so
copy it there when you link the shared library:

.. code-block:: cmake

    add_custom_command(TARGET my_program POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_FILE:bm3dornl::bm3dornl> $<TARGET_FILE_DIR:my_program>)

If Conan says that ``ldd`` did not identify glibc on a glibc system, set
``tools.gnu:host_triplet`` as described above. If it reports a missing or invalid
binary for another reason, the archive does not cover your settings. Build from
source instead.

Build and link
--------------

Use a native 64-bit stable Rust toolchain, CMake 3.20 or newer and a C/C++
compiler. On Windows use MSVC with its dynamic runtime (``/MD``). If set,
``CARGO_BUILD_TARGET`` must match the native Rust host triple.
These commands install a release build in a
local prefix, then configure and run a separate consumer. In a Pixi checkout
run them inside ``pixi shell``.

.. code-block:: bash

    cmake -S . -B build -DCMAKE_INSTALL_PREFIX="$PWD/prefix"
    cmake --build build --config Release
    cmake --install build --config Release
    cmake -S test_package -B example -DCMAKE_PREFIX_PATH="$PWD/prefix"
    cmake --build example --config Release
    ctest --test-dir example -C Release --output-on-failure

The shared library is the default. For static linking add
``-DBUILD_SHARED_LIBS=OFF`` to the first command. Use fresh ``build`` and
``example`` folders and a separate prefix.
In your own project link the imported target. Deploy the shared library
with your executable, placing the DLL beside it on Windows.

.. code-block:: cmake

    find_package(bm3dornl CONFIG REQUIRED)
    target_link_libraries(my_program PRIVATE bm3dornl::bm3dornl)

To build the Conan package yourself you need the tools above and Conan 2.35.0.
From the repository root run ``conan create . --no-remote`` with a native profile.
Add ``-o "&:shared=False"`` for the static library. The recipe uses the workspace
version, builds in the local cache and runs the same consumer.

Both kinds of package install license texts in ``share/licenses/bm3dornl``. They
cover the crates in ``Cargo.lock`` and the standard library of the Rust release that
builds the archives, so a build with another Rust release may differ.

A single sinogram
-----------------

Rows are projection angles and columns are contiguous detector samples.
This function accepts padded input rows and writes a packed output.

.. code-block:: cpp

    #include <bm3dornl.h>

    int clean(const float *input, float *output, size_t angles,
              size_t detectors, size_t row_stride) {
        bm3dornl_config cfg;
        int status = bm3dornl_config_init(&cfg, sizeof cfg, BM3DORNL_STREAK);
        if (status != BM3DORNL_OK) return status;
        bm3dornl_layout layout{1, angles, detectors, row_stride, 0, detectors, 0};
        return bm3dornl_image_f32(&cfg, layout, input, output, nullptr, nullptr);
    }

Projection stacks
-----------------

For a packed projection stack stored as ``[angle, y, x]``, each detector
row ``y`` defines one sinogram plane. Its rows are angles and its columns
are detector positions ``x``. Advancing one angle skips a full projection,
while advancing one plane skips one detector row. This example filters
in place without transposing or copying the stack. The library uses
temporary storage for one sinogram at a time.

.. code-block:: cpp

    #include <bm3dornl.h>

    int clean_projections(float *data, size_t angles, size_t height, size_t width) {
        bm3dornl_config cfg;
        int status = bm3dornl_config_init(&cfg, sizeof cfg, BM3DORNL_STREAK);
        if (status != BM3DORNL_OK) return status;
        const size_t projection = height * width;
        bm3dornl_layout layout{height, angles, width, projection, width, projection, width};
        return bm3dornl_stack_f32(&cfg, layout, data, data, nullptr, nullptr);
    }

Layout and ownership
--------------------

* Use ``bm3dornl_image_f32`` or ``bm3dornl_image_f64`` for one image. Use
  ``bm3dornl_stack_f32`` or ``bm3dornl_stack_f64`` for a stack in
  (plane, row, column) order. All dimensions are positive.
* Strides are in **elements** of the chosen precision. Choose either
  layout independently for input and output. For sequential planes use
  ``row_stride >= cols`` and ``plane_stride >= (rows - 1) * row_stride + cols``.
  For interleaved planes use ``plane_stride >= cols`` and
  ``row_stride >= (planes - 1) * plane_stride + cols``.
  Each buffer must contain at least
  ``(planes - 1) * plane_stride + (rows - 1) * row_stride + cols`` elements.
  Plane strides are ignored for addressing a single plane.
* The caller owns all memory and keeps it alive for the synchronous call.
  Supply aligned, readable, finite input and writable output. Exact in-place
  use requires identical base addresses and row strides. Plane strides must
  also agree when there are multiple planes. Otherwise the address
  spans, including padding between rows and planes, must be disjoint.
  Padding is untouched. A C pointer cannot convey allocation size or lifetime.
* Independent calls may run concurrently with separate outputs. When the
  host program runs its own worker threads, set ``RAYON_NUM_THREADS``
  before the first call to limit internal parallelism. A different thread
  count can change the last bits of the results.
* The optional callback runs on the calling
  thread at zero and after each completed plane. Return nonzero to stop
  before the next plane. The final notification cannot cancel a finished run.
  Keep the user pointer valid and leave buffers alone. A C++ callback must
  catch its own exceptions and return nonzero to request cancellation.
* On cancellation, completed planes remain available. A processing error
  may also leave a completed prefix. Check the return code and call
  ``bm3dornl_status_string(status)`` for a static message.

For bitwise comparisons with Python, pass float32 arrays to
``bm3d_ring_artifact_removal`` and choose the matching image or stack call.
That Python entry point processes values in float32 even for double inputs.
The C float64 functions retain double precision. Their reference is the
Python extension's ``_f64`` kernels with double-precision stack processing.

Settings and versions
---------------------

Initialize the configuration for the requested mode. Keep ``struct_size``
and ``mode`` unchanged. The initializer reads the core defaults. See
:doc:`parameters` for the filter settings.

* ``BM3DORNL_STREAK`` estimates vertical streaks. For
  ``BM3DORNL_GENERIC`` supply the noise standard deviation as
  ``sigma_random`` relative to the intensity span. Values up to 1e-6
  estimate streak amplitude. Single-scale stacks normalize by the entire
  stack span and estimate noise separately per plane.
* ``BM3DORNL_MULTISCALE`` processes planes independently. Set
  ``log_domain_input`` to 1 for attenuation or leave it at 0 for transmission.
  ``num_scales`` is -1 for automatic selection or 0 through 3. The positive
  ``filter_strength`` scales the threshold in the pyramid. Use a positive
  ``debin_iterations`` count. See :doc:`parameters` for noise units.
* ``patch_size`` is 1 through 64. A patch larger than either image
  dimension returns ``BM3DORNL_CONFIG``. ``step_size`` is
  1 through the patch size. Use positive ``search_window`` and 1 through
  256 for ``max_matches``. ``search_step`` zero selects the mode default.
  ``threshold`` and ``sigma_random`` must be finite and nonnegative.

``bm3dornl_version()`` returns the immutable library release string.
The Cargo workspace, CMake package and Conan recipe share this version.
CMake version requests select compatible patches within one minor series.

Compare ``bm3dornl_abi_version()`` with ``BM3DORNL_ABI_VERSION`` to check
the binary interface. ABI 1 uses ``libbm3dornl_abi1.so`` on Linux,
``libbm3dornl_abi1.dylib`` on macOS and ``bm3dornl_abi1.dll`` on Windows.
The by-value ``bm3dornl_layout`` structure and function signatures are frozen.
Breaking changes require a new ABI number and runtime name.

Configuration fields may be appended. Pass the caller's structure size to
initialization. The library writes the supported prefix and records its size.
The minimum is ``BM3DORNL_CONFIG_V1_SIZE``. Missing fields take their defaults.

import re
import subprocess
from pathlib import Path

from conan import ConanFile
from conan.errors import ConanInvalidConfiguration
from conan.tools.build import cross_building
from conan.tools.cmake import CMake, CMakeToolchain, cmake_layout
from conan.tools.env import Environment
from conan.tools.scm import Version

MACOS_ARM64_MINIMUM = "11.0"
C_ABI_COMPILERS = {
    "Linux": ("gcc", "clang"),
    "Macos": ("apple-clang", "clang", "gcc"),
    "Windows": ("msvc",),
}


def running_libc():
    """Return what ldd says about the C library of this system, or an empty string."""
    try:
        ldd = subprocess.run(
            ["ldd", "--version"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        )
    except OSError:
        return ""
    return ldd.stdout.decode(errors="replace").lower()


def targets_apple_silicon(settings):
    return settings.os == "Macos" and settings.arch == "armv8"


class Bm3dornl(ConanFile):
    name = "bm3dornl"
    description = "BM3D streak removal and image denoising for neutron imaging"
    license = "MIT"
    url = "https://github.com/ornlneutronimaging/bm3dornl"
    homepage = "https://bm3dornl.readthedocs.io"
    topics = ("bm3d", "denoising", "ring-artifact", "tomography", "neutron-imaging")
    package_type = "library"
    settings = "os", "arch", "compiler", "build_type"
    options = {"shared": [True, False]}
    default_options = {"shared": True}
    exports_sources = (
        "LICENSE",
        "CMakeLists.txt",
        "cmake/*",
        "src/rust_core/Cargo.toml",
        "src/rust_core/Cargo.lock",
        "src/rust_core/crates/*",
    )

    def set_version(self):
        manifest = Path(self.recipe_folder) / "src/rust_core/Cargo.toml"
        version = re.search(
            r'^version = "([^"]+)"', manifest.read_text(encoding="utf-8"), re.MULTILINE
        )
        self.version = version.group(1)

    def validate(self):
        settings = self.settings
        if settings.os == "Windows":
            if (
                settings.compiler != "msvc"
                or Version(settings.compiler.version) < "191"
            ):
                raise ConanInvalidConfiguration(
                    "On Windows bm3dornl needs MSVC from Visual Studio 2017 or newer"
                )
            if str(settings.get_safe("compiler.toolset")).endswith("_xp"):
                raise ConanInvalidConfiguration(
                    "bm3dornl does not support Windows XP toolsets"
                )
            if settings.compiler.runtime != "dynamic":
                raise ConanInvalidConfiguration(
                    "bm3dornl needs the dynamic MSVC runtime (/MD or /MDd)"
                )
        elif settings.os == "Macos":
            if settings.get_safe("os.subsystem"):
                raise ConanInvalidConfiguration("bm3dornl does not support Catalyst")
            target = settings.get_safe("os.version")
            if targets_apple_silicon(settings) and target:
                if Version(target) < MACOS_ARM64_MINIMUM:
                    raise ConanInvalidConfiguration(
                        f"bm3dornl needs macOS {MACOS_ARM64_MINIMUM} or newer, not {target}"
                    )
        elif settings.os == "Linux":
            libc = settings.get_safe("os.libc") or ""
            libc += self.conf.get("tools.gnu:host_triplet", default="")
            native_unnamed = not libc and not cross_building(self)
            if native_unnamed:
                libc = running_libc()
            if "musl" in libc:
                raise ConanInvalidConfiguration("bm3dornl needs glibc, not musl")
            if native_unnamed and "glibc" not in libc and "gnu libc" not in libc:
                raise ConanInvalidConfiguration(
                    "bm3dornl needs glibc, which ldd did not identify. On a glibc system "
                    "set tools.gnu:host_triplet, for example to x86_64-linux-gnu"
                )

    def validate_build(self):
        if cross_building(self):
            raise ConanInvalidConfiguration("Build bm3dornl on its target system")

    def package_id(self):
        # Cargo builds the same C ABI library for every value of these settings.
        settings = self.info.settings
        settings.rm_safe("build_type")
        if targets_apple_silicon(settings):
            for name in ("version", "sdk", "sdk_version"):
                settings.rm_safe(f"os.{name}")
        if str(settings.compiler) in C_ABI_COMPILERS.get(str(settings.os), ()):
            settings.rm_safe("compiler")

    def layout(self):
        cmake_layout(self)

    def generate(self):
        toolchain = CMakeToolchain(self)
        toolchain.variables["BUILD_SHARED_LIBS"] = bool(self.options.shared)
        toolchain.variables["CMAKE_INSTALL_LIBDIR"] = "lib"
        toolchain.generate()
        if targets_apple_silicon(self.settings):
            env = Environment()
            env.define("MACOSX_DEPLOYMENT_TARGET", MACOS_ARM64_MINIMUM)
            env.vars(self).save_script("bm3dornl_deployment_target")

    def build(self):
        cmake = CMake(self)
        cmake.configure()
        cmake.build()

    def package(self):
        CMake(self).install()

    def package_info(self):
        self.cpp_info.set_property("cmake_find_mode", "none")
        self.cpp_info.builddirs = ["lib/cmake/bm3dornl"]
        self.cpp_info.libs = [
            "bm3dornl_abi1.dll"
            if self.settings.os == "Windows" and self.options.shared
            else "bm3dornl_abi1"
        ]
        if not self.options.shared:
            self.cpp_info.system_libs = {
                "Linux": ["pthread", "m", "dl"],
                "Windows": [
                    "ws2_32",
                    "userenv",
                    "bcrypt",
                    "ntdll",
                    "advapi32",
                    "kernel32",
                    "synchronization",
                ],
            }.get(str(self.settings.os), [])

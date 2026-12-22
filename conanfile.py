import re
from pathlib import Path

from conan import ConanFile
from conan.errors import ConanInvalidConfiguration
from conan.tools.build import cross_building
from conan.tools.cmake import CMake, CMakeToolchain, cmake_layout
from conan.tools.env import Environment
from conan.tools.scm import Version

MACOS_MINIMUM = "11.0"
C_ABI_COMPILERS = {
    "Linux": ("gcc", "clang"),
    "Macos": ("apple-clang", "clang", "gcc"),
    "Windows": ("msvc",),
}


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
            if not self.options.shared and settings.compiler.runtime != "dynamic":
                raise ConanInvalidConfiguration(
                    "The static bm3dornl library needs the dynamic MSVC runtime (/MD or /MDd)"
                )
        elif settings.os == "Macos":
            target = settings.get_safe("os.version")
            if target and Version(target) < MACOS_MINIMUM:
                raise ConanInvalidConfiguration(
                    f"bm3dornl needs macOS {MACOS_MINIMUM} or newer, not {target}"
                )

    def validate_build(self):
        if cross_building(self):
            raise ConanInvalidConfiguration("Build bm3dornl on its target system")

    def package_id(self):
        # Cargo builds the same C ABI library for every value of these settings.
        settings = self.info.settings
        settings.rm_safe("build_type")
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
        if self.settings.os == "Macos":
            env = Environment()
            env.define("MACOSX_DEPLOYMENT_TARGET", MACOS_MINIMUM)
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

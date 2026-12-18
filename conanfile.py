import re
from pathlib import Path

from conan import ConanFile
from conan.errors import ConanInvalidConfiguration
from conan.tools.build import cross_building
from conan.tools.cmake import CMake, CMakeToolchain, cmake_layout


class Bm3dornl(ConanFile):
    name = "bm3dornl"
    license = "MIT"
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
        if cross_building(self):
            raise ConanInvalidConfiguration("Use a native Rust target")
        if self.settings.os == "Windows" and (
            self.settings.compiler != "msvc"
            or self.settings.compiler.runtime != "dynamic"
        ):
            raise ConanInvalidConfiguration("Use MSVC with the dynamic runtime")

    def layout(self):
        cmake_layout(self)

    def generate(self):
        toolchain = CMakeToolchain(self)
        toolchain.variables["BUILD_SHARED_LIBS"] = bool(self.options.shared)
        toolchain.variables["CMAKE_INSTALL_LIBDIR"] = "lib"
        toolchain.generate()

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

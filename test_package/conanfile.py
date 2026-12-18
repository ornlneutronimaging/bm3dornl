from conan import ConanFile
from conan.tools.build import can_run
from conan.tools.cmake import CMake, CMakeToolchain, cmake_layout


class TestBm3dornl(ConanFile):
    settings = "os", "arch", "compiler", "build_type"

    def requirements(self):
        self.requires(self.tested_reference_str)

    def layout(self):
        cmake_layout(self)

    def generate(self):
        toolchain = CMakeToolchain(self)
        toolchain.user_presets_path = False
        shared = self.dependencies["bm3dornl"].options.shared
        toolchain.variables["EXPECTED_LIBRARY"] = (
            "SHARED_LIBRARY" if shared else "STATIC_LIBRARY"
        )
        toolchain.generate()

    def build(self):
        cmake = CMake(self)
        cmake.configure()
        cmake.build()

    def test(self):
        if can_run(self):
            self.run(
                f'ctest --test-dir "{self.build_folder}" -C {self.settings.build_type} --output-on-failure',
                env="conanrun",
            )

cmake_minimum_required(VERSION 3.20)
set(workspace "${CMAKE_CURRENT_SOURCE_DIR}/src/rust_core")
file(STRINGS "${workspace}/Cargo.toml" version_line REGEX "^version = ")
string(REGEX MATCH "[0-9]+\\.[0-9]+\\.[0-9]+" release "${version_line}")
project(bm3dornl VERSION "${release}" LANGUAGES C)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(BUILD_SHARED_LIBS "Install the shared library instead of the static library" ON)
if(CMAKE_CROSSCOMPILING OR (WIN32 AND NOT MSVC))
    message(FATAL_ERROR "Use a native Rust toolchain and MSVC on Windows")
endif()

execute_process(COMMAND rustc -vV WORKING_DIRECTORY "${workspace}"
    OUTPUT_VARIABLE rust_version COMMAND_ERROR_IS_FATAL ANY)
string(REGEX MATCH "host: ([^ \r\n]+)" host_line "${rust_version}")
set(rust_target "${CMAKE_MATCH_1}")
if(NOT rust_target OR (DEFINED ENV{CARGO_BUILD_TARGET} AND NOT "$ENV{CARGO_BUILD_TARGET}" STREQUAL "${rust_target}"))
    message(FATAL_ERROR "CARGO_BUILD_TARGET must match native Rust target ${rust_target}")
endif()
set(arch "${CMAKE_SYSTEM_PROCESSOR}")
if(APPLE AND CMAKE_OSX_ARCHITECTURES)
    set(arch "${CMAKE_OSX_ARCHITECTURES}")
elseif(MSVC)
    set(arch "${CMAKE_C_COMPILER_ARCHITECTURE_ID}")
endif()
string(TOLOWER "${arch}" arch)
if(arch MATCHES "^(amd64|x64)$")
    set(arch x86_64)
elseif(arch STREQUAL "arm64")
    set(arch aarch64)
endif()
if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8 OR NOT rust_target MATCHES "^${arch}-")
    message(FATAL_ERROR "CMake architecture ${arch} does not match ${rust_target}")
endif()

set(stem bm3dornl_abi1)
set(target_dir "${CMAKE_CURRENT_BINARY_DIR}/cargo")
set(out "${target_dir}/${rust_target}/release")
if(APPLE)
    set(link_args -C link-arg=-Wl,-install_name,@rpath/lib${stem}.dylib)
elseif(UNIX)
    set(link_args -C link-arg=-Wl,-soname,lib${stem}.so)
endif()
add_custom_target(bm3dornl ALL
    COMMAND cargo rustc --locked --release -p bm3d_capi --target "${rust_target}"
        --target-dir "${target_dir}" -- ${link_args}
    WORKING_DIRECTORY "${workspace}"
    VERBATIM)

if(BUILD_SHARED_LIBS)
    set(library "${CMAKE_SHARED_LIBRARY_PREFIX}${stem}${CMAKE_SHARED_LIBRARY_SUFFIX}")
else()
    set(library "${CMAKE_STATIC_LIBRARY_PREFIX}${stem}${CMAKE_STATIC_LIBRARY_SUFFIX}")
endif()
if(WIN32 AND BUILD_SHARED_LIBS)
    install(FILES "${out}/${stem}.dll.lib" DESTINATION "${CMAKE_INSTALL_LIBDIR}")
    install(FILES "${out}/${library}" DESTINATION "${CMAKE_INSTALL_BINDIR}")
else()
    install(FILES "${out}/${library}" DESTINATION "${CMAKE_INSTALL_LIBDIR}")
endif()
install(FILES "${workspace}/crates/bm3d_capi/include/bm3dornl.h" DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
execute_process(COMMAND rustc --print sysroot WORKING_DIRECTORY "${workspace}"
    OUTPUT_VARIABLE sysroot OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
file(TO_CMAKE_PATH "${sysroot}" sysroot)
set(license_dir "${CMAKE_INSTALL_DATADIR}/licenses/bm3dornl")
install(FILES LICENSE "${workspace}/crates/bm3d_capi/THIRD-PARTY-NOTICES.txt"
    DESTINATION "${license_dir}")
# Notices for the Rust standard library. Only rustup toolchains are sure to carry them.
install(FILES "${sysroot}/share/doc/rust/COPYRIGHT-library.html"
    DESTINATION "${license_dir}" RENAME RUST-STANDARD-LIBRARY-NOTICES.html OPTIONAL)
set(config_dir "${CMAKE_INSTALL_LIBDIR}/cmake/bm3dornl")
configure_package_config_file(cmake/bm3dornlConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/bm3dornlConfig.cmake"
    INSTALL_DESTINATION "${config_dir}"
    PATH_VARS CMAKE_INSTALL_INCLUDEDIR CMAKE_INSTALL_LIBDIR CMAKE_INSTALL_BINDIR)
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/bm3dornlConfigVersion.cmake"
    COMPATIBILITY SameMinorVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/bm3dornlConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/bm3dornlConfigVersion.cmake"
    DESTINATION "${config_dir}")

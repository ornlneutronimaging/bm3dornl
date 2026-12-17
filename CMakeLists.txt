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

set(target_dir "${CMAKE_CURRENT_BINARY_DIR}/cargo")
set(out "${target_dir}/release")
if(APPLE)
    set(link_args -C link-arg=-Wl,-install_name,@rpath/libbm3dornl.dylib)
elseif(UNIX)
    set(link_args -C link-arg=-Wl,-soname,libbm3dornl.so)
endif()
add_custom_target(bm3dornl ALL
    COMMAND cargo rustc --locked --release -p bm3d_capi --target-dir "${target_dir}" -- ${link_args}
    WORKING_DIRECTORY "${workspace}"
    VERBATIM)

if(BUILD_SHARED_LIBS)
    set(library "${CMAKE_SHARED_LIBRARY_PREFIX}bm3dornl${CMAKE_SHARED_LIBRARY_SUFFIX}")
else()
    set(library "${CMAKE_STATIC_LIBRARY_PREFIX}bm3dornl${CMAKE_STATIC_LIBRARY_SUFFIX}")
endif()
if(WIN32 AND BUILD_SHARED_LIBS)
    install(FILES "${out}/bm3dornl.dll.lib" DESTINATION "${CMAKE_INSTALL_LIBDIR}")
    install(FILES "${out}/${library}" DESTINATION "${CMAKE_INSTALL_BINDIR}")
else()
    install(FILES "${out}/${library}" DESTINATION "${CMAKE_INSTALL_LIBDIR}")
endif()
install(FILES "${workspace}/crates/bm3d_capi/include/bm3dornl.h" DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(FILES LICENSE DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/bm3dornl")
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

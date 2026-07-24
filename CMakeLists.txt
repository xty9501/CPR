cmake_minimum_required(VERSION 3.21)

project(
  cucpsz
  VERSION 1.0.0
  DESCRIPTION "Critical-point-preserving compression for vector fields"
  LANGUAGES C CXX
)

include(GNUInstallDirs)
include(CTest)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/lib")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/lib")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/bin")

foreach(config DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
  set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY_${config} "${PROJECT_BINARY_DIR}/lib")
  set(CMAKE_LIBRARY_OUTPUT_DIRECTORY_${config} "${PROJECT_BINARY_DIR}/lib")
  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_${config} "${PROJECT_BINARY_DIR}/bin")
endforeach()

option(CUCPSZ_BUILD_CPU_LIBRARY "Build the legacy CPU cpSZ library" ON)
option(CUCPSZ_BUILD_GPU "Build the CUDA compression tools" ON)
option(CUCPSZ_BUILD_APPS "Build command-line applications" ON)

list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")

find_package(FTK REQUIRED)

if(CUCPSZ_BUILD_CPU_LIBRARY)
  find_package(zstd REQUIRED)

  if(TARGET zstd::libzstd_shared)
    set(CUCPSZ_ZSTD_TARGET zstd::libzstd_shared)
  elseif(TARGET zstd::libzstd_static)
    set(CUCPSZ_ZSTD_TARGET zstd::libzstd_static)
  elseif(TARGET zstd::libzstd)
    set(CUCPSZ_ZSTD_TARGET zstd::libzstd)
  else()
    message(FATAL_ERROR "zstd was found, but it did not export a supported CMake target")
  endif()
endif()

if(CUCPSZ_BUILD_GPU)
  include(CheckLanguage)
  check_language(CUDA)
  if(NOT CMAKE_CUDA_COMPILER)
    message(
      FATAL_ERROR
      "No CUDA compiler was found. Set CMAKE_CUDA_COMPILER or configure "
      "with -DCUCPSZ_BUILD_GPU=OFF."
    )
  endif()

  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  find_package(nvcomp REQUIRED)

  get_filename_component(_CUCPSZ_NVCOMP_LIBRARY_DIR "${nvcomp_LIBRARY}" DIRECTORY)
  list(
    APPEND CMAKE_BUILD_RPATH
    "${CUDAToolkit_LIBRARY_DIR}"
    "${_CUCPSZ_NVCOMP_LIBRARY_DIR}"
  )
  set(CMAKE_INSTALL_RPATH_USE_LINK_PATH ON)

  if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(
      CMAKE_CUDA_ARCHITECTURES "70;75;80;86"
      CACHE STRING "CUDA architectures used by cpSZ-GPU" FORCE
    )
  endif()

  # Build the vendored cuSZ components in this build tree.  Its examples,
  # tests, CLI, and optional LC backend are not needed by cpSZ-GPU.
  set(PSZ_BUILD_EXAMPLES OFF)
  set(PSZ_BUILD_MAIN_LIBRARY OFF)
  set(PSZ_BUILD_PYBINDING OFF)
  set(PSZ_CMAKE_ACTIVATE_LC OFF)
  set(CMAKE_DISABLE_FIND_PACKAGE_PORTABLE TRUE)
  set(CMAKE_DISABLE_FIND_PACKAGE_FZG TRUE)
  set(CMAKE_DISABLE_FIND_PACKAGE_UTILS TRUE)
  set(CMAKE_DISABLE_FIND_PACKAGE_PHF TRUE)
  set(_CUCPSZ_BUILD_TESTING "${BUILD_TESTING}")
  set(BUILD_TESTING OFF)
  add_subdirectory(external/cusz "${PROJECT_BINARY_DIR}/external/cusz" EXCLUDE_FROM_ALL)
  set(BUILD_TESTING "${_CUCPSZ_BUILD_TESTING}")
  unset(_CUCPSZ_BUILD_TESTING)

  add_subdirectory(src/cuda)
endif()

add_subdirectory(src)

if(CUCPSZ_BUILD_APPS)
  add_subdirectory(apps)
endif()

if(BUILD_TESTING)
  add_subdirectory(tests)
endif()

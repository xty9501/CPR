# Prefer the CMake package config installed by zstd's own build, vcpkg, or
# conda-forge. Most Linux distro packages (e.g. Ubuntu/Debian's
# libzstd-dev) only ship a pkg-config file, so fall back to pkg-config and
# a manual header/library search when no config package is available.
find_package(zstd CONFIG QUIET)

if(NOT zstd_FOUND)
  find_package(PkgConfig QUIET)
  if(PkgConfig_FOUND)
    pkg_check_modules(PC_ZSTD QUIET libzstd)
  endif()

  set(
    CUCPSZ_ZSTD_ROOT ""
    CACHE PATH "Root of a zstd installation (contains include/ and lib or lib64/)"
  )

  set(_CUCPSZ_ZSTD_HINTS)
  if(CUCPSZ_ZSTD_ROOT)
    list(APPEND _CUCPSZ_ZSTD_HINTS "${CUCPSZ_ZSTD_ROOT}")
  endif()
  if(DEFINED ENV{ZSTD_ROOT})
    list(APPEND _CUCPSZ_ZSTD_HINTS "$ENV{ZSTD_ROOT}")
  endif()

  find_path(
    ZSTD_INCLUDE_DIR
    NAMES zstd.h
    HINTS ${_CUCPSZ_ZSTD_HINTS} ${PC_ZSTD_INCLUDE_DIRS}
    PATH_SUFFIXES include
  )

  find_library(
    ZSTD_LIBRARY
    NAMES zstd libzstd zstd_static
    HINTS ${_CUCPSZ_ZSTD_HINTS} ${PC_ZSTD_LIBRARY_DIRS}
    PATH_SUFFIXES lib lib64
  )

  include(FindPackageHandleStandardArgs)
  find_package_handle_standard_args(
    zstd
    REQUIRED_VARS ZSTD_LIBRARY ZSTD_INCLUDE_DIR
    REASON_FAILURE_MESSAGE
      "Install the zstd development package or set CUCPSZ_ZSTD_ROOT, ZSTD_ROOT, or zstd_DIR"
  )

  if(zstd_FOUND AND NOT TARGET zstd::libzstd_shared)
    add_library(zstd::libzstd_shared UNKNOWN IMPORTED)
    set_target_properties(
      zstd::libzstd_shared
      PROPERTIES
        IMPORTED_LOCATION "${ZSTD_LIBRARY}"
        INTERFACE_INCLUDE_DIRECTORIES "${ZSTD_INCLUDE_DIR}"
    )
  endif()

  mark_as_advanced(ZSTD_INCLUDE_DIR ZSTD_LIBRARY)
endif()

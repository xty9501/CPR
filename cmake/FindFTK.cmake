set(
  CUCPSZ_FTK_ROOT ""
  CACHE PATH "Root of an FTK installation (contains include/ and lib or lib64/)"
)

set(_CUCPSZ_FTK_HINTS)
if(CUCPSZ_FTK_ROOT)
  list(APPEND _CUCPSZ_FTK_HINTS "${CUCPSZ_FTK_ROOT}")
endif()
if(FTK_ROOT)
  list(APPEND _CUCPSZ_FTK_HINTS "${FTK_ROOT}")
endif()
if(DEFINED ENV{FTK_ROOT})
  list(APPEND _CUCPSZ_FTK_HINTS "$ENV{FTK_ROOT}")
endif()

# Accept the FTK_DIR used by older build instructions.  FTK_DIR normally
# points to <prefix>/lib{,64}/cmake/FTK, so its prefix is three levels up.
if(FTK_DIR)
  get_filename_component(_CUCPSZ_FTK_DIR_PREFIX "${FTK_DIR}/../../.." ABSOLUTE)
  list(APPEND _CUCPSZ_FTK_HINTS "${_CUCPSZ_FTK_DIR_PREFIX}")
endif()

list(
  APPEND _CUCPSZ_FTK_HINTS
  "${PROJECT_SOURCE_DIR}/external/ftk/install"
)

find_path(
  FTK_INCLUDE_DIR
  NAMES ftk/numeric/critical_point_type.hh
  HINTS ${_CUCPSZ_FTK_HINTS}
  PATH_SUFFIXES include
)

find_library(
  FTK_LIBRARY
  NAMES libftk
  HINTS ${_CUCPSZ_FTK_HINTS}
  PATH_SUFFIXES lib lib64
)

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(
  FTK
  REQUIRED_VARS FTK_INCLUDE_DIR FTK_LIBRARY
)

if(FTK_FOUND AND NOT TARGET FTK::libftk)
  add_library(FTK::libftk SHARED IMPORTED)
  set_target_properties(
    FTK::libftk
    PROPERTIES
      IMPORTED_LOCATION "${FTK_LIBRARY}"
      INTERFACE_INCLUDE_DIRECTORIES "${FTK_INCLUDE_DIR}"
  )
endif()

mark_as_advanced(FTK_INCLUDE_DIR FTK_LIBRARY)

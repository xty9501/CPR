if(NOT CUCPSZ_BUILD_CPU_LIBRARY)
  return()
endif()

add_library(
  cpsz
  sz_compression_utils.cpp
  sz_compress_cp_preserve_2d.cpp
  sz_compress_cp_preserve_2d_bilinear.cpp
  sz_compress_cp_preserve_3d.cpp
  sz_compress_3d.cpp
  sz_compress_pwr.cpp
  sz_decompression_utils.cpp
  sz_decompress_cp_preserve_2d.cpp
  sz_decompress_cp_preserve_3d.cpp
  sz_decompress_3d.cpp
  sz_decompress_pwr.cpp
  sz_huffman.cpp
  sz_lossless.cpp
)

add_library(cucpsz::cpsz ALIAS cpsz)

target_include_directories(
  cpsz
  PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

target_link_libraries(
  cpsz
  PUBLIC
    ${CUCPSZ_ZSTD_TARGET}
  PRIVATE
    FTK::libftk
)

install(
  TARGETS cpsz
  EXPORT cucpszTargets
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
  INCLUDES DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
)

install(
  DIRECTORY "${PROJECT_SOURCE_DIR}/include/"
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
  FILES_MATCHING PATTERN "*.hpp"
)

if(CUCPSZ_BUILD_CPU_LIBRARY)
  add_executable(sz_test sz_compress_test.cpp)
  target_link_libraries(sz_test PRIVATE cucpsz::cpsz)

  add_executable(sz_test_with_eb sz_compress_test_with_eb.cpp)
  target_link_libraries(sz_test_with_eb PRIVATE cucpsz::cpsz)

  add_executable(
    sz_compress_cp_preserve_2d_test
    sz_compress_cp_preserve_2d_test.cpp
  )
  target_link_libraries(sz_compress_cp_preserve_2d_test PRIVATE cucpsz::cpsz)

  add_executable(
    sz_compress_cp_preserve_3d_test
    sz_compress_cp_preserve_3d_test.cpp
  )
  target_link_libraries(
    sz_compress_cp_preserve_3d_test
    PRIVATE cucpsz::cpsz FTK::libftk
  )

  add_executable(
    sz_compress_cp_preserve_3d_unstructured_test
    sz_compress_cp_preserve_3d_unstructured_test.cpp
  )
  target_link_libraries(
    sz_compress_cp_preserve_3d_unstructured_test
    PRIVATE cucpsz::cpsz
  )

  add_executable(sz_compress_2d_with_eb sz_compress_2d_with_eb.cpp)
  target_link_libraries(sz_compress_2d_with_eb PRIVATE cucpsz::cpsz)

  add_executable(cp_extraction_2d cp_extraction_2d.cpp)
  target_link_libraries(cp_extraction_2d PRIVATE cucpsz::cpsz FTK::libftk)

  add_executable(cp_extraction_3d cp_extraction_3d.cpp)
  target_link_libraries(cp_extraction_3d PRIVATE cucpsz::cpsz FTK::libftk)
endif()

if(CUCPSZ_BUILD_GPU)
  add_executable(
    test_online_cp_reference
    online/test_online_cp_reference.cu
  )
  target_include_directories(
    test_online_cp_reference
    PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/online"
      "${PROJECT_SOURCE_DIR}/src/cuda"
  )
  target_link_libraries(
    test_online_cp_reference
    PRIVATE cucpsz::cuda_options
  )
endif()

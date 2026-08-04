add_library(cucpsz_cuda_options INTERFACE)
add_library(cucpsz::cuda_options ALIAS cucpsz_cuda_options)

target_compile_features(
  cucpsz_cuda_options
  INTERFACE
    cxx_std_17
    cuda_std_17
)

target_compile_definitions(cucpsz_cuda_options INTERFACE PSZ_USE_CUDA=1)

target_compile_options(
  cucpsz_cuda_options
  INTERFACE
    $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda;--expt-relaxed-constexpr>
)

target_include_directories(
  cucpsz_cuda_options
  INTERFACE
    "${PROJECT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries(cucpsz_cuda_options INTERFACE CUDA::cudart)

# The entropy bridge uses the current vendored cuSZ headers.  Keep it separate
# from the customized legacy Lorenzo sources, which intentionally use the
# compatibility header snapshot under external/cusz_compat.
add_library(
  cucpsz_entropy
  STATIC
  gpu_ans_bridge.cu
  gpu_huffman_bridge.cu
  gpu_zstd_bridge.cu
  gpu_lz4_bridge.cu
)

target_link_libraries(
  cucpsz_entropy
  PUBLIC
    cucpsz::cuda_options
    nvcomp::nvcomp
    PHF::phf_cu
    psz_cu_core
)

add_library(
  cucpsz_lorenzo
  STATIC
  cusz/lproto_c.cu
  cusz/lproto_x.cu
)

target_include_directories(
  cucpsz_lorenzo
  PRIVATE
    "${PROJECT_SOURCE_DIR}/external/cusz_compat/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/cusz"
)

target_link_libraries(cucpsz_lorenzo PUBLIC cucpsz::cuda_options)

add_library(cucpsz_cuda INTERFACE)
add_library(cucpsz::cuda ALIAS cucpsz_cuda)

target_include_directories(
  cucpsz_cuda
  INTERFACE
    "${PROJECT_SOURCE_DIR}/external/cusz_compat/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/cusz"
)

target_link_libraries(
  cucpsz_cuda
  INTERFACE
    cucpsz::cuda_options
    cucpsz_entropy
    cucpsz_lorenzo
)

set_target_properties(
  cucpsz_entropy
  cucpsz_lorenzo
  PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RESOLVE_DEVICE_SYMBOLS OFF
)

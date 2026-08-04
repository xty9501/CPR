#ifndef GPU_ZSTD_BRIDGE_HPP
#define GPU_ZSTD_BRIDGE_HPP

#include <cstddef>
#include <cstdint>

// Optional second-stage nvCOMP Zstd pass applied on top of an already
// entropy-coded (ANS/Huffman) blob set. All device buffers are sized from a
// caller-supplied worst-case bound and allocated once at workspace
// construction, so the timed compress/decompress calls never touch the CUDA
// allocator. Worst-case sizes (and therefore the persistent memory this
// reserves) scale linearly with the field element count `n` -- they are not
// fixed constants.
struct GpuZstdEncodeWorkspace;
struct GpuZstdDecodeWorkspace;

// Callers should size max_input_bytes/max_output_bytes below using
// cucpsz_lossless_worst_case_bound() from cucpsz_2d_format.hpp.

// max_input_bytes[i]: worst-case size (in bytes) blob i can reach before
// Zstd. Determines the size of the persistent output buffers and scratch.
GpuZstdEncodeWorkspace* create_gpu_zstd_encode_workspace(
    const std::size_t* max_input_bytes, std::size_t count, void* stream);
void destroy_gpu_zstd_encode_workspace(GpuZstdEncodeWorkspace* workspace);

// device_blobs[i]/blob_lens[i]: the real (data-dependent) ANS/Huffman output,
// already resident on the GPU. out_device_blobs[i] is set to a pointer into
// the workspace's own pre-allocated buffers (valid until the next call or
// workspace destruction); out_lens[i] receives the actual Zstd-compressed
// size (already copied back to the host before this returns).
void run_gpu_zstd_compress_device(
    GpuZstdEncodeWorkspace* workspace,
    const std::uint8_t* const* device_blobs, const std::size_t* blob_lens,
    std::size_t count,
    std::uint8_t** out_device_blobs, std::size_t* out_lens,
    float* out_kernel_ms);

// h_blobs/blob_lens: the on-disk Zstd bitstreams (NVCOMP_NATIVE, so each one
// self-describes its decompressed size). max_output_bytes[i] bounds the
// pre-allocated decompressed output buffer for blob i. Uploads and
// nvCOMP's configure_decompression() (which inspects the bitstream headers)
// both happen inside this constructor, so the only work left for the timed
// decode call is the actual decompress() kernel launch.
GpuZstdDecodeWorkspace* create_gpu_zstd_decode_workspace(
    const std::uint8_t* const* h_blobs, const std::size_t* blob_lens,
    const std::size_t* max_output_bytes, std::size_t count, void* stream);
void destroy_gpu_zstd_decode_workspace(GpuZstdDecodeWorkspace* workspace);

// out_device_blobs[i] is set to a pointer into the workspace's own
// pre-allocated decompressed-output buffers; out_lens[i] receives the actual
// decompressed size (already known from configure_decompression()).
void run_gpu_zstd_decompress_device(
    GpuZstdDecodeWorkspace* workspace,
    std::uint8_t** out_device_blobs, std::size_t* out_lens,
    float* out_kernel_ms);

#endif

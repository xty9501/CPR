#ifndef GPU_LZ4_BRIDGE_HPP
#define GPU_LZ4_BRIDGE_HPP

#include <cstddef>
#include <cstdint>

// Optional second-stage nvCOMP LZ4 pass applied on top of an already
// entropy-coded (ANS/Huffman) blob set. Mirrors gpu_zstd_bridge.hpp exactly
// (see that file for the fuller rationale) -- same worst-case-sized
// pre-allocation discipline, same call shape, just backed by
// nvcomp::LZ4Manager instead of nvcomp::ZstdManager. All device buffers are
// allocated once at workspace construction so the timed compress/decompress
// calls never touch the CUDA allocator.
struct GpuLz4EncodeWorkspace;
struct GpuLz4DecodeWorkspace;

// Callers should size max_input_bytes/max_output_bytes below using
// cucpsz_lossless_worst_case_bound() from cucpsz_2d_format.hpp.

// max_input_bytes[i]: worst-case size (in bytes) blob i can reach before
// LZ4. Determines the size of the persistent output buffers and scratch.
GpuLz4EncodeWorkspace* create_gpu_lz4_encode_workspace(
    const std::size_t* max_input_bytes, std::size_t count, void* stream);
void destroy_gpu_lz4_encode_workspace(GpuLz4EncodeWorkspace* workspace);

// device_blobs[i]/blob_lens[i]: the real (data-dependent) ANS/Huffman output,
// already resident on the GPU. out_device_blobs[i] is set to a pointer into
// the workspace's own pre-allocated buffers (valid until the next call or
// workspace destruction); out_lens[i] receives the actual LZ4-compressed
// size (already copied back to the host before this returns).
void run_gpu_lz4_compress_device(
    GpuLz4EncodeWorkspace* workspace,
    const std::uint8_t* const* device_blobs, const std::size_t* blob_lens,
    std::size_t count,
    std::uint8_t** out_device_blobs, std::size_t* out_lens,
    float* out_kernel_ms);

// h_blobs/blob_lens: the on-disk LZ4 bitstreams (NVCOMP_NATIVE, so each one
// self-describes its decompressed size). max_output_bytes[i] bounds the
// pre-allocated decompressed output buffer for blob i. Uploads and
// nvCOMP's configure_decompression() (which inspects the bitstream headers)
// both happen inside this constructor, so the only work left for the timed
// decode call is the actual decompress() kernel launch.
GpuLz4DecodeWorkspace* create_gpu_lz4_decode_workspace(
    const std::uint8_t* const* h_blobs, const std::size_t* blob_lens,
    const std::size_t* max_output_bytes, std::size_t count, void* stream);
void destroy_gpu_lz4_decode_workspace(GpuLz4DecodeWorkspace* workspace);

// out_device_blobs[i] is set to a pointer into the workspace's own
// pre-allocated decompressed-output buffers; out_lens[i] receives the actual
// decompressed size (already known from configure_decompression()).
void run_gpu_lz4_decompress_device(
    GpuLz4DecodeWorkspace* workspace,
    std::uint8_t** out_device_blobs, std::size_t* out_lens,
    float* out_kernel_ms);

#endif

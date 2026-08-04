/*
 * nvCOMP LZ4 integration for cpSZ-GPU.
 *
 * nvCOMP is distributed by NVIDIA under its own license. This file contains
 * only cpSZ-GPU integration code and does not copy nvCOMP implementation code.
 */

#include "gpu_lz4_bridge.hpp"

#include <cuda_runtime.h>
#include <nvcomp/lz4.hpp>

#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

#ifndef CPSZ_LZ4_CHUNK_BYTES
#define CPSZ_LZ4_CHUNK_BYTES (64 * 1024)
#endif
constexpr size_t kLz4ChunkBytes = CPSZ_LZ4_CHUNK_BYTES;

// Measured empirically (probe against nvCOMP 5.3.0, batched compress):
// LZ4's scratch has no large fixed floor like Zstd's (~920 MB) -- it's
// consistently ~1.5x the total worst-case uncompressed bytes once the
// batch has more than a handful of chunks (0.13 MB for 300 bytes, 45 MB
// for 30 MB, 3.6 GB for 2.4 GB), and decode-side scratch is smaller still
// (~1.6 MB even at 2.4 GB). This was verified separately rather than
// assumed from Zstd's numbers, since those two constants turned out to be
// very different in practice. 2x the worst-case uncompressed bytes plus a
// small fixed 4 MiB margin comfortably covers every measured point with
// margin.
constexpr size_t kLz4ScratchBytesPerUncompressedByte = 2;
constexpr size_t kLz4ScratchMargin = 4ull << 20;

void check_cuda(cudaError_t status, const char* operation)
{
    if (status != cudaSuccess) {
        throw std::runtime_error(
            std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

void check_nvcomp(nvcompStatus_t status, const char* operation)
{
    if (status != nvcompSuccess) {
        throw std::runtime_error(
            std::string(operation) + " failed with nvCOMP status " +
            std::to_string(static_cast<int>(status)));
    }
}

size_t scratch_capacity_for(size_t total_uncompressed_bytes)
{
    if (total_uncompressed_bytes >
        (std::numeric_limits<size_t>::max() - kLz4ScratchMargin) /
            kLz4ScratchBytesPerUncompressedByte) {
        throw std::overflow_error("LZ4 scratch capacity overflow");
    }
    return kLz4ScratchBytesPerUncompressedByte * total_uncompressed_bytes +
           kLz4ScratchMargin;
}

}  // namespace

struct GpuLz4EncodeWorkspace {
    size_t count = 0;
    cudaStream_t stream = nullptr;
    void* d_scratch = nullptr;
    size_t scratch_capacity = 0;
    size_t scratch_requested = 0;
    size_t* d_output_sizes = nullptr;
    std::vector<uint8_t*> outputs;
    std::vector<size_t> max_output_bytes;
    std::unique_ptr<nvcomp::LZ4Manager> manager;
    cudaEvent_t compress_start = nullptr;
    cudaEvent_t compress_stop = nullptr;

    GpuLz4EncodeWorkspace(
        const size_t* max_input_bytes, size_t blob_count, cudaStream_t user_stream)
        : count(blob_count), stream(user_stream), outputs(blob_count, nullptr)
    {
        try {
            manager = std::make_unique<nvcomp::LZ4Manager>(
                kLz4ChunkBytes, nvcompBatchedLZ4CompressDefaultOpts,
                nvcompBatchedLZ4DecompressDefaultOpts, stream,
                nvcomp::NoComputeNoVerify, nvcomp::BitstreamKind::NVCOMP_NATIVE);

            size_t total_max_bytes = 0;
            for (size_t i = 0; i < count; ++i) {
                if (max_input_bytes[i] >
                    std::numeric_limits<size_t>::max() - total_max_bytes) {
                    throw std::overflow_error("LZ4 worst-case input size overflow");
                }
                total_max_bytes += max_input_bytes[i];
            }
            scratch_capacity = scratch_capacity_for(total_max_bytes);
            check_cuda(cudaMalloc(&d_scratch, scratch_capacity),
                       "allocate persistent LZ4 encode scratch");
            manager->set_scratch_allocators(
                [this](size_t requested) -> void* {
                    scratch_requested = requested;
                    if (requested > scratch_capacity) {
                        throw std::runtime_error(
                            "Preallocated LZ4 encode scratch buffer is too small: "
                            "requested " + std::to_string(requested) +
                            ", capacity " + std::to_string(scratch_capacity));
                    }
                    return d_scratch;
                },
                [](void*, size_t) {});

            auto worst_case_configs = manager->configure_compression(
                std::vector<size_t>(max_input_bytes, max_input_bytes + count));
            max_output_bytes.resize(count);
            for (size_t i = 0; i < count; ++i) {
                max_output_bytes[i] = worst_case_configs[i].max_compressed_buffer_size;
                check_cuda(cudaMalloc(&outputs[i], max_output_bytes[i]),
                           "allocate persistent LZ4 encode output");
            }
            check_cuda(cudaMalloc(&d_output_sizes, count * sizeof(size_t)),
                       "allocate persistent LZ4 encode output sizes");
            check_cuda(cudaEventCreate(&compress_start),
                       "create LZ4 compress start event");
            check_cuda(cudaEventCreate(&compress_stop),
                       "create LZ4 compress stop event");
            check_cuda(cudaStreamSynchronize(stream),
                       "finish persistent LZ4 encode setup");
        }
        catch (...) {
            release();
            throw;
        }
    }

    ~GpuLz4EncodeWorkspace() { release(); }

    void release()
    {
        if (compress_start) cudaEventDestroy(compress_start);
        if (compress_stop) cudaEventDestroy(compress_stop);
        compress_start = compress_stop = nullptr;
        if (d_output_sizes) cudaFree(d_output_sizes);
        d_output_sizes = nullptr;
        for (auto& output : outputs) {
            if (output) cudaFree(output);
            output = nullptr;
        }
        if (manager) manager->deallocate_gpu_mem();
        manager.reset();
        if (d_scratch) cudaFree(d_scratch);
        d_scratch = nullptr;
    }
};

struct GpuLz4DecodeWorkspace {
    size_t count = 0;
    cudaStream_t stream = nullptr;
    void* d_scratch = nullptr;
    size_t scratch_capacity = 0;
    size_t scratch_requested = 0;
    std::vector<uint8_t*> d_inputs;
    std::vector<const uint8_t*> input_ptrs;
    std::vector<uint8_t*> outputs;
    std::unique_ptr<nvcomp::LZ4Manager> manager;
    std::vector<nvcomp::DecompressionConfig> configs;
    cudaEvent_t decompress_start = nullptr;
    cudaEvent_t decompress_stop = nullptr;

    GpuLz4DecodeWorkspace(
        const uint8_t* const* h_blobs, const size_t* blob_lens,
        const size_t* max_output_bytes, size_t blob_count, cudaStream_t user_stream)
        : count(blob_count), stream(user_stream),
          d_inputs(blob_count, nullptr), input_ptrs(blob_count, nullptr),
          outputs(blob_count, nullptr)
    {
        try {
            for (size_t i = 0; i < count; ++i) {
                if (!h_blobs[i] || blob_lens[i] == 0) {
                    throw std::runtime_error("Invalid LZ4 compressed substream");
                }
                check_cuda(cudaMalloc(&d_inputs[i], blob_lens[i]),
                           "allocate persistent LZ4 decode input");
                check_cuda(cudaMemcpyAsync(
                               d_inputs[i], h_blobs[i], blob_lens[i],
                               cudaMemcpyHostToDevice, stream),
                           "upload persistent LZ4 decode input");
                input_ptrs[i] = d_inputs[i];
                check_cuda(cudaMalloc(&outputs[i], max_output_bytes[i]),
                           "allocate persistent LZ4 decode output");
            }

            manager = std::make_unique<nvcomp::LZ4Manager>(
                kLz4ChunkBytes, nvcompBatchedLZ4CompressDefaultOpts,
                nvcompBatchedLZ4DecompressDefaultOpts, stream,
                nvcomp::NoComputeNoVerify, nvcomp::BitstreamKind::NVCOMP_NATIVE);

            size_t total_max_bytes = 0;
            for (size_t i = 0; i < count; ++i) {
                if (max_output_bytes[i] >
                    std::numeric_limits<size_t>::max() - total_max_bytes) {
                    throw std::overflow_error("LZ4 worst-case output size overflow");
                }
                total_max_bytes += max_output_bytes[i];
            }
            scratch_capacity = scratch_capacity_for(total_max_bytes);
            check_cuda(cudaMalloc(&d_scratch, scratch_capacity),
                       "allocate persistent LZ4 decode scratch");
            manager->set_scratch_allocators(
                [this](size_t requested) -> void* {
                    scratch_requested = requested;
                    if (requested > scratch_capacity) {
                        throw std::runtime_error(
                            "Preallocated LZ4 decode scratch buffer is too small: "
                            "requested " + std::to_string(requested) +
                            ", capacity " + std::to_string(scratch_capacity));
                    }
                    return d_scratch;
                },
                [](void*, size_t) {});

            // configure_decompression synchronizes the stream internally to
            // inspect the NVCOMP_NATIVE bitstream headers; that happens here,
            // at construction time, not in the later timed decode call.
            check_cuda(cudaStreamSynchronize(stream),
                       "finish persistent LZ4 decode uploads");
            configs = manager->configure_decompression(input_ptrs.data(), count);
            for (size_t i = 0; i < count; ++i) {
                if (configs[i].decomp_data_size > max_output_bytes[i]) {
                    throw std::runtime_error(
                        "LZ4 decompressed size exceeds preallocated output buffer");
                }
            }
            check_cuda(cudaEventCreate(&decompress_start),
                       "create LZ4 decompress start event");
            check_cuda(cudaEventCreate(&decompress_stop),
                       "create LZ4 decompress stop event");
            check_cuda(cudaStreamSynchronize(stream),
                       "finish persistent LZ4 decode configuration");
        }
        catch (...) {
            release();
            throw;
        }
    }

    ~GpuLz4DecodeWorkspace() { release(); }

    void release()
    {
        if (decompress_start) cudaEventDestroy(decompress_start);
        if (decompress_stop) cudaEventDestroy(decompress_stop);
        decompress_start = decompress_stop = nullptr;
        configs.clear();
        if (manager) manager->deallocate_gpu_mem();
        manager.reset();
        if (d_scratch) cudaFree(d_scratch);
        d_scratch = nullptr;
        for (auto& output : outputs) {
            if (output) cudaFree(output);
            output = nullptr;
        }
        for (auto& input : d_inputs) {
            if (input) cudaFree(input);
            input = nullptr;
        }
    }
};

GpuLz4EncodeWorkspace* create_gpu_lz4_encode_workspace(
    const size_t* max_input_bytes, size_t count, void* stream)
{
    return new GpuLz4EncodeWorkspace(
        max_input_bytes, count, reinterpret_cast<cudaStream_t>(stream));
}

void destroy_gpu_lz4_encode_workspace(GpuLz4EncodeWorkspace* workspace)
{
    delete workspace;
}

void run_gpu_lz4_compress_device(
    GpuLz4EncodeWorkspace* workspace,
    const uint8_t* const* device_blobs, const size_t* blob_lens, size_t count,
    uint8_t** out_device_blobs, size_t* out_lens,
    float* out_kernel_ms)
{
    if (!workspace || workspace->count != count) {
        throw std::runtime_error("LZ4 encode workspace size mismatch");
    }

    auto configs = workspace->manager->configure_compression(
        std::vector<size_t>(blob_lens, blob_lens + count));
    for (size_t i = 0; i < count; ++i) {
        if (configs[i].max_compressed_buffer_size > workspace->max_output_bytes[i]) {
            throw std::runtime_error(
                "LZ4 compressed output may exceed preallocated buffer");
        }
    }

    check_cuda(cudaEventRecord(workspace->compress_start, workspace->stream),
               "record LZ4 compress start");
    workspace->manager->compress(
        device_blobs, workspace->outputs.data(), configs, workspace->d_output_sizes);
    check_cuda(cudaEventRecord(workspace->compress_stop, workspace->stream),
               "record LZ4 compress stop");
    check_cuda(cudaEventSynchronize(workspace->compress_stop),
               "finish LZ4 compression");

    std::vector<size_t> compressed_sizes(count);
    check_cuda(cudaMemcpy(
                   compressed_sizes.data(), workspace->d_output_sizes,
                   count * sizeof(size_t), cudaMemcpyDeviceToHost),
               "download LZ4 compressed sizes");
    for (size_t i = 0; i < count; ++i) {
        check_nvcomp(*configs[i].get_status(), "LZ4 compression");
        out_lens[i] = compressed_sizes[i];
        out_device_blobs[i] = workspace->outputs[i];
    }

    check_cuda(cudaEventElapsedTime(
                   out_kernel_ms, workspace->compress_start, workspace->compress_stop),
               "measure LZ4 compression");
}

GpuLz4DecodeWorkspace* create_gpu_lz4_decode_workspace(
    const uint8_t* const* h_blobs, const size_t* blob_lens,
    const size_t* max_output_bytes, size_t count, void* stream)
{
    return new GpuLz4DecodeWorkspace(
        h_blobs, blob_lens, max_output_bytes, count,
        reinterpret_cast<cudaStream_t>(stream));
}

void destroy_gpu_lz4_decode_workspace(GpuLz4DecodeWorkspace* workspace)
{
    delete workspace;
}

void run_gpu_lz4_decompress_device(
    GpuLz4DecodeWorkspace* workspace,
    uint8_t** out_device_blobs, size_t* out_lens,
    float* out_kernel_ms)
{
    if (!workspace) throw std::invalid_argument("LZ4 decode workspace is null");

    check_cuda(cudaEventRecord(workspace->decompress_start, workspace->stream),
               "record LZ4 decompress start");
    workspace->manager->decompress(
        workspace->outputs.data(), workspace->input_ptrs.data(), workspace->configs);
    check_cuda(cudaEventRecord(workspace->decompress_stop, workspace->stream),
               "record LZ4 decompress stop");
    check_cuda(cudaEventSynchronize(workspace->decompress_stop),
               "finish LZ4 decompression");

    for (size_t i = 0; i < workspace->count; ++i) {
        check_nvcomp(*workspace->configs[i].get_status(), "LZ4 decompression");
        out_device_blobs[i] = workspace->outputs[i];
        out_lens[i] = workspace->configs[i].decomp_data_size;
    }

    check_cuda(cudaEventElapsedTime(
                   out_kernel_ms, workspace->decompress_start,
                   workspace->decompress_stop),
               "measure LZ4 decompression");
}

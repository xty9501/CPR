/*
 * nvCOMP Zstd integration for cpSZ-GPU.
 *
 * nvCOMP is distributed by NVIDIA under its own license. This file contains
 * only cpSZ-GPU integration code and does not copy nvCOMP implementation code.
 */

#include "gpu_zstd_bridge.hpp"

#include <cuda_runtime.h>
#include <nvcomp/zstd.hpp>

#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

#ifndef CPSZ_ZSTD_CHUNK_BYTES
#define CPSZ_ZSTD_CHUNK_BYTES (64 * 1024)
#endif
constexpr size_t kZstdChunkBytes = CPSZ_ZSTD_CHUNK_BYTES;

// Measured empirically (probe against nvCOMP 5.3.0, batched compress/
// decompress): scratch has a large FIXED floor of ~920 MB per ZstdManager
// instance -- present even for a handful of tiny chunks -- plus a variable
// component of roughly 170 KB per 64 KB chunk (~2.7x the chunk bytes),
// which dominates once the batch is large (e.g. ~7.2 GB total for a
// 2.4 GB / 36624-chunk batch). Both terms are essentially independent of
// how compressible the real data is (driven by chunk count, not achieved
// ratio). 4x the worst-case uncompressed bytes covers the variable term
// with margin; the fixed 1536 MB margin covers the floor with ~600 MB of
// headroom above the measured ~920 MB, since the exact floor isn't
// documented and could shift slightly across nvCOMP versions.
constexpr size_t kZstdScratchBytesPerUncompressedByte = 4;
constexpr size_t kZstdScratchMargin = 1536ull << 20;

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
        (std::numeric_limits<size_t>::max() - kZstdScratchMargin) /
            kZstdScratchBytesPerUncompressedByte) {
        throw std::overflow_error("Zstd scratch capacity overflow");
    }
    return kZstdScratchBytesPerUncompressedByte * total_uncompressed_bytes +
           kZstdScratchMargin;
}

}  // namespace

struct GpuZstdEncodeWorkspace {
    size_t count = 0;
    cudaStream_t stream = nullptr;
    void* d_scratch = nullptr;
    size_t scratch_capacity = 0;
    size_t scratch_requested = 0;
    size_t* d_output_sizes = nullptr;
    std::vector<uint8_t*> outputs;
    std::vector<size_t> max_output_bytes;
    std::unique_ptr<nvcomp::ZstdManager> manager;
    cudaEvent_t compress_start = nullptr;
    cudaEvent_t compress_stop = nullptr;

    GpuZstdEncodeWorkspace(
        const size_t* max_input_bytes, size_t blob_count, cudaStream_t user_stream)
        : count(blob_count), stream(user_stream), outputs(blob_count, nullptr)
    {
        try {
            manager = std::make_unique<nvcomp::ZstdManager>(
                kZstdChunkBytes, nvcompBatchedZstdCompressDefaultOpts,
                nvcompBatchedZstdDecompressDefaultOpts, stream,
                nvcomp::NoComputeNoVerify, nvcomp::BitstreamKind::NVCOMP_NATIVE);

            size_t total_max_bytes = 0;
            for (size_t i = 0; i < count; ++i) {
                if (max_input_bytes[i] >
                    std::numeric_limits<size_t>::max() - total_max_bytes) {
                    throw std::overflow_error("Zstd worst-case input size overflow");
                }
                total_max_bytes += max_input_bytes[i];
            }
            scratch_capacity = scratch_capacity_for(total_max_bytes);
            check_cuda(cudaMalloc(&d_scratch, scratch_capacity),
                       "allocate persistent Zstd encode scratch");
            manager->set_scratch_allocators(
                [this](size_t requested) -> void* {
                    scratch_requested = requested;
                    if (requested > scratch_capacity) {
                        throw std::runtime_error(
                            "Preallocated Zstd encode scratch buffer is too small: "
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
                           "allocate persistent Zstd encode output");
            }
            check_cuda(cudaMalloc(&d_output_sizes, count * sizeof(size_t)),
                       "allocate persistent Zstd encode output sizes");
            check_cuda(cudaEventCreate(&compress_start),
                       "create Zstd compress start event");
            check_cuda(cudaEventCreate(&compress_stop),
                       "create Zstd compress stop event");
            check_cuda(cudaStreamSynchronize(stream),
                       "finish persistent Zstd encode setup");
        }
        catch (...) {
            release();
            throw;
        }
    }

    ~GpuZstdEncodeWorkspace() { release(); }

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

struct GpuZstdDecodeWorkspace {
    size_t count = 0;
    cudaStream_t stream = nullptr;
    void* d_scratch = nullptr;
    size_t scratch_capacity = 0;
    size_t scratch_requested = 0;
    std::vector<uint8_t*> d_inputs;
    std::vector<const uint8_t*> input_ptrs;
    std::vector<uint8_t*> outputs;
    std::unique_ptr<nvcomp::ZstdManager> manager;
    std::vector<nvcomp::DecompressionConfig> configs;
    cudaEvent_t decompress_start = nullptr;
    cudaEvent_t decompress_stop = nullptr;

    GpuZstdDecodeWorkspace(
        const uint8_t* const* h_blobs, const size_t* blob_lens,
        const size_t* max_output_bytes, size_t blob_count, cudaStream_t user_stream)
        : count(blob_count), stream(user_stream),
          d_inputs(blob_count, nullptr), input_ptrs(blob_count, nullptr),
          outputs(blob_count, nullptr)
    {
        try {
            for (size_t i = 0; i < count; ++i) {
                if (!h_blobs[i] || blob_lens[i] == 0) {
                    throw std::runtime_error("Invalid Zstd compressed substream");
                }
                check_cuda(cudaMalloc(&d_inputs[i], blob_lens[i]),
                           "allocate persistent Zstd decode input");
                check_cuda(cudaMemcpyAsync(
                               d_inputs[i], h_blobs[i], blob_lens[i],
                               cudaMemcpyHostToDevice, stream),
                           "upload persistent Zstd decode input");
                input_ptrs[i] = d_inputs[i];
                check_cuda(cudaMalloc(&outputs[i], max_output_bytes[i]),
                           "allocate persistent Zstd decode output");
            }

            manager = std::make_unique<nvcomp::ZstdManager>(
                kZstdChunkBytes, nvcompBatchedZstdCompressDefaultOpts,
                nvcompBatchedZstdDecompressDefaultOpts, stream,
                nvcomp::NoComputeNoVerify, nvcomp::BitstreamKind::NVCOMP_NATIVE);

            size_t total_max_bytes = 0;
            for (size_t i = 0; i < count; ++i) {
                if (max_output_bytes[i] >
                    std::numeric_limits<size_t>::max() - total_max_bytes) {
                    throw std::overflow_error("Zstd worst-case output size overflow");
                }
                total_max_bytes += max_output_bytes[i];
            }
            scratch_capacity = scratch_capacity_for(total_max_bytes);
            check_cuda(cudaMalloc(&d_scratch, scratch_capacity),
                       "allocate persistent Zstd decode scratch");
            manager->set_scratch_allocators(
                [this](size_t requested) -> void* {
                    scratch_requested = requested;
                    if (requested > scratch_capacity) {
                        throw std::runtime_error(
                            "Preallocated Zstd decode scratch buffer is too small: "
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
                       "finish persistent Zstd decode uploads");
            configs = manager->configure_decompression(input_ptrs.data(), count);
            for (size_t i = 0; i < count; ++i) {
                if (configs[i].decomp_data_size > max_output_bytes[i]) {
                    throw std::runtime_error(
                        "Zstd decompressed size exceeds preallocated output buffer");
                }
            }
            check_cuda(cudaEventCreate(&decompress_start),
                       "create Zstd decompress start event");
            check_cuda(cudaEventCreate(&decompress_stop),
                       "create Zstd decompress stop event");
            check_cuda(cudaStreamSynchronize(stream),
                       "finish persistent Zstd decode configuration");
        }
        catch (...) {
            release();
            throw;
        }
    }

    ~GpuZstdDecodeWorkspace() { release(); }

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

GpuZstdEncodeWorkspace* create_gpu_zstd_encode_workspace(
    const size_t* max_input_bytes, size_t count, void* stream)
{
    return new GpuZstdEncodeWorkspace(
        max_input_bytes, count, reinterpret_cast<cudaStream_t>(stream));
}

void destroy_gpu_zstd_encode_workspace(GpuZstdEncodeWorkspace* workspace)
{
    delete workspace;
}

void run_gpu_zstd_compress_device(
    GpuZstdEncodeWorkspace* workspace,
    const uint8_t* const* device_blobs, const size_t* blob_lens, size_t count,
    uint8_t** out_device_blobs, size_t* out_lens,
    float* out_kernel_ms)
{
    if (!workspace || workspace->count != count) {
        throw std::runtime_error("Zstd encode workspace size mismatch");
    }

    auto configs = workspace->manager->configure_compression(
        std::vector<size_t>(blob_lens, blob_lens + count));
    for (size_t i = 0; i < count; ++i) {
        if (configs[i].max_compressed_buffer_size > workspace->max_output_bytes[i]) {
            throw std::runtime_error(
                "Zstd compressed output may exceed preallocated buffer");
        }
    }

    check_cuda(cudaEventRecord(workspace->compress_start, workspace->stream),
               "record Zstd compress start");
    workspace->manager->compress(
        device_blobs, workspace->outputs.data(), configs, workspace->d_output_sizes);
    check_cuda(cudaEventRecord(workspace->compress_stop, workspace->stream),
               "record Zstd compress stop");
    check_cuda(cudaEventSynchronize(workspace->compress_stop),
               "finish Zstd compression");

    std::vector<size_t> compressed_sizes(count);
    check_cuda(cudaMemcpy(
                   compressed_sizes.data(), workspace->d_output_sizes,
                   count * sizeof(size_t), cudaMemcpyDeviceToHost),
               "download Zstd compressed sizes");
    for (size_t i = 0; i < count; ++i) {
        check_nvcomp(*configs[i].get_status(), "Zstd compression");
        out_lens[i] = compressed_sizes[i];
        out_device_blobs[i] = workspace->outputs[i];
    }

    check_cuda(cudaEventElapsedTime(
                   out_kernel_ms, workspace->compress_start, workspace->compress_stop),
               "measure Zstd compression");
}

GpuZstdDecodeWorkspace* create_gpu_zstd_decode_workspace(
    const uint8_t* const* h_blobs, const size_t* blob_lens,
    const size_t* max_output_bytes, size_t count, void* stream)
{
    return new GpuZstdDecodeWorkspace(
        h_blobs, blob_lens, max_output_bytes, count,
        reinterpret_cast<cudaStream_t>(stream));
}

void destroy_gpu_zstd_decode_workspace(GpuZstdDecodeWorkspace* workspace)
{
    delete workspace;
}

void run_gpu_zstd_decompress_device(
    GpuZstdDecodeWorkspace* workspace,
    uint8_t** out_device_blobs, size_t* out_lens,
    float* out_kernel_ms)
{
    if (!workspace) throw std::invalid_argument("Zstd decode workspace is null");

    check_cuda(cudaEventRecord(workspace->decompress_start, workspace->stream),
               "record Zstd decompress start");
    workspace->manager->decompress(
        workspace->outputs.data(), workspace->input_ptrs.data(), workspace->configs);
    check_cuda(cudaEventRecord(workspace->decompress_stop, workspace->stream),
               "record Zstd decompress stop");
    check_cuda(cudaEventSynchronize(workspace->decompress_stop),
               "finish Zstd decompression");

    for (size_t i = 0; i < workspace->count; ++i) {
        check_nvcomp(*workspace->configs[i].get_status(), "Zstd decompression");
        out_device_blobs[i] = workspace->outputs[i];
        out_lens[i] = workspace->configs[i].decomp_data_size;
    }

    check_cuda(cudaEventElapsedTime(
                   out_kernel_ms, workspace->decompress_start,
                   workspace->decompress_stop),
               "measure Zstd decompression");
}

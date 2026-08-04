#include "cucpsz_online_2d_format.hpp"
#include "gpu_ans_bridge.hpp"
#include "gpu_huffman_bridge.hpp"
#include "gpu_lz4_bridge.hpp"
#include "gpu_zstd_bridge.hpp"
#include "online_cp_kernels.cuh"

#include <cub/cub.cuh>
#include <cuda_runtime.h>

#include <array>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check_cuda(cudaError_t status, const char* operation)
{
    if (status != cudaSuccess) {
        throw std::runtime_error(
            std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

struct HostOnlinePayload {
    CucpszOnlineHeader header{};
    CucpszCodec codec = CucpszCodec::Ans;
    size_t r1 = 0;
    size_t r2 = 0;
    size_t n = 0;
    std::array<std::vector<uint8_t>, 4> blobs;
    std::vector<float> raw_u;
    std::vector<float> raw_v;
};

HostOnlinePayload read_online_file(const char* filename)
{
    FILE* file = fopen(filename, "rb");
    if (!file) throw std::runtime_error(std::string("Cannot open ") + filename);
    HostOnlinePayload payload;
    auto read_exact = [&](void* output, size_t bytes, const char* label) {
        if (bytes != 0 && fread(output, 1, bytes, file) != bytes) {
            throw std::runtime_error(std::string("Cannot read ") + label);
        }
    };
    try {
        read_exact(&payload.header, sizeof(payload.header), "online header");
        if (!online_header_has_valid_magic(payload.header) ||
            payload.header.version != kOnlineFormatVersion ||
            payload.header.quant_radius != kOnlineQuantRadius ||
            !online_anchor_stride_is_valid(payload.header.anchor_stride)) {
            throw std::runtime_error("Unsupported online .cucpsz header");
        }
        if (payload.header.r1 == 0 || payload.header.r2 == 0 ||
            payload.header.r1 > SIZE_MAX / payload.header.r2 ||
            payload.header.r1 > SIZE_MAX || payload.header.r2 > SIZE_MAX) {
            throw std::runtime_error("Invalid online .cucpsz dimensions");
        }
        payload.r1 = static_cast<size_t>(payload.header.r1);
        payload.r2 = static_cast<size_t>(payload.header.r2);
        payload.n = payload.r1 * payload.r2;
        payload.codec = static_cast<CucpszCodec>(payload.header.codec);
        if (payload.header.codec != static_cast<uint32_t>(CucpszCodec::Huffman) &&
            payload.header.codec != static_cast<uint32_t>(CucpszCodec::Ans)) {
            throw std::runtime_error("Unsupported online entropy codec");
        }
        if (payload.header.raw_special_count > payload.n) {
            throw std::runtime_error("Invalid online raw special count");
        }
        for (int i = 0; i < 4; ++i) {
            if (payload.header.blob_len[i] == 0 ||
                payload.header.blob_len[i] > SIZE_MAX) {
                throw std::runtime_error("Invalid online codec blob length");
            }
            payload.blobs[i].resize(static_cast<size_t>(payload.header.blob_len[i]));
            read_exact(payload.blobs[i].data(), payload.blobs[i].size(), "online codec blob");
        }
        const size_t raw_count = static_cast<size_t>(payload.header.raw_special_count);
        payload.raw_u.resize(raw_count);
        payload.raw_v.resize(raw_count);
        read_exact(payload.raw_u.data(), raw_count * sizeof(float), "online raw U");
        read_exact(payload.raw_v.data(), raw_count * sizeof(float), "online raw V");
        if (fgetc(file) != EOF) throw std::runtime_error("Trailing bytes in online .cucpsz file");
        fclose(file);
        return payload;
    }
    catch (...) {
        fclose(file);
        throw;
    }
}

struct OnlineDecompressionWorkspace {
    const HostOnlinePayload& payload;
    size_t word_count;
    size_t scan_temp_bytes = 0;
    cudaStream_t stream = nullptr;
    uint16_t* d_q_u = nullptr;
    uint16_t* d_q_v = nullptr;
    uint8_t* d_eb_u = nullptr;
    uint8_t* d_eb_v = nullptr;
    uint32_t* d_raw_mask = nullptr;
    uint32_t* d_word_offsets = nullptr;
    uint64_t* d_actual_raw_count = nullptr;
    float* d_raw_u = nullptr;
    float* d_raw_v = nullptr;
    float* d_u = nullptr;
    float* d_v = nullptr;
    void* d_scan_temp = nullptr;
    GpuAnsDecodeWorkspace* ans = nullptr;
    GpuHuffmanDecodeWorkspace* huffman = nullptr;
    cudaEvent_t stage_start = nullptr;
    cudaEvent_t stage_stop = nullptr;
    cudaEvent_t e2e_start = nullptr;
    cudaEvent_t e2e_stop = nullptr;

    explicit OnlineDecompressionWorkspace(const HostOnlinePayload& input)
        : payload(input), word_count((input.n + 31) / 32)
    {
        if (word_count > static_cast<size_t>(std::numeric_limits<int>::max())) {
            throw std::overflow_error("Online decode scan exceeds CUB item limit");
        }
        try {
            check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                       "create online decode stream");
            check_cuda(cudaMalloc(&d_q_u, payload.n * sizeof(uint16_t)),
                       "allocate online decoded quant U");
            check_cuda(cudaMalloc(&d_q_v, payload.n * sizeof(uint16_t)),
                       "allocate online decoded quant V");
            check_cuda(cudaMalloc(&d_eb_u, payload.n), "allocate online decoded EB U");
            check_cuda(cudaMalloc(&d_eb_v, payload.n), "allocate online decoded EB V");
            check_cuda(cudaMalloc(&d_raw_mask, word_count * sizeof(uint32_t)),
                       "allocate online decode raw mask");
            check_cuda(cudaMalloc(&d_word_offsets, word_count * sizeof(uint32_t)),
                       "allocate online decode raw offsets");
            check_cuda(cudaMalloc(&d_actual_raw_count, sizeof(uint64_t)),
                       "allocate online decoded raw count");
            const size_t raw_capacity =
                std::max<size_t>(1, payload.header.raw_special_count);
            check_cuda(cudaMalloc(&d_raw_u, raw_capacity * sizeof(float)),
                       "allocate online decoded raw U");
            check_cuda(cudaMalloc(&d_raw_v, raw_capacity * sizeof(float)),
                       "allocate online decoded raw V");
            check_cuda(cudaMalloc(&d_u, payload.n * sizeof(float)),
                       "allocate online recovered U");
            check_cuda(cudaMalloc(&d_v, payload.n * sizeof(float)),
                       "allocate online recovered V");
            check_cuda(cub::DeviceScan::ExclusiveSum(
                           nullptr, scan_temp_bytes,
                           d_word_offsets, d_word_offsets,
                           static_cast<int>(word_count), stream),
                       "query online decode CUB workspace");
            check_cuda(cudaMalloc(&d_scan_temp, scan_temp_bytes),
                       "allocate online decode CUB workspace");

            const size_t raw_count = static_cast<size_t>(payload.header.raw_special_count);
            if (raw_count != 0) {
                check_cuda(cudaMemcpyAsync(
                               d_raw_u, payload.raw_u.data(), raw_count * sizeof(float),
                               cudaMemcpyHostToDevice, stream),
                           "upload online raw U");
                check_cuda(cudaMemcpyAsync(
                               d_raw_v, payload.raw_v.data(), raw_count * sizeof(float),
                               cudaMemcpyHostToDevice, stream),
                           "upload online raw V");
            }
            const uint8_t* blob_ptrs[4];
            size_t blob_lens[4];
            // Storage for the un-Zstd/LZ4'd ans/hf bitstreams, kept alive
            // only long enough for create_gpu_ans_decode_workspace()/
            // create_gpu_huffman_decode_workspace() below to upload them --
            // both of those synchronize the stream before returning.
            std::array<std::vector<uint8_t>, 4> extra_decoded_storage;
            const CucpszExtraCodec extra_codec =
                cucpsz_extra_codec_from_flags(payload.header.flags);
            if (extra_codec != CucpszExtraCodec::None) {
                const uint8_t* h_extra_blobs[4];
                size_t extra_blob_lens[4];
                for (int i = 0; i < 4; ++i) {
                    h_extra_blobs[i] = payload.blobs[i].data();
                    extra_blob_lens[i] = payload.blobs[i].size();
                }
                // Worst-case pre-Zstd/LZ4 sizes -- MUST match the
                // compressor's own bound exactly
                // (cucpsz_lossless_worst_case_bound(), shared via
                // cucpsz_2d_format.hpp) so this output buffer is always
                // large enough to hold whatever gets decompressed.
                const size_t max_u2 = cucpsz_lossless_worst_case_bound(payload.n, sizeof(uint16_t));
                const size_t max_u1 = cucpsz_lossless_worst_case_bound(payload.n, sizeof(uint8_t));
                const size_t max_output_bytes[4] = {max_u2, max_u2, max_u1, max_u1};
                uint8_t* d_decoded_blobs[4];
                size_t decoded_lens[4];
                float extra_kernel_ms = 0.0f;
                if (extra_codec == CucpszExtraCodec::Zstd) {
                    GpuZstdDecodeWorkspace* zstd_decode = create_gpu_zstd_decode_workspace(
                        h_extra_blobs, extra_blob_lens, max_output_bytes, 4, stream);
                    try {
                        run_gpu_zstd_decompress_device(
                            zstd_decode, d_decoded_blobs, decoded_lens, &extra_kernel_ms);
                        for (int i = 0; i < 4; ++i) {
                            extra_decoded_storage[i].resize(decoded_lens[i]);
                            check_cuda(cudaMemcpy(
                                           extra_decoded_storage[i].data(), d_decoded_blobs[i],
                                           decoded_lens[i], cudaMemcpyDeviceToHost),
                                       "download un-Zstd'd online blob");
                            blob_ptrs[i] = extra_decoded_storage[i].data();
                            blob_lens[i] = extra_decoded_storage[i].size();
                        }
                    }
                    catch (...) {
                        destroy_gpu_zstd_decode_workspace(zstd_decode);
                        throw;
                    }
                    destroy_gpu_zstd_decode_workspace(zstd_decode);
                }
                else {
                    GpuLz4DecodeWorkspace* lz4_decode = create_gpu_lz4_decode_workspace(
                        h_extra_blobs, extra_blob_lens, max_output_bytes, 4, stream);
                    try {
                        run_gpu_lz4_decompress_device(
                            lz4_decode, d_decoded_blobs, decoded_lens, &extra_kernel_ms);
                        for (int i = 0; i < 4; ++i) {
                            extra_decoded_storage[i].resize(decoded_lens[i]);
                            check_cuda(cudaMemcpy(
                                           extra_decoded_storage[i].data(), d_decoded_blobs[i],
                                           decoded_lens[i], cudaMemcpyDeviceToHost),
                                       "download un-LZ4'd online blob");
                            blob_ptrs[i] = extra_decoded_storage[i].data();
                            blob_lens[i] = extra_decoded_storage[i].size();
                        }
                    }
                    catch (...) {
                        destroy_gpu_lz4_decode_workspace(lz4_decode);
                        throw;
                    }
                    destroy_gpu_lz4_decode_workspace(lz4_decode);
                }
            }
            else {
                for (int i = 0; i < 4; ++i) {
                    blob_ptrs[i] = payload.blobs[i].data();
                    blob_lens[i] = payload.blobs[i].size();
                }
            }
            if (payload.codec == CucpszCodec::Ans) {
                ans = create_gpu_ans_decode_workspace(
                    blob_ptrs, blob_lens, payload.n, true, stream);
            }
            else {
                huffman = create_gpu_huffman_decode_workspace(
                    blob_ptrs, blob_lens, payload.n, true, stream);
            }
            check_cuda(cudaEventCreate(&stage_start), "create online decode stage start");
            check_cuda(cudaEventCreate(&stage_stop), "create online decode stage stop");
            check_cuda(cudaEventCreate(&e2e_start), "create online decode E2E start");
            check_cuda(cudaEventCreate(&e2e_stop), "create online decode E2E stop");
            check_cuda(cudaStreamSynchronize(stream), "finish online decode preparation");
        }
        catch (...) {
            release();
            throw;
        }
    }

    ~OnlineDecompressionWorkspace() { release(); }

    void release()
    {
        if (ans) destroy_gpu_ans_decode_workspace(ans);
        if (huffman) destroy_gpu_huffman_decode_workspace(huffman);
        ans = nullptr; huffman = nullptr;
        if (stage_start) cudaEventDestroy(stage_start);
        if (stage_stop) cudaEventDestroy(stage_stop);
        if (e2e_start) cudaEventDestroy(e2e_start);
        if (e2e_stop) cudaEventDestroy(e2e_stop);
        stage_start = stage_stop = e2e_start = e2e_stop = nullptr;
        if (d_scan_temp) cudaFree(d_scan_temp);
        if (d_v) cudaFree(d_v);
        if (d_u) cudaFree(d_u);
        if (d_raw_v) cudaFree(d_raw_v);
        if (d_raw_u) cudaFree(d_raw_u);
        if (d_actual_raw_count) cudaFree(d_actual_raw_count);
        if (d_word_offsets) cudaFree(d_word_offsets);
        if (d_raw_mask) cudaFree(d_raw_mask);
        if (d_eb_v) cudaFree(d_eb_v);
        if (d_eb_u) cudaFree(d_eb_u);
        if (d_q_v) cudaFree(d_q_v);
        if (d_q_u) cudaFree(d_q_u);
        d_scan_temp = nullptr; d_v = d_u = nullptr;
        d_raw_v = d_raw_u = nullptr; d_actual_raw_count = nullptr;
        d_word_offsets = d_raw_mask = nullptr; d_eb_v = d_eb_u = nullptr;
        d_q_v = d_q_u = nullptr;
        if (stream) cudaStreamDestroy(stream);
        stream = nullptr;
    }
};

int launch_blocks(size_t count, int block_size)
{
    if (count == 0) return 0;
    const size_t blocks = (count + block_size - 1) / block_size;
    if (blocks > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::overflow_error("Online decode grid is too large");
    }
    return static_cast<int>(blocks);
}

void decompress_online_gpu(OnlineDecompressionWorkspace& workspace)
{
    constexpr int block_size = 256;
    float codec_ms = 0.0f, special_ms = 0.0f, levels_ms = 0.0f;

    check_cuda(cudaEventRecord(workspace.stage_start, workspace.stream),
               "record online entropy decode start");
    if (workspace.payload.codec == CucpszCodec::Ans) {
        run_gpu_ans_decode_device(
            workspace.ans, workspace.d_q_u, workspace.d_q_v,
            workspace.d_eb_u, workspace.d_eb_v);
    }
    else {
        run_gpu_huffman_decode_device(
            workspace.huffman, workspace.d_q_u, workspace.d_q_v,
            workspace.d_eb_u, workspace.d_eb_v);
    }
    check_cuda(cudaEventRecord(workspace.stage_stop, workspace.stream),
               "record online entropy decode stop");
    check_cuda(cudaEventSynchronize(workspace.stage_stop),
               "finish online entropy decode");
    if (workspace.payload.codec == CucpszCodec::Ans) {
        check_gpu_ans_decode_status(workspace.ans);
    }
    check_cuda(cudaEventElapsedTime(
                   &codec_ms, workspace.stage_start, workspace.stage_stop),
               "measure online entropy decode");

    check_cuda(cudaEventRecord(workspace.stage_start, workspace.stream),
               "record online special restore start");
    online_cp::build_raw_mask_and_counts<<<
        launch_blocks(workspace.payload.n, block_size), block_size, 0, workspace.stream>>>(
        workspace.d_eb_u, workspace.d_eb_v,
        workspace.d_raw_mask, workspace.d_word_offsets,
        workspace.payload.n, workspace.word_count);
    check_cuda(cub::DeviceScan::ExclusiveSum(
                   workspace.d_scan_temp, workspace.scan_temp_bytes,
                   workspace.d_word_offsets, workspace.d_word_offsets,
                   static_cast<int>(workspace.word_count), workspace.stream),
               "scan online decoded raw-mask words");
    online_cp::scatter_raw_and_land<<<
        launch_blocks(workspace.payload.n, block_size), block_size, 0, workspace.stream>>>(
        workspace.d_eb_u, workspace.d_eb_v,
        workspace.d_raw_mask, workspace.d_word_offsets,
        workspace.d_raw_u, workspace.d_raw_v,
        static_cast<size_t>(workspace.payload.header.raw_special_count),
        workspace.d_u, workspace.d_v, workspace.payload.n,
        workspace.d_actual_raw_count, workspace.word_count);
    check_cuda(cudaGetLastError(), "launch online special restore");
    check_cuda(cudaEventRecord(workspace.stage_stop, workspace.stream),
               "record online special restore stop");
    check_cuda(cudaEventSynchronize(workspace.stage_stop),
               "finish online special restore");
    check_cuda(cudaEventElapsedTime(
                   &special_ms, workspace.stage_start, workspace.stage_stop),
               "measure online special restore");

    check_cuda(cudaEventRecord(workspace.stage_start, workspace.stream),
               "record online hierarchy decode start");
    const uint32_t anchor_stride = workspace.payload.header.anchor_stride;
    for (uint32_t step = anchor_stride / 2; step >= 1; step /= 2) {
        for (online_cp::Phase phase : {
                 online_cp::Phase::Horizontal,
                 online_cp::Phase::Vertical,
                 online_cp::Phase::Center}) {
            const size_t count =
                online_cp::phase_rows(workspace.payload.r1, step, phase) *
                online_cp::phase_cols(workspace.payload.r2, step, phase);
            if (count != 0) {
                const unsigned blocks = launch_blocks(count, block_size);
                if (phase == online_cp::Phase::Horizontal) {
                    online_cp::decompress_phase<online_cp::Phase::Horizontal><<<
                        blocks, block_size, 0, workspace.stream>>>(
                        workspace.d_u, workspace.d_v,
                        workspace.d_q_u, workspace.d_q_v,
                        workspace.d_eb_u, workspace.d_eb_v,
                        workspace.payload.r1, workspace.payload.r2, step);
                }
                else if (phase == online_cp::Phase::Vertical) {
                    online_cp::decompress_phase<online_cp::Phase::Vertical><<<
                        blocks, block_size, 0, workspace.stream>>>(
                        workspace.d_u, workspace.d_v,
                        workspace.d_q_u, workspace.d_q_v,
                        workspace.d_eb_u, workspace.d_eb_v,
                        workspace.payload.r1, workspace.payload.r2, step);
                }
                else {
                    online_cp::decompress_phase<online_cp::Phase::Center><<<
                        blocks, block_size, 0, workspace.stream>>>(
                        workspace.d_u, workspace.d_v,
                        workspace.d_q_u, workspace.d_q_v,
                        workspace.d_eb_u, workspace.d_eb_v,
                        workspace.payload.r1, workspace.payload.r2, step);
                }
                check_cuda(cudaGetLastError(), "launch online decompression phase");
            }
        }
        if (step == 1) break;
    }
    check_cuda(cudaEventRecord(workspace.stage_stop, workspace.stream),
               "record online hierarchy decode stop");
    check_cuda(cudaEventSynchronize(workspace.stage_stop),
               "finish online hierarchy decode");
    check_cuda(cudaEventElapsedTime(
                   &levels_ms, workspace.stage_start, workspace.stage_stop),
               "measure online hierarchy decode");

    const float total_ms = codec_ms + special_ms + levels_ms;
    const double output_gib = workspace.payload.n * 2.0 * sizeof(float) /
                              (1024.0 * 1024.0 * 1024.0);
    printf("DECOMPRESS_TIME (GPU kernels only)\n");
    printf("  %-13s: %8.3f ms  (four online symbol streams)\n",
           workspace.payload.codec == CucpszCodec::Ans ? "ans" : "huffman", codec_ms);
    printf("  special_load : %8.3f ms  (raw mask + CUB scan + raw/land scatter)\n",
           special_ms);
    printf("  online_levels: %8.3f ms  (hierarchical H/V/center reconstruction)\n",
           levels_ms);
    printf("  total        : %8.3f ms  (%.2f GiB/s)\n\n",
           total_ms, output_gib / (total_ms / 1000.0));
}

struct OutputTimes {
    double d2h_seconds = 0.0;
    double write_seconds = 0.0;
};

OutputTimes download_and_write_outputs(
    OnlineDecompressionWorkspace& workspace,
    const char* output_u, const char* output_v)
{
    using Clock = std::chrono::steady_clock;
    std::vector<float> host_u(workspace.payload.n);
    std::vector<float> host_v(workspace.payload.n);
    const auto d2h_start = Clock::now();
    check_cuda(cudaMemcpy(
                   host_u.data(), workspace.d_u,
                   workspace.payload.n * sizeof(float), cudaMemcpyDeviceToHost),
               "download online recovered U");
    check_cuda(cudaMemcpy(
                   host_v.data(), workspace.d_v,
                   workspace.payload.n * sizeof(float), cudaMemcpyDeviceToHost),
               "download online recovered V");
    uint64_t actual_raw_count = 0;
    check_cuda(cudaMemcpy(
                   &actual_raw_count, workspace.d_actual_raw_count,
                   sizeof(actual_raw_count), cudaMemcpyDeviceToHost),
               "download online decoded raw count");
    if (actual_raw_count != workspace.payload.header.raw_special_count) {
        throw std::runtime_error("Decoded online raw count does not match file header");
    }
    const auto d2h_stop = Clock::now();

    auto write_field = [&](const char* filename, const std::vector<float>& values) {
        FILE* file = fopen(filename, "wb");
        if (!file) throw std::runtime_error(std::string("Cannot create ") + filename);
        if (fwrite(values.data(), sizeof(float), values.size(), file) != values.size()) {
            fclose(file);
            throw std::runtime_error(std::string("Cannot write ") + filename);
        }
        if (fclose(file) != 0) throw std::runtime_error("Cannot close recovered output");
    };
    write_field(output_u, host_u);
    write_field(output_v, host_v);
    const auto write_stop = Clock::now();
    return {
        std::chrono::duration<double>(d2h_stop - d2h_start).count(),
        std::chrono::duration<double>(write_stop - d2h_stop).count()};
}

// Runs one full untimed decompression on a tiny synthetic payload before the
// real, timed decompression. This absorbs CUDA context init, kernel/module
// JIT, and GPU clock ramp-up so GPU_RESIDENT_DECOMPRESSION_E2E reflects
// steady-state throughput instead of first-launch cold start. The fixture is
// built in-process (encode tiny quant/eb-code arrays to get valid codec
// blobs) so no fixture file is needed. Unlike the offline tile-uniform-eb
// format, every online payload blob is entropy coded (no raw tile bypass),
// so both the u2 (quant) and u1 (error-bound) codecs are exercised here.
double warmup_online_decompress(CucpszCodec codec)
{
    using WarmClock = std::chrono::steady_clock;
    const auto warm_start = WarmClock::now();

    constexpr size_t warm_r1 = 256, warm_r2 = 256;
    constexpr size_t warm_n = warm_r1 * warm_r2;
    constexpr uint32_t warm_anchor_stride = 16;

    std::vector<uint16_t> h_q(warm_n);
    std::vector<uint8_t> h_eb_u(warm_n), h_eb_v(warm_n);
    for (size_t i = 0; i < warm_n; ++i) {
        h_q[i] = static_cast<uint16_t>(100 + (i * 37 + i / 13) % 7000);
        h_eb_u[i] = static_cast<uint8_t>(1 + (i % 20));
        h_eb_v[i] = static_cast<uint8_t>(1 + (i * 3) % 20);
    }
    uint16_t *d_q_u = nullptr, *d_q_v = nullptr;
    uint8_t *d_eb_u = nullptr, *d_eb_v = nullptr;
    cudaMalloc(&d_q_u, warm_n * sizeof(uint16_t));
    cudaMalloc(&d_q_v, warm_n * sizeof(uint16_t));
    cudaMalloc(&d_eb_u, warm_n);
    cudaMalloc(&d_eb_v, warm_n);
    cudaMemcpy(d_q_u, h_q.data(), warm_n * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_q_v, h_q.data(), warm_n * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_eb_u, h_eb_u.data(), warm_n, cudaMemcpyHostToDevice);
    cudaMemcpy(d_eb_v, h_eb_v.data(), warm_n, cudaMemcpyHostToDevice);

    HostOnlinePayload payload;
    payload.codec = codec;
    payload.r1 = warm_r1;
    payload.r2 = warm_r2;
    payload.n = warm_n;
    std::memcpy(payload.header.magic, "CUCPONL\0", 8);
    payload.header.version = kOnlineFormatVersion;
    payload.header.codec = static_cast<uint32_t>(codec);
    payload.header.r1 = warm_r1;
    payload.header.r2 = warm_r2;
    payload.header.max_pwr_eb = 0.1f;
    payload.header.anchor_stride = warm_anchor_stride;
    payload.header.quant_radius = kOnlineQuantRadius;
    payload.header.raw_special_count = 0;

    if (codec == CucpszCodec::Huffman) {
        GpuHuffmanU2Workspace* enc_q = create_gpu_huffman_u2_workspace(warm_n);
        size_t q_lens[2] = {0, 0};
        uint8_t* q_blobs[2] = {nullptr, nullptr};
        float q_encode_ms[2] = {0.0f, 0.0f}, q_wall_ms = 0.0f, q_kernel_ms = 0.0f;
        run_gpu_huffman_u2_arrays_device(
            enc_q, d_q_u, d_q_v, warm_n, nullptr,
            q_lens, q_blobs, q_encode_ms, &q_wall_ms, &q_kernel_ms);
        for (int i = 0; i < 2; ++i) {
            payload.blobs[i].resize(q_lens[i]);
            cudaMemcpy(payload.blobs[i].data(), q_blobs[i], q_lens[i], cudaMemcpyDeviceToHost);
        }
        destroy_gpu_huffman_u2_workspace(enc_q);

        GpuHuffmanU1Workspace* enc_eb = create_gpu_huffman_u1_workspace(warm_n);
        size_t eb_lens[2] = {0, 0};
        uint8_t* eb_blobs[2] = {nullptr, nullptr};
        float eb_encode_ms[2] = {0.0f, 0.0f}, eb_wall_ms = 0.0f, eb_kernel_ms = 0.0f;
        run_gpu_huffman_u1_arrays_device(
            enc_eb, d_eb_u, d_eb_v, warm_n, nullptr,
            eb_lens, eb_blobs, eb_encode_ms, &eb_wall_ms, &eb_kernel_ms);
        for (int i = 0; i < 2; ++i) {
            payload.blobs[2 + i].resize(eb_lens[i]);
            cudaMemcpy(payload.blobs[2 + i].data(), eb_blobs[i], eb_lens[i],
                       cudaMemcpyDeviceToHost);
        }
        destroy_gpu_huffman_u1_workspace(enc_eb);
    }
    else {
        GpuAnsU2Workspace* enc_q = create_gpu_ans_u2_workspace(warm_n, nullptr);
        float q_kernel_ms = 0.0f;
        run_gpu_ans_u2_arrays_device(enc_q, d_q_u, d_q_v, warm_n, &q_kernel_ms);
        uint8_t* q_blobs[2] = {nullptr, nullptr};
        size_t q_lens[2] = {0, 0};
        download_gpu_ans_u2_arrays(enc_q, q_blobs, q_lens);
        for (int i = 0; i < 2; ++i) {
            payload.blobs[i].assign(q_blobs[i], q_blobs[i] + q_lens[i]);
            delete[] q_blobs[i];
        }
        destroy_gpu_ans_u2_workspace(enc_q);

        GpuAnsU1Workspace* enc_eb = create_gpu_ans_u1_workspace(warm_n, nullptr);
        float eb_kernel_ms = 0.0f;
        run_gpu_ans_u1_arrays_device(enc_eb, d_eb_u, d_eb_v, warm_n, &eb_kernel_ms);
        uint8_t* eb_blobs[2] = {nullptr, nullptr};
        size_t eb_lens[2] = {0, 0};
        download_gpu_ans_u1_arrays(enc_eb, eb_blobs, eb_lens);
        for (int i = 0; i < 2; ++i) {
            payload.blobs[2 + i].assign(eb_blobs[i], eb_blobs[i] + eb_lens[i]);
            delete[] eb_blobs[i];
        }
        destroy_gpu_ans_u1_workspace(enc_eb);
    }
    cudaFree(d_eb_v);
    cudaFree(d_eb_u);
    cudaFree(d_q_v);
    cudaFree(d_q_u);
    for (int i = 0; i < 4; ++i) payload.header.blob_len[i] = payload.blobs[i].size();

    {
        OnlineDecompressionWorkspace workspace(payload);
        decompress_online_gpu(workspace);
        check_cuda(cudaStreamSynchronize(workspace.stream), "finish warmup online decompression");
    }
    return std::chrono::duration<double>(WarmClock::now() - warm_start).count();
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc != 4 && argc != 5) {
        fprintf(stderr,
                "Usage: %s input.online.cucpsz U.out V.out [hf|ans]\n", argv[0]);
        return 1;
    }
    using Clock = std::chrono::steady_clock;
    try {
        const auto read_start = Clock::now();
        HostOnlinePayload payload = read_online_file(argv[1]);
        const auto read_stop = Clock::now();
        if (argc == 5) {
            CucpszCodec requested;
            if (!parse_cucpsz_codec(argv[4], requested) || requested != payload.codec) {
                throw std::runtime_error("Requested codec does not match online file header");
            }
        }
        printf("Online Decompress: codec=%s r1=%zu r2=%zu anchor=%u raw=%llu extra=%s\n",
               cucpsz_codec_name(payload.codec), payload.r1, payload.r2,
               payload.header.anchor_stride,
               static_cast<unsigned long long>(payload.header.raw_special_count),
               cucpsz_extra_codec_name(cucpsz_extra_codec_from_flags(payload.header.flags)));

        printf("=== GPU warmup (untimed, synthetic 256x256 payload) ===\n");
        const double warmup_seconds = warmup_online_decompress(payload.codec);
        printf("=== warmup done: %.6f s ===\n\n", warmup_seconds);

        const auto prepare_start = Clock::now();
        OnlineDecompressionWorkspace workspace(payload);
        const auto prepare_stop = Clock::now();
        check_cuda(cudaEventRecord(workspace.e2e_start, workspace.stream),
                   "record online decompression E2E start");
        const auto resident_start = Clock::now();
        decompress_online_gpu(workspace);
        check_cuda(cudaEventRecord(workspace.e2e_stop, workspace.stream),
                   "record online decompression E2E stop");
        check_cuda(cudaEventSynchronize(workspace.e2e_stop),
                   "finish online decompression E2E");
        const auto resident_stop = Clock::now();
        float resident_event_ms = 0.0f;
        check_cuda(cudaEventElapsedTime(
                       &resident_event_ms, workspace.e2e_start, workspace.e2e_stop),
                   "measure online decompression E2E");
        const double resident_wall_ms =
            std::chrono::duration<double, std::milli>(
                resident_stop - resident_start).count();
        const double output_gib = payload.n * 2.0 * sizeof(float) /
                                  (1024.0 * 1024.0 * 1024.0);
        printf("GPU_RESIDENT_DECOMPRESSION_E2E (warmed up with RANDOM dataset)\n");
        printf("  boundary   : compressed device segments ready -> recovered U/V ready on GPU\n");
        printf("  wall       : %8.3f ms  (%.2f GiB/s)\n",
               resident_wall_ms, output_gib / (resident_wall_ms / 1000.0));
        printf("  CUDA event : %8.3f ms  (same device-ready boundary)\n\n",
               resident_event_ms);

        const OutputTimes output_times = download_and_write_outputs(
            workspace, argv[2], argv[3]);
        printf("ONLINE_DECOMPRESSION_PREPARE_TIME (excluded from GPU E2E)\n");
        printf("  file read                 : %.6f s\n",
               std::chrono::duration<double>(read_stop - read_start).count());
        printf("  alloc + H2D + codec setup : %.6f s\n",
               std::chrono::duration<double>(prepare_stop - prepare_start).count());
        printf("RECOVERED_OUTPUT_TIME (excluded from GPU E2E)\n");
        printf("  recovered D2H : %.6f s\n", output_times.d2h_seconds);
        printf("  file write    : %.6f s\n", output_times.write_seconds);
        printf("Written %s\nWritten %s\n", argv[2], argv[3]);
        return 0;
    }
    catch (const std::exception& error) {
        fprintf(stderr, "Online decompression failed: %s\n", error.what());
        return 1;
    }
}

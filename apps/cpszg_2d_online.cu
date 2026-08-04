#include "cucpsz_online_2d_format.hpp"
#include "gpu_ans_bridge.hpp"
#include "gpu_huffman_bridge.hpp"
#include "gpu_lz4_bridge.hpp"
#include "gpu_zstd_bridge.hpp"
#include "online_cp_kernels.cuh"

#include <cub/cub.cuh>
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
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

template <typename T>
T* read_binary(const char* filename, size_t expected_count)
{
    FILE* file = fopen(filename, "rb");
    if (!file) throw std::runtime_error(std::string("Cannot open ") + filename);
    if (fseek(file, 0, SEEK_END) != 0) {
        fclose(file);
        throw std::runtime_error("Cannot seek input file");
    }
    const long bytes = ftell(file);
    rewind(file);
    if (bytes < 0 || static_cast<size_t>(bytes) != expected_count * sizeof(T)) {
        fclose(file);
        throw std::runtime_error(std::string("Input size mismatch for ") + filename);
    }
    T* data = static_cast<T*>(malloc(expected_count * sizeof(T)));
    if (!data) {
        fclose(file);
        throw std::bad_alloc();
    }
    if (fread(data, sizeof(T), expected_count, file) != expected_count) {
        free(data);
        fclose(file);
        throw std::runtime_error(std::string("Cannot read ") + filename);
    }
    fclose(file);
    return data;
}

struct OnlineCompressionWorkspace {
    size_t r1;
    size_t r2;
    size_t n;
    size_t word_count;
    size_t scan_temp_bytes = 0;
    CucpszCodec codec;
    uint32_t anchor_stride;
    cudaStream_t stream = nullptr;

    float* d_u = nullptr;
    float* d_v = nullptr;
    uint16_t* d_q_u = nullptr;
    uint16_t* d_q_v = nullptr;
    uint8_t* d_eb_u = nullptr;
    uint8_t* d_eb_v = nullptr;
    uint32_t* d_raw_mask = nullptr;
    uint32_t* d_word_offsets = nullptr;
    uint64_t* d_raw_count = nullptr;
    float* d_raw_u = nullptr;
    float* d_raw_v = nullptr;
    void* d_scan_temp = nullptr;

    GpuAnsU2Workspace* ans_u2 = nullptr;
    GpuAnsU1Workspace* ans_u1 = nullptr;
    GpuHuffmanU2Workspace* hf_u2 = nullptr;
    GpuHuffmanU1Workspace* hf_u1 = nullptr;

    CucpszExtraCodec extra_codec = CucpszExtraCodec::None;
    GpuZstdEncodeWorkspace* zstd = nullptr;
    GpuLz4EncodeWorkspace* lz4 = nullptr;

    // Distinct pairs per pre-codec stage so both can be recorded back-to-back
    // without an intermediate cudaEventSynchronize; elapsed times are read
    // once, after the codec stage has already forced the stream to drain.
    cudaEvent_t stage_start = nullptr;
    cudaEvent_t stage_stop = nullptr;
    cudaEvent_t stage2_start = nullptr;
    cudaEvent_t stage2_stop = nullptr;
    cudaEvent_t e2e_start = nullptr;
    cudaEvent_t e2e_stop = nullptr;

    OnlineCompressionWorkspace(
        size_t rows, size_t cols, CucpszCodec selected_codec,
        uint32_t selected_anchor_stride,
        CucpszExtraCodec selected_extra_codec = CucpszExtraCodec::None)
        : r1(rows), r2(cols), n(rows * cols),
          word_count((n + 31) / 32), codec(selected_codec),
          anchor_stride(selected_anchor_stride), extra_codec(selected_extra_codec)
    {
        if (rows == 0 || cols == 0 || rows > SIZE_MAX / cols ||
            !online_anchor_stride_is_valid(anchor_stride)) {
            throw std::invalid_argument("Invalid online compression dimensions or anchor stride");
        }
        if (word_count > static_cast<size_t>(std::numeric_limits<int>::max())) {
            throw std::overflow_error("Online raw-mask scan exceeds CUB item limit");
        }
        try {
            check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                       "create online compression stream");
            check_cuda(cudaMalloc(&d_u, n * sizeof(float)), "allocate online U");
            check_cuda(cudaMalloc(&d_v, n * sizeof(float)), "allocate online V");
            check_cuda(cudaMalloc(&d_q_u, n * sizeof(uint16_t)), "allocate online quant U");
            check_cuda(cudaMalloc(&d_q_v, n * sizeof(uint16_t)), "allocate online quant V");
            check_cuda(cudaMalloc(&d_eb_u, n), "allocate online EB U");
            check_cuda(cudaMalloc(&d_eb_v, n), "allocate online EB V");
            check_cuda(cudaMalloc(&d_raw_mask, word_count * sizeof(uint32_t)),
                       "allocate online raw mask");
            check_cuda(cudaMalloc(&d_word_offsets, word_count * sizeof(uint32_t)),
                       "allocate online raw offsets");
            check_cuda(cudaMalloc(&d_raw_count, sizeof(uint64_t)),
                       "allocate online raw count");
            check_cuda(cudaMalloc(&d_raw_u, n * sizeof(float)), "allocate online raw U");
            check_cuda(cudaMalloc(&d_raw_v, n * sizeof(float)), "allocate online raw V");
            check_cuda(cub::DeviceScan::ExclusiveSum(
                           nullptr, scan_temp_bytes,
                           d_word_offsets, d_word_offsets,
                           static_cast<int>(word_count), stream),
                       "query online CUB scan workspace");
            check_cuda(cudaMalloc(&d_scan_temp, scan_temp_bytes),
                       "allocate online CUB scan workspace");
            check_cuda(cudaEventCreate(&stage_start), "create online stage start event");
            check_cuda(cudaEventCreate(&stage_stop), "create online stage stop event");
            check_cuda(cudaEventCreate(&stage2_start), "create online stage2 start event");
            check_cuda(cudaEventCreate(&stage2_stop), "create online stage2 stop event");
            check_cuda(cudaEventCreate(&e2e_start), "create online E2E start event");
            check_cuda(cudaEventCreate(&e2e_stop), "create online E2E stop event");
            const bool needs_packing = extra_codec != CucpszExtraCodec::None;
            if (codec == CucpszCodec::Ans) {
                ans_u2 = create_gpu_ans_u2_workspace(n, stream, needs_packing);
                ans_u1 = create_gpu_ans_u1_workspace(n, stream);
            }
            else {
                hf_u2 = create_gpu_huffman_u2_workspace(n);
                hf_u1 = create_gpu_huffman_u1_workspace(n);
            }
            if (needs_packing) {
                const size_t max_u2 = cucpsz_lossless_worst_case_bound(n, sizeof(uint16_t));
                const size_t max_u1 = cucpsz_lossless_worst_case_bound(n, sizeof(uint8_t));
                const size_t max_input_bytes[4] = {max_u2, max_u2, max_u1, max_u1};
                if (extra_codec == CucpszExtraCodec::Zstd) {
                    zstd = create_gpu_zstd_encode_workspace(max_input_bytes, 4, stream);
                }
                else {
                    lz4 = create_gpu_lz4_encode_workspace(max_input_bytes, 4, stream);
                }
            }
        }
        catch (...) {
            release();
            throw;
        }
    }

    ~OnlineCompressionWorkspace() { release(); }
    OnlineCompressionWorkspace(const OnlineCompressionWorkspace&) = delete;
    OnlineCompressionWorkspace& operator=(const OnlineCompressionWorkspace&) = delete;

    void release()
    {
        // Must be destroyed before `stream` below (nvcomp::ZstdManager/
        // LZ4Manager, like ANSManager, must not outlive the CUDA stream
        // they were bound to).
        if (zstd) destroy_gpu_zstd_encode_workspace(zstd);
        zstd = nullptr;
        if (lz4) destroy_gpu_lz4_encode_workspace(lz4);
        lz4 = nullptr;
        if (ans_u1) destroy_gpu_ans_u1_workspace(ans_u1);
        if (ans_u2) destroy_gpu_ans_u2_workspace(ans_u2);
        if (hf_u1) destroy_gpu_huffman_u1_workspace(hf_u1);
        if (hf_u2) destroy_gpu_huffman_u2_workspace(hf_u2);
        ans_u1 = nullptr; ans_u2 = nullptr; hf_u1 = nullptr; hf_u2 = nullptr;
        if (stage_start) cudaEventDestroy(stage_start);
        if (stage_stop) cudaEventDestroy(stage_stop);
        if (stage2_start) cudaEventDestroy(stage2_start);
        if (stage2_stop) cudaEventDestroy(stage2_stop);
        if (e2e_start) cudaEventDestroy(e2e_start);
        if (e2e_stop) cudaEventDestroy(e2e_stop);
        stage_start = stage_stop = e2e_start = e2e_stop = nullptr;
        stage2_start = stage2_stop = nullptr;
        if (d_scan_temp) cudaFree(d_scan_temp);
        if (d_raw_v) cudaFree(d_raw_v);
        if (d_raw_u) cudaFree(d_raw_u);
        if (d_raw_count) cudaFree(d_raw_count);
        if (d_word_offsets) cudaFree(d_word_offsets);
        if (d_raw_mask) cudaFree(d_raw_mask);
        if (d_eb_v) cudaFree(d_eb_v);
        if (d_eb_u) cudaFree(d_eb_u);
        if (d_q_v) cudaFree(d_q_v);
        if (d_q_u) cudaFree(d_q_u);
        if (d_v) cudaFree(d_v);
        if (d_u) cudaFree(d_u);
        d_scan_temp = nullptr; d_raw_v = d_raw_u = nullptr;
        d_raw_count = nullptr; d_word_offsets = d_raw_mask = nullptr;
        d_eb_v = d_eb_u = nullptr; d_q_v = d_q_u = nullptr;
        d_v = d_u = nullptr;
        if (stream) cudaStreamDestroy(stream);
        stream = nullptr;
    }
};

struct OnlineCompressedResult {
    size_t hf_lens[4] = {0, 0, 0, 0};
    uint8_t* hf_device_blobs[4] = {nullptr, nullptr, nullptr, nullptr};
    float max_pwr_eb = 0.0f;
};

int launch_blocks(size_t count, int block_size)
{
    if (count == 0) return 0;
    const size_t blocks = (count + block_size - 1) / block_size;
    if (blocks > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::overflow_error("Online kernel grid is too large");
    }
    return static_cast<int>(blocks);
}

void compress_online_gpu(
    OnlineCompressionWorkspace& workspace,
    OnlineCompressedResult& result, float max_pwr_eb)
{
    constexpr int block_size = 256;
    float online_levels_ms = 0.0f;
    float special_pack_ms = 0.0f;
    float codec_kernel_ms = 0.0f;
    float codec_wall_ms = 0.0f;

    check_cuda(cudaEventRecord(workspace.stage_start, workspace.stream),
               "record online levels start");
    const size_t anchor_rows =
        (workspace.r1 + workspace.anchor_stride - 1) / workspace.anchor_stride;
    const size_t anchor_cols =
        (workspace.r2 + workspace.anchor_stride - 1) / workspace.anchor_stride;
    const size_t anchor_count = anchor_rows * anchor_cols;
    online_cp::mark_anchor_points<<<
        launch_blocks(anchor_count, block_size), block_size, 0, workspace.stream>>>(
        workspace.d_u, workspace.d_v,
        workspace.d_q_u, workspace.d_q_v,
        workspace.d_eb_u, workspace.d_eb_v,
        workspace.r1, workspace.r2, workspace.anchor_stride);
    check_cuda(cudaGetLastError(), "launch online anchor kernel");

    for (uint32_t step = workspace.anchor_stride / 2; step >= 1; step /= 2) {
        for (online_cp::Phase phase : {
                 online_cp::Phase::Horizontal,
                 online_cp::Phase::Vertical,
                 online_cp::Phase::Center}) {
            const size_t count =
                online_cp::phase_rows(workspace.r1, step, phase) *
                online_cp::phase_cols(workspace.r2, step, phase);
            if (count != 0) {
                const unsigned blocks = launch_blocks(count, block_size);
                if (phase == online_cp::Phase::Horizontal) {
                    online_cp::compress_phase<online_cp::Phase::Horizontal><<<
                        blocks, block_size, 0, workspace.stream>>>(
                        workspace.d_u, workspace.d_v,
                        workspace.d_q_u, workspace.d_q_v,
                        workspace.d_eb_u, workspace.d_eb_v,
                        workspace.r1, workspace.r2, step, max_pwr_eb);
                }
                else if (phase == online_cp::Phase::Vertical) {
                    online_cp::compress_phase<online_cp::Phase::Vertical><<<
                        blocks, block_size, 0, workspace.stream>>>(
                        workspace.d_u, workspace.d_v,
                        workspace.d_q_u, workspace.d_q_v,
                        workspace.d_eb_u, workspace.d_eb_v,
                        workspace.r1, workspace.r2, step, max_pwr_eb);
                }
                else {
                    online_cp::compress_phase<online_cp::Phase::Center><<<
                        blocks, block_size, 0, workspace.stream>>>(
                        workspace.d_u, workspace.d_v,
                        workspace.d_q_u, workspace.d_q_v,
                        workspace.d_eb_u, workspace.d_eb_v,
                        workspace.r1, workspace.r2, step, max_pwr_eb);
                }
                check_cuda(cudaGetLastError(), "launch online compression phase");
            }
        }
        if (step == 1) break;
    }
    check_cuda(cudaEventRecord(workspace.stage_stop, workspace.stream),
               "record online levels stop");

    check_cuda(cudaEventRecord(workspace.stage2_start, workspace.stream),
               "record online special pack start");
    online_cp::build_raw_mask_and_counts<<<
        launch_blocks(workspace.n, block_size), block_size, 0, workspace.stream>>>(
        workspace.d_eb_u, workspace.d_eb_v,
        workspace.d_raw_mask, workspace.d_word_offsets,
        workspace.n, workspace.word_count);
    check_cuda(cudaGetLastError(), "launch online raw-mask kernel");
    check_cuda(cub::DeviceScan::ExclusiveSum(
                   workspace.d_scan_temp, workspace.scan_temp_bytes,
                   workspace.d_word_offsets, workspace.d_word_offsets,
                   static_cast<int>(workspace.word_count), workspace.stream),
               "scan online raw-mask words");
    online_cp::pack_raw_values<<<
        launch_blocks(workspace.n, block_size), block_size, 0, workspace.stream>>>(
        workspace.d_u, workspace.d_v,
        workspace.d_raw_mask, workspace.d_word_offsets,
        workspace.d_raw_u, workspace.d_raw_v, workspace.n,
        workspace.d_raw_count, workspace.word_count);
    check_cuda(cudaGetLastError(), "launch online raw-value pack");
    check_cuda(cudaEventRecord(workspace.stage2_stop, workspace.stream),
               "record online special pack stop");
    // online_levels/special_pack elapsed times are read after the codec
    // stage below, which already forces the stream to drain (Huffman's
    // encode_timed and ANS's compress() both block internally) — so no
    // extra cudaEventSynchronize is needed here just for timing.

    const auto codec_start = std::chrono::steady_clock::now();
    if (workspace.codec == CucpszCodec::Ans) {
        float quant_ms = 0.0f, eb_ms = 0.0f;
        run_gpu_ans_u2_arrays_device(
            workspace.ans_u2, workspace.d_q_u, workspace.d_q_v,
            workspace.n, &quant_ms);
        run_gpu_ans_u1_arrays_device(
            workspace.ans_u1, workspace.d_eb_u, workspace.d_eb_v,
            workspace.n, &eb_ms);
        codec_kernel_ms = quant_ms + eb_ms;
    }
    else {
        check_cuda(cudaStreamSynchronize(workspace.stream),
                   "make online symbols visible to Huffman streams");
        float quant_encode[2] = {0.0f, 0.0f};
        float eb_encode[2] = {0.0f, 0.0f};
        float quant_wall = 0.0f, eb_wall = 0.0f;
        float quant_kernel = 0.0f, eb_kernel = 0.0f;
        run_gpu_huffman_u2_arrays_device(
            workspace.hf_u2, workspace.d_q_u, workspace.d_q_v,
            workspace.n, workspace.stream,
            result.hf_lens, result.hf_device_blobs,
            quant_encode, &quant_wall, &quant_kernel);
        run_gpu_huffman_u1_arrays_device(
            workspace.hf_u1, workspace.d_eb_u, workspace.d_eb_v,
            workspace.n, workspace.stream,
            result.hf_lens + 2, result.hf_device_blobs + 2,
            eb_encode, &eb_wall, &eb_kernel);
        codec_kernel_ms = quant_kernel + eb_kernel;
    }
    codec_wall_ms = std::chrono::duration<float, std::milli>(
        std::chrono::steady_clock::now() - codec_start).count();
    result.max_pwr_eb = max_pwr_eb;

    // Optional second-stage nvCOMP Zstd/LZ4 pass over the four already
    // entropy-coded blobs. Runs on the same "4 device blobs" shape for both
    // codecs and either extra compressor, overwriting result.hf_device_blobs/
    // hf_lens with the compressed output so download_and_write() has one
    // uniform representation to read from once this stage is enabled,
    // regardless of the underlying entropy codec.
    float extra_kernel_ms = 0.0f;
    const auto extra_start = std::chrono::steady_clock::now();
    if (workspace.extra_codec != CucpszExtraCodec::None) {
        const uint8_t* codec_blobs[4];
        size_t codec_blob_lens[4];
        if (workspace.codec == CucpszCodec::Ans) {
            uint8_t* u2_blobs[2];
            size_t u2_lens[2];
            pack_gpu_ans_u2_device_blobs(workspace.ans_u2, u2_blobs, u2_lens);
            uint8_t* u1_blobs[2];
            size_t u1_lens[2];
            get_gpu_ans_u1_device_blobs(workspace.ans_u1, u1_blobs, u1_lens);
            codec_blobs[0] = u2_blobs[0]; codec_blobs[1] = u2_blobs[1];
            codec_blobs[2] = u1_blobs[0]; codec_blobs[3] = u1_blobs[1];
            codec_blob_lens[0] = u2_lens[0]; codec_blob_lens[1] = u2_lens[1];
            codec_blob_lens[2] = u1_lens[0]; codec_blob_lens[3] = u1_lens[1];
        }
        else {
            for (int i = 0; i < 4; ++i) {
                codec_blobs[i] = result.hf_device_blobs[i];
                codec_blob_lens[i] = result.hf_lens[i];
            }
        }
        if (workspace.extra_codec == CucpszExtraCodec::Zstd) {
            run_gpu_zstd_compress_device(
                workspace.zstd, codec_blobs, codec_blob_lens, 4,
                result.hf_device_blobs, result.hf_lens, &extra_kernel_ms);
        }
        else {
            run_gpu_lz4_compress_device(
                workspace.lz4, codec_blobs, codec_blob_lens, 4,
                result.hf_device_blobs, result.hf_lens, &extra_kernel_ms);
        }
    }
    const float extra_wall_ms = std::chrono::duration<float, std::milli>(
        std::chrono::steady_clock::now() - extra_start).count();

    // The codec call above blocks internally (ANS's compress() and Huffman's
    // encode_timed both self-sync), so the whole stream — including the two
    // pre-codec stages recorded earlier — is guaranteed complete here.
    check_cuda(cudaEventElapsedTime(
                   &online_levels_ms, workspace.stage_start, workspace.stage_stop),
               "measure online levels");
    check_cuda(cudaEventElapsedTime(
                   &special_pack_ms, workspace.stage2_start, workspace.stage2_stop),
               "measure online special pack");

    const float kernel_total = online_levels_ms + special_pack_ms +
                               codec_kernel_ms + extra_kernel_ms;
    const double input_gib = workspace.n * 2.0 * sizeof(float) /
                             (1024.0 * 1024.0 * 1024.0);
    const char* extra_name = cucpsz_extra_codec_name(workspace.extra_codec);
    printf("COMPRESS_TIME (GPU kernels only)\n");
    printf("  online_levels: %8.3f ms  (anchors + hierarchical H/V/center phases)\n",
           online_levels_ms);
    printf("  special_pack : %8.3f ms  (raw mask + CUB scan + ordered U/V pack)\n",
           special_pack_ms);
    printf("  %-13s: %8.3f ms  (four online symbol streams)\n",
           workspace.codec == CucpszCodec::Ans ? "ans" : "huffman",
           codec_kernel_ms);
    if (workspace.extra_codec != CucpszExtraCodec::None) {
        printf("  %-13s: %8.3f ms  (nvCOMP %s over the four codec blobs)\n",
               extra_name, extra_kernel_ms, extra_name);
    }
    printf("  total        : %8.3f ms  (%.2f GiB/s)\n",
           kernel_total, input_gib / (kernel_total / 1000.0));
    printf("  %s-E2E      : %8.3f ms  (codec call wall; kernels already in total)\n",
           workspace.codec == CucpszCodec::Ans ? "ans" : "huffman",
           codec_wall_ms);
    if (workspace.extra_codec != CucpszExtraCodec::None) {
        const std::string extra_e2e_label = std::string(extra_name) + "-E2E";
        printf("  %-13s: %8.3f ms  (%s call wall; kernel already in total)\n",
               extra_e2e_label.c_str(), extra_wall_ms, extra_name);
    }
    printf("\n");
}

struct WriteTimes {
    double download_seconds = 0.0;
    double write_seconds = 0.0;
    size_t file_bytes = 0;
    uint64_t raw_count = 0;
};

WriteTimes download_and_write(
    const char* filename, OnlineCompressionWorkspace& workspace,
    const OnlineCompressedResult& result)
{
    using Clock = std::chrono::steady_clock;
    const auto download_start = Clock::now();
    uint8_t* blobs[4] = {nullptr, nullptr, nullptr, nullptr};
    size_t blob_lens[4] = {0, 0, 0, 0};
    uint64_t raw_count = 0;
    check_cuda(cudaMemcpy(
                   &raw_count, workspace.d_raw_count, sizeof(raw_count),
                   cudaMemcpyDeviceToHost),
               "download online raw count");
    if (raw_count > workspace.n) {
        throw std::runtime_error("Invalid online raw count");
    }
    const bool extra_codec_enabled = workspace.extra_codec != CucpszExtraCodec::None;
    if (!extra_codec_enabled && workspace.codec == CucpszCodec::Ans) {
        download_gpu_ans_u2_arrays(workspace.ans_u2, blobs, blob_lens);
        download_gpu_ans_u1_arrays(workspace.ans_u1, blobs + 2, blob_lens + 2);
    }
    else {
        // Huffman output, or any Zstd/LZ4-wrapped codec output, already
        // lives in result.hf_device_blobs/hf_lens -- compress_online_gpu()
        // overwrites these with the compressed blobs when an extra codec is
        // enabled, regardless of the underlying entropy codec.
        for (int i = 0; i < 4; ++i) {
            blob_lens[i] = result.hf_lens[i];
            blobs[i] = new uint8_t[blob_lens[i] ? blob_lens[i] : 1];
            if (blob_lens[i] != 0) {
                check_cuda(cudaMemcpy(
                               blobs[i], result.hf_device_blobs[i], blob_lens[i],
                               cudaMemcpyDeviceToHost),
                           "download online codec blob");
            }
        }
    }
    float* raw_u = new float[raw_count ? raw_count : 1];
    float* raw_v = new float[raw_count ? raw_count : 1];
    if (raw_count != 0) {
        check_cuda(cudaMemcpy(
                       raw_u, workspace.d_raw_u, raw_count * sizeof(float),
                       cudaMemcpyDeviceToHost),
                   "download online raw U");
        check_cuda(cudaMemcpy(
                       raw_v, workspace.d_raw_v, raw_count * sizeof(float),
                       cudaMemcpyDeviceToHost),
                   "download online raw V");
    }
    const auto download_stop = Clock::now();

    CucpszOnlineHeader header{};
    std::memcpy(header.magic, "CUCPONL\0", 8);
    header.version = kOnlineFormatVersion;
    header.codec = static_cast<uint32_t>(workspace.codec);
    header.r1 = workspace.r1;
    header.r2 = workspace.r2;
    header.max_pwr_eb = result.max_pwr_eb;
    header.anchor_stride = workspace.anchor_stride;
    header.quant_radius = kOnlineQuantRadius;
    header.flags = cucpsz_flags_with_extra_codec(0u, workspace.extra_codec);
    header.raw_special_count = raw_count;
    for (int i = 0; i < 4; ++i) header.blob_len[i] = blob_lens[i];

    FILE* file = fopen(filename, "wb");
    if (!file) throw std::runtime_error(std::string("Cannot create ") + filename);
    auto write_exact = [&](const void* data, size_t bytes, const char* label) {
        if (bytes != 0 && fwrite(data, 1, bytes, file) != bytes) {
            fclose(file);
            throw std::runtime_error(std::string("Cannot write ") + label);
        }
    };
    write_exact(&header, sizeof(header), "online header");
    for (int i = 0; i < 4; ++i) write_exact(blobs[i], blob_lens[i], "online codec blob");
    write_exact(raw_u, raw_count * sizeof(float), "online raw U");
    write_exact(raw_v, raw_count * sizeof(float), "online raw V");
    if (fclose(file) != 0) throw std::runtime_error("Cannot close online output");
    const auto write_stop = Clock::now();

    WriteTimes times;
    times.download_seconds =
        std::chrono::duration<double>(download_stop - download_start).count();
    times.write_seconds =
        std::chrono::duration<double>(write_stop - download_stop).count();
    times.raw_count = raw_count;
    times.file_bytes = sizeof(header) + raw_count * 2 * sizeof(float);
    for (size_t len : blob_lens) times.file_bytes += len;

    for (auto*& blob : blobs) delete[] blob;
    delete[] raw_u;
    delete[] raw_v;
    return times;
}

// Runs one full untimed compression on a tiny synthetic field before the
// real, timed compression. This absorbs CUDA context init, kernel/module
// JIT, and GPU clock ramp-up so GPU_RESIDENT_E2E reflects steady-state
// throughput instead of first-launch cold start.
double warmup_online_compress(CucpszCodec codec, CucpszExtraCodec extra_codec)
{
    using WarmClock = std::chrono::steady_clock;
    const auto warm_start = WarmClock::now();
    constexpr size_t warm_r1 = 256, warm_r2 = 256;
    constexpr size_t warm_n = warm_r1 * warm_r2;
    constexpr uint32_t warm_anchor_stride = 16;
    std::vector<float> h_u(warm_n), h_v(warm_n);
    for (size_t i = 0; i < warm_n; ++i) {
        h_u[i] = 1.0f + 0.5f * sinf(static_cast<float>(i) * 0.037f);
        h_v[i] = 1.0f + 0.5f * cosf(static_cast<float>(i) * 0.053f);
    }
    {
        OnlineCompressionWorkspace workspace(
            warm_r1, warm_r2, codec, warm_anchor_stride, extra_codec);
        check_cuda(cudaMemcpyAsync(
                       workspace.d_u, h_u.data(), warm_n * sizeof(float),
                       cudaMemcpyHostToDevice, workspace.stream),
                   "warmup upload online U");
        check_cuda(cudaMemcpyAsync(
                       workspace.d_v, h_v.data(), warm_n * sizeof(float),
                       cudaMemcpyHostToDevice, workspace.stream),
                   "warmup upload online V");
        check_cuda(cudaStreamSynchronize(workspace.stream),
                   "warmup finish online input preparation");
        OnlineCompressedResult result;
        compress_online_gpu(workspace, result, 0.1f);
        check_cuda(cudaStreamSynchronize(workspace.stream),
                   "warmup finish online compression");
    }
    return std::chrono::duration<double>(WarmClock::now() - warm_start).count();
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc < 6 || argc > 9) {
        fprintf(stderr,
                "Usage: %s U.bin V.bin r1 r2 max_relative_eb [hf|ans] "
                "[anchor_stride] [zstd|lz4]\n",
                argv[0]);
        return 1;
    }
    // "zstd"/"lz4" is a trailing keyword: strip it off the end (if present)
    // before parsing the fixed-position codec/anchor_stride arguments, so it
    // works whether or not anchor_stride was also given.
    CucpszExtraCodec extra_codec = CucpszExtraCodec::None;
    if (parse_cucpsz_extra_codec(argv[argc - 1], extra_codec)) --argc;

    if (argc > 8) {
        fprintf(stderr,
                "Usage: %s U.bin V.bin r1 r2 max_relative_eb [hf|ans] "
                "[anchor_stride] [zstd|lz4]\n",
                argv[0]);
        return 1;
    }
    const size_t r1 = strtoull(argv[3], nullptr, 10);
    const size_t r2 = strtoull(argv[4], nullptr, 10);
    const float max_pwr_eb = strtof(argv[5], nullptr);
    CucpszCodec codec = CucpszCodec::Ans;
    if (argc >= 7 && !parse_cucpsz_codec(argv[6], codec)) {
        fprintf(stderr, "Invalid codec '%s'; expected 'hf' or 'ans'\n", argv[6]);
        return 1;
    }
    const uint32_t anchor_stride = argc == 8
        ? static_cast<uint32_t>(strtoul(argv[7], nullptr, 10)) : 16;
    if (r1 == 0 || r2 == 0 || r1 > SIZE_MAX / r2 ||
        !(max_pwr_eb > 0.0f) || !online_anchor_stride_is_valid(anchor_stride)) {
        fprintf(stderr, "Invalid dimensions, error bound, or anchor stride\n");
        return 1;
    }

    using Clock = std::chrono::steady_clock;
    const size_t n = r1 * r2;
    float* host_u = nullptr;
    float* host_v = nullptr;
    try {
        printf("=== GPU warmup (untimed, synthetic 256x256 field) ===\n");
        const double warmup_seconds = warmup_online_compress(codec, extra_codec);
        printf("=== warmup done: %.6f s ===\n\n", warmup_seconds);

        const auto read_start = Clock::now();
        host_u = read_binary<float>(argv[1], n);
        host_v = read_binary<float>(argv[2], n);
        const auto read_stop = Clock::now();

        const auto prepare_start = Clock::now();
        OnlineCompressionWorkspace workspace(r1, r2, codec, anchor_stride, extra_codec);
        check_cuda(cudaMemcpyAsync(
                       workspace.d_u, host_u, n * sizeof(float),
                       cudaMemcpyHostToDevice, workspace.stream),
                   "upload online U");
        check_cuda(cudaMemcpyAsync(
                       workspace.d_v, host_v, n * sizeof(float),
                       cudaMemcpyHostToDevice, workspace.stream),
                   "upload online V");
        check_cuda(cudaStreamSynchronize(workspace.stream),
                   "finish online input preparation");
        const auto prepare_stop = Clock::now();
        free(host_u); host_u = nullptr;
        free(host_v); host_v = nullptr;

        printf("start Online Compression (codec=%s, anchor=%u, extra=%s)\n",
               cucpsz_codec_name(codec), anchor_stride,
               cucpsz_extra_codec_name(extra_codec));
        OnlineCompressedResult result;
        check_cuda(cudaEventRecord(workspace.e2e_start, workspace.stream),
                   "record online compression E2E start");
        const auto resident_start = Clock::now();
        compress_online_gpu(workspace, result, max_pwr_eb);
        check_cuda(cudaEventRecord(workspace.e2e_stop, workspace.stream),
                   "record online compression E2E stop");
        check_cuda(cudaEventSynchronize(workspace.e2e_stop),
                   "finish online compression E2E");
        const auto resident_stop = Clock::now();
        float resident_event_ms = 0.0f;
        check_cuda(cudaEventElapsedTime(
                       &resident_event_ms, workspace.e2e_start, workspace.e2e_stop),
                   "measure online compression E2E");
        const double resident_wall_ms =
            std::chrono::duration<double, std::milli>(
                resident_stop - resident_start).count();
        const double input_gib = n * 2.0 * sizeof(float) /
                                 (1024.0 * 1024.0 * 1024.0);
        printf("GPU_RESIDENT_E2E (warmed up with RANDOM dataset)\n");
        printf("  boundary   : mutable device U/V ready -> codec blobs and raw pairs ready on GPU\n");
        printf("  wall       : %8.3f ms  (%.2f GiB/s)\n",
               resident_wall_ms, input_gib / (resident_wall_ms / 1000.0));
        printf("  CUDA event : %8.3f ms  (same device-ready boundary)\n\n",
               resident_event_ms);

        const std::string output = std::string(argv[1]) + ".online.cucpsz";
        const WriteTimes write_times = download_and_write(
            output.c_str(), workspace, result);
        const double ratio = n * 2.0 * sizeof(float) / write_times.file_bytes;
        printf("ONLINE_COMPRESSION_RATIO\n");
        printf("  raw special pairs : %llu (%.3f%% of points)\n",
               static_cast<unsigned long long>(write_times.raw_count),
               100.0 * write_times.raw_count / n);
        printf("  compressed bytes  : %zu\n", write_times.file_bytes);
        printf("  overall ratio     : %.6f\n", ratio);
        printf("Written %s\n\n", output.c_str());
        printf("ONLINE_PREPARE_AND_IO_TIME (excluded from GPU_RESIDENT_E2E)\n");
        printf("  file read         : %.6f s\n",
               std::chrono::duration<double>(read_stop - read_start).count());
        printf("  alloc/config/H2D  : %.6f s\n",
               std::chrono::duration<double>(prepare_stop - prepare_start).count());
        printf("  result D2H        : %.6f s\n", write_times.download_seconds);
        printf("  file write        : %.6f s\n", write_times.write_seconds);
        return 0;
    }
    catch (const std::exception& error) {
        free(host_u);
        free(host_v);
        fprintf(stderr, "Online compression failed: %s\n", error.what());
        return 1;
    }
}

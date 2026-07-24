#ifndef ONLINE_CP_CPU_REFERENCE_HPP
#define ONLINE_CP_CPU_REFERENCE_HPP

#include "online_cp_kernels.cuh"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

struct OnlineCpuReferenceResult {
    std::vector<float> reconstructed_u;
    std::vector<float> reconstructed_v;
    std::vector<uint16_t> quant_u;
    std::vector<uint16_t> quant_v;
    std::vector<uint8_t> eb_u;
    std::vector<uint8_t> eb_v;
};

inline void online_cpu_predict(
    const std::vector<float>& u, const std::vector<float>& v,
    size_t row, size_t col, size_t r1, size_t r2,
    uint32_t step, online_cp::Phase phase,
    float& predictor_u, float& predictor_v)
{
    if (phase == online_cp::Phase::Horizontal) {
        const size_t left = row * r2 + col - step;
        if (col + step < r2) {
            const size_t right = row * r2 + col + step;
            predictor_u = 0.5f * (u[left] + u[right]);
            predictor_v = 0.5f * (v[left] + v[right]);
        }
        else {
            predictor_u = u[left];
            predictor_v = v[left];
        }
    }
    else if (phase == online_cp::Phase::Vertical) {
        const size_t top = (row - step) * r2 + col;
        if (row + step < r1) {
            const size_t bottom = (row + step) * r2 + col;
            predictor_u = 0.5f * (u[top] + u[bottom]);
            predictor_v = 0.5f * (v[top] + v[bottom]);
        }
        else {
            predictor_u = u[top];
            predictor_v = v[top];
        }
    }
    else {
        const size_t top = (row - step) * r2 + col;
        const size_t left = row * r2 + col - step;
        const size_t top_left = (row - step) * r2 + col - step;
        predictor_u = u[top] + u[left] - u[top_left];
        predictor_v = v[top] + v[left] - v[top_left];
    }
}

inline OnlineCpuReferenceResult run_online_cpu_reference(
    const std::vector<float>& input_u, const std::vector<float>& input_v,
    size_t r1, size_t r2, double max_pwr_eb, uint32_t anchor_stride)
{
    if (r1 == 0 || r2 == 0 || r1 > SIZE_MAX / r2 ||
        input_u.size() != r1 * r2 || input_v.size() != r1 * r2 ||
        !online_anchor_stride_is_valid(anchor_stride)) {
        throw std::invalid_argument("invalid CPU online reference input");
    }
    OnlineCpuReferenceResult result;
    result.reconstructed_u = input_u;
    result.reconstructed_v = input_v;
    result.quant_u.resize(r1 * r2);
    result.quant_v.resize(r1 * r2);
    result.eb_u.resize(r1 * r2);
    result.eb_v.resize(r1 * r2);

    for (size_t row = 0; row < r1; row += anchor_stride) {
        for (size_t col = 0; col < r2; col += anchor_stride) {
            const size_t index = row * r2 + col;
            online_cp::mark_exact_or_raw(
                result.reconstructed_u[index], result.reconstructed_v[index],
                result.quant_u[index], result.quant_v[index],
                result.eb_u[index], result.eb_v[index]);
        }
    }

    for (uint32_t step = anchor_stride / 2; step >= 1; step /= 2) {
        for (online_cp::Phase phase : {
                 online_cp::Phase::Horizontal,
                 online_cp::Phase::Vertical,
                 online_cp::Phase::Center}) {
            const size_t rows = online_cp::phase_rows(r1, step, phase);
            const size_t cols = online_cp::phase_cols(r2, step, phase);
            const size_t spacing = 2 * static_cast<size_t>(step);
            for (size_t tid = 0; tid < rows * cols; ++tid) {
                const size_t row = (phase == online_cp::Phase::Horizontal ? 0 : step) +
                                   (tid / cols) * spacing;
                const size_t col = (phase == online_cp::Phase::Vertical ? 0 : step) +
                                   (tid % cols) * spacing;
                float predictor_u = 0.0f, predictor_v = 0.0f;
                online_cpu_predict(
                    result.reconstructed_u, result.reconstructed_v,
                    row, col, r1, r2, step, phase, predictor_u, predictor_v);
                online_cp::compress_point(
                    result.reconstructed_u.data(), result.reconstructed_v.data(),
                    result.quant_u.data(), result.quant_v.data(),
                    result.eb_u.data(), result.eb_v.data(),
                    row, col, r1, r2, predictor_u, predictor_v, max_pwr_eb);
            }
        }
        if (step == 1) break;
    }
    return result;
}

inline void decode_online_cpu_reference(
    const OnlineCpuReferenceResult& encoded,
    size_t r1, size_t r2, uint32_t anchor_stride,
    std::vector<float>& output_u, std::vector<float>& output_v)
{
    const size_t n = r1 * r2;
    output_u.assign(n, 0.0f);
    output_v.assign(n, 0.0f);
    for (size_t index = 0; index < n; ++index) {
        if (encoded.eb_u[index] != 0) continue;
        if (encoded.eb_v[index] == kOnlineLandSentinel) continue;
        output_u[index] = encoded.reconstructed_u[index];
        output_v[index] = encoded.reconstructed_v[index];
    }

    for (uint32_t step = anchor_stride / 2; step >= 1; step /= 2) {
        for (online_cp::Phase phase : {
                 online_cp::Phase::Horizontal,
                 online_cp::Phase::Vertical,
                 online_cp::Phase::Center}) {
            const size_t rows = online_cp::phase_rows(r1, step, phase);
            const size_t cols = online_cp::phase_cols(r2, step, phase);
            const size_t spacing = 2 * static_cast<size_t>(step);
            for (size_t tid = 0; tid < rows * cols; ++tid) {
                const size_t row = (phase == online_cp::Phase::Horizontal ? 0 : step) +
                                   (tid / cols) * spacing;
                const size_t col = (phase == online_cp::Phase::Vertical ? 0 : step) +
                                   (tid % cols) * spacing;
                const size_t index = row * r2 + col;
                if (encoded.eb_u[index] == 0) continue;
                float predictor_u = 0.0f, predictor_v = 0.0f;
                online_cpu_predict(
                    output_u, output_v, row, col, r1, r2,
                    step, phase, predictor_u, predictor_v);
                const int signed_u = static_cast<int>(encoded.quant_u[index]) -
                                     static_cast<int>(kOnlineQuantRadius);
                const int signed_v = static_cast<int>(encoded.quant_v[index]) -
                                     static_cast<int>(kOnlineQuantRadius);
                output_u[index] = static_cast<float>(
                    static_cast<double>(predictor_u) +
                    2.0 * signed_u * online_cp::eb_from_id(encoded.eb_u[index]));
                output_v[index] = static_cast<float>(
                    static_cast<double>(predictor_v) +
                    2.0 * signed_v * online_cp::eb_from_id(encoded.eb_v[index]));
            }
        }
        if (step == 1) break;
    }
}

#endif

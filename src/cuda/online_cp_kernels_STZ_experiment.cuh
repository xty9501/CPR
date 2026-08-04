#ifndef ONLINE_CP_KERNELS_STZ_EXPERIMENT_CUH
#define ONLINE_CP_KERNELS_STZ_EXPERIMENT_CUH

#include "cucpsz_online_2d_format.hpp"

#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>

// EXPERIMENT (not the default build): "STZ" variant -- the only change vs.
// online_cp_kernels.cuh is the Center-phase predictor. The mainline uses a
// 3-point parallelogram-completion extrapolation (top + left - top_left),
// mixing 2 values freshly computed by this step's own Horizontal/Vertical
// phases with 1 coarser-level corner. All 4 diagonal corners around a
// Center point (top_left, top_right, bottom_left, bottom_right) are
// actually already available BEFORE this step's H/V phases run (they all
// land on the coarser 2*step grid from the previous hierarchy level), so
// this variant instead predicts Center as the symmetric bilinear average of
// those 4 corners -- a different bias/variance tradeoff (farther, less
// step-local, but not compounding this step's own H/V quantization noise,
// and not dependent on H/V having run first). See CPR_ONLINE_KERNEL_VARIANT
// below -- code compiled against this header prints it once at startup so
// runs are unambiguous about which predictor was used.
#define CPR_ONLINE_KERNEL_VARIANT \
    "STZ (4-diagonal-corner bilinear center predictor)"

// The CP predicates below are a CUDA port of the online method in cpSZ.
// Original algorithm: cpSZ, sz_compress_cp_preserve_2d_online.
namespace online_cp {

constexpr int kQuantCapacity = 2 * static_cast<int>(kOnlineQuantRadius);

enum class Phase : int {
    Horizontal = 0,
    Vertical = 1,
    Center = 2,
};

__host__ __device__ __forceinline__ double min_d(double a, double b)
{
    return a < b ? a : b;
}

__host__ __device__ __forceinline__ double max_d(double a, double b)
{
    return a > b ? a : b;
}

__host__ __device__ __forceinline__ bool ratio_at_least_one(double numerator, double denominator)
{
    if (denominator == 0.0) return true;
    return denominator > 0.0 ? numerator >= denominator : numerator <= denominator;
}

__host__ __device__ __forceinline__ double max_eb_to_keep_sign_online(
    double a, double b, double c = 0.0)
{
    const double denominator = fabs(a) + fabs(b);
    return denominator == 0.0 ? 0.0 : fabs(a + b + c) / denominator;
}

__host__ __device__ __forceinline__ double max_eb_to_keep_position_online(
    double u0v1, double u1v0, double u1v2,
    double u2v1, double u2v0, double u0v2)
{
    return min_d(
        max_eb_to_keep_sign_online(-u2v1, u1v2),
        max_eb_to_keep_sign_online(u2v0, -u0v2));
}

__host__ __device__ __forceinline__ double max_eb_to_keep_type_online(
    double u0, double u1, double u2,
    double v0, double v1, double v2,
    const double c[4])
{
    double eb = min_d(
        1.0,
        max_eb_to_keep_sign_online(
            u2 * v0 - u2 * v1,
            u1 * v2 - u0 * v2,
            u0 * v1 - u1 * v0));

    const double m = c[1] * c[2] - c[0] * c[3];
    const double determinant =
        u0 * v1 - u0 * v2 + u1 * v2 - u1 * v0 + u2 * v0 - u2 * v1;
    const double scaled_c = -m * determinant;
    if (scaled_c <= 0.0) return eb;

    eb = max_eb_to_keep_sign_online(
        -c[0] * u2 - c[1] * u2,
        -c[2] * v2 - c[3] * v2,
        c[0] * u0 + c[1] * u1 + c[2] * v0 + c[3] * v1);

    const double a0 = -c[0] * u2 - c[1] * u2;
    const double b0 = -c[2] * v2 - c[3] * v2;
    double c0 = c[0] * u0 + c[1] * u1 + c[2] * v0 + c[3] * v1;
    const double d0 = -m * (u2 * v0 - u2 * v1);
    const double e0 = -m * (u1 * v2 - u0 * v2);
    double f0 = -m * (u0 * v1 - u1 * v0);
    c0 += a0 + b0;
    f0 += d0 + e0;
    const double delta = c0 * c0 - 4.0 * f0;
    if (delta == 0.0) return 0.0;

    const double linear =
        fabs(2.0 * a0 * c0 - 4.0 * d0) +
        fabs(2.0 * b0 * c0 - 4.0 * e0);
    if (delta > 0.0) {
        eb = linear == 0.0 ? 1.0 : min_d(eb, delta / linear);
    }
    else {
        const double quadratic =
            (fabs(a0) + fabs(b0)) * (fabs(a0) + fabs(b0));
        if (quadratic == 0.0) return 0.0;
        const double discriminant = linear * linear - 4.0 * quadratic * delta;
        if (discriminant < 0.0) return 0.0;
        eb = min_d(
            eb, (-linear + sqrt(discriminant)) / (2.0 * quadratic));
    }
    return eb;
}

__host__ __device__ __forceinline__ double derive_triangle_eb_online(
    double u0, double u1, double u2,
    double v0, double v1, double v2,
    const double c[4])
{
    const double m0 = u2 * v0 - u0 * v2;
    const double m1 = u1 * v2 - u2 * v1;
    const double m2 = u0 * v1 - u1 * v0;
    const double m = m0 + m1 + m2;
    if (m == 0.0) return 0.0;

    const bool f1 = ratio_at_least_one(m, m0);
    const bool f2 = ratio_at_least_one(m, m1);
    const bool f3 = ratio_at_least_one(m, m2);
    if (f1 && f2 && f3) {
        return min_d(
            max_eb_to_keep_position_online(
                u0 * v1, u1 * v0, u1 * v2,
                u2 * v1, u2 * v0, u0 * v2),
            max_eb_to_keep_type_online(u0, u1, u2, v0, v1, v2, c));
    }

    double eb = 0.0;
    if (!f1) {
        eb = max_d(eb, min_d(
            max_eb_to_keep_sign_online(u2 * v0, -u0 * v2),
            max_eb_to_keep_sign_online(
                -u2 * v1, u1 * v2, u0 * v1 - u1 * v0)));
    }
    if (!f2) {
        eb = max_d(eb, min_d(
            max_eb_to_keep_sign_online(-u2 * v1, u1 * v2),
            max_eb_to_keep_sign_online(
                u2 * v0, -u0 * v2, u0 * v1 - u1 * v0)));
    }
    if (!f3) {
        eb = max_d(
            eb,
            max_eb_to_keep_sign_online(
                u2 * v0 - u2 * v1,
                u1 * v2 - u0 * v2));
    }
    return eb;
}

__host__ __device__ __forceinline__ double derive_point_eb_online(
    const float* u, const float* v,
    size_t row, size_t col, size_t r1, size_t r2,
    double max_pwr_eb)
{
    constexpr int dx0[6] = {0, -1, -1, 0, 1, 1};
    constexpr int dy0[6] = {-1, -1, 0, 1, 1, 0};
    constexpr int dx1[6] = {-1, -1, 0, 1, 1, 0};
    constexpr int dy1[6] = {-1, 0, 1, 1, 0, -1};
    constexpr double c[6][4] = {
        {1, -1, -1, 0}, {0, -1, -1, 1}, {-1, 0, 0, 1},
        {-1, 1, 1, 0}, {0, 1, 1, -1}, {1, 0, 0, -1}};

    const size_t current = row * r2 + col;
    double required = max_pwr_eb;
    for (int k = 0; k < 6; ++k) {
        const long long row0 = static_cast<long long>(row) + dy0[k];
        const long long col0 = static_cast<long long>(col) + dx0[k];
        const long long row1 = static_cast<long long>(row) + dy1[k];
        const long long col1 = static_cast<long long>(col) + dx1[k];
        if (row0 < 0 || col0 < 0 || row1 < 0 || col1 < 0 ||
            row0 >= static_cast<long long>(r1) ||
            row1 >= static_cast<long long>(r1) ||
            col0 >= static_cast<long long>(r2) ||
            col1 >= static_cast<long long>(r2)) {
            continue;
        }
        const size_t p0 = static_cast<size_t>(row0) * r2 + static_cast<size_t>(col0);
        const size_t p1 = static_cast<size_t>(row1) * r2 + static_cast<size_t>(col1);
        const double triangle_eb = derive_triangle_eb_online(
            u[p0], u[p1], u[current], v[p0], v[p1], v[current], c[k]);
        required = min_d(required, triangle_eb);
    }
    return required;
}

__host__ __device__ __forceinline__ uint8_t quantize_absolute_eb(
    double requested_eb, double& quantized_eb)
{
    if (!(requested_eb > DBL_EPSILON) || !isfinite(requested_eb)) {
        quantized_eb = 0.0;
        return 0;
    }
    int exponent = 0;
    frexp(requested_eb, &exponent);
    const int floor_log2 = exponent - 1;
    int id = (floor_log2 + 52) / 2;
    if (floor_log2 + 52 < 0) id = 0;
    if (id <= 0) {
        quantized_eb = 0.0;
        return 0;
    }
    if (id >= static_cast<int>(kOnlineLandSentinel)) {
        id = static_cast<int>(kOnlineLandSentinel) - 1;
    }
    quantized_eb = ldexp(DBL_EPSILON, 2 * id);
    while (id > 0 && quantized_eb > requested_eb) {
        --id;
        quantized_eb *= 0.25;
    }
    return static_cast<uint8_t>(id);
}

__host__ __device__ __forceinline__ bool quantize_component(
    float value, float predictor, double eb,
    uint16_t& quant_code, float& reconstructed)
{
    const double difference = static_cast<double>(value) - predictor;
    const double quant_diff = fabs(difference) / eb + 1.0;
    if (!(quant_diff < kQuantCapacity) || !isfinite(quant_diff)) return false;
    int signed_index = static_cast<int>(quant_diff / 2.0);
    if (difference < 0.0) signed_index = -signed_index;
    const int shifted = signed_index + static_cast<int>(kOnlineQuantRadius);
    if (shifted < 0 || shifted >= kQuantCapacity) return false;
    quant_code = static_cast<uint16_t>(shifted);
    reconstructed = static_cast<float>(
        static_cast<double>(predictor) + 2.0 * signed_index * eb);
    return isfinite(reconstructed);
}

struct FloatInterval {
    float value;
    float error;
};

__host__ __device__ __forceinline__ FloatInterval cross_interval(
    float a, float b, float c, float d)
{
    const float p = a * b;
    const float q = c * d;
    const float value = p - q;
    const float scale = fabsf(p) + fabsf(q) + FLT_MIN;
    return {value, 8.0f * FLT_EPSILON * scale};
}

__host__ __device__ __forceinline__ FloatInterval add_interval(
    FloatInterval a, FloatInterval b)
{
    const float value = a.value + b.value;
    const float rounding =
        4.0f * FLT_EPSILON * (fabsf(a.value) + fabsf(b.value) + FLT_MIN);
    return {value, a.error + b.error + rounding};
}

__host__ __device__ __forceinline__ bool intervals_have_opposite_signs(
    FloatInterval a, FloatInterval b)
{
    return (a.value > a.error && b.value < -b.error) ||
           (a.value < -a.error && b.value > b.error);
}

__host__ __device__ __forceinline__ bool definitely_no_cp_float(
    float u0, float u1, float u2, float v0, float v1, float v2)
{
    // The FP32 path only proves absence. Overlapping intervals fall through
    // to the exact FP64 predicate and type classification below.
    const FloatInterval m0 = cross_interval(u2, v0, u0, v2);
    const FloatInterval m1 = cross_interval(u1, v2, u2, v1);
    const FloatInterval m2 = cross_interval(u0, v1, u1, v0);
    return intervals_have_opposite_signs(m0, add_interval(m1, m2)) ||
           intervals_have_opposite_signs(m1, add_interval(m0, m2)) ||
           intervals_have_opposite_signs(m2, add_interval(m0, m1));
}

__host__ __device__ __forceinline__ int triangle_cp_signature(
    double u0, double u1, double u2,
    double v0, double v1, double v2,
    const double c[4])
{
    if ((u0 == 0.0 && v0 == 0.0) ||
        (u1 == 0.0 && v1 == 0.0) ||
        (u2 == 0.0 && v2 == 0.0)) {
        return 0;
    }
    //A40 has only 0.58TFLOPS of FP64, definitely_no_cp_float is a fast filter to avoid FP64 in most cases.
    // If use A100, we can just use analytical expression to derive eb to aviod compare signatures of FP32 intervals
    //Dang Jenson, OregonState needs more A100!
    if (definitely_no_cp_float(
            static_cast<float>(u0), static_cast<float>(u1), static_cast<float>(u2),
            static_cast<float>(v0), static_cast<float>(v1), static_cast<float>(v2))) {
        return 0;
    }
    const double m0 = u2 * v0 - u0 * v2;
    const double m1 = u1 * v2 - u2 * v1;
    const double m2 = u0 * v1 - u1 * v0;
    const double m = m0 + m1 + m2;
    if (m == 0.0) return 0;
    const bool f1 = ratio_at_least_one(m, m0);
    const bool f2 = ratio_at_least_one(m, m1);
    const bool f3 = ratio_at_least_one(m, m2);
    if (!(f1 && f2 && f3)) return 0;

    const double du_dx = c[0] * (u0 - u2) + c[1] * (u1 - u2);
    const double du_dy = c[2] * (u0 - u2) + c[3] * (u1 - u2);
    const double dv_dx = c[0] * (v0 - v2) + c[1] * (v1 - v2);
    const double dv_dy = c[2] * (v0 - v2) + c[3] * (v1 - v2);
    const double trace = du_dx + dv_dy;
    const double determinant = du_dx * dv_dy - du_dy * dv_dx;
    const double discriminant = trace * trace - 4.0 * determinant;
    if (discriminant >= 0.0) {
        if (determinant < 0.0) return 1;  // saddle
        if (trace < 0.0) return 2;        // attracting node
        if (trace > 0.0) return 3;        // repelling node
        return 6;
    }
    if (trace < 0.0) return 4;            // attracting focus
    if (trace > 0.0) return 5;            // repelling focus
    return 6;                             // center
}

// NOTE: an earlier version of this file cached the 6 neighbor (u,v) pairs
// once before compress_point's retry loop instead of re-reading them from
// global memory each iteration. That reduced memory traffic but raised
// compress_phase's register usage from ~70 to 172-173/thread (measured via
// --ptxas-options=-v), capping occupancy at 1 block/SM on an A100 and making
// the divergent, variable-iteration retry loop ~2x SLOWER end-to-end at
// scale (measured on the 10000x10000 dataset) since there were far fewer
// resident warps to hide per-thread stalls. Re-reading from global memory
// (which mostly hits L1/L2 anyway, since neighbor cells are reused across
// threads in the same tile) and keeping registers low is the actual win.
__host__ __device__ __forceinline__ uint32_t capture_incident_cp_signatures(
    const float* __restrict__ u, const float* __restrict__ v,
    size_t row, size_t col, size_t r1, size_t r2)
{
    constexpr int dx0[6] = {0, -1, -1, 0, 1, 1};
    constexpr int dy0[6] = {-1, -1, 0, 1, 1, 0};
    constexpr int dx1[6] = {-1, -1, 0, 1, 1, 0};
    constexpr int dy1[6] = {-1, 0, 1, 1, 0, -1};
    constexpr double c[6][4] = {
        {1, -1, -1, 0}, {0, -1, -1, 1}, {-1, 0, 0, 1},
        {-1, 1, 1, 0}, {0, 1, 1, -1}, {1, 0, 0, -1}};
    const size_t current = row * r2 + col;
    uint32_t packed = 0;
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        const long long row0 = static_cast<long long>(row) + dy0[k];
        const long long col0 = static_cast<long long>(col) + dx0[k];
        const long long row1 = static_cast<long long>(row) + dy1[k];
        const long long col1 = static_cast<long long>(col) + dx1[k];
        if (row0 < 0 || col0 < 0 || row1 < 0 || col1 < 0 ||
            row0 >= static_cast<long long>(r1) ||
            row1 >= static_cast<long long>(r1) ||
            col0 >= static_cast<long long>(r2) ||
            col1 >= static_cast<long long>(r2)) {
            packed |= 7u << (3 * k);
            continue;
        }
        const size_t p0 = static_cast<size_t>(row0) * r2 + static_cast<size_t>(col0);
        const size_t p1 = static_cast<size_t>(row1) * r2 + static_cast<size_t>(col1);
        packed |= static_cast<uint32_t>(triangle_cp_signature(
                      u[p0], u[p1], u[current], v[p0], v[p1], v[current], c[k]))
                  << (3 * k);
    }
    return packed;
}

__host__ __device__ __forceinline__ bool preserves_incident_cp_signatures(
    const float* __restrict__ u, const float* __restrict__ v,
    size_t row, size_t col, size_t r2,
    float candidate_u, float candidate_v,
    uint32_t packed_signatures)
{
    constexpr int dx0[6] = {0, -1, -1, 0, 1, 1};
    constexpr int dy0[6] = {-1, -1, 0, 1, 1, 0};
    constexpr int dx1[6] = {-1, -1, 0, 1, 1, 0};
    constexpr int dy1[6] = {-1, 0, 1, 1, 0, -1};
    constexpr double c[6][4] = {
        {1, -1, -1, 0}, {0, -1, -1, 1}, {-1, 0, 0, 1},
        {-1, 1, 1, 0}, {0, 1, 1, -1}, {1, 0, 0, -1}};
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        const int before = static_cast<int>((packed_signatures >> (3 * k)) & 7u);
        if (before == 7) continue;
        const long long row0 = static_cast<long long>(row) + dy0[k];
        const long long col0 = static_cast<long long>(col) + dx0[k];
        const long long row1 = static_cast<long long>(row) + dy1[k];
        const long long col1 = static_cast<long long>(col) + dx1[k];
        const size_t p0 = static_cast<size_t>(row0) * r2 + static_cast<size_t>(col0);
        const size_t p1 = static_cast<size_t>(row1) * r2 + static_cast<size_t>(col1);
        const int after = triangle_cp_signature(
            u[p0], u[p1], candidate_u, v[p0], v[p1], candidate_v, c[k]);
        if (before != after) return false;
    }
    return true;
}

__host__ __device__ __forceinline__ void mark_exact_or_raw(
    float u, float v, uint16_t& q_u, uint16_t& q_v,
    uint8_t& eb_u, uint8_t& eb_v)
{
    q_u = q_v = static_cast<uint16_t>(kOnlineQuantRadius);
    eb_u = 0;
    eb_v = (u == 0.0f && v == 0.0f) ? kOnlineLandSentinel : 0;
}

__host__ __device__ __forceinline__ void compress_point(
    float* __restrict__ u, float* __restrict__ v,
    uint16_t* __restrict__ q_u, uint16_t* __restrict__ q_v,
    uint8_t* __restrict__ eb_u, uint8_t* __restrict__ eb_v,
    size_t row, size_t col, size_t r1, size_t r2,
    float predictor_u, float predictor_v, double max_pwr_eb)
{
    const size_t index = row * r2 + col;
    const float original_u = u[index];
    const float original_v = v[index];
    if (!isfinite(original_u) || !isfinite(original_v) ||
        (original_u == 0.0f && original_v == 0.0f)) {
        mark_exact_or_raw(
            original_u, original_v, q_u[index], q_v[index], eb_u[index], eb_v[index]);
        return;
    }

    double absolute_u = 0.0, absolute_v = 0.0;
    uint8_t id_u = quantize_absolute_eb(
        fabs(original_u) * max_pwr_eb, absolute_u);
    uint8_t id_v = quantize_absolute_eb(
        fabs(original_v) * max_pwr_eb, absolute_v);
    const uint32_t original_signatures = capture_incident_cp_signatures(
        u, v, row, col, r1, r2);
    while (id_u != 0 && id_v != 0) {
        uint16_t code_u = 0, code_v = 0;
        float reconstructed_u = original_u, reconstructed_v = original_v;
        const bool quantized =
            quantize_component(
                original_u, predictor_u, absolute_u, code_u, reconstructed_u) &&
            quantize_component(
                original_v, predictor_v, absolute_v, code_v, reconstructed_v);
        if (quantized && preserves_incident_cp_signatures(
                             u, v, row, col, r2,
                             reconstructed_u, reconstructed_v,
                             original_signatures)) {
            q_u[index] = code_u;
            q_v[index] = code_v;
            eb_u[index] = id_u;
            eb_v[index] = id_v;
            u[index] = reconstructed_u;
            v[index] = reconstructed_v;
            return;
        }
        --id_u;
        --id_v;
        absolute_u *= 0.25;
        absolute_v *= 0.25;
    }
    mark_exact_or_raw(
        original_u, original_v, q_u[index], q_v[index], eb_u[index], eb_v[index]);
}

__global__ void mark_anchor_points(
    const float* __restrict__ u, const float* __restrict__ v,
    uint16_t* __restrict__ q_u, uint16_t* __restrict__ q_v,
    uint8_t* __restrict__ eb_u, uint8_t* __restrict__ eb_v,
    size_t r1, size_t r2, uint32_t anchor_stride)
{
    const size_t anchor_rows = (r1 + anchor_stride - 1) / anchor_stride;
    const size_t anchor_cols = (r2 + anchor_stride - 1) / anchor_stride;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= anchor_rows * anchor_cols) return;
    const size_t row = (tid / anchor_cols) * anchor_stride;
    const size_t col = (tid % anchor_cols) * anchor_stride;
    const size_t index = row * r2 + col;
    mark_exact_or_raw(u[index], v[index], q_u[index], q_v[index], eb_u[index], eb_v[index]);
}

__host__ __device__ inline size_t phase_rows(size_t r1, uint32_t step, Phase phase)
{
    const size_t start = phase == Phase::Horizontal ? 0 : step;
    const size_t spacing = 2 * static_cast<size_t>(step);
    return r1 <= start ? 0 : 1 + (r1 - 1 - start) / spacing;
}

__host__ __device__ inline size_t phase_cols(size_t r2, uint32_t step, Phase phase)
{
    const size_t start = phase == Phase::Vertical ? 0 : step;
    const size_t spacing = 2 * static_cast<size_t>(step);
    return r2 <= start ? 0 : 1 + (r2 - 1 - start) / spacing;
}

template <Phase phase>
__global__ void compress_phase(
    float* __restrict__ u, float* __restrict__ v,
    uint16_t* __restrict__ q_u, uint16_t* __restrict__ q_v,
    uint8_t* __restrict__ eb_u, uint8_t* __restrict__ eb_v,
    size_t r1, size_t r2, uint32_t step, double max_pwr_eb)
{
    const size_t rows = phase_rows(r1, step, phase);
    const size_t cols = phase_cols(r2, step, phase);
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= rows * cols) return;
    const size_t spacing = 2 * static_cast<size_t>(step);
    const size_t row = (phase == Phase::Horizontal ? 0 : step) +
                       (tid / cols) * spacing;
    const size_t col = (phase == Phase::Vertical ? 0 : step) +
                       (tid % cols) * spacing;

    float predictor_u = 0.0f, predictor_v = 0.0f;
    if constexpr (phase == Phase::Horizontal) {
        const size_t left = row * r2 + col - step;
        const size_t right_col = col + step;
        if (right_col < r2) {
            const size_t right = row * r2 + right_col;
            predictor_u = 0.5f * (u[left] + u[right]);
            predictor_v = 0.5f * (v[left] + v[right]);
        }
        else {
            predictor_u = u[left];
            predictor_v = v[left];
        }
    }
    else if constexpr (phase == Phase::Vertical) {
        const size_t top = (row - step) * r2 + col;
        const size_t bottom_row = row + step;
        if (bottom_row < r1) {
            const size_t bottom = bottom_row * r2 + col;
            predictor_u = 0.5f * (u[top] + u[bottom]);
            predictor_v = 0.5f * (v[top] + v[bottom]);
        }
        else {
            predictor_u = u[top];
            predictor_v = v[top];
        }
    }
    else {
        // STZ: bilinear average of the 4 diagonal corners (all on the
        // coarser 2*step grid, hence already finalized regardless of
        // whether this step's H/V phases have run) instead of the mainline's
        // 3-point (top + left - top_left) parallelogram extrapolation.
        // top_left is always in-bounds for a Center point (row,col >= step);
        // the other 3 corners can fall off the far edge of the grid, so
        // average over whichever are actually available.
        const size_t top_left = (row - step) * r2 + (col - step);
        double sum_u = u[top_left];
        double sum_v = v[top_left];
        int count = 1;
        const bool has_right = (col + step) < r2;
        const bool has_bottom = (row + step) < r1;
        if (has_right) {
            const size_t top_right = (row - step) * r2 + (col + step);
            sum_u += u[top_right];
            sum_v += v[top_right];
            ++count;
        }
        if (has_bottom) {
            const size_t bottom_left = (row + step) * r2 + (col - step);
            sum_u += u[bottom_left];
            sum_v += v[bottom_left];
            ++count;
        }
        if (has_right && has_bottom) {
            const size_t bottom_right = (row + step) * r2 + (col + step);
            sum_u += u[bottom_right];
            sum_v += v[bottom_right];
            ++count;
        }
        predictor_u = static_cast<float>(sum_u / count);
        predictor_v = static_cast<float>(sum_v / count);
    }
    compress_point(
        u, v, q_u, q_v, eb_u, eb_v,
        row, col, r1, r2, predictor_u, predictor_v, max_pwr_eb);
}

// One thread per element (instead of one thread serially scanning 32 lanes):
// each warp of 32 consecutive threads covers exactly one 32-bit mask word,
// so the mask is built with a single __ballot_sync per word.
__global__ void build_raw_mask_and_counts(
    const uint8_t* __restrict__ eb_u, const uint8_t* __restrict__ eb_v,
    uint32_t* __restrict__ raw_mask, uint32_t* __restrict__ word_offsets,
    size_t n, size_t word_count)
{
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const bool is_raw = index < n && eb_u[index] == 0 && eb_v[index] == 0;
    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, is_raw);
    if ((threadIdx.x & 31u) == 0) {
        const size_t word = index >> 5;
        if (word < word_count) {
            raw_mask[word] = mask;
            word_offsets[word] = __popc(mask);
        }
    }
}

__device__ __forceinline__ uint64_t total_raw_count(
    const uint32_t* raw_mask, const uint32_t* word_offsets, size_t word_count)
{
    return word_count == 0 ? 0 :
        static_cast<uint64_t>(word_offsets[word_count - 1]) +
        __popc(raw_mask[word_count - 1]);
}

// Also finalizes raw_count (previously a separate <<<1,1>>> kernel run after
// the CUB scan) on thread 0, folding away that extra launch.
__global__ void pack_raw_values(
    const float* __restrict__ u, const float* __restrict__ v,
    const uint32_t* __restrict__ raw_mask, const uint32_t* __restrict__ word_offsets,
    float* __restrict__ raw_u, float* __restrict__ raw_v, size_t n,
    uint64_t* __restrict__ raw_count, size_t word_count)
{
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index == 0 && raw_count) {
        *raw_count = total_raw_count(raw_mask, word_offsets, word_count);
    }
    if (index >= n) return;
    const size_t word = index >> 5;
    const unsigned lane = static_cast<unsigned>(index & 31u);
    const uint32_t mask = raw_mask[word];
    if (((mask >> lane) & 1u) == 0) return;
    const uint32_t lower = lane == 0 ? 0u : mask & ((1u << lane) - 1u);
    const size_t rank = static_cast<size_t>(word_offsets[word]) + __popc(lower);
    raw_u[rank] = u[index];
    raw_v[rank] = v[index];
}

__host__ __device__ __forceinline__ double eb_from_id(uint8_t id)
{
    return ldexp(DBL_EPSILON, 2 * static_cast<int>(id));
}

// Also finalizes raw_count (previously a separate <<<1,1>>> kernel run after
// the CUB scan) on thread 0, folding away that extra launch.
__global__ void scatter_raw_and_land(
    const uint8_t* __restrict__ eb_u, const uint8_t* __restrict__ eb_v,
    const uint32_t* __restrict__ raw_mask, const uint32_t* __restrict__ word_offsets,
    const float* __restrict__ raw_u, const float* __restrict__ raw_v, size_t raw_capacity,
    float* __restrict__ u, float* __restrict__ v, size_t n,
    uint64_t* __restrict__ raw_count, size_t word_count)
{
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index == 0 && raw_count) {
        *raw_count = total_raw_count(raw_mask, word_offsets, word_count);
    }
    if (index >= n || eb_u[index] != 0) return;
    if (eb_v[index] == kOnlineLandSentinel) {
        u[index] = 0.0f;
        v[index] = 0.0f;
        return;
    }
    const size_t word = index >> 5;
    const unsigned lane = static_cast<unsigned>(index & 31u);
    const uint32_t mask = raw_mask[word];
    const uint32_t lower = lane == 0 ? 0u : mask & ((1u << lane) - 1u);
    const size_t rank = static_cast<size_t>(word_offsets[word]) + __popc(lower);
    if (rank >= raw_capacity) return;
    u[index] = raw_u[rank];
    v[index] = raw_v[rank];
}

template <Phase phase>
__global__ void decompress_phase(
    float* __restrict__ u, float* __restrict__ v,
    const uint16_t* __restrict__ q_u, const uint16_t* __restrict__ q_v,
    const uint8_t* __restrict__ eb_u, const uint8_t* __restrict__ eb_v,
    size_t r1, size_t r2, uint32_t step)
{
    const size_t rows = phase_rows(r1, step, phase);
    const size_t cols = phase_cols(r2, step, phase);
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= rows * cols) return;
    const size_t spacing = 2 * static_cast<size_t>(step);
    const size_t row = (phase == Phase::Horizontal ? 0 : step) +
                       (tid / cols) * spacing;
    const size_t col = (phase == Phase::Vertical ? 0 : step) +
                       (tid % cols) * spacing;
    const size_t index = row * r2 + col;
    if (eb_u[index] == 0) return;

    float predictor_u = 0.0f, predictor_v = 0.0f;
    if constexpr (phase == Phase::Horizontal) {
        const size_t left = row * r2 + col - step;
        const size_t right_col = col + step;
        if (right_col < r2) {
            const size_t right = row * r2 + right_col;
            predictor_u = 0.5f * (u[left] + u[right]);
            predictor_v = 0.5f * (v[left] + v[right]);
        }
        else {
            predictor_u = u[left];
            predictor_v = v[left];
        }
    }
    else if constexpr (phase == Phase::Vertical) {
        const size_t top = (row - step) * r2 + col;
        const size_t bottom_row = row + step;
        if (bottom_row < r1) {
            const size_t bottom = bottom_row * r2 + col;
            predictor_u = 0.5f * (u[top] + u[bottom]);
            predictor_v = 0.5f * (v[top] + v[bottom]);
        }
        else {
            predictor_u = u[top];
            predictor_v = v[top];
        }
    }
    else {
        // STZ: must mirror compress_phase<Center> exactly (see comment
        // there) or reconstruction will diverge from what was encoded.
        const size_t top_left = (row - step) * r2 + (col - step);
        double sum_u = u[top_left];
        double sum_v = v[top_left];
        int count = 1;
        const bool has_right = (col + step) < r2;
        const bool has_bottom = (row + step) < r1;
        if (has_right) {
            const size_t top_right = (row - step) * r2 + (col + step);
            sum_u += u[top_right];
            sum_v += v[top_right];
            ++count;
        }
        if (has_bottom) {
            const size_t bottom_left = (row + step) * r2 + (col - step);
            sum_u += u[bottom_left];
            sum_v += v[bottom_left];
            ++count;
        }
        if (has_right && has_bottom) {
            const size_t bottom_right = (row + step) * r2 + (col + step);
            sum_u += u[bottom_right];
            sum_v += v[bottom_right];
            ++count;
        }
        predictor_u = static_cast<float>(sum_u / count);
        predictor_v = static_cast<float>(sum_v / count);
    }

    const int signed_u = static_cast<int>(q_u[index]) -
                         static_cast<int>(kOnlineQuantRadius);
    const int signed_v = static_cast<int>(q_v[index]) -
                         static_cast<int>(kOnlineQuantRadius);
    u[index] = static_cast<float>(
        static_cast<double>(predictor_u) +
        2.0 * signed_u * eb_from_id(eb_u[index]));
    v[index] = static_cast<float>(
        static_cast<double>(predictor_v) +
        2.0 * signed_v * eb_from_id(eb_v[index]));
}

}  // namespace online_cp

#endif

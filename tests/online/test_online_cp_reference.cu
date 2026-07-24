#include "online_cp_cpu_reference.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

std::vector<float> read_reference_field(const char* filename, size_t n)
{
    FILE* file = std::fopen(filename, "rb");
    if (!file) throw std::runtime_error(std::string("Cannot open ") + filename);
    std::vector<float> values(n);
    if (std::fread(values.data(), sizeof(float), n, file) != n ||
        std::fgetc(file) != EOF) {
        std::fclose(file);
        throw std::runtime_error(std::string("Invalid field size for ") + filename);
    }
    std::fclose(file);
    return values;
}

bool report_first_difference(
    const char* label, const std::vector<float>& expected,
    const std::vector<float>& actual)
{
    if (expected.size() == actual.size() &&
        std::memcmp(expected.data(), actual.data(), expected.size() * sizeof(float)) == 0) {
        return true;
    }
    const size_t n = expected.size() < actual.size() ? expected.size() : actual.size();
    for (size_t i = 0; i < n; ++i) {
        if (std::memcmp(&expected[i], &actual[i], sizeof(float)) != 0) {
            std::fprintf(stderr, "%s differs at %zu: expected=%.9g actual=%.9g\n",
                         label, i, expected[i], actual[i]);
            return false;
        }
    }
    std::fprintf(stderr, "%s size mismatch\n", label);
    return false;
}

int main(int argc, char** argv)
{
    if (argc != 9) {
        std::fprintf(stderr,
                     "Usage: %s U.bin V.bin GPU_U.out GPU_V.out r1 r2 eb anchor_stride\n",
                     argv[0]);
        return 1;
    }
    try {
        const size_t r1 = std::strtoull(argv[5], nullptr, 10);
        const size_t r2 = std::strtoull(argv[6], nullptr, 10);
        const double eb = std::strtod(argv[7], nullptr);
        const uint32_t anchor = static_cast<uint32_t>(std::strtoul(argv[8], nullptr, 10));
        const size_t n = r1 * r2;
        const auto input_u = read_reference_field(argv[1], n);
        const auto input_v = read_reference_field(argv[2], n);
        const auto gpu_u = read_reference_field(argv[3], n);
        const auto gpu_v = read_reference_field(argv[4], n);
        const auto encoded = run_online_cpu_reference(
            input_u, input_v, r1, r2, eb, anchor);
        std::vector<float> decoded_u, decoded_v;
        decode_online_cpu_reference(encoded, r1, r2, anchor, decoded_u, decoded_v);

        const bool cpu_round_trip =
            report_first_difference(
                "CPU reconstructed U vs CPU decoded U", encoded.reconstructed_u, decoded_u) &&
            report_first_difference(
                "CPU reconstructed V vs CPU decoded V", encoded.reconstructed_v, decoded_v);
        const bool gpu_matches =
            report_first_difference("CPU reference U vs GPU decoded U", decoded_u, gpu_u) &&
            report_first_difference("CPU reference V vs GPU decoded V", decoded_v, gpu_v);
        std::printf("CPU hierarchical reference: %s\n",
                    cpu_round_trip && gpu_matches ? "PASS" : "FAIL");
        return cpu_round_trip && gpu_matches ? 0 : 2;
    }
    catch (const std::exception& error) {
        std::fprintf(stderr, "CPU online reference failed: %s\n", error.what());
        return 1;
    }
}

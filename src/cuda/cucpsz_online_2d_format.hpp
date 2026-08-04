#ifndef CUCPSZ_ONLINE_2D_FORMAT_HPP
#define CUCPSZ_ONLINE_2D_FORMAT_HPP

#include "cucpsz_2d_format.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>

constexpr uint32_t kOnlineFormatVersion = 1;
constexpr uint32_t kOnlineQuantRadius = 4096;
constexpr uint8_t kOnlineLandSentinel = 255;

// `flags` (low 2 bits: CucpszExtraCodec, defined in cucpsz_2d_format.hpp)
// was already present and always zero, so using it is fully backward
// compatible: the field itself doesn't change the header's size or layout,
// and CucpszExtraCodec::Zstd's value (1) matches this field's original
// single-bit "zstd enabled" meaning exactly. When the value is non-None,
// blob_len[0..3] hold the extra codec's compressed byte counts instead of
// raw ans/hf output sizes.
struct CucpszOnlineHeader {
    char magic[8];
    uint32_t version;
    uint32_t codec;
    uint64_t r1;
    uint64_t r2;
    float max_pwr_eb;
    uint32_t anchor_stride;
    uint32_t quant_radius;
    uint32_t flags;
    uint64_t raw_special_count;
    uint64_t reserved;
    uint64_t blob_len[4];
};

static_assert(sizeof(CucpszOnlineHeader) == 96,
              "Unexpected online .cucpsz header layout");

inline bool online_header_has_valid_magic(const CucpszOnlineHeader& header)
{
    return std::memcmp(header.magic, "CUCPONL\0", 8) == 0;
}

inline bool online_anchor_stride_is_valid(uint32_t stride)
{
    return stride >= 2 && stride <= 1024 && (stride & (stride - 1)) == 0;
}

#endif

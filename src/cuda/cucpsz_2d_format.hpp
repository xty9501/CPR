#ifndef CUCPSZ_2D_FORMAT_HPP
#define CUCPSZ_2D_FORMAT_HPP

#include <cstddef>
#include <cstdint>
#include <cstring>

enum class CucpszCodec : uint32_t {
    Huffman = 0,
    Ans = 1,
};

// Optional second-stage nvCOMP lossless pass applied on top of the
// entropy-coded (ans/hf) blobs. Stored in the low 2 bits of the offline
// (CucpszHeader) and online (CucpszOnlineHeader) formats' `flags` fields --
// None's value 0 and Zstd's value 1 exactly match this field's original
// single-bit "kCucpszFlagZstd" meaning, so old zstd-tagged files (written
// before Lz4 existed) keep decoding correctly against this wider mask
// without a format version bump.
enum class CucpszExtraCodec : uint32_t {
    None = 0,
    Zstd = 1,
    Lz4 = 2,
};

constexpr uint32_t kCucpszExtraCodecMask = 0x3u;

inline CucpszExtraCodec cucpsz_extra_codec_from_flags(uint32_t flags)
{
    return static_cast<CucpszExtraCodec>(flags & kCucpszExtraCodecMask);
}

inline uint32_t cucpsz_flags_with_extra_codec(uint32_t flags, CucpszExtraCodec codec)
{
    return (flags & ~kCucpszExtraCodecMask) | static_cast<uint32_t>(codec);
}

inline const char* cucpsz_extra_codec_name(CucpszExtraCodec codec)
{
    switch (codec) {
        case CucpszExtraCodec::Zstd: return "zstd";
        case CucpszExtraCodec::Lz4: return "lz4";
        default: return "none";
    }
}

inline bool parse_cucpsz_extra_codec(const char* text, CucpszExtraCodec& codec)
{
    if (std::strcmp(text, "zstd") == 0) { codec = CucpszExtraCodec::Zstd; return true; }
    if (std::strcmp(text, "lz4") == 0) { codec = CucpszExtraCodec::Lz4; return true; }
    return false;
}

// Worst-case size (bytes) a pre-Zstd/LZ4 ANS/Huffman blob of `element_count`
// `element_size`-byte symbols can reach. Unlike ANS (which has a hard
// nvCOMP-computed max_compressed_buffer_size bound), Huffman's output has
// no guaranteed <= input-size bound -- codebook overhead can push small
// inputs past their raw byte count (observed in practice: a 64x64 warmup
// sample's Huffman output exceeded element_count * element_size).
//
// The margin is a FIXED 4 MiB add-on, not a multiplier: codebook overhead
// is bounded by alphabet size (at most a few hundred KB even for a 16-bit
// alphabet), not by n, so it must not scale with n. A multiplicative
// margin (e.g. 2x) was tried first and is wrong at the other end of the
// scale -- it comfortably covers tiny warmup inputs but, applied at
// real-dataset size (n in the hundreds of millions), doubles multi-GB
// buffers and can push total GPU memory past the device's limit.
//
// Compress and decode call sites MUST use this same helper for the same
// blob, since the decode side's output buffer must be large enough to hold
// whatever the compress side actually produced. Shared across the Zstd and
// LZ4 bridges since it's about ans/hf's output size, not either codec.
constexpr std::size_t cucpsz_lossless_worst_case_bound(
    std::size_t element_count, std::size_t element_size)
{
    return element_count * element_size + (4ull << 20);
}

// Binary layout shared by the standalone compressor and decompressor.
//
// NOTE: adding `flags` grows this header beyond the historical 96 bytes.
// Files written before this field existed will fail the size/shape checks
// in read_cucpsz_file() with a clear error rather than being misread.
struct CucpszHeader {
    char magic[8];
    uint64_t r1, r2;
    float max_pwr_eb;
    uint32_t ot_count_U, ot_count_V;
    uint32_t zeroeb_count_U, zeroeb_count_V;
    // This occupies four bytes that were ABI padding in legacy headers.
    // Old files zero-initialized the padding, so they remain Huffman files.
    uint32_t codec;
    uint64_t hf_blob_len[4];
    uint64_t land_bitpack_bytes;
    uint32_t lorenzo_variant;
    uint32_t lorenzo_tile_dim;
    uint32_t flags;
};

static_assert(sizeof(CucpszHeader) == 104, "Unexpected .cucpsz header layout");

inline bool cucpsz_header_has_valid_magic(const CucpszHeader& header)
{
    return std::memcmp(header.magic, "CUCPSZ\0\0", 8) == 0;
}

inline const char* cucpsz_codec_name(CucpszCodec codec)
{
    return codec == CucpszCodec::Ans ? "ans" : "hf";
}

inline bool parse_cucpsz_codec(const char* text, CucpszCodec& codec)
{
    if (std::strcmp(text, "hf") == 0) {
        codec = CucpszCodec::Huffman;
        return true;
    }
    if (std::strcmp(text, "ans") == 0) {
        codec = CucpszCodec::Ans;
        return true;
    }
    return false;
}

inline bool cucpsz_header_has_supported_codec(const CucpszHeader& header)
{
    return header.codec == static_cast<uint32_t>(CucpszCodec::Huffman) ||
           header.codec == static_cast<uint32_t>(CucpszCodec::Ans);
}

inline size_t bitmask_word_bytes(size_t n)
{
    return ((n + 31) / 32) * sizeof(uint32_t);
}

#endif

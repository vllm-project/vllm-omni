// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
//
// Standalone C++17 deterministic striped uncompressed-PNG and fused PNG+Base64
// streaming encoder with optional ARMv8 NEON + hardware CRC-32 acceleration.
//
// Key properties:
//   - Deterministic 3-byte-aligned multi-IDAT stripe layout so raw PNG, fused
//     PNG+Base64, progressive streaming, and pure-Python fallback emit the
//     exact same byte stream for any (width, height, channels).
//   - On AArch64 with CRC32 + NEON:
//       * Hardware IEEE 802.3 CRC-32 (__crc32d / __crc32w / __crc32b)
//       * 4-way unrolled NEON Adler-32 (64 bytes/iter)
//       * NEON 48->64 Base64 LUT encoder (vld3q_u8 + vqtbl4q_u8 + vst4q_u8)
//   - Portable C++17 scalar fallback on non-AArch64 architectures.
//   - Persistent fork-safe worker pool with atomic work stealing and reusable
//     pre-faulted slab pool for progressive streaming (< 1 ms TTFB).
//   - Lock-free hardware acquire/release/CAS u64 atomics for ShmImageRing.

#include <pthread.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32) && defined(__ARM_NEON) && \
    (!defined(__BYTE_ORDER__) || __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
#include <arm_acle.h>
#include <arm_neon.h>
#define VLLM_OMNI_ARM64_SIMD 1
#else
#define VLLM_OMNI_ARM64_SIMD 0
#endif

#if defined(__GNUC__) || defined(__clang__)
#define VLLM_OMNI_API __attribute__((visibility("default")))
#else
#define VLLM_OMNI_API
#endif

namespace vllm_omni::png_b64 {

namespace {

constexpr uint32_t kAdlerBase = 65521U;
// 32 KiB stored block stays hot in L1d while adding only ~0.015% framing.
constexpr size_t kMaxStoredBlock = 32768U;
constexpr size_t kScratchSize = kMaxStoredBlock + 256U;
constexpr size_t kMinMultiStripeBytes = 131072U;
constexpr size_t kTargetStripeBytes = 393216U;
constexpr uint32_t kMaxStripes = 160U;
constexpr uint32_t kMaxThreads = 128U;
constexpr uint32_t kMaxPngDim = 0x7FFFFFFFU;

alignas(64) constexpr uint8_t kBase64Alphabet[64] = {
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P',
    'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', 'a', 'b', 'c', 'd', 'e', 'f',
    'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v',
    'w', 'x', 'y', 'z', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '+', '/'
};

inline void store_be32(uint8_t* dst, uint32_t val) {
    dst[0] = static_cast<uint8_t>(val >> 24);
    dst[1] = static_cast<uint8_t>(val >> 16);
    dst[2] = static_cast<uint8_t>(val >> 8);
    dst[3] = static_cast<uint8_t>(val);
}

inline void store_le16(uint8_t* dst, uint16_t val) {
    dst[0] = static_cast<uint8_t>(val & 0xFFU);
    dst[1] = static_cast<uint8_t>(val >> 8);
}

// -----------------------------------------------------------------------------
// IEEE 802.3 CRC-32 (PNG standard polynomial 0xEDB88320)
// -----------------------------------------------------------------------------
#if VLLM_OMNI_ARM64_SIMD
inline uint32_t crc32_ieee_update(uint32_t crc, const uint8_t* data, size_t len) {
    size_t i = 0;
    while (i + 32 <= len) {
        uint64_t v0, v1, v2, v3;
        std::memcpy(&v0, data + i, 8);
        std::memcpy(&v1, data + i + 8, 8);
        std::memcpy(&v2, data + i + 16, 8);
        std::memcpy(&v3, data + i + 24, 8);
        crc = __crc32d(crc, v0);
        crc = __crc32d(crc, v1);
        crc = __crc32d(crc, v2);
        crc = __crc32d(crc, v3);
        i += 32;
    }
    while (i + 8 <= len) {
        uint64_t v;
        std::memcpy(&v, data + i, 8);
        crc = __crc32d(crc, v);
        i += 8;
    }
    while (i + 4 <= len) {
        uint32_t v;
        std::memcpy(&v, data + i, 4);
        crc = __crc32w(crc, v);
        i += 4;
    }
    while (i < len) {
        crc = __crc32b(crc, data[i++]);
    }
    return crc;
}
#else
inline const uint32_t* crc32_table() {
    static const auto table = []() {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1U) ? (0xEDB88320U ^ (c >> 1)) : (c >> 1);
            }
            t[i] = c;
        }
        return t;
    }();
    return table.data();
}

inline uint32_t crc32_ieee_update(uint32_t crc, const uint8_t* data, size_t len) {
    const uint32_t* tbl = crc32_table();
    for (size_t i = 0; i < len; ++i) {
        crc = tbl[(crc ^ data[i]) & 0xFFU] ^ (crc >> 8);
    }
    return crc;
}
#endif

inline uint32_t crc32_ieee(const uint8_t* data, size_t len) {
    return ~crc32_ieee_update(~0U, data, len);
}

// -----------------------------------------------------------------------------
// Adler-32 (4-way unrolled ARMv8 NEON or portable scalar)
// -----------------------------------------------------------------------------
inline void adler32_update(uint64_t& s1, uint64_t& s2, const uint8_t* data, size_t len) {
    size_t pos = 0;
#if VLLM_OMNI_ARM64_SIMD
    static const uint16_t kWeightsLo[8] = {16, 15, 14, 13, 12, 11, 10, 9};
    static const uint16_t kWeightsHi[8] = {8, 7, 6, 5, 4, 3, 2, 1};
    const uint16x8_t w_lo = vld1q_u16(kWeightsLo);
    const uint16x8_t w_hi = vld1q_u16(kWeightsHi);

    // 4-way unrolled 64-byte loop: max 32 iters = 2048 bytes -> u16 lane max 128*255 = 32640.
    while (pos + 64 <= len) {
        size_t iters = (len - pos) >> 6;
        if (iters > 32) iters = 32;

        uint32x4_t v_s1_0 = vdupq_n_u32(0);
        uint32x4_t v_s1_1 = vdupq_n_u32(0);
        uint32x4_t v_s1_2 = vdupq_n_u32(0);
        uint32x4_t v_s1_3 = vdupq_n_u32(0);
        uint32x4_t v_s1_run = vdupq_n_u32(0);
        uint32x4_t v_s2_64 = vdupq_n_u32(0);

        uint16x8_t col_lo_a = vdupq_n_u16(0);
        uint16x8_t col_hi_a = vdupq_n_u16(0);
        uint16x8_t col_lo_b = vdupq_n_u16(0);
        uint16x8_t col_hi_b = vdupq_n_u16(0);

        for (size_t t = 0; t < iters; ++t) {
            uint8x16_t v0 = vld1q_u8(data + pos);
            uint8x16_t v1 = vld1q_u8(data + pos + 16);
            uint8x16_t v2 = vld1q_u8(data + pos + 32);
            uint8x16_t v3 = vld1q_u8(data + pos + 48);
            pos += 64;

            v_s2_64 = vaddq_u32(v_s2_64, v_s1_run);

            col_lo_a = vaddw_u8(col_lo_a, vget_low_u8(v0));
            col_hi_a = vaddw_high_u8(col_hi_a, v0);
            col_lo_b = vaddw_u8(col_lo_b, vget_low_u8(v1));
            col_hi_b = vaddw_high_u8(col_hi_b, v1);
            col_lo_a = vaddw_u8(col_lo_a, vget_low_u8(v2));
            col_hi_a = vaddw_high_u8(col_hi_a, v2);
            col_lo_b = vaddw_u8(col_lo_b, vget_low_u8(v3));
            col_hi_b = vaddw_high_u8(col_hi_b, v3);

            uint16x8_t p0 = vpaddlq_u8(v0);
            uint16x8_t p1 = vpaddlq_u8(v1);
            uint16x8_t p2 = vpaddlq_u8(v2);
            uint16x8_t p3 = vpaddlq_u8(v3);

            v_s1_0 = vpadalq_u16(v_s1_0, p0);
            v_s1_1 = vpadalq_u16(v_s1_1, p1);
            v_s1_2 = vpadalq_u16(v_s1_2, p2);
            v_s1_3 = vpadalq_u16(v_s1_3, p3);

            uint16x8_t p01 = vaddq_u16(p0, p1);
            uint16x8_t p23 = vaddq_u16(p2, p3);
            v_s1_run = vpadalq_u16(v_s1_run, vaddq_u16(p01, p23));
        }

        uint16x8_t col_lo = vaddq_u16(col_lo_a, col_lo_b);
        uint16x8_t col_hi = vaddq_u16(col_hi_a, col_hi_b);

        uint32x4_t w_acc = vmull_u16(vget_low_u16(col_lo), vget_low_u16(w_lo));
        w_acc = vmlal_high_u16(w_acc, col_lo, w_lo);
        w_acc = vmlal_u16(w_acc, vget_low_u16(col_hi), vget_low_u16(w_hi));
        w_acc = vmlal_high_u16(w_acc, col_hi, w_hi);

        uint64_t sum0 = vaddvq_u32(v_s1_0);
        uint64_t sum1 = vaddvq_u32(v_s1_1);
        uint64_t sum2 = vaddvq_u32(v_s1_2);
        uint64_t sum3 = vaddvq_u32(v_s1_3);
        uint64_t batch_s1 = sum0 + sum1 + sum2 + sum3;
        uint64_t s2_inter = 64ULL * static_cast<uint64_t>(vaddvq_u32(v_s2_64));
        uint64_t s2_intra = 48ULL * sum0 + 32ULL * sum1 + 16ULL * sum2;
        uint64_t s2_within = static_cast<uint64_t>(vaddvq_u32(w_acc));

        s2 = (s2 + 64ULL * iters * s1 + s2_inter + s2_intra + s2_within) % kAdlerBase;
        s1 = (s1 + batch_s1) % kAdlerBase;
    }

    if (pos + 16 <= len) {
        size_t blocks = (len - pos) >> 4;
        uint32x4_t v_s1 = vdupq_n_u32(0);
        uint32x4_t v_s2_prefix = vdupq_n_u32(0);
        uint16x8_t v_col_lo = vdupq_n_u16(0);
        uint16x8_t v_col_hi = vdupq_n_u16(0);

        for (size_t b = 0; b < blocks; ++b) {
            uint8x16_t v = vld1q_u8(data + pos);
            pos += 16;
            v_s2_prefix = vaddq_u32(v_s2_prefix, v_s1);
            v_col_lo = vaddw_u8(v_col_lo, vget_low_u8(v));
            v_col_hi = vaddw_high_u8(v_col_hi, v);
            v_s1 = vpadalq_u16(v_s1, vpaddlq_u8(v));
        }

        uint32x4_t w_acc = vmull_u16(vget_low_u16(v_col_lo), vget_low_u16(w_lo));
        w_acc = vmlal_high_u16(w_acc, v_col_lo, w_lo);
        w_acc = vmlal_u16(w_acc, vget_low_u16(v_col_hi), vget_low_u16(w_hi));
        w_acc = vmlal_high_u16(w_acc, v_col_hi, w_hi);

        uint64_t batch_s1 = vaddvq_u32(v_s1);
        uint64_t batch_s2 = 16ULL * static_cast<uint64_t>(vaddvq_u32(v_s2_prefix)) +
                            static_cast<uint64_t>(vaddvq_u32(w_acc));
        s2 = (s2 + 16ULL * blocks * s1 + batch_s2) % kAdlerBase;
        s1 = (s1 + batch_s1) % kAdlerBase;
    }
#endif

    while (pos < len) {
        size_t chunk = std::min<size_t>(len - pos, 5552U);
        for (size_t i = 0; i < chunk; ++i) {
            s1 += data[pos + i];
            s2 += s1;
        }
        s1 %= kAdlerBase;
        s2 %= kAdlerBase;
        pos += chunk;
    }
}

// -----------------------------------------------------------------------------
// Base64 Encoder (input length MUST be a multiple of 3 bytes)
// -----------------------------------------------------------------------------
inline void base64_encode_mult3(const uint8_t* __restrict src, size_t len, uint8_t* __restrict dst) {
    size_t src_pos = 0;
    size_t dst_pos = 0;
#if VLLM_OMNI_ARM64_SIMD
    const uint8x16x4_t alphabet = vld1q_u8_x4(kBase64Alphabet);
    const uint8x16_t six_bit_mask = vdupq_n_u8(0x3FU);

    while (src_pos + 48 <= len) {
        const uint8x16x3_t triples = vld3q_u8(src + src_pos);
        const uint8x16_t b0 = triples.val[0];
        const uint8x16_t b1 = triples.val[1];
        const uint8x16_t b2 = triples.val[2];

        const uint8x16_t s0 = vshrq_n_u8(b0, 2);
        const uint8x16_t s1 = vandq_u8(vorrq_u8(vshlq_n_u8(b0, 4), vshrq_n_u8(b1, 4)), six_bit_mask);
        const uint8x16_t s2 = vandq_u8(vorrq_u8(vshlq_n_u8(b1, 2), vshrq_n_u8(b2, 6)), six_bit_mask);
        const uint8x16_t s3 = vandq_u8(b2, six_bit_mask);

        uint8x16x4_t encoded;
        encoded.val[0] = vqtbl4q_u8(alphabet, s0);
        encoded.val[1] = vqtbl4q_u8(alphabet, s1);
        encoded.val[2] = vqtbl4q_u8(alphabet, s2);
        encoded.val[3] = vqtbl4q_u8(alphabet, s3);
        vst4q_u8(dst + dst_pos, encoded);

        src_pos += 48;
        dst_pos += 64;
    }
#endif

    while (src_pos + 3 <= len) {
        const uint32_t word = (static_cast<uint32_t>(src[src_pos]) << 16) |
                              (static_cast<uint32_t>(src[src_pos + 1]) << 8) |
                              static_cast<uint32_t>(src[src_pos + 2]);
        dst[dst_pos + 0] = kBase64Alphabet[(word >> 18) & 0x3FU];
        dst[dst_pos + 1] = kBase64Alphabet[(word >> 12) & 0x3FU];
        dst[dst_pos + 2] = kBase64Alphabet[(word >> 6) & 0x3FU];
        dst[dst_pos + 3] = kBase64Alphabet[word & 0x3FU];
        src_pos += 3;
        dst_pos += 4;
    }
}

// -----------------------------------------------------------------------------
// Deterministic 3-Byte-Aligned Multi-IDAT Stripe Plan
// -----------------------------------------------------------------------------
struct StripeSpec {
    uint32_t y0;
    uint32_t y1;
    size_t raw_bytes;
    size_t payload_bytes;
    uint32_t extra_empty_blocks;
    size_t png_offset;
    size_t png_len;
    size_t b64_offset;
    size_t b64_len;
};

struct EncodePlan {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t channels = 0;
    uint8_t color_type = 0;
    size_t row_pixel_bytes = 0;
    size_t row_filtered_bytes = 0;
    size_t total_png_len = 0;
    size_t total_b64_len = 0;
    std::vector<StripeSpec> stripes;
};

uint32_t default_thread_count() {
    if (const char* env = std::getenv("VLLM_OMNI_PNG_THREADS")) {
        int v = std::atoi(env);
        if (v >= 1 && static_cast<uint32_t>(v) <= kMaxThreads) return static_cast<uint32_t>(v);
    }
    unsigned hc = std::thread::hardware_concurrency();
    if (hc == 0) hc = 4;
    // Stay within a single NUMA node on high-core-count ARM servers.
    return std::min<uint32_t>(hc, 40U);
}

inline uint32_t resolve_thread_count(uint32_t requested_threads) {
    if (requested_threads == 0) return default_thread_count();
    return std::clamp(requested_threads, 1U, kMaxThreads);
}

inline bool checked_b64_total(size_t prefix_len, size_t b64_len, size_t suffix_len, size_t& out) {
    if (prefix_len > std::numeric_limits<size_t>::max() - b64_len) return false;
    const size_t pre_b64 = prefix_len + b64_len;
    if (suffix_len > std::numeric_limits<size_t>::max() - pre_b64) return false;
    out = pre_b64 + suffix_len;
    return true;
}

uint32_t resolve_stripe_count(uint32_t width, uint32_t height, uint32_t channels,
                              uint32_t requested_stripes) {
    if (width == 0 || height == 0 || channels == 0) return 0;
    if (requested_stripes > 0) {
        return std::min({height, requested_stripes, kMaxStripes});
    }
    const uint64_t row_filtered =
        1ULL + static_cast<uint64_t>(width) * static_cast<uint64_t>(channels);
    if (static_cast<uint64_t>(height) > std::numeric_limits<uint64_t>::max() / row_filtered) {
        return std::min(height, kMaxStripes);
    }
    const uint64_t total_raw = static_cast<uint64_t>(height) * row_filtered;
    if (total_raw < kMinMultiStripeBytes) {
        return 1U;
    }
    uint64_t target =
        (total_raw > std::numeric_limits<uint64_t>::max() - (kTargetStripeBytes - 1ULL))
            ? static_cast<uint64_t>(kMaxStripes)
            : (total_raw + kTargetStripeBytes - 1ULL) / kTargetStripeBytes;
    target = std::clamp<uint64_t>(target, 1ULL, kMaxStripes);
    return std::min(height, static_cast<uint32_t>(target));
}

bool build_plan(uint32_t width, uint32_t height, uint32_t channels,
                uint32_t num_stripes, EncodePlan& plan) {
    if (width == 0 || height == 0 || width > kMaxPngDim || height > kMaxPngDim) return false;
    uint8_t color_type = 0;
    if (channels == 1) color_type = 0;
    else if (channels == 3) color_type = 2;
    else if (channels == 4) color_type = 6;
    else return false;

    const uint64_t row_pixel_u64 = static_cast<uint64_t>(width) * static_cast<uint64_t>(channels);
    const uint64_t row_filtered_u64 = 1ULL + row_pixel_u64;
    if (row_filtered_u64 > std::numeric_limits<size_t>::max()) return false;

    uint32_t s_count = std::min(height, std::clamp(num_stripes, 1U, kMaxStripes));
    plan.width = width;
    plan.height = height;
    plan.channels = channels;
    plan.color_type = color_type;
    plan.row_pixel_bytes = static_cast<size_t>(row_pixel_u64);
    plan.row_filtered_bytes = static_cast<size_t>(row_filtered_u64);
    plan.stripes.resize(s_count);

    size_t png_cursor = 33U;  // 8B PNG signature + 25B IHDR
    size_t b64_cursor = 44U;  // 33B -> 44 Base64 chars
    for (uint32_t s = 0; s < s_count; ++s) {
        uint32_t y0 = static_cast<uint32_t>((static_cast<uint64_t>(height) * s) / s_count);
        uint32_t y1 = static_cast<uint32_t>((static_cast<uint64_t>(height) * (s + 1)) / s_count);
        uint64_t rows = static_cast<uint64_t>(y1 - y0);
        if (rows == 0 || rows > static_cast<uint64_t>(kMaxPngDim) / row_filtered_u64) return false;
        uint64_t raw_bytes_u64 = rows * row_filtered_u64;
        uint64_t zlib_hdr = (s == 0) ? 2ULL : 0ULL;
        uint64_t k_min = (raw_bytes_u64 + kMaxStoredBlock - 1ULL) / kMaxStoredBlock;
        uint64_t base_payload = zlib_hdr + raw_bytes_u64 + 5ULL * k_min;
        uint32_t extra = static_cast<uint32_t>(base_payload % 3ULL);
        uint64_t payload_u64 = base_payload + 5ULL * extra;
        if (payload_u64 > kMaxPngDim) return false;
        uint64_t idat_total_u64 = 12ULL + payload_u64;
        uint64_t b64_len_u64 = (idat_total_u64 / 3ULL) * 4ULL;
        if (idat_total_u64 > std::numeric_limits<size_t>::max() - png_cursor) return false;
        if (b64_len_u64 > std::numeric_limits<size_t>::max() - b64_cursor) return false;

        size_t raw_bytes = static_cast<size_t>(raw_bytes_u64);
        size_t payload_bytes = static_cast<size_t>(payload_u64);
        size_t idat_total = static_cast<size_t>(idat_total_u64);
        size_t b64_len = static_cast<size_t>(b64_len_u64);

        plan.stripes[s] = StripeSpec{
            y0, y1, raw_bytes, payload_bytes, extra, png_cursor, idat_total, b64_cursor, b64_len
        };
        png_cursor += idat_total;
        b64_cursor += b64_len;
    }

    if (png_cursor > std::numeric_limits<size_t>::max() - 33U) return false;
    if (b64_cursor > std::numeric_limits<size_t>::max() - 44U) return false;
    plan.total_png_len = png_cursor + 33U;  // 21B final IDAT + 12B IEND
    plan.total_b64_len = b64_cursor + 44U;
    return true;
}

void write_png_header_raw(const EncodePlan& plan, uint8_t* hdr) {
    static constexpr uint8_t kPngSig[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    std::memcpy(hdr, kPngSig, 8);

    store_be32(hdr + 8, 13U);
    hdr[12] = 'I'; hdr[13] = 'H'; hdr[14] = 'D'; hdr[15] = 'R';
    store_be32(hdr + 16, plan.width);
    store_be32(hdr + 20, plan.height);
    hdr[24] = 8;
    hdr[25] = plan.color_type;
    hdr[26] = 0;
    hdr[27] = 0;
    hdr[28] = 0;
    store_be32(hdr + 29, crc32_ieee(hdr + 12, 17));
}

void write_png_header_b64(const EncodePlan& plan, uint8_t* dst_b64) {
    uint8_t hdr[33];
    write_png_header_raw(plan, hdr);
    base64_encode_mult3(hdr, 33, dst_b64);
}

void write_png_trailer_raw(uint32_t adler32, uint8_t* trl) {
    store_be32(trl + 0, 9U);
    trl[4] = 'I'; trl[5] = 'D'; trl[6] = 'A'; trl[7] = 'T';
    trl[8] = 0x01;  // BFINAL=1, BTYPE=00
    trl[9] = 0x00; trl[10] = 0x00;
    trl[11] = 0xFF; trl[12] = 0xFF;
    store_be32(trl + 13, adler32);
    store_be32(trl + 17, crc32_ieee(trl + 4, 13));

    static constexpr uint8_t kIend[12] = {
        0x00, 0x00, 0x00, 0x00, 'I', 'E', 'N', 'D', 0xAE, 0x42, 0x60, 0x82
    };
    std::memcpy(trl + 21, kIend, 12);
}

void write_png_trailer_b64(uint32_t adler32, uint8_t* dst_b64) {
    uint8_t trl[33];
    write_png_trailer_raw(adler32, trl);
    base64_encode_mult3(trl, 33, dst_b64);
}

struct AdlerPartial {
    uint64_t s1 = 0;
    uint64_t s2 = 0;
};

inline void copy_filtered_bytes(
    const uint8_t* __restrict pixels,
    size_t row_pix,
    uint32_t& cur_row,
    size_t& cur_col,
    uint8_t* __restrict write_ptr,
    size_t need
) {
    while (need > 0) {
        if (cur_col == 0) {
            *write_ptr++ = 0x00;
            ++cur_col;
            --need;
            if (need == 0) break;
        }
        size_t avail = row_pix - (cur_col - 1);
        size_t take = std::min(need, avail);
        const uint8_t* src_row = pixels + static_cast<size_t>(cur_row) * row_pix + (cur_col - 1);
        std::memcpy(write_ptr, src_row, take);
        write_ptr += take;
        need -= take;
        cur_col += take;
        if (cur_col == row_pix + 1) {
            cur_col = 0;
            ++cur_row;
        }
    }
}

AdlerPartial encode_stripe_raw(
    const EncodePlan& plan,
    uint32_t stripe_idx,
    const uint8_t* __restrict pixels,
    uint8_t* __restrict out_png_base
) {
    const StripeSpec& sp = plan.stripes[stripe_idx];
    uint8_t* dst = out_png_base + sp.png_offset;

    store_be32(dst + 0, static_cast<uint32_t>(sp.payload_bytes));
    dst[4] = 'I'; dst[5] = 'D'; dst[6] = 'A'; dst[7] = 'T';
    uint32_t crc = crc32_ieee_update(~0U, dst + 4, 4);
    size_t pos = 8;

    if (stripe_idx == 0) {
        dst[pos + 0] = 0x78;
        dst[pos + 1] = 0x01;
        crc = crc32_ieee_update(crc, dst + pos, 2);
        pos += 2;
    }

    uint64_t s1 = 0;
    uint64_t s2 = 0;
    size_t remaining = sp.raw_bytes;
    uint32_t cur_row = sp.y0;
    size_t cur_col = 0;
    const size_t row_pix = plan.row_pixel_bytes;

    while (remaining > 0) {
        size_t blk_len = std::min(remaining, kMaxStoredBlock);
        remaining -= blk_len;

        uint8_t* blk_hdr = dst + pos;
        blk_hdr[0] = 0x00;
        store_le16(blk_hdr + 1, static_cast<uint16_t>(blk_len));
        store_le16(blk_hdr + 3, static_cast<uint16_t>(~static_cast<uint16_t>(blk_len)));

        uint8_t* raw_start = blk_hdr + 5;
        copy_filtered_bytes(pixels, row_pix, cur_row, cur_col, raw_start, blk_len);

        adler32_update(s1, s2, raw_start, blk_len);
        crc = crc32_ieee_update(crc, blk_hdr, 5 + blk_len);
        pos += 5 + blk_len;
    }

    static constexpr uint8_t kEmptyBlock[5] = {0x00, 0x00, 0x00, 0xFF, 0xFF};
    for (uint32_t e = 0; e < sp.extra_empty_blocks; ++e) {
        std::memcpy(dst + pos, kEmptyBlock, 5);
        crc = crc32_ieee_update(crc, kEmptyBlock, 5);
        pos += 5;
    }

    store_be32(dst + pos, ~crc);
    return AdlerPartial{s1, s2};
}

AdlerPartial encode_stripe_fused_b64(
    const EncodePlan& plan,
    uint32_t stripe_idx,
    const uint8_t* __restrict pixels,
    uint8_t* __restrict out_b64_base,
    uint8_t* __restrict scratch
) {
    const StripeSpec& sp = plan.stripes[stripe_idx];
    uint8_t* dst = out_b64_base + sp.b64_offset;

    store_be32(scratch + 0, static_cast<uint32_t>(sp.payload_bytes));
    scratch[4] = 'I'; scratch[5] = 'D'; scratch[6] = 'A'; scratch[7] = 'T';
    uint32_t crc = crc32_ieee_update(~0U, scratch + 4, 4);
    size_t buf_pos = 8;

    if (stripe_idx == 0) {
        scratch[buf_pos + 0] = 0x78;
        scratch[buf_pos + 1] = 0x01;
        crc = crc32_ieee_update(crc, scratch + buf_pos, 2);
        buf_pos += 2;
    }

    uint64_t s1 = 0;
    uint64_t s2 = 0;
    size_t remaining = sp.raw_bytes;
    uint32_t cur_row = sp.y0;
    size_t cur_col = 0;
    const size_t row_pix = plan.row_pixel_bytes;

    while (remaining > 0) {
        size_t blk_len = std::min(remaining, kMaxStoredBlock);
        remaining -= blk_len;

        uint8_t* blk_hdr = scratch + buf_pos;
        blk_hdr[0] = 0x00;
        store_le16(blk_hdr + 1, static_cast<uint16_t>(blk_len));
        store_le16(blk_hdr + 3, static_cast<uint16_t>(~static_cast<uint16_t>(blk_len)));

        uint8_t* raw_start = blk_hdr + 5;
        copy_filtered_bytes(pixels, row_pix, cur_row, cur_col, raw_start, blk_len);

        adler32_update(s1, s2, raw_start, blk_len);
        crc = crc32_ieee_update(crc, blk_hdr, 5 + blk_len);
        buf_pos += 5 + blk_len;

        size_t flush_len = (buf_pos / 48U) * 48U;
        if (flush_len > 0) {
            base64_encode_mult3(scratch, flush_len, dst);
            dst += (flush_len / 3U) * 4U;
            size_t carry = buf_pos - flush_len;
            if (carry > 0) {
                std::memmove(scratch, scratch + flush_len, carry);
            }
            buf_pos = carry;
        }
    }

    static constexpr uint8_t kEmptyBlock[5] = {0x00, 0x00, 0x00, 0xFF, 0xFF};
    for (uint32_t e = 0; e < sp.extra_empty_blocks; ++e) {
        std::memcpy(scratch + buf_pos, kEmptyBlock, 5);
        crc = crc32_ieee_update(crc, kEmptyBlock, 5);
        buf_pos += 5;
    }

    store_be32(scratch + buf_pos, ~crc);
    buf_pos += 4;
    base64_encode_mult3(scratch, buf_pos, dst);

    return AdlerPartial{s1, s2};
}

// -----------------------------------------------------------------------------
// Reusable Pre-Faulted Slab Pool (Fork-Safe)
// -----------------------------------------------------------------------------
constexpr uint32_t kMaxPooledSlabs = 4;
constexpr size_t kMaxPooledSlabBytes = 64ULL * 1024ULL * 1024ULL;
constexpr uint32_t kDynamicSlabTag = 0x80000000U;

struct SlabEntry {
    uint8_t* ptr = nullptr;
    size_t capacity = 0;
    bool in_use = false;
};

class SlabPool {
public:
    ~SlabPool() {
        for (auto& s : slabs_) {
            if (s.ptr) std::free(s.ptr);
        }
        for (uint8_t* p : dynamic_slabs_) {
            if (p) std::free(p);
        }
    }

    void lock() { mu_.lock(); }
    void unlock() { mu_.unlock(); }

    bool acquire(size_t need_bytes, uint8_t*& out_ptr, uint32_t& out_id) {
        if (need_bytes == 0 || need_bytes > std::numeric_limits<size_t>::max() - 4095U) {
            return false;
        }
        const size_t alloc_cap = (need_bytes + 4095U) & ~size_t(4095U);
        std::lock_guard<std::mutex> lk(mu_);
        if (alloc_cap <= kMaxPooledSlabBytes) {
            for (uint32_t i = 0; i < kMaxPooledSlabs; ++i) {
                if (!slabs_[i].in_use) {
                    if (slabs_[i].capacity < alloc_cap) {
                        uint8_t* p = nullptr;
                        if (::posix_memalign(reinterpret_cast<void**>(&p), 4096, alloc_cap) != 0 || !p) {
                            return false;
                        }
                        if (slabs_[i].ptr) std::free(slabs_[i].ptr);
                        slabs_[i].ptr = p;
                        slabs_[i].capacity = alloc_cap;
                    }
                    slabs_[i].in_use = true;
                    out_ptr = slabs_[i].ptr;
                    out_id = i;
                    return true;
                }
            }
        }
        uint8_t* dyn = nullptr;
        if (::posix_memalign(reinterpret_cast<void**>(&dyn), 4096, alloc_cap) != 0 || !dyn) {
            return false;
        }
        std::unique_ptr<uint8_t, decltype(&std::free)> guard(dyn, &std::free);
        for (size_t i = 0; i < dynamic_slabs_.size(); ++i) {
            if (dynamic_slabs_[i] == nullptr) {
                dynamic_slabs_[i] = guard.release();
                out_ptr = dyn;
                out_id = kDynamicSlabTag | static_cast<uint32_t>(i);
                return true;
            }
        }
        if (dynamic_slabs_.size() >= kDynamicSlabTag) {
            return false;
        }
        uint32_t idx = static_cast<uint32_t>(dynamic_slabs_.size());
        dynamic_slabs_.push_back(dyn);
        guard.release();
        out_ptr = dyn;
        out_id = kDynamicSlabTag | idx;
        return true;
    }

    void release(uint32_t slab_id) {
        std::lock_guard<std::mutex> lk(mu_);
        if ((slab_id & kDynamicSlabTag) == 0) {
            if (slab_id < kMaxPooledSlabs) {
                slabs_[slab_id].in_use = false;
            }
        } else {
            uint32_t idx = slab_id & ~kDynamicSlabTag;
            if (idx < dynamic_slabs_.size() && dynamic_slabs_[idx] != nullptr) {
                std::free(dynamic_slabs_[idx]);
                dynamic_slabs_[idx] = nullptr;
            }
        }
    }

private:
    std::mutex mu_;
    SlabEntry slabs_[kMaxPooledSlabs];
    std::vector<uint8_t*> dynamic_slabs_;
};

// -----------------------------------------------------------------------------
// Async / Sync Shared Work Item + Persistent Fork-Safe Worker Pool
// -----------------------------------------------------------------------------
struct EncodeJob {
    EncodePlan plan;
    bool encode_b64 = true;
    const uint8_t* pixels = nullptr;
    uint8_t* out_buf = nullptr;
    uint8_t* payload_base = nullptr;
    size_t prefix_len = 0;
    size_t total_len = 0;
    std::vector<uint8_t> suffix_copy;
    std::vector<AdlerPartial> partials;
    std::unique_ptr<std::atomic<uint8_t>[]> stripe_done;

    std::atomic<uint32_t> next_stripe{0};
    std::atomic<uint32_t> remaining_stripes{0};
    std::atomic<uint32_t> active_workers{0};
    std::atomic<bool> cancelled{false};
    std::atomic<bool> trailer_written{false};

    // Progressive streaming reader cursor state (owned exclusively by consumer thread)
    uint32_t slab_id = 0;
    bool owns_slab = false;
    uint32_t emitted_stripes = 0;
    size_t emitted_bytes = 0;
    std::atomic<uint32_t> watched_stripe{0};

    std::mutex prog_mu;
    std::condition_variable prog_cv;

    void finalize_trailer_once() {
        bool expected = false;
        if (!trailer_written.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
            return;
        }
        uint64_t g_s1 = 1;
        uint64_t g_s2 = 0;
        const size_t n = plan.stripes.size();
        for (size_t s = 0; s < n; ++s) {
            uint64_t n_mod = plan.stripes[s].raw_bytes % kAdlerBase;
            g_s2 = (g_s2 + n_mod * g_s1 + partials[s].s2) % kAdlerBase;
            g_s1 = (g_s1 + partials[s].s1) % kAdlerBase;
        }
        uint32_t adler32 = static_cast<uint32_t>((g_s2 << 16) | g_s1);
        if (encode_b64) {
            write_png_trailer_b64(adler32, payload_base + plan.total_b64_len - 44U);
            if (!suffix_copy.empty()) {
                std::memcpy(payload_base + plan.total_b64_len, suffix_copy.data(), suffix_copy.size());
            }
        } else {
            write_png_trailer_raw(adler32, payload_base + plan.total_png_len - 33U);
        }
    }
};

class PersistentPool {
public:
    explicit PersistentPool(uint32_t n_threads)
        : owner_pid_(::getpid()), num_workers_(std::clamp(n_threads, 1U, kMaxThreads)) {
        workers_.reserve(num_workers_);
        try {
            for (uint32_t i = 0; i < num_workers_; ++i) {
                workers_.emplace_back([this]() { worker_loop(); });
            }
        } catch (...) {
            shutdown_workers();
            throw;
        }
    }

    ~PersistentPool() {
        if (::getpid() != owner_pid_) {
            new std::vector<std::thread>(std::move(workers_));
            return;
        }
        shutdown_workers();
    }

    uint32_t total_threads() const { return num_workers_; }

    void submit_async(const std::shared_ptr<EncodeJob>& job) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            queue_.push_back(job);
        }
        cv_work_.notify_all();
    }

    void execute_sync(const std::shared_ptr<EncodeJob>& job) {
        const uint32_t total = static_cast<uint32_t>(job->plan.stripes.size());
        if (total <= 1 || num_workers_ <= 1) {
            alignas(64) static thread_local uint8_t tls_scratch[kScratchSize];
            for (uint32_t s = 0; s < total; ++s) {
                job->partials[s] = run_stripe(*job, s, tls_scratch);
                job->stripe_done[s].store(1, std::memory_order_release);
            }
            job->remaining_stripes.store(0, std::memory_order_release);
            job->finalize_trailer_once();
            return;
        }

        submit_async(job);
        help_job(*job, false);

        std::unique_lock<std::mutex> lk(job->prog_mu);
        job->prog_cv.wait(lk, [&]() {
            return job->remaining_stripes.load(std::memory_order_acquire) == 0 &&
                   job->active_workers.load(std::memory_order_acquire) == 0;
        });
        job->finalize_trailer_once();
    }

    void cancel_job(EncodeJob& job) {
        if (::getpid() != owner_pid_) {
            job.cancelled.store(true, std::memory_order_release);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            job.cancelled.store(true, std::memory_order_release);
        }
        std::unique_lock<std::mutex> lk(job.prog_mu);
        job.prog_cv.wait(lk, [&]() {
            return job.active_workers.load(std::memory_order_acquire) == 0;
        });
    }

private:
    static AdlerPartial run_stripe(EncodeJob& job, uint32_t s, uint8_t* tls_scratch) {
        if (job.encode_b64) {
            return encode_stripe_fused_b64(job.plan, s, job.pixels, job.payload_base, tls_scratch);
        }
        return encode_stripe_raw(job.plan, s, job.pixels, job.payload_base);
    }

    static void help_job(EncodeJob& job, bool already_counted) {
        alignas(64) static thread_local uint8_t tls_scratch[kScratchSize];
        const uint32_t total = static_cast<uint32_t>(job.plan.stripes.size());
        if (!already_counted) {
            job.active_workers.fetch_add(1U, std::memory_order_acq_rel);
        }

        while (!job.cancelled.load(std::memory_order_acquire)) {
            uint32_t s = job.next_stripe.fetch_add(1U, std::memory_order_relaxed);
            if (s >= total) break;
            job.partials[s] = run_stripe(job, s, tls_scratch);
            job.stripe_done[s].store(1, std::memory_order_seq_cst);
            uint32_t rem = job.remaining_stripes.fetch_sub(1U, std::memory_order_acq_rel) - 1U;
            if (rem == 0 || s == job.watched_stripe.load(std::memory_order_seq_cst)) {
                std::lock_guard<std::mutex> lk(job.prog_mu);
                job.prog_cv.notify_all();
            }
        }

        if (job.active_workers.fetch_sub(1U, std::memory_order_acq_rel) == 1U) {
            std::lock_guard<std::mutex> lk(job.prog_mu);
            job.prog_cv.notify_all();
        }
    }

    void shutdown_workers() noexcept {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_work_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    void worker_loop() {
        while (true) {
            std::shared_ptr<EncodeJob> job;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [&]() { return stop_ || !queue_.empty(); });
                if (stop_) return;
                while (!queue_.empty()) {
                    auto& front = queue_.front();
                    if (front->cancelled.load(std::memory_order_acquire) ||
                        front->next_stripe.load(std::memory_order_relaxed) >= front->plan.stripes.size()) {
                        queue_.pop_front();
                    } else {
                        job = front;
                        job->active_workers.fetch_add(1U, std::memory_order_acq_rel);
                        break;
                    }
                }
            }
            if (job) {
                help_job(*job, true);
                std::lock_guard<std::mutex> lk(mu_);
                while (!queue_.empty() &&
                       (queue_.front()->cancelled.load(std::memory_order_acquire) ||
                        queue_.front()->next_stripe.load(std::memory_order_relaxed) >=
                            queue_.front()->plan.stripes.size())) {
                    queue_.pop_front();
                }
            }
        }
    }

    pid_t owner_pid_;
    uint32_t num_workers_;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::deque<std::shared_ptr<EncodeJob>> queue_;
    bool stop_ = false;
};

struct SlabState {
    std::mutex mu;
    SlabPool* active = nullptr;
    pid_t pid = 0;
};

struct PoolState {
    std::mutex mu;
    std::shared_ptr<PersistentPool>* active = nullptr;
    pid_t pid = 0;
};

SlabState& slab_state() {
    static auto* state = new SlabState();
    return *state;
}

PoolState& pool_state() {
    static auto* state = new PoolState();
    return *state;
}

void register_atfork_once() {
    static std::once_flag flag;
    std::call_once(flag, []() {
        (void)pool_state();
        (void)slab_state();
        ::pthread_atfork(
            []() {
                pool_state().mu.lock();
                auto& ss = slab_state();
                ss.mu.lock();
                if (ss.active) ss.active->lock();
            },
            []() {
                auto& ss = slab_state();
                if (ss.active) ss.active->unlock();
                ss.mu.unlock();
                pool_state().mu.unlock();
            },
            []() {
                auto& ss = slab_state();
                if (ss.active) {
                    ss.active->unlock();
                    ss.active = nullptr;
                }
                ss.pid = 0;
                ss.mu.unlock();
                auto& ps = pool_state();
                ps.active = nullptr;
                ps.pid = 0;
                ps.mu.unlock();
            }
        );
    });
}

SlabPool& get_slab_pool() {
    register_atfork_once();
    auto& ss = slab_state();
    const pid_t cur_pid = ::getpid();
    std::lock_guard<std::mutex> lk(ss.mu);
    if (!ss.active || ss.pid != cur_pid) {
        ss.active = new SlabPool();
        ss.pid = cur_pid;
    }
    return *ss.active;
}

std::shared_ptr<PersistentPool> get_pool(uint32_t requested_threads) {
    register_atfork_once();
    auto& ps = pool_state();
    const pid_t cur_pid = ::getpid();
    const uint32_t target = resolve_thread_count(requested_threads);

    std::shared_ptr<PersistentPool> old_pool;
    std::shared_ptr<PersistentPool> result;
    {
        std::lock_guard<std::mutex> lk(ps.mu);
        if (ps.active && ps.pid != cur_pid) {
            ps.active = nullptr;
        }
        if (!ps.active || (requested_threads > 0 && (*ps.active)->total_threads() != target)) {
            auto next = std::make_shared<PersistentPool>(target);
            if (ps.active) {
                old_pool = std::move(*ps.active);
                *ps.active = next;
            } else {
                ps.active = new std::shared_ptr<PersistentPool>(next);
            }
            ps.pid = cur_pid;
        }
        result = *ps.active;
    }
    return result;
}

std::shared_ptr<EncodeJob> create_job(
    const EncodePlan& plan,
    bool encode_b64,
    const uint8_t* pixels,
    const uint8_t* prefix,
    size_t prefix_len,
    const uint8_t* suffix,
    size_t suffix_len,
    uint8_t* out_buf,
    bool owns_slab,
    uint32_t slab_id
) {
    auto job = std::make_shared<EncodeJob>();
    job->plan = plan;
    job->encode_b64 = encode_b64;
    job->pixels = pixels;
    job->out_buf = out_buf;
    job->payload_base = out_buf + prefix_len;
    job->prefix_len = prefix_len;
    job->total_len = prefix_len + (encode_b64 ? plan.total_b64_len : plan.total_png_len) + suffix_len;
    if (suffix_len > 0 && suffix != nullptr) {
        job->suffix_copy.assign(suffix, suffix + suffix_len);
    }
    const uint32_t ns = static_cast<uint32_t>(plan.stripes.size());
    job->partials.resize(ns);
    job->stripe_done = std::make_unique<std::atomic<uint8_t>[]>(ns);
    for (uint32_t i = 0; i < ns; ++i) {
        job->stripe_done[i].store(0, std::memory_order_relaxed);
    }
    job->remaining_stripes.store(ns, std::memory_order_relaxed);
    job->owns_slab = owns_slab;
    job->slab_id = slab_id;

    if (prefix_len > 0 && prefix != nullptr) {
        std::memcpy(out_buf, prefix, prefix_len);
    }
    if (encode_b64) {
        write_png_header_b64(job->plan, job->payload_base);
    } else {
        write_png_header_raw(job->plan, job->payload_base);
    }
    return job;
}

}  // namespace
}  // namespace vllm_omni::png_b64

extern "C" {

struct OmniStreamHandle {
    std::shared_ptr<vllm_omni::png_b64::EncodeJob> job;
    std::shared_ptr<vllm_omni::png_b64::PersistentPool> pool;
};

VLLM_OMNI_API int omni_png_has_arm64_simd(void) {
    return VLLM_OMNI_ARM64_SIMD;
}

VLLM_OMNI_API uint32_t omni_png_default_threads(void) {
    try {
        return vllm_omni::png_b64::default_thread_count();
    } catch (...) {
        return 1U;
    }
}

VLLM_OMNI_API size_t omni_png_size(uint32_t width, uint32_t height, uint32_t channels, uint32_t num_stripes) {
    try {
        uint32_t ns = vllm_omni::png_b64::resolve_stripe_count(width, height, channels, num_stripes);
        vllm_omni::png_b64::EncodePlan plan;
        if (!vllm_omni::png_b64::build_plan(width, height, channels, ns, plan)) return 0;
        return plan.total_png_len;
    } catch (...) {
        return 0;
    }
}

VLLM_OMNI_API size_t omni_png_b64_size(uint32_t width, uint32_t height, uint32_t channels, uint32_t num_stripes) {
    try {
        uint32_t ns = vllm_omni::png_b64::resolve_stripe_count(width, height, channels, num_stripes);
        vllm_omni::png_b64::EncodePlan plan;
        if (!vllm_omni::png_b64::build_plan(width, height, channels, ns, plan)) return 0;
        return plan.total_b64_len;
    } catch (...) {
        return 0;
    }
}

VLLM_OMNI_API size_t omni_png_encode(
    const uint8_t* pixels,
    uint32_t width,
    uint32_t height,
    uint32_t channels,
    uint8_t* out_buf,
    size_t out_cap,
    uint32_t num_threads,
    uint32_t num_stripes
) {
    try {
        if (!pixels || !out_buf) return 0;
        uint32_t ns = vllm_omni::png_b64::resolve_stripe_count(width, height, channels, num_stripes);
        vllm_omni::png_b64::EncodePlan plan;
        if (!vllm_omni::png_b64::build_plan(width, height, channels, ns, plan)) return 0;
        if (out_cap < plan.total_png_len) return 0;

        auto job = vllm_omni::png_b64::create_job(
            plan, false, pixels, nullptr, 0, nullptr, 0, out_buf, false, 0
        );
        vllm_omni::png_b64::get_pool(num_threads)->execute_sync(job);
        return plan.total_png_len;
    } catch (...) {
        return 0;
    }
}

VLLM_OMNI_API size_t omni_png_b64_encode(
    const uint8_t* pixels,
    uint32_t width,
    uint32_t height,
    uint32_t channels,
    const uint8_t* prefix,
    size_t prefix_len,
    const uint8_t* suffix,
    size_t suffix_len,
    uint8_t* out_buf,
    size_t out_cap,
    uint32_t num_threads,
    uint32_t num_stripes
) {
    try {
        if (!pixels || !out_buf || (prefix_len > 0 && !prefix) || (suffix_len > 0 && !suffix)) return 0;
        uint32_t ns = vllm_omni::png_b64::resolve_stripe_count(width, height, channels, num_stripes);
        vllm_omni::png_b64::EncodePlan plan;
        if (!vllm_omni::png_b64::build_plan(width, height, channels, ns, plan)) return 0;
        size_t total = 0;
        if (!vllm_omni::png_b64::checked_b64_total(prefix_len, plan.total_b64_len, suffix_len, total)) return 0;
        if (out_cap < total) return 0;

        auto job = vllm_omni::png_b64::create_job(
            plan, true, pixels, prefix, prefix_len, suffix, suffix_len, out_buf, false, 0
        );
        vllm_omni::png_b64::get_pool(num_threads)->execute_sync(job);
        return total;
    } catch (...) {
        return 0;
    }
}

VLLM_OMNI_API OmniStreamHandle* omni_png_stream_start(
    const uint8_t* pixels,
    uint32_t width,
    uint32_t height,
    uint32_t channels,
    const uint8_t* prefix,
    size_t prefix_len,
    const uint8_t* suffix,
    size_t suffix_len,
    uint32_t num_threads,
    uint32_t num_stripes,
    size_t* out_total_len
) {
    bool slab_acquired = false;
    uint32_t slab_id = 0;
    try {
        if (!pixels || (prefix_len > 0 && !prefix) || (suffix_len > 0 && !suffix)) return nullptr;
        uint32_t ns = vllm_omni::png_b64::resolve_stripe_count(width, height, channels, num_stripes);
        vllm_omni::png_b64::EncodePlan plan;
        if (!vllm_omni::png_b64::build_plan(width, height, channels, ns, plan)) return nullptr;
        size_t total = 0;
        if (!vllm_omni::png_b64::checked_b64_total(prefix_len, plan.total_b64_len, suffix_len, total)) return nullptr;

        uint8_t* slab_ptr = nullptr;
        if (!vllm_omni::png_b64::get_slab_pool().acquire(total, slab_ptr, slab_id)) return nullptr;
        slab_acquired = true;

        auto job = vllm_omni::png_b64::create_job(
            plan, true, pixels, prefix, prefix_len, suffix, suffix_len, slab_ptr, true, slab_id
        );
        auto pool = vllm_omni::png_b64::get_pool(num_threads);
        auto handle = std::make_unique<OmniStreamHandle>();
        handle->job = job;
        handle->pool = pool;

        pool->submit_async(job);
        if (out_total_len) *out_total_len = total;
        slab_acquired = false;
        return handle.release();
    } catch (...) {
        if (slab_acquired) {
            vllm_omni::png_b64::get_slab_pool().release(slab_id);
        }
        return nullptr;
    }
}

VLLM_OMNI_API int omni_png_stream_next(
    OmniStreamHandle* handle,
    size_t min_chunk_bytes,
    uint8_t** out_ptr,
    size_t* out_len
) {
    try {
        if (!handle || !handle->job || !out_ptr || !out_len) return -1;
        auto& job = *handle->job;
        if (job.emitted_bytes >= job.total_len) {
            *out_ptr = nullptr;
            *out_len = 0;
            return 0;
        }

        const uint32_t total_stripes = static_cast<uint32_t>(job.plan.stripes.size());
        const size_t start_off = job.emitted_bytes;
        size_t ready_end = (job.emitted_stripes == 0) ? (job.prefix_len + 44U) : start_off;

        while (job.emitted_stripes < total_stripes) {
            uint32_t s = job.emitted_stripes;
            if (job.stripe_done[s].load(std::memory_order_acquire) == 0) {
                if (ready_end - start_off >= min_chunk_bytes && ready_end > start_off) {
                    break;
                }
                std::unique_lock<std::mutex> lk(job.prog_mu);
                job.watched_stripe.store(s, std::memory_order_seq_cst);
                job.prog_cv.wait(lk, [&]() {
                    return job.stripe_done[s].load(std::memory_order_seq_cst) != 0 ||
                           job.cancelled.load(std::memory_order_acquire);
                });
                if (job.cancelled.load(std::memory_order_acquire)) {
                    *out_ptr = nullptr;
                    *out_len = 0;
                    return -2;
                }
            }
            const auto& sp = job.plan.stripes[s];
            ready_end = job.prefix_len + sp.b64_offset + sp.b64_len;
            job.emitted_stripes = s + 1;
            if (min_chunk_bytes > 0 && (ready_end - start_off) >= min_chunk_bytes) {
                break;
            }
        }

        if (job.emitted_stripes == total_stripes) {
            job.finalize_trailer_once();
            ready_end = job.total_len;
        }

        *out_ptr = job.out_buf + start_off;
        *out_len = ready_end - start_off;
        job.emitted_bytes = ready_end;
        return 1;
    } catch (...) {
        return -1;
    }
}

VLLM_OMNI_API void omni_png_stream_close(OmniStreamHandle* handle) {
    if (!handle) return;
    try {
        if (handle->job) {
            auto& job = *handle->job;
            if (job.remaining_stripes.load(std::memory_order_acquire) > 0 ||
                job.active_workers.load(std::memory_order_acquire) > 0) {
                if (handle->pool != nullptr) {
                    handle->pool->cancel_job(job);
                } else {
                    vllm_omni::png_b64::get_pool(0)->cancel_job(job);
                }
            }
            if (job.owns_slab) {
                vllm_omni::png_b64::get_slab_pool().release(job.slab_id);
                job.owns_slab = false;
            }
        }
    } catch (...) {
    }
    delete handle;
}

// -----------------------------------------------------------------------------
// Hardware Acquire/Release/CAS u64 Atomics for ShmImageRing
// -----------------------------------------------------------------------------
VLLM_OMNI_API uint64_t omni_atomic_load_u64(const uint64_t* ptr) {
    return __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
}

VLLM_OMNI_API void omni_atomic_store_u64(uint64_t* ptr, uint64_t val) {
    __atomic_store_n(ptr, val, __ATOMIC_RELEASE);
}

VLLM_OMNI_API int omni_atomic_cas_u64(uint64_t* ptr, uint64_t expected, uint64_t desired) {
    uint64_t exp = expected;
    return __atomic_compare_exchange_n(
        ptr, &exp, desired, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE
    ) ? 1 : 0;
}

VLLM_OMNI_API uint64_t omni_atomic_fetch_add_u64(uint64_t* ptr, uint64_t delta) {
    return __atomic_fetch_add(ptr, delta, __ATOMIC_ACQ_REL);
}

}  // extern "C"

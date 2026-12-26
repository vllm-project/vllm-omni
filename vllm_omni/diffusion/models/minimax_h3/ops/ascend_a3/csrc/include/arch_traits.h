// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

#ifndef VLLM_OMNI_MINIMAX_H3_A3_ARCH_TRAITS_H_
#define VLLM_OMNI_MINIMAX_H3_A3_ARCH_TRAITS_H_

#include <cstdint>

namespace minimax_h3 {
namespace ascend_a3 {
namespace cce {

// Ascend 910C / A3 (dav-2201) hardware architecture traits.
struct Dav2201Traits {
    static constexpr int32_t kCubeCores = 20;
    static constexpr int32_t kVecCores = 40;
    static constexpr int32_t kVecPerCube = 2;

    static constexpr int32_t kFractalM = 16;
    static constexpr int32_t kFractalN = 16;
    static constexpr int32_t kFractalK = 16;
    static constexpr int32_t kFractalElems = kFractalM * kFractalK;  // 256
    static constexpr int32_t kBlockBytes = 32;                       // 16 fp16 or 8 fp32
    static constexpr int32_t kVecRepeatBytes = 256;                  // 8 blocks = 64 fp32 / 128 fp16

    static constexpr uint32_t kL1Bytes = 512u * 1024u;
    static constexpr uint32_t kL0ABytes = 64u * 1024u;
    static constexpr uint32_t kL0BBytes = 64u * 1024u;
    static constexpr uint32_t kL0CBytes = 128u * 1024u;
    static constexpr uint32_t kUbBytes = 192u * 1024u;
};

// Compile-time GEMM tile geometry with static SRAM capacity checks.
template <int32_t TM_, int32_t TN_, int32_t TK_L1_, int32_t TK_L0_>
struct TileGeom {
    static constexpr int32_t kTM = TM_;
    static constexpr int32_t kTN = TN_;
    static constexpr int32_t kTKL1 = TK_L1_;
    static constexpr int32_t kTKL0 = TK_L0_;

    static constexpr int32_t kBlocksM = kTM / Dav2201Traits::kFractalM;
    static constexpr int32_t kBlocksN = kTN / Dav2201Traits::kFractalN;
    static constexpr int32_t kBlocksKL1 = kTKL1 / Dav2201Traits::kFractalK;
    static constexpr int32_t kBlocksKL0 = kTKL0 / Dav2201Traits::kFractalK;
    static constexpr int32_t kL0StepsPerL1 = kTKL1 / kTKL0;

    static constexpr uint32_t kL1ABytes = static_cast<uint32_t>(kTM) * kTKL1 * 2u;
    static constexpr uint32_t kL1BBytes = static_cast<uint32_t>(kTKL1) * kTN * 2u;
    static constexpr uint32_t kL0ABytes = static_cast<uint32_t>(kTM) * kTKL0 * 2u;
    static constexpr uint32_t kL0BBytes = static_cast<uint32_t>(kTKL0) * kTN * 2u;
    static constexpr uint32_t kL0CBytes = static_cast<uint32_t>(kTM) * kTN * 4u;

    static_assert(kTM % 16 == 0 && kTN % 16 == 0, "TM and TN must be multiples of 16");
    static_assert(kTKL1 % 16 == 0 && kTKL0 % 16 == 0, "TK must be a multiple of 16");
    static_assert(kTKL1 % kTKL0 == 0, "TK_L1 must be a multiple of TK_L0");
    static_assert(2u * (kL1ABytes + kL1BBytes) <= Dav2201Traits::kL1Bytes,
                  "Double-buffered L1 A+B exceeds 512 KiB");
    static_assert(2u * kL0ABytes <= Dav2201Traits::kL0ABytes,
                  "Double-buffered L0A exceeds 64 KiB");
    static_assert(2u * kL0BBytes <= Dav2201Traits::kL0BBytes,
                  "Double-buffered L0B exceeds 64 KiB");
    static_assert(kL0CBytes <= Dav2201Traits::kL0CBytes,
                  "L0C accumulator exceeds 128 KiB");
};

// Contiguous fractal weight panel layout:
//   W_panel[n_tile, k1, n1, k0(16), n0(16)]
// Matches L0B fractal ordering directly so GM->L1 is a single 1D burst
// and L1->L0B is a single 1D burst without transpose or stride scatter.
template <int32_t TN_>
struct WeightPanelLayout {
    static constexpr int32_t kTN = TN_;
    static constexpr int32_t kN1PerTile = kTN / 16;

    // Element offset (in fp16 elements) for (n_tile, k_offset).
    // k_offset must be a multiple of 16.
    __aicore__ static inline int64_t PanelOffset(int32_t n_tile, int32_t k_offset, int32_t K) {
        return static_cast<int64_t>(n_tile) * K * kTN +
               static_cast<int64_t>(k_offset) * kTN;
    }

    // Host/device total element count.
    static inline int64_t TotalElements(int32_t N, int32_t K) {
        return static_cast<int64_t>(N) * K;
    }
};

// Swizzled multi-band L2-resident tile coordinate mapper.
// Splits N tiles into `num_bands` L2-fitting bands; within each band, groups
// `swizzle_m` consecutive M tiles and sweeps N across cores so both the
// active weight band and shared activation rows stay L2-resident.
struct SwizzledBandSchedule {
    int32_t m_tiles;
    int32_t n_tiles;
    int32_t num_bands;
    int32_t swizzle_m;

    __aicore__ inline SwizzledBandSchedule(int32_t m_tiles_, int32_t n_tiles_,
                                           int32_t num_bands_, int32_t swizzle_m_)
        : m_tiles(m_tiles_), n_tiles(n_tiles_),
          num_bands(num_bands_ > 0 ? num_bands_ : 1),
          swizzle_m(swizzle_m_ > 0 ? swizzle_m_ : 1) {}

    __aicore__ inline int32_t TotalTiles() const { return m_tiles * n_tiles; }

    __aicore__ inline void MapTask(int32_t linear_idx, int32_t& out_m_tile, int32_t& out_n_tile) const {
        // Partition n_tiles evenly across num_bands (first remainder bands get +1).
        int32_t base_band_n = n_tiles / num_bands;
        int32_t extra_bands = n_tiles % num_bands;

        int32_t rem = linear_idx;
        int32_t n_start = 0;
        int32_t band_n = base_band_n;
        for (int32_t b = 0; b < num_bands; ++b) {
            band_n = base_band_n + (b < extra_bands ? 1 : 0);
            int32_t band_tiles = m_tiles * band_n;
            if (rem < band_tiles) {
                break;
            }
            rem -= band_tiles;
            n_start += band_n;
        }

        // Within band [n_start, n_start + band_n), swizzle M in groups of swizzle_m.
        int32_t group_tiles = swizzle_m * band_n;
        int32_t m_group = rem / group_tiles;
        int32_t in_group = rem - m_group * group_tiles;
        int32_t m_base = m_group * swizzle_m;
        int32_t cur_m_span = m_tiles - m_base;
        if (cur_m_span > swizzle_m) {
            cur_m_span = swizzle_m;
        }

        // Serpentine N traversal across consecutive M groups to keep L2 weight reuse hot at boundaries.
        int32_t local_n = in_group / cur_m_span;
        int32_t local_m = in_group - local_n * cur_m_span;
        if (m_group & 1) {
            local_n = (band_n - 1) - local_n;
        }

        out_m_tile = m_base + local_m;
        out_n_tile = n_start + local_n;
    }
};

}  // namespace cce
}  // namespace ascend_a3
}  // namespace minimax_h3

#endif  // VLLM_OMNI_MINIMAX_H3_A3_ARCH_TRAITS_H_

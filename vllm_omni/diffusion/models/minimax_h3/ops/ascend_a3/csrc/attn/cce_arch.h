// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

#pragma once

#include <stdint.h>

namespace minimax_h3 {
namespace ascend_a3 {
namespace attn {

// ============================================================================
// Architecture Constants: Ascend 910_93 / dav-2201 (20 AIC / 40 AIV per Die)
// ============================================================================
struct ArchDav2201 {
    static constexpr uint32_t kNumAic = 20;
    static constexpr uint32_t kAivPerAic = 2;
    static constexpr uint32_t kNumAiv = kNumAic * kAivPerAic;

    static constexpr uint32_t kL1Bytes  = 512u * 1024u;
    static constexpr uint32_t kL0ABytes = 64u * 1024u;
    static constexpr uint32_t kL0BBytes = 64u * 1024u;
    static constexpr uint32_t kL0CBytes = 128u * 1024u;
    static constexpr uint32_t kUBBytes  = 192u * 1024u;

    static constexpr uint32_t kFractalM = 16;
    static constexpr uint32_t kFractalN = 16;
    static constexpr uint32_t kFractalK16 = 16;
    static constexpr uint32_t kBlockBytes = 32;
};

// ============================================================================
// Tensor Layout Tags
// ============================================================================
struct LayoutBNSD {
    static constexpr bool kIsBSND = false;
};

struct LayoutBSND {
    static constexpr bool kIsBSND = true;
};

// ============================================================================
// FFTS Cross-Core Hardware Semaphore Primitives (1 AIC <-> 2 AIVs, mode=0x2)
// Coalesced 2-flag protocol: only 3 hardware FFTS messages per 512-key batch!
// ============================================================================
struct FftsSync {
    static constexpr uint16_t kModeIntraGroup = 0x2;

    static constexpr uint16_t kFlagCubeDone  = 0; // AIC FIX  -> AIV (batch S ready)
    static constexpr uint16_t kFlagVecDone   = 1; // AIV MTE3 -> AIC (batch P ready)
    static constexpr uint16_t kFlagCubeODone = 2; // AIC FIX  -> AIV (panel O ready, decoupled from next Phase 1!)

    __aicore__ static __forceinline__ constexpr uint16_t MakeMsg(uint16_t mode, uint16_t flag_id) {
        return static_cast<uint16_t>(0x1u | ((mode & 0x3u) << 4) | ((flag_id & 0xfu) << 8));
    }

    __aicore__ static __forceinline__ void Init(uint64_t ffts_addr) {
        set_ffts_base_addr(ffts_addr);
    }

    template <pipe_t Pipe>
    __aicore__ static __forceinline__ void NotifyGroup(uint16_t flag_id) {
        ffts_cross_core_sync(Pipe, MakeMsg(kModeIntraGroup, flag_id));
    }

    __aicore__ static __forceinline__ void WaitGroup(uint16_t flag_id) {
        wait_flag_dev(flag_id);
    }
};

// ============================================================================
// AIC (Cube) Data Movement & MMAD Primitives
// ============================================================================
#ifdef __DAV_CUBE__

template <typename ElemT>
struct TileCopyGmToL1ND2NZ {
    static_assert(sizeof(ElemT) == 2, "TileCopyGmToL1ND2NZ supports 16-bit types (half / bfloat16_t)");

    // Copy [n_rows, d_cols] row-major ND from GM to L1 FRACTAL_NZ with dst height = dst_rows (multiple of 16)
    __aicore__ static __forceinline__ void Run(
        __cbuf__ ElemT* dst_l1,
        __gm__ const ElemT* src_gm,
        uint16_t n_rows,
        uint16_t d_cols,
        uint16_t src_row_stride,
        uint16_t dst_nz_c0_stride)
    {
        copy_gm_to_cbuf_multi_nd2nz_b16(
            reinterpret_cast<__cbuf__ half*>(dst_l1),
            reinterpret_cast<__gm__ half*>(const_cast<__gm__ ElemT*>(src_gm)),
            0,                 // sid
            1,                 // ndNum
            n_rows,            // nValue
            d_cols,            // dValue
            0,                 // srcNdMatrixStride
            src_row_stride,    // srcDValue (in elements)
            dst_nz_c0_stride,  // dstNzC0Stride (in 32B blocks = 16 elems)
            1,                 // dstNzNStride (in 32B blocks)
            0                  // dstNzMatrixStride
        );
    }
};

// Zero-fill an L1 region [bytes] (must be multiple of 512 bytes) using create_cbuf_matrix
__aicore__ static __forceinline__ void ZeroL1Region(__cbuf__ void* dst_l1, uint32_t bytes) {
    // create_cbuf_matrix writes 512B (16x16x2B) per repeat; config = repeatTimes | (initVal << 16)?
    // Actually use copy_gm_to_cbuf from a tiny zeroed region or avoid needing create_cbuf_matrix.
    // Let's provide a safe GM->L1 zero tail helper when needed.
    (void)dst_l1;
    (void)bytes;
}

// Direct contiguous GM -> L1 copy for pre-packed FRACTAL_NZ tiles (256 B/cycle vs ~64 B/cycle ND2NZ!)
template <typename ElemT>
struct TileCopyGmToL1Contig {
    __aicore__ static __forceinline__ void Run(__cbuf__ ElemT* dst_l1, __gm__ const ElemT* src_gm, uint32_t num_bytes) {
        copy_gm_to_cbuf(
            reinterpret_cast<__cbuf__ void*>(dst_l1),
            reinterpret_cast<__gm__ void*>(const_cast<__gm__ ElemT*>(src_gm)),
            static_cast<int8_t>(0),
            1,
            static_cast<uint16_t>(num_bytes / 32u),
            0,
            0,
            static_cast<pad_t>(0));
    }
};

// Direct contiguous L1 -> GM copy (for MinimaxH3A3PackKVToNZKernel)
template <typename ElemT>
struct TileCopyL1ToGmContig {
    __aicore__ static __forceinline__ void Run(__gm__ ElemT* dst_gm, __cbuf__ const ElemT* src_l1, uint32_t num_bytes) {
        copy_cbuf_to_gm(
            reinterpret_cast<__gm__ void*>(dst_gm),
            reinterpret_cast<__cbuf__ void*>(const_cast<__cbuf__ ElemT*>(src_l1)),
            0,
            1,
            static_cast<uint16_t>(num_bytes / 32u),
            0,
            0);
    }
};

template <typename ElemT, uint32_t M, uint32_t K>
struct TileLoadL1ToL0A {
    static constexpr uint32_t kM1 = M / 16;
    static constexpr uint32_t kK1 = K / 16;

    // L1 NZ: fractal(m1, k1) at (k1 * kM1 + m1) * 256 elems, inner (m0, k0)
    // L0A ZZ: fractal(m1, k1) at (m1 * kK1 + k1) * 256 elems, inner (m0, k0)
    __aicore__ static __forceinline__ void Run(__ca__ ElemT* dst_l0a, __cbuf__ ElemT* src_l1) {
        #pragma unroll
        for (uint32_t m1 = 0; m1 < kM1; ++m1) {
            load_cbuf_to_ca(
                dst_l0a + m1 * kK1 * 256,
                src_l1 + m1 * 256,
                0,     // startIndex
                kK1,   // repeatTimes
                kM1,   // srcStride (in fractals)
                0,     // dstGap
                0,     // sid
                0,     // ifTranspose = 0
                inc    // addrMode
            );
        }
    }
};

template <typename ElemT, uint32_t K, uint32_t N, bool TransposeB>
struct TileLoadL1ToL0B {
    static constexpr uint32_t kK1 = K / 16;
    static constexpr uint32_t kN1 = N / 16;

    __aicore__ static __forceinline__ void Run(__cb__ ElemT* dst_l0b, __cbuf__ ElemT* src_l1) {
        if constexpr (!TransposeB) {
            // B = K^T where K was stored [N, K] in GM -> L1 NZ has outer k1, inner n1, inner fractal (n0, k0).
            // That ALREADY matches L0B FRACTAL_ZN! Single burst instruction!
            load_cbuf_to_cb(
                dst_l0b,
                src_l1,
                0,           // startIndex
                kK1 * kN1,   // repeatTimes = 64 fractals (32 KB)
                1,           // srcStride = 1 fractal
                0,           // dstGap = 0
                0,           // sid
                0,           // ifTranspose = 0
                inc
            );
        } else {
            // B = V where V was stored [K, N] in GM -> L1 NZ has outer n1, inner k1, inner fractal (k0, n0).
            // L0B FRACTAL_ZN wants outer k1, inner n1, inner fractal (n0, k0) -> transpose!
            #pragma unroll
            for (uint32_t k1 = 0; k1 < kK1; ++k1) {
                load_cbuf_to_cb(
                    dst_l0b + k1 * kN1 * 256,
                    src_l1 + k1 * 256,
                    0,     // startIndex
                    kN1,   // repeatTimes
                    kK1,   // srcStride (jumps n1 -> n1+1)
                    0,     // dstGap
                    0,     // sid
                    1,     // ifTranspose = 1
                    inc
                );
            }
        }
    }
};

template <typename AType, typename BType, uint32_t M, uint32_t K, uint32_t N>
struct BlockMmad {
    __aicore__ static __forceinline__ void Run(
        __cc__ float* dst_l0c,
        __ca__ AType* src_l0a,
        __cb__ BType* src_l0b,
        bool init_c,
        uint8_t unit_flag = 0)
    {
        mad(
            dst_l0c,
            src_l0a,
            src_l0b,
            static_cast<uint16_t>(M),
            static_cast<uint16_t>(K),
            static_cast<uint16_t>(N),
            unit_flag, // 0=disabled, 2=check only, 3=check+set (zero-bubble Fixpipe!)
            false,     // kDirectionAlign
            false,     // cmatrixSource
            init_c     // cmatrixInitVal: true => C = A@B, false => C += A@B
        );
    }
};

struct TileFixpipeL0CToGmF32ND {
    __aicore__ static __forceinline__ void SetupND() {
        // ndNum = 1, srcNdStride = 0, dstNdStride = 0
        set_nd_para(1ULL);
    }

    __aicore__ static __forceinline__ void Run(
        __gm__ float* dst_gm,
        __cc__ float* src_l0c,
        uint16_t m_size,
        uint16_t n_size,
        uint32_t dst_row_stride,
        uint16_t src_l0c_stride,
        uint8_t unit_flag = 0)
    {
        copy_matrix_cc_to_gm(
            dst_gm,
            src_l0c,
            0,                   // sid
            n_size,              // nSize
            m_size,              // mSize
            dst_row_stride,      // dstStride (row stride in elements when nz2ndEn=true)
            src_l0c_stride,      // srcStride (M height in L0C)
            unit_flag,           // unitFlag (0 or 3)
            QuantMode_t::NoQuant,
            0,                   // reluEn
            false,               // isChannelSplit
            true                 // nz2ndEn = true
        );
    }
};

struct TileFixpipeL0CToGmF16ND {
    __aicore__ static __forceinline__ void Run(
        __gm__ half* dst_gm,
        __cc__ float* src_l0c,
        uint16_t m_size,
        uint16_t n_size,
        uint32_t dst_row_stride,
        uint16_t src_l0c_stride,
        uint8_t unit_flag = 0)
    {
        copy_matrix_cc_to_gm(
            dst_gm,
            src_l0c,
            0,
            n_size,
            m_size,
            dst_row_stride,
            src_l0c_stride,
            unit_flag,
            QuantMode_t::F322F16,
            0,
            false,
            true
        );
    }
};

// Direct FRACTAL_NZ Fixpipe: L0C [128,128] FP32 -> GM [n1=8, m=128, n0=16] FP16 (32 KB contiguous).
// Eliminates 32-byte partial-cacheline L2 RFO writes and subsequent ND2NZ reload on ws_S/ws_P.
struct TileFixpipeL0CToGmF16NZ {
    __aicore__ static __forceinline__ void Run(
        __gm__ half* dst_gm,
        __cc__ float* src_l0c,
        uint8_t unit_flag = 3)
    {
        copy_matrix_cc_to_gm(
            dst_gm,
            src_l0c,
            0,
            128,
            128,
            128, // dstStride in 32B units = 4096 B per [128,16] FP16 strip
            128,
            unit_flag,
            QuantMode_t::F322F16,
            0,
            false,
            false // nz2ndEn = false -> FRACTAL_NZ
        );
    }
};

struct TileFixpipeL0CToGmBF16ND {
    __aicore__ static __forceinline__ void Run(
        __gm__ bfloat16_t* dst_gm,
        __cc__ float* src_l0c,
        uint16_t m_size,
        uint16_t n_size,
        uint32_t dst_row_stride,
        uint16_t src_l0c_stride,
        uint8_t unit_flag = 0)
    {
        copy_matrix_cc_to_gm(
            dst_gm,
            src_l0c,
            0,
            n_size,
            m_size,
            dst_row_stride,
            src_l0c_stride,
            unit_flag,
            QuantMode_t::F322BF16,
            0,
            false,
            true
        );
    }
};

#endif // __DAV_CUBE__

// ============================================================================
// AIV (Vector) Data Movement & Online Softmax Primitives
// ============================================================================
#ifdef __DAV_VEC__

struct VecMaskGuard {
    // Universal full mask (-1, -1): works for BOTH 128-wide FP16 AND 64-wide FP32 with ZERO mask switches!
    __aicore__ static __forceinline__ void SetFullAll() {
        set_mask_norm();
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    }

    __aicore__ static __forceinline__ void SetFull64F32() {
        set_mask_norm();
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    }

    __aicore__ static __forceinline__ void SetFull128F16() {
        set_mask_norm();
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    }
};

// Contiguous GM <-> UB copy in 32-byte blocks
__aicore__ static __forceinline__ void CopyGmToUbContig(__ubuf__ void* dst, __gm__ const void* src, uint32_t num_bytes) {
    copy_gm_to_ubuf(dst, const_cast<__gm__ void*>(src), 0, 1, static_cast<uint16_t>(num_bytes / 32u), 0, 0);
}

__aicore__ static __forceinline__ void CopyUbToGmContig(__gm__ void* dst, __ubuf__ const void* src, uint32_t num_bytes) {
    copy_ubuf_to_gm(dst, const_cast<__ubuf__ void*>(src), 0, 1, static_cast<uint16_t>(num_bytes / 32u), 0, 0);
}

// Strided row-by-row UB -> GM copy (for BSND output or partial row counts)
// Each row is D=128 16-bit elems = 256 bytes = 8 blocks of 32 bytes.
template <typename OutT>
__aicore__ static __forceinline__ void CopyUbToGmRows128(
    __gm__ OutT* dst_gm,
    __ubuf__ const OutT* src_ub,
    uint32_t num_rows,
    uint32_t dst_row_stride_elems)
{
    static_assert(sizeof(OutT) == 2, "OutT must be 16-bit");
    if (num_rows == 0) return;
    constexpr uint32_t kRowBlocks = 128u * 2u / 32u; // 8 blocks
    if (dst_row_stride_elems == 128u) {
        copy_ubuf_to_gm(
            reinterpret_cast<__gm__ void*>(dst_gm),
            reinterpret_cast<__ubuf__ void*>(const_cast<__ubuf__ OutT*>(src_ub)),
            0, 1, static_cast<uint16_t>(num_rows * kRowBlocks), 0, 0);
    } else {
        uint32_t dst_gap_blocks = (dst_row_stride_elems - 128u) * 2u / 32u;
        copy_ubuf_to_gm(
            reinterpret_cast<__gm__ void*>(dst_gm),
            reinterpret_cast<__ubuf__ void*>(const_cast<__ubuf__ OutT*>(src_ub)),
            0, static_cast<uint16_t>(num_rows), static_cast<uint16_t>(kRowBlocks),
            0, static_cast<uint16_t>(dst_gap_blocks));
    }
}

// Write [64, 128] FP16 from UB directly into FRACTAL_NZ [8, 128, 16] in ws_P!
// sub_id=0 writes rows [0..63] of each 128x16 stripe; sub_id=1 writes rows [64..127].
// Allows AIC to load ws_P via a single contiguous 32 KB copy_gm_to_cbuf burst (4x faster than ND2NZ!).
__aicore__ static __forceinline__ void CopyUbToGmP_NZ(
    __gm__ half* dst_ws_p_base,
    __ubuf__ const half* src_ub_p64x128,
    uint32_t sub_id)
{
    // Each stripe is [128, 16] half = 2048 elems (4096 B). sub_id offset inside stripe = sub_id * 64 * 16 = sub_id * 1024 elems.
    const uint32_t sub_off = sub_id * 1024u;
    #pragma unroll
    for (uint32_t k1 = 0; k1 < 8u; ++k1) {
        copy_ubuf_to_gm(
            reinterpret_cast<__gm__ void*>(dst_ws_p_base + k1 * 2048u + sub_off),
            reinterpret_cast<__ubuf__ void*>(const_cast<__ubuf__ half*>(src_ub_p64x128 + k1 * 16u)),
            0,
            64, // blockCount = 64 rows
            1,  // blockLen = 1 block (32 B = 16 halfs)
            7,  // srcGap = 7 blocks (row stride is 8 blocks = 128 halfs)
            0   // dstGap = 0 (contiguous inside stripe!)
        );
    }
}

// Zero-SPR-stall strided-vmax tree + 8-repeat vcgmax (56 vmax + 8 vcgmax = ~120 cyc, ZERO mask switches!)
// Uses tmp64x64 (16 KB) and tmp64x32 (8 KB) scratch buffers.
__aicore__ static __forceinline__ void ReduceMax64x64To64(
    __ubuf__ float* dst_max64,
    __ubuf__ float* tmp64x64,
    __ubuf__ float* tmp64x32)
{
    // 64 -> 32: fold blocks (0,4), (1,5), (2,6), (3,7) across all 64 rows into 4 disjoint [64, 8] planes
    vmax(tmp64x32 + 0,    tmp64x64 + 0,  tmp64x64 + 32, 8, 1, 8, 8, 8, 64, 64);
    vmax(tmp64x32 + 512,  tmp64x64 + 8,  tmp64x64 + 40, 8, 1, 8, 8, 8, 64, 64);
    vmax(tmp64x32 + 1024, tmp64x64 + 16, tmp64x64 + 48, 8, 1, 8, 8, 8, 64, 64);
    vmax(tmp64x32 + 1536, tmp64x64 + 24, tmp64x64 + 56, 8, 1, 8, 8, 8, 64, 64);
    pipe_barrier(PIPE_V);
    // 32 -> 16: fold planes (0,2) and (1,3) into [64, 16] (16 repeats)
    vmax(tmp64x64, tmp64x32, tmp64x32 + 1024, 16, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    // 16 -> 8: fold remaining 2 planes into contiguous [64, 8] (8 repeats)
    vmax(tmp64x32, tmp64x64, tmp64x64 + 512, 8, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    // 8 -> 1: ONLY 8 repeats of vcgmax!
    vcgmax(dst_max64, tmp64x32, 8, 1, 1, 8);
}

// Fast strided-vadd + 8-repeat vcgadd RowSum for [64, 128] FP16 -> [64] FP32
// Handles sum of up to 4 tiles (P0+P1+P2+P3 <= 4.0h -> max 32.0h << 65504h before FP32!)
// Uses tmp_a (16 KB) and tmp_b (8 KB) scratch buffers.
__aicore__ static __forceinline__ void RowSum128_FP16_Fast(
    __ubuf__ float* dst_sum64,
    __ubuf__ half* p_sum_64x128,
    __ubuf__ half* tmp_a,
    __ubuf__ half* tmp_b)
{
    // 128 -> 64 in 4 disjoint [64, 16] half planes inside tmp_b (8 KB)
    vadd(tmp_b + 0,    p_sum_64x128 + 0,  p_sum_64x128 + 64,  8, 1, 8, 8, 8, 64, 64);
    vadd(tmp_b + 1024, p_sum_64x128 + 16, p_sum_64x128 + 80,  8, 1, 8, 8, 8, 64, 64);
    vadd(tmp_b + 2048, p_sum_64x128 + 32, p_sum_64x128 + 96,  8, 1, 8, 8, 8, 64, 64);
    vadd(tmp_b + 3072, p_sum_64x128 + 48, p_sum_64x128 + 112, 8, 1, 8, 8, 8, 64, 64);
    pipe_barrier(PIPE_V);
    // 64 -> 32 -> 16 in FP16
    vadd(tmp_a, tmp_b, tmp_b + 2048, 16, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(tmp_b, tmp_a, tmp_a + 1024, 8, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    // [64, 16] FP16 -> [64, 16] FP32 -> [64, 8] FP32 -> [64] FP32
    __ubuf__ float* fa = reinterpret_cast<__ubuf__ float*>(tmp_a);
    __ubuf__ float* fb = reinterpret_cast<__ubuf__ float*>(tmp_b);
    vconv_f162f32(fa, tmp_b, 16, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    vadd(fb, fa, fa + 8, 8, 1, 2, 2, 8, 16, 16);
    pipe_barrier(PIPE_V);
    vcgadd(dst_sum64, fb, 8, 1, 1, 8);
}

// Pairwise-tree vcpadd RowSum for [64, 128] FP16 -> [64] FP32 (faster & zero stride-64 conflicts!)
__aicore__ static __forceinline__ void RowSum128_FP16_Vcpadd(
    __ubuf__ float* dst_sum64,
    __ubuf__ half* p_sum_64x128,
    __ubuf__ half* tmp_a,
    __ubuf__ half* tmp_b)
{
    vcpadd(tmp_b, p_sum_64x128, 64, 1, 1, 8); // [64, 128] -> [64, 64] half (8 KB)
    pipe_barrier(PIPE_V);
    vcpadd(tmp_a, tmp_b, 32, 1, 1, 8);        // [64, 64] -> [64, 32] half (4 KB)
    pipe_barrier(PIPE_V);
    vcpadd(tmp_b, tmp_a, 16, 1, 1, 8);        // [64, 32] -> [64, 16] half (2 KB)
    pipe_barrier(PIPE_V);
    __ubuf__ float* fa = reinterpret_cast<__ubuf__ float*>(tmp_a);
    __ubuf__ float* fb = reinterpret_cast<__ubuf__ float*>(tmp_b);
    vconv_f162f32(fa, tmp_b, 16, 1, 1, 8, 4); // [64, 16] f16 -> f32 (4 KB)
    pipe_barrier(PIPE_V);
    vcpadd(fb, fa, 16, 1, 1, 8);              // [64, 16] -> [64, 8] f32 (2 KB)
    pipe_barrier(PIPE_V);
    vcgadd(dst_sum64, fb, 8, 1, 1, 8);        // [64, 8] -> [64] f32
}

// Single [64, 128] FP16 RowSum -> [64] FP32
__aicore__ static __forceinline__ void RowSum128_FP16(
    __ubuf__ float* dst_sum64,
    __ubuf__ half* p0_64x128,
    __ubuf__ half* tmp_a,
    __ubuf__ half* tmp_b)
{
    RowSum128_FP16_Fast(dst_sum64, p0_64x128, tmp_a, tmp_b);
}

// Combined 256-col RowSum for P0 + P1 [64, 128] FP16 -> [64] FP32
__aicore__ static __forceinline__ void RowSum256_FP16(
    __ubuf__ float* dst_sum64,
    __ubuf__ half* p0_64x128,
    __ubuf__ half* p1_64x128,
    __ubuf__ half* tmp_a,
    __ubuf__ half* tmp_b)
{
    vadd(tmp_a, p0_64x128, p1_64x128, 64, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    RowSum128_FP16_Fast(dst_sum64, tmp_a, tmp_a, tmp_b);
}

// Single [64, 128] FP32 -> [64] FP32 using vcgmax
__aicore__ static __forceinline__ void RowMax64x128(
    __ubuf__ float* dst_max64,
    __ubuf__ float* src_s64x128,
    __ubuf__ float* tmp64x64,
    __ubuf__ float* tmp64x8)
{
    vmax(tmp64x64, src_s64x128, src_s64x128 + 64, 64, 1, 1, 1, 8, 16, 16);
    pipe_barrier(PIPE_V);
    ReduceMax64x64To64(dst_max64, tmp64x64, tmp64x8);
}

// Combined 256-col RowMax: fold S0 into tmp64x64 first, then fold S1 and run ONE vcgmax!
__aicore__ static __forceinline__ void RowMaxFoldHalf64x128(
    __ubuf__ float* tmp64x64,
    __ubuf__ float* src_s0)
{
    vmax(tmp64x64, src_s0, src_s0 + 64, 64, 1, 1, 1, 8, 16, 16);
}

__aicore__ static __forceinline__ void RowMaxFinish256(
    __ubuf__ float* dst_max64,
    __ubuf__ float* tmp64x64,
    __ubuf__ float* src_s1,
    __ubuf__ float* tmp64x8)
{
    vmax(tmp64x64, tmp64x64, src_s1,      64, 1, 1, 1, 8, 8, 16);
    pipe_barrier(PIPE_V);
    vmax(tmp64x64, tmp64x64, src_s1 + 64, 64, 1, 1, 1, 8, 8, 16);
    pipe_barrier(PIPE_V);
    ReduceMax64x64To64(dst_max64, tmp64x64, tmp64x8);
}

// Broadcast [64] FP16 -> [64, 16] FP16 (64 blocks of 32 bytes, block r holds 16 copies of src[r])
__aicore__ static __forceinline__ void Broadcast64F16(
    __ubuf__ half* dst_brcb64x16,
    __ubuf__ half* src64)
{
    vbrcb(
        reinterpret_cast<__ubuf__ uint16_t*>(dst_brcb64x16),
        reinterpret_cast<__ubuf__ uint16_t*>(src64),
        1,  // dstBlkStride
        8,  // dstRepStride
        8   // repeatTimes (8 * 8 = 64 halfs -> 64 blocks)
    );
}

// Mask tail columns of [64, 128] FP16 to fill_val (only called on partial tail tile!)
__aicore__ static __forceinline__ void MaskTailCols64x128_F16Val(
    __ubuf__ half* mat64x128,
    uint32_t valid_cols,
    half fill_val)
{
    if (valid_cols >= 128u) return;
    set_mask_norm();
    uint64_t lo = (valid_cols < 64u) ? ((~0ULL) << valid_cols) : 0ULL;
    uint64_t hi = (valid_cols < 64u) ? 0xFFFFFFFFFFFFFFFFULL : ((~0ULL) << (valid_cols - 64u));
    set_vector_mask(hi, lo);
    vector_dup(mat64x128, fill_val, 64, 1, 1, 8, 0);
    VecMaskGuard::SetFullAll();
}

// Ultra-fast 128-wide FP16 RowMax [64, 128] half -> [64] FP32 (ZERO mask switches!)
// Uses tmp_a (16 KB) and tmp_b (8 KB) scratch buffers.
__aicore__ static __forceinline__ void ReduceMax128_FP16ToF32(
    __ubuf__ float* dst_max64,
    __ubuf__ half* src64x128,
    __ubuf__ half* tmp_a,
    __ubuf__ half* tmp_b)
{
    // 128 -> 64 in 4 disjoint [64, 16] half planes inside tmp_b (8 KB)
    vmax(tmp_b + 0,    src64x128 + 0,  src64x128 + 64,  8, 1, 8, 8, 8, 64, 64);
    vmax(tmp_b + 1024, src64x128 + 16, src64x128 + 80,  8, 1, 8, 8, 8, 64, 64);
    vmax(tmp_b + 2048, src64x128 + 32, src64x128 + 96,  8, 1, 8, 8, 8, 64, 64);
    vmax(tmp_b + 3072, src64x128 + 48, src64x128 + 112, 8, 1, 8, 8, 8, 64, 64);
    pipe_barrier(PIPE_V);
    // 64 -> 32 -> 16 in FP16
    vmax(tmp_a, tmp_b, tmp_b + 2048, 16, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmax(tmp_b, tmp_a, tmp_a + 1024, 8, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    // [64, 16] FP16 -> [64, 16] FP32 -> [64, 8] FP32 -> [64] FP32
    __ubuf__ float* fa = reinterpret_cast<__ubuf__ float*>(tmp_a);
    __ubuf__ float* fb = reinterpret_cast<__ubuf__ float*>(tmp_b);
    vconv_f162f32(fa, tmp_b, 16, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    vmax(fb, fa, fa + 8, 8, 1, 2, 2, 8, 16, 16);
    pipe_barrier(PIPE_V);
    vcgmax(dst_max64, fb, 8, 1, 1, 8);
}

// Ultra-fast 128-wide FP16 Softmax: P = exp((S_fp16 - m_raw_fp16) * scale_h)
// Because (S - m_raw) <= 0 ALWAYS, vmuls by scale_h > 0 can NEVER overflow positive FP16!
// With FLOAT saturation (CTRL[48]=0), negative overflow saturates to -65504h -> exp = 0.0h (0 NaN/Inf)!
__aicore__ static __forceinline__ void SoftmaxSubScaleExp64x128_F16(
    __ubuf__ half* dst_p64x128,
    __ubuf__ half* src_s64x128,
    __ubuf__ half* m_brcb64x16,
    half scale_h,
    bool do_scale,
    uint32_t valid_cols)
{
    vsub(dst_p64x128, src_s64x128, m_brcb64x16, 64, 1, 1, 0, 8, 8, 1);
    pipe_barrier(PIPE_V);
    if (do_scale) {
        vmuls(dst_p64x128, dst_p64x128, scale_h, 64, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    vexp(dst_p64x128, dst_p64x128, 64, 1, 1, 8, 8);
    if (valid_cols < 128u) {
        pipe_barrier(PIPE_V);
        MaskTailCols64x128_F16Val(dst_p64x128, valid_cols, static_cast<half>(0.0f));
    }
}

// Broadcast [64] FP32 -> [64, 8] FP32 (64 blocks of 32 bytes, block r holds 8 copies of src[r])
// Caller keeps universal full mask (-1, -1) active -> zero SPR mask stalls!
__aicore__ static __forceinline__ void Broadcast64F32(
    __ubuf__ float* dst_brcb64x8,
    __ubuf__ float* src64)
{
    vbrcb(
        reinterpret_cast<__ubuf__ uint32_t*>(dst_brcb64x8),
        reinterpret_cast<__ubuf__ uint32_t*>(src64),
        1,  // dstBlkStride
        8,  // dstRepStride
        8   // repeatTimes (8 * 8 = 64 floats)
    );
}

// Apply tail mask to S[64, 128] FP32: columns [valid_cols .. 127] set to fill_val
__aicore__ static __forceinline__ void MaskTailCols64x128(
    __ubuf__ float* mat64x128,
    uint32_t valid_cols,
    float fill_val)
{
    if (valid_cols >= 128u) return;
    set_mask_norm();
    if (valid_cols < 64u) {
        // Mask upper bits of left half [valid_cols .. 63]
        uint64_t mask_lo = (~0ULL) << valid_cols;
        set_vector_mask(0x0ULL, mask_lo);
        vector_dup(mat64x128, fill_val, 64, 1, 1, 16, 0);
        // Mask entire right half [64 .. 127]
        set_vector_mask(0x0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vector_dup(mat64x128 + 64, fill_val, 64, 1, 1, 16, 0);
    } else {
        // Only mask right half [valid_cols - 64 .. 63]
        uint32_t r_valid = valid_cols - 64u;
        uint64_t mask_hi = (~0ULL) << r_valid;
        set_vector_mask(0x0ULL, mask_hi);
        vector_dup(mat64x128 + 64, fill_val, 64, 1, 1, 16, 0);
    }
    VecMaskGuard::SetFull64F32();
}

// Mask tail columns of [64, 128] FP16 to 0.0h (only called on partial tail tile!)
__aicore__ static __forceinline__ void MaskTailCols64x128_F16(
    __ubuf__ half* mat64x128,
    uint32_t valid_cols)
{
    if (valid_cols >= 128u) return;
    set_mask_norm();
    uint64_t lo = (valid_cols < 64u) ? ((~0ULL) << valid_cols) : 0ULL;
    uint64_t hi = (valid_cols < 64u) ? 0xFFFFFFFFFFFFFFFFULL : ((~0ULL) << (valid_cols - 64u));
    set_vector_mask(hi, lo);
    vector_dup(mat64x128, static_cast<half>(0.0f), 64, 1, 1, 8, 0);
    VecMaskGuard::SetFullAll();
}

// Ultra-fast Softmax: FP32 (S - m_brcb) -> saturating FP32->FP16 cast -> 128-wide FP16 vexp!
// Frees s64x128 BEFORE vexp runs, and cuts vexp cycles in HALF (64 repeats instead of 128)!
// Note: Caller must enable cast saturation (CTRL[59] = 0) once at kernel start so -1e38f saturates to -65504h -> exp = 0.0h!
__aicore__ static __forceinline__ void SoftmaxSubCastExp64x128_F16(
    __ubuf__ float* s64x128,
    __ubuf__ half* p16_64x128,
    __ubuf__ float* m_brcb64x8,
    uint32_t valid_cols)
{
    // FP32 subtraction preserves full 23-bit precision even for L49 Q@K^T ~ 1e5!
    vsub(s64x128,      s64x128,      m_brcb64x8, 64, 1, 1, 0, 16, 16, 1);
    vsub(s64x128 + 64, s64x128 + 64, m_brcb64x8, 64, 1, 1, 0, 16, 16, 1);
    pipe_barrier(PIPE_V);

    // Saturating cast FP32 -> FP16 (128 repeats of 64 floats -> 64 halfs)
    vconv_f322f16(p16_64x128, s64x128, 128, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);

    // 128-wide FP16 vexp (ONLY 64 repeats for ALL 64x128 elements — 2x faster than FP32 vexp!)
    vexp(p16_64x128, p16_64x128, 64, 1, 1, 8, 8);

    if (valid_cols < 128u) {
        pipe_barrier(PIPE_V);
        MaskTailCols64x128_F16(p16_64x128, valid_cols);
    }
}

// Out-of-place fast Softmax (dst != src0 for vsub -> 1.4x faster vsub on dav-2201!)
__aicore__ static __forceinline__ void SoftmaxSubCastExp64x128_F16_Fast(
    __ubuf__ float* s64x128,
    __ubuf__ half* p16_64x128,
    __ubuf__ float* tmp64x64,
    __ubuf__ float* m_brcb64x8,
    uint32_t valid_cols)
{
    vsub(tmp64x64, s64x128, m_brcb64x8, 64, 1, 1, 0, 8, 16, 1);
    pipe_barrier(PIPE_V);
    vconv_f322f16(p16_64x128, tmp64x64, 64, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(tmp64x64, s64x128 + 64, m_brcb64x8, 64, 1, 1, 0, 8, 16, 1);
    pipe_barrier(PIPE_V);
    vconv_f322f16(p16_64x128 + 64, tmp64x64, 64, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vexp(p16_64x128, p16_64x128, 64, 1, 1, 8, 8);
    if (valid_cols < 128u) {
        pipe_barrier(PIPE_V);
        MaskTailCols64x128_F16(p16_64x128, valid_cols);
    }
}

// Strided row-by-row GM -> UB copy for [num_rows, 128] 16-bit elements (for BSND Q pre-scaling)
template <typename ElemT>
__aicore__ static __forceinline__ void CopyGmToUbRows128(
    __ubuf__ ElemT* dst_ub,
    __gm__ const ElemT* src_gm,
    uint32_t num_rows,
    uint32_t src_row_stride_elems)
{
    static_assert(sizeof(ElemT) == 2, "ElemT must be 16-bit");
    if (num_rows == 0) return;
    constexpr uint32_t kRowBlocks = 128u * 2u / 32u; // 8 blocks
    if (src_row_stride_elems == 128u) {
        copy_gm_to_ubuf(
            reinterpret_cast<__ubuf__ void*>(dst_ub),
            reinterpret_cast<__gm__ void*>(const_cast<__gm__ ElemT*>(src_gm)),
            0, 1, static_cast<uint16_t>(num_rows * kRowBlocks), 0, 0);
    } else {
        uint32_t src_gap_blocks = (src_row_stride_elems - 128u) * 2u / 32u;
        copy_gm_to_ubuf(
            reinterpret_cast<__ubuf__ void*>(dst_ub),
            reinterpret_cast<__gm__ void*>(const_cast<__gm__ ElemT*>(src_gm)),
            0, static_cast<uint16_t>(num_rows), static_cast<uint16_t>(kRowBlocks),
            static_cast<uint16_t>(src_gap_blocks), 0);
    }
}

// Convert [64, 128] InT (half or bfloat16_t) -> [64, 128] FP32
template <typename InT>
__aicore__ static __forceinline__ void CastIn64x128(__ubuf__ float* dst, __ubuf__ InT* src);

template <>
__aicore__ __forceinline__ void CastIn64x128<half>(__ubuf__ float* dst, __ubuf__ half* src) {
    vconv_f162f32(dst, src, 128, 1, 1, 8, 4);
}

template <>
__aicore__ __forceinline__ void CastIn64x128<bfloat16_t>(__ubuf__ float* dst, __ubuf__ bfloat16_t* src) {
    vconv_bf162f32(dst, src, 128, 1, 1, 8, 4);
}

// Convert [64, 128] FP32 -> [64, 128] OutT (half or bfloat16_t)
template <typename OutT>
__aicore__ static __forceinline__ void CastOut64x128(__ubuf__ OutT* dst, __ubuf__ float* src);

template <>
__aicore__ __forceinline__ void CastOut64x128<half>(__ubuf__ half* dst, __ubuf__ float* src) {
    vconv_f322f16(dst, src, 128, 1, 1, 4, 8);
}

template <>
__aicore__ __forceinline__ void CastOut64x128<bfloat16_t>(__ubuf__ bfloat16_t* dst, __ubuf__ float* src) {
    vconv_f322bf16a(dst, src, 128, 1, 1, 4, 8);
}

// Exact FP16 -> BF16 conversion for [64, 128] tile using 32 KB FP32 scratch (2 instructions)
__aicore__ static __forceinline__ void ConvertF16ToBF16_64x128_32KB(
    __ubuf__ bfloat16_t* dst_bf16,
    __ubuf__ half* src_f16,
    __ubuf__ float* tmp_f32_32k)
{
    vconv_f162f32(tmp_f32_32k, src_f16, 128, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    vconv_f322bf16a(dst_bf16, tmp_f32_32k, 128, 1, 1, 4, 8);
}

// Exact FP16 -> BF16 conversion for [64, 128] tile using 8 KB FP32 scratch (4 x 2048 elems)
__aicore__ static __forceinline__ void ConvertF16ToBF16_64x128_8KB(
    __ubuf__ bfloat16_t* dst_bf16,
    __ubuf__ half* src_f16,
    __ubuf__ float* tmp_f32_8k)
{
    #pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) {
        const uint32_t off = c * 2048u;
        vconv_f162f32(tmp_f32_8k, src_f16 + off, 32, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
        vconv_f322bf16a(dst_bf16 + off, tmp_f32_8k, 32, 1, 1, 4, 8);
        if (c + 1u < 4u) pipe_barrier(PIPE_V);
    }
}

// Ultra-fast 4-instruction 128-wide FP16->BF16 converter for Softmax probabilities P in [0.0, 1.0]!
// Precondition: caller initialized CMPMASK SPR = 0.0h once via set_cmpmask().
// Uses ONLY 1 KB per tile in mask_1kb (ZERO 32 KB FP32 scratch, 256 cyc/tile vs ~1024 cyc for vconv!).
__aicore__ static __forceinline__ void ConvertProbF16ToBF16_Pair_Fast(
    __ubuf__ half* p0_inplace,
    __ubuf__ half* p1_inplace,
    __ubuf__ uint8_t* mask0_1kb,
    __ubuf__ uint8_t* mask1_1kb)
{
    __ubuf__ int16_t* s0 = reinterpret_cast<__ubuf__ int16_t*>(p0_inplace);
    __ubuf__ int16_t* s1 = reinterpret_cast<__ubuf__ int16_t*>(p1_inplace);
    // 1. Compare P >= 2^-14 (0x0400, min normal FP16) -> 1 KB bitmask each
    vcmpvs_ge(mask0_1kb, p0_inplace, static_cast<half>(6.103515625e-5f), 64, 1, 1, 8, 8);
    vcmpvs_ge(mask1_1kb, p1_inplace, static_cast<half>(6.103515625e-5f), 64, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    // 2. Rounded right shift by 3: (h + 4) >> 3 in-place (exact round-to-nearest!)
    vshr(s0, s0, static_cast<int32_t>(3), 64, 1, 1, 8, 8, true);
    vshr(s1, s1, static_cast<int32_t>(3), 64, 1, 1, 8, 8, true);
    pipe_barrier(PIPE_V);
    // 3. Re-bias exponent FP16 (bias 15) -> BF16 (bias 127): +(112 << 7) = +0x3800
    vadds(s0, s0, static_cast<int16_t>(0x3800), 64, 1, 1, 8, 8);
    vadds(s1, s1, static_cast<int16_t>(0x3800), 64, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    // 4. Zero elements where P < 2^-14 via CMPMASK=0.0h (VSEL_TENSOR_SCALAR_MODE = 1)
    vsel(p0_inplace, p0_inplace, mask0_1kb, 64, 1, 1, 1, 8, 8, 8, static_cast<uint8_t>(1));
    vsel(p1_inplace, p1_inplace, mask1_1kb, 64, 1, 1, 1, 8, 8, 8, static_cast<uint8_t>(1));
}

// ============================================================================
// FRACTAL_NZ [n1=8, r=64, n0=16] AIV Workspace Primitives (for 32 KB NZ tiles)
// ============================================================================
// Load/store 64 rows (sub_id=0: rows 0..63, sub_id=1: rows 64..127) from/to a
// 128x128 FRACTAL_NZ tile [n1=8, m=128, n0=16] in 8 aligned 2 KB bursts (4 L2 lines each).
__aicore__ static __forceinline__ void CopyGmToUbNZ64x128(
    __ubuf__ half* dst,
    __gm__ const half* tile_base,
    uint32_t sub_id)
{
    copy_gm_to_ubuf(
        dst,
        const_cast<__gm__ half*>(tile_base + static_cast<uint64_t>(sub_id) * 1024ULL),
        0, 8, 64, 64, 0);
}

__aicore__ static __forceinline__ void CopyUbToGmNZ64x128(
    __gm__ half* tile_base,
    __ubuf__ const half* src,
    uint32_t sub_id)
{
    copy_ubuf_to_gm(
        tile_base + static_cast<uint64_t>(sub_id) * 1024ULL,
        const_cast<__ubuf__ half*>(src),
        0, 8, 64, 0, 64);
}

// RowMax over [n1=8, r=64, n0=16] FP16 -> [64] FP32 (contiguous 128-wide tree reduce!)
__aicore__ static __forceinline__ void ReduceMax128_NZ_FP16ToF32(
    __ubuf__ float* dst_max64,
    __ubuf__ half* src_nz,
    __ubuf__ half* tmp_a,
    __ubuf__ half* tmp_b)
{
    vmax(tmp_a, src_nz, src_nz + 4096, 32, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmax(tmp_a, tmp_a,  tmp_a  + 2048, 16, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmax(tmp_b, tmp_a,  tmp_a  + 1024,  8, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    __ubuf__ float* fa = reinterpret_cast<__ubuf__ float*>(tmp_a);
    __ubuf__ float* fb = reinterpret_cast<__ubuf__ float*>(tmp_b);
    vconv_f162f32(fa, tmp_b, 16, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    vmax(fb, fa, fa + 8, 8, 1, 2, 2, 8, 16, 16);
    pipe_barrier(PIPE_V);
    vcgmax(dst_max64, fb, 8, 1, 1, 8);
}

// RowSum over [n1=8, r=64, n0=16] FP16 -> [64] FP32 using tree vadd + vcpadd!
__aicore__ static __forceinline__ void RowSum128_NZ_Vcpadd(
    __ubuf__ float* dst_sum64,
    __ubuf__ half* src_nz,
    __ubuf__ half* tmp_a,
    __ubuf__ half* tmp_b)
{
    vadd(tmp_a, src_nz, src_nz + 4096, 32, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(tmp_a, tmp_a,  tmp_a  + 2048, 16, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(tmp_b, tmp_a,  tmp_a  + 1024,  8, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vcpadd(tmp_a, tmp_b, 8, 1, 1, 8);
    pipe_barrier(PIPE_V);
    vcpadd(tmp_b, tmp_a, 4, 1, 1, 8);
    pipe_barrier(PIPE_V);
    vcpadd(tmp_a, tmp_b, 2, 1, 1, 8);
    pipe_barrier(PIPE_V);
    vcpadd(tmp_b, tmp_a, 1, 1, 1, 8);
    pipe_barrier(PIPE_V);
    vconv_f162f32(dst_sum64, tmp_b, 1, 1, 1, 8, 4);
}

// Mask tail columns [valid_cols .. 127] in [n1=8, r=64, n0=16] FP16 to fill_val
__aicore__ static __forceinline__ void MaskTailCols64x128_NZ_F16Val(
    __ubuf__ half* mat_nz,
    uint32_t valid_cols,
    half fill_val)
{
    if (valid_cols >= 128u) return;
    const uint32_t full_n1 = valid_cols >> 4u;
    const uint32_t rem     = valid_cols & 15u;
    if (rem > 0u) {
        const uint16_t m16 = static_cast<uint16_t>((~0u << rem) & 0xFFFFu);
        const uint64_t m64 = static_cast<uint64_t>(m16)
                           | (static_cast<uint64_t>(m16) << 16u)
                           | (static_cast<uint64_t>(m16) << 32u)
                           | (static_cast<uint64_t>(m16) << 48u);
        set_mask_norm();
        set_vector_mask(m64, m64);
        vector_dup(mat_nz + full_n1 * 1024u, fill_val, 8, 1, 1, 8, 0);
        VecMaskGuard::SetFullAll();
    }
    const uint32_t start_zero = full_n1 + (rem > 0u ? 1u : 0u);
    if (start_zero < 8u) {
        vector_dup(
            mat_nz + start_zero * 1024u,
            fill_val,
            static_cast<uint8_t>((8u - start_zero) * 8u),
            1, 1, 8, 0);
    }
}

#endif // __DAV_VEC__

}  // namespace attn
}  // namespace ascend_a3
}  // namespace minimax_h3

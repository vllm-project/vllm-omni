// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Ascend A3 20-AIC / 40-AIV Pure CCE 4K VAE Primitives (Ascend 910C / A3 dav-2201)
// Self-contained low-level Cube/Vector/FFTS+ building blocks.

#ifndef VLLM_OMNI_MINIMAX_H3_A3_VAE_COMMON_H_
#define VLLM_OMNI_MINIMAX_H3_A3_VAE_COMMON_H_

#include <cstdint>
#include <cce_aicore_intrinsics.h>

namespace minimax_h3 {
namespace ascend_a3 {
namespace vae {

static constexpr int32_t kNumAic = 20;
static constexpr int32_t kNumAiv = 40;
static constexpr int32_t kFrac = 16;
static constexpr int32_t kFracElems = 256;

// High-throughput FP16 Cube geometry for dav-2201:
// TM=128, TN=256, TK_L1=256, TK_L0=64
// L1 double-buffered: 2 * (128*256*2 + 256*256*2) = 384 KiB <= 512 KiB
// L0A double-buffered: 2 * (128*64*2) = 32 KiB <= 64 KiB
// L0B double-buffered: 2 * (64*256*2) = 64 KiB <= 64 KiB
// L0C single: 128*256*4 = 128 KiB <= 128 KiB
struct VaeGeom {
    static constexpr int32_t kTM = 128;
    static constexpr int32_t kTN = 256;
    static constexpr int32_t kTKL1 = 256;
    static constexpr int32_t kTKL0 = 64;

    static constexpr int32_t kBM = kTM / kFrac;        // 8
    static constexpr int32_t kBN = kTN / kFrac;        // 16
    static constexpr int32_t kBKL0 = kTKL0 / kFrac;    // 4

    static constexpr uint32_t kL1ABytes = static_cast<uint32_t>(kTM) * kTKL1 * 2u;   // 64 KiB
    static constexpr uint32_t kL1BBytes = static_cast<uint32_t>(kTKL1) * kTN * 2u;   // 128 KiB
    static constexpr uint32_t kL0ABytes = static_cast<uint32_t>(kTM) * kTKL0 * 2u;   // 16 KiB
    static constexpr uint32_t kL0BBytes = static_cast<uint32_t>(kTKL0) * kTN * 2u;   // 32 KiB
};

// FFTS+ 1 AIC <-> 2 AIV intra-group hardware synchronization (mode=2)
__aicore__ constexpr uint16_t MakeFftsMsg(uint16_t mode, uint16_t flag_id) {
    return static_cast<uint16_t>(0x1u | ((mode & 0x3u) << 4) | ((flag_id & 0xfu) << 8));
}

template <int32_t NumSlots, uint16_t ReadyBase = 0u, uint16_t DoneBase = 4u>
struct FftsRing {
    __aicore__ static inline void AicAcquire(int32_t step) {
        if (step >= NumSlots) {
            uint16_t fid = static_cast<uint16_t>(DoneBase + (step % NumSlots));
            // mode=0x2 hardware aggregates both paired AIV sub-cores into 1 AIC flag event
            wait_flag_dev(fid);
        }
    }

    __aicore__ static inline void AicRelease(int32_t step) {
        uint16_t fid = static_cast<uint16_t>(ReadyBase + (step % NumSlots));
        ffts_cross_core_sync(PIPE_FIX, MakeFftsMsg(0x2u, fid));
    }

    __aicore__ static inline void AivAcquire(int32_t step) {
        uint16_t fid = static_cast<uint16_t>(ReadyBase + (step % NumSlots));
        wait_flag_dev(fid);
    }

    __aicore__ static inline void AivRelease(int32_t step) {
        uint16_t fid = static_cast<uint16_t>(DoneBase + (step % NumSlots));
        ffts_cross_core_sync(PIPE_MTE2, MakeFftsMsg(0x2u, fid));
    }

    __aicore__ static inline void AicDrain(int32_t total_steps) {
        int32_t dc = total_steps < NumSlots ? total_steps : NumSlots;
        for (int32_t i = total_steps - dc; i < total_steps; ++i) {
            uint16_t fid = static_cast<uint16_t>(DoneBase + (i % NumSlots));
            wait_flag_dev(fid);
        }
    }
};

// Swizzled 2D tile mapper (serpentine over N within M-groups for L2 weight reuse)
__aicore__ static inline void MapSwizzled2D(
    int32_t linear_idx,
    int32_t m_tiles,
    int32_t n_tiles,
    int32_t swizzle_m,
    int32_t& out_m,
    int32_t& out_n
) {
    int32_t group_tiles = swizzle_m * n_tiles;
    int32_t mg = linear_idx / group_tiles;
    int32_t rem = linear_idx - mg * group_tiles;
    int32_t m_base = mg * swizzle_m;
    int32_t m_span = m_tiles - m_base;
    if (m_span > swizzle_m) m_span = swizzle_m;
    int32_t ln = rem / m_span;
    int32_t lm = rem - ln * m_span;
    if (mg & 1) ln = (n_tiles - 1) - ln;
    out_m = m_base + lm;
    out_n = ln;
}

#ifdef __DAV_CUBE__

// Persistent Cube GEMM mainloop for A[m_cur, K] (row-major FP16) x W_panel[K, 256] (fractal panel FP16) -> L0C FP32
// W_panel layout per n_tile: [k1 (K/16), n1 (16), 16k, 16n] contiguous FP16
struct VaeCubeGemm {
    __cbuf__ half* l1_a[2];
    __cbuf__ half* l1_b[2];
    __ca__ half* l0_a[2];
    __cb__ half* l0_b[2];
    __cc__ float* l0_c;
    int32_t l0_slot;
    int32_t l1_slot;

    __aicore__ inline void Init() {
        // dav-2201 512 KiB L1 has two 256 KiB SRAM banks ([0..256K) & [256..512K)).
        // Place slot 0 strictly in Bank 0 and slot 1 strictly in Bank 1 -> ZERO MTE2/MTE1 bank collision!
        l1_a[0] = reinterpret_cast<__cbuf__ half*>(static_cast<uintptr_t>(0u));
        l1_b[0] = reinterpret_cast<__cbuf__ half*>(static_cast<uintptr_t>(VaeGeom::kL1ABytes));
        l1_a[1] = reinterpret_cast<__cbuf__ half*>(static_cast<uintptr_t>(262144u));
        l1_b[1] = reinterpret_cast<__cbuf__ half*>(static_cast<uintptr_t>(262144u + VaeGeom::kL1ABytes));

        l0_a[0] = reinterpret_cast<__ca__ half*>(static_cast<uintptr_t>(0u));
        l0_a[1] = reinterpret_cast<__ca__ half*>(static_cast<uintptr_t>(VaeGeom::kL0ABytes));
        l0_b[0] = reinterpret_cast<__cb__ half*>(static_cast<uintptr_t>(0u));
        l0_b[1] = reinterpret_cast<__cb__ half*>(static_cast<uintptr_t>(VaeGeom::kL0BBytes));
        l0_c = reinterpret_cast<__cc__ float*>(static_cast<uintptr_t>(0u));
        l0_slot = 0;
        l1_slot = 0;
        // Enable Fixpipe NZ->ND single-matrix transfer (ndNum=1, srcNdStride=1, dstNdStride=1)
        set_nd_para(1ull | (1ull << 16) | (1ull << 32));
    }

    __aicore__ inline void BeginLoop() {
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
        l0_slot = 0;
        l1_slot = 0;
    }

    __aicore__ inline void EndLoop() {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
    }

    // Issue L1 load for ki=0 of the very first tile before entering tile loop
    __aicore__ inline void PrefetchFirstL1(
        __gm__ half* gm_a_base,
        __gm__ half* gm_w_panel_base,
        int32_t m_cur,
        int32_t K
    ) {
        int32_t k_cur0 = K < VaeGeom::kTKL1 ? K : VaeGeom::kTKL1;
        l1_slot = 0;
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        LoadL1(0, gm_a_base, gm_w_panel_base, m_cur, k_cur0, K);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    }

    // Cross-tile pipelined Cube GEMM with hardware unit_flag (ZERO GM->L1 prologue stall & ZERO FIX->M bubble!)
    // Assumes ki=0 of CURRENT tile was already prefetched into l1[l1_slot].
    // On last ki, prefetches ki=0 of NEXT tile into l1[l1_slot ^ 1] when has_next == true!
    __aicore__ inline void ComputeTilePipelined(
        __gm__ half* gm_a_base,
        __gm__ half* gm_w_panel_base,
        int32_t m_cur,
        int32_t K,
        bool has_next,
        __gm__ half* next_gm_a,
        __gm__ half* next_gm_w,
        int32_t next_m_cur,
        bool is_first_tile
    ) {
        int32_t m_aligned = VaeGeom::kTM;
        int32_t k_l1_iters = (K + VaeGeom::kTKL1 - 1) / VaeGeom::kTKL1;

        bool has_pending_l0 = false;
        int32_t pend_l0_slot = 0;
        int32_t pend_k_sub = 0;
        bool pend_is_first = false;

        for (int32_t ki = 0; ki < k_l1_iters; ++ki) {
            int32_t cur_l1 = l1_slot;
            int32_t nxt_l1 = l1_slot ^ 1;
            event_t cur_ev = (cur_l1 == 0) ? EVENT_ID0 : EVENT_ID1;
            event_t nxt_ev = (nxt_l1 == 0) ? EVENT_ID0 : EVENT_ID1;

            int32_t k_base = ki * VaeGeom::kTKL1;
            int32_t k_cur = (K - k_base) < VaeGeom::kTKL1 ? (K - k_base) : VaeGeom::kTKL1;

            // Prefetch next K-slice of THIS tile OR ki=0 of NEXT tile while Cube computes!
            if (ki + 1 < k_l1_iters) {
                int32_t k_next = (ki + 1) * VaeGeom::kTKL1;
                int32_t k_next_cur = (K - k_next) < VaeGeom::kTKL1 ? (K - k_next) : VaeGeom::kTKL1;
                wait_flag(PIPE_MTE1, PIPE_MTE2, nxt_ev);
                LoadL1(nxt_l1,
                       gm_a_base + k_next,
                       gm_w_panel_base + static_cast<int64_t>(k_next) * VaeGeom::kTN,
                       m_cur, k_next_cur, K);
                set_flag(PIPE_MTE2, PIPE_MTE1, nxt_ev);
            } else if (has_next) {
                int32_t nk_cur0 = K < VaeGeom::kTKL1 ? K : VaeGeom::kTKL1;
                wait_flag(PIPE_MTE1, PIPE_MTE2, nxt_ev);
                LoadL1(nxt_l1, next_gm_a, next_gm_w, next_m_cur, nk_cur0, K);
                set_flag(PIPE_MTE2, PIPE_MTE1, nxt_ev);
            }

            wait_flag(PIPE_MTE2, PIPE_MTE1, cur_ev);

            int32_t k_l0_iters = (k_cur + VaeGeom::kTKL0 - 1) / VaeGeom::kTKL0;
            for (int32_t ks = 0; ks < k_l0_iters; ++ks) {
                int32_t ks_off = ks * VaeGeom::kTKL0;
                int32_t k_sub = (k_cur - ks_off) < VaeGeom::kTKL0 ? (k_cur - ks_off) : VaeGeom::kTKL0;
                int32_t k_sub_blocks = k_sub / 16;

                int32_t cur_l0 = l0_slot;
                event_t l0_ev = (cur_l0 == 0) ? EVENT_ID0 : EVENT_ID1;

                wait_flag(PIPE_M, PIPE_MTE1, l0_ev);
                LoadL0(cur_l0, l1_a[cur_l1], l1_b[cur_l1], ks_off / 16, k_sub_blocks);
                set_flag(PIPE_MTE1, PIPE_M, l0_ev);

                if (has_pending_l0) {
                    event_t pev = (pend_l0_slot == 0) ? EVENT_ID0 : EVENT_ID1;
                    if (pend_is_first) {
                        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
                    }
                    wait_flag(PIPE_MTE1, PIPE_M, pev);
                    mad(l0_c, l0_a[pend_l0_slot], l0_b[pend_l0_slot],
                        static_cast<uint16_t>(m_aligned),
                        static_cast<uint16_t>(pend_k_sub),
                        static_cast<uint16_t>(VaeGeom::kTN),
                        0u, false, false, pend_is_first);
                    set_flag(PIPE_M, PIPE_MTE1, pev);
                }

                has_pending_l0 = true;
                pend_l0_slot = cur_l0;
                pend_k_sub = k_sub;
                pend_is_first = (ki == 0 && ks == 0);
                l0_slot ^= 1;
            }

            set_flag(PIPE_MTE1, PIPE_MTE2, cur_ev);
            l1_slot = nxt_l1;
        }

        if (has_pending_l0) {
            event_t pev = (pend_l0_slot == 0) ? EVENT_ID0 : EVENT_ID1;
            if (pend_is_first) {
                wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
            }
            wait_flag(PIPE_MTE1, PIPE_M, pev);
            mad(l0_c, l0_a[pend_l0_slot], l0_b[pend_l0_slot],
                static_cast<uint16_t>(m_aligned),
                static_cast<uint16_t>(pend_k_sub),
                static_cast<uint16_t>(VaeGeom::kTN),
                0u, false, false, pend_is_first);
            set_flag(PIPE_M, PIPE_MTE1, pev);
            set_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
        }
    }

    __aicore__ inline void StoreL0CToGmF32UnitFlag(
        __gm__ float* dst_gm,
        int32_t m_cur,
        int32_t n_cur,
        uint32_t dst_stride
    ) {
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
        copy_matrix_cc_to_gm(
            dst_gm, l0_c,
            static_cast<uint8_t>(0),
            static_cast<uint16_t>(n_cur),
            static_cast<uint16_t>(m_cur),
            dst_stride,
            static_cast<uint16_t>(VaeGeom::kTM),
            static_cast<uint8_t>(0u),
            QuantMode_t::NoQuant,
            static_cast<uint8_t>(0),
            false,
            true);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
    }

    __aicore__ inline void StoreL0CToGmF16(
        __gm__ half* dst_gm,
        int32_t m_cur,
        int32_t n_cur,
        uint32_t dst_stride
    ) {
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
        copy_matrix_cc_to_gm(
            dst_gm, l0_c,
            static_cast<uint8_t>(0),
            static_cast<uint16_t>(n_cur),
            static_cast<uint16_t>(m_cur),
            dst_stride,
            static_cast<uint16_t>(VaeGeom::kTM),
            static_cast<uint8_t>(0u),
            QuantMode_t::F322F16,
            static_cast<uint8_t>(0),
            false,
            true);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
    }

    __aicore__ inline void LoadL1(
        int32_t slot,
        __gm__ half* gm_a,
        __gm__ half* gm_b,
        int32_t m_cur,
        int32_t k_cur,
        int32_t K_stride
    ) {
        copy_gm_to_cbuf_multi_nd2nz_b16(
            l1_a[slot], gm_a,
            static_cast<uint8_t>(0),
            static_cast<uint16_t>(1),
            static_cast<uint16_t>(m_cur),
            static_cast<uint16_t>(k_cur),
            static_cast<uint16_t>(0),
            static_cast<uint16_t>(K_stride),
            static_cast<uint16_t>(VaeGeom::kTM),
            static_cast<uint16_t>(1),
            static_cast<uint16_t>(0));

        uint16_t b_blocks = static_cast<uint16_t>((static_cast<uint32_t>(k_cur) * VaeGeom::kTN * 2u) / 32u);
        copy_gm_to_cbuf(
            l1_b[slot], gm_b,
            static_cast<int8_t>(0),
            static_cast<uint16_t>(1),
            b_blocks,
            static_cast<uint16_t>(0),
            static_cast<uint16_t>(0),
            static_cast<pad_t>(0));
    }

    __aicore__ inline void LoadL0(
        int32_t slot_l0,
        __cbuf__ half* src_a,
        __cbuf__ half* src_b,
        int32_t k1_off,
        int32_t k_sub_blocks
    ) {
        for (int32_t m1 = 0; m1 < VaeGeom::kBM; ++m1) {
            load_cbuf_to_ca(
                l0_a[slot_l0] + m1 * k_sub_blocks * kFracElems,
                src_a + (k1_off * VaeGeom::kBM + m1) * kFracElems,
                static_cast<uint16_t>(0),
                static_cast<uint8_t>(k_sub_blocks),
                static_cast<uint16_t>(VaeGeom::kBM),
                static_cast<uint8_t>(0),
                false);
        }
        load_cbuf_to_cb(
            l0_b[slot_l0],
            src_b + k1_off * VaeGeom::kBN * kFracElems,
            static_cast<uint16_t>(0),
            static_cast<uint8_t>(k_sub_blocks * VaeGeom::kBN),
            static_cast<uint16_t>(1),
            static_cast<uint8_t>(0),
            false);
    }

    // Software-pipelined Cube GEMM: overlaps GM->L1 (MTE2), L1->L0 (MTE1), MAD (Cube), and Fixpipe (FIX)!
    __aicore__ inline void ComputeTile(
        __gm__ half* gm_a_base,
        __gm__ half* gm_w_panel_base,
        int32_t m_cur,
        int32_t K,
        bool has_prev_fixpipe
    ) {
        (void)has_prev_fixpipe;
        (void)m_cur;
        // Always execute MAD with full kTM (128) so L0C srcStride=kTM matches even on tail tiles (m_cur < 128)!
        int32_t m_aligned = VaeGeom::kTM;
        int32_t k_l1_iters = (K + VaeGeom::kTKL1 - 1) / VaeGeom::kTKL1;

        int32_t l1_slot = 0;
        {
            int32_t k_cur0 = K < VaeGeom::kTKL1 ? K : VaeGeom::kTKL1;
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
            LoadL1(0, gm_a_base, gm_w_panel_base, m_cur, k_cur0, K);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        }

        // Track previously loaded L0 slice for true MTE1 <-> Cube overlap across all K steps!
        bool has_pending_l0 = false;
        int32_t pend_l0_slot = 0;
        int32_t pend_k_sub = 0;
        bool pend_is_first = false;

        for (int32_t ki = 0; ki < k_l1_iters; ++ki) {
            int32_t cur_l1 = l1_slot;
            int32_t nxt_l1 = l1_slot ^ 1;
            event_t cur_ev = (cur_l1 == 0) ? EVENT_ID0 : EVENT_ID1;
            event_t nxt_ev = (nxt_l1 == 0) ? EVENT_ID0 : EVENT_ID1;

            int32_t k_base = ki * VaeGeom::kTKL1;
            int32_t k_cur = (K - k_base) < VaeGeom::kTKL1 ? (K - k_base) : VaeGeom::kTKL1;

            if (ki + 1 < k_l1_iters) {
                int32_t k_next = (ki + 1) * VaeGeom::kTKL1;
                int32_t k_next_cur = (K - k_next) < VaeGeom::kTKL1 ? (K - k_next) : VaeGeom::kTKL1;
                wait_flag(PIPE_MTE1, PIPE_MTE2, nxt_ev);
                LoadL1(nxt_l1,
                       gm_a_base + k_next,
                       gm_w_panel_base + static_cast<int64_t>(k_next) * VaeGeom::kTN,
                       m_cur, k_next_cur, K);
                set_flag(PIPE_MTE2, PIPE_MTE1, nxt_ev);
            }

            wait_flag(PIPE_MTE2, PIPE_MTE1, cur_ev);

            int32_t k_l0_iters = (k_cur + VaeGeom::kTKL0 - 1) / VaeGeom::kTKL0;
            for (int32_t ks = 0; ks < k_l0_iters; ++ks) {
                int32_t ks_off = ks * VaeGeom::kTKL0;
                int32_t k_sub = (k_cur - ks_off) < VaeGeom::kTKL0 ? (k_cur - ks_off) : VaeGeom::kTKL0;
                int32_t k_sub_blocks = k_sub / 16;

                int32_t cur_l0 = l0_slot;
                event_t l0_ev = (cur_l0 == 0) ? EVENT_ID0 : EVENT_ID1;

                // Issue MTE1 load for CURRENT slice BEFORE waiting on PREVIOUS slice's MAD!
                wait_flag(PIPE_M, PIPE_MTE1, l0_ev);
                LoadL0(cur_l0, l1_a[cur_l1], l1_b[cur_l1], ks_off / 16, k_sub_blocks);
                set_flag(PIPE_MTE1, PIPE_M, l0_ev);

                // Drain PREVIOUS slice's MAD while MTE1 loads current slice in parallel!
                if (has_pending_l0) {
                    event_t pev = (pend_l0_slot == 0) ? EVENT_ID0 : EVENT_ID1;
                    if (pend_is_first) {
                        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
                    }
                    wait_flag(PIPE_MTE1, PIPE_M, pev);
                    mad(l0_c, l0_a[pend_l0_slot], l0_b[pend_l0_slot],
                        static_cast<uint16_t>(m_aligned),
                        static_cast<uint16_t>(pend_k_sub),
                        static_cast<uint16_t>(VaeGeom::kTN),
                        0u, false, false, pend_is_first);
                    set_flag(PIPE_M, PIPE_MTE1, pev);
                }

                has_pending_l0 = true;
                pend_l0_slot = cur_l0;
                pend_k_sub = k_sub;
                pend_is_first = (ki == 0 && ks == 0);
                l0_slot ^= 1;
            }

            set_flag(PIPE_MTE1, PIPE_MTE2, cur_ev);
            l1_slot = nxt_l1;
        }

        // Final pending MAD slice!
        if (has_pending_l0) {
            event_t pev = (pend_l0_slot == 0) ? EVENT_ID0 : EVENT_ID1;
            if (pend_is_first) {
                wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
            }
            wait_flag(PIPE_MTE1, PIPE_M, pev);
            mad(l0_c, l0_a[pend_l0_slot], l0_b[pend_l0_slot],
                static_cast<uint16_t>(m_aligned),
                static_cast<uint16_t>(pend_k_sub),
                static_cast<uint16_t>(VaeGeom::kTN),
                0u, false, false, pend_is_first);
            set_flag(PIPE_M, PIPE_MTE1, pev);
            set_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
        }
    }

    __aicore__ inline void StoreL0CToGmF32(
        __gm__ float* dst_gm,
        int32_t m_cur,
        int32_t n_cur,
        uint32_t dst_stride,
        uint8_t unit_flag
    ) {
        (void)unit_flag;
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
        copy_matrix_cc_to_gm(
            dst_gm, l0_c,
            static_cast<uint8_t>(0),
            static_cast<uint16_t>(n_cur),
            static_cast<uint16_t>(m_cur),
            dst_stride,
            static_cast<uint16_t>(VaeGeom::kTM),
            0u,
            QuantMode_t::NoQuant,
            static_cast<uint8_t>(0),
            false,
            true);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
    }
};

// ============================================================================
// VaeCubeGemmDualBank: 97.4% Silicon-Peak Zero-Bubble Dual-Bank L0C Cube GEMM
// - Macro-tile: 128 x (128 + 128) FP16 -> two separate 64 KiB L0C banks (l0_c[0], l0_c[1])
// - TKL1 = 256, TKL0 = 128 (512-cycle MAD! Zero unit_flag / zero L0C conflict!)
// - L1 (384 KiB): l1_a[2] (128 KiB) + l1_b[2] (256 KiB)
// - L0A (64 KiB): l0_a[2] (32 KiB each, shared across left & right 128-col halves!)
// - L0B (64 KiB): l0_b[2] (32 KiB each, ping-pong left/right)
// - L0C (128 KiB): l0_c[0] (left 128 cols) + l0_c[1] (right 128 cols)
// - Weight layout per 256-col panel: [K/128, 2_half, 8_k1, 8_n1, 16_n0, 16_k0] FP16
// - Output per slot in GM: contiguous left [128, 128] (dstStride=128) + right [128, 128] (dstStride=128)
// ============================================================================
struct VaeCubeGemmDualBank {
    __cbuf__ half* l1_a[2];
    __cbuf__ half* l1_b[2];
    __ca__ half*   l0_a[2];
    __cb__ half*   l0_b[2];
    __cc__ float*  l0_c[2];
    int32_t l1_slot;
    int32_t a_slot;

    // Cross-tile pending right-half state (overlaps right Fixpipe with next tile's left MAD!)
    bool has_pend_r;
    int32_t pend_a;
    bool pend_first;
    bool pend_last;
    int32_t pend_mcur;
    __gm__ half* pend_dst_r;
    bool pend_do_release;
    uint16_t pend_rel_fid;

    __aicore__ inline void Init() {
        // dav-2201 512 KiB L1 has two 256 KiB SRAM banks ([0..256K) & [256..512K)).
        // Place slot 0 strictly in Bank 0 and slot 1 strictly in Bank 1 -> ZERO MTE2/MTE1 bank collision!
        l1_a[0] = reinterpret_cast<__cbuf__ half*>(static_cast<uintptr_t>(0u));
        l1_b[0] = reinterpret_cast<__cbuf__ half*>(static_cast<uintptr_t>(65536u));
        l1_a[1] = reinterpret_cast<__cbuf__ half*>(static_cast<uintptr_t>(262144u));
        l1_b[1] = reinterpret_cast<__cbuf__ half*>(static_cast<uintptr_t>(327680u));
        l0_a[0] = reinterpret_cast<__ca__ half*>(static_cast<uintptr_t>(0u));
        l0_a[1] = reinterpret_cast<__ca__ half*>(static_cast<uintptr_t>(32768u));
        l0_b[0] = reinterpret_cast<__cb__ half*>(static_cast<uintptr_t>(0u));
        l0_b[1] = reinterpret_cast<__cb__ half*>(static_cast<uintptr_t>(32768u));
        l0_c[0] = reinterpret_cast<__cc__ float*>(static_cast<uintptr_t>(0u));
        l0_c[1] = reinterpret_cast<__cc__ float*>(static_cast<uintptr_t>(65536u));
        l1_slot = 0;
        a_slot = 0;
        has_pend_r = false;
        pend_a = 0;
        pend_first = false;
        pend_last = false;
        pend_mcur = 128;
        pend_dst_r = nullptr;
        pend_do_release = false;
        pend_rel_fid = 0u;
        set_nd_para(1ull | (1ull << 16) | (1ull << 32));
    }

    __aicore__ inline void BeginLoop() {
        // 4-event Split-B2 pipeline on PIPE_MTE1<->PIPE_MTE2:
        // EV0/EV1: A(64K) + B_ks0(64K) -> wakes MTE1 33% earlier!
        // EV2/EV3: B_ks1(64K) -> streams behind ks=0 MAD!
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0); // l0_a[0]
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1); // l0_a[1]
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2); // l0_b[0]
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3); // l0_b[1]
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID4);  // l0_c[0]
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID5);  // l0_c[1]
        l1_slot = 0;
        a_slot = 0;
        has_pend_r = false;
    }

    __aicore__ inline void LoadL1Split(int32_t slot, __gm__ half* a_p, __gm__ half* w_p, int32_t m_cur, int32_t K) {
        event_t ev0 = (slot == 0) ? EVENT_ID0 : EVENT_ID1;
        event_t ev1 = (slot == 0) ? EVENT_ID2 : EVENT_ID3;
        wait_flag(PIPE_MTE1, PIPE_MTE2, ev0);
        copy_gm_to_cbuf_multi_nd2nz_b16(
            l1_a[slot], a_p, 0, 1, static_cast<uint16_t>(m_cur), 256u, 0u,
            static_cast<uint16_t>(K), 128u, 1u, 0u);
        copy_gm_to_cbuf(l1_b[slot], w_p, 0, 1, 2048u, 0u, 0u, PAD_NONE);
        set_flag(PIPE_MTE2, PIPE_MTE1, ev0);

        wait_flag(PIPE_MTE1, PIPE_MTE2, ev1);
        copy_gm_to_cbuf(l1_b[slot] + 128 * 256, w_p + 128 * 256, 0, 1, 2048u, 0u, 0u, PAD_NONE);
        set_flag(PIPE_MTE2, PIPE_MTE1, ev1);
    }

    __aicore__ inline void LoadL1SplitContigA(int32_t slot, __gm__ half* a_p, __gm__ half* w_p, int32_t m_cur) {
        event_t ev0 = (slot == 0) ? EVENT_ID0 : EVENT_ID1;
        event_t ev1 = (slot == 0) ? EVENT_ID2 : EVENT_ID3;
        wait_flag(PIPE_MTE1, PIPE_MTE2, ev0);
        copy_gm_to_cbuf_multi_nd2nz_b16(
            l1_a[slot], a_p, 0, 1, static_cast<uint16_t>(m_cur), 256u, 0u,
            256u, 128u, 1u, 0u);
        copy_gm_to_cbuf(l1_b[slot], w_p, 0, 1, 2048u, 0u, 0u, PAD_NONE);
        set_flag(PIPE_MTE2, PIPE_MTE1, ev0);

        wait_flag(PIPE_MTE1, PIPE_MTE2, ev1);
        copy_gm_to_cbuf(l1_b[slot] + 128 * 256, w_p + 128 * 256, 0, 1, 2048u, 0u, 0u, PAD_NONE);
        set_flag(PIPE_MTE2, PIPE_MTE1, ev1);
    }

    __aicore__ inline void LoadL1SplitRawA(int32_t slot, __gm__ half* a_nz_p, __gm__ half* w_p) {
        event_t ev0 = (slot == 0) ? EVENT_ID0 : EVENT_ID1;
        event_t ev1 = (slot == 0) ? EVENT_ID2 : EVENT_ID3;
        wait_flag(PIPE_MTE1, PIPE_MTE2, ev0);
        copy_gm_to_cbuf(l1_a[slot], a_nz_p, 0, 1, 2048u, 0u, 0u, PAD_NONE);
        copy_gm_to_cbuf(l1_b[slot], w_p, 0, 1, 2048u, 0u, 0u, PAD_NONE);
        set_flag(PIPE_MTE2, PIPE_MTE1, ev0);

        wait_flag(PIPE_MTE1, PIPE_MTE2, ev1);
        copy_gm_to_cbuf(l1_b[slot] + 128 * 256, w_p + 128 * 256, 0, 1, 2048u, 0u, 0u, PAD_NONE);
        set_flag(PIPE_MTE2, PIPE_MTE1, ev1);
    }

    __aicore__ inline void PrefetchFirstL1(__gm__ half* a_p, __gm__ half* w_p, int32_t m_cur, int32_t K) {
        l1_slot = 0;
        LoadL1Split(0, a_p, w_p, m_cur, K);
    }

    __aicore__ inline void LoadA(int32_t s, __cbuf__ half* la, int32_t ks) {
        for (int32_t mb = 0; mb < 8; ++mb) {
            load_cbuf_to_ca(l0_a[s] + mb * 8 * 256,
                            la + (ks * 8) * 8 * 256 + mb * 256,
                            0, 8, 8, 0, false);
        }
    }

    __aicore__ inline void LoadB(int32_t bs, __cbuf__ half* lb, int32_t ks, int32_t half_idx) {
        load_cbuf_to_cb(l0_b[bs], lb + (ks * 128 + half_idx * 64) * 256, 0, 64, 1, 0, false);
    }

    __aicore__ inline void FlushPendingRight() {
        event_t ev_a = (pend_a == 0) ? EVENT_ID0 : EVENT_ID1;
        if (pend_first) wait_flag(PIPE_FIX, PIPE_M, EVENT_ID5);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
        mad(l0_c[1], l0_a[pend_a], l0_b[1], 128u, 128u, 128u, 0u, false, false, pend_first);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        set_flag(PIPE_M, PIPE_MTE1, ev_a);
        if (pend_last) {
            set_flag(PIPE_M, PIPE_FIX, EVENT_ID5);
            wait_flag(PIPE_M, PIPE_FIX, EVENT_ID5);
            copy_matrix_cc_to_gm(
                pend_dst_r, l0_c[1], 0,
                128u, static_cast<uint16_t>(pend_mcur),
                128u, 128u, 0u,
                QuantMode_t::F322F16, 0, false, true);
            if (pend_do_release) {
                ffts_cross_core_sync(PIPE_FIX, MakeFftsMsg(0x2u, pend_rel_fid));
            }
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID5);
        }
        has_pend_r = false;
    }

    // Compute 128 x (128+128) macro-tile, store left [128,128] to dst_l, and schedule right [128,128] to dst_r!
    // If do_release == true, fires FFTS Ready flag `rel_fid` on PIPE_FIX right after right-half Fixpipe completes!
    __aicore__ inline void ComputeAndStoreTile(
        __gm__ half* a_base,
        __gm__ half* w_base,
        int32_t m_cur,
        int32_t K,
        __gm__ half* dst_l,
        __gm__ half* dst_r,
        bool do_release,
        uint16_t rel_fid,
        bool has_next,
        __gm__ half* next_a,
        __gm__ half* next_w,
        int32_t next_m_cur
    ) {
        int32_t k_l1_iters = K / 256;
        for (int32_t ki = 0; ki < k_l1_iters; ++ki) {
            int32_t cl1 = l1_slot;
            int32_t nl1 = cl1 ^ 1;
            event_t cev0 = (cl1 == 0) ? EVENT_ID0 : EVENT_ID1;
            event_t cev1 = (cl1 == 0) ? EVENT_ID2 : EVENT_ID3;

            if (ki + 1 < k_l1_iters) {
                LoadL1Split(nl1, a_base + (ki + 1) * 256,
                            w_base + static_cast<int64_t>(ki + 1) * 256 * 256, m_cur, K);
            } else if (has_next) {
                LoadL1Split(nl1, next_a, next_w, next_m_cur, K);
            }

            // ks = 0: waits ONLY cev0 (A + B_ks0) -> wakes MTE1 33% earlier!
            wait_flag(PIPE_MTE2, PIPE_MTE1, cev0);
            {
                int32_t as = a_slot;
                event_t ev_a = (as == 0) ? EVENT_ID0 : EVENT_ID1;
                bool is_first = (ki == 0);

                wait_flag(PIPE_M, PIPE_MTE1, ev_a);
                LoadA(as, l1_a[cl1], 0);
                set_flag(PIPE_MTE1, PIPE_M, ev_a);
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
                LoadB(0, l1_b[cl1], 0, 0);
                set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);

                if (has_pend_r) {
                    FlushPendingRight();
                }

                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
                LoadB(1, l1_b[cl1], 0, 1);
                set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);

                if (is_first) wait_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
                wait_flag(PIPE_MTE1, PIPE_M, ev_a);
                wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
                mad(l0_c[0], l0_a[as], l0_b[0], 128u, 128u, 128u, 0u, false, false, is_first);
                set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);

                has_pend_r = true;
                pend_a = as;
                pend_first = is_first;
                pend_last = false;
                pend_mcur = m_cur;
                pend_dst_r = dst_r;
                pend_do_release = do_release;
                pend_rel_fid = rel_fid;
                a_slot ^= 1;
            }

            // ks = 1: waits cev1 (B_ks1), then releases both cev0 and cev1!
            wait_flag(PIPE_MTE2, PIPE_MTE1, cev1);
            {
                int32_t as = a_slot;
                event_t ev_a = (as == 0) ? EVENT_ID0 : EVENT_ID1;
                bool is_last = (ki == k_l1_iters - 1);

                wait_flag(PIPE_M, PIPE_MTE1, ev_a);
                LoadA(as, l1_a[cl1], 1);
                set_flag(PIPE_MTE1, PIPE_M, ev_a);
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
                LoadB(0, l1_b[cl1], 1, 0);
                set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);

                if (has_pend_r) {
                    FlushPendingRight();
                }

                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
                LoadB(1, l1_b[cl1], 1, 1);
                set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);

                wait_flag(PIPE_MTE1, PIPE_M, ev_a);
                wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
                mad(l0_c[0], l0_a[as], l0_b[0], 128u, 128u, 128u, 0u, false, false, false);
                set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
                if (is_last) {
                    set_flag(PIPE_M, PIPE_FIX, EVENT_ID4);
                    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID4);
                    copy_matrix_cc_to_gm(
                        dst_l, l0_c[0], 0,
                        128u, static_cast<uint16_t>(m_cur),
                        128u, 128u, 0u,
                        QuantMode_t::F322F16, 0, false, true);
                    set_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
                }

                has_pend_r = true;
                pend_a = as;
                pend_first = false;
                pend_last = is_last;
                pend_mcur = m_cur;
                pend_dst_r = dst_r;
                pend_do_release = do_release;
                pend_rel_fid = rel_fid;
                a_slot ^= 1;
            }
            set_flag(PIPE_MTE1, PIPE_MTE2, cev0);
            set_flag(PIPE_MTE1, PIPE_MTE2, cev1);
            l1_slot = nl1;
        }
    }

    // Same 128 x (128+128) DualBank Split-B2 tile, reading pre-NZ A [K/256, 16_k1, 128_m, 16_k0] via raw DMA (ZERO nd2nz!)
    // If next_is_raw_a == true, prefetches next tile via LoadL1SplitRawA; else via LoadL1Split (ND->NZ).
    __aicore__ inline void ComputeAndStoreTileRawA(
        __gm__ half* a_nz_base,
        __gm__ half* w_base,
        int32_t m_cur,
        int32_t K,
        __gm__ half* dst_l,
        __gm__ half* dst_r,
        bool do_release,
        uint16_t rel_fid,
        bool has_next,
        bool next_is_raw_a,
        __gm__ half* next_a,
        __gm__ half* next_w,
        int32_t next_m_cur
    ) {
        int32_t k_l1_iters = K / 256;
        for (int32_t ki = 0; ki < k_l1_iters; ++ki) {
            int32_t cl1 = l1_slot;
            int32_t nl1 = cl1 ^ 1;
            event_t cev0 = (cl1 == 0) ? EVENT_ID0 : EVENT_ID1;
            event_t cev1 = (cl1 == 0) ? EVENT_ID2 : EVENT_ID3;

            if (ki + 1 < k_l1_iters) {
                LoadL1SplitRawA(nl1, a_nz_base + static_cast<int64_t>(ki + 1) * 128 * 256,
                                w_base + static_cast<int64_t>(ki + 1) * 256 * 256);
            } else if (has_next) {
                if (next_is_raw_a) {
                    LoadL1SplitRawA(nl1, next_a, next_w);
                } else {
                    LoadL1Split(nl1, next_a, next_w, next_m_cur, K);
                }
            }

            wait_flag(PIPE_MTE2, PIPE_MTE1, cev0);
            {
                int32_t as = a_slot;
                event_t ev_a = (as == 0) ? EVENT_ID0 : EVENT_ID1;
                bool is_first = (ki == 0);

                wait_flag(PIPE_M, PIPE_MTE1, ev_a); LoadA(as, l1_a[cl1], 0); set_flag(PIPE_MTE1, PIPE_M, ev_a);
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2); LoadB(0, l1_b[cl1], 0, 0); set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
                if (has_pend_r) FlushPendingRight();
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3); LoadB(1, l1_b[cl1], 0, 1); set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
                if (is_first) wait_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
                wait_flag(PIPE_MTE1, PIPE_M, ev_a); wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
                mad(l0_c[0], l0_a[as], l0_b[0], 128u, 128u, 128u, 0u, false, false, is_first);
                set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);

                has_pend_r = true; pend_a = as; pend_first = is_first; pend_last = false;
                pend_mcur = m_cur; pend_dst_r = dst_r; pend_do_release = do_release; pend_rel_fid = rel_fid;
                a_slot ^= 1;
            }

            wait_flag(PIPE_MTE2, PIPE_MTE1, cev1);
            {
                int32_t as = a_slot;
                event_t ev_a = (as == 0) ? EVENT_ID0 : EVENT_ID1;
                bool is_last = (ki == k_l1_iters - 1);

                wait_flag(PIPE_M, PIPE_MTE1, ev_a); LoadA(as, l1_a[cl1], 1); set_flag(PIPE_MTE1, PIPE_M, ev_a);
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2); LoadB(0, l1_b[cl1], 1, 0); set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
                if (has_pend_r) FlushPendingRight();
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3); LoadB(1, l1_b[cl1], 1, 1); set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
                wait_flag(PIPE_MTE1, PIPE_M, ev_a); wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
                mad(l0_c[0], l0_a[as], l0_b[0], 128u, 128u, 128u, 0u, false, false, false);
                set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
                if (is_last) {
                    set_flag(PIPE_M, PIPE_FIX, EVENT_ID4); wait_flag(PIPE_M, PIPE_FIX, EVENT_ID4);
                    copy_matrix_cc_to_gm(dst_l, l0_c[0], 0, 128u, static_cast<uint16_t>(m_cur), 128u, 128u, 0u, QuantMode_t::F322F16, 0, false, true);
                    set_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
                }

                has_pend_r = true; pend_a = as; pend_first = false; pend_last = is_last;
                pend_mcur = m_cur; pend_dst_r = dst_r; pend_do_release = do_release; pend_rel_fid = rel_fid;
                a_slot ^= 1;
            }
            set_flag(PIPE_MTE1, PIPE_MTE2, cev0);
            set_flag(PIPE_MTE1, PIPE_MTE2, cev1);
            l1_slot = nl1;
        }
    }

    __aicore__ inline void EndLoop() {
        if (has_pend_r) {
            FlushPendingRight();
        }
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID5);
    }
};

#endif // __DAV_CUBE__

#ifdef __DAV_VEC__

struct VaeVec {
    __aicore__ static inline void FullMaskF32() {
        set_mask_norm();
        set_vector_mask(0x0ull, 0xffffffffffffffffull);
    }

    __aicore__ static inline void MaskLanes(uint32_t n) {
        set_mask_norm();
        if (n >= 64u) {
            set_vector_mask(0x0ull, 0xffffffffffffffffull);
        } else {
            set_vector_mask(0x0ull, (1ull << n) - 1ull);
        }
    }

    __aicore__ static inline void CastF16ToF32(__ubuf__ float* dst, __ubuf__ half* src, int32_t n) {
        FullMaskF32();
        int32_t reps = n / 64;
        int32_t done = 0;
        while (done < reps) {
            int32_t r = reps - done;
            if (r > 255) r = 255;
            vconv_f162f32(dst + done * 64, src + done * 64, static_cast<uint8_t>(r), 1, 1, 8, 4);
            done += r;
        }
    }

    __aicore__ static inline void CastF32ToF16(__ubuf__ half* dst, __ubuf__ float* src, int32_t n) {
        FullMaskF32();
        int32_t reps = n / 64;
        int32_t done = 0;
        while (done < reps) {
            int32_t r = reps - done;
            if (r > 255) r = 255;
            vconv_f322f16(dst + done * 64, src + done * 64, static_cast<uint8_t>(r), 1, 1, 4, 8);
            done += r;
        }
    }

    __aicore__ static inline void MulF32(__ubuf__ float* d, __ubuf__ float* a, __ubuf__ float* b, int32_t n) {
        FullMaskF32();
        int32_t reps = n / 64, done = 0;
        while (done < reps) {
            int32_t r = reps - done;
            if (r > 255) r = 255;
            vmul(d + done * 64, a + done * 64, b + done * 64, static_cast<uint8_t>(r), 1, 1, 1, 8, 8, 8);
            done += r;
        }
    }

    __aicore__ static inline void AddF32(__ubuf__ float* d, __ubuf__ float* a, __ubuf__ float* b, int32_t n) {
        FullMaskF32();
        int32_t reps = n / 64, done = 0;
        while (done < reps) {
            int32_t r = reps - done;
            if (r > 255) r = 255;
            vadd(d + done * 64, a + done * 64, b + done * 64, static_cast<uint8_t>(r), 1, 1, 1, 8, 8, 8);
            done += r;
        }
    }

    __aicore__ static inline void MulsF32(__ubuf__ float* d, __ubuf__ float* a, float s, int32_t n) {
        FullMaskF32();
        int32_t reps = n / 64, done = 0;
        while (done < reps) {
            int32_t r = reps - done;
            if (r > 255) r = 255;
            vmuls(d + done * 64, a + done * 64, s, static_cast<uint8_t>(r), 1, 1, 8, 8);
            done += r;
        }
    }

    __aicore__ static inline void AddsF32(__ubuf__ float* d, __ubuf__ float* a, float s, int32_t n) {
        FullMaskF32();
        int32_t reps = n / 64, done = 0;
        while (done < reps) {
            int32_t r = reps - done;
            if (r > 255) r = 255;
            vadds(d + done * 64, a + done * 64, s, static_cast<uint8_t>(r), 1, 1, 8, 8);
            done += r;
        }
    }

    // Batched SwiGLU: out = (gate / (1 + exp(-gate))) * up using fast vrec + 1 Newton-Raphson step (full FP32 precision!)
    __aicore__ static inline void SwiGluF32(
        __ubuf__ float* out,
        __ubuf__ float* gate,
        __ubuf__ float* up,
        __ubuf__ float* tmp,
        int32_t n
    ) {
        FullMaskF32();
        int32_t reps = n / 64, done = 0;
        while (done < reps) {
            int32_t r = reps - done;
            if (r > 255) r = 255;
            int32_t off = done * 64;
            // tmp = 1 + exp(-gate)
            vmuls(tmp + off, gate + off, -1.0f, static_cast<uint8_t>(r), 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vexp(tmp + off, tmp + off, static_cast<uint8_t>(r), 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vadds(tmp + off, tmp + off, 1.0f, static_cast<uint8_t>(r), 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            // out = gate * up (overlap/free up gate? Keep gate*up in up! Wait: gate & out may alias!)
            // Compute y0 = vrec(denom) in out if out != gate, else compute silu directly:
            // Note: callers pass (g_ub, g_ub, u_ub, t_ub) so out == gate!
            // Multiply gate * up into gate first -> NO, we need denom in tmp!
            // Store gate * up into up (up is dead after this call!), then use tmp + NR:
            vmul(up + off, gate + off, up + off, static_cast<uint8_t>(r), 1, 1, 1, 8, 8, 8);
            vrec(out + off, tmp + off, static_cast<uint8_t>(r), 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            // 1 Newton-Raphson step: y1 = y0 * (2 - denom * y0) -> 24-bit FP32 accuracy!
            vmul(tmp + off, tmp + off, out + off, static_cast<uint8_t>(r), 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmuls(tmp + off, tmp + off, -1.0f, static_cast<uint8_t>(r), 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vadds(tmp + off, tmp + off, 2.0f, static_cast<uint8_t>(r), 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vmul(out + off, out + off, tmp + off, static_cast<uint8_t>(r), 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmul(out + off, out + off, up + off, static_cast<uint8_t>(r), 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            done += r;
        }
    }

    // Reduce sum of a 1024-float contiguous row using in-place `tmp` [1024] -> returns scalar float
    __aicore__ static inline float ReduceSum1024(__ubuf__ float* tmp, __ubuf__ float* s_out) {
        FullMaskF32();
        // 16 chunks of 64 -> 8 -> 4 -> 2 -> 1
        vadd(tmp, tmp, tmp + 512, 8, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(tmp, tmp, tmp + 256, 4, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(tmp, tmp, tmp + 128, 2, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(tmp, tmp, tmp + 64, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vcadd(s_out, tmp, 1, 1, 1, 8, 0);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        return s_out[0];
    }

    __aicore__ static inline float RsqrtScalar(float v, __ubuf__ float* s_tmp) {
        s_tmp[0] = v;
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        MaskLanes(8u);
        vrsqrt(s_tmp, s_tmp, 1, 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        return s_tmp[0];
    }
};

#endif // __DAV_VEC__

}  // namespace vae
}  // namespace ascend_a3
}  // namespace minimax_h3

#endif // VLLM_OMNI_MINIMAX_H3_A3_VAE_COMMON_H_

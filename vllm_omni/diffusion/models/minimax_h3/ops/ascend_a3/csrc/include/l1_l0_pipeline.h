// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

#ifndef VLLM_OMNI_MINIMAX_H3_A3_L1_L0_PIPELINE_H_
#define VLLM_OMNI_MINIMAX_H3_A3_L1_L0_PIPELINE_H_

#include <cstdint>
#include <cce_aicore_intrinsics.h>
#include "arch_traits.h"
#include "sync_pipe.h"

namespace minimax_h3 {
namespace ascend_a3 {
namespace cce {

#ifdef __DAV_CUBE__

// Double-buffered L1 ping-pong staging for A (ND->NZ) and B (contiguous fractal panel).
// Supports both FP16 (`half`) and BF16 (`bfloat16_t`) natively at 100% 910C Cube peak.
template <typename Geom, typename TIn = half>
struct L1PingPongPipe {
    static_assert(sizeof(TIn) == 2, "L1PingPongPipe supports 16-bit FP16/BF16 types");

    __cbuf__ TIn* a_buf[2];
    __cbuf__ TIn* b_buf[2];

    static constexpr uint32_t kABufBytes = Geom::kL1ABytes;
    static constexpr uint32_t kBBufBytes = Geom::kL1BBytes;
    static constexpr uint32_t kTotalBytes = 2u * (kABufBytes + kBBufBytes);

    __aicore__ inline void Init(uint32_t base_offset = 0u) {
        // dav-2201 512 KiB L1 comprises two 256 KiB SRAM bank halves ([0..256 KiB) & [256..512 KiB)).
        // Place slot 0 (A0 + B0) strictly inside Bank 0 and slot 1 (A1 + B1) strictly inside Bank 1
        // so concurrent MTE2 writes and MTE1 reads experience ZERO L1 SRAM bank collisions.
        if (base_offset == 0u && (kABufBytes + kBBufBytes) <= 262144u) {
            a_buf[0] = reinterpret_cast<__cbuf__ TIn*>(static_cast<uintptr_t>(0u));
            b_buf[0] = reinterpret_cast<__cbuf__ TIn*>(static_cast<uintptr_t>(kABufBytes));
            a_buf[1] = reinterpret_cast<__cbuf__ TIn*>(static_cast<uintptr_t>(262144u));
            b_buf[1] = reinterpret_cast<__cbuf__ TIn*>(static_cast<uintptr_t>(262144u + kABufBytes));
        } else {
            uint32_t off = base_offset;
            a_buf[0] = reinterpret_cast<__cbuf__ TIn*>(static_cast<uintptr_t>(off));
            off += kABufBytes;
            a_buf[1] = reinterpret_cast<__cbuf__ TIn*>(static_cast<uintptr_t>(off));
            off += kABufBytes;
            b_buf[0] = reinterpret_cast<__cbuf__ TIn*>(static_cast<uintptr_t>(off));
            off += kBBufBytes;
            b_buf[1] = reinterpret_cast<__cbuf__ TIn*>(static_cast<uintptr_t>(off));
        }
    }

    __aicore__ inline void LoadStage(
        int32_t slot,
        __gm__ TIn* gm_a_tile,
        __gm__ TIn* gm_b_panel,
        int32_t m_cur,
        int32_t k_cur,
        int32_t K_stride) {
        // A: row-major [m_cur, k_cur] with stride K_stride -> L1 NZ [k1, m1, 16m, 16k].
        copy_gm_to_cbuf_multi_nd2nz_b16(
            a_buf[slot],
            gm_a_tile,
            static_cast<uint8_t>(0),
            static_cast<uint16_t>(1),
            static_cast<uint16_t>(m_cur),
            static_cast<uint16_t>(k_cur),
            static_cast<uint16_t>(0),
            static_cast<uint16_t>(K_stride),
            static_cast<uint16_t>(Geom::kTM),
            static_cast<uint16_t>(1),
            static_cast<uint16_t>(0));

        // B: WeightPanelLayout [k1, n1, 16_n0, 16_k0] -> single contiguous 1D burst.
        uint16_t b_blocks = static_cast<uint16_t>((static_cast<uint32_t>(k_cur) * Geom::kTN * 2u) / 32u);
        copy_gm_to_cbuf(
            b_buf[slot],
            gm_b_panel,
            static_cast<int8_t>(0),
            static_cast<uint16_t>(1),
            b_blocks,
            static_cast<uint16_t>(0),
            static_cast<uint16_t>(0),
            static_cast<pad_t>(0));
    }
};

// Double-buffered L0A / L0B + single L0C (128 KiB) execution stage.
template <typename Geom, typename TIn = half>
struct L0Stage {
    __ca__ TIn* l0a[2];
    __cb__ TIn* l0b[2];
    __cc__ float* l0c;

    __aicore__ inline void Init() {
        l0a[0] = reinterpret_cast<__ca__ TIn*>(static_cast<uintptr_t>(0u));
        l0a[1] = reinterpret_cast<__ca__ TIn*>(static_cast<uintptr_t>(Geom::kL0ABytes));
        l0b[0] = reinterpret_cast<__cb__ TIn*>(static_cast<uintptr_t>(0u));
        l0b[1] = reinterpret_cast<__cb__ TIn*>(static_cast<uintptr_t>(Geom::kL0BBytes));
        l0c    = reinterpret_cast<__cc__ float*>(static_cast<uintptr_t>(0u));
    }

    // Load k-slice [k1_offset .. k1_offset + k_sub_blocks) from L1 into L0A/L0B slot.
    // Hardware-verified 7-arg load_cbuf_to_ca (rel_L2 <= 0.00003) + single-burst transpose=false L1->L0B.
    __aicore__ inline void LoadAB(
        int32_t l0_slot,
        __cbuf__ TIn* l1_a,
        __cbuf__ TIn* l1_b,
        int32_t k1_offset,
        int32_t k_sub_blocks) {
        #pragma unroll
        for (int32_t m1 = 0; m1 < Geom::kBlocksM; ++m1) {
            load_cbuf_to_ca(
                l0a[l0_slot] + m1 * k_sub_blocks * Dav2201Traits::kFractalElems,
                l1_a + (k1_offset * Geom::kBlocksM + m1) * Dav2201Traits::kFractalElems,
                static_cast<uint16_t>(0),
                static_cast<uint8_t>(k_sub_blocks),
                static_cast<uint16_t>(Geom::kBlocksM),
                static_cast<uint8_t>(0),
                false);
        }

        // L1 B panel layout [k1, n1, 16_n0, 16_k0] matches L0B natively: single burst, transpose=false!
        load_cbuf_to_cb(
            l0b[l0_slot],
            l1_b + k1_offset * Geom::kBlocksN * Dav2201Traits::kFractalElems,
            static_cast<uint16_t>(0),
            static_cast<uint8_t>(k_sub_blocks * Geom::kBlocksN),
            static_cast<uint16_t>(1),
            static_cast<uint8_t>(0),
            false);
    }

    // Issue Cube MAD with explicit unit_flag control (0=none, 2=wait, 3=wait+signal).
    __aicore__ inline void ComputeMad(
        int32_t l0_slot,
        int32_t m_aligned,
        int32_t k_sub,
        int32_t n_aligned,
        uint8_t unit_flag,
        bool init_c) {
        mad(l0c,
            l0a[l0_slot],
            l0b[l0_slot],
            static_cast<uint16_t>(m_aligned),
            static_cast<uint16_t>(k_sub),
            static_cast<uint16_t>(n_aligned),
            unit_flag,
            false,
            false,
            init_c);
    }
};

// Hardware unit-flag pipelined Fixpipe store from L0C to GM (row-major).
template <typename Geom>
struct UnitFlagFixpipe {
    // Store full [m_cur, n_cur] FP32 from L0C to GM row-major (stride dst_stride elems).
    // mad writes L0C block columns at pitch ceil16(m_cur), so srcStride = ceil16(m_cur).
    __aicore__ static inline void StoreF32(
        __gm__ float* dst_gm,
        __cc__ float* src_l0c,
        int32_t m_cur,
        int32_t n_cur,
        uint32_t dst_stride,
        uint8_t unit_flag) {
        uint16_t m_aligned = static_cast<uint16_t>(((m_cur + 15) / 16) * 16);
        copy_matrix_cc_to_gm(
            dst_gm,
            src_l0c,
            static_cast<uint8_t>(0),
            static_cast<uint16_t>(n_cur),
            static_cast<uint16_t>(m_cur),
            dst_stride,
            m_aligned,
            unit_flag,
            QuantMode_t::NoQuant,
            static_cast<uint8_t>(0),
            false,
            true);
    }

    // Store [m_cur, n_cur] FP32->FP16 directly from L0C to GM row-major.
    __aicore__ static inline void StoreF16(
        __gm__ half* dst_gm,
        __cc__ float* src_l0c,
        int32_t m_cur,
        int32_t n_cur,
        uint32_t dst_stride,
        uint8_t unit_flag) {
        uint16_t m_aligned = static_cast<uint16_t>(((m_cur + 15) / 16) * 16);
        copy_matrix_cc_to_gm(
            dst_gm,
            src_l0c,
            static_cast<uint8_t>(0),
            static_cast<uint16_t>(n_cur),
            static_cast<uint16_t>(m_cur),
            dst_stride,
            m_aligned,
            unit_flag,
            QuantMode_t::F322F16,
            static_cast<uint8_t>(0),
            false,
            true);
    }

    // Store [m_cur, n_cur] FP32->BF16 directly from L0C to GM row-major.
    __aicore__ static inline void StoreBF16(
        __gm__ bfloat16_t* dst_gm,
        __cc__ float* src_l0c,
        int32_t m_cur,
        int32_t n_cur,
        uint32_t dst_stride,
        uint8_t unit_flag) {
        uint16_t m_aligned = static_cast<uint16_t>(((m_cur + 15) / 16) * 16);
        copy_matrix_cc_to_gm(
            dst_gm,
            src_l0c,
            static_cast<uint8_t>(0),
            static_cast<uint16_t>(n_cur),
            static_cast<uint16_t>(m_cur),
            dst_stride,
            m_aligned,
            unit_flag,
            QuantMode_t::F322BF16,
            static_cast<uint8_t>(0),
            false,
            true);
    }

    // Native L0C FRACTAL_NZ [n_cur/16, m_cur, 16] FP32 store (nz2ndEn = false).
    // Bypasses Fixpipe ND scatter/transpose for full Fixpipe bandwidth (-0.08..-0.11 ms/layer).
    // dstStride unit = 32B blocks between N1 fractals -> m_cur * (16 * 4B / 32B) = m_cur * 2 blocks.
    __aicore__ static inline void StoreF32NZ(
        __gm__ float* dst_gm,
        __cc__ float* src_l0c,
        int32_t m_cur,
        int32_t n_cur,
        uint8_t unit_flag) {
        uint16_t m_aligned = static_cast<uint16_t>(((m_cur + 15) / 16) * 16);
        copy_matrix_cc_to_gm(
            dst_gm,
            src_l0c,
            static_cast<uint8_t>(0),
            static_cast<uint16_t>(n_cur),
            static_cast<uint16_t>(m_cur),
            static_cast<uint32_t>(m_cur) * 2u,
            m_aligned,
            unit_flag,
            QuantMode_t::NoQuant,
            static_cast<uint8_t>(0),
            false,
            false);
    }

    // Native L0C FRACTAL_NZ [n_cur/16, m_cur, 16] FP16 store (nz2ndEn = false).
    // For m_cur == 128, n_cur == 256, produces exact [h0: 8x128x16 | h1: 8x128x16] HND_NZ layout.
    __aicore__ static inline void StoreF16NZ(
        __gm__ half* dst_gm,
        __cc__ float* src_l0c,
        int32_t m_cur,
        int32_t n_cur,
        uint8_t unit_flag) {
        uint16_t m_aligned = static_cast<uint16_t>(((m_cur + 15) / 16) * 16);
        copy_matrix_cc_to_gm(
            dst_gm,
            src_l0c,
            static_cast<uint8_t>(0),
            static_cast<uint16_t>(n_cur),
            static_cast<uint16_t>(m_cur),
            static_cast<uint32_t>(m_cur),
            m_aligned,
            unit_flag,
            QuantMode_t::F322F16,
            static_cast<uint8_t>(0),
            false,
            false);
    }

    // Native L0C FRACTAL_NZ [n_cur/16, m_cur, 16] BF16 store (nz2ndEn = false).
    __aicore__ static inline void StoreBF16NZ(
        __gm__ bfloat16_t* dst_gm,
        __cc__ float* src_l0c,
        int32_t m_cur,
        int32_t n_cur,
        uint8_t unit_flag) {
        uint16_t m_aligned = static_cast<uint16_t>(((m_cur + 15) / 16) * 16);
        copy_matrix_cc_to_gm(
            dst_gm,
            src_l0c,
            static_cast<uint8_t>(0),
            static_cast<uint16_t>(n_cur),
            static_cast<uint16_t>(m_cur),
            static_cast<uint32_t>(m_cur),
            m_aligned,
            unit_flag,
            QuantMode_t::F322BF16,
            static_cast<uint8_t>(0),
            false,
            false);
    }
};

// Persistent Cube GEMM mainloop helper over K with double-buffered L1 & L0,
// cross-tile L1 prefetch, and hardware unit_flag=2/3 handoff into Fixpipe.
template <typename Geom, typename TIn = half>
struct PersistentCubeGemm {
    L1PingPongPipe<Geom, TIn> l1;
    L0Stage<Geom, TIn> l0;
    int32_t l1_slot;
    int32_t l0_slot;

    __aicore__ inline void Init() {
        l1.Init(0u);
        l0.Init();
        l1_slot = 0;
        l0_slot = 0;
    }

    __aicore__ inline void BeginLoop() {
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        l1_slot = 0;
        l0_slot = 0;
    }

    __aicore__ inline void EndLoop() {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    }

    __aicore__ static inline int32_t ComputeKStartIter(int32_t bid, int32_t K) {
        int32_t k_l1_iters = (K + Geom::kTKL1 - 1) / Geom::kTKL1;
        // Stagger per-core K start across 7 groups when K is an exact multiple of TK_L1
        // and has >= 7 stages (e.g. K=5376 -> 21 stages -> (bid%7)*3) to reduce L2 bank conflicts.
        if ((K % Geom::kTKL1) == 0 && k_l1_iters >= 7) {
            return (bid % 7) * (k_l1_iters / 7);
        }
        return 0;
    }

    __aicore__ inline void PrefetchFirstTile(
        __gm__ TIn* gm_a_row_base,
        __gm__ TIn* gm_b_tile_base,
        int32_t m_cur,
        int32_t K,
        int32_t k_start_iter = 0) {
        int32_t k_off = k_start_iter * Geom::kTKL1;
        int32_t k_rem = K - k_off;
        int32_t k_cur0 = k_rem < Geom::kTKL1 ? k_rem : Geom::kTKL1;
        l1_slot = 0;
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        l1.LoadStage(
            0,
            gm_a_row_base + k_off,
            gm_b_tile_base + static_cast<int64_t>(k_off) * Geom::kTN,
            m_cur,
            k_cur0,
            K);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    }

    // Compute current output tile C[m_cur, TN] = A[m_cur, K] * B[K, TN] into L0C.
    // `wait_prev_uf`: true if previous tile ended with unit_flag=3 Fixpipe (sets uflag=2 on k=0).
    // `emit_uf`: true to emit unit_flag=3 on final MAD step; false for software PIPE_M->PIPE_FIX sync.
    __aicore__ inline void ComputeTilePrefetched(
        __gm__ TIn* gm_a_row_base,
        __gm__ TIn* gm_b_tile_base,
        int32_t m_cur,
        int32_t K,
        bool wait_prev_uf,
        bool emit_uf,
        bool has_next_tile,
        __gm__ TIn* next_gm_a,
        __gm__ TIn* next_gm_b,
        int32_t next_m_cur,
        int32_t k_start_iter = 0) {
        int32_t m_aligned = ((m_cur + 15) / 16) * 16;
        int32_t k_l1_iters = (K + Geom::kTKL1 - 1) / Geom::kTKL1;

        for (int32_t k_iter = 0; k_iter < k_l1_iters; ++k_iter) {
            int32_t cur_l1 = l1_slot;
            int32_t nxt_l1 = l1_slot ^ 1;
            event_t cur_l1_ev = (cur_l1 == 0) ? EVENT_ID0 : EVENT_ID1;
            event_t nxt_l1_ev = (nxt_l1 == 0) ? EVENT_ID0 : EVENT_ID1;

            int32_t k_phys = k_iter + k_start_iter;
            if (k_phys >= k_l1_iters) k_phys -= k_l1_iters;
            int32_t k_base = k_phys * Geom::kTKL1;
            int32_t k_rem = K - k_base;
            int32_t k_cur = k_rem < Geom::kTKL1 ? k_rem : Geom::kTKL1;

            // Async GM->L1 prefetch for next K-stage (or next tile's k_start_iter!).
            if (k_iter + 1 < k_l1_iters) {
                int32_t k_phys_nxt = k_phys + 1;
                if (k_phys_nxt >= k_l1_iters) k_phys_nxt -= k_l1_iters;
                int32_t k_next = k_phys_nxt * Geom::kTKL1;
                int32_t k_next_rem = K - k_next;
                int32_t k_next_cur = k_next_rem < Geom::kTKL1 ? k_next_rem : Geom::kTKL1;
                wait_flag(PIPE_MTE1, PIPE_MTE2, nxt_l1_ev);
                l1.LoadStage(
                    nxt_l1,
                    gm_a_row_base + k_next,
                    gm_b_tile_base + static_cast<int64_t>(k_next) * Geom::kTN,
                    m_cur,
                    k_next_cur,
                    K);
                set_flag(PIPE_MTE2, PIPE_MTE1, nxt_l1_ev);
            } else if (has_next_tile) {
                int32_t k_next = k_start_iter * Geom::kTKL1;
                int32_t k_next_rem = K - k_next;
                int32_t k_next_cur = k_next_rem < Geom::kTKL1 ? k_next_rem : Geom::kTKL1;
                wait_flag(PIPE_MTE1, PIPE_MTE2, nxt_l1_ev);
                l1.LoadStage(
                    nxt_l1,
                    next_gm_a + k_next,
                    next_gm_b + static_cast<int64_t>(k_next) * Geom::kTN,
                    next_m_cur,
                    k_next_cur,
                    K);
                set_flag(PIPE_MTE2, PIPE_MTE1, nxt_l1_ev);
            }

            wait_flag(PIPE_MTE2, PIPE_MTE1, cur_l1_ev);

            if (k_cur == Geom::kTKL1) {
                // Fast unrolled full-stage path (4 x TK_L0=64 steps per TK_L1=256 stage).
                #pragma unroll
                for (int32_t ks = 0; ks < Geom::kL0StepsPerL1; ++ks) {
                    int32_t cur_l0 = l0_slot;
                    event_t cur_l0_ev = (cur_l0 == 0) ? EVENT_ID0 : EVENT_ID1;

                    wait_flag(PIPE_M, PIPE_MTE1, cur_l0_ev);
                    l0.LoadAB(cur_l0, l1.a_buf[cur_l1], l1.b_buf[cur_l1],
                              ks * Geom::kBlocksKL0, Geom::kBlocksKL0);
                    set_flag(PIPE_MTE1, PIPE_M, cur_l0_ev);

                    bool is_first = (k_iter == 0 && ks == 0);
                    bool is_last = (k_iter == k_l1_iters - 1 && ks == Geom::kL0StepsPerL1 - 1);

                    uint8_t uflag = 0u;
                    if (is_last && emit_uf) {
                        uflag = 3u;
                    } else if (is_first && wait_prev_uf) {
                        uflag = 2u;
                    }

                    wait_flag(PIPE_MTE1, PIPE_M, cur_l0_ev);
                    l0.ComputeMad(cur_l0, m_aligned, Geom::kTKL0, Geom::kTN, uflag, is_first);
                    set_flag(PIPE_M, PIPE_MTE1, cur_l0_ev);

                    l0_slot ^= 1;
                }
            } else {
                // Tail K stage (for arbitrary K not divisible by TK_L1).
                int32_t k_l0_iters = (k_cur + Geom::kTKL0 - 1) / Geom::kTKL0;
                for (int32_t ks = 0; ks < k_l0_iters; ++ks) {
                    int32_t ks_off = ks * Geom::kTKL0;
                    int32_t ks_rem = k_cur - ks_off;
                    int32_t k_sub = ks_rem < Geom::kTKL0 ? ks_rem : Geom::kTKL0;
                    int32_t k_sub_blocks = k_sub / 16;

                    int32_t cur_l0 = l0_slot;
                    event_t cur_l0_ev = (cur_l0 == 0) ? EVENT_ID0 : EVENT_ID1;

                    wait_flag(PIPE_M, PIPE_MTE1, cur_l0_ev);
                    l0.LoadAB(cur_l0, l1.a_buf[cur_l1], l1.b_buf[cur_l1], ks_off / 16, k_sub_blocks);
                    set_flag(PIPE_MTE1, PIPE_M, cur_l0_ev);

                    bool is_first = (k_iter == 0 && ks == 0);
                    bool is_last = (k_iter == k_l1_iters - 1 && ks == k_l0_iters - 1);

                    uint8_t uflag = 0u;
                    if (is_last && emit_uf) {
                        uflag = 3u;
                    } else if (is_first && wait_prev_uf) {
                        uflag = 2u;
                    }

                    wait_flag(PIPE_MTE1, PIPE_M, cur_l0_ev);
                    l0.ComputeMad(cur_l0, m_aligned, k_sub, Geom::kTN, uflag, is_first);
                    set_flag(PIPE_M, PIPE_MTE1, cur_l0_ev);

                    l0_slot ^= 1;
                }
            }

            set_flag(PIPE_MTE1, PIPE_MTE2, cur_l1_ev);
            l1_slot = nxt_l1;
        }
    }

    // ------------------------------------------------------------------------
    // Bank-Clean 4x32 KiB Split-B Pipeline (uses all 8 hardware EVENT_ID0..7):
    //   Slot 0 (Bank 0): EV0 (A+B0), EV2 (B1), EV4 (B2), EV6 (B3)
    //   Slot 1 (Bank 1): EV1 (A+B0), EV3 (B1), EV5 (B2), EV7 (B3)
    // Wakes MTE1 for ks=0 after only A(64K)+B0(32K)=96 KiB while streaming
    // B1/B2/B3 contiguously behind it, with zero L1 SRAM bank contention.
    // Valid whenever K >= 256 && (K % 256 == 0) with TileGeom<128, 256, 256, 64>.
    // ------------------------------------------------------------------------
    __aicore__ inline void BeginLoopSplitB4() {
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        l1_slot = 0;
        l0_slot = 0;
    }

    __aicore__ inline void EndLoopSplitB4() {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    }

    __aicore__ inline void PrefetchFirstTileSplitB4(
        __gm__ TIn* gm_a_row_base,
        __gm__ TIn* gm_b_tile_base,
        int32_t m_cur,
        int32_t K,
        int32_t k_start_iter = 0) {
        int32_t k_off = k_start_iter * Geom::kTKL1;
        __gm__ TIn* pa = gm_a_row_base + k_off;
        __gm__ TIn* pb = gm_b_tile_base + static_cast<int64_t>(k_off) * Geom::kTN;
        l1_slot = 0;
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        copy_gm_to_cbuf_multi_nd2nz_b16(
            l1.a_buf[0], pa, 0, 1, static_cast<uint16_t>(m_cur), 256, 0,
            static_cast<uint16_t>(K), static_cast<uint16_t>(Geom::kTM), 1, 0);
        copy_gm_to_cbuf(l1.b_buf[0], pb, 0, 1, 1024, 0, 0, static_cast<pad_t>(0));
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
        copy_gm_to_cbuf(l1.b_buf[0] + 64 * 256, pb + 64 * 256, 0, 1, 1024, 0, 0, static_cast<pad_t>(0));
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);

        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
        copy_gm_to_cbuf(l1.b_buf[0] + 128 * 256, pb + 128 * 256, 0, 1, 1024, 0, 0, static_cast<pad_t>(0));
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);

        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);
        copy_gm_to_cbuf(l1.b_buf[0] + 192 * 256, pb + 192 * 256, 0, 1, 1024, 0, 0, static_cast<pad_t>(0));
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
    }

    template <int32_t CL1, bool IsFirstK, bool IsLastK>
    __aicore__ inline void StepSplitB4(
        __gm__ TIn* pa,
        __gm__ TIn* pb,
        int32_t pm,
        int32_t K,
        int32_t m_aligned,
        bool do_pre,
        bool wait_prev_uf,
        bool emit_uf) {
        constexpr int32_t NL1 = CL1 ^ 1;
        __cbuf__ TIn* ca = l1.a_buf[CL1];
        __cbuf__ TIn* na = l1.a_buf[NL1];
        __cbuf__ TIn* cb = l1.b_buf[CL1];
        __cbuf__ TIn* nb = l1.b_buf[NL1];

        event_t c0 = (CL1 == 0) ? EVENT_ID0 : EVENT_ID1;
        event_t n0 = (NL1 == 0) ? EVENT_ID0 : EVENT_ID1;
        event_t c1 = (CL1 == 0) ? EVENT_ID2 : EVENT_ID3;
        event_t n1 = (NL1 == 0) ? EVENT_ID2 : EVENT_ID3;
        event_t c2 = (CL1 == 0) ? EVENT_ID4 : EVENT_ID5;
        event_t n2 = (NL1 == 0) ? EVENT_ID4 : EVENT_ID5;
        event_t c3 = (CL1 == 0) ? EVENT_ID6 : EVENT_ID7;
        event_t n3 = (NL1 == 0) ? EVENT_ID6 : EVENT_ID7;

        if (do_pre) {
            wait_flag(PIPE_MTE1, PIPE_MTE2, n0);
            copy_gm_to_cbuf_multi_nd2nz_b16(
                na, pa, 0, 1, static_cast<uint16_t>(pm), 256, 0,
                static_cast<uint16_t>(K), static_cast<uint16_t>(Geom::kTM), 1, 0);
            copy_gm_to_cbuf(nb, pb, 0, 1, 1024, 0, 0, static_cast<pad_t>(0));
            set_flag(PIPE_MTE2, PIPE_MTE1, n0);

            wait_flag(PIPE_MTE1, PIPE_MTE2, n1);
            copy_gm_to_cbuf(nb + 64 * 256, pb + 64 * 256, 0, 1, 1024, 0, 0, static_cast<pad_t>(0));
            set_flag(PIPE_MTE2, PIPE_MTE1, n1);

            wait_flag(PIPE_MTE1, PIPE_MTE2, n2);
            copy_gm_to_cbuf(nb + 128 * 256, pb + 128 * 256, 0, 1, 1024, 0, 0, static_cast<pad_t>(0));
            set_flag(PIPE_MTE2, PIPE_MTE1, n2);

            wait_flag(PIPE_MTE1, PIPE_MTE2, n3);
            copy_gm_to_cbuf(nb + 192 * 256, pb + 192 * 256, 0, 1, 1024, 0, 0, static_cast<pad_t>(0));
            set_flag(PIPE_MTE2, PIPE_MTE1, n3);
        }

        // 4 L0 steps per 256-K stage -> l0_slot is invariant: 0 at ks=0,2 and 1 at ks=1,3.
        wait_flag(PIPE_MTE2, PIPE_MTE1, c0);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        l0.LoadAB(0, ca, cb, 0, 4);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
        l0.ComputeMad(0, m_aligned, 64, 256, (IsFirstK && wait_prev_uf) ? 2u : 0u, IsFirstK);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);

        wait_flag(PIPE_MTE2, PIPE_MTE1, c1);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        l0.LoadAB(1, ca, cb, 4, 4);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
        l0.ComputeMad(1, m_aligned, 64, 256, 0u, false);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);

        wait_flag(PIPE_MTE2, PIPE_MTE1, c2);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        l0.LoadAB(0, ca, cb, 8, 4);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
        l0.ComputeMad(0, m_aligned, 64, 256, 0u, false);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);

        wait_flag(PIPE_MTE2, PIPE_MTE1, c3);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        l0.LoadAB(1, ca, cb, 12, 4);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
        l0.ComputeMad(1, m_aligned, 64, 256, (IsLastK && emit_uf) ? 3u : 0u, false);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);

        set_flag(PIPE_MTE1, PIPE_MTE2, c0);
        set_flag(PIPE_MTE1, PIPE_MTE2, c1);
        set_flag(PIPE_MTE1, PIPE_MTE2, c2);
        set_flag(PIPE_MTE1, PIPE_MTE2, c3);
    }

    template <int32_t StartSlot>
    __aicore__ inline void ComputeTileSplitB4FromSlot(
        __gm__ TIn* gm_a_row_base,
        __gm__ TIn* gm_b_tile_base,
        int32_t m_cur,
        int32_t K,
        int32_t k_l1_iters,
        bool wait_prev_uf,
        bool emit_uf,
        bool has_next_tile,
        __gm__ TIn* next_gm_a,
        __gm__ TIn* next_gm_b,
        int32_t next_m_cur,
        int32_t k_start_iter) {
        constexpr int32_t OtherSlot = StartSlot ^ 1;
        int32_t m_aligned = ((m_cur + 15) / 16) * 16;
        __gm__ TIn* nxt_a0 = next_gm_a + k_start_iter * 256;
        __gm__ TIn* nxt_b0 = next_gm_b + static_cast<int64_t>(k_start_iter * 256) * 256;

        if (k_l1_iters == 1) {
            StepSplitB4<StartSlot, true, true>(
                nxt_a0, nxt_b0, next_m_cur, K, m_aligned, has_next_tile, wait_prev_uf, emit_uf);
            l1_slot = OtherSlot;
            return;
        }

        int32_t kp = k_start_iter;
        // ki = 0 (StartSlot)
        int32_t kp1 = (kp + 1 == k_l1_iters) ? 0 : (kp + 1);
        StepSplitB4<StartSlot, true, false>(
            gm_a_row_base + kp1 * 256,
            gm_b_tile_base + static_cast<int64_t>(kp1 * 256) * 256,
            m_cur, K, m_aligned, true, wait_prev_uf, false);
        kp = kp1;

        // Middle pairs ki = 1 .. k_l1_iters - 3 (OtherSlot, then StartSlot)
        for (int32_t ki = 1; ki + 2 < k_l1_iters; ki += 2) {
            int32_t kpa = (kp + 1 == k_l1_iters) ? 0 : (kp + 1);
            StepSplitB4<OtherSlot, false, false>(
                gm_a_row_base + kpa * 256,
                gm_b_tile_base + static_cast<int64_t>(kpa * 256) * 256,
                m_cur, K, m_aligned, true, false, false);
            kp = kpa;
            int32_t kpb = (kp + 1 == k_l1_iters) ? 0 : (kp + 1);
            StepSplitB4<StartSlot, false, false>(
                gm_a_row_base + kpb * 256,
                gm_b_tile_base + static_cast<int64_t>(kpb * 256) * 256,
                m_cur, K, m_aligned, true, false, false);
            kp = kpb;
        }

        if (k_l1_iters & 1) {
            // Odd k_l1_iters (e.g. 21 for K=5376): ki = k_l1_iters - 2 on OtherSlot, ki = last on StartSlot.
            int32_t kplast = (kp + 1 == k_l1_iters) ? 0 : (kp + 1);
            StepSplitB4<OtherSlot, false, false>(
                gm_a_row_base + kplast * 256,
                gm_b_tile_base + static_cast<int64_t>(kplast * 256) * 256,
                m_cur, K, m_aligned, true, false, false);
            StepSplitB4<StartSlot, false, true>(
                nxt_a0, nxt_b0, next_m_cur, K, m_aligned, has_next_tile, false, emit_uf);
            l1_slot = OtherSlot;
        } else {
            // Even k_l1_iters: ki = last on OtherSlot -> next tile starts back at StartSlot.
            StepSplitB4<OtherSlot, false, true>(
                nxt_a0, nxt_b0, next_m_cur, K, m_aligned, has_next_tile, false, emit_uf);
            l1_slot = StartSlot;
        }
    }

    __aicore__ inline void ComputeTilePrefetchedSplitB4(
        __gm__ TIn* gm_a_row_base,
        __gm__ TIn* gm_b_tile_base,
        int32_t m_cur,
        int32_t K,
        bool wait_prev_uf,
        bool emit_uf,
        bool has_next_tile,
        __gm__ TIn* next_gm_a,
        __gm__ TIn* next_gm_b,
        int32_t next_m_cur,
        int32_t k_start_iter = 0) {
        int32_t k_l1_iters = K / 256;
        if (l1_slot == 0) {
            ComputeTileSplitB4FromSlot<0>(
                gm_a_row_base, gm_b_tile_base, m_cur, K, k_l1_iters,
                wait_prev_uf, emit_uf, has_next_tile, next_gm_a, next_gm_b, next_m_cur, k_start_iter);
        } else {
            ComputeTileSplitB4FromSlot<1>(
                gm_a_row_base, gm_b_tile_base, m_cur, K, k_l1_iters,
                wait_prev_uf, emit_uf, has_next_tile, next_gm_a, next_gm_b, next_m_cur, k_start_iter);
        }
    }
};

#endif  // __DAV_CUBE__

}  // namespace cce
}  // namespace ascend_a3
}  // namespace minimax_h3

#endif  // VLLM_OMNI_MINIMAX_H3_A3_L1_L0_PIPELINE_H_

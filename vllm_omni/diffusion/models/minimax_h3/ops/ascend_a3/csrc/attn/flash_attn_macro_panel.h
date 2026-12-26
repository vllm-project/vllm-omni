// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

#pragma once

#include "cce_arch.h"

// ============================================================================
// Kernel 3 (v14): Zero-Drain FRACTAL_NZ Dual-Q Macro-Panel (BM=256, K_PANEL=768)
//   - FRACTAL_NZ ws_S / ws_P workspace (nz2ndEn=false Fixpipe + linear 32 KB
//     TileCopyGmToL1Contig reload + 8x2KB aligned AIV bursts + NZ tree vmax/vadd
//     & vcpadd RowSum): eliminates 32B partial-cacheline L2 RFO amplification
//     and ND2NZ hardware transpose on all 30.5 GB of S/P traffic!
//   - Continuous Zero-Drain inter-pair pipeline (NoDrain) + Balanced Q-tile
//     Quadrant Head-Grouped scheduling (HG=4 -> 5 AICs/head on 20 AICs, exact
//     integer balance on H=28: 7 heads x 65 pairs / 5 = 91 tasks/AIC).
//   - Compact 3-slot ws_SP + 4-slot ws_O ring (28.24 MB total for WsOIsBF16=true,
//     33.36 MB for WsOIsBF16=false) -> higher L2 residency.
//   - Early Cube Notify (signals kFlagCubeDone before waiting kFlagVecDone &
//     preloading P0/P1[0..1]) + AIC next-Q preload + AIV full S[0..1] prefetch
//     overlapped with fused vmadd apply_O + +256 B UB bank stagger.
//   - Supports FP16, BF16_QK+FP16_PV, BF16_ALL, WsOIsBF16=true/false, QIsNZ=true/false,
//     LayoutBSND/LayoutBNSD, arbitrary used_seqlen <= S with exact tail masking
//     and padding-row zeroing, and L49 max|V|=14194 / V=1e5 zero-NaN FP32 accum.
//
// Pre-Packed HND_NZ Tensor Specification (QIsNZ=true):
//   Let num_tiles = ceil(used_seqlen / 128), total_heads = B * H, D = 128.
//   All three tensors share the IDENTICAL contiguous FRACTAL_NZ layout:
//     Logical shape : [B * H, num_tiles, 8, 128, 16] (32 KB = 16,384 elems/tile)
//     Tile offset   : ((uint64_t)bh * num_tiles + tile_idx) * 16384ULL (elements)
//     Intra-tile    : k1 * 2048 + row * 16 + k0  (k1 in 0..7, row in 0..127, k0 in 0..15)
//     Tail padding  : For tile_idx == num_tiles - 1, rows >= (used_seqlen - tile_idx*128)
//                     MUST be zeroed (0x0000).
// ============================================================================

__aicore__ static __forceinline__ void a3_decode_task(
    uint32_t aic_id,
    uint32_t step,
    uint32_t num_aics,
    uint32_t total_heads,
    uint32_t full_pairs_per_head,
    uint32_t has_odd_tail,
    uint32_t head_group,
    uint32_t& out_bh,
    uint32_t& out_qt0,
    uint32_t& out_qt1,
    bool& out_has_q1,
    bool& out_valid)
{
    const uint32_t tasks_per_head = full_pairs_per_head + has_odd_tail;
    if (head_group <= 1u) {
        const uint32_t ti = aic_id + step * num_aics;
        const uint32_t total_tasks = total_heads * tasks_per_head;
        if (ti >= total_tasks) {
            out_valid = false;
            return;
        }
        const uint32_t total_full = total_heads * full_pairs_per_head;
        if (ti < total_full) {
            out_bh = ti / full_pairs_per_head;
            const uint32_t fp = ti - out_bh * full_pairs_per_head;
            out_qt0 = fp * 2u;
            out_qt1 = out_qt0 + 1u;
            out_has_q1 = true;
        } else {
            out_bh = ti - total_full;
            out_qt0 = full_pairs_per_head * 2u;
            out_qt1 = out_qt0;
            out_has_q1 = false;
        }
        out_valid = true;
        return;
    }

    // Quadrant head-grouped balanced schedule (head_group=4 -> 5 AICs/head on 20 AICs)
    const uint32_t aics_per_grp = num_aics / head_group;
    const uint32_t grp          = aic_id / aics_per_grp;
    const uint32_t local_id     = aic_id - grp * aics_per_grp;
    const uint32_t heads_in_grp = (total_heads + head_group - 1u - grp) / head_group;
    const uint32_t grp_total    = heads_in_grp * tasks_per_head;
    const uint32_t lti          = local_id + step * aics_per_grp;
    if (lti >= grp_total) {
        out_valid = false;
        return;
    }
    const uint32_t grp_full = heads_in_grp * full_pairs_per_head;
    if (lti < grp_full) {
        const uint32_t h_local = lti / full_pairs_per_head;
        const uint32_t fp      = lti - h_local * full_pairs_per_head;
        out_bh     = grp + h_local * head_group;
        out_qt0    = fp * 2u;
        out_qt1    = out_qt0 + 1u;
        out_has_q1 = true;
    } else {
        const uint32_t h_local = lti - grp_full;
        out_bh     = grp + h_local * head_group;
        out_qt0    = full_pairs_per_head * 2u;
        out_qt1    = out_qt0;
        out_has_q1 = false;
    }
    out_valid = true;
}

__aicore__ static __forceinline__ void a3_calc_k0_n(
    uint32_t p_idx,
    uint32_t num_kv_tiles,
    uint32_t rem_tail,
    uint32_t& out_k0,
    uint32_t& out_n)
{
    if (rem_tail == 0u) {
        out_k0 = p_idx * 6u;
        out_n  = 6u;
    } else if (p_idx == 0u) {
        out_k0 = num_kv_tiles - rem_tail;
        out_n  = rem_tail;
    } else {
        out_k0 = (p_idx - 1u) * 6u;
        out_n  = 6u;
    }
}

// ============================================================================
// Static-First + Guided Dynamic-Tail Work-Stealing (v14.1)
//   Eliminates Stars/TS 25-core RR straggler & dual-die skew:
//   - First ~88% of tasks execute 100% statically (zero locks, zero dcci,
//     full HG=4 L2 locality).
//   - Final ~12% tail tasks are dynamically pulled in guided chunks (2 -> 1)
//     via a 64B-aligned Lamport Bakery Lock in the unused 4 KB per-AIC
//     workspace tail, with cross-group stealing and race-free self-reset on
//     kernel completion.
//   - AIC publishes each dynamic task to its paired AIVs via a 64B-aligned
//     8-slot per-AIC mailbox flushed BEFORE kFlagCubeDone (zero extra FFTS
//     flags).
// ============================================================================
__aicore__ static __forceinline__ void a3_gm_store_u32(volatile __gm__ uint32_t* p, uint32_t v) {
    *p = v;
    dcci(const_cast<__gm__ uint32_t*>(p), SINGLE_CACHE_LINE, CACHELINE_OUT);
}

__aicore__ static __forceinline__ uint32_t a3_gm_load_u32(volatile __gm__ uint32_t* p) {
    dcci(const_cast<__gm__ uint32_t*>(p), SINGLE_CACHE_LINE, CACHELINE_OUT);
    return *p;
}

__aicore__ static __forceinline__ void a3_bakery_lock(
    volatile __gm__ uint32_t* ctrl_u32, uint32_t me, uint32_t n_cores)
{
    volatile __gm__ uint32_t* my_line = ctrl_u32 + static_cast<uint64_t>(me) * 16ULL;
    my_line[0] = 1u;
    dcci(const_cast<__gm__ uint32_t*>(my_line), SINGLE_CACHE_LINE, CACHELINE_OUT);

    uint32_t mx = 0u;
    for (uint32_t j = 0u; j < n_cores; ++j) {
        volatile __gm__ uint32_t* jl = ctrl_u32 + static_cast<uint64_t>(j) * 16ULL;
        dcci(const_cast<__gm__ uint32_t*>(jl), SINGLE_CACHE_LINE, CACHELINE_OUT);
        uint32_t tj = jl[1];
        if (tj > mx) mx = tj;
    }
    uint32_t my_t = mx + 1u;
    my_line[1] = my_t;
    my_line[0] = 0u;
    dcci(const_cast<__gm__ uint32_t*>(my_line), SINGLE_CACHE_LINE, CACHELINE_OUT);

    for (uint32_t j = 0u; j < n_cores; ++j) {
        if (j == me) continue;
        volatile __gm__ uint32_t* jl = ctrl_u32 + static_cast<uint64_t>(j) * 16ULL;
        while (true) {
            dcci(const_cast<__gm__ uint32_t*>(jl), SINGLE_CACHE_LINE, CACHELINE_OUT);
            uint32_t cj = jl[0];
            uint32_t tj = jl[1];
            if (cj == 0u && (tj == 0u || tj > my_t || (tj == my_t && j > me))) break;
        }
    }
}

__aicore__ static __forceinline__ void a3_bakery_unlock(
    volatile __gm__ uint32_t* ctrl_u32, uint32_t me)
{
    volatile __gm__ uint32_t* my_line = ctrl_u32 + static_cast<uint64_t>(me) * 16ULL;
    my_line[1] = 0u;
    my_line[0] = 0u;
    dcci(const_cast<__gm__ uint32_t*>(my_line), SINGLE_CACHE_LINE, CACHELINE_OUT);
}

__aicore__ static __forceinline__ uint32_t a3_pull_tail_chunk(
    volatile __gm__ uint32_t* ctrl_u32,
    uint32_t me,
    uint32_t n_cores,
    uint32_t my_grp,
    uint32_t head_group,
    uint32_t total_heads,
    uint32_t tasks_per_head,
    uint32_t static_end,
    uint32_t max_chunk,
    uint32_t& out_cnt)
{
    a3_bakery_lock(ctrl_u32, me, n_cores);
    volatile __gm__ uint32_t* cnt = ctrl_u32 + static_cast<uint64_t>(n_cores) * 16ULL;
    dcci(const_cast<__gm__ uint32_t*>(cnt), SINGLE_CACHE_LINE, CACHELINE_OUT);

    uint32_t tail_used[4];
    uint32_t tail_tot[4];
    uint32_t total_rem = 0u;
    for (uint32_t g = 0u; g < head_group; ++g) {
        tail_used[g] = cnt[g];
        uint32_t h_in_g = (total_heads + head_group - 1u - g) / head_group;
        uint32_t glim   = h_in_g * tasks_per_head;
        tail_tot[g]     = (glim > static_end) ? (glim - static_end) : 0u;
        if (tail_used[g] < tail_tot[g]) total_rem += (tail_tot[g] - tail_used[g]);
    }
    uint32_t done_cnt = cnt[4];

    uint32_t chosen_g = 0xFFFFFFFFu;
    if (tail_used[my_grp] < tail_tot[my_grp]) {
        chosen_g = my_grp;
    } else {
        uint32_t best_rem = 0u;
        for (uint32_t g = 0u; g < head_group; ++g) {
            if (tail_used[g] < tail_tot[g]) {
                uint32_t r = tail_tot[g] - tail_used[g];
                if (r > best_rem) { best_rem = r; chosen_g = g; }
            }
        }
    }

    uint32_t ret = 0xFFFFFFFFu;
    out_cnt = 0u;
    if (chosen_g != 0xFFFFFFFFu) {
        uint32_t rem_g = tail_tot[chosen_g] - tail_used[chosen_g];
        uint32_t c = (total_rem > n_cores) ? max_chunk : 1u;
        if (c > rem_g) c = rem_g;
        if (c == 0u) c = 1u;
        uint32_t lti_start = static_end + tail_used[chosen_g];
        cnt[chosen_g] = tail_used[chosen_g] + c;
        out_cnt = c;
        ret = (chosen_g << 16u) | lti_start;
    } else {
        done_cnt += 1u;
        if (done_cnt >= n_cores) {
            for (uint32_t g = 0u; g < head_group; ++g) cnt[g] = 0u;
            cnt[4] = 0u;
        } else {
            cnt[4] = done_cnt;
        }
    }
    dcci(const_cast<__gm__ uint32_t*>(cnt), SINGLE_CACHE_LINE, CACHELINE_OUT);
    a3_bakery_unlock(ctrl_u32, me);
    return ret;
}

__aicore__ static __forceinline__ void a3_decode_packed_task(
    uint32_t packed,
    uint32_t total_heads,
    uint32_t full_pairs_per_head,
    uint32_t head_group,
    uint32_t& out_bh,
    uint32_t& out_qt0,
    uint32_t& out_qt1,
    bool& out_has_q1,
    bool& out_valid)
{
    if (packed == 0xFFFFFFFFu) { out_valid = false; return; }
    const uint32_t grp = packed >> 16u;
    const uint32_t lti = packed & 0xFFFFu;
    const uint32_t heads_in_grp = (total_heads + head_group - 1u - grp) / head_group;
    const uint32_t grp_full = heads_in_grp * full_pairs_per_head;
    if (lti < grp_full) {
        const uint32_t h_local = lti / full_pairs_per_head;
        const uint32_t fp      = lti - h_local * full_pairs_per_head;
        out_bh     = grp + h_local * head_group;
        out_qt0    = fp * 2u;
        out_qt1    = out_qt0 + 1u;
        out_has_q1 = true;
    } else {
        const uint32_t h_local = lti - grp_full;
        out_bh     = grp + h_local * head_group;
        out_qt0    = full_pairs_per_head * 2u;
        out_qt1    = out_qt0;
        out_has_q1 = false;
    }
    out_valid = true;
}

template <typename QKType, typename PVType, typename OutType, typename OutLayoutTag,
          bool QIsNZ = false, bool WsOIsBF16 = true>
__global__ __aicore__ __mix__(1, 2) void MinimaxH3A3FlashAttnMacroPanelKernel(
    __gm__ const QKType* q_scaled_gm,
    __gm__ const QKType* k_nz_gm,
    __gm__ const PVType* v_nz_gm,
    __gm__ OutType* o_gm,
    __gm__ uint8_t* workspace_gm,
    uint64_t ffts_addr,
    int32_t B,
    int32_t H,
    int32_t S,
    int32_t used_seqlen)
{
    using namespace minimax_h3::ascend_a3::attn;
    constexpr bool kPVIsBF16 = IsSameType<PVType, bfloat16_t>::value;

    FftsSync::Init(ffts_addr);

    const uint32_t num_aics = static_cast<uint32_t>(get_block_num());
    const uint32_t aic_id   = static_cast<uint32_t>(get_block_idx());

    constexpr uint32_t kPanelTiles = 6u;
    constexpr uint32_t kSpSlots    = 3u;
    constexpr uint32_t kOSlots     = 4u;

    const uint32_t total_q_tiles_per_head = static_cast<uint32_t>((S + static_cast<int32_t>(kBM) - 1) / static_cast<int32_t>(kBM));
    const uint32_t num_kv_tiles           = static_cast<uint32_t>((used_seqlen + static_cast<int32_t>(kBN) - 1) / static_cast<int32_t>(kBN));
    const uint32_t P                      = (num_kv_tiles + (kPanelTiles - 1u)) / kPanelTiles; // guaranteed >= 2 (num_kv_tiles >= 8)
    const uint32_t total_heads            = static_cast<uint32_t>(B * H);
    const uint32_t full_pairs_per_head    = num_kv_tiles >> 1u;
    const uint32_t has_odd_tail           = num_kv_tiles & 1u;
    const uint32_t rem_tail               = num_kv_tiles % kPanelTiles;
    const uint32_t L                      = (P >= 4u) ? 2u : 1u;
    const uint32_t head_group             = (total_heads >= 4u && (total_heads & 3u) == 0u && num_aics >= 4u && (num_aics & 3u) == 0u) ? 4u : 1u;

    const uint64_t row_stride   = OutLayoutTag::kIsBSND ? (static_cast<uint64_t>(H) * kD) : static_cast<uint64_t>(kD);
    const uint64_t head_stride  = OutLayoutTag::kIsBSND ? static_cast<uint64_t>(kD) : (static_cast<uint64_t>(S) * kD);
    const uint64_t batch_stride = static_cast<uint64_t>(H) * static_cast<uint64_t>(S) * kD;

    // Compact 3-slot ws_SP (FRACTAL_NZ) + 4-slot ws_O + 4 KB L2 set stagger:
    //   WsOIsBF16=true  : 3*384 + 4*64  + 4 = 1412 KB/AIC (28.24 MB for 20 AICs!)
    //   WsOIsBF16=false : 3*384 + 4*128 + 4 = 1668 KB/AIC (33.36 MB for 20 AICs!)
    using WsOType = typename SelectType<WsOIsBF16, bfloat16_t, float>::type;
    constexpr uint64_t kOOneBytes   = WsOIsBF16 ? 32768ULL : 65536ULL;
    constexpr uint64_t kPerAicBytes = kSpSlots * 393216ULL + kOSlots * (2ULL * kOOneBytes) + 4096ULL;
    __gm__ uint8_t* ws_base = workspace_gm + kWsZeroBytes + static_cast<uint64_t>(aic_id) * kPerAicBytes;

    // Static-First (88%) + Guided Dynamic-Tail (12%, chunk 2 -> 1) state in unused 4 KB per-AIC tail:
    //   ws_mbox : [0 .. 512 B) of each AIC's 4 KB tail (8 x 64B slots)
    //   ws_ctrl : [1024 .. 2624 B) of last AIC's 4 KB tail ((num_aics + 1) x 64B slots, num_aics <= 24)
    volatile __gm__ uint32_t* ws_mbox = reinterpret_cast<volatile __gm__ uint32_t*>(ws_base + kPerAicBytes - 4096ULL);
    volatile __gm__ uint32_t* ws_ctrl = reinterpret_cast<volatile __gm__ uint32_t*>(
        workspace_gm + kWsZeroBytes + static_cast<uint64_t>(num_aics) * kPerAicBytes - 3072ULL);
    const uint32_t tasks_per_head    = full_pairs_per_head + has_odd_tail;
    const uint32_t aics_per_grp      = (head_group > 1u) ? (num_aics / head_group) : num_aics;
    const uint32_t my_grp            = (head_group > 1u) ? (aic_id / aics_per_grp) : 0u;
    const uint32_t min_grp_tasks     = (total_heads / head_group) * tasks_per_head;
    const uint32_t avg_steps_per_aic = min_grp_tasks / aics_per_grp;
    const bool     use_tail_steal    = (num_aics >= 4u) && (num_aics <= 24u)
                                    && (avg_steps_per_aic >= 24u) && (min_grp_tasks < 60000u);
    const uint32_t static_steps      = use_tail_steal ? ((avg_steps_per_aic * 88u) / 100u) : 0u;
    const uint32_t static_end        = static_steps * aics_per_grp;

    __gm__ half*    ws_SP0[3];
    __gm__ half*    ws_SP1[3];
    __gm__ WsOType* ws_O0[4];
    __gm__ WsOType* ws_O1[4];
    uint64_t ws_off = 0ULL;
    for (uint32_t s = 0u; s < kSpSlots; ++s) {
        ws_SP0[s] = reinterpret_cast<__gm__ half*>(ws_base + ws_off); ws_off += 196608ULL;
        ws_SP1[s] = reinterpret_cast<__gm__ half*>(ws_base + ws_off); ws_off += 196608ULL;
    }
    for (uint32_t s = 0u; s < kOSlots; ++s) {
        ws_O0[s] = reinterpret_cast<__gm__ WsOType*>(ws_base + ws_off); ws_off += kOOneBytes;
        ws_O1[s] = reinterpret_cast<__gm__ WsOType*>(ws_base + ws_off); ws_off += kOOneBytes;
    }

#ifdef __DAV_CUBE__
    struct MacroAicV14 {
        __cbuf__ QKType* l1_Q0;
        __cbuf__ QKType* l1_Q1;
        __cbuf__ QKType* l1_K[2];
        __cbuf__ PVType* l1_P0[2];
        __cbuf__ PVType* l1_P1[2];
        __cbuf__ PVType* l1_V[6];
        __ca__ QKType*   l0a_0_q;
        __ca__ QKType*   l0a_1_q;
        __ca__ PVType*   l0a_0_p;
        __ca__ PVType*   l0a_1_p;
        __cb__ QKType*   l0b_K[2];
        __cb__ PVType*   l0b_V[2];
        __cc__ float*    l0c_0;
        __cc__ float*    l0c_1;
        uint32_t         num_kv_tiles;

        __aicore__ __forceinline__ void init(uint32_t nkv) {
            // 448 KB L1 layout (<= 512 KB): Q0/Q1(64K) + K[2](64K) + P0[2](64K) + P1[2](64K) + V[6](192K)
            l1_Q0    = reinterpret_cast<__cbuf__ QKType*>(0u);
            l1_Q1    = reinterpret_cast<__cbuf__ QKType*>(32768u);
            l1_K[0]  = reinterpret_cast<__cbuf__ QKType*>(65536u);
            l1_K[1]  = reinterpret_cast<__cbuf__ QKType*>(98304u);
            l1_P0[0] = reinterpret_cast<__cbuf__ PVType*>(131072u);
            l1_P0[1] = reinterpret_cast<__cbuf__ PVType*>(163840u);
            l1_P1[0] = reinterpret_cast<__cbuf__ PVType*>(196608u);
            l1_P1[1] = reinterpret_cast<__cbuf__ PVType*>(229376u);
            for (uint32_t i = 0u; i < 6u; ++i) {
                l1_V[i] = reinterpret_cast<__cbuf__ PVType*>(262144u + i * 32768u);
            }
            l0a_0_q  = reinterpret_cast<__ca__ QKType*>(0u);
            l0a_1_q  = reinterpret_cast<__ca__ QKType*>(32768u);
            l0a_0_p  = reinterpret_cast<__ca__ PVType*>(0u);
            l0a_1_p  = reinterpret_cast<__ca__ PVType*>(32768u);
            l0b_K[0] = reinterpret_cast<__cb__ QKType*>(0u);
            l0b_K[1] = reinterpret_cast<__cb__ QKType*>(32768u);
            l0b_V[0] = reinterpret_cast<__cb__ PVType*>(0u);
            l0b_V[1] = reinterpret_cast<__cb__ PVType*>(32768u);
            l0c_0    = reinterpret_cast<__cc__ float*>(0u);
            l0c_1    = reinterpret_cast<__cc__ float*>(65536u);
            num_kv_tiles = nkv;
        }

        __aicore__ __forceinline__ void load_q_pair(
            __gm__ const QKType* q_gm, uint32_t bh, uint32_t qt0, uint32_t qt1, bool has_q1)
        {
            const uint64_t bt = static_cast<uint64_t>(bh) * num_kv_tiles;
            if constexpr (QIsNZ) {
                TileCopyGmToL1Contig<QKType>::Run(l1_Q0, q_gm + (bt + qt0) * 16384ULL, 32768u);
                if (has_q1) TileCopyGmToL1Contig<QKType>::Run(l1_Q1, q_gm + (bt + qt1) * 16384ULL, 32768u);
            } else {
                TileCopyGmToL1ND2NZ<QKType>::Run(l1_Q0, q_gm + (bt + qt0) * 16384ULL, kBM, kD, kD, kBM);
                if (has_q1) TileCopyGmToL1ND2NZ<QKType>::Run(l1_Q1, q_gm + (bt + qt1) * 16384ULL, kBM, kD, kD, kBM);
            }
        }

        __aicore__ __forceinline__ void load_k(__gm__ const QKType* kh, uint32_t t, uint32_t s) {
            TileCopyGmToL1Contig<QKType>::Run(l1_K[s], kh + static_cast<uint64_t>(t) * 16384ULL, 32768u);
        }

        __aicore__ __forceinline__ void load_v(__gm__ const PVType* vh, uint32_t t, uint32_t s) {
            TileCopyGmToL1Contig<PVType>::Run(l1_V[s], vh + static_cast<uint64_t>(t) * 16384ULL, 32768u);
        }

        // Direct 32 KB linear FRACTAL_NZ load (ZERO ND2NZ hardware transpose!)
        __aicore__ __forceinline__ void load_p0(uint32_t s, __gm__ const PVType* src) {
            TileCopyGmToL1Contig<PVType>::Run(l1_P0[s], src, 32768u);
        }

        __aicore__ __forceinline__ void load_p1(uint32_t s, __gm__ const PVType* src) {
            TileCopyGmToL1Contig<PVType>::Run(l1_P1[s], src, 32768u);
        }

        __aicore__ __forceinline__ void run_phase1(
            __gm__ const QKType* k_head, uint32_t k0, uint32_t n_tiles,
            __gm__ half* dst_S0, __gm__ half* dst_S1, bool wait_q, bool has_q1,
            __gm__ const PVType* prev_v_head, uint32_t prev_c0, uint32_t prev_n,
            __gm__ const PVType* p2_P0, __gm__ const PVType* p2_P1, bool p2_has_q1)
        {
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
            load_k(k_head, k0, 0u);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
            if (n_tiles >= 2u) {
                wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
                load_k(k_head, k0 + 1u, 1u);
                set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
            }
            if (wait_q) wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
            TileLoadL1ToL0A<QKType, kBM, kD>::Run(l0a_0_q, l1_Q0);

            for (uint32_t t = 0u; t < n_tiles; ++t) {
                const uint32_t kb     = t & 1u;
                const uint32_t ev_k   = kb ? EVENT_ID1 : EVENT_ID0;
                const uint32_t ev_l0b = kb ? EVENT_ID3 : EVENT_ID2;

                wait_flag(PIPE_MTE2, PIPE_MTE1, ev_k);
                wait_flag(PIPE_M, PIPE_MTE1, ev_l0b);
                TileLoadL1ToL0B<QKType, kD, kBN, false>::Run(l0b_K[kb], l1_K[kb]);
                set_flag(PIPE_MTE1, PIPE_M, ev_k);
                set_flag(PIPE_MTE1, PIPE_MTE2, ev_k);

                if (t == 0u) {
                    if (has_q1) {
                        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
                        TileLoadL1ToL0A<QKType, kBM, kD>::Run(l0a_1_q, l1_Q1);
                        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);
                    }
                    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
                }
                if (t + 2u < n_tiles) {
                    wait_flag(PIPE_MTE1, PIPE_MTE2, ev_k);
                    load_k(k_head, k0 + t + 2u, kb);
                    set_flag(PIPE_MTE2, PIPE_MTE1, ev_k);
                }
                if (prev_v_head != nullptr) {
                    if (t == 0u) wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
                    if (t == 3u) wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);
                    if (t < prev_n) load_v(prev_v_head, prev_c0 + t, t);
                }

                wait_flag(PIPE_MTE1, PIPE_M, ev_k);
                BlockMmad<QKType, QKType, kBM, kD, kBN>::Run(l0c_0, l0a_0_q, l0b_K[kb], true, 3);
                if (t + 1u == n_tiles) set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
                if (!has_q1) set_flag(PIPE_M, PIPE_MTE1, ev_l0b);
                TileFixpipeL0CToGmF16NZ::Run(dst_S0 + static_cast<uint64_t>(t) * 16384ULL, l0c_0, 3);

                if (has_q1) {
                    if (t == 0u) wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);
                    BlockMmad<QKType, QKType, kBM, kD, kBN>::Run(l0c_1, l0a_1_q, l0b_K[kb], true, 3);
                    if (t + 1u == n_tiles) set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
                    set_flag(PIPE_M, PIPE_MTE1, ev_l0b);
                    TileFixpipeL0CToGmF16NZ::Run(dst_S1 + static_cast<uint64_t>(t) * 16384ULL, l0c_1, 3);
                }
            }

            if (prev_v_head == nullptr) {
                FftsSync::NotifyGroup<PIPE_FIX>(FftsSync::kFlagCubeDone);
            } else {
                if (n_tiles <= 3u) {
                    const uint32_t mid = (prev_n < 3u) ? prev_n : 3u;
                    for (uint32_t v = n_tiles; v < mid; ++v) load_v(prev_v_head, prev_c0 + v, v);
                    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);
                    for (uint32_t v = 3u; v < prev_n; ++v) load_v(prev_v_head, prev_c0 + v, v);
                } else {
                    for (uint32_t v = n_tiles; v < prev_n; ++v) load_v(prev_v_head, prev_c0 + v, v);
                }
                set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);

                // Early Cube Notify: wake AIV immediately after S Fixpipe BEFORE waiting VecDone & preloading P!
                FftsSync::NotifyGroup<PIPE_FIX>(FftsSync::kFlagCubeDone);

                if (p2_P0 != nullptr) {
                    FftsSync::WaitGroup(FftsSync::kFlagVecDone);
                    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
                    load_p0(0u, p2_P0);
                    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
                    if (p2_has_q1) {
                        load_p1(0u, p2_P1);
                        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
                    }
                    if (prev_n >= 2u) {
                        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
                        load_p0(1u, p2_P0 + 16384ULL);
                        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
                        if (p2_has_q1) {
                            load_p1(1u, p2_P1 + 16384ULL);
                            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
                        }
                    }
                }
            }
        }

        __aicore__ __forceinline__ void load_v_epilogue(__gm__ const PVType* v_head, uint32_t c0, uint32_t n_tiles) {
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
            const uint32_t mid = (n_tiles < 3u) ? n_tiles : 3u;
            for (uint32_t v = 0u; v < mid; ++v) load_v(v_head, c0 + v, v);
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);
            for (uint32_t v = 3u; v < n_tiles; ++v) load_v(v_head, c0 + v, v);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
        }

        __aicore__ __forceinline__ void run_phase2(
            uint32_t n_tiles, bool has_q1, bool p_preloaded,
            __gm__ const PVType* src_P0, __gm__ const PVType* src_P1,
            __gm__ WsOType* dst_O0, __gm__ WsOType* dst_O1,
            __gm__ const QKType* next_q_gm, uint32_t next_bh, uint32_t next_qt0, uint32_t next_qt1, bool next_has_q1)
        {
            if (!p_preloaded) {
                wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
                load_p0(0u, src_P0);
                set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
                if (has_q1) {
                    load_p1(0u, src_P1);
                    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
                }
                if (n_tiles >= 2u) {
                    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
                    load_p0(1u, src_P0 + 16384ULL);
                    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
                    if (has_q1) {
                        load_p1(1u, src_P1 + 16384ULL);
                        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
                    }
                }
            }

            const uint32_t v_half_done = (n_tiles <= 3u) ? (n_tiles - 1u) : 2u;
            for (uint32_t c = 0u; c < n_tiles; ++c) {
                const uint32_t b      = c & 1u;
                const uint32_t ev_p0  = b ? EVENT_ID3 : EVENT_ID2;
                const uint32_t ev_p1  = b ? EVENT_ID6 : EVENT_ID5;
                const uint32_t ev_l0b = b ? EVENT_ID3 : EVENT_ID2;
                const bool is_first   = (c == 0u);
                const bool is_last    = (c + 1u == n_tiles);
                const uint8_t uf      = (n_tiles == 1u) ? 3u : (is_first ? 2u : (is_last ? 3u : 0u));

                if (c == 0u) wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
                wait_flag(PIPE_M, PIPE_MTE1, ev_l0b);
                TileLoadL1ToL0B<PVType, kBN, kD, true>::Run(l0b_V[b], l1_V[c]);
                if (c == v_half_done) set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
                if (is_last)          set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);

                wait_flag(PIPE_MTE2, PIPE_MTE1, ev_p0);
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
                TileLoadL1ToL0A<PVType, kBM, kBN>::Run(l0a_0_p, l1_P0[b]);
                set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

                if (has_q1) {
                    wait_flag(PIPE_MTE2, PIPE_MTE1, ev_p1);
                    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
                    TileLoadL1ToL0A<PVType, kBM, kBN>::Run(l0a_1_p, l1_P1[b]);
                    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
                }
                set_flag(PIPE_MTE1, PIPE_MTE2, ev_p0);

                if (c + 2u < n_tiles) {
                    wait_flag(PIPE_MTE1, PIPE_MTE2, ev_p0);
                    load_p0(b, src_P0 + static_cast<uint64_t>(c + 2u) * 16384ULL);
                    set_flag(PIPE_MTE2, PIPE_MTE1, ev_p0);
                    if (has_q1) {
                        load_p1(b, src_P1 + static_cast<uint64_t>(c + 2u) * 16384ULL);
                        set_flag(PIPE_MTE2, PIPE_MTE1, ev_p1);
                    }
                } else if (next_q_gm != nullptr && ((n_tiles >= 2u && c == n_tiles - 2u) || (n_tiles == 1u && c == 0u))) {
                    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
                    load_q_pair(next_q_gm, next_bh, next_qt0, next_qt1, next_has_q1);
                    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
                }

                wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
                BlockMmad<PVType, PVType, kBM, kBN, kD>::Run(l0c_0, l0a_0_p, l0b_V[b], is_first, uf);
                set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
                if (!has_q1) set_flag(PIPE_M, PIPE_MTE1, ev_l0b);
                if (is_last) {
                    if constexpr (WsOIsBF16) TileFixpipeL0CToGmBF16ND::Run(dst_O0, l0c_0, kBM, kD, kD, kBM, 3);
                    else                     TileFixpipeL0CToGmF32ND::Run(dst_O0, l0c_0, kBM, kD, kD, kBM, 3);
                }

                if (has_q1) {
                    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
                    BlockMmad<PVType, PVType, kBM, kBN, kD>::Run(l0c_1, l0a_1_p, l0b_V[b], is_first, uf);
                    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
                    set_flag(PIPE_M, PIPE_MTE1, ev_l0b);
                    if (is_last) {
                        if constexpr (WsOIsBF16) TileFixpipeL0CToGmBF16ND::Run(dst_O1, l0c_1, kBM, kD, kD, kBM, 3);
                        else                     TileFixpipeL0CToGmF32ND::Run(dst_O1, l0c_1, kBM, kD, kD, kBM, 3);
                    }
                }
            }
        }
    };

    TileFixpipeL0CToGmF32ND::SetupND();
    MacroAicV14 aic;
    aic.init(num_kv_tiles);

    uint32_t cur_step = 0u;
    uint32_t bh_cur = 0u, qt0 = 0u, qt1 = 0u;
    bool has_q1 = false, valid0 = false;
    a3_decode_task(aic_id, cur_step, num_aics, total_heads, full_pairs_per_head, has_odd_tail, head_group,
                           bh_cur, qt0, qt1, has_q1, valid0);

    if (valid0) {
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0); set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2); set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0); set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2); set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4); set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);

        __gm__ const QKType* k_head = k_nz_gm + static_cast<uint64_t>(bh_cur) * num_kv_tiles * 16384ULL;
        __gm__ const PVType* v_head = v_nz_gm + static_cast<uint64_t>(bh_cur) * num_kv_tiles * 16384ULL;
        __gm__ const PVType* meta_v_head[3];
        uint32_t meta_k0[3], meta_n[3];
        bool meta_has_q1[3];

        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
        aic.load_q_pair(q_scaled_gm, bh_cur, qt0, qt1, has_q1);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);

        for (uint32_t pg = 0u; pg < L; ++pg) {
            uint32_t pk0, pn;
            a3_calc_k0_n(pg, num_kv_tiles, rem_tail, pk0, pn);
            if (pg > 0u) wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
            const uint32_t sp = pg % kSpSlots;
            aic.run_phase1(k_head, pk0, pn, ws_SP0[sp], ws_SP1[sp], (pg == 0u), has_q1,
                           nullptr, 0u, 0u, nullptr, nullptr, false);
            meta_v_head[sp] = v_head; meta_k0[sp] = pk0; meta_n[sp] = pn; meta_has_q1[sp] = has_q1;
        }

        uint32_t p_cur = L, g = L;
        bool q_was_preloaded = false;
        uint32_t chunk_packed = 0xFFFFFFFFu, chunk_rem = 0u;
        while (true) {
            const uint32_t s_cur = g % kSpSlots;
            const uint32_t s_p2  = (g - L) % kSpSlots;
            const uint32_t so_p2 = (g - L) & 3u;
            uint32_t cur_k0, cur_n;
            a3_calc_k0_n(p_cur, num_kv_tiles, rem_tail, cur_k0, cur_n);

            bool wait_q = false;
            if (q_was_preloaded) { wait_q = true; q_was_preloaded = false; }
            else { wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4); }

            // Pull & publish next pair BEFORE run_phase1 on panel P-1 so ws_mbox is flushed before kFlagCubeDone!
            const bool advance_pair = (p_cur + 1u == P);
            uint32_t nbh = 0u, nqt0 = 0u, nqt1 = 0u;
            bool nhas_q1 = false, has_next_pair = false;
            if (advance_pair) {
                const uint32_t next_step = cur_step + 1u;
                if (!use_tail_steal || next_step < static_steps) {
                    a3_decode_task(aic_id, next_step, num_aics, total_heads, full_pairs_per_head, has_odd_tail, head_group,
                                           nbh, nqt0, nqt1, nhas_q1, has_next_pair);
                } else {
                    uint32_t pkn = 0xFFFFFFFFu;
                    if (chunk_rem > 0u) {
                        pkn = chunk_packed;
                        chunk_packed += 1u;
                        chunk_rem -= 1u;
                    } else {
                        uint32_t got = 0u;
                        uint32_t base_pk = a3_pull_tail_chunk(
                            ws_ctrl, aic_id, num_aics, my_grp, head_group, total_heads, tasks_per_head,
                            static_end, 2u, got);
                        if (got > 0u) {
                            pkn = base_pk;
                            chunk_packed = base_pk + 1u;
                            chunk_rem = got - 1u;
                        }
                    }
                    a3_gm_store_u32(ws_mbox + static_cast<uint64_t>(next_step & 7u) * 16ULL, pkn);
                    a3_decode_packed_task(pkn, total_heads, full_pairs_per_head, head_group,
                                              nbh, nqt0, nqt1, nhas_q1, has_next_pair);
                }
            }

            aic.run_phase1(k_head, cur_k0, cur_n, ws_SP0[s_cur], ws_SP1[s_cur], wait_q, has_q1,
                           meta_v_head[s_p2], meta_k0[s_p2], meta_n[s_p2],
                           reinterpret_cast<__gm__ const PVType*>(ws_SP0[s_p2]),
                           reinterpret_cast<__gm__ const PVType*>(ws_SP1[s_p2]),
                           meta_has_q1[s_p2]);
            meta_v_head[s_cur] = v_head; meta_k0[s_cur] = cur_k0; meta_n[s_cur] = cur_n; meta_has_q1[s_cur] = has_q1;

            aic.run_phase2(meta_n[s_p2], meta_has_q1[s_p2], true,
                           reinterpret_cast<__gm__ const PVType*>(ws_SP0[s_p2]),
                           reinterpret_cast<__gm__ const PVType*>(ws_SP1[s_p2]),
                           ws_O0[so_p2], ws_O1[so_p2],
                           has_next_pair ? q_scaled_gm : nullptr, nbh, nqt0, nqt1, nhas_q1);
            FftsSync::NotifyGroup<PIPE_FIX>(FftsSync::kFlagCubeODone);
            ++g;

            if (!advance_pair) {
                ++p_cur;
            } else {
                if (!has_next_pair) break;
                ++cur_step;
                bh_cur = nbh; qt0 = nqt0; qt1 = nqt1; has_q1 = nhas_q1;
                k_head = k_nz_gm + static_cast<uint64_t>(bh_cur) * num_kv_tiles * 16384ULL;
                v_head = v_nz_gm + static_cast<uint64_t>(bh_cur) * num_kv_tiles * 16384ULL;
                p_cur = 0u;
                q_was_preloaded = true;
            }
        }

        for (uint32_t e = 0u; e < L; ++e) {
            const uint32_t ge   = g - L + e;
            const uint32_t s_e  = ge % kSpSlots;
            const uint32_t so_e = ge & 3u;
            aic.load_v_epilogue(meta_v_head[s_e], meta_k0[s_e], meta_n[s_e]);
            FftsSync::WaitGroup(FftsSync::kFlagVecDone);
            aic.run_phase2(meta_n[s_e], meta_has_q1[s_e], false,
                           reinterpret_cast<__gm__ const PVType*>(ws_SP0[s_e]),
                           reinterpret_cast<__gm__ const PVType*>(ws_SP1[s_e]),
                           ws_O0[so_e], ws_O1[so_e],
                           nullptr, 0u, 0u, 0u, false);
            FftsSync::NotifyGroup<PIPE_FIX>(FftsSync::kFlagCubeODone);
        }

        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0); wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2); wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2); wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4); wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);
    }
    pipe_barrier(PIPE_ALL);
#endif // __DAV_CUBE__

#ifdef __DAV_VEC__
    struct MacroAivV14 {
        __ubuf__ half*  ub_Sh[6];
        __ubuf__ float* ub_Oacc[2];
        __ubuf__ half*  ub_Psum;
        __ubuf__ half*  ub_tmp32_h;
        __ubuf__ float* ub_brcb;
        __ubuf__ float* ub_ones;
        __ubuf__ half*  ub_m_h;
        __ubuf__ float* ub_m_prev[2];
        __ubuf__ float* ub_l_prev[2];
        __ubuf__ float* ub_m_new;
        __ubuf__ float* ub_m_pair;
        __ubuf__ float* ub_l_pair;
        __ubuf__ float* ub_scale_ring[2][4];
        __ubuf__ float* ub_l_saved[2];
        uint32_t        sub_id;
        uint32_t        aiv_row_offset;
        int32_t         S;
        int32_t         used_seqlen;
        uint64_t        row_stride;
        bool            p45_mte3_pending;

        __aicore__ __forceinline__ void init(uint32_t sid, uint32_t roff, int32_t seq, int32_t used, uint64_t rstride) {
            sub_id = sid; aiv_row_offset = roff; S = seq; used_seqlen = used; row_stride = rstride;
            p45_mte3_pending = false;
            // Bank-conflict-free UB map (+256 B stagger on Oacc/Psum/tmp32_h/brcb vs ub_Sh[0..5], <= 195,584 B <= 196,608 B)
            for (uint32_t i = 0u; i < 6u; ++i) ub_Sh[i] = reinterpret_cast<__ubuf__ half*>(i * 16384u);
            ub_Oacc[0]    = reinterpret_cast<__ubuf__ float*>(98560u);
            ub_Oacc[1]    = reinterpret_cast<__ubuf__ float*>(131328u);
            ub_Psum       = reinterpret_cast<__ubuf__ half*>(164096u);
            ub_tmp32_h    = reinterpret_cast<__ubuf__ half*>(180480u);
            ub_brcb       = reinterpret_cast<__ubuf__ float*>(188672u);
            ub_ones       = reinterpret_cast<__ubuf__ float*>(190720u);
            ub_m_h        = reinterpret_cast<__ubuf__ half*>(190976u);
            ub_m_prev[0]  = reinterpret_cast<__ubuf__ float*>(191232u);
            ub_m_prev[1]  = reinterpret_cast<__ubuf__ float*>(191488u);
            ub_l_prev[0]  = reinterpret_cast<__ubuf__ float*>(191744u);
            ub_l_prev[1]  = reinterpret_cast<__ubuf__ float*>(192000u);
            ub_m_new      = reinterpret_cast<__ubuf__ float*>(192256u);
            ub_m_pair     = reinterpret_cast<__ubuf__ float*>(192512u);
            ub_l_pair     = reinterpret_cast<__ubuf__ float*>(192768u);
            for (uint32_t s = 0u; s < 4u; ++s) {
                ub_scale_ring[0][s] = reinterpret_cast<__ubuf__ float*>(193024u + s * 256u);
                ub_scale_ring[1][s] = reinterpret_cast<__ubuf__ float*>(194048u + s * 256u);
            }
            ub_l_saved[0] = reinterpret_cast<__ubuf__ float*>(195072u);
            ub_l_saved[1] = reinterpret_cast<__ubuf__ float*>(195328u);
            vector_dup(ub_ones, 1.0f, 1, 1, 1, 8, 8);
            if constexpr (kPVIsBF16) {
                vector_dup(ub_tmp32_h, static_cast<half>(0.0f), 1, 1, 1, 8, 0);
                pipe_barrier(PIPE_V);
                set_cmpmask(ub_tmp32_h);
            }
            pipe_barrier(PIPE_V);
        }

        __aicore__ __forceinline__ uint32_t valid_cols(uint32_t tile_idx) const {
            const int32_t rem = used_seqlen - static_cast<int32_t>(tile_idx * kBN);
            if (rem <= 0) return 0u;
            return (rem < static_cast<int32_t>(kBN)) ? static_cast<uint32_t>(rem) : kBN;
        }

        __aicore__ __forceinline__ void load_s(uint32_t t, __gm__ const half* ws_S) {
            CopyGmToUbNZ64x128(ub_Sh[t], ws_S + static_cast<uint64_t>(t) * 16384ULL, sub_id);
        }

        __aicore__ __forceinline__ void store_p(uint32_t t, __gm__ half* ws_P) {
            CopyUbToGmNZ64x128(ws_P + static_cast<uint64_t>(t) * 16384ULL, ub_Sh[t], sub_id);
        }

        __aicore__ __forceinline__ void sub_m_tile(__ubuf__ half* dst, __ubuf__ half* src, __ubuf__ half* brcb_h) {
            #pragma unroll
            for (uint32_t n1 = 0u; n1 < 8u; ++n1) {
                vsub(dst + n1 * 1024u, src + n1 * 1024u, brcb_h, 8, 1, 1, 1, 8, 8, 8);
            }
        }

        __aicore__ __forceinline__ void drain_p45_mte3() {
            if (p45_mte3_pending) {
                wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
                p45_mte3_pending = false;
            }
        }

        __aicore__ __forceinline__ void apply_O_preloaded(uint32_t qh, uint32_t p_o, uint32_t so4, __gm__ const half* next_ws_S) {
            __ubuf__ float* o_buf = ub_Oacc[qh];
            if constexpr (WsOIsBF16) {
                __ubuf__ bfloat16_t* o_in  = reinterpret_cast<__ubuf__ bfloat16_t*>(ub_Sh[0]);
                __ubuf__ float*      o_tmp = reinterpret_cast<__ubuf__ float*>(ub_Sh[2]);
                if (p_o == 0u) {
                    vconv_bf162f32(o_buf, o_in, 128, 1, 1, 8, 4);
                    if (next_ws_S != nullptr) {
                        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
                        load_s(0u, next_ws_S); load_s(1u, next_ws_S);
                        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                    }
                    pipe_barrier(PIPE_V);
                } else {
                    vconv_bf162f32(o_tmp, o_in, 128, 1, 1, 8, 4);
                    if (next_ws_S != nullptr) {
                        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
                        load_s(0u, next_ws_S); load_s(1u, next_ws_S);
                        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                    }
                    Broadcast64F32(ub_brcb, ub_scale_ring[qh][so4]);
                    pipe_barrier(PIPE_V);
                    vmadd(o_buf,      ub_brcb, o_tmp,      64, 1, 0, 1, 16, 1, 16);
                    vmadd(o_buf + 64, ub_brcb, o_tmp + 64, 64, 1, 0, 1, 16, 1, 16);
                    pipe_barrier(PIPE_V);
                }
            } else {
                __ubuf__ float* o_in = reinterpret_cast<__ubuf__ float*>(ub_Sh[0]);
                if (p_o == 0u) {
                    vadds(o_buf, o_in, 0.0f, 128, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                } else {
                    Broadcast64F32(ub_brcb, ub_scale_ring[qh][so4]);
                    pipe_barrier(PIPE_V);
                    vmadd(o_buf,      ub_brcb, o_in,      64, 1, 0, 1, 16, 1, 16);
                    vmadd(o_buf + 64, ub_brcb, o_in + 64, 64, 1, 0, 1, 16, 1, 16);
                    pipe_barrier(PIPE_V);
                }
                if (next_ws_S != nullptr) {
                    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
                    load_s(0u, next_ws_S); load_s(1u, next_ws_S);
                    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                }
            }
        }

        __aicore__ __forceinline__ void apply_O_from_gm(uint32_t qh, __gm__ const WsOType* ws_O, uint32_t p_o, uint32_t so4) {
            drain_p45_mte3();
            CopyGmToUbContig(ub_Sh[0], ws_O + static_cast<uint64_t>(aiv_row_offset) * kD, WsOIsBF16 ? 16384u : 32768u);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
            apply_O_preloaded(qh, p_o, so4, nullptr);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        }

        __aicore__ __forceinline__ void process_panel6(
            uint32_t qh, uint32_t panel_idx, uint32_t sc4,
            __gm__ half* ws_SP, __gm__ const WsOType* ws_O,
            uint32_t p_o, uint32_t so4, bool do_notify, bool s01_preloaded, __gm__ const half* next_ws_S)
        {
            if (!s01_preloaded) { load_s(0u, ws_SP); load_s(1u, ws_SP); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); }
            load_s(2u, ws_SP); load_s(3u, ws_SP); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
            drain_p45_mte3();
            load_s(4u, ws_SP); load_s(5u, ws_SP); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            vmax(ub_Psum, ub_Sh[0], ub_Sh[1], 64, 1, 1, 1, 8, 8, 8);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); pipe_barrier(PIPE_V);
            vmax(ub_Psum, ub_Psum, ub_Sh[2], 64, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
            vmax(ub_Psum, ub_Psum, ub_Sh[3], 64, 1, 1, 1, 8, 8, 8);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2); pipe_barrier(PIPE_V);
            vmax(ub_Psum, ub_Psum, ub_Sh[4], 64, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
            vmax(ub_Psum, ub_Psum, ub_Sh[5], 64, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);

            ReduceMax128_NZ_FP16ToF32(ub_m_pair, ub_Psum, ub_Psum, ub_tmp32_h);
            pipe_barrier(PIPE_V);
            if (panel_idx == 0u) {
                vadds(ub_m_new, ub_m_pair, 0.0f, 1, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
            } else {
                vmax(ub_m_new, ub_m_pair, ub_m_prev[qh], 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
                vsub(ub_scale_ring[qh][sc4], ub_m_prev[qh], ub_m_new, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
                vexp(ub_scale_ring[qh][sc4], ub_scale_ring[qh][sc4], 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
            }
            vconv_f322f16(ub_m_h, ub_m_new, 1, 1, 1, 4, 8); pipe_barrier(PIPE_V);
            __ubuf__ half* brcb_h = reinterpret_cast<__ubuf__ half*>(ub_brcb);
            Broadcast64F16(brcb_h, ub_m_h); pipe_barrier(PIPE_V);

            if constexpr (!kPVIsBF16) {
                // FP16 PV path (FP16 & BF16_QK+FP16_PV): zero-wait pipelined MTE3
                sub_m_tile(ub_Sh[0], ub_Sh[0], brcb_h); sub_m_tile(ub_Sh[1], ub_Sh[1], brcb_h); pipe_barrier(PIPE_V);
                vexp(ub_Sh[0], ub_Sh[0], 64, 1, 1, 8, 8); vexp(ub_Sh[1], ub_Sh[1], 64, 1, 1, 8, 8);
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                store_p(0u, ws_SP); store_p(1u, ws_SP);
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); pipe_barrier(PIPE_V);
                vadd(ub_Psum, ub_Sh[0], ub_Sh[1], 64, 1, 1, 1, 8, 8, 8);

                sub_m_tile(ub_Sh[2], ub_Sh[2], brcb_h); sub_m_tile(ub_Sh[3], ub_Sh[3], brcb_h); pipe_barrier(PIPE_V);
                vexp(ub_Sh[2], ub_Sh[2], 64, 1, 1, 8, 8); vexp(ub_Sh[3], ub_Sh[3], 64, 1, 1, 8, 8);
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                store_p(2u, ws_SP); store_p(3u, ws_SP);
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1); pipe_barrier(PIPE_V);
                vadd(ub_Psum, ub_Psum, ub_Sh[2], 64, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
                vadd(ub_Psum, ub_Psum, ub_Sh[3], 64, 1, 1, 1, 8, 8, 8);

                sub_m_tile(ub_Sh[4], ub_Sh[4], brcb_h); sub_m_tile(ub_Sh[5], ub_Sh[5], brcb_h); pipe_barrier(PIPE_V);
                vexp(ub_Sh[4], ub_Sh[4], 64, 1, 1, 8, 8); vexp(ub_Sh[5], ub_Sh[5], 64, 1, 1, 8, 8);
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                store_p(4u, ws_SP); store_p(5u, ws_SP);
                set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2); p45_mte3_pending = true;
                if (do_notify) FftsSync::NotifyGroup<PIPE_MTE3>(FftsSync::kFlagVecDone);

                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                if (ws_O != nullptr) {
                    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
                    CopyGmToUbContig(ub_Sh[0], ws_O + static_cast<uint64_t>(aiv_row_offset) * kD, WsOIsBF16 ? 16384u : 32768u);
                    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
                }
                pipe_barrier(PIPE_V);
                vadd(ub_Psum, ub_Psum, ub_Sh[4], 64, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
                vadd(ub_Psum, ub_Psum, ub_Sh[5], 64, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
            } else {
                // BF16_ALL path: 4-instruction exact FP16->BF16 on P in [0, 1]
                __ubuf__ uint8_t* mask0 = reinterpret_cast<__ubuf__ uint8_t*>(ub_tmp32_h);
                __ubuf__ uint8_t* mask1 = reinterpret_cast<__ubuf__ uint8_t*>(ub_tmp32_h) + 1024u;

                sub_m_tile(ub_Sh[0], ub_Sh[0], brcb_h); sub_m_tile(ub_Sh[1], ub_Sh[1], brcb_h); pipe_barrier(PIPE_V);
                vexp(ub_Sh[0], ub_Sh[0], 64, 1, 1, 8, 8); vexp(ub_Sh[1], ub_Sh[1], 64, 1, 1, 8, 8); pipe_barrier(PIPE_V);
                vadd(ub_Psum, ub_Sh[0], ub_Sh[1], 64, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
                ConvertProbF16ToBF16_Pair_Fast(ub_Sh[0], ub_Sh[1], mask0, mask1);
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                store_p(0u, ws_SP); store_p(1u, ws_SP);
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);

                sub_m_tile(ub_Sh[2], ub_Sh[2], brcb_h); sub_m_tile(ub_Sh[3], ub_Sh[3], brcb_h); pipe_barrier(PIPE_V);
                vexp(ub_Sh[2], ub_Sh[2], 64, 1, 1, 8, 8); vexp(ub_Sh[3], ub_Sh[3], 64, 1, 1, 8, 8); pipe_barrier(PIPE_V);
                vadd(ub_Psum, ub_Psum, ub_Sh[2], 64, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
                vadd(ub_Psum, ub_Psum, ub_Sh[3], 64, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
                ConvertProbF16ToBF16_Pair_Fast(ub_Sh[2], ub_Sh[3], mask0, mask1);
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                store_p(2u, ws_SP); store_p(3u, ws_SP);
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);

                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                if (ws_O != nullptr) {
                    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
                    CopyGmToUbContig(ub_Sh[0], ws_O + static_cast<uint64_t>(aiv_row_offset) * kD, WsOIsBF16 ? 16384u : 32768u);
                    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
                }

                sub_m_tile(ub_Sh[4], ub_Sh[4], brcb_h); sub_m_tile(ub_Sh[5], ub_Sh[5], brcb_h); pipe_barrier(PIPE_V);
                vexp(ub_Sh[4], ub_Sh[4], 64, 1, 1, 8, 8); vexp(ub_Sh[5], ub_Sh[5], 64, 1, 1, 8, 8); pipe_barrier(PIPE_V);
                vadd(ub_Psum, ub_Psum, ub_Sh[4], 64, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
                vadd(ub_Psum, ub_Psum, ub_Sh[5], 64, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
                ConvertProbF16ToBF16_Pair_Fast(ub_Sh[4], ub_Sh[5], mask0, mask1);
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                store_p(4u, ws_SP); store_p(5u, ws_SP);
                set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2); p45_mte3_pending = true;
                if (do_notify) FftsSync::NotifyGroup<PIPE_MTE3>(FftsSync::kFlagVecDone);
                pipe_barrier(PIPE_V);
            }

            RowSum128_NZ_Vcpadd(ub_l_pair, ub_Psum, ub_Psum, ub_tmp32_h);
            pipe_barrier(PIPE_V);
            if (panel_idx == 0u) {
                vadds(ub_l_prev[qh], ub_l_pair, 0.0f, 1, 1, 1, 8, 8);
                vadds(ub_m_prev[qh], ub_m_new,  0.0f, 1, 1, 1, 8, 8);
            } else {
                vmul(ub_l_prev[qh], ub_l_prev[qh], ub_scale_ring[qh][sc4], 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
                vadd(ub_l_prev[qh], ub_l_prev[qh], ub_l_pair, 1, 1, 1, 1, 8, 8, 8);
                vadds(ub_m_prev[qh], ub_m_new, 0.0f, 1, 1, 1, 8, 8);
            }
            pipe_barrier(PIPE_V);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
            if (ws_O != nullptr) {
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
                apply_O_preloaded(qh, p_o, so4, next_ws_S);
            } else if (next_ws_S != nullptr) {
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
                load_s(0u, next_ws_S); load_s(1u, next_ws_S);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            }
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        }

        __aicore__ __forceinline__ void process_panel_tail(
            uint32_t qh, uint32_t panel_idx, uint32_t sc4, uint32_t k0, uint32_t n_tiles,
            __gm__ half* ws_SP, __gm__ const WsOType* ws_O, uint32_t p_o, uint32_t so4, bool do_notify)
        {
            drain_p45_mte3();
            for (uint32_t t = 0u; t < n_tiles; ++t) {
                load_s(t, ws_SP);
                if (t + 1u == n_tiles) set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            }
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            for (uint32_t t = 0u; t < n_tiles; ++t) {
                const uint32_t vct = valid_cols(k0 + t);
                if (vct < kBN) {
                    MaskTailCols64x128_NZ_F16Val(ub_Sh[t], vct, static_cast<half>(-65504.0f));
                    pipe_barrier(PIPE_V);
                }
            }
            if (n_tiles == 1u) {
                vadds(ub_Psum, ub_Sh[0], static_cast<half>(0.0f), 64, 1, 1, 8, 8); pipe_barrier(PIPE_V);
            } else {
                vmax(ub_Psum, ub_Sh[0], ub_Sh[1], 64, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
                for (uint32_t t = 2u; t < n_tiles; ++t) {
                    vmax(ub_Psum, ub_Psum, ub_Sh[t], 64, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
                }
            }
            ReduceMax128_NZ_FP16ToF32(ub_m_pair, ub_Psum, ub_Psum, ub_tmp32_h); pipe_barrier(PIPE_V);
            if (panel_idx == 0u) {
                vadds(ub_m_new, ub_m_pair, 0.0f, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
            } else {
                vmax(ub_m_new, ub_m_pair, ub_m_prev[qh], 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
                vsub(ub_scale_ring[qh][sc4], ub_m_prev[qh], ub_m_new, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
                vexp(ub_scale_ring[qh][sc4], ub_scale_ring[qh][sc4], 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
            }
            vconv_f322f16(ub_m_h, ub_m_new, 1, 1, 1, 4, 8); pipe_barrier(PIPE_V);
            __ubuf__ half* brcb_h = reinterpret_cast<__ubuf__ half*>(ub_brcb);
            Broadcast64F16(brcb_h, ub_m_h); pipe_barrier(PIPE_V);

            for (uint32_t t = 0u; t < n_tiles; ++t) {
                sub_m_tile(ub_Psum, ub_Sh[t], brcb_h); pipe_barrier(PIPE_V);
                vexp(ub_Sh[t], ub_Psum, 64, 1, 1, 8, 8);
                const uint32_t vct = valid_cols(k0 + t);
                if (vct < kBN) {
                    pipe_barrier(PIPE_V);
                    MaskTailCols64x128_NZ_F16Val(ub_Sh[t], vct, static_cast<half>(0.0f));
                }
                pipe_barrier(PIPE_V);
            }
            if (n_tiles == 1u) {
                vadds(ub_Psum, ub_Sh[0], static_cast<half>(0.0f), 64, 1, 1, 8, 8); pipe_barrier(PIPE_V);
            } else {
                vadd(ub_Psum, ub_Sh[0], ub_Sh[1], 64, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
                for (uint32_t t = 2u; t < n_tiles; ++t) {
                    vadd(ub_Psum, ub_Psum, ub_Sh[t], 64, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
                }
            }
            for (uint32_t t = 0u; t < n_tiles; ++t) {
                if constexpr (kPVIsBF16) {
                    ConvertF16ToBF16_64x128_8KB(
                        reinterpret_cast<__ubuf__ bfloat16_t*>(ub_Sh[t]), ub_Sh[t],
                        reinterpret_cast<__ubuf__ float*>(ub_tmp32_h));
                }
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                store_p(t, ws_SP);
                if (t + 1u == n_tiles) set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
                pipe_barrier(PIPE_V);
            }
            if (do_notify) FftsSync::NotifyGroup<PIPE_MTE3>(FftsSync::kFlagVecDone);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
            if (ws_O != nullptr) {
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
                CopyGmToUbContig(ub_Sh[0], ws_O + static_cast<uint64_t>(aiv_row_offset) * kD, WsOIsBF16 ? 16384u : 32768u);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
            }
            RowSum128_NZ_Vcpadd(ub_l_pair, ub_Psum, ub_Psum, ub_tmp32_h); pipe_barrier(PIPE_V);
            if (panel_idx == 0u) {
                vadds(ub_l_prev[qh], ub_l_pair, 0.0f, 1, 1, 1, 8, 8);
                vadds(ub_m_prev[qh], ub_m_new,  0.0f, 1, 1, 1, 8, 8);
            } else {
                vmul(ub_l_prev[qh], ub_l_prev[qh], ub_scale_ring[qh][sc4], 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
                vadd(ub_l_prev[qh], ub_l_prev[qh], ub_l_pair, 1, 1, 1, 1, 8, 8, 8);
                vadds(ub_m_prev[qh], ub_m_new, 0.0f, 1, 1, 1, 8, 8);
            }
            pipe_barrier(PIPE_V);
            if (ws_O != nullptr) {
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
                apply_O_preloaded(qh, p_o, so4, nullptr);
            }
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        }

        __aicore__ __forceinline__ void finalize_and_store(
            uint32_t qh, __gm__ OutType* o_head, int32_t my_q_start, __ubuf__ float* l_vec)
        {
            if (my_q_start >= S) return;
            const uint32_t my_total_rows = static_cast<uint32_t>(
                (S - my_q_start) < static_cast<int32_t>(kHalfRows) ? (S - my_q_start) : static_cast<int32_t>(kHalfRows));
            if (my_total_rows == 0u) return;

            __ubuf__ float* o_buf = ub_Oacc[qh];
            vdiv(ub_l_pair, ub_ones, l_vec, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
            Broadcast64F32(ub_brcb, ub_l_pair); pipe_barrier(PIPE_V);
            vmul(o_buf,      o_buf,      ub_brcb, 64, 1, 1, 0, 16, 16, 1);
            vmul(o_buf + 64, o_buf + 64, ub_brcb, 64, 1, 1, 0, 16, 16, 1);
            pipe_barrier(PIPE_V);

            const int32_t valid_in_slice = used_seqlen - my_q_start;
            if (valid_in_slice <= 0) {
                vector_dup(o_buf, 0.0f, 128, 1, 1, 8, 8); pipe_barrier(PIPE_V);
            } else if (valid_in_slice < static_cast<int32_t>(my_total_rows)) {
                const uint32_t pad_rows = my_total_rows - static_cast<uint32_t>(valid_in_slice);
                vector_dup(o_buf + static_cast<uint32_t>(valid_in_slice) * kD, 0.0f, static_cast<uint8_t>(pad_rows * 2u), 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
            }

            CastOut64x128<OutType>(reinterpret_cast<__ubuf__ OutType*>(ub_Psum), o_buf);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            CopyUbToGmRows128<OutType>(
                o_head + static_cast<uint64_t>(my_q_start) * row_stride,
                reinterpret_cast<__ubuf__ const OutType*>(ub_Psum),
                my_total_rows,
                static_cast<uint32_t>(row_stride));
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        }

        __aicore__ __forceinline__ void zero_padding_rows(__gm__ OutType* o_head, int32_t my_q_start) {
            if (my_q_start >= S) return;
            const uint32_t my_total_rows = static_cast<uint32_t>(
                (S - my_q_start) < static_cast<int32_t>(kHalfRows) ? (S - my_q_start) : static_cast<int32_t>(kHalfRows));
            if (my_total_rows == 0u) return;
            vector_dup(reinterpret_cast<__ubuf__ half*>(ub_Psum), static_cast<half>(0.0f), 64, 1, 1, 8, 8);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            CopyUbToGmRows128<OutType>(
                o_head + static_cast<uint64_t>(my_q_start) * row_stride,
                reinterpret_cast<__ubuf__ const OutType*>(ub_Psum),
                my_total_rows,
                static_cast<uint32_t>(row_stride));
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        }
    };

    const uint32_t sub_id = static_cast<uint32_t>(get_subblockid());
    const uint32_t aiv_row_offset = sub_id * kHalfRows;
    set_ctrl(sbitset0(sbitset0(get_ctrl(), 59), 48));
    VecMaskGuard::SetFullAll();

    MacroAivV14 aiv;
    aiv.init(sub_id, aiv_row_offset, S, used_seqlen, row_stride);

    uint32_t g_panel = 0u;
    bool prev_valid = false, prev_has_q1 = false, last_has_q1 = false;
    __gm__ OutType* prev_o_head = nullptr;
    __gm__ OutType* last_o_head = nullptr;
    int32_t prev_q0_row = 0, prev_q1_row = 0, last_q0_row = 0, last_q1_row = 0;

    const uint32_t o_delay = L + 1u;

    for (uint32_t cur_step = 0u; ; ++cur_step) {
        uint32_t bh_idx = 0u, qt0 = 0u, qt1 = 0u;
        bool has_q1 = false, v_ok = false;
        if (!use_tail_steal || cur_step < static_steps) {
            a3_decode_task(aic_id, cur_step, num_aics, total_heads, full_pairs_per_head, has_odd_tail, head_group,
                                   bh_idx, qt0, qt1, has_q1, v_ok);
        } else {
            uint32_t pk = a3_gm_load_u32(ws_mbox + static_cast<uint64_t>(cur_step & 7u) * 16ULL);
            a3_decode_packed_task(pk, total_heads, full_pairs_per_head, head_group, bh_idx, qt0, qt1, has_q1, v_ok);
        }
        if (!v_ok) break;

        const int32_t q0_start = static_cast<int32_t>(qt0 * kBM);
        const int32_t q1_start = static_cast<int32_t>(qt1 * kBM);
        const uint32_t b_idx   = bh_idx / static_cast<uint32_t>(H);
        const uint32_t h_idx   = bh_idx - b_idx * static_cast<uint32_t>(H);
        __gm__ OutType* o_head = o_gm + static_cast<uint64_t>(b_idx) * batch_stride + static_cast<uint64_t>(h_idx) * head_stride;

        bool next_q0_prefetched = false;
        for (uint32_t p = 0u; p < P; ++p) {
            const uint32_t g_cur = g_panel + p;
            const uint32_t s_cur = g_cur % kSpSlots;
            const uint32_t sc4   = g_cur & 3u;
            uint32_t k0, n_tiles;
            a3_calc_k0_n(p, num_kv_tiles, rem_tail, k0, n_tiles);
            const bool is_full6 = (n_tiles == kPanelTiles) && (static_cast<int32_t>((k0 + kPanelTiles) * kBN) <= used_seqlen);

            if (!next_q0_prefetched) FftsSync::WaitGroup(FftsSync::kFlagCubeDone);
            const bool cur_q0_prefetched = next_q0_prefetched;
            next_q0_prefetched = false;

            __gm__ const WsOType* ws_O0_ptr = nullptr;
            __gm__ const WsOType* ws_O1_ptr = nullptr;
            uint32_t p_o = 0u, so4 = 0u;
            bool o_has_q1 = false, o_from_prev = false;
            if (g_cur >= o_delay) {
                FftsSync::WaitGroup(FftsSync::kFlagCubeODone);
                so4 = (g_cur - o_delay) & 3u;
                if (p >= o_delay) { p_o = p - o_delay; o_has_q1 = has_q1; }
                else              { p_o = P - o_delay + p; o_has_q1 = prev_has_q1; o_from_prev = true; }
                ws_O0_ptr = ws_O0[so4];
                ws_O1_ptr = o_has_q1 ? ws_O1[so4] : nullptr;
            }

            const bool do_fin = (o_from_prev && p_o == (P - 1u));
            bool can_prefetch_next_p = false;
            if (L == 2u && is_full6 && has_q1 && !do_fin && (p + 1u < P)) {
                uint32_t nk0, nn;
                a3_calc_k0_n(p + 1u, num_kv_tiles, rem_tail, nk0, nn);
                if (nn == kPanelTiles && static_cast<int32_t>((nk0 + kPanelTiles) * kBN) <= used_seqlen) {
                    can_prefetch_next_p = true;
                }
            }

            if (is_full6) {
                __gm__ half* q0_pref = has_q1 ? ws_SP1[s_cur] : nullptr;
                aiv.process_panel6(0u, p, sc4, ws_SP0[s_cur], ws_O0_ptr, p_o, so4, !has_q1, cur_q0_prefetched, q0_pref);
                if (has_q1) {
                    __gm__ half* q1_pref = nullptr;
                    if (can_prefetch_next_p) {
                        FftsSync::WaitGroup(FftsSync::kFlagCubeDone);
                        const uint32_t sn = (g_cur + 1u) % kSpSlots;
                        q1_pref = ws_SP0[sn];
                        next_q0_prefetched = true;
                    }
                    aiv.process_panel6(1u, p, sc4, ws_SP1[s_cur], ws_O1_ptr, p_o, so4, true, true, q1_pref);
                } else if (ws_O1_ptr != nullptr) {
                    aiv.apply_O_from_gm(1u, ws_O1_ptr, p_o, so4);
                }
            } else {
                aiv.process_panel_tail(0u, p, sc4, k0, n_tiles, ws_SP0[s_cur], ws_O0_ptr, p_o, so4, !has_q1);
                if (has_q1) {
                    aiv.process_panel_tail(1u, p, sc4, k0, n_tiles, ws_SP1[s_cur], ws_O1_ptr, p_o, so4, true);
                } else if (ws_O1_ptr != nullptr) {
                    aiv.apply_O_from_gm(1u, ws_O1_ptr, p_o, so4);
                }
            }

            if (do_fin) {
                aiv.finalize_and_store(0u, prev_o_head, prev_q0_row, aiv.ub_l_saved[0]);
                if (prev_has_q1) aiv.finalize_and_store(1u, prev_o_head, prev_q1_row, aiv.ub_l_saved[1]);
            }
        }

        vadds(aiv.ub_l_saved[0], aiv.ub_l_prev[0], 0.0f, 1, 1, 1, 8, 8);
        if (has_q1) vadds(aiv.ub_l_saved[1], aiv.ub_l_prev[1], 0.0f, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        g_panel += P;
        prev_valid  = true;
        prev_has_q1 = has_q1;
        prev_o_head = o_head;
        prev_q0_row = q0_start + static_cast<int32_t>(aiv_row_offset);
        prev_q1_row = q1_start + static_cast<int32_t>(aiv_row_offset);
        last_o_head = o_head;
        last_q0_row = prev_q0_row;
        last_q1_row = prev_q1_row;
        last_has_q1 = has_q1;
    }

    if (prev_valid) {
        aiv.drain_p45_mte3();
        for (uint32_t d = 0u; d < o_delay; ++d) {
            const uint32_t go  = g_panel - o_delay + d;
            const uint32_t so4 = go & 3u;
            const uint32_t p_o = P - o_delay + d;
            FftsSync::WaitGroup(FftsSync::kFlagCubeODone);
            aiv.apply_O_from_gm(0u, ws_O0[so4], p_o, so4);
            if (last_has_q1) aiv.apply_O_from_gm(1u, ws_O1[so4], p_o, so4);
        }
        aiv.finalize_and_store(0u, last_o_head, last_q0_row, aiv.ub_l_saved[0]);
        if (last_has_q1) aiv.finalize_and_store(1u, last_o_head, last_q1_row, aiv.ub_l_saved[1]);
    }

    // Zero any trailing pure-padding Q tiles (qt in [num_kv_tiles, total_q_tiles_per_head))
    if (total_q_tiles_per_head > num_kv_tiles) {
        const uint32_t pad_tiles_per_head = total_q_tiles_per_head - num_kv_tiles;
        const uint32_t total_pad_tiles    = total_heads * pad_tiles_per_head;
        for (uint32_t pi = aic_id; pi < total_pad_tiles; pi += num_aics) {
            const uint32_t bh_idx = pi / pad_tiles_per_head;
            const uint32_t pt     = pi - bh_idx * pad_tiles_per_head;
            const uint32_t qt     = num_kv_tiles + pt;
            const uint32_t b_idx  = bh_idx / static_cast<uint32_t>(H);
            const uint32_t h_idx  = bh_idx - b_idx * static_cast<uint32_t>(H);
            __gm__ OutType* o_head = o_gm + static_cast<uint64_t>(b_idx) * batch_stride + static_cast<uint64_t>(h_idx) * head_stride;
            aiv.zero_padding_rows(o_head, static_cast<int32_t>(qt * kBM + aiv_row_offset));
        }
    }

    pipe_barrier(PIPE_ALL);
#endif // __DAV_VEC__
}

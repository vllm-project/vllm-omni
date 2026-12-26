// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

#pragma once

#include <cstdint>

// Shared flag buffer layout constants (must match sio_ipc_ctx.h)
#define MC2_MAX_MTILES_C          256
#define MC2_MAX_NTILES_C          64
#define MC2_MAX_AIVS_C            64
#define MC2_RING_SLOTS_C          2
#define MC2_MAX_RING_SLOTS_C      16
#define MC2_FLAG_STRIDE_U64_C     8

#define MC2_AIC_READY_BASE_C      0ULL
#define MC2_BAND_READY_BASE_C     (256ULL * 64ULL * 8ULL)
#define MC2_LOCAL_RING_FREE_BASE_C (MC2_BAND_READY_BASE_C + 256ULL * 8ULL)
#define MC2_PEER_RING_FREE_BASE_C  (MC2_LOCAL_RING_FREE_BASE_C + 16ULL * 8ULL)
#define MC2_P2P_READY_BASE_C      (MC2_PEER_RING_FREE_BASE_C + 16ULL * 8ULL)
#define MC2_P2P_DONE_BASE_C       (MC2_P2P_READY_BASE_C + 64ULL * 8ULL)

// Epilogue mode constants
// mode 0: h = res + gate * (local + peer + bias); out_mod = RMSNorm(h, gamma, eps) * (1 + scale) + shift
// mode 1: h = res + gate * (local + peer + bias); out_mod = LayerNorm(h, gamma, eps) * (1 + scale) + shift
// mode 2: h = res + gate * (local + peer + bias); (out_mod unused)
#define MC2_MODE_RMSNORM_ADALN    0
#define MC2_MODE_LAYERNORM_ADALN  1
#define MC2_MODE_PURE_AR_RES      2

// Kernel parameter descriptor passed by value into CCE kernels (POD, 64-bit aligned)
struct Mc2EpilogueParams {
    uint64_t residual_ptr;   // optional [M, N] BF16 (0 if absent)
    uint64_t bias_ptr;       // optional [N] BF16 (0 if absent)
    uint64_t gate_ptr;       // optional [N] or [M, N] BF16 (0 if absent)
    uint64_t gamma_ptr;      // optional [N] BF16 (0 if absent)
    uint64_t scale_ptr;      // optional [N] or [M, N] BF16 (0 if absent)
    uint64_t shift_ptr;      // optional [N] or [M, N] BF16 (0 if absent)
    uint64_t out_hidden_ptr; // [M, N] BF16 (required)
    uint64_t out_mod_ptr;    // [M, N] BF16 (required if mode != 2)
    int64_t  gate_stride;    // 0: broadcast [N], -1: 2-seg [2,N] (row0=text,row1=img), >0: per-row [M,N]
    int64_t  scale_stride;   // 0: broadcast [N], -1: 2-seg [2,N] (row0=text,row1=img), >0: per-row [M,N]
    int64_t  shift_stride;   // 0: broadcast [N], -1: 2-seg [2,N] (row0=text,row1=img), >0: per-row [M,N]
    float    eps;
    int32_t  mode;           // 0, 1, 2
    int64_t  n_text;         // 0: disabled; >0: rows [0, n_text) use row 0 (text), [n_text, M) use row 1 (image)
};

// ============================================================================
// Host + Device unified band geometry macros (guaranteed identical on host & CCE)
// ============================================================================
// When M is not a multiple of 128 and num_m_tiles > 1 (e.g. M=16416 = 128*128 + 32),
// isolate the partial tail M-tile into its own final band so AIV end-of-call tail is ~4 us.
#define MC2_USE_TINY_TAIL(M_, num_m_tiles_, grp_m_)                                            \
    ((((M_) & 127) != 0) && ((num_m_tiles_) > 1) && ((grp_m_) > 1) &&                          \
     ((((num_m_tiles_) - 1 + (grp_m_) - 1) / (grp_m_) + 1) <= MC2_MAX_MTILES_C))

#define MC2_COMPUTE_NUM_BANDS(M_, num_m_tiles_, grp_m_)                                        \
    (MC2_USE_TINY_TAIL((M_), (num_m_tiles_), (grp_m_))                                         \
         ? (((num_m_tiles_) - 1 + (grp_m_) - 1) / (grp_m_) + 1)                                \
         : (((num_m_tiles_) + (grp_m_) - 1) / (grp_m_)))

#ifdef __cplusplus
extern "C" {
#endif

void launch_p2p_reduce_add_rms_tp2(
    const void* local_x,
    void* local_sio_data,
    void* peer_sio_data,
    uint64_t* local_sio_flag,
    uint64_t* peer_sio_flag,
    int64_t M,
    int64_t D,
    int64_t ipc_buf_bytes,
    uint64_t seq_base,
    Mc2EpilogueParams ep,
    uint32_t num_aiv,
    void* stream);

void launch_mc2_gemm_tp2(
    const void* x_gm,
    const void* w_gm,
    void* local_own_base,
    void* local_ipc_base,
    void* peer_ipc_base,
    uint64_t* local_sio_flag,
    uint64_t* peer_sio_flag,
    int64_t M,
    int64_t K,
    int64_t N,
    int64_t ring_slot_elems,
    uint64_t band_tag_base,
    uint64_t l2_cache_offset,
    int32_t group_m,
    int32_t w_is_nz,
    Mc2EpilogueParams ep,
    uint32_t num_aic,
    void* stream);

#ifdef __cplusplus
}
#endif

// ============================================================================
// Device-side pure CCE helpers (compiled by bisheng -x asc --npu-arch=dav-2201)
// ============================================================================
#if defined(__DAV_C220_CUBE__) || defined(__DAV_C220_VEC__)

__aicore__ inline void mc2_init_soc_state_aic() {
#ifdef __DAV_C220_CUBE__
    set_atomic_none();
    set_l1_3d_size(0ULL);
    set_padding(0ULL);
    set_nd_para(1ULL);
#endif
}

__aicore__ inline void mc2_init_soc_state_aiv() {
#ifdef __DAV_C220_VEC__
    set_atomic_none();
    set_mask_norm();
    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
#endif
}

__aicore__ inline void mc2_signal_flag(__gm__ uint64_t* flag_ptr, uint64_t val) {
    *reinterpret_cast<volatile __gm__ uint64_t*>(flag_ptr) = val;
    dcci(reinterpret_cast<__gm__ void*>(flag_ptr), cache_line_t::SINGLE_CACHE_LINE, dcci_dst_t::CACHELINE_OUT);
}

__aicore__ inline void mc2_wait_flag_ge(__gm__ uint64_t* flag_ptr, uint64_t target) {
    while (true) {
        dcci(reinterpret_cast<__gm__ void*>(flag_ptr), cache_line_t::SINGLE_CACHE_LINE, dcci_dst_t::CACHELINE_OUT);
        uint64_t v = *reinterpret_cast<volatile __gm__ uint64_t*>(flag_ptr);
        if (v >= target) {
            break;
        }
    }
}

__aicore__ inline void mc2_wait_flag_ge_backoff(__gm__ uint64_t* flag_ptr, uint64_t target, int32_t spins = 128) {
    while (true) {
        dcci(reinterpret_cast<__gm__ void*>(flag_ptr), cache_line_t::SINGLE_CACHE_LINE, dcci_dst_t::CACHELINE_OUT);
        uint64_t v = *reinterpret_cast<volatile __gm__ uint64_t*>(flag_ptr);
        if (v >= target) {
            break;
        }
        // Gentle scalar backoff prevents L2/SIO bus contention with active Cube cores
        volatile int32_t sink = 0;
        for (int32_t i = 0; i < spins; ++i) {
            sink += i;
        }
    }
}

__aicore__ inline void mc2_wait_flag_ge_exp(__gm__ uint64_t* flag_ptr, uint64_t target) {
    int32_t spins = 8;
    while (true) {
        dcci(reinterpret_cast<__gm__ void*>(flag_ptr), cache_line_t::SINGLE_CACHE_LINE, dcci_dst_t::CACHELINE_OUT);
        uint64_t v = *reinterpret_cast<volatile __gm__ uint64_t*>(flag_ptr);
        if (v >= target) {
            break;
        }
        // Adaptive exponential backoff (8 -> 16 -> ... -> 256): 0 overhead on immediate hit,
        // lowers spin-wait power and prevents L2/SIO bus contention with active Cube cores.
        volatile int32_t sink = 0;
        for (int32_t i = 0; i < spins; ++i) {
            sink += i;
        }
        if (spins < 256) {
            spins <<= 1;
        }
    }
}

__aicore__ inline void mc2_band_bounds(
    int64_t b, int64_t M, int64_t num_m_tiles, int64_t grp_m,
    int64_t& m_grp, int64_t& m_end)
{
    if (MC2_USE_TINY_TAIL(M, num_m_tiles, grp_m)) {
        int64_t body_m = num_m_tiles - 1;
        int64_t body_bands = (body_m + grp_m - 1) / grp_m;
        if (b < body_bands) {
            m_grp = b * grp_m;
            m_end = m_grp + grp_m;
            if (m_end > body_m) m_end = body_m;
        } else {
            m_grp = body_m;
            m_end = num_m_tiles;
        }
    } else {
        m_grp = b * grp_m;
        m_end = m_grp + grp_m;
        if (m_end > num_m_tiles) m_end = num_m_tiles;
    }
}

// Cumulative-offset rotated slice: keeps contiguous per-AIC column locality within each band
// while guaranteeing max-min <= 1 tile across all AIC cores across the entire kernel.
__aicore__ inline void mc2_band_slice_rot(
    int64_t cum_tiles, int64_t T_b, int64_t cid, int64_t cnum,
    int64_t& start, int64_t& end)
{
    int64_t q = T_b / cnum;
    int64_t rem = T_b - q * cnum;
    int64_t rot = cum_tiles % cnum;
    int64_t extra_before = 0;
    if (rem > 0) {
        int64_t rot_end = rot + rem;
        if (rot_end <= cnum) {
            if (cid > rot) {
                int64_t hi = (cid < rot_end) ? cid : rot_end;
                extra_before = hi - rot;
            }
        } else {
            int64_t wrap = rot_end - cnum;
            extra_before = (cid < wrap) ? cid : wrap;
            if (cid > rot) {
                extra_before += (cid - rot);
            }
        }
    }
    int64_t c_rel = cid - rot;
    if (c_rel < 0) c_rel += cnum;
    int64_t cnt = q + ((c_rel < rem) ? 1 : 0);
    start = cid * q + extra_before;
    end = start + cnt;
}

// Hardware FFTS+ AIV-only cross-core barrier (mode=0x0, zero GM/L2 traffic, zero power while waiting)
#define MC2_AIV_HW_BARRIER(TRIGGER_PIPE, FLAG_ID)                                    \
    do {                                                                             \
        ffts_cross_core_sync((TRIGGER_PIPE), static_cast<uint16_t>(0x1U | (((FLAG_ID) & 0xFU) << 8U))); \
        wait_flag_dev(static_cast<int64_t>(FLAG_ID));                                \
    } while (0)

#endif // __DAV_C220_CUBE__ || __DAV_C220_VEC__

#if defined(__DAV_C220_VEC__)

// Vector helpers over D elements (D multiple of 16, D <= 16320)
__aicore__ inline void vec_bf16_to_f32(__ubuf__ float* dst, __ubuf__ bfloat16_t* src, int32_t D) {
    int32_t full = D >> 6; // / 64
    int32_t rem  = D & 63;
    if (full > 0) {
        set_vector_mask(0x0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vconv_bf162f32(dst, src, static_cast<uint8_t>(full), 1, 1, 8, 4);
    }
    if (rem > 0) {
        uint64_t mask = (1ULL << rem) - 1ULL;
        set_vector_mask(0x0ULL, mask);
        vconv_bf162f32(dst + (full << 6), src + (full << 6), 1, 1, 1, 8, 4);
        set_vector_mask(0x0ULL, 0xFFFFFFFFFFFFFFFFULL);
    }
}

__aicore__ inline void vec_f32_to_bf16(__ubuf__ bfloat16_t* dst, __ubuf__ float* src, int32_t D) {
    int32_t full = D >> 6;
    int32_t rem  = D & 63;
    if (full > 0) {
        set_vector_mask(0x0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vconv_f322bf16r(dst, src, static_cast<uint8_t>(full), 1, 1, 4, 8);
    }
    if (rem > 0) {
        uint64_t mask = (1ULL << rem) - 1ULL;
        set_vector_mask(0x0ULL, mask);
        vconv_f322bf16r(dst + (full << 6), src + (full << 6), 1, 1, 1, 4, 8);
        set_vector_mask(0x0ULL, 0xFFFFFFFFFFFFFFFFULL);
    }
}

__aicore__ inline void vec_add_f32(__ubuf__ float* dst, __ubuf__ float* s0, __ubuf__ float* s1, int32_t D) {
    int32_t full = D >> 6;
    int32_t rem  = D & 63;
    if (full > 0) {
        set_vector_mask(0x0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vadd(dst, s0, s1, static_cast<uint8_t>(full), 1, 1, 1, 8, 8, 8);
    }
    if (rem > 0) {
        uint64_t mask = (1ULL << rem) - 1ULL;
        set_vector_mask(0x0ULL, mask);
        vadd(dst + (full << 6), s0 + (full << 6), s1 + (full << 6), 1, 1, 1, 1, 8, 8, 8);
        set_vector_mask(0x0ULL, 0xFFFFFFFFFFFFFFFFULL);
    }
}

__aicore__ inline void vec_mul_f32(__ubuf__ float* dst, __ubuf__ float* s0, __ubuf__ float* s1, int32_t D) {
    int32_t full = D >> 6;
    int32_t rem  = D & 63;
    if (full > 0) {
        set_vector_mask(0x0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vmul(dst, s0, s1, static_cast<uint8_t>(full), 1, 1, 1, 8, 8, 8);
    }
    if (rem > 0) {
        uint64_t mask = (1ULL << rem) - 1ULL;
        set_vector_mask(0x0ULL, mask);
        vmul(dst + (full << 6), s0 + (full << 6), s1 + (full << 6), 1, 1, 1, 1, 8, 8, 8);
        set_vector_mask(0x0ULL, 0xFFFFFFFFFFFFFFFFULL);
    }
}

__aicore__ inline void vec_muls_f32(__ubuf__ float* dst, __ubuf__ float* s0, float val, int32_t D) {
    int32_t full = D >> 6;
    int32_t rem  = D & 63;
    if (full > 0) {
        set_vector_mask(0x0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vmuls(dst, s0, val, static_cast<uint8_t>(full), 1, 1, 8, 8);
    }
    if (rem > 0) {
        uint64_t mask = (1ULL << rem) - 1ULL;
        set_vector_mask(0x0ULL, mask);
        vmuls(dst + (full << 6), s0 + (full << 6), val, 1, 1, 1, 8, 8);
        set_vector_mask(0x0ULL, 0xFFFFFFFFFFFFFFFFULL);
    }
}

__aicore__ inline void vec_adds_f32(__ubuf__ float* dst, __ubuf__ float* s0, float val, int32_t D) {
    int32_t full = D >> 6;
    int32_t rem  = D & 63;
    if (full > 0) {
        set_vector_mask(0x0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vadds(dst, s0, val, static_cast<uint8_t>(full), 1, 1, 8, 8);
    }
    if (rem > 0) {
        uint64_t mask = (1ULL << rem) - 1ULL;
        set_vector_mask(0x0ULL, mask);
        vadds(dst + (full << 6), s0 + (full << 6), val, 1, 1, 1, 8, 8);
        set_vector_mask(0x0ULL, 0xFFFFFFFFFFFFFFFFULL);
    }
}

// Compute exact FP32 sum over D elements in src_f32 using vcadd + scalar finalize.
// ub_red must have space for at least ((D + 63)/64 + 8) floats (aligned to 32B).
__aicore__ inline float vec_reduce_sum_f32(__ubuf__ float* src_f32, __ubuf__ float* ub_red, int32_t D) {
    int32_t full = D >> 6;
    int32_t rem  = D & 63;
    int32_t n_partials = full;
    if (full > 0) {
        set_vector_mask(0x0ULL, 0xFFFFFFFFFFFFFFFFULL);
        vcadd(ub_red, src_f32, static_cast<uint8_t>(full), 1, 1, 8, 0);
    }
    if (rem > 0) {
        uint64_t mask = (1ULL << rem) - 1ULL;
        set_vector_mask(0x0ULL, mask);
        vcadd(ub_red + full, src_f32 + (full << 6), 1, 1, 1, 8, 0);
        set_vector_mask(0x0ULL, 0xFFFFFFFFFFFFFFFFULL);
        n_partials += 1;
    }
    set_flag(PIPE_V, PIPE_S, EVENT_ID6);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
    float acc = 0.0f;
    for (int32_t i = 0; i < n_partials; ++i) {
        acc += ub_red[i];
    }
    return acc;
}

// Exact hardware IEEE-754 FP32 rsqrt via 1-element vsqrt on UB + scalar reciprocal
__aicore__ inline float vec_rsqrt_scalar(float x, __ubuf__ float* ub_scratch) {
    ub_scratch[0] = x;
    set_flag(PIPE_S, PIPE_V, EVENT_ID6);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID6);
    set_vector_mask(0x0ULL, 0x1ULL);
    vsqrt(ub_scratch, ub_scratch, 1, 1, 1, 8, 8);
    set_vector_mask(0x0ULL, 0xFFFFFFFFFFFFFFFFULL);
    set_flag(PIPE_V, PIPE_S, EVENT_ID6);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
    return 1.0f / ub_scratch[0];
}

// Preloaded broadcast BF16 parameters in UB (nullptr if absent or per-row)
struct AivBcastCache {
    __ubuf__ bfloat16_t* bias;
    __ubuf__ bfloat16_t* gate;
    __ubuf__ bfloat16_t* gamma;
    __ubuf__ bfloat16_t* scale;
    __ubuf__ bfloat16_t* shift;
    int32_t next_ub_off; // byte offset after broadcast cache (256B aligned)
};

__aicore__ inline __ubuf__ bfloat16_t* aiv_load_bcast_one(
    uint64_t ptr, uint16_t nblk, int32_t row_bytes_aligned, int32_t& off)
{
    if (ptr == 0) return nullptr;
    __ubuf__ bfloat16_t* dst = (__ubuf__ bfloat16_t*)(uintptr_t)off;
    copy_gm_to_ubuf(dst, (__gm__ bfloat16_t*)(uintptr_t)ptr, 0, 1, nblk, 0, 0);
    off += row_bytes_aligned;
    return dst;
}

__aicore__ inline AivBcastCache aiv_preload_bcast(const Mc2EpilogueParams& ep, int32_t D) {
    AivBcastCache c{};
    int32_t row_bytes_aligned = ((D * 2 + 255) / 256) * 256;
    uint16_t nblk = static_cast<uint16_t>((D * 2) >> 5);
    // Reserve first 4 KB of UB for compiler scalar stack frame; never alias UB offset 0.
    int32_t off = 4096;

    c.bias  = aiv_load_bcast_one(ep.bias_ptr, nblk, row_bytes_aligned, off);
    c.gate  = (ep.gate_ptr != 0 && ep.gate_stride == 0)
                  ? aiv_load_bcast_one(ep.gate_ptr, nblk, row_bytes_aligned, off) : nullptr;
    c.gamma = aiv_load_bcast_one(ep.gamma_ptr, nblk, row_bytes_aligned, off);
    c.scale = (ep.scale_ptr != 0 && ep.scale_stride == 0)
                  ? aiv_load_bcast_one(ep.scale_ptr, nblk, row_bytes_aligned, off) : nullptr;
    c.shift = (ep.shift_ptr != 0 && ep.shift_stride == 0)
                  ? aiv_load_bcast_one(ep.shift_ptr, nblk, row_bytes_aligned, off) : nullptr;

    if (off > 4096) {
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    }
    c.next_ub_off = off;
    return c;
}

// Compute fused epilogue for ONE row already loaded in ub_loc, ub_peer, ub_res (optional).
// Writes BF16 results into ub_out_h (and ub_out_m if mode != 2).
// Note: ub_out_h may alias ub_loc, ub_out_m may alias ub_peer (after conversion to FP32).
__aicore__ inline void aiv_compute_row_epilogue(
    __ubuf__ bfloat16_t* ub_loc,
    __ubuf__ bfloat16_t* ub_peer,
    __ubuf__ bfloat16_t* ub_res,
    __ubuf__ bfloat16_t* ub_aux,    // scratch BF16 for per-row gate/scale/shift loads
    __ubuf__ bfloat16_t* ub_out_h,
    __ubuf__ bfloat16_t* ub_out_m,
    __ubuf__ float* ub_f32_h,
    __ubuf__ float* ub_f32_tmp,
    __ubuf__ float* ub_red,
    const AivBcastCache& bc,
    const Mc2EpilogueParams& ep,
    int64_t row_idx,
    int32_t D)
{
    int32_t nblk = (D * 2) >> 5;

    // 1. y = bf16_to_f32(loc) + bf16_to_f32(peer)
    vec_bf16_to_f32(ub_f32_h, ub_loc, D);
    vec_bf16_to_f32(ub_f32_tmp, ub_peer, D);
    pipe_barrier(PIPE_V);
    vec_add_f32(ub_f32_h, ub_f32_h, ub_f32_tmp, D);
    pipe_barrier(PIPE_V);

    // 2. Optional bias
    if (bc.bias != nullptr) {
        vec_bf16_to_f32(ub_f32_tmp, bc.bias, D);
        pipe_barrier(PIPE_V);
        vec_add_f32(ub_f32_h, ub_f32_h, ub_f32_tmp, D);
        pipe_barrier(PIPE_V);
    }

    // 3. Optional gate
    if (ep.gate_ptr != 0) {
        __ubuf__ bfloat16_t* g_ub = bc.gate;
        if (g_ub == nullptr) {
            int64_t g_off = (ep.gate_stride < 0)
                                ? ((row_idx < ep.n_text) ? 0LL : static_cast<int64_t>(D))
                                : (row_idx * ep.gate_stride);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
            copy_gm_to_ubuf(ub_aux, reinterpret_cast<__gm__ bfloat16_t*>(ep.gate_ptr) + g_off,
                            0, 1, static_cast<uint16_t>(nblk), 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
            g_ub = ub_aux;
        }
        vec_bf16_to_f32(ub_f32_tmp, g_ub, D);
        pipe_barrier(PIPE_V);
        vec_mul_f32(ub_f32_h, ub_f32_h, ub_f32_tmp, D);
        pipe_barrier(PIPE_V);
    }

    // 4. Optional residual
    if (ep.residual_ptr != 0) {
        vec_bf16_to_f32(ub_f32_tmp, ub_res, D);
        pipe_barrier(PIPE_V);
        vec_add_f32(ub_f32_h, ub_f32_h, ub_f32_tmp, D);
        pipe_barrier(PIPE_V);
    }

    // 5. Convert h -> out_hidden BF16
    vec_f32_to_bf16(ub_out_h, ub_f32_h, D);

    if (ep.mode == MC2_MODE_PURE_AR_RES) {
        return;
    }

    float inv_D = 1.0f / static_cast<float>(D);

    if (ep.mode == MC2_MODE_RMSNORM_ADALN) {
        // 6a. RMSNorm: rms = rsqrt(mean(h^2) + eps)
        vec_mul_f32(ub_f32_tmp, ub_f32_h, ub_f32_h, D);
        pipe_barrier(PIPE_V);
        float sum_sq = vec_reduce_sum_f32(ub_f32_tmp, ub_red, D);
        float inv_rms = vec_rsqrt_scalar(sum_sq * inv_D + ep.eps, ub_red);
        vec_muls_f32(ub_f32_h, ub_f32_h, inv_rms, D);
        pipe_barrier(PIPE_V);
    } else {
        // 6b. LayerNorm: centered = h - mean(h); var = mean(centered^2); normed = centered * rsqrt(var + eps)
        float sum_h = vec_reduce_sum_f32(ub_f32_h, ub_red, D);
        float neg_mean = -(sum_h * inv_D);
        vec_adds_f32(ub_f32_h, ub_f32_h, neg_mean, D);
        pipe_barrier(PIPE_V);
        vec_mul_f32(ub_f32_tmp, ub_f32_h, ub_f32_h, D);
        pipe_barrier(PIPE_V);
        float sum_var = vec_reduce_sum_f32(ub_f32_tmp, ub_red, D);
        float inv_std = vec_rsqrt_scalar(sum_var * inv_D + ep.eps, ub_red);
        vec_muls_f32(ub_f32_h, ub_f32_h, inv_std, D);
        pipe_barrier(PIPE_V);
    }

    // 7. Optional gamma (norm weight)
    if (bc.gamma != nullptr) {
        vec_bf16_to_f32(ub_f32_tmp, bc.gamma, D);
        pipe_barrier(PIPE_V);
        vec_mul_f32(ub_f32_h, ub_f32_h, ub_f32_tmp, D);
        pipe_barrier(PIPE_V);
    }

    // 8. Optional AdaLN scale: normed *= (1 + scale)
    if (ep.scale_ptr != 0) {
        __ubuf__ bfloat16_t* sc_ub = bc.scale;
        if (sc_ub == nullptr) {
            int64_t sc_off = (ep.scale_stride < 0)
                                 ? ((row_idx < ep.n_text) ? 0LL : static_cast<int64_t>(D))
                                 : (row_idx * ep.scale_stride);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
            copy_gm_to_ubuf(ub_aux, reinterpret_cast<__gm__ bfloat16_t*>(ep.scale_ptr) + sc_off,
                            0, 1, static_cast<uint16_t>(nblk), 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
            sc_ub = ub_aux;
        }
        vec_bf16_to_f32(ub_f32_tmp, sc_ub, D);
        pipe_barrier(PIPE_V);
        vec_adds_f32(ub_f32_tmp, ub_f32_tmp, 1.0f, D);
        pipe_barrier(PIPE_V);
        vec_mul_f32(ub_f32_h, ub_f32_h, ub_f32_tmp, D);
        pipe_barrier(PIPE_V);
    }

    // 9. Optional AdaLN shift: normed += shift
    if (ep.shift_ptr != 0) {
        __ubuf__ bfloat16_t* sh_ub = bc.shift;
        if (sh_ub == nullptr) {
            int64_t sh_off = (ep.shift_stride < 0)
                                 ? ((row_idx < ep.n_text) ? 0LL : static_cast<int64_t>(D))
                                 : (row_idx * ep.shift_stride);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
            copy_gm_to_ubuf(ub_aux, reinterpret_cast<__gm__ bfloat16_t*>(ep.shift_ptr) + sh_off,
                            0, 1, static_cast<uint16_t>(nblk), 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
            sh_ub = ub_aux;
        }
        vec_bf16_to_f32(ub_f32_tmp, sh_ub, D);
        pipe_barrier(PIPE_V);
        vec_add_f32(ub_f32_h, ub_f32_h, ub_f32_tmp, D);
        pipe_barrier(PIPE_V);
    }

    // 10. Convert modulated output -> out_mod BF16
    vec_f32_to_bf16(ub_out_m, ub_f32_h, D);
}

#endif // __DAV_C220_VEC__

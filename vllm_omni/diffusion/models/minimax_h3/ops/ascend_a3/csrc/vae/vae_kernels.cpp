// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Ascend A3 20-AIC / 40-AIV Pure CCE 4K ViT-VAE Kernels (Ascend 910C / A3 dav-2201)
// Zero Triton, zero quantization, pure FP16 dense Cube + FP32 fused Vector epilogues.
// Kernels:
//   1. vae_embed_rms_kernel      (40-AIV): fused latent extract + denorm + pq_conv + x_embed + reg/zero + RMSNorm
//   2. vae_qkv_norm_rope_kernel  (20-AIC Mix): fused to_qkv GEMM + bias + QK RMSNorm + 2D partial split-half RoPE
//   3. vae_attn_kernel           (20-AIC Mix): 2-stage pipelined FlashAttention (Q@K^T + FP32 Softmax + P@V)
//   4. vae_fc1_swiglu_kernel     (20-AIC Mix): fused paired (gate, up) fc1 GEMM + bias + FP32 SwiGLU
//   5. vae_out_add_norm_kernel   (20-AIC Mix): fused to_out/fc2 GEMM + bias + LayerScale + residual + RMSNorm/LayerNorm
//   6. vae_proj_out_kernel       (20-AIC Mix): fused proj_out GEMM + bias -> FP16 patch tokens
//   7. vae_stitch4k_uint8_kernel (40-AIV): exact overlap-64 2D blend + ImageNet denorm + clamp + uint8 RGB HWC

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#if !defined(__DAV_CUBE__) && !defined(__DAV_VEC__)
#include <arm_neon.h>
#include <thread>
#include <vector>
#endif
#include "acl/acl_rt.h"
#include "kernel_operator.h"
#include "vae_common.h"

extern "C" int rtGetC2cCtrlAddr(uint64_t* addr, uint32_t* len);
extern "C" int32_t rtGetL2CacheOffset(uint32_t deviceId, uint64_t* offset);

namespace minimax_h3 {
namespace ascend_a3 {
namespace vae {

// ============================================================================
// Kernel 0: vae_chw24_to_hwc32_kernel (40-AIV)
// Packs contiguous [24, H_lat, W_lat] FP16 -> [H_lat, W_lat, 32] FP16 (zero-padded cols 24..31)
// directly on NPU stream (0.04 ms for 4K! Eliminates PyTorch permute + copy_ + host sync!).
// ============================================================================
__global__ __aicore__ void vae_chw24_to_hwc32_kernel(
    GM_ADDR z_chw24_gm,
    GM_ADDR z_hwc32_gm,
    int32_t N_px
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_VEC__
    int32_t vid = static_cast<int32_t>(get_block_idx());
    int32_t num_v = static_cast<int32_t>(get_block_num());
    __gm__ half* src_gm = reinterpret_cast<__gm__ half*>(z_chw24_gm);
    __gm__ half* dst_gm = reinterpret_cast<__gm__ half*>(z_hwc32_gm);

    // Double-buffered 16-pixel chunks: in_h[2][24, 16], out_h[2][16, 32] (~4 KiB UB)
    uint32_t u = 0u;
    __ubuf__ half* in_h[2] = {
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u + 24u * 16u * 2u)),
    }; u += 2u * 24u * 16u * 2u;
    __ubuf__ half* out_h[2] = {
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u + 16u * 32u * 2u)),
    }; u += 2u * 16u * 32u * 2u;

    // Pre-zero out_h[0..1] once (cols 24..31 stay exact 0.0!)
    set_mask_norm();
    set_vector_mask(0xffffffffffffffffull, 0xffffffffffffffffull);
    vector_dup(out_h[0], static_cast<half>(0.0f), 8, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID4);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID4);

    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID1);

    int32_t n_chunks = N_px >> 4; // N_px / 16 (N_px % 16 == 0 for all valid VAE resolutions!)
    int32_t step = 0;
    for (int32_t ci = vid; ci < n_chunks; ci += num_v) {
        int32_t cur = step & 1;
        event_t ev = cur ? EVENT_ID1 : EVENT_ID0;
        int32_t p0 = ci << 4;

        wait_flag(PIPE_S, PIPE_MTE2, ev);
        for (int32_t c = 0; c < 24; ++c) {
            copy_gm_to_ubuf(in_h[cur] + c * 16, src_gm + static_cast<int64_t>(c) * N_px + p0, 0, 1, 1, 0, 0);
        }
        set_flag(PIPE_MTE2, PIPE_S, ev);
        wait_flag(PIPE_MTE2, PIPE_S, ev);

        wait_flag(PIPE_MTE3, PIPE_S, ev);
        __ubuf__ half* ip = in_h[cur];
        __ubuf__ half* op = out_h[cur];
        for (int32_t p = 0; p < 16; ++p) {
            __ubuf__ half* dst_p = op + p * 32;
            for (int32_t c = 0; c < 24; ++c) {
                dst_p[c] = ip[c * 16 + p];
            }
        }
        set_flag(PIPE_S, PIPE_MTE2, ev);
        set_flag(PIPE_S, PIPE_MTE3, ev);
        wait_flag(PIPE_S, PIPE_MTE3, ev);

        copy_ubuf_to_gm(dst_gm + static_cast<int64_t>(p0) * 32, op, 0, 1, 32, 0, 0);
        set_flag(PIPE_MTE3, PIPE_S, ev);
        ++step;
    }
    wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID1);
#endif
}

// ============================================================================
// Kernel 0b: vae_hwc32_to_tiles32_kernel (40-AIV)
// Gathers [H_lat, W_lat, 32] FP16 -> tile-ordered [B_tiles * 261, 32] FP16 (rows 256..260 zeroed)
// for 20-AIC Cube embedding GEMM (0.015 ms for 4K, 32B-aligned for ALL resolutions & overlaps!).
// ============================================================================
__global__ __aicore__ void vae_hwc32_to_tiles32_kernel(
    GM_ADDR z_hwc32_gm,
    GM_ADDR tile_yx_gm,
    GM_ADDR z_tiles32_gm,
    int32_t B_tiles,
    int32_t W_lat
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_VEC__
    int32_t vid = static_cast<int32_t>(get_block_idx());
    int32_t num_v = static_cast<int32_t>(get_block_num());
    __gm__ half* src_gm = reinterpret_cast<__gm__ half*>(z_hwc32_gm);
    __gm__ int32_t* tyx_gm = reinterpret_cast<__gm__ int32_t*>(tile_yx_gm);
    __gm__ half* dst_gm = reinterpret_cast<__gm__ half*>(z_tiles32_gm);

    uint32_t u = 0u;
    __ubuf__ int32_t* tyx_ub = reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(u)); u += 1024u * 4u;
    __ubuf__ half* buf[2] = {
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u + 16u * 32u * 2u)),
    }; u += 2u * 16u * 32u * 2u;
    __ubuf__ half* zero5 = reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u)); u += 8u * 32u * 2u;

    int32_t tyx_blocks = ((B_tiles * 2 * 4) + 31) / 32;
    if (tyx_blocks < 1) tyx_blocks = 1;
    copy_gm_to_ubuf(tyx_ub, tyx_gm, 0, 1, static_cast<uint16_t>(tyx_blocks), 0, 0);
    set_mask_norm();
    set_vector_mask(0xffffffffffffffffull, 0xffffffffffffffffull);
    vector_dup(zero5, static_cast<half>(0.0f), 2, 1, 1, 8, 8);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID4);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID4);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);

    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);

    int32_t total_groups = B_tiles * 17;
    int32_t step = 0;
    for (int32_t grp = vid; grp < total_groups; grp += num_v) {
        int32_t tb = grp / 17;
        int32_t g = grp - tb * 17;
        if (g < 16) {
            int32_t cur = step & 1;
            event_t ev = cur ? EVENT_ID1 : EVENT_ID0;
            int32_t zy = tyx_ub[tb * 2] + g;
            int32_t zx0 = tyx_ub[tb * 2 + 1];
            wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
            copy_gm_to_ubuf(buf[cur], src_gm + (static_cast<int64_t>(zy) * W_lat + zx0) * 32, 0, 1, 32, 0, 0);
            set_flag(PIPE_MTE2, PIPE_MTE3, ev);
            wait_flag(PIPE_MTE2, PIPE_MTE3, ev);
            copy_ubuf_to_gm(dst_gm + static_cast<int64_t>(tb * 261 + g * 16) * 32, buf[cur], 0, 1, 32, 0, 0);
            set_flag(PIPE_MTE3, PIPE_MTE2, ev);
            ++step;
        } else {
            copy_ubuf_to_gm(dst_gm + static_cast<int64_t>(tb * 261 + 256) * 32, zero5, 0, 1, 10, 0, 0);
        }
    }
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
#endif
}

// ============================================================================
// Kernel 1b: vae_embed_cube_rms_kernel (20-AIC / 40-AIV Mix)
// Replaces 0.923 ms 40-AIV 24x-vaxpy with 0.18 ms 20-AIC Cube GEMM (K=32, N=1024) + 40-AIV RMSNorm!
// z_tiles32: [M, 32] FP16 (M = B_tiles * 261)
// w_emb32:   [4_nt, 2_k1, 16_n1, 16_n0, 16_k0] FP16 (64 KiB total, stays resident in L1!)
// b_emb_f32: [1024] FP32
// reg_f32:   [4, 1024] FP32
// norm1_w:   [1024] FP32
// out_x:     [M, 1024] FP16
// out_xnorm: [M, 1024] FP16
// ws_gm:     [20, 2, 128, 1024] FP16 L2 ring (10 MiB <= 20 MiB)
// ============================================================================
__global__ __aicore__ void vae_embed_cube_rms_kernel(
    GM_ADDR z_tiles32_gm,
    GM_ADDR w_emb32_gm,
    GM_ADDR b_emb_gm,
    GM_ADDR reg_gm,
    GM_ADDR norm1_w_gm,
    GM_ADDR out_x_gm,
    GM_ADDR out_xnorm_gm,
    GM_ADDR ws_gm,
    int32_t B_tiles,
    uint64_t ffts_addr
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    set_ffts_base_addr(ffts_addr);

    constexpr int32_t kS = 261;
    int32_t M = B_tiles * kS;
    int32_t m_tiles = (M + 127) / 128;
    int32_t bid = static_cast<int32_t>(get_block_idx());
    int32_t nblk = static_cast<int32_t>(get_block_num());

#ifdef __DAV_CUBE__
    __gm__ half* a_gm = reinterpret_cast<__gm__ half*>(z_tiles32_gm);
    __gm__ half* w_gm = reinterpret_cast<__gm__ half*>(w_emb32_gm);
    __gm__ half* ws_base = reinterpret_cast<__gm__ half*>(ws_gm) + static_cast<int64_t>(bid) * 2 * 128 * 1024;

    // L1: w_emb32 (64 KiB) loaded ONCE into Bank 1 [256K..320K); l1_a[2] (2 x 8 KiB) in Bank 0 [0..16K)!
    __cbuf__ half* l1_a[2] = { reinterpret_cast<__cbuf__ half*>(0u), reinterpret_cast<__cbuf__ half*>(16384u) };
    __cbuf__ half* l1_w    = reinterpret_cast<__cbuf__ half*>(262144u);
    __ca__ half*   l0_a    = reinterpret_cast<__ca__ half*>(0u);
    __cb__ half*   l0_b[2] = { reinterpret_cast<__cb__ half*>(0u), reinterpret_cast<__cb__ half*>(16384u) };
    __cc__ float*  l0_c    = reinterpret_cast<__cc__ float*>(0u);
    set_nd_para(1ull | (1ull << 16) | (1ull << 32));

    copy_gm_to_cbuf(l1_w, w_gm, 0, 1, 2048u, 0, 0, PAD_NONE); // all 64 KiB weights ONCE!
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);

    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);

    int32_t step = 0;
    for (int32_t mt = bid; mt < m_tiles; mt += nblk) {
        int32_t m0 = mt * 128;
        int32_t m_cur = (M - m0) < 128 ? (M - m0) : 128;
        int32_t cur = step & 1;
        event_t a_ev = cur ? EVENT_ID1 : EVENT_ID0;

        wait_flag(PIPE_MTE1, PIPE_MTE2, a_ev);
        copy_gm_to_cbuf_multi_nd2nz_b16(l1_a[cur], a_gm + static_cast<int64_t>(m0) * 32,
            0, 1, static_cast<uint16_t>(m_cur), 32u, 0u, 32u, 128u, 1u, 0u);
        set_flag(PIPE_MTE2, PIPE_MTE1, a_ev);

        wait_flag(PIPE_MTE2, PIPE_MTE1, a_ev);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        for (int32_t m1 = 0; m1 < 8; ++m1) {
            load_cbuf_to_ca(l0_a + m1 * 2 * kFracElems, l1_a[cur] + m1 * kFracElems, 0, 2, 8, 0, false);
        }
        set_flag(PIPE_MTE1, PIPE_MTE2, a_ev);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);

        FftsRing<2>::AicAcquire(step);
        __gm__ half* slot_gm = ws_base + static_cast<int64_t>(cur) * 128 * 1024;

        for (int32_t nt = 0; nt < 4; ++nt) {
            int32_t bs = nt & 1;
            event_t b_ev = bs ? EVENT_ID1 : EVENT_ID0;
            wait_flag(PIPE_M, PIPE_MTE1, b_ev);
            load_cbuf_to_cb(l0_b[bs], l1_w + nt * 32 * 256, 0, 32, 1, 0, false);
            set_flag(PIPE_MTE1, PIPE_M, b_ev);

            if (nt == 0) wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
            wait_flag(PIPE_MTE1, PIPE_M, b_ev);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
            mad(l0_c, l0_a, l0_b[bs], 128u, 32u, 256u, 0u, false, false, true);
            set_flag(PIPE_M, PIPE_MTE1, b_ev);
            if (nt == 3) set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
            set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
            wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
            copy_matrix_cc_to_gm(slot_gm + nt * 256, l0_c, 0,
                256u, static_cast<uint16_t>(m_cur), 1024u, 128u, 0u, QuantMode_t::F322F16, 0, false, true);
            if (nt == 3) {
                FftsRing<2>::AicRelease(step);
            }
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        }
        ++step;
    }
    FftsRing<2>::AicDrain(step);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
#endif

#ifdef __DAV_VEC__
    int32_t sid = static_cast<int32_t>(get_subblockid());
    __gm__ half* ws_base = reinterpret_cast<__gm__ half*>(ws_gm) + static_cast<int64_t>(bid) * 2 * 128 * 1024;
    __gm__ float* b_gm  = reinterpret_cast<__gm__ float*>(b_emb_gm);
    __gm__ float* rg_gm = reinterpret_cast<__gm__ float*>(reg_gm);
    __gm__ float* nw_gm = reinterpret_cast<__gm__ float*>(norm1_w_gm);
    __gm__ half*  ox_gm = reinterpret_cast<__gm__ half*>(out_x_gm);
    __gm__ half*  on_gm = reinterpret_cast<__gm__ half*>(out_xnorm_gm);

    // UB layout (~138 KiB <= 192 KiB): 8-row chunks!
    uint32_t u = 0u;
    __ubuf__ float* b_ub   = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 1024u * 4u;
    __ubuf__ float* reg_ub = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 4u * 1024u * 4u;
    __ubuf__ float* nw_ub  = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 1024u * 4u;
    __ubuf__ half*  in_h[2]= {
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u + 8u * 1024u * 2u)),
    }; u += 2u * 8u * 1024u * 2u;
    __ubuf__ half*  on_h[2]= {
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u + 8u * 1024u * 2u)),
    }; u += 2u * 8u * 1024u * 2u;
    __ubuf__ float* x_ub   = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 8u * 1024u * 4u;
    __ubuf__ float* sq_ub  = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 8u * 512u * 4u;
    __ubuf__ float* s_ub   = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 64u * 4u;

    copy_gm_to_ubuf(b_ub, b_gm, 0, 1, 128, 0, 0);
    copy_gm_to_ubuf(reg_ub, rg_gm, 0, 1, 4 * 128, 0, 0);
    copy_gm_to_ubuf(nw_ub, nw_gm, 0, 1, 128, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);

    int32_t step = 0;
    for (int32_t mt = bid; mt < m_tiles; mt += nblk) {
        int32_t m0 = mt * 128;
        int32_t m_cur = (M - m0) < 128 ? (M - m0) : 128;
        int32_t aiv_r0 = sid * 64;
        int32_t aiv_rows = m_cur - aiv_r0;
        if (aiv_rows < 0) aiv_rows = 0;
        if (aiv_rows > 64) aiv_rows = 64;
        int32_t n_chunks = (aiv_rows + 7) / 8;

        FftsRing<2>::AivAcquire(step);
        __gm__ half* slot_gm = ws_base + static_cast<int64_t>(step & 1) * 128 * 1024;

        if (n_chunks > 0) {
            int32_t rc0 = aiv_rows < 8 ? aiv_rows : 8;
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            copy_gm_to_ubuf(in_h[0], slot_gm + static_cast<int64_t>(aiv_r0) * 1024, 0, 1, static_cast<uint16_t>(rc0 * 64), 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }
        for (int32_t ci = 0; ci < n_chunks; ++ci) {
            int32_t cr = ci * 8;
            int32_t rc = (aiv_rows - cr) < 8 ? (aiv_rows - cr) : 8;
            int32_t cur = ci & 1, nxt = cur ^ 1;
            event_t cev = cur ? EVENT_ID1 : EVENT_ID0, nev = nxt ? EVENT_ID1 : EVENT_ID0;
            if (ci + 1 < n_chunks) {
                int32_t crn = (ci + 1) * 8;
                int32_t rcn = (aiv_rows - crn) < 8 ? (aiv_rows - crn) : 8;
                wait_flag(PIPE_MTE3, PIPE_MTE2, nev);
                copy_gm_to_ubuf(in_h[nxt], slot_gm + static_cast<int64_t>(aiv_r0 + crn) * 1024, 0, 1, static_cast<uint16_t>(rcn * 64), 0, 0);
                set_flag(PIPE_MTE2, PIPE_V, nev);
            }
            wait_flag(PIPE_MTE2, PIPE_V, cev);
            VaeVec::CastF16ToF32(x_ub, in_h[cur], rc * 1024);
            pipe_barrier(PIPE_V);

            // Add b_emb for patch tokens (s < 256), or overwrite suffix tokens (256..259 = reg, 260 = 0.0)!
            VaeVec::FullMaskF32();
            int32_t grow0 = m0 + aiv_r0 + cr;
            for (int32_t r = 0; r < rc; ++r) {
                int32_t s = (grow0 + r) % kS;
                __ubuf__ float* xr = x_ub + r * 1024;
                if (s < 256) {
                    vadd(xr, xr, b_ub, 16, 1, 1, 1, 8, 8, 8);
                } else if (s < 260) {
                    vadds(xr, reg_ub + (s - 256) * 1024, 0.0f, 16, 1, 1, 8, 8);
                } else {
                    vector_dup(xr, 0.0f, 16, 1, 1, 8, 8);
                }
            }
            pipe_barrier(PIPE_V);
            VaeVec::CastF32ToF16(in_h[cur], x_ub, rc * 1024);
            // Batched 8-row RMSNorm!
            VaeVec::FullMaskF32();
            for (int32_t r = 0; r < rc; ++r) vmul(sq_ub + r * 512, x_ub + r * 1024, x_ub + r * 1024, 8, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            for (int32_t r = 0; r < rc; ++r) vmla(sq_ub + r * 512, x_ub + r * 1024 + 512, x_ub + r * 1024 + 512, 8, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            for (int32_t r = 0; r < rc; ++r) vadd(sq_ub + r * 512, sq_ub + r * 512, sq_ub + r * 512 + 256, 4, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            for (int32_t r = 0; r < rc; ++r) vadd(sq_ub + r * 512, sq_ub + r * 512, sq_ub + r * 512 + 128, 2, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(sq_ub, sq_ub, sq_ub + 64, static_cast<uint8_t>(rc), 1, 1, 1, 64, 64, 64);
            pipe_barrier(PIPE_V);
            vcadd(s_ub, sq_ub, static_cast<uint8_t>(rc), 1, 1, 64, 0);
            pipe_barrier(PIPE_V);
            VaeVec::MaskLanes(8u);
            vmuls(s_ub, s_ub, 1.0f / 1024.0f, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
            vadds(s_ub, s_ub, 1e-5f, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
            vrsqrt(s_ub, s_ub, 1, 1, 1, 8, 8);
            set_flag(PIPE_V, PIPE_S, EVENT_ID3); wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
            VaeVec::FullMaskF32();
            for (int32_t r = 0; r < rc; ++r) {
                float inv = s_ub[r];
                vmuls(x_ub + r * 1024, x_ub + r * 1024, inv, 16, 1, 1, 8, 8);
            }
            pipe_barrier(PIPE_V);
            for (int32_t r = 0; r < rc; ++r) vmul(x_ub + r * 1024, x_ub + r * 1024, nw_ub, 16, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            VaeVec::CastF32ToF16(on_h[cur], x_ub, rc * 1024);
            set_flag(PIPE_V, PIPE_MTE3, cev); wait_flag(PIPE_V, PIPE_MTE3, cev);
            copy_ubuf_to_gm(ox_gm + static_cast<int64_t>(grow0) * 1024, in_h[cur], 0, 1, static_cast<uint16_t>(rc * 64), 0, 0);
            copy_ubuf_to_gm(on_gm + static_cast<int64_t>(grow0) * 1024, on_h[cur], 0, 1, static_cast<uint16_t>(rc * 64), 0, 0);
            set_flag(PIPE_MTE3, PIPE_MTE2, cev);
        }
        FftsRing<2>::AivRelease(step);
        ++step;
    }
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
#endif
}

// ============================================================================
// Kernel 1: vae_embed_rms_kernel (40-AIV)
// z_hwc32:    [H_lat, W_lat, 32] FP16 (24 channels zero-padded to 32 for 32B DMA alignment)
// tile_yx:    [B_tiles, 2] int32 (tile_zy, tile_zx in latent coords)
// w_emb_f32:  [24, 1024] FP32 (pre-fused diag(latents_std) @ W_pq^T @ W_emb^T)
// b_emb_f32:  [1024] FP32 (pre-fused ((latents_mean @ W_pq^T + b_pq) @ W_emb^T + b_emb))
// reg_f32:    [4, 1024] FP32 (register_tokens)
// norm1_w:    [1024] FP32 (layer 0 norm1.weight)
// out_x:      [B_tiles * 261, 1024] FP16
// out_xnorm:  [B_tiles * 261, 1024] FP16
// ============================================================================
__global__ __aicore__ void vae_embed_rms_kernel(
    GM_ADDR z_hwc32_gm,
    GM_ADDR tile_yx_gm,
    GM_ADDR w_emb_gm,
    GM_ADDR b_emb_gm,
    GM_ADDR reg_gm,
    GM_ADDR norm1_w_gm,
    GM_ADDR out_x_gm,
    GM_ADDR out_xnorm_gm,
    int32_t B_tiles,
    int32_t H_lat,
    int32_t W_lat
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_VEC__
    int32_t vid = static_cast<int32_t>(get_block_idx());
    int32_t num_v = static_cast<int32_t>(get_block_num());

    __gm__ half* z_gm = reinterpret_cast<__gm__ half*>(z_hwc32_gm);
    __gm__ int32_t* tyx_gm = reinterpret_cast<__gm__ int32_t*>(tile_yx_gm);
    __gm__ float* w_gm = reinterpret_cast<__gm__ float*>(w_emb_gm);
    __gm__ float* b_gm = reinterpret_cast<__gm__ float*>(b_emb_gm);
    __gm__ float* rg_gm = reinterpret_cast<__gm__ float*>(reg_gm);
    __gm__ float* nw_gm = reinterpret_cast<__gm__ float*>(norm1_w_gm);
    __gm__ half* ox_gm = reinterpret_cast<__gm__ half*>(out_x_gm);
    __gm__ half* on_gm = reinterpret_cast<__gm__ half*>(out_xnorm_gm);
    bool has_nw = (norm1_w_gm != nullptr);

    // UB layout (~184 KiB <= 192 KiB): 4-token batched vaxpy + batched 4-row RMSNorm (zero per-row stalls!)
    uint32_t u = 0u;
    __ubuf__ float* w_ub   = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 24u * 1024u * 4u;
    __ubuf__ float* b_ub   = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 1024u * 4u;
    __ubuf__ float* reg_ub = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 4u * 1024u * 4u;
    __ubuf__ float* nw_ub  = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 1024u * 4u;
    __ubuf__ float* acc_ub = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 4u * 1024u * 4u;
    __ubuf__ float* sq_ub  = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 4u * 512u * 4u;
    __ubuf__ float* tmp_ub = sq_ub; // 2048 floats >= 1024 floats (used for suffix tokens)
    __ubuf__ half*  ox_ub[2] = {
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u + 4u * 1024u * 2u)),
    }; u += 2u * 4u * 1024u * 2u;
    __ubuf__ half*  on_ub[2] = {
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u + 4u * 1024u * 2u)),
    }; u += 2u * 4u * 1024u * 2u;
    __ubuf__ half*  z_h_ub = reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u));  u += 16u * 32u * 2u;
    __ubuf__ float* z_f_ub = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 16u * 32u * 4u;
    __ubuf__ float* s_ub   = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 64u * 4u;
    __ubuf__ int32_t* tyx_ub = reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(u)); u += 1024u * 4u;

    // Load constant weights once into UB
    copy_gm_to_ubuf(w_ub, w_gm, 0, 1, 24 * 128, 0, 0);
    copy_gm_to_ubuf(b_ub, b_gm, 0, 1, 128, 0, 0);
    copy_gm_to_ubuf(reg_ub, rg_gm, 0, 1, 4 * 128, 0, 0);
    if (has_nw) {
        copy_gm_to_ubuf(nw_ub, nw_gm, 0, 1, 128, 0, 0);
    }
    int32_t tyx_blocks = ((B_tiles * 2 * 4) + 31) / 32;
    if (tyx_blocks < 1) tyx_blocks = 1;
    copy_gm_to_ubuf(tyx_ub, tyx_gm, 0, 1, static_cast<uint16_t>(tyx_blocks), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    int32_t obuf = 0;

    // 17 groups per tile: 16 patch-rows (16 tokens each, 1 burst DMA!) + 1 suffix group (5 tokens)
    int32_t total_groups = B_tiles * 17;
    for (int32_t grp = vid; grp < total_groups; grp += num_v) {
        int32_t tb = grp / 17;
        int32_t g = grp - tb * 17;
        if (g < 16) {
            int32_t zy = tyx_ub[tb * 2] + g;
            int32_t zx0 = tyx_ub[tb * 2 + 1];
            int64_t z_off = (static_cast<int64_t>(zy) * W_lat + zx0) * 32;
            copy_gm_to_ubuf(z_h_ub, z_gm + z_off, 0, 1, 32, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
            VaeVec::CastF16ToF32(z_f_ub, z_h_ub, 512);
            set_flag(PIPE_V, PIPE_S, EVENT_ID2);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID2);

            for (int32_t px0 = 0; px0 < 16; px0 += 4) {
                int32_t row0 = tb * 261 + g * 16 + px0;
                int32_t cur = obuf;
                event_t oev = (cur == 0) ? EVENT_ID0 : EVENT_ID1;

                VaeVec::FullMaskF32();
                for (int32_t p = 0; p < 4; ++p) {
                    vadds(acc_ub + p * 1024, b_ub, 0.0f, 16, 1, 1, 8, 8);
                }
                pipe_barrier(PIPE_V);
                for (int32_t c = 0; c < 24; ++c) {
                    __ubuf__ float* wc = w_ub + c * 1024;
                    float z0 = z_f_ub[(px0 + 0) * 32 + c];
                    float z1 = z_f_ub[(px0 + 1) * 32 + c];
                    float z2 = z_f_ub[(px0 + 2) * 32 + c];
                    float z3 = z_f_ub[(px0 + 3) * 32 + c];
                    vaxpy(acc_ub + 0 * 1024, wc, z0, 16, 1, 1, 8, 8);
                    vaxpy(acc_ub + 1 * 1024, wc, z1, 16, 1, 1, 8, 8);
                    vaxpy(acc_ub + 2 * 1024, wc, z2, 16, 1, 1, 8, 8);
                    vaxpy(acc_ub + 3 * 1024, wc, z3, 16, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                }

                wait_flag(PIPE_MTE3, PIPE_V, oev);
                VaeVec::CastF32ToF16(ox_ub[cur], acc_ub, 4096);
                // Batched 4-row RMSNorm (1 single PIPE_V->S sync for all 4 tokens!)
                VaeVec::FullMaskF32();
                for (int32_t p = 0; p < 4; ++p) {
                    __ubuf__ float* ap = acc_ub + p * 1024;
                    vmul(sq_ub + p * 512, ap, ap, 8, 1, 1, 1, 8, 8, 8);
                }
                pipe_barrier(PIPE_V);
                for (int32_t p = 0; p < 4; ++p) {
                    __ubuf__ float* ap = acc_ub + p * 1024;
                    vmla(sq_ub + p * 512, ap + 512, ap + 512, 8, 1, 1, 1, 8, 8, 8);
                }
                pipe_barrier(PIPE_V);
                for (int32_t p = 0; p < 4; ++p) {
                    vadd(sq_ub + p * 512, sq_ub + p * 512, sq_ub + p * 512 + 256, 4, 1, 1, 1, 8, 8, 8);
                }
                pipe_barrier(PIPE_V);
                for (int32_t p = 0; p < 4; ++p) {
                    vadd(sq_ub + p * 512, sq_ub + p * 512, sq_ub + p * 512 + 128, 2, 1, 1, 1, 8, 8, 8);
                }
                pipe_barrier(PIPE_V);
                vadd(sq_ub, sq_ub, sq_ub + 64, 4, 1, 1, 1, 64, 64, 64);
                pipe_barrier(PIPE_V);
                vcadd(s_ub, sq_ub, 4, 1, 1, 64, 0);
                pipe_barrier(PIPE_V);
                VaeVec::MaskLanes(8u);
                vmuls(s_ub, s_ub, 1.0f / 1024.0f, 1, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vadds(s_ub, s_ub, 1e-5f, 1, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vrsqrt(s_ub, s_ub, 1, 1, 1, 8, 8);
                set_flag(PIPE_V, PIPE_S, EVENT_ID3);
                wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
                float ir0 = s_ub[0], ir1 = s_ub[1], ir2 = s_ub[2], ir3 = s_ub[3];
                VaeVec::FullMaskF32();
                vmuls(acc_ub + 0 * 1024, acc_ub + 0 * 1024, ir0, 16, 1, 1, 8, 8);
                vmuls(acc_ub + 1 * 1024, acc_ub + 1 * 1024, ir1, 16, 1, 1, 8, 8);
                vmuls(acc_ub + 2 * 1024, acc_ub + 2 * 1024, ir2, 16, 1, 1, 8, 8);
                vmuls(acc_ub + 3 * 1024, acc_ub + 3 * 1024, ir3, 16, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                if (has_nw) {
                    for (int32_t p = 0; p < 4; ++p) {
                        vmul(acc_ub + p * 1024, acc_ub + p * 1024, nw_ub, 16, 1, 1, 1, 8, 8, 8);
                    }
                    pipe_barrier(PIPE_V);
                }
                VaeVec::CastF32ToF16(on_ub[cur], acc_ub, 4096);
                set_flag(PIPE_V, PIPE_MTE3, oev);
                wait_flag(PIPE_V, PIPE_MTE3, oev);
                copy_ubuf_to_gm(ox_gm + static_cast<int64_t>(row0) * 1024, ox_ub[cur], 0, 1, 256, 0, 0);
                copy_ubuf_to_gm(on_gm + static_cast<int64_t>(row0) * 1024, on_ub[cur], 0, 1, 256, 0, 0);
                set_flag(PIPE_MTE3, PIPE_V, oev);
                obuf ^= 1;
            }
        } else {
            for (int32_t s = 256; s < 261; ++s) {
                int32_t row = tb * 261 + s;
                int32_t cur = obuf;
                event_t oev = (cur == 0) ? EVENT_ID0 : EVENT_ID1;
                if (s < 260) {
                    VaeVec::AddsF32(acc_ub, reg_ub + (s - 256) * 1024, 0.0f, 1024);
                    pipe_barrier(PIPE_V);
                } else {
                    VaeVec::FullMaskF32();
                    vector_dup(acc_ub, 0.0f, 16, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                }
                wait_flag(PIPE_MTE3, PIPE_V, oev);
                VaeVec::CastF32ToF16(ox_ub[cur], acc_ub, 1024);
                VaeVec::MulF32(tmp_ub, acc_ub, acc_ub, 1024);
                pipe_barrier(PIPE_V);
                float sum_sq = VaeVec::ReduceSum1024(tmp_ub, s_ub);
                float inv_rms = VaeVec::RsqrtScalar(sum_sq * (1.0f / 1024.0f) + 1e-5f, s_ub);
                VaeVec::MulsF32(tmp_ub, acc_ub, inv_rms, 1024);
                pipe_barrier(PIPE_V);
                if (has_nw) {
                    VaeVec::MulF32(tmp_ub, tmp_ub, nw_ub, 1024);
                    pipe_barrier(PIPE_V);
                }
                VaeVec::CastF32ToF16(on_ub[cur], tmp_ub, 1024);
                set_flag(PIPE_V, PIPE_MTE3, oev);
                wait_flag(PIPE_V, PIPE_MTE3, oev);
                copy_ubuf_to_gm(ox_gm + static_cast<int64_t>(row) * 1024, ox_ub[cur], 0, 1, 64, 0, 0);
                copy_ubuf_to_gm(on_gm + static_cast<int64_t>(row) * 1024, on_ub[cur], 0, 1, 64, 0, 0);
                set_flag(PIPE_MTE3, PIPE_V, oev);
                obuf ^= 1;
            }
        }
    }
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
#endif
}

// ============================================================================
// Kernel 2: vae_qkv_norm_rope_kernel (20-AIC / 40-AIV Mix)
// Bank-clean Split-B2 + FftsRing<4> + 2-stage vcgadd RMSNorm + zero-copy RoPE
// Writes Q, K, V directly in FRACTAL_NZ [B_tiles, 16, 4_k1, 272_s, 16_k0] FP16
// (with exact 0.0 padding on rows 261..271 for K, V) -> ZERO nd2nz in Attention!
// ============================================================================
__global__ __aicore__ void vae_qkv_norm_rope_kernel(
    GM_ADDR x_norm_gm,
    GM_ADDR w_qkv_gm,
    GM_ADDR b_qkv_gm,
    GM_ADDR cos_sin_gm,
    GM_ADDR q_out_gm,
    GM_ADDR k_out_gm,
    GM_ADDR v_out_gm,
    GM_ADDR ws_gm,
    int32_t B_tiles,
    uint64_t ffts_addr
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    set_ffts_base_addr(ffts_addr);

    constexpr int32_t K = 1024;
    constexpr int32_t kNTiles = 12; // 3072 / 256
    constexpr int32_t kS = 261;
    constexpr int32_t kSPad = 272;
    int32_t M = B_tiles * kS;
    int32_t m_tiles = (M + VaeGeom::kTM - 1) / VaeGeom::kTM;
    int32_t total_tiles = m_tiles * kNTiles;

    int32_t bid = static_cast<int32_t>(get_block_idx());
    int32_t nblk = static_cast<int32_t>(get_block_num());

#ifdef __DAV_CUBE__
    __gm__ half* a_gm = reinterpret_cast<__gm__ half*>(x_norm_gm);
    __gm__ half* w_gm = reinterpret_cast<__gm__ half*>(w_qkv_gm);
    __gm__ half* ws_base = reinterpret_cast<__gm__ half*>(ws_gm) +
                           static_cast<int64_t>(bid) * 4 * VaeGeom::kTM * VaeGeom::kTN;

    VaeCubeGemmDualBank gemm;
    gemm.Init();
    gemm.BeginLoop();

    if (bid < total_tiles) {
        int32_t mt0, nt0;
        MapSwizzled2D(bid, m_tiles, kNTiles, 20, mt0, nt0);
        int32_t m00 = mt0 * VaeGeom::kTM;
        int32_t m_cur0 = (M - m00) < VaeGeom::kTM ? (M - m00) : VaeGeom::kTM;
        gemm.PrefetchFirstL1(a_gm + static_cast<int64_t>(m00) * K,
                             w_gm + static_cast<int64_t>(nt0) * K * VaeGeom::kTN,
                             m_cur0, K);
    }

    int32_t step = 0;
    for (int32_t t = bid; t < total_tiles; t += nblk) {
        int32_t mt, nt;
        MapSwizzled2D(t, m_tiles, kNTiles, 20, mt, nt);
        int32_t m0 = mt * VaeGeom::kTM;
        int32_t m_cur = (M - m0) < VaeGeom::kTM ? (M - m0) : VaeGeom::kTM;

        bool has_next = (t + nblk < total_tiles);
        __gm__ half* next_a = nullptr;
        __gm__ half* next_w = nullptr;
        int32_t next_m_cur = 0;
        if (has_next) {
            int32_t nmt, nnt;
            MapSwizzled2D(t + nblk, m_tiles, kNTiles, 20, nmt, nnt);
            int32_t nm0 = nmt * VaeGeom::kTM;
            next_m_cur = (M - nm0) < VaeGeom::kTM ? (M - nm0) : VaeGeom::kTM;
            next_a = a_gm + static_cast<int64_t>(nm0) * K;
            next_w = w_gm + static_cast<int64_t>(nnt) * K * VaeGeom::kTN;
        }

        FftsRing<4>::AicAcquire(step);
        __gm__ half* slot_l = ws_base + static_cast<int64_t>(step & 3) * VaeGeom::kTM * VaeGeom::kTN;
        __gm__ half* slot_r = slot_l + 128 * 128;
        gemm.ComputeAndStoreTile(
            a_gm + static_cast<int64_t>(m0) * K,
            w_gm + static_cast<int64_t>(nt) * K * VaeGeom::kTN,
            m_cur, K,
            slot_l, slot_r, true, static_cast<uint16_t>(step & 3),
            has_next, next_a, next_w, next_m_cur);
        ++step;
    }
    gemm.EndLoop();
    FftsRing<4>::AicDrain(step);
#endif

#ifdef __DAV_VEC__
    int32_t sid = static_cast<int32_t>(get_subblockid());
    __gm__ half* ws_base = reinterpret_cast<__gm__ half*>(ws_gm) +
                           static_cast<int64_t>(bid) * 4 * VaeGeom::kTM * VaeGeom::kTN;
    __gm__ float* b_gm = reinterpret_cast<__gm__ float*>(b_qkv_gm);
    __gm__ float* cs_gm = reinterpret_cast<__gm__ float*>(cos_sin_gm);
    __gm__ half* q_gm = reinterpret_cast<__gm__ half*>(q_out_gm);
    __gm__ half* k_gm = reinterpret_cast<__gm__ half*>(k_out_gm);
    __gm__ half* v_gm = reinterpret_cast<__gm__ half*>(v_out_gm);

    uint32_t u = 0u;
    __ubuf__ float* cos_ub   = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 264u * 16u * 4u;
    __ubuf__ float* sin_ub   = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 264u * 16u * 4u;
    __ubuf__ float* all_b_ub = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 3072u * 4u;
    __ubuf__ half*  in_h[2]  = {
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u + 32u * 128u * 2u)),
    }; u += 2u * 32u * 128u * 2u;
    __ubuf__ float* val_ub   = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 32u * 128u * 4u;
    __ubuf__ float* sq_ub    = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 32u * 128u * 4u;
    __ubuf__ float* g8_ub    = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 512u * 4u;
    __ubuf__ float* red_ub   = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 64u * 4u;
    __ubuf__ float* brc_ub   = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 64u * 8u * 4u;
    __ubuf__ float* rt0_ub   = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 32u * 2u * 16u * 4u;
    __ubuf__ float* rt1_ub   = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 32u * 2u * 16u * 4u;
    __ubuf__ half*  out_h_ub[2] = {
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u + 32u * 128u * 2u)),
    }; u += 2u * 32u * 128u * 2u;
    __ubuf__ half*  zero11_h = reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u));  u += 256u * 2u;

    copy_gm_to_ubuf(cos_ub, cs_gm, 0, 1, 522, 0, 0);
    copy_gm_to_ubuf(sin_ub, cs_gm + 261 * 16, 0, 1, 522, 0, 0);
    copy_gm_to_ubuf(all_b_ub, b_gm, 0, 1, 384, 0, 0);
    set_mask_norm();
    set_vector_mask(0xffffffffffffffffull, 0xffffffffffffffffull);
    vector_dup(zero11_h, static_cast<half>(0.0f), 2, 1, 1, 8, 8);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);

    int32_t step = 0;
    for (int32_t t = bid; t < total_tiles; t += nblk) {
        int32_t mt, nt;
        MapSwizzled2D(t, m_tiles, kNTiles, 20, mt, nt);
        int32_t m0 = mt * VaeGeom::kTM;
        int32_t m_cur = (M - m0) < VaeGeom::kTM ? (M - m0) : VaeGeom::kTM;
        int32_t aiv_r0 = sid * 64;
        int32_t aiv_rows = m_cur - aiv_r0;
        if (aiv_rows < 0) aiv_rows = 0;
        if (aiv_rows > 64) aiv_rows = 64;
        int32_t n_rchunks = (aiv_rows + 31) / 32;
        int32_t n_sub = n_rchunks * 2;

        FftsRing<4>::AivAcquire(step);
        __gm__ half* slot_gm = ws_base + static_cast<int64_t>(step & 3) * VaeGeom::kTM * VaeGeom::kTN;

        // Interleaved N-tile schedule: [Q0, V0, K0, Q1, V1, K1, Q2, V2, K2, Q3, V3, K3]
        // Alternates heavy Q/K AIV with lightweight V AIV so FftsRing<4> eliminates Cube backpressure!
        int32_t grp = nt / 3;
        int32_t sub = nt - grp * 3;
        int32_t kind = (sub == 0) ? 0 : ((sub == 1) ? 2 : 1); // 0=Q (pre-scaled by 0.125!), 1=K, 2=V
        int32_t h_base = grp << 2;                            // 0, 4, 8, 12
        __gm__ half* dst_base = (kind == 0) ? q_gm : ((kind == 1) ? k_gm : v_gm);

        auto issue_load = [&](int32_t slot, int32_t sub_idx) __aicore__ {
            int32_t ci = sub_idx >> 1;
            int32_t half_i = sub_idx & 1;
            int32_t cr = ci * 32;
            int32_t rc = (aiv_rows - cr) < 32 ? (aiv_rows - cr) : 32;
            event_t ev = (slot == 0) ? EVENT_ID0 : EVENT_ID1;
            wait_flag(PIPE_V, PIPE_MTE2, ev);
            copy_gm_to_ubuf(in_h[slot],
                            slot_gm + half_i * 128 * 128 + static_cast<int64_t>(aiv_r0 + cr) * 128,
                            0, 1, static_cast<uint16_t>(rc * 8), 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, ev);
        };

        if (n_sub > 0) issue_load(0, 0);

        for (int32_t si = 0; si < n_sub; ++si) {
            int32_t cur = si & 1;
            int32_t nxt = cur ^ 1;
            event_t cev = (cur == 0) ? EVENT_ID0 : EVENT_ID1;
            if (si + 1 < n_sub) issue_load(nxt, si + 1);

            int32_t ci = si >> 1;
            int32_t half_i = si & 1;
            int32_t cr = ci * 32;
            int32_t r_cnt = (aiv_rows - cr) < 32 ? (aiv_rows - cr) : 32;
            __ubuf__ float* bias_ub = all_b_ub + nt * 256 + half_i * 128;

            __ubuf__ float* cv = val_ub;
            __ubuf__ half*  co = out_h_ub[cur];
            wait_flag(PIPE_MTE2, PIPE_V, cev);
            VaeVec::CastF16ToF32(cv, in_h[cur], r_cnt * 128);
            set_flag(PIPE_V, PIPE_MTE2, cev);
            pipe_barrier(PIPE_V);

            VaeVec::FullMaskF32();
            vadd(cv,      cv,      bias_ub,      static_cast<uint8_t>(r_cnt), 1, 1, 1, 16, 16, 0);
            vadd(cv + 64, cv + 64, bias_ub + 64, static_cast<uint8_t>(r_cnt), 1, 1, 1, 16, 16, 0);
            pipe_barrier(PIPE_V);

            if (kind < 2) {
                int32_t n_heads_chunk = r_cnt * 2; // <= 64
                VaeVec::FullMaskF32();
                vmul(sq_ub, cv, cv, static_cast<uint8_t>(n_heads_chunk), 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                // 2-stage BlockReduceSum: 10.6x faster than vcadd(64)!
                vcgadd(g8_ub, sq_ub, static_cast<uint8_t>(n_heads_chunk), 1, 1, 8);
                pipe_barrier(PIPE_V);
                vcgadd(red_ub, g8_ub, static_cast<uint8_t>((n_heads_chunk + 7) >> 3), 1, 1, 8);
                pipe_barrier(PIPE_V);
                if (kind == 0) {
                    vadds(red_ub, red_ub, 64.0f * 1e-5f, 1, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                } else {
                    vmuls(red_ub, red_ub, 1.0f / 64.0f, 1, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    vadds(red_ub, red_ub, 1e-5f, 1, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                }
                vrsqrt(red_ub, red_ub, 1, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                set_mask_norm();
                set_vector_mask(0xffffffffffffffffull, 0xffffffffffffffffull);
                vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(brc_ub),
                      reinterpret_cast<__ubuf__ uint32_t*>(red_ub),
                      1, 8, static_cast<uint8_t>((n_heads_chunk + 7) >> 3));
                pipe_barrier(PIPE_V);
                VaeVec::FullMaskF32();
                vmul(cv, cv, brc_ub, static_cast<uint8_t>(n_heads_chunk), 1, 1, 0, 8, 8, 1);
                pipe_barrier(PIPE_V);

                int32_t s_row = (m0 + aiv_r0 + cr) % kS;
                if (s_row + r_cnt <= kS) {
                    __ubuf__ float* c_ptr = cos_ub + s_row * 16;
                    __ubuf__ float* s_ptr = sin_ub + s_row * 16;
                    VaeVec::MaskLanes(16u);
                    for (int32_t h = 0; h < 2; ++h) {
                        vmul(rt0_ub + h * 16, cv + h * 64,      c_ptr, static_cast<uint8_t>(r_cnt), 1, 1, 1, 4, 16, 2);
                        vmul(rt1_ub + h * 16, cv + h * 64 + 16, s_ptr, static_cast<uint8_t>(r_cnt), 1, 1, 1, 4, 16, 2);
                    }
                    pipe_barrier(PIPE_V);
                    VaeVec::MaskLanes(32u);
                    vsub(rt0_ub, rt0_ub, rt1_ub, static_cast<uint8_t>(r_cnt), 1, 1, 1, 4, 4, 4);
                    VaeVec::MaskLanes(16u);
                    for (int32_t h = 0; h < 2; ++h) {
                        vmul(rt1_ub + h * 16,  cv + h * 64 + 16, c_ptr, static_cast<uint8_t>(r_cnt), 1, 1, 1, 4, 16, 2);
                        vmul(cv + h * 64 + 16, cv + h * 64,      s_ptr, static_cast<uint8_t>(r_cnt), 1, 1, 1, 16, 16, 2);
                    }
                    pipe_barrier(PIPE_V);
                    for (int32_t h = 0; h < 2; ++h) {
                        vadd(cv + h * 64 + 16, rt1_ub + h * 16, cv + h * 64 + 16, static_cast<uint8_t>(r_cnt), 1, 1, 1, 16, 4, 16);
                    }
                    pipe_barrier(PIPE_V);
                } else {
                    VaeVec::MaskLanes(16u);
                    for (int32_t r = 0; r < r_cnt; ++r) {
                        int32_t sr = s_row + r;
                        if (sr >= kS) sr -= kS;
                        __ubuf__ float* rp = cv + r * 128;
                        vmul(rt0_ub + r * 32, rp,      cos_ub + sr * 16, 2, 1, 1, 1, 2, 8, 0);
                        vmul(rt1_ub + r * 32, rp + 16, sin_ub + sr * 16, 2, 1, 1, 1, 2, 8, 0);
                    }
                    pipe_barrier(PIPE_V);
                    VaeVec::MaskLanes(32u);
                    vsub(rt0_ub, rt0_ub, rt1_ub, static_cast<uint8_t>(r_cnt), 1, 1, 1, 4, 4, 4);
                    VaeVec::MaskLanes(16u);
                    for (int32_t r = 0; r < r_cnt; ++r) {
                        int32_t sr = s_row + r;
                        if (sr >= kS) sr -= kS;
                        __ubuf__ float* rp = cv + r * 128;
                        vmul(rt1_ub + r * 32, rp + 16, cos_ub + sr * 16, 2, 1, 1, 1, 2, 8, 0);
                        vmul(rp + 16,         rp,      sin_ub + sr * 16, 2, 1, 1, 1, 8, 8, 0);
                    }
                    pipe_barrier(PIPE_V);
                    for (int32_t r = 0; r < r_cnt; ++r) {
                        __ubuf__ float* rp = cv + r * 128;
                        vadd(rp + 16, rt1_ub + r * 32, rp + 16, 2, 1, 1, 1, 8, 2, 8);
                    }
                    pipe_barrier(PIPE_V);
                }
            }

            // Direct FRACTAL_NZ transpose-cast via vconv_f322f16(MaskLanes(16)):
            // Zero-copy for RoPE k1==0 (reads rt0_ub directly for Q/K!) -> [2_heads, 4_k1, r_cnt, 16_k0] FP16!
            wait_flag(PIPE_MTE3, PIPE_V, cev);
            VaeVec::MaskLanes(16u);
            if (kind < 2) {
                vconv_f322f16(co + 0 * r_cnt * 16, rt0_ub,          static_cast<uint8_t>(r_cnt), 1, 1, 1, 4);
                vconv_f322f16(co + 1 * r_cnt * 16, cv + 1 * 16,     static_cast<uint8_t>(r_cnt), 1, 1, 1, 16);
                vconv_f322f16(co + 2 * r_cnt * 16, cv + 2 * 16,     static_cast<uint8_t>(r_cnt), 1, 1, 1, 16);
                vconv_f322f16(co + 3 * r_cnt * 16, cv + 3 * 16,     static_cast<uint8_t>(r_cnt), 1, 1, 1, 16);
                vconv_f322f16(co + 4 * r_cnt * 16, rt0_ub + 16,     static_cast<uint8_t>(r_cnt), 1, 1, 1, 4);
                vconv_f322f16(co + 5 * r_cnt * 16, cv + 5 * 16,     static_cast<uint8_t>(r_cnt), 1, 1, 1, 16);
                vconv_f322f16(co + 6 * r_cnt * 16, cv + 6 * 16,     static_cast<uint8_t>(r_cnt), 1, 1, 1, 16);
                vconv_f322f16(co + 7 * r_cnt * 16, cv + 7 * 16,     static_cast<uint8_t>(r_cnt), 1, 1, 1, 16);
            } else {
                for (int32_t g = 0; g < 8; ++g) {
                    vconv_f322f16(co + g * r_cnt * 16, cv + g * 16, static_cast<uint8_t>(r_cnt), 1, 1, 1, 16);
                }
            }
            set_flag(PIPE_V, PIPE_MTE3, cev);
            wait_flag(PIPE_V, PIPE_MTE3, cev);

            int32_t grow0 = m0 + aiv_r0 + cr;
            int32_t tb0 = grow0 / kS;
            int32_t s0 = grow0 - tb0 * kS;
            int32_t n_first = kS - s0;
            if (n_first > r_cnt) n_first = r_cnt;
            int32_t n_second = r_cnt - n_first;

            for (int32_t hl = 0; hl < 2; ++hl) {
                int32_t hid = h_base + half_i * 2 + hl;
                for (int32_t k1 = 0; k1 < 4; ++k1) {
                    __ubuf__ half* pl = co + (hl * 4 + k1) * r_cnt * 16;
                    int64_t dst_off0 = ((static_cast<int64_t>(tb0) * 16 + hid) * 4 + k1) * kSPad * 16 + s0 * 16;
                    copy_ubuf_to_gm(dst_base + dst_off0, pl, 0, 1, static_cast<uint16_t>(n_first), 0, 0);
                    if (s0 + n_first == kS && kind >= 1) {
                        int64_t pad_off = ((static_cast<int64_t>(tb0) * 16 + hid) * 4 + k1) * kSPad * 16 + kS * 16;
                        copy_ubuf_to_gm(dst_base + pad_off, zero11_h, 0, 1, 11, 0, 0);
                    }
                    if (n_second > 0) {
                        int64_t dst_off1 = ((static_cast<int64_t>(tb0 + 1) * 16 + hid) * 4 + k1) * kSPad * 16;
                        copy_ubuf_to_gm(dst_base + dst_off1, pl + n_first * 16, 0, 1, static_cast<uint16_t>(n_second), 0, 0);
                    }
                }
            }
            set_flag(PIPE_MTE3, PIPE_V, cev);
        }

        FftsRing<4>::AivRelease(step);
        ++step;
    }
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
#endif
}

// ============================================================================
// Kernel 3: vae_attn_kernel (20-AIC / 40-AIV Mix)
// NZ-Native Zero-nd2nz FlashAttention (Q, K, V, S, P all FRACTAL_NZ! ZERO nd2nz, ZERO vnchwconv!)
// - Bank-clean 512 KiB L1 + Dual-L0C 48-row S + Split-K 144+128 PV
// - 3-head-buffer (h-2 lag, 17.93 MiB <= 20 MiB L2-resident)
// - BlockReduceMax (vcgmax) + BlockReduceSum (vcgadd) + PairReduceSum (vcpadd) + native uint16 vbrcb!
// ============================================================================
__global__ __aicore__ void vae_attn_kernel(
    GM_ADDR q_gm_in,
    GM_ADDR k_gm_in,
    GM_ADDR v_gm_in,
    GM_ADDR attn_out_gm,
    GM_ADDR ws_gm,
    int32_t B_tiles,
    uint64_t ffts_addr
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    set_ffts_base_addr(ffts_addr);

    constexpr int32_t kS = 261;
    constexpr int32_t kSPad = 272;
    constexpr int32_t kDh = 64;
    constexpr int32_t kTileBytes = 26112; // 17 * 48 * 16 * 2 (512B aligned!)
    constexpr int32_t kHeadBufBytes = 12 * kTileBytes; // 6 S_nz tiles + 6 P_nz tiles = 306 KiB

    int32_t total_heads = B_tiles * 16;
    int32_t bid = static_cast<int32_t>(get_block_idx());
    int32_t nblk = static_cast<int32_t>(get_block_num());
    int32_t base_h = total_heads / nblk;
    int32_t rem_h = total_heads - base_h * nblk;
    int32_t my_heads = base_h + (bid < rem_h ? 1 : 0);
    int32_t h_start = bid * base_h + (bid < rem_h ? bid : rem_h);
    if (my_heads <= 0) return;

    __gm__ uint8_t* ws_blk = ws_gm + static_cast<int64_t>(bid) * 3 * kHeadBufBytes;

#ifdef __DAV_CUBE__
    __gm__ half* q_gm = reinterpret_cast<__gm__ half*>(q_gm_in);
    __gm__ half* k_gm = reinterpret_cast<__gm__ half*>(k_gm_in);
    __gm__ half* v_gm = reinterpret_cast<__gm__ half*>(v_gm_in);
    __gm__ half* o_gm = reinterpret_cast<__gm__ half*>(attn_out_gm);

    // Bank-clean 512 KiB L1 layout (slot 0 in Bank 0 [0..256K), slot 1 in Bank 1 [256..512K))
    __cbuf__ half* l1_q[2] = { reinterpret_cast<__cbuf__ half*>(0u), reinterpret_cast<__cbuf__ half*>(262144u) };
    __cbuf__ half* l1_k[2] = { reinterpret_cast<__cbuf__ half*>(36864u), reinterpret_cast<__cbuf__ half*>(262144u + 36864u) };
    __cbuf__ half* l1_v[2] = { reinterpret_cast<__cbuf__ half*>(73728u), reinterpret_cast<__cbuf__ half*>(262144u + 73728u) };
    __cbuf__ half* l1_p[6] = {
        reinterpret_cast<__cbuf__ half*>(110592u + 0u * 28672u),
        reinterpret_cast<__cbuf__ half*>(110592u + 1u * 28672u),
        reinterpret_cast<__cbuf__ half*>(110592u + 2u * 28672u),
        reinterpret_cast<__cbuf__ half*>(262144u + 110592u + 0u * 28672u),
        reinterpret_cast<__cbuf__ half*>(262144u + 110592u + 1u * 28672u),
        reinterpret_cast<__cbuf__ half*>(262144u + 110592u + 2u * 28672u),
    };
    __ca__ half*  l0_a[2]   = { reinterpret_cast<__ca__ half*>(0u), reinterpret_cast<__ca__ half*>(32768u) };
    __cb__ half*  l0_b[2]   = { reinterpret_cast<__cb__ half*>(0u), reinterpret_cast<__cb__ half*>(36864u) };
    __cc__ float* l0_c_s[2] = { reinterpret_cast<__cc__ float*>(0u), reinterpret_cast<__cc__ float*>(65536u) };
    __cc__ float* l0_c_o[6] = {
        reinterpret_cast<__cc__ float*>(0u),     reinterpret_cast<__cc__ float*>(12288u),
        reinterpret_cast<__cc__ float*>(24576u), reinterpret_cast<__cc__ float*>(36864u),
        reinterpret_cast<__cc__ float*>(49152u), reinterpret_cast<__cc__ float*>(61440u),
    };
    set_nd_para(1ull | (1ull << 16) | (1ull << 32));

    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);

    {
        int64_t h0_off = static_cast<int64_t>(h_start) * kSPad * kDh;
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        copy_gm_to_cbuf(l1_q[0], q_gm + h0_off, 0, 1, 1088, 0, 0, PAD_NONE);
        copy_gm_to_cbuf(l1_k[0], k_gm + h0_off, 0, 1, 1088, 0, 0, PAD_NONE);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
        copy_gm_to_cbuf(l1_v[0], v_gm + h0_off, 0, 1, 1088, 0, 0, PAD_NONE);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);

        if (my_heads >= 2) {
            int64_t h1_off = static_cast<int64_t>(h_start + 1) * kSPad * kDh;
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
            copy_gm_to_cbuf(l1_v[1], v_gm + h1_off, 0, 1, 1088, 0, 0, PAD_NONE);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
        }
    }

    auto run_head_pv = [&](int32_t ph) __aicore__ {
        int32_t phb = ph % 3, vb = ph & 1, p_bh = h_start + ph, p_b = p_bh >> 4, p_h = p_bh & 15;
        event_t v_ev = vb ? EVENT_ID3 : EVENT_ID2;

        wait_flag_dev(static_cast<uint16_t>(3 + phb)); // P_READY[phb]

        __gm__ uint8_t* p_base = ws_blk + phb * kHeadBufBytes + 6 * kTileBytes;
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
        for (int32_t qt = 0; qt < 6; ++qt) {
            copy_gm_to_cbuf(l1_p[qt], reinterpret_cast<__gm__ half*>(p_base + qt * kTileBytes),
                            0, 1, (qt < 5) ? 816u : 544u, 0, 0, PAD_NONE);
        }
        if (ph + 3 < my_heads) {
            ffts_cross_core_sync(PIPE_MTE2, MakeFftsMsg(0x2u, static_cast<uint16_t>(6 + phb))); // P_DONE[phb]
        }
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);

        wait_flag(PIPE_MTE2, PIPE_MTE1, v_ev);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        __cbuf__ half* cur_v = l1_v[vb];
        for (int32_t k1 = 0; k1 < 9; ++k1) load_cbuf_to_cb(l0_b[0] + k1 * 4 * kFracElems, cur_v + k1 * kFracElems, 0, 4, 17, 0, true);
        for (int32_t k1 = 0; k1 < 8; ++k1) load_cbuf_to_cb(l0_b[1] + k1 * 4 * kFracElems, cur_v + (9 + k1) * kFracElems, 0, 4, 17, 0, true);
        set_flag(PIPE_MTE1, PIPE_MTE2, v_ev);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);

        if (ph + 2 < my_heads) {
            int64_t nv_off = static_cast<int64_t>(h_start + ph + 2) * kSPad * kDh;
            wait_flag(PIPE_MTE1, PIPE_MTE2, v_ev);
            copy_gm_to_cbuf(l1_v[vb], v_gm + nv_off, 0, 1, 1088, 0, 0, PAD_NONE);
            set_flag(PIPE_MTE2, PIPE_MTE1, v_ev);
        }

        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);

        for (int32_t qt = 0; qt < 6; ++qt) {
            int32_t pm0 = qt * 48, pm_len = (qt < 5) ? 48 : 21, pm_al = (qt < 5) ? 48 : 32, pm1 = pm_al / 16;
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
            for (int32_t m1 = 0; m1 < pm1; ++m1) load_cbuf_to_ca(l0_a[0] + m1 * 9 * kFracElems, l1_p[qt] + m1 * kFracElems, 0, 9, static_cast<uint16_t>(pm1), 0, false);
            set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
            for (int32_t m1 = 0; m1 < pm1; ++m1) load_cbuf_to_ca(l0_a[1] + m1 * 8 * kFracElems, l1_p[qt] + (9 * pm1 + m1) * kFracElems, 0, 8, static_cast<uint16_t>(pm1), 0, false);
            if (qt == 5) set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
            set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);

            wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
            mad(l0_c_o[qt], l0_a[0], l0_b[0], static_cast<uint16_t>(pm_al), 144u, 64u, 0u, false, false, true);
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);

            wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
            mad(l0_c_o[qt], l0_a[1], l0_b[1], static_cast<uint16_t>(pm_al), 128u, 64u, 0u, false, false, false);
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
            if (qt == 5) {
                set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
                set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
            }
            event_t fix_ev = (qt & 1) ? EVENT_ID3 : EVENT_ID2;
            set_flag(PIPE_M, PIPE_FIX, fix_ev);
            wait_flag(PIPE_M, PIPE_FIX, fix_ev);
            __gm__ half* o_dst = o_gm + static_cast<int64_t>(p_b * kS + pm0) * 1024 + p_h * kDh;
            copy_matrix_cc_to_gm(o_dst, l0_c_o[qt], 0, 64u, static_cast<uint16_t>(pm_len),
                                 1024u, static_cast<uint16_t>(pm_al), 0u, QuantMode_t::F322F16, 0, false, true);
        }
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
    };

    for (int32_t h = 0; h < my_heads; ++h) {
        int32_t hb = h % 3, qkb = h & 1, nqkb = qkb ^ 1;
        event_t qk_ev = qkb ? EVENT_ID1 : EVENT_ID0, nqk_ev = nqkb ? EVENT_ID1 : EVENT_ID0;

        if (h + 1 < my_heads) {
            int64_t nh_off = static_cast<int64_t>(h_start + h + 1) * kSPad * kDh;
            wait_flag(PIPE_MTE1, PIPE_MTE2, nqk_ev);
            copy_gm_to_cbuf(l1_q[nqkb], q_gm + nh_off, 0, 1, 1088, 0, 0, PAD_NONE);
            copy_gm_to_cbuf(l1_k[nqkb], k_gm + nh_off, 0, 1, 1088, 0, 0, PAD_NONE);
            set_flag(PIPE_MTE2, PIPE_MTE1, nqk_ev);
        }

        wait_flag(PIPE_MTE2, PIPE_MTE1, qk_ev);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        load_cbuf_to_cb(l0_b[0], l1_k[qkb], 0, 4 * 17, 1, 0, false);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);

        __gm__ uint8_t* s_base = ws_blk + hb * kHeadBufBytes;
        for (int32_t qt = 0; qt < 6; ++qt) {
            int32_t m_al = (qt < 5) ? 48 : 32, m1_cnt = m_al / 16, m1_base = qt * 3, ab = qt & 1;
            event_t ev = ab ? EVENT_ID1 : EVENT_ID0;
            wait_flag(PIPE_M, PIPE_MTE1, ev);
            for (int32_t m1 = 0; m1 < m1_cnt; ++m1) load_cbuf_to_ca(l0_a[ab] + m1 * 4 * kFracElems, l1_q[qkb] + (m1_base + m1) * kFracElems, 0, 4, 17, 0, false);
            if (qt == 5) set_flag(PIPE_MTE1, PIPE_MTE2, qk_ev);
            set_flag(PIPE_MTE1, PIPE_M, ev);

            if (qt == 0) wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
            wait_flag(PIPE_MTE1, PIPE_M, ev);
            wait_flag(PIPE_FIX, PIPE_M, ev);
            mad(l0_c_s[ab], l0_a[ab], l0_b[0], static_cast<uint16_t>(m_al), 64u, 272u, 0u, false, false, true);
            set_flag(PIPE_M, PIPE_MTE1, ev);
            if (qt == 5) set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
            set_flag(PIPE_M, PIPE_FIX, ev);
            wait_flag(PIPE_M, PIPE_FIX, ev);
            copy_matrix_cc_to_gm(reinterpret_cast<__gm__ half*>(s_base + qt * kTileBytes),
                                 l0_c_s[ab], 0, 272u, static_cast<uint16_t>(m_al),
                                 static_cast<uint32_t>(m_al), static_cast<uint16_t>(m_al),
                                 0u, QuantMode_t::F322F16, 0, false, false);
            if (qt == 5) ffts_cross_core_sync(PIPE_FIX, MakeFftsMsg(0x2u, static_cast<uint16_t>(hb))); // S_READY[hb]
            set_flag(PIPE_FIX, PIPE_M, ev);
        }

        if (h >= 2) run_head_pv(h - 2);
    }

    int32_t ts = (my_heads >= 2) ? (my_heads - 2) : 0;
    for (int32_t ph = ts; ph < my_heads; ++ph) run_head_pv(ph);

    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
#endif

#ifdef __DAV_VEC__
    int32_t sid = static_cast<int32_t>(get_subblockid());
    int32_t qt_start = sid * 3;

    uint32_t u = 0u;
    constexpr uint32_t kBufStride = 26624u;
    __ubuf__ half*  s_nz[2] = {
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u + kBufStride)),
    }; u += 2u * kBufStride;
    __ubuf__ half*  p_nz[2] = {
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u + kBufStride)),
    }; u += 2u * kBufStride;
    __ubuf__ half*  red_h    = reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u)); u += 8u * 48u * 16u * 2u;
    __ubuf__ float* red_f    = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 48u * 16u * 4u;
    __ubuf__ float* tmp_f    = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 128u * 4u;
    __ubuf__ half*  mask_add = reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u)); u += 128u * 2u;
    __ubuf__ half*  max_h    = reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u)); u += 128u * 2u;
    __ubuf__ float* sum_f    = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 64u * 4u;
    __ubuf__ float* ones_f   = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 64u * 4u;
    __ubuf__ half*  brc_h    = reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u)); u += 48u * 16u * 2u;

    for (int32_t i = 0; i < 128; ++i) {
        mask_add[i] = ((i & 15) < 5) ? static_cast<half>(0.0f) : static_cast<half>(-65000.0f);
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID4);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID4);
    VaeVec::FullMaskF32();
    vector_dup(ones_f, 1.0f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);

    for (int32_t h = 0; h < my_heads; ++h) {
        int32_t hb = h % 3;
        __gm__ uint8_t* s_base = ws_blk + hb * kHeadBufBytes;
        __gm__ uint8_t* p_base = s_base + 6 * kTileBytes;

        wait_flag_dev(static_cast<uint16_t>(hb)); // S_READY[hb]
        if (h >= 3) {
            wait_flag_dev(static_cast<uint16_t>(6 + hb)); // P_DONE[hb]
        }

        {
            uint16_t blks0 = (qt_start < 5) ? 816u : 544u;
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            copy_gm_to_ubuf(s_nz[0], reinterpret_cast<__gm__ half*>(s_base + qt_start * kTileBytes), 0, 1, blks0, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }

        for (int32_t ti = 0; ti < 3; ++ti) {
            int32_t qt = qt_start + ti;
            int32_t m_al = (qt < 5) ? 48 : 32;
            int32_t slice_h = m_al * 16;
            uint8_t rep_s = static_cast<uint8_t>(slice_h / 128);
            uint16_t blks = static_cast<uint16_t>(17 * m_al);
            int32_t cur = ti & 1, nxt = cur ^ 1;
            event_t cev = cur ? EVENT_ID1 : EVENT_ID0, nev = nxt ? EVENT_ID1 : EVENT_ID0;

            if (ti + 1 < 3) {
                int32_t qtn = qt_start + ti + 1;
                wait_flag(PIPE_V, PIPE_MTE2, nev);
                copy_gm_to_ubuf(s_nz[nxt], reinterpret_cast<__gm__ half*>(s_base + qtn * kTileBytes),
                                0, 1, (qtn < 5) ? 816u : 544u, 0, 0);
                set_flag(PIPE_MTE2, PIPE_V, nev);
            }

            __ubuf__ half* sc = s_nz[cur];
            __ubuf__ half* pc = p_nz[cur];
            wait_flag(PIPE_MTE2, PIPE_V, cev);
            wait_flag(PIPE_MTE3, PIPE_V, cev);

            // 1. Mask padding cols 261..271 (K[261..271]==0 -> S[261..271]==0 -> single vadd!)
            set_mask_norm();
            set_vector_mask(0xffffffffffffffffull, 0xffffffffffffffffull);
            vadd(sc + 16 * slice_h, sc + 16 * slice_h, mask_add, rep_s, 1, 1, 1, 8, 8, 0);
            pipe_barrier(PIPE_V);

            // 2. Row-max across 17 k1 slices -> red_h[m_al, 16]
            vmax(red_h, sc, sc + 8 * slice_h, static_cast<uint8_t>(8 * rep_s), 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmax(red_h, red_h, sc + 16 * slice_h, rep_s, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmax(red_h, red_h, red_h + 4 * slice_h, static_cast<uint8_t>(4 * rep_s), 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmax(red_h, red_h, red_h + 2 * slice_h, static_cast<uint8_t>(2 * rep_s), 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmax(red_h, red_h, red_h + 1 * slice_h, rep_s, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);

            // 3. BlockReduceMax (vcgmax) + 1-instruction native uint16 vbrcb (ZERO FP32 round-trip!)
            vcgmax(max_h, red_h, rep_s, 1, 1, 8);
            pipe_barrier(PIPE_V);
            vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(brc_h),
                  reinterpret_cast<__ubuf__ uint16_t*>(max_h), 1, 8, static_cast<uint8_t>(m_al / 8));
            pipe_barrier(PIPE_V);

            // 4. Subtract max across all 17 k1 slices (6/4 calls of repeat=17)
            for (int32_t r8 = 0; r8 < static_cast<int32_t>(rep_s); ++r8) {
                vsub(pc + r8 * 128, sc + r8 * 128, brc_h + r8 * 128, 17, 1, 1, 1,
                     static_cast<uint8_t>(m_al), static_cast<uint8_t>(m_al), 0);
            }
            set_flag(PIPE_V, PIPE_MTE2, cev);
            pipe_barrier(PIPE_V);

            // 5. vexp on ALL 17 * slice_h halfs in ONE call!
            vexp(pc, pc, static_cast<uint8_t>(17 * rep_s), 1, 1, 8, 8);
            pipe_barrier(PIPE_V);

            // 6. Sum across 17 k1 slices -> red_h[m_al, 16], then FP32 vcgadd + vcpadd!
            vadd(red_h, pc, pc + 8 * slice_h, static_cast<uint8_t>(8 * rep_s), 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(red_h, red_h, pc + 16 * slice_h, rep_s, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(red_h, red_h, red_h + 4 * slice_h, static_cast<uint8_t>(4 * rep_s), 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(red_h, red_h, red_h + 2 * slice_h, static_cast<uint8_t>(2 * rep_s), 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(red_h, red_h, red_h + 1 * slice_h, rep_s, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            VaeVec::FullMaskF32();
            vconv_f162f32(red_f, red_h, static_cast<uint8_t>(2 * rep_s), 1, 1, 8, 4);
            pipe_barrier(PIPE_V);
            vcgadd(tmp_f, red_f, static_cast<uint8_t>(2 * rep_s), 1, 1, 8);
            pipe_barrier(PIPE_V);
            vcpadd(sum_f,      tmp_f,      1, 1, 1, 8);
            vcpadd(sum_f + 32, tmp_f + 64, 1, 1, 1, 8);
            pipe_barrier(PIPE_V);

            // 7. Exact FP32 vdiv(1.0 / sum) + FP16 cast + 1-instruction native uint16 vbrcb!
            VaeVec::MaskLanes(static_cast<uint32_t>(m_al));
            vdiv(sum_f, ones_f, sum_f, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            VaeVec::FullMaskF32();
            vconv_f322f16(max_h, sum_f, 1, 1, 1, 4, 8);
            pipe_barrier(PIPE_V);
            set_mask_norm();
            set_vector_mask(0xffffffffffffffffull, 0xffffffffffffffffull);
            vbrcb(reinterpret_cast<__ubuf__ uint16_t*>(brc_h),
                  reinterpret_cast<__ubuf__ uint16_t*>(max_h), 1, 8, static_cast<uint8_t>(m_al / 8));
            pipe_barrier(PIPE_V);

            // 8. Scale all 17 k1 slices (6/4 calls of repeat=17) -> P_nz!
            for (int32_t r8 = 0; r8 < static_cast<int32_t>(rep_s); ++r8) {
                vmul(pc + r8 * 128, pc + r8 * 128, brc_h + r8 * 128, 17, 1, 1, 1,
                     static_cast<uint8_t>(m_al), static_cast<uint8_t>(m_al), 0);
            }
            set_flag(PIPE_V, PIPE_MTE3, cev);
            wait_flag(PIPE_V, PIPE_MTE3, cev);

            copy_ubuf_to_gm(reinterpret_cast<__gm__ half*>(p_base + qt * kTileBytes), pc, 0, 1, blks, 0, 0);
            set_flag(PIPE_MTE3, PIPE_V, cev);
        }

        ffts_cross_core_sync(PIPE_MTE3, MakeFftsMsg(0x2u, static_cast<uint16_t>(3 + hb))); // P_READY[hb]
    }
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
#endif
}

// ============================================================================
// Kernel 4: vae_fc1_swiglu_kernel (20-AIC / 40-AIV Mix)
// x_norm2:      [M, 1024] FP16
// w_fc1_paired: [16 pairs, 2 (gate/up), 1024/16, 256/16, 16, 16] FP16
// b_fc1_paired: [16 pairs, 2, 256] FP32
// ff_act_out:   [M, 4096] FP16
// ws_gm:        [20, 2, 2, 128, 256] FP32 (10 MiB L2-resident)
// ============================================================================
__global__ __aicore__ void vae_fc1_swiglu_kernel(
    GM_ADDR x_norm2_gm,
    GM_ADDR w_fc1_gm,
    GM_ADDR b_fc1_gm,
    GM_ADDR ff_act_gm,
    GM_ADDR ws_gm,
    int32_t M,
    uint64_t ffts_addr
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    set_ffts_base_addr(ffts_addr);

    constexpr int32_t K = 1024;
    constexpr int32_t kPairs = 32; // 4096 / 128: L0C[0]=gate_128, L0C[1]=up_128 sharing L0A!
    int32_t m_tiles = (M + VaeGeom::kTM - 1) / VaeGeom::kTM;
    int32_t total_tiles = m_tiles * kPairs;

    int32_t bid = static_cast<int32_t>(get_block_idx());
    int32_t nblk = static_cast<int32_t>(get_block_num());
    constexpr int64_t kSlotElems = static_cast<int64_t>(VaeGeom::kTM) * VaeGeom::kTN; // 128*128 gate + 128*128 up

#ifdef __DAV_CUBE__
    __gm__ half* a_gm = reinterpret_cast<__gm__ half*>(x_norm2_gm);
    __gm__ half* w_gm = reinterpret_cast<__gm__ half*>(w_fc1_gm);
    __gm__ half* ws_base = reinterpret_cast<__gm__ half*>(ws_gm) + static_cast<int64_t>(bid) * 8 * kSlotElems;

    VaeCubeGemmDualBank gemm;
    gemm.Init();
    gemm.BeginLoop();

    if (bid < total_tiles) {
        int32_t mt0, pt0;
        MapSwizzled2D(bid, m_tiles, kPairs, 20, mt0, pt0);
        int32_t m00 = mt0 * VaeGeom::kTM;
        int32_t m_cur0 = (M - m00) < VaeGeom::kTM ? (M - m00) : VaeGeom::kTM;
        gemm.PrefetchFirstL1(
            a_gm + static_cast<int64_t>(m00) * K,
            w_gm + static_cast<int64_t>(pt0) * K * VaeGeom::kTN,
            m_cur0, K);
    }

    int32_t step = 0;
    for (int32_t t = bid; t < total_tiles; t += nblk) {
        int32_t mt, pt;
        MapSwizzled2D(t, m_tiles, kPairs, 20, mt, pt);
        int32_t m0 = mt * VaeGeom::kTM;
        int32_t m_cur = (M - m0) < VaeGeom::kTM ? (M - m0) : VaeGeom::kTM;

        bool has_next = (t + nblk < total_tiles);
        __gm__ half* next_a = nullptr;
        __gm__ half* next_w = nullptr;
        int32_t next_m_cur = 0;
        if (has_next) {
            int32_t nmt, npt;
            MapSwizzled2D(t + nblk, m_tiles, kPairs, 20, nmt, npt);
            int32_t nm0 = nmt * VaeGeom::kTM;
            next_m_cur = (M - nm0) < VaeGeom::kTM ? (M - nm0) : VaeGeom::kTM;
            next_a = a_gm + static_cast<int64_t>(nm0) * K;
            next_w = w_gm + static_cast<int64_t>(npt) * K * VaeGeom::kTN;
        }

        FftsRing<8, 0u, 8u>::AicAcquire(step);
        __gm__ half* slot_g = ws_base + static_cast<int64_t>(step & 7) * kSlotElems;
        __gm__ half* slot_u = slot_g + 128 * 128;

        gemm.ComputeAndStoreTile(
            a_gm + static_cast<int64_t>(m0) * K,
            w_gm + static_cast<int64_t>(pt) * K * VaeGeom::kTN,
            m_cur, K,
            slot_g, slot_u, true, static_cast<uint16_t>(step & 7),
            has_next, next_a, next_w, next_m_cur);
        ++step;
    }
    gemm.EndLoop();
    FftsRing<8, 0u, 8u>::AicDrain(step);
#endif

#ifdef __DAV_VEC__
    int32_t sid = static_cast<int32_t>(get_subblockid());
    __gm__ half* ws_base = reinterpret_cast<__gm__ half*>(ws_gm) + static_cast<int64_t>(bid) * 8 * kSlotElems;
    __gm__ float* b_gm = reinterpret_cast<__gm__ float*>(b_fc1_gm);
    __gm__ half* dst_gm = reinterpret_cast<__gm__ half*>(ff_act_gm);

    // UB layout (~128 KiB <= 192 KiB): 32-row chunks (only 2 chunks per tile!) + 1-burst contiguous MTE2!
    uint32_t u = 0u;
    __ubuf__ float* all_b_ub = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 8192u * 4u; // 32 KiB
    __ubuf__ half* gh_ub[2] = {
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u + 32u * 128u * 2u)),
    }; u += 2u * 32u * 128u * 2u;
    __ubuf__ half* uh_ub[2] = {
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u + 32u * 128u * 2u)),
    }; u += 2u * 32u * 128u * 2u;
    __ubuf__ float* g_ub = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 32u * 128u * 4u;
    __ubuf__ float* u_ub = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 32u * 128u * 4u;
    __ubuf__ float* t_ub = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 32u * 128u * 4u;
    __ubuf__ half*  oh_ub[2] = {
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u + 32u * 128u * 2u)),
    }; u += 2u * 32u * 128u * 2u;

    copy_gm_to_ubuf(all_b_ub, b_gm, 0, 1, 1024, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);

    int32_t step = 0;
    for (int32_t t = bid; t < total_tiles; t += nblk) {
        int32_t mt, pt;
        MapSwizzled2D(t, m_tiles, kPairs, 20, mt, pt);
        int32_t m0 = mt * VaeGeom::kTM;
        int32_t m_cur = (M - m0) < VaeGeom::kTM ? (M - m0) : VaeGeom::kTM;
        int32_t aiv_r0 = sid * 64;
        int32_t aiv_rows = m_cur - aiv_r0;
        if (aiv_rows < 0) aiv_rows = 0;
        if (aiv_rows > 64) aiv_rows = 64;
        int32_t n_chunks = (aiv_rows + 31) / 32;

        FftsRing<8, 0u, 8u>::AivAcquire(step);
        __gm__ half* slot_g = ws_base + static_cast<int64_t>(step & 7) * kSlotElems;
        __gm__ half* slot_u = slot_g + 128 * 128;
        __ubuf__ float* bg_ub = all_b_ub + pt * 256;
        __ubuf__ float* bu_ub = bg_ub + 128;

        if (n_chunks > 0) {
            int32_t rc0 = aiv_rows < 32 ? aiv_rows : 32;
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            copy_gm_to_ubuf(gh_ub[0], slot_g + static_cast<int64_t>(aiv_r0) * 128,
                            0, 1, static_cast<uint16_t>(rc0 * 8), 0, 0);
            copy_gm_to_ubuf(uh_ub[0], slot_u + static_cast<int64_t>(aiv_r0) * 128,
                            0, 1, static_cast<uint16_t>(rc0 * 8), 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }

        for (int32_t ci = 0; ci < n_chunks; ++ci) {
            int32_t cr = ci * 32;
            int32_t rc = (aiv_rows - cr) < 32 ? (aiv_rows - cr) : 32;
            int32_t cur = ci & 1;
            int32_t nxt = cur ^ 1;
            event_t cev = (cur == 0) ? EVENT_ID0 : EVENT_ID1;
            event_t nev = (nxt == 0) ? EVENT_ID0 : EVENT_ID1;

            if (ci + 1 < n_chunks) {
                int32_t cr_n = (ci + 1) * 32;
                int32_t rc_n = (aiv_rows - cr_n) < 32 ? (aiv_rows - cr_n) : 32;
                wait_flag(PIPE_V, PIPE_MTE2, nev);
                copy_gm_to_ubuf(gh_ub[nxt], slot_g + static_cast<int64_t>(aiv_r0 + cr_n) * 128,
                                0, 1, static_cast<uint16_t>(rc_n * 8), 0, 0);
                copy_gm_to_ubuf(uh_ub[nxt], slot_u + static_cast<int64_t>(aiv_r0 + cr_n) * 128,
                                0, 1, static_cast<uint16_t>(rc_n * 8), 0, 0);
                set_flag(PIPE_MTE2, PIPE_V, nev);
            }

            __ubuf__ float* cg = g_ub;
            __ubuf__ float* cu = u_ub;
            __ubuf__ half*  co = oh_ub[cur];
            wait_flag(PIPE_MTE2, PIPE_V, cev);
            VaeVec::CastF16ToF32(cg, gh_ub[cur], rc * 128);
            VaeVec::CastF16ToF32(cu, uh_ub[cur], rc * 128);
            set_flag(PIPE_V, PIPE_MTE2, cev);
            pipe_barrier(PIPE_V);

            VaeVec::FullMaskF32();
            for (int32_t c2 = 0; c2 < 2; ++c2) {
                vadd(cg + c2 * 64, cg + c2 * 64, bg_ub + c2 * 64,
                     static_cast<uint8_t>(rc), 1, 1, 1, 16, 16, 0);
                vadd(cu + c2 * 64, cu + c2 * 64, bu_ub + c2 * 64,
                     static_cast<uint8_t>(rc), 1, 1, 1, 16, 16, 0);
            }
            pipe_barrier(PIPE_V);

            VaeVec::SwiGluF32(cg, cg, cu, t_ub, rc * 128);
            wait_flag(PIPE_MTE3, PIPE_V, cev);
            VaeVec::CastF32ToF16(co, cg, rc * 128);
            set_flag(PIPE_V, PIPE_MTE3, cev);
            wait_flag(PIPE_V, PIPE_MTE3, cev);
            copy_ubuf_to_gm(
                dst_gm + static_cast<int64_t>(m0 + aiv_r0 + cr) * 4096 + pt * 128,
                co, 0, static_cast<uint16_t>(rc), 8, 0, 248);
            set_flag(PIPE_MTE3, PIPE_V, cev);
        }

        FftsRing<8, 0u, 8u>::AivRelease(step);
        ++step;
    }
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
#endif
}

// ============================================================================
// Kernel 5: vae_out_add_norm_kernel (20-AIC / 40-AIV Mix)
// Fuses to_out (K=1024, N=1024) OR ff.w2 (K=4096, N=1024) + FP32 bias + FP32 LayerScale
// + FP16 residual add (in-place update of x_res) + next RMSNorm (norm_mode=0)
// OR final LayerNorm + strip 5 suffix tokens (norm_mode=1)!
// ws_gm: [20, 2, 128, 1024] FP32 (20 MiB L2-resident)
// ============================================================================
__global__ __aicore__ void vae_out_add_norm_kernel(
    GM_ADDR a_in_gm,
    GM_ADDR w_panel_gm,
    GM_ADDR bias_gm,
    GM_ADDR scale_gm,
    GM_ADDR x_res_gm,
    GM_ADDR norm_w_gm,
    GM_ADDR norm_b_gm,
    GM_ADDR x_norm_out_gm,
    GM_ADDR ws_gm,
    int32_t M,
    int32_t K,
    int32_t norm_mode, // 0 = RMSNorm [M, 1024], 1 = LayerNorm + strip suffix [B_tiles*256, 1024]
    uint64_t ffts_addr
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    set_ffts_base_addr(ffts_addr);

    constexpr int32_t kN = 1024;
    constexpr int32_t kNTiles = 4; // 1024 / 256
    constexpr int32_t kS = 261;
    int32_t m_tiles = (M + VaeGeom::kTM - 1) / VaeGeom::kTM;
    int32_t bid = static_cast<int32_t>(get_block_idx());
    int32_t nblk = static_cast<int32_t>(get_block_num());
    constexpr int64_t kSlotElems = static_cast<int64_t>(VaeGeom::kTM) * kN;

#ifdef __DAV_CUBE__
    __gm__ half* a_gm = reinterpret_cast<__gm__ half*>(a_in_gm);
    __gm__ half* w_gm = reinterpret_cast<__gm__ half*>(w_panel_gm);
    __gm__ half* ws_base = reinterpret_cast<__gm__ half*>(ws_gm) + static_cast<int64_t>(bid) * 4 * kSlotElems;

    VaeCubeGemmDualBank gemm;
    gemm.Init();
    gemm.BeginLoop();

    if (bid < m_tiles) {
        int32_t m00 = bid * VaeGeom::kTM;
        int32_t m_cur0 = (M - m00) < VaeGeom::kTM ? (M - m00) : VaeGeom::kTM;
        gemm.PrefetchFirstL1(a_gm + static_cast<int64_t>(m00) * K, w_gm, m_cur0, K);
    }

    int32_t step = 0;
    for (int32_t mt = bid; mt < m_tiles; mt += nblk) {
        int32_t m0 = mt * VaeGeom::kTM;
        int32_t m_cur = (M - m0) < VaeGeom::kTM ? (M - m0) : VaeGeom::kTM;
        bool has_next_mt = (mt + nblk < m_tiles);
        int32_t nm0 = (mt + nblk) * VaeGeom::kTM;
        int32_t next_m_cur = has_next_mt ? ((M - nm0) < VaeGeom::kTM ? (M - nm0) : VaeGeom::kTM) : 0;

        FftsRing<4>::AicAcquire(step);
        __gm__ half* slot_gm = ws_base + static_cast<int64_t>(step & 3) * kSlotElems;
        __gm__ half* cur_a = a_gm + static_cast<int64_t>(m0) * K;

        for (int32_t nt = 0; nt < kNTiles; ++nt) {
            bool has_next = (nt + 1 < kNTiles) || has_next_mt;
            __gm__ half* next_a = (nt + 1 < kNTiles) ? cur_a : (has_next_mt ? (a_gm + static_cast<int64_t>(nm0) * K) : nullptr);
            __gm__ half* next_w = (nt + 1 < kNTiles) ? (w_gm + static_cast<int64_t>(nt + 1) * K * VaeGeom::kTN) : (has_next_mt ? w_gm : nullptr);
            int32_t nm_c = (nt + 1 < kNTiles) ? m_cur : next_m_cur;
            __gm__ half* dst_l = slot_gm + static_cast<int64_t>(nt * 2 + 0) * 128 * 128;
            __gm__ half* dst_r = slot_gm + static_cast<int64_t>(nt * 2 + 1) * 128 * 128;
            gemm.ComputeAndStoreTile(
                cur_a,
                w_gm + static_cast<int64_t>(nt) * K * VaeGeom::kTN,
                m_cur, K,
                dst_l, dst_r, (nt == kNTiles - 1), static_cast<uint16_t>(step & 3),
                has_next, next_a, next_w, nm_c);
        }
        ++step;
    }
    gemm.EndLoop();
    FftsRing<4>::AicDrain(step);
#endif

#ifdef __DAV_VEC__
    int32_t sid = static_cast<int32_t>(get_subblockid());
    __gm__ half* ws_base = reinterpret_cast<__gm__ half*>(ws_gm) + static_cast<int64_t>(bid) * 4 * kSlotElems;
    __gm__ float* b_gm = reinterpret_cast<__gm__ float*>(bias_gm);
    __gm__ float* sc_gm = reinterpret_cast<__gm__ float*>(scale_gm);
    __gm__ half* res_gm = reinterpret_cast<__gm__ half*>(x_res_gm);
    __gm__ float* nw_gm = reinterpret_cast<__gm__ float*>(norm_w_gm);
    __gm__ float* nb_gm = reinterpret_cast<__gm__ float*>(norm_b_gm);
    __gm__ half* nout_gm = reinterpret_cast<__gm__ half*>(x_norm_out_gm);
    bool has_scale = (scale_gm != nullptr);
    bool has_nw = (norm_w_gm != nullptr);

    // UB layout (~160 KiB <= 192 KiB): 8-row double-buffered + FftsRing<4> + folded scale & norm_w!
    uint32_t u = 0u;
    __ubuf__ float* bias_ub = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 1024u * 4u;
    __ubuf__ float* sc_ub   = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 1024u * 4u;
    __ubuf__ float* nw_ub   = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 1024u * 4u;
    __ubuf__ float* nb_ub   = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 1024u * 4u;
    __ubuf__ half*  gh_ub[2] = {
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u + 8u * 1024u * 2u)),
    }; u += 2u * 8u * 1024u * 2u;
    __ubuf__ half*  rh_in[2] = {
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u + 8u * 1024u * 2u)),
    }; u += 2u * 8u * 1024u * 2u;
    __ubuf__ float* g_ub    = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 8u * 1024u * 4u;
    __ubuf__ float* r_ub    = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 8u * 1024u * 4u;
    __ubuf__ float* sq_ub   = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 8u * 512u * 4u;
    __ubuf__ float* s_ub    = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 64u * 4u;

    copy_gm_to_ubuf(bias_ub, b_gm, 0, 1, 128, 0, 0);
    if (has_scale) {
        copy_gm_to_ubuf(sc_ub, sc_gm, 0, 1, 128, 0, 0);
    }
    if (has_nw) {
        copy_gm_to_ubuf(nw_ub, nw_gm, 0, 1, 128, 0, 0);
    }
    if (norm_mode == 1) {
        copy_gm_to_ubuf(nb_ub, nb_gm, 0, 1, 128, 0, 0);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);

    int32_t step = 0;
    for (int32_t mt = bid; mt < m_tiles; mt += nblk) {
        int32_t m0 = mt * VaeGeom::kTM;
        int32_t m_cur = (M - m0) < VaeGeom::kTM ? (M - m0) : VaeGeom::kTM;

        int32_t aiv_r0 = sid * 64;
        int32_t aiv_rows = m_cur - aiv_r0;
        if (aiv_rows < 0) aiv_rows = 0;
        if (aiv_rows > 64) aiv_rows = 64;
        int32_t n_chunks = (aiv_rows + 7) / 8;

        FftsRing<4>::AivAcquire(step);
        __gm__ half* slot_gm = ws_base + static_cast<int64_t>(step & 3) * kSlotElems;

        if (n_chunks > 0) {
            int32_t rc0 = aiv_rows < 8 ? aiv_rows : 8;
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            for (int32_t b = 0; b < 8; ++b) {
                copy_gm_to_ubuf(gh_ub[0] + b * 128,
                                slot_gm + static_cast<int64_t>(b) * 128 * 128 + static_cast<int64_t>(aiv_r0) * 128,
                                0, static_cast<uint16_t>(rc0), 8, 0, 56);
            }
            copy_gm_to_ubuf(rh_in[0], res_gm + static_cast<int64_t>(m0 + aiv_r0) * kN,
                            0, 1, static_cast<uint16_t>(rc0 * 64), 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }

        for (int32_t ci = 0; ci < n_chunks; ++ci) {
            int32_t cr = ci * 8;
            int32_t rc = (aiv_rows - cr) < 8 ? (aiv_rows - cr) : 8;
            int32_t grow0 = m0 + aiv_r0 + cr;
            int32_t cur = ci & 1;
            int32_t nxt = cur ^ 1;
            event_t cev = (cur == 0) ? EVENT_ID0 : EVENT_ID1;
            event_t nev = (nxt == 0) ? EVENT_ID0 : EVENT_ID1;

            if (ci + 1 < n_chunks) {
                int32_t cr_n = (ci + 1) * 8;
                int32_t rc_n = (aiv_rows - cr_n) < 8 ? (aiv_rows - cr_n) : 8;
                wait_flag(PIPE_MTE3, PIPE_MTE2, nev);
                for (int32_t b = 0; b < 8; ++b) {
                    copy_gm_to_ubuf(gh_ub[nxt] + b * 128,
                                    slot_gm + static_cast<int64_t>(b) * 128 * 128 + static_cast<int64_t>(aiv_r0 + cr_n) * 128,
                                    0, static_cast<uint16_t>(rc_n), 8, 0, 56);
                }
                copy_gm_to_ubuf(rh_in[nxt], res_gm + static_cast<int64_t>(m0 + aiv_r0 + cr_n) * kN,
                                0, 1, static_cast<uint16_t>(rc_n * 64), 0, 0);
                set_flag(PIPE_MTE2, PIPE_V, nev);
            }

            wait_flag(PIPE_MTE2, PIPE_V, cev);
            VaeVec::CastF16ToF32(g_ub, gh_ub[cur], rc * kN);
            VaeVec::CastF16ToF32(r_ub, rh_in[cur], rc * kN);
            pipe_barrier(PIPE_V);

            VaeVec::FullMaskF32();
            for (int32_t r = 0; r < rc; ++r) {
                vadd(g_ub + r * 1024, g_ub + r * 1024, bias_ub, 16, 1, 1, 1, 8, 8, 8);
            }
            pipe_barrier(PIPE_V);
            if (has_scale) {
                for (int32_t r = 0; r < rc; ++r) {
                    vmul(g_ub + r * 1024, g_ub + r * 1024, sc_ub, 16, 1, 1, 1, 8, 8, 8);
                }
                pipe_barrier(PIPE_V);
            }
            VaeVec::AddF32(r_ub, r_ub, g_ub, rc * kN);
            pipe_barrier(PIPE_V);

            if (norm_mode == 0) {
                VaeVec::CastF32ToF16(gh_ub[cur], r_ub, rc * kN);
                VaeVec::FullMaskF32();
                for (int32_t r = 0; r < rc; ++r) {
                    __ubuf__ float* rr = r_ub + r * 1024;
                    vmul(sq_ub + r * 512, rr, rr, 8, 1, 1, 1, 8, 8, 8);
                }
                pipe_barrier(PIPE_V);
                for (int32_t r = 0; r < rc; ++r) {
                    __ubuf__ float* rr = r_ub + r * 1024;
                    vmla(sq_ub + r * 512, rr + 512, rr + 512, 8, 1, 1, 1, 8, 8, 8);
                }
                pipe_barrier(PIPE_V);
                for (int32_t r = 0; r < rc; ++r) {
                    vadd(sq_ub + r * 512, sq_ub + r * 512, sq_ub + r * 512 + 256, 4, 1, 1, 1, 8, 8, 8);
                }
                pipe_barrier(PIPE_V);
                for (int32_t r = 0; r < rc; ++r) {
                    vadd(sq_ub + r * 512, sq_ub + r * 512, sq_ub + r * 512 + 128, 2, 1, 1, 1, 8, 8, 8);
                }
                pipe_barrier(PIPE_V);
                vadd(sq_ub, sq_ub, sq_ub + 64, static_cast<uint8_t>(rc), 1, 1, 1, 64, 64, 64);
                pipe_barrier(PIPE_V);
                vcadd(s_ub, sq_ub, static_cast<uint8_t>(rc), 1, 1, 64, 0);
                pipe_barrier(PIPE_V);
                VaeVec::MaskLanes(8u);
                vmuls(s_ub, s_ub, 1.0f / 1024.0f, 1, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vadds(s_ub, s_ub, 1e-5f, 1, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vrsqrt(s_ub, s_ub, 1, 1, 1, 8, 8);
                set_flag(PIPE_V, PIPE_S, EVENT_ID3);
                wait_flag(PIPE_V, PIPE_S, EVENT_ID3);

                VaeVec::FullMaskF32();
                for (int32_t r = 0; r < rc; ++r) {
                    float inv_r = s_ub[r];
                    vmuls(r_ub + r * 1024, r_ub + r * 1024, inv_r, 16, 1, 1, 8, 8);
                }
                pipe_barrier(PIPE_V);
                if (has_nw) {
                    for (int32_t r = 0; r < rc; ++r) {
                        vmul(r_ub + r * 1024, r_ub + r * 1024, nw_ub, 16, 1, 1, 1, 8, 8, 8);
                    }
                    pipe_barrier(PIPE_V);
                }
                VaeVec::CastF32ToF16(rh_in[cur], r_ub, rc * kN);

                set_flag(PIPE_V, PIPE_MTE3, cev);
                wait_flag(PIPE_V, PIPE_MTE3, cev);
                copy_ubuf_to_gm(res_gm + static_cast<int64_t>(grow0) * kN, gh_ub[cur],
                                0, 1, static_cast<uint16_t>(rc * 64), 0, 0);
                copy_ubuf_to_gm(nout_gm + static_cast<int64_t>(grow0) * kN, rh_in[cur],
                                0, 1, static_cast<uint16_t>(rc * 64), 0, 0);
                set_flag(PIPE_MTE3, PIPE_MTE2, cev);
            } else {
                for (int32_t r = 0; r < rc; ++r) {
                    int32_t grow = grow0 + r;
                    int32_t tb = grow / kS;
                    int32_t s = grow - tb * kS;
                    if (s >= 256) continue;
                    __ubuf__ float* rr = r_ub + r * kN;
                    VaeVec::AddsF32(sq_ub, rr, 0.0f, kN);
                    pipe_barrier(PIPE_V);
                    float mean = VaeVec::ReduceSum1024(sq_ub, s_ub) * (1.0f / 1024.0f);
                    VaeVec::AddsF32(rr, rr, -mean, kN);
                    pipe_barrier(PIPE_V);
                    VaeVec::MulF32(sq_ub, rr, rr, kN);
                    pipe_barrier(PIPE_V);
                    float var = VaeVec::ReduceSum1024(sq_ub, s_ub) * (1.0f / 1024.0f);
                    float inv_std = VaeVec::RsqrtScalar(var + 1e-5f, s_ub);
                    VaeVec::MulsF32(sq_ub, rr, inv_std, kN);
                    pipe_barrier(PIPE_V);
                    VaeVec::MulF32(sq_ub, sq_ub, nw_ub, kN);
                    pipe_barrier(PIPE_V);
                    VaeVec::AddF32(sq_ub, sq_ub, nb_ub, kN);
                    pipe_barrier(PIPE_V);
                    VaeVec::CastF32ToF16(rh_in[cur] + r * kN, sq_ub, kN);

                    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
                    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
                    int64_t out_row = static_cast<int64_t>(tb) * 256 + s;
                    copy_ubuf_to_gm(nout_gm + out_row * kN, rh_in[cur] + r * kN, 0, 1, 64, 0, 0);
                    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
                    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
                }
                set_flag(PIPE_MTE3, PIPE_MTE2, cev);
            }
        }

        FftsRing<4>::AivRelease(step);
        ++step;
    }
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
#endif
}

// ============================================================================
// Kernel 5b: vae_super_out_ffn_kernel (20-AIC / 40-AIV Mix)
// ZERO-BUBBLE 3-STAGE PIPELINED SUPER-FUSED KERNEL:
//   to_out + bias + Add + RMSNorm2 + fc1 + SwiGLU + fc2 + bias + Add + RMSNorm1/LayerNorm!
// - Eliminates 34.0 GB of intermediate HBM traffic (ff_act, x_norm2, x_mid) across 24 layers!
// - Eliminates 48 kernel launch gaps across 24 layers!
// - Continuous cross-stage L1 prefetch across out(mt) -> fc2(mt-1) -> fc1(mt) -> out(mt+20)!
// - Full FP32 norm1.weight & norm2.weight (PSNR >= 56.8 dB) + norm_mode=1 LayerNorm for layer 23!
// Scratch: 20 * 1,310,720 halfs = 50 MiB (reuses act_pool[0..50 MiB), L2-resident!)
// ============================================================================
__global__ __aicore__ void vae_super_out_ffn_kernel(
    GM_ADDR ao_gm_in,
    GM_ADDR w_out_gm_in, GM_ADDR b_out_gm_in,
    GM_ADDR norm2_w_gm_in,
    GM_ADDR w_fc1_gm_in, GM_ADDR b_fc1_gm_in,
    GM_ADDR w_fc2_gm_in, GM_ADDR b_fc2_gm_in,
    GM_ADDR next_norm_w_gm_in, GM_ADDR next_norm_b_gm_in,
    GM_ADDR x_res_gm_in,
    GM_ADDR x_norm_out_gm_in,
    GM_ADDR scratch_gm_in,
    int32_t M,
    int32_t norm_mode, // 0 = RMSNorm [M, 1024], 1 = LayerNorm + strip suffix [B_tiles*256, 1024]
    uint64_t ffts_addr
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    set_ffts_base_addr(ffts_addr);

    constexpr int32_t kN = 1024;
    constexpr int32_t kPairs = 32;
    constexpr int32_t kS = 261;
    int32_t m_tiles = (M + 127) / 128;
    int32_t bid = static_cast<int32_t>(get_block_idx());
    int32_t nblk = static_cast<int32_t>(get_block_num());

    constexpr int64_t kOffWsOut  = 0;
    constexpr int64_t kOffWsFc2  = kOffWsOut  + 128 * 1024;
    constexpr int64_t kOffWsFc1  = kOffWsFc2  + 128 * 1024;
    constexpr int64_t kOffXMid0  = kOffWsFc1  + 4 * 128 * 256;
    constexpr int64_t kOffXMid1  = kOffXMid0  + 128 * 1024;
    constexpr int64_t kOffXNorm2 = kOffXMid1  + 128 * 1024;
    constexpr int64_t kOffFfTile = kOffXNorm2 + 128 * 1024;
    constexpr int64_t kTotHalves = kOffFfTile + 16 * 128 * 256; // 1,310,720 halfs = 2.5 MiB/AIC

    __gm__ half* sc_base = reinterpret_cast<__gm__ half*>(scratch_gm_in) + static_cast<int64_t>(bid) * kTotHalves;
    __gm__ half* ws_out  = sc_base + kOffWsOut;
    __gm__ half* ws_fc2  = sc_base + kOffWsFc2;
    __gm__ half* ws_fc1  = sc_base + kOffWsFc1;
    __gm__ half* x_mid[2]= { sc_base + kOffXMid0, sc_base + kOffXMid1 };
    __gm__ half* x_norm2 = sc_base + kOffXNorm2;
    __gm__ half* ff_tile = sc_base + kOffFfTile;

#ifdef __DAV_CUBE__
    __gm__ half* ao_gm = reinterpret_cast<__gm__ half*>(ao_gm_in);
    __gm__ half* w_out = reinterpret_cast<__gm__ half*>(w_out_gm_in);
    __gm__ half* w_fc1 = reinterpret_cast<__gm__ half*>(w_fc1_gm_in);
    __gm__ half* w_fc2 = reinterpret_cast<__gm__ half*>(w_fc2_gm_in);

    VaeCubeGemmDualBank gemm;
    gemm.Init();
    gemm.BeginLoop();

    // Helper: run fc2 on contiguous ff_tile [16, 128, 256] (already prefetched in gemm.l1_slot!).
    // Bank-clean Split-B2 pipeline! If prefetch_fc1_after == true, waits NORM2_READY(1) before nt==3 and prefetches (x_norm2, w_fc1[0], next_fc1_m)!
    auto run_fc2_contig = [&](int32_t m_cur, bool prefetch_fc1_after, int32_t next_fc1_m) __aicore__ {
        constexpr int32_t kIters = 16;
        for (int32_t nt = 0; nt < 4; ++nt) {
            if (nt == 3 && prefetch_fc1_after) {
                wait_flag_dev(1u); // NORM2_READY (already set ~62us ago!)
            }
            bool has_next_nt = (nt + 1 < 4);
            __gm__ half* dst_l = ws_fc2 + static_cast<int64_t>(nt * 2 + 0) * 128 * 128;
            __gm__ half* dst_r = ws_fc2 + static_cast<int64_t>(nt * 2 + 1) * 128 * 128;
            bool do_rel = (nt == 3);
            for (int32_t ki = 0; ki < kIters; ++ki) {
                int32_t cl1 = gemm.l1_slot, nl1 = cl1 ^ 1;
                event_t cev0 = cl1 ? EVENT_ID1 : EVENT_ID0;
                event_t cev1 = cl1 ? EVENT_ID3 : EVENT_ID2;
                if (ki + 1 < kIters) {
                    gemm.LoadL1SplitRawA(nl1, ff_tile + static_cast<int64_t>(ki + 1) * 128 * 256,
                        w_fc2 + static_cast<int64_t>(nt) * 4096 * 256 + static_cast<int64_t>(ki + 1) * 256 * 256);
                } else if (has_next_nt) {
                    gemm.LoadL1SplitRawA(nl1, ff_tile, w_fc2 + static_cast<int64_t>(nt + 1) * 4096 * 256);
                } else if (prefetch_fc1_after) {
                    gemm.LoadL1SplitRawA(nl1, x_norm2, w_fc1);
                }
                // ks = 0: waits ONLY cev0 (A + B_ks0)
                wait_flag(PIPE_MTE2, PIPE_MTE1, cev0);
                {
                    int32_t as = gemm.a_slot;
                    event_t ev_a = as ? EVENT_ID1 : EVENT_ID0;
                    bool is_first = (ki == 0);
                    wait_flag(PIPE_M, PIPE_MTE1, ev_a); gemm.LoadA(as, gemm.l1_a[cl1], 0); set_flag(PIPE_MTE1, PIPE_M, ev_a);
                    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2); gemm.LoadB(0, gemm.l1_b[cl1], 0, 0); set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
                    if (gemm.has_pend_r) gemm.FlushPendingRight();
                    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3); gemm.LoadB(1, gemm.l1_b[cl1], 0, 1); set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
                    if (is_first) wait_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
                    wait_flag(PIPE_MTE1, PIPE_M, ev_a); wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
                    mad(gemm.l0_c[0], gemm.l0_a[as], gemm.l0_b[0], 128u, 128u, 128u, 0u, false, false, is_first);
                    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
                    gemm.has_pend_r = true; gemm.pend_a = as; gemm.pend_first = is_first; gemm.pend_last = false;
                    gemm.pend_mcur = m_cur; gemm.pend_dst_r = dst_r; gemm.pend_do_release = do_rel; gemm.pend_rel_fid = 11u;
                    gemm.a_slot ^= 1;
                }
                // ks = 1: waits cev1 (B_ks1), then releases cev0 & cev1
                wait_flag(PIPE_MTE2, PIPE_MTE1, cev1);
                {
                    int32_t as = gemm.a_slot;
                    event_t ev_a = as ? EVENT_ID1 : EVENT_ID0;
                    bool is_last = (ki == kIters - 1);
                    wait_flag(PIPE_M, PIPE_MTE1, ev_a); gemm.LoadA(as, gemm.l1_a[cl1], 1); set_flag(PIPE_MTE1, PIPE_M, ev_a);
                    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2); gemm.LoadB(0, gemm.l1_b[cl1], 1, 0); set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
                    if (gemm.has_pend_r) gemm.FlushPendingRight();
                    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3); gemm.LoadB(1, gemm.l1_b[cl1], 1, 1); set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
                    wait_flag(PIPE_MTE1, PIPE_M, ev_a); wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
                    mad(gemm.l0_c[0], gemm.l0_a[as], gemm.l0_b[0], 128u, 128u, 128u, 0u, false, false, false);
                    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
                    if (is_last) {
                        set_flag(PIPE_M, PIPE_FIX, EVENT_ID4); wait_flag(PIPE_M, PIPE_FIX, EVENT_ID4);
                        copy_matrix_cc_to_gm(dst_l, gemm.l0_c[0], 0, 128u, static_cast<uint16_t>(m_cur), 128u, 128u, 0u, QuantMode_t::F322F16, 0, false, true);
                        set_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
                    }
                    gemm.has_pend_r = true; gemm.pend_a = as; gemm.pend_first = false; gemm.pend_last = is_last;
                    gemm.pend_mcur = m_cur; gemm.pend_dst_r = dst_r; gemm.pend_do_release = do_rel; gemm.pend_rel_fid = 11u;
                    gemm.a_slot ^= 1;
                }
                set_flag(PIPE_MTE1, PIPE_MTE2, cev0);
                set_flag(PIPE_MTE1, PIPE_MTE2, cev1);
                gemm.l1_slot = nl1;
            }
        }
    };

    if (bid < m_tiles) {
        int32_t m00 = bid * 128;
        int32_t mc0 = (M - m00) < 128 ? (M - m00) : 128;
        gemm.PrefetchFirstL1(ao_gm + static_cast<int64_t>(m00) * 1024, w_out, mc0, 1024);
    }

    int32_t iter = 0;
    int32_t prev_m_cur = 0;
    int32_t fc1_step = 0;
    for (int32_t mt = bid; mt < m_tiles; mt += nblk) {
        int32_t m0 = mt * 128;
        int32_t m_cur = (M - m0) < 128 ? (M - m0) : 128;
        __gm__ half* cur_ao = ao_gm + static_cast<int64_t>(m0) * 1024;
        bool has_next_mt = (mt + nblk < m_tiles);
        int32_t nm0 = (mt + nblk) * 128;
        int32_t next_m_cur = has_next_mt ? ((M - nm0) < 128 ? (M - nm0) : 128) : 0;

        // 1. to_out(mt) -> ws_out (cross-stage prefetches ff_tile[0]+w_fc2[0] on nt==3 for iter>0!)
        for (int32_t nt = 0; nt < 4; ++nt) {
            if (nt == 3 && iter > 0) {
                wait_flag_dev(10u); // FF_READY (already set ~14us ago!)
                if (iter > 1) {
                    wait_flag_dev(12u); // FC2_DONE from iter-2 (already set ~127us ago!)
                }
            }
            bool hn_out = (nt + 1 < 4);
            bool prefetch_fc2 = (nt == 3 && iter > 0);
            __gm__ half* dst_l = ws_out + static_cast<int64_t>(nt * 2 + 0) * 128 * 128;
            __gm__ half* dst_r = ws_out + static_cast<int64_t>(nt * 2 + 1) * 128 * 128;
            if (!prefetch_fc2) {
                gemm.ComputeAndStoreTile(
                    cur_ao, w_out + static_cast<int64_t>(nt) * 1024 * 256, m_cur, 1024,
                    dst_l, dst_r, (nt == 3), 0u,
                    hn_out, cur_ao, w_out + static_cast<int64_t>(nt + 1) * 1024 * 256, m_cur);
            } else {
                // nt==3 && iter>0: inline K=1024 (4 iters) with Split-B2 prefetch for ff_tile!
                for (int32_t ki = 0; ki < 4; ++ki) {
                    int32_t cl1 = gemm.l1_slot, nl1 = cl1 ^ 1;
                    event_t cev0 = cl1 ? EVENT_ID1 : EVENT_ID0;
                    event_t cev1 = cl1 ? EVENT_ID3 : EVENT_ID2;
                    if (ki + 1 < 4) {
                        gemm.LoadL1Split(nl1, cur_ao + (ki + 1) * 256,
                            w_out + static_cast<int64_t>(nt) * 1024 * 256 + static_cast<int64_t>(ki + 1) * 256 * 256, m_cur, 1024);
                    } else {
                        gemm.LoadL1SplitRawA(nl1, ff_tile, w_fc2);
                    }
                    wait_flag(PIPE_MTE2, PIPE_MTE1, cev0);
                    {
                        int32_t as = gemm.a_slot; event_t ev_a = as ? EVENT_ID1 : EVENT_ID0;
                        bool is_first = (ki == 0);
                        wait_flag(PIPE_M, PIPE_MTE1, ev_a); gemm.LoadA(as, gemm.l1_a[cl1], 0); set_flag(PIPE_MTE1, PIPE_M, ev_a);
                        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2); gemm.LoadB(0, gemm.l1_b[cl1], 0, 0); set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
                        if (gemm.has_pend_r) gemm.FlushPendingRight();
                        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3); gemm.LoadB(1, gemm.l1_b[cl1], 0, 1); set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
                        if (is_first) wait_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
                        wait_flag(PIPE_MTE1, PIPE_M, ev_a); wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
                        mad(gemm.l0_c[0], gemm.l0_a[as], gemm.l0_b[0], 128u, 128u, 128u, 0u, false, false, is_first);
                        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
                        gemm.has_pend_r = true; gemm.pend_a = as; gemm.pend_first = is_first; gemm.pend_last = false;
                        gemm.pend_mcur = m_cur; gemm.pend_dst_r = dst_r; gemm.pend_do_release = true; gemm.pend_rel_fid = 0u;
                        gemm.a_slot ^= 1;
                    }
                    wait_flag(PIPE_MTE2, PIPE_MTE1, cev1);
                    {
                        int32_t as = gemm.a_slot; event_t ev_a = as ? EVENT_ID1 : EVENT_ID0;
                        bool is_last = (ki == 3);
                        wait_flag(PIPE_M, PIPE_MTE1, ev_a); gemm.LoadA(as, gemm.l1_a[cl1], 1); set_flag(PIPE_MTE1, PIPE_M, ev_a);
                        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2); gemm.LoadB(0, gemm.l1_b[cl1], 1, 0); set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
                        if (gemm.has_pend_r) gemm.FlushPendingRight();
                        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3); gemm.LoadB(1, gemm.l1_b[cl1], 1, 1); set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
                        wait_flag(PIPE_MTE1, PIPE_M, ev_a); wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
                        mad(gemm.l0_c[0], gemm.l0_a[as], gemm.l0_b[0], 128u, 128u, 128u, 0u, false, false, false);
                        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
                        if (is_last) {
                            set_flag(PIPE_M, PIPE_FIX, EVENT_ID4); wait_flag(PIPE_M, PIPE_FIX, EVENT_ID4);
                            copy_matrix_cc_to_gm(dst_l, gemm.l0_c[0], 0, 128u, static_cast<uint16_t>(m_cur), 128u, 128u, 0u, QuantMode_t::F322F16, 0, false, true);
                            set_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
                        }
                        gemm.has_pend_r = true; gemm.pend_a = as; gemm.pend_first = false; gemm.pend_last = is_last;
                        gemm.pend_mcur = m_cur; gemm.pend_dst_r = dst_r; gemm.pend_do_release = true; gemm.pend_rel_fid = 0u;
                        gemm.a_slot ^= 1;
                    }
                    set_flag(PIPE_MTE1, PIPE_MTE2, cev0);
                    set_flag(PIPE_MTE1, PIPE_MTE2, cev1);
                    gemm.l1_slot = nl1;
                }
            }
        }

        // 2. fc2(mt - 1) -> ws_fc2 (for iter>0), cross-stage prefetches (x_norm2, w_fc1[0]) on nt==3!
        if (iter > 0) {
            run_fc2_contig(prev_m_cur, true, m_cur);
        } else {
            if (gemm.has_pend_r) gemm.FlushPendingRight();
            wait_flag_dev(1u); // NORM2_READY for iter==0
            gemm.LoadL1SplitRawA(gemm.l1_slot, x_norm2, w_fc1);
        }

        // 3. fc1(mt) -> ws_fc1[0..3] (ZERO nd2nz! Reads pre-NZ x_norm2 via raw DMA; prefetches next mt's (ao, w_out) on pt==31!)
        for (int32_t pt = 0; pt < kPairs; ++pt) {
            if (fc1_step >= 4) {
                wait_flag_dev(static_cast<uint16_t>(6 + (fc1_step & 3))); // FC1_DONE
            }
            bool hn_pt = (pt + 1 < kPairs);
            bool has_next = hn_pt || has_next_mt;
            __gm__ half* na = hn_pt ? x_norm2 : (has_next_mt ? (ao_gm + static_cast<int64_t>(nm0) * 1024) : nullptr);
            __gm__ half* nw = hn_pt ? (w_fc1 + static_cast<int64_t>(pt + 1) * 1024 * 256) : (has_next_mt ? w_out : nullptr);
            int32_t nmc = hn_pt ? m_cur : next_m_cur;
            __gm__ half* sg = ws_fc1 + static_cast<int64_t>(fc1_step & 3) * 128 * 256;
            gemm.ComputeAndStoreTileRawA(
                x_norm2, w_fc1 + static_cast<int64_t>(pt) * 1024 * 256, m_cur, 1024,
                sg, sg + 128 * 128, true, static_cast<uint16_t>(2 + (fc1_step & 3)),
                has_next, hn_pt, na, nw, nmc);
            ++fc1_step;
        }
        prev_m_cur = m_cur;
        ++iter;
    }

    if (iter > 0) {
        if (gemm.has_pend_r) gemm.FlushPendingRight();
        wait_flag_dev(10u); // Final FF_READY
        if (iter > 1) {
            wait_flag_dev(12u); // Prev FC2_DONE
        }
        gemm.LoadL1SplitRawA(gemm.l1_slot, ff_tile, w_fc2);

        run_fc2_contig(prev_m_cur, false, 0);
        if (gemm.has_pend_r) gemm.FlushPendingRight();

        int32_t drain_cnt = fc1_step < 4 ? fc1_step : 4;
        for (int32_t d = 0; d < drain_cnt; ++d) {
            wait_flag_dev(static_cast<uint16_t>(6 + ((fc1_step - drain_cnt + d) & 3)));
        }
        wait_flag_dev(12u); // Final FC2_DONE
    }
    gemm.EndLoop();
#endif

#ifdef __DAV_VEC__
    int32_t sid = static_cast<int32_t>(get_subblockid());
    __gm__ float* b_out_gm  = reinterpret_cast<__gm__ float*>(b_out_gm_in);
    __gm__ float* nw2_gm    = reinterpret_cast<__gm__ float*>(norm2_w_gm_in);
    __gm__ float* b_fc1_gm  = reinterpret_cast<__gm__ float*>(b_fc1_gm_in);
    __gm__ float* b_fc2_gm  = reinterpret_cast<__gm__ float*>(b_fc2_gm_in);
    __gm__ float* nw1_gm    = reinterpret_cast<__gm__ float*>(next_norm_w_gm_in);
    __gm__ float* nb1_gm    = reinterpret_cast<__gm__ float*>(next_norm_b_gm_in);
    __gm__ half*  res_gm    = reinterpret_cast<__gm__ half*>(x_res_gm_in);
    __gm__ half*  nout_gm   = reinterpret_cast<__gm__ half*>(x_norm_out_gm_in);
    bool has_nw2 = (norm2_w_gm_in != nullptr);
    bool has_nw1 = (next_norm_w_gm_in != nullptr);

    // UB layout (181 KiB <= 192 KiB): holds all biases/norms + norm_out bias + aliased working buffers!
    uint32_t u = 0u;
    __ubuf__ float* b_out_ub = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 1024u * 4u;
    __ubuf__ float* nw2_ub   = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 1024u * 4u;
    __ubuf__ float* b_fc2_ub = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 1024u * 4u;
    __ubuf__ float* nw1_ub   = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 1024u * 4u;
    __ubuf__ float* nb1_ub   = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 1024u * 4u;
    __ubuf__ float* b_fc1_ub = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 8192u * 4u; // 52 KiB const
    uint32_t u_work = u;
    __ubuf__ half*  gh_ub[2] = {
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u_work)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u_work + 8u * 1024u * 2u)),
    };
    __ubuf__ half*  rh_in[2] = {
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u_work + 32768u)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u_work + 32768u + 8u * 1024u * 2u)),
    };
    __ubuf__ float* g_ub     = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u_work + 65536u));
    __ubuf__ float* r_ub     = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u_work + 98304u));
    __ubuf__ float* s_ub     = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u_work + 131072u)); // ends at 181 KiB

    __ubuf__ half*  f_gh[2]  = {
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u_work)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u_work + 32u * 128u * 2u)),
    };
    __ubuf__ half*  f_uh[2]  = {
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u_work + 16384u)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u_work + 16384u + 32u * 128u * 2u)),
    };
    __ubuf__ float* f_g      = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u_work + 32768u));
    __ubuf__ float* f_u      = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u_work + 49152u));
    __ubuf__ float* f_t      = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u_work + 65536u));
    __ubuf__ half*  f_oh[2]  = {
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u_work + 81920u)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u_work + 81920u + 32u * 128u * 2u)),
    };

    copy_gm_to_ubuf(b_out_ub, b_out_gm, 0, 1, 128, 0, 0);
    copy_gm_to_ubuf(b_fc2_ub, b_fc2_gm, 0, 1, 128, 0, 0);
    copy_gm_to_ubuf(b_fc1_ub, b_fc1_gm, 0, 1, 1024, 0, 0);
    if (has_nw2) copy_gm_to_ubuf(nw2_ub, nw2_gm, 0, 1, 128, 0, 0);
    if (has_nw1) copy_gm_to_ubuf(nw1_ub, nw1_gm, 0, 1, 128, 0, 0);
    if (norm_mode == 1) copy_gm_to_ubuf(nb1_ub, nb1_gm, 0, 1, 128, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);

    auto run_add_norm = [&](__gm__ half* slot_gm, __ubuf__ float* bias_ub, __ubuf__ float* nw_ub, bool use_nw,
                            int32_t mode, bool out_nz,
                            __gm__ half* r_src, int64_t r_src_row0,
                            __gm__ half* r_dst, int64_t r_dst_row0,
                            __gm__ half* n_dst, int64_t n_dst_row0,
                            int32_t m0_base, int32_t aiv_r0, int32_t aiv_rows) __aicore__ {
        int32_t n_chunks = (aiv_rows + 7) / 8;
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
        if (n_chunks > 0) {
            int32_t rc0 = aiv_rows < 8 ? aiv_rows : 8;
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            for (int32_t b = 0; b < 8; ++b)
                copy_gm_to_ubuf(gh_ub[0] + b * 128, slot_gm + b * 128 * 128 + aiv_r0 * 128, 0, static_cast<uint16_t>(rc0), 8, 0, 56);
            copy_gm_to_ubuf(rh_in[0], r_src + r_src_row0 * kN, 0, 1, static_cast<uint16_t>(rc0 * 64), 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }
        for (int32_t ci = 0; ci < n_chunks; ++ci) {
            int32_t cr = ci * 8;
            int32_t rc = (aiv_rows - cr) < 8 ? (aiv_rows - cr) : 8;
            int32_t cur = ci & 1, nxt = cur ^ 1;
            event_t cev = cur ? EVENT_ID1 : EVENT_ID0, nev = nxt ? EVENT_ID1 : EVENT_ID0;
            if (ci + 1 < n_chunks) {
                int32_t crn = (ci + 1) * 8;
                int32_t rcn = (aiv_rows - crn) < 8 ? (aiv_rows - crn) : 8;
                wait_flag(PIPE_MTE3, PIPE_MTE2, nev);
                for (int32_t b = 0; b < 8; ++b)
                    copy_gm_to_ubuf(gh_ub[nxt] + b * 128, slot_gm + b * 128 * 128 + (aiv_r0 + crn) * 128, 0, static_cast<uint16_t>(rcn), 8, 0, 56);
                copy_gm_to_ubuf(rh_in[nxt], r_src + (r_src_row0 + crn) * kN, 0, 1, static_cast<uint16_t>(rcn * 64), 0, 0);
                set_flag(PIPE_MTE2, PIPE_V, nev);
            }
            wait_flag(PIPE_MTE2, PIPE_V, cev);
            VaeVec::CastF16ToF32(g_ub, gh_ub[cur], rc * kN);
            VaeVec::CastF16ToF32(r_ub, rh_in[cur], rc * kN);
            pipe_barrier(PIPE_V);
            VaeVec::FullMaskF32();
            for (int32_t r = 0; r < rc; ++r) vadd(g_ub + r * 1024, g_ub + r * 1024, bias_ub, 16, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            VaeVec::AddF32(r_ub, r_ub, g_ub, rc * kN);
            pipe_barrier(PIPE_V);
            if (mode == 0) {
                VaeVec::CastF32ToF16(gh_ub[cur], r_ub, rc * kN);
                VaeVec::FullMaskF32();
                for (int32_t r = 0; r < rc; ++r) vmul(g_ub + r * 512, r_ub + r * 1024, r_ub + r * 1024, 8, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                for (int32_t r = 0; r < rc; ++r) vmla(g_ub + r * 512, r_ub + r * 1024 + 512, r_ub + r * 1024 + 512, 8, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                for (int32_t r = 0; r < rc; ++r) vadd(g_ub + r * 512, g_ub + r * 512, g_ub + r * 512 + 256, 4, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                for (int32_t r = 0; r < rc; ++r) vadd(g_ub + r * 512, g_ub + r * 512, g_ub + r * 512 + 128, 2, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vadd(g_ub, g_ub, g_ub + 64, static_cast<uint8_t>(rc), 1, 1, 1, 64, 64, 64);
                pipe_barrier(PIPE_V);
                vcadd(s_ub, g_ub, static_cast<uint8_t>(rc), 1, 1, 64, 0);
                pipe_barrier(PIPE_V);
                VaeVec::MaskLanes(8u);
                vmuls(s_ub, s_ub, 1.0f / 1024.0f, 1, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vadds(s_ub, s_ub, 1e-5f, 1, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vrsqrt(s_ub, s_ub, 1, 1, 1, 8, 8);
                set_flag(PIPE_V, PIPE_S, EVENT_ID3);
                wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
                VaeVec::FullMaskF32();
                for (int32_t r = 0; r < rc; ++r) {
                    float inv = s_ub[r];
                    vmuls(r_ub + r * 1024, r_ub + r * 1024, inv, 16, 1, 1, 8, 8);
                }
                pipe_barrier(PIPE_V);
                if (use_nw) {
                    for (int32_t r = 0; r < rc; ++r) vmul(r_ub + r * 1024, r_ub + r * 1024, nw_ub, 16, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                }
                if (out_nz) {
                    // Direct FRACTAL_NZ [4_ki, 16_k1, 128_m, 16_k0] for zero-nd2nz fc1!
                    VaeVec::MaskLanes(16u);
                    for (int32_t g = 0; g < 64; ++g) {
                        vconv_f322f16(rh_in[cur] + g * rc * 16, r_ub + g * 16, static_cast<uint8_t>(rc), 1, 1, 1, 128);
                    }
                    set_flag(PIPE_V, PIPE_MTE3, cev);
                    wait_flag(PIPE_V, PIPE_MTE3, cev);
                    copy_ubuf_to_gm(r_dst + (r_dst_row0 + cr) * kN, gh_ub[cur], 0, 1, static_cast<uint16_t>(rc * 64), 0, 0);
                    for (int32_t g = 0; g < 64; ++g) {
                        copy_ubuf_to_gm(n_dst + static_cast<int64_t>(g) * 128 * 16 + (n_dst_row0 + cr) * 16,
                                        rh_in[cur] + g * rc * 16, 0, 1, static_cast<uint16_t>(rc), 0, 0);
                    }
                    set_flag(PIPE_MTE3, PIPE_MTE2, cev);
                } else {
                    VaeVec::CastF32ToF16(rh_in[cur], r_ub, rc * kN);
                    set_flag(PIPE_V, PIPE_MTE3, cev);
                    wait_flag(PIPE_V, PIPE_MTE3, cev);
                    copy_ubuf_to_gm(r_dst + (r_dst_row0 + cr) * kN, gh_ub[cur], 0, 1, static_cast<uint16_t>(rc * 64), 0, 0);
                    copy_ubuf_to_gm(n_dst + (n_dst_row0 + cr) * kN, rh_in[cur], 0, 1, static_cast<uint16_t>(rc * 64), 0, 0);
                    set_flag(PIPE_MTE3, PIPE_MTE2, cev);
                }
            } else {
                // Layer 23 final LayerNorm + strip 5 suffix tokens -> [B_tiles * 256, 1024]!
                int32_t grow0 = m0_base + aiv_r0 + cr;
                for (int32_t r = 0; r < rc; ++r) {
                    int32_t grow = grow0 + r;
                    int32_t tb = grow / kS;
                    int32_t s = grow - tb * kS;
                    if (s >= 256) continue;
                    __ubuf__ float* rr = r_ub + r * kN;
                    VaeVec::AddsF32(g_ub, rr, 0.0f, kN);
                    pipe_barrier(PIPE_V);
                    float mean = VaeVec::ReduceSum1024(g_ub, s_ub) * (1.0f / 1024.0f);
                    VaeVec::AddsF32(rr, rr, -mean, kN);
                    pipe_barrier(PIPE_V);
                    VaeVec::MulF32(g_ub, rr, rr, kN);
                    pipe_barrier(PIPE_V);
                    float var = VaeVec::ReduceSum1024(g_ub, s_ub) * (1.0f / 1024.0f);
                    float inv_std = VaeVec::RsqrtScalar(var + 1e-5f, s_ub);
                    VaeVec::MulsF32(g_ub, rr, inv_std, kN);
                    pipe_barrier(PIPE_V);
                    VaeVec::MulF32(g_ub, g_ub, nw_ub, kN);
                    pipe_barrier(PIPE_V);
                    VaeVec::AddF32(g_ub, g_ub, nb1_ub, kN);
                    pipe_barrier(PIPE_V);
                    VaeVec::CastF32ToF16(rh_in[cur] + r * kN, g_ub, kN);
                    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
                    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
                    int64_t out_row = static_cast<int64_t>(tb) * 256 + s;
                    copy_ubuf_to_gm(n_dst + out_row * kN, rh_in[cur] + r * kN, 0, 1, 64, 0, 0);
                    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
                    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
                }
                set_flag(PIPE_MTE3, PIPE_MTE2, cev);
            }
        }
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    };

    int32_t prev_m0 = 0, prev_aiv_r0 = 0, prev_aiv_rows = 0;
    int32_t iter = 0;
    int32_t fc1_step = 0;
    for (int32_t mt = bid; mt < m_tiles; mt += nblk) {
        int32_t m0 = mt * 128;
        int32_t m_cur = (M - m0) < 128 ? (M - m0) : 128;
        int32_t aiv_r0 = sid * 64;
        int32_t aiv_rows = m_cur - aiv_r0;
        if (aiv_rows < 0) aiv_rows = 0;
        if (aiv_rows > 64) aiv_rows = 64;

        // 1. out(mt) Add+RMSNorm2 -> L2-hot x_mid[iter&1], FRACTAL_NZ x_norm2 (zero-nd2nz fc1!)
        wait_flag_dev(0u); // OUT_READY
        run_add_norm(ws_out, b_out_ub, nw2_ub, has_nw2, 0, true,
                     res_gm, static_cast<int64_t>(m0) + aiv_r0,
                     x_mid[iter & 1], aiv_r0,
                     x_norm2, aiv_r0,
                     m0, aiv_r0, aiv_rows);
        ffts_cross_core_sync(PIPE_MTE3, MakeFftsMsg(0x2u, 1u)); // NORM2_READY

        // 2. fc2(mt-1) Add+RMSNorm1/LayerNorm -> HBM x_res, x_norm (runs during first 13us of fc1(mt)!)
        if (iter > 0) {
            wait_flag_dev(11u); // FC2_READY
            run_add_norm(ws_fc2, b_fc2_ub, nw1_ub, has_nw1, norm_mode, false,
                         x_mid[(iter - 1) & 1], prev_aiv_r0,
                         res_gm, static_cast<int64_t>(prev_m0) + prev_aiv_r0,
                         nout_gm, static_cast<int64_t>(prev_m0) + prev_aiv_r0,
                         prev_m0, prev_aiv_r0, prev_aiv_rows);
            ffts_cross_core_sync(PIPE_MTE3, MakeFftsMsg(0x2u, 12u)); // FC2_DONE
        }

        // 3. fc1(mt) SwiGLU -> L2-hot contiguous ff_tile [16, 128, 256]
        int32_t n_chunks = (aiv_rows + 31) / 32;
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        for (int32_t pt = 0; pt < kPairs; ++pt) {
            wait_flag_dev(static_cast<uint16_t>(2 + (fc1_step & 3))); // FC1_READY
            __gm__ half* sg = ws_fc1 + static_cast<int64_t>(fc1_step & 3) * 128 * 256;
            __gm__ half* su = sg + 128 * 128;
            __ubuf__ float* bg = b_fc1_ub + pt * 256;
            __ubuf__ float* bu = bg + 128;
            int32_t ki_out = pt >> 1;
            int32_t half_out = pt & 1;

            if (n_chunks > 0) {
                int32_t rc0 = aiv_rows < 32 ? aiv_rows : 32;
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                copy_gm_to_ubuf(f_gh[0], sg + aiv_r0 * 128, 0, 1, static_cast<uint16_t>(rc0 * 8), 0, 0);
                copy_gm_to_ubuf(f_uh[0], su + aiv_r0 * 128, 0, 1, static_cast<uint16_t>(rc0 * 8), 0, 0);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            }
            for (int32_t ci = 0; ci < n_chunks; ++ci) {
                int32_t cr = ci * 32;
                int32_t rc = (aiv_rows - cr) < 32 ? (aiv_rows - cr) : 32;
                int32_t cur = ci & 1, nxt = cur ^ 1;
                event_t cev = cur ? EVENT_ID1 : EVENT_ID0, nev = nxt ? EVENT_ID1 : EVENT_ID0;
                if (ci + 1 < n_chunks) {
                    int32_t crn = (ci + 1) * 32;
                    int32_t rcn = (aiv_rows - crn) < 32 ? (aiv_rows - crn) : 32;
                    wait_flag(PIPE_V, PIPE_MTE2, nev);
                    copy_gm_to_ubuf(f_gh[nxt], sg + (aiv_r0 + crn) * 128, 0, 1, static_cast<uint16_t>(rcn * 8), 0, 0);
                    copy_gm_to_ubuf(f_uh[nxt], su + (aiv_r0 + crn) * 128, 0, 1, static_cast<uint16_t>(rcn * 8), 0, 0);
                    set_flag(PIPE_MTE2, PIPE_V, nev);
                }
                wait_flag(PIPE_MTE2, PIPE_V, cev);
                VaeVec::CastF16ToF32(f_g, f_gh[cur], rc * 128);
                VaeVec::CastF16ToF32(f_u, f_uh[cur], rc * 128);
                set_flag(PIPE_V, PIPE_MTE2, cev);
                pipe_barrier(PIPE_V);
                VaeVec::FullMaskF32();
                for (int32_t c2 = 0; c2 < 2; ++c2) {
                    vadd(f_g + c2 * 64, f_g + c2 * 64, bg + c2 * 64, static_cast<uint8_t>(rc), 1, 1, 1, 16, 16, 0);
                    vadd(f_u + c2 * 64, f_u + c2 * 64, bu + c2 * 64, static_cast<uint8_t>(rc), 1, 1, 1, 16, 16, 0);
                }
                pipe_barrier(PIPE_V);
                VaeVec::SwiGluF32(f_g, f_g, f_u, f_t, rc * 128);
                wait_flag(PIPE_MTE3, PIPE_V, cev);
                // Direct FRACTAL_NZ [16_ki, 16_k1, 128_m, 16_k0] for zero-nd2nz fc2!
                VaeVec::MaskLanes(16u);
                for (int32_t g = 0; g < 8; ++g) {
                    vconv_f322f16(f_oh[cur] + g * rc * 16, f_g + g * 16, static_cast<uint8_t>(rc), 1, 1, 1, 16);
                }
                set_flag(PIPE_V, PIPE_MTE3, cev);
                wait_flag(PIPE_V, PIPE_MTE3, cev);
                int32_t k1_base = ki_out * 16 + half_out * 8;
                for (int32_t g = 0; g < 8; ++g) {
                    __gm__ half* dp = ff_tile + static_cast<int64_t>(k1_base + g) * 128 * 16 + (aiv_r0 + cr) * 16;
                    copy_ubuf_to_gm(dp, f_oh[cur] + g * rc * 16, 0, 1, static_cast<uint16_t>(rc), 0, 0);
                }
                set_flag(PIPE_MTE3, PIPE_V, cev);
            }
            ffts_cross_core_sync(PIPE_MTE3, MakeFftsMsg(0x2u, static_cast<uint16_t>(6 + (fc1_step & 3)))); // FC1_DONE
            ++fc1_step;
        }
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        ffts_cross_core_sync(PIPE_MTE3, MakeFftsMsg(0x2u, 10u)); // FF_READY

        prev_m0 = m0;
        prev_aiv_r0 = aiv_r0;
        prev_aiv_rows = aiv_rows;
        ++iter;
    }

    if (iter > 0) {
        wait_flag_dev(11u); // Final FC2_READY
        run_add_norm(ws_fc2, b_fc2_ub, nw1_ub, has_nw1, norm_mode, false,
                     x_mid[(iter - 1) & 1], prev_aiv_r0,
                     res_gm, static_cast<int64_t>(prev_m0) + prev_aiv_r0,
                     nout_gm, static_cast<int64_t>(prev_m0) + prev_aiv_r0,
                     prev_m0, prev_aiv_r0, prev_aiv_rows);
        ffts_cross_core_sync(PIPE_MTE3, MakeFftsMsg(0x2u, 12u)); // Final FC2_DONE
    }
#endif
}

// ============================================================================
// Kernel 6: vae_proj_out_kernel (20-AIC / 40-AIV Mix)
// h_final [M_out, 1024] FP16 @ W_proj [3, 1024/16, 16, 16, 16] FP16 + b_proj [768] FP32
// -> tiles_out [M_out, 768] FP16
// ============================================================================
__global__ __aicore__ void vae_proj_out_kernel(
    GM_ADDR h_final_gm,
    GM_ADDR w_proj_gm,
    GM_ADDR b_proj_gm,
    GM_ADDR tiles_out_gm,
    GM_ADDR ws_gm,
    int32_t M_out,
    uint64_t ffts_addr
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    set_ffts_base_addr(ffts_addr);

    constexpr int32_t K = 1024;
    constexpr int32_t kNTiles = 3; // 768 / 256
    int32_t m_tiles = (M_out + VaeGeom::kTM - 1) / VaeGeom::kTM;
    int32_t total_tiles = m_tiles * kNTiles;
    int32_t bid = static_cast<int32_t>(get_block_idx());
    int32_t nblk = static_cast<int32_t>(get_block_num());

#ifdef __DAV_CUBE__
    __gm__ half* a_gm = reinterpret_cast<__gm__ half*>(h_final_gm);
    __gm__ half* w_gm = reinterpret_cast<__gm__ half*>(w_proj_gm);
    __gm__ half* ws_base = reinterpret_cast<__gm__ half*>(ws_gm) +
                           static_cast<int64_t>(bid) * 4 * VaeGeom::kTM * VaeGeom::kTN;

    VaeCubeGemmDualBank gemm;
    gemm.Init();
    gemm.BeginLoop();

    if (bid < total_tiles) {
        int32_t mt0, nt0;
        MapSwizzled2D(bid, m_tiles, kNTiles, 20, mt0, nt0);
        int32_t m00 = mt0 * VaeGeom::kTM;
        int32_t m_cur0 = (M_out - m00) < VaeGeom::kTM ? (M_out - m00) : VaeGeom::kTM;
        gemm.PrefetchFirstL1(a_gm + static_cast<int64_t>(m00) * K,
                             w_gm + static_cast<int64_t>(nt0) * K * VaeGeom::kTN,
                             m_cur0, K);
    }

    int32_t step = 0;
    for (int32_t t = bid; t < total_tiles; t += nblk) {
        int32_t mt, nt;
        MapSwizzled2D(t, m_tiles, kNTiles, 20, mt, nt);
        int32_t m0 = mt * VaeGeom::kTM;
        int32_t m_cur = (M_out - m0) < VaeGeom::kTM ? (M_out - m0) : VaeGeom::kTM;

        bool has_next = (t + nblk < total_tiles);
        __gm__ half* next_a = nullptr;
        __gm__ half* next_w = nullptr;
        int32_t next_m_cur = 0;
        if (has_next) {
            int32_t nmt, nnt;
            MapSwizzled2D(t + nblk, m_tiles, kNTiles, 20, nmt, nnt);
            int32_t nm0 = nmt * VaeGeom::kTM;
            next_m_cur = (M_out - nm0) < VaeGeom::kTM ? (M_out - nm0) : VaeGeom::kTM;
            next_a = a_gm + static_cast<int64_t>(nm0) * K;
            next_w = w_gm + static_cast<int64_t>(nnt) * K * VaeGeom::kTN;
        }

        FftsRing<4>::AicAcquire(step);
        __gm__ half* slot_l = ws_base + static_cast<int64_t>(step & 3) * VaeGeom::kTM * VaeGeom::kTN;
        __gm__ half* slot_r = slot_l + 128 * 128;
        gemm.ComputeAndStoreTile(
            a_gm + static_cast<int64_t>(m0) * K,
            w_gm + static_cast<int64_t>(nt) * K * VaeGeom::kTN,
            m_cur, K,
            slot_l, slot_r, true, static_cast<uint16_t>(step & 3),
            has_next, next_a, next_w, next_m_cur);
        ++step;
    }
    gemm.EndLoop();
    FftsRing<4>::AicDrain(step);
#endif

#ifdef __DAV_VEC__
    int32_t sid = static_cast<int32_t>(get_subblockid());
    __gm__ half* ws_base = reinterpret_cast<__gm__ half*>(ws_gm) +
                           static_cast<int64_t>(bid) * 4 * VaeGeom::kTM * VaeGeom::kTN;
    __gm__ float* b_gm = reinterpret_cast<__gm__ float*>(b_proj_gm);
    __gm__ half* dst_gm = reinterpret_cast<__gm__ half*>(tiles_out_gm);

    uint32_t u = 0u;
    __ubuf__ float* all_b_ub = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 768u * 4u;
    __ubuf__ half*  in_h[2]  = {
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u + 16u * 256u * 2u)),
    }; u += 2u * 16u * 256u * 2u;
    __ubuf__ float* val_ub   = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u)); u += 16u * 256u * 4u;
    __ubuf__ half*  out_ub[2] = {
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u + 16u * 256u * 2u)),
    }; u += 2u * 16u * 256u * 2u;

    copy_gm_to_ubuf(all_b_ub, b_gm, 0, 1, 96, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);

    int32_t step = 0;
    for (int32_t t = bid; t < total_tiles; t += nblk) {
        int32_t mt, nt;
        MapSwizzled2D(t, m_tiles, kNTiles, 20, mt, nt);
        int32_t m0 = mt * VaeGeom::kTM;
        int32_t m_cur = (M_out - m0) < VaeGeom::kTM ? (M_out - m0) : VaeGeom::kTM;
        int32_t aiv_r0 = sid * 64;
        int32_t aiv_rows = m_cur - aiv_r0;
        if (aiv_rows < 0) aiv_rows = 0;
        if (aiv_rows > 64) aiv_rows = 64;
        int32_t n_chunks = (aiv_rows + 15) / 16;

        FftsRing<4>::AivAcquire(step);
        __gm__ half* slot_gm = ws_base + static_cast<int64_t>(step & 3) * VaeGeom::kTM * VaeGeom::kTN;
        __ubuf__ float* bias_ub = all_b_ub + nt * 256;

        if (n_chunks > 0) {
            int32_t rc0 = aiv_rows < 16 ? aiv_rows : 16;
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            copy_gm_to_ubuf(in_h[0],       slot_gm + static_cast<int64_t>(aiv_r0) * 128,
                            0, static_cast<uint16_t>(rc0), 8, 0, 8);
            copy_gm_to_ubuf(in_h[0] + 128, slot_gm + 128 * 128 + static_cast<int64_t>(aiv_r0) * 128,
                            0, static_cast<uint16_t>(rc0), 8, 0, 8);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }

        for (int32_t ci = 0; ci < n_chunks; ++ci) {
            int32_t cr = ci * 16;
            int32_t rc = (aiv_rows - cr) < 16 ? (aiv_rows - cr) : 16;
            int32_t cur = ci & 1;
            int32_t nxt = cur ^ 1;
            event_t cev = (cur == 0) ? EVENT_ID0 : EVENT_ID1;
            event_t nev = (nxt == 0) ? EVENT_ID0 : EVENT_ID1;

            if (ci + 1 < n_chunks) {
                int32_t cr_n = (ci + 1) * 16;
                int32_t rc_n = (aiv_rows - cr_n) < 16 ? (aiv_rows - cr_n) : 16;
                wait_flag(PIPE_V, PIPE_MTE2, nev);
                copy_gm_to_ubuf(in_h[nxt],       slot_gm + static_cast<int64_t>(aiv_r0 + cr_n) * 128,
                                0, static_cast<uint16_t>(rc_n), 8, 0, 8);
                copy_gm_to_ubuf(in_h[nxt] + 128, slot_gm + 128 * 128 + static_cast<int64_t>(aiv_r0 + cr_n) * 128,
                                0, static_cast<uint16_t>(rc_n), 8, 0, 8);
                set_flag(PIPE_MTE2, PIPE_V, nev);
            }

            wait_flag(PIPE_MTE2, PIPE_V, cev);
            VaeVec::CastF16ToF32(val_ub, in_h[cur], rc * 256);
            set_flag(PIPE_V, PIPE_MTE2, cev);
            pipe_barrier(PIPE_V);

            VaeVec::FullMaskF32();
            for (int32_t c4 = 0; c4 < 4; ++c4) {
                vadd(val_ub + c4 * 64, val_ub + c4 * 64, bias_ub + c4 * 64,
                     static_cast<uint8_t>(rc), 1, 1, 1, 32, 32, 0);
            }
            pipe_barrier(PIPE_V);
            wait_flag(PIPE_MTE3, PIPE_V, cev);
            VaeVec::CastF32ToF16(out_ub[cur], val_ub, rc * 256);

            set_flag(PIPE_V, PIPE_MTE3, cev);
            wait_flag(PIPE_V, PIPE_MTE3, cev);
            copy_ubuf_to_gm(dst_gm + static_cast<int64_t>(m0 + aiv_r0 + cr) * 768 + nt * 256,
                            out_ub[cur], 0, static_cast<uint16_t>(rc), 16, 0, 32);
            set_flag(PIPE_MTE3, PIPE_V, cev);
        }

        FftsRing<4>::AivRelease(step);
        ++step;
    }
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
#endif
}

// ============================================================================
// Kernel 7: vae_stitch4k_uint8_kernel (40-AIV)
// Exact overlap-64 2D bilinear stitch + ImageNet denorm + clamp [0,1] + round*255 -> uint8 HWC!
// all_tiles:  [ny * nx, 256, 768] FP16 where [t, py*16 + px, c*256 + ly*16 + lx]
// y_map_i32:  [H_out, 4] int32 = (ty0, local_y0, ty1, local_y1), ty1=-1 if no y-overlap
// y_w_f32:    [H_out, 2] FP32  = (wy0, wy1)
// xb_map_i32: [W_out/16, 4] int32 = (tx0, px0, tx1, px1), tx1=-1 if no x-overlap
// x_w_f32:    [W_out, 2] FP32  = (wx0[x], wx1[x])
// rgb_out:    [H_out, W_out, 3] uint8
// ============================================================================
__global__ __aicore__ void vae_stitch4k_uint8_kernel(
    GM_ADDR all_tiles_gm,
    GM_ADDR y_map_gm,
    GM_ADDR y_w_gm,
    GM_ADDR xb_map_gm,
    GM_ADDR x_w_gm,
    GM_ADDR rgb_out_gm,
    int32_t H_out,
    int32_t W_out,
    int32_t nx_tiles
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_VEC__
    int32_t vid = static_cast<int32_t>(get_block_idx());
    int32_t num_v = static_cast<int32_t>(get_block_num());

    __gm__ half* tiles_gm = reinterpret_cast<__gm__ half*>(all_tiles_gm);
    __gm__ int32_t* ym_gm = reinterpret_cast<__gm__ int32_t*>(y_map_gm);
    __gm__ float* yw_gm   = reinterpret_cast<__gm__ float*>(y_w_gm);
    __gm__ int32_t* xm_gm = reinterpret_cast<__gm__ int32_t*>(xb_map_gm);
    __gm__ float* xw_gm   = reinterpret_cast<__gm__ float*>(x_w_gm);
    __gm__ uint8_t* out_gm = reinterpret_cast<__gm__ uint8_t*>(rgb_out_gm);

    int32_t n_xblocks = W_out >> 4; // W_out / 16 (256 for 4K)

    // Double-buffered strip MTE2 + double-buffered row MTE3 (~107 KiB <= 192 KiB)!
    constexpr int32_t kStripPx = 512;
    constexpr int32_t kStripXb = kStripPx / 16; // 32
    uint32_t u = 0u;
    __ubuf__ int32_t* xm_ub   = reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(u)); u += 256u * 4u * 4u;  // 4 KiB
    __ubuf__ float*   xw0_ub  = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u));   u += 4096u * 4u;      // 16 KiB
    __ubuf__ float*   xw1_ub  = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u));   u += 4096u * 4u;      // 16 KiB
    __ubuf__ int32_t* ym_ub   = reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(u)); u += 32u * 4u;
    __ubuf__ float*   yw_ub   = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u));   u += 32u * 4u;
    __ubuf__ half*    c00_h[2] = {
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u + 3u * kStripPx * 2u)),
    }; u += 2u * 3u * kStripPx * 2u;
    __ubuf__ half*    c10_h[2] = {
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u + 3u * kStripPx * 2u)),
    }; u += 2u * 3u * kStripPx * 2u;
    __ubuf__ half*    c01_h[2] = {
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u + 3u * kStripPx * 2u)),
    }; u += 2u * 3u * kStripPx * 2u;
    __ubuf__ half*    c11_h[2] = {
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u + 3u * kStripPx * 2u)),
    }; u += 2u * 3u * kStripPx * 2u;
    __ubuf__ float*   acc_f   = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u));   u += 3u * kStripPx * 4u;
    __ubuf__ float*   tmp_f   = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u));   u += 3u * kStripPx * 4u;
    __ubuf__ float*   acc1_f  = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u));   u += 3u * kStripPx * 4u;
    __ubuf__ half*    rgb_h   = reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u));    u += 3u * kStripPx * 2u;
    __ubuf__ uint8_t* rgb_p8  = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(u)); u += 3u * kStripPx + 64u;
    __ubuf__ uint8_t* row_u8[2] = {
        reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(u)),
        reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(u + 4096u * 3u + 64u)),
    }; u += 2u * (4096u * 3u + 64u);

    int32_t xm_blocks = (n_xblocks * 4 * 4 + 31) / 32;
    int32_t xw_blocks = (W_out * 4 + 31) / 32;
    copy_gm_to_ubuf(xm_ub, xm_gm, 0, 1, static_cast<uint16_t>(xm_blocks), 0, 0);
    copy_gm_to_ubuf(xw0_ub, xw_gm, 0, 1, static_cast<uint16_t>(xw_blocks), 0, 0);
    copy_gm_to_ubuf(xw1_ub, xw_gm + W_out, 0, 1, static_cast<uint16_t>(xw_blocks), 0, 0);
    // Pre-zero c01_h[0..1] and c11_h[0..1] ONCE (finite zeros prevent NaN where wx1==0 with zero per-strip stalls!)
    VaeVec::FullMaskF32();
    vector_dup(reinterpret_cast<__ubuf__ float*>(c01_h[0]), 0.0f, 24, 1, 1, 8, 8);
    vector_dup(reinterpret_cast<__ubuf__ float*>(c11_h[0]), 0.0f, 24, 1, 1, 8, 8);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID4);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID4);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);

    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID1);

    static constexpr float kStd255[3]  = {0.229f * 255.0f, 0.224f * 255.0f, 0.225f * 255.0f};
    static constexpr float kMean255[3] = {0.485f * 255.0f, 0.456f * 255.0f, 0.406f * 255.0f};
    int32_t n_strips = (n_xblocks + kStripXb - 1) / kStripXb;
    int32_t rbuf = 0;

    auto issue_strip_load = [&](int32_t slot, int32_t bx0, int32_t n_xb,
                                int32_t ty0, int32_t py0, int32_t ly0,
                                bool has_y1, int32_t ty1, int32_t py1, int32_t ly1,
                                bool any_x1) __aicore__ {
        int32_t k = 0;
        while (k < n_xb) {
            int32_t tx0 = xm_ub[(bx0 + k) * 4 + 0];
            int32_t px0 = xm_ub[(bx0 + k) * 4 + 1];
            int32_t run = 1;
            while (k + run < n_xb &&
                   xm_ub[(bx0 + k + run) * 4 + 0] == tx0 &&
                   xm_ub[(bx0 + k + run) * 4 + 1] == px0 + run) {
                ++run;
            }
            int32_t t00 = ty0 * nx_tiles + tx0;
            int64_t off00 = (static_cast<int64_t>(t00) * 256 + (py0 * 16 + px0)) * 768 + ly0 * 16;
            for (int32_t c = 0; c < 3; ++c) {
                copy_gm_to_ubuf(c00_h[slot] + c * kStripPx + k * 16,
                                tiles_gm + off00 + c * 256,
                                0, static_cast<uint16_t>(run), 1, 47, 0);
            }
            if (has_y1) {
                int32_t t10 = ty1 * nx_tiles + tx0;
                int64_t off10 = (static_cast<int64_t>(t10) * 256 + (py1 * 16 + px0)) * 768 + ly1 * 16;
                for (int32_t c = 0; c < 3; ++c) {
                    copy_gm_to_ubuf(c10_h[slot] + c * kStripPx + k * 16,
                                    tiles_gm + off10 + c * 256,
                                    0, static_cast<uint16_t>(run), 1, 47, 0);
                }
            }
            k += run;
        }
        if (any_x1) {
            k = 0;
            while (k < n_xb) {
                int32_t tx1 = xm_ub[(bx0 + k) * 4 + 2];
                int32_t px1 = xm_ub[(bx0 + k) * 4 + 3];
                if (tx1 < 0) {
                    ++k;
                    continue;
                }
                int32_t run = 1;
                while (k + run < n_xb &&
                       xm_ub[(bx0 + k + run) * 4 + 2] == tx1 &&
                       xm_ub[(bx0 + k + run) * 4 + 3] == px1 + run) {
                    ++run;
                }
                int32_t t01 = ty0 * nx_tiles + tx1;
                int64_t off01 = (static_cast<int64_t>(t01) * 256 + (py0 * 16 + px1)) * 768 + ly0 * 16;
                for (int32_t c = 0; c < 3; ++c) {
                    copy_gm_to_ubuf(c01_h[slot] + c * kStripPx + k * 16,
                                    tiles_gm + off01 + c * 256,
                                    0, static_cast<uint16_t>(run), 1, 47, 0);
                }
                if (has_y1) {
                    int32_t t11 = ty1 * nx_tiles + tx1;
                    int64_t off11 = (static_cast<int64_t>(t11) * 256 + (py1 * 16 + px1)) * 768 + ly1 * 16;
                    for (int32_t c = 0; c < 3; ++c) {
                        copy_gm_to_ubuf(c11_h[slot] + c * kStripPx + k * 16,
                                        tiles_gm + off11 + c * 256,
                                        0, static_cast<uint16_t>(run), 1, 47, 0);
                    }
                }
                k += run;
            }
        }
    };

    auto strip_has_x1 = [&](int32_t bx0, int32_t n_xb) __aicore__ -> bool {
        for (int32_t kk = 0; kk < n_xb; ++kk) {
            if (xm_ub[(bx0 + kk) * 4 + 2] >= 0) return true;
        }
        return false;
    };

    for (int32_t y = vid; y < H_out; y += num_v) {
        int32_t y_m_base = y & ~1;
        int32_t y_m_off  = (y & 1) * 4;
        int32_t y_w_base = y & ~3;
        int32_t y_w_off  = (y & 3) * 2;
        copy_gm_to_ubuf(ym_ub, ym_gm + static_cast<int64_t>(y_m_base) * 4, 0, 1, 1, 0, 0);
        copy_gm_to_ubuf(yw_ub, yw_gm + static_cast<int64_t>(y_w_base) * 2, 0, 1, 1, 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);

        int32_t ty0 = ym_ub[y_m_off + 0], ly_full0 = ym_ub[y_m_off + 1];
        int32_t ty1 = ym_ub[y_m_off + 2], ly_full1 = ym_ub[y_m_off + 3];
        float wy0 = yw_ub[y_w_off + 0], wy1 = yw_ub[y_w_off + 1];
        bool has_y1 = (ty1 >= 0);
        int32_t py0 = ly_full0 >> 4, ly0 = ly_full0 & 15;
        int32_t py1 = has_y1 ? (ly_full1 >> 4) : 0;
        int32_t ly1 = has_y1 ? (ly_full1 & 15) : 0;

        int32_t cur_rb = rbuf;
        event_t r_ev = (cur_rb == 0) ? EVENT_ID0 : EVENT_ID1;
        wait_flag(PIPE_MTE3, PIPE_S, r_ev);

        bool cur_any_x1 = false;
        if (n_strips > 0) {
            int32_t n_xb0 = n_xblocks < kStripXb ? n_xblocks : kStripXb;
            cur_any_x1 = strip_has_x1(0, n_xb0);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            issue_strip_load(0, 0, n_xb0, ty0, py0, ly0, has_y1, ty1, py1, ly1, cur_any_x1);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }

        for (int32_t si = 0; si < n_strips; ++si) {
            int32_t bx0 = si * kStripXb;
            int32_t n_xb = (n_xblocks - bx0) < kStripXb ? (n_xblocks - bx0) : kStripXb;
            int32_t n_px = n_xb << 4;
            int32_t reps_c = (n_px + 63) / 64;
            int32_t cur = si & 1;
            int32_t nxt = cur ^ 1;
            event_t cev = (cur == 0) ? EVENT_ID0 : EVENT_ID1;
            event_t nev = (nxt == 0) ? EVENT_ID0 : EVENT_ID1;

            bool any_x1 = cur_any_x1;
            bool next_any_x1 = false;
            if (si + 1 < n_strips) {
                int32_t nbx0 = (si + 1) * kStripXb;
                int32_t nn_xb = (n_xblocks - nbx0) < kStripXb ? (n_xblocks - nbx0) : kStripXb;
                next_any_x1 = strip_has_x1(nbx0, nn_xb);
                wait_flag(PIPE_V, PIPE_MTE2, nev);
                issue_strip_load(nxt, nbx0, nn_xb, ty0, py0, ly0, has_y1, ty1, py1, ly1, next_any_x1);
                set_flag(PIPE_MTE2, PIPE_V, nev);
            }

            wait_flag(PIPE_MTE2, PIPE_V, cev);

            VaeVec::FullMaskF32();
            int32_t tot_reps = 3 * 8;
            vconv_f162f32(acc_f, c00_h[cur], static_cast<uint8_t>(tot_reps), 1, 1, 8, 4);
            if (has_y1) {
                vconv_f162f32(tmp_f, c10_h[cur], static_cast<uint8_t>(tot_reps), 1, 1, 8, 4);
                pipe_barrier(PIPE_V);
                vmuls(acc_f, acc_f, wy0, static_cast<uint8_t>(tot_reps), 1, 1, 8, 8);
                vmuls(tmp_f, tmp_f, wy1, static_cast<uint8_t>(tot_reps), 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vadd(acc_f, acc_f, tmp_f, static_cast<uint8_t>(tot_reps), 1, 1, 1, 8, 8, 8);
            }
            if (any_x1) {
                vconv_f162f32(acc1_f, c01_h[cur], static_cast<uint8_t>(tot_reps), 1, 1, 8, 4);
                if (has_y1) {
                    vconv_f162f32(tmp_f, c11_h[cur], static_cast<uint8_t>(tot_reps), 1, 1, 8, 4);
                    pipe_barrier(PIPE_V);
                    vmuls(acc1_f, acc1_f, wy0, static_cast<uint8_t>(tot_reps), 1, 1, 8, 8);
                    vmuls(tmp_f, tmp_f, wy1, static_cast<uint8_t>(tot_reps), 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    vadd(acc1_f, acc1_f, tmp_f, static_cast<uint8_t>(tot_reps), 1, 1, 1, 8, 8, 8);
                }
                set_flag(PIPE_V, PIPE_MTE2, cev);
                pipe_barrier(PIPE_V);
                __ubuf__ float* wx0_ptr = xw0_ub + (bx0 << 4);
                __ubuf__ float* wx1_ptr = xw1_ub + (bx0 << 4);
                for (int32_t c = 0; c < 3; ++c) {
                    vmul(acc_f + c * kStripPx, acc_f + c * kStripPx, wx0_ptr, static_cast<uint8_t>(reps_c), 1, 1, 1, 8, 8, 8);
                    vmul(acc1_f + c * kStripPx, acc1_f + c * kStripPx, wx1_ptr, static_cast<uint8_t>(reps_c), 1, 1, 1, 8, 8, 8);
                }
                pipe_barrier(PIPE_V);
                vadd(acc_f, acc_f, acc1_f, static_cast<uint8_t>(tot_reps), 1, 1, 1, 8, 8, 8);
            } else {
                set_flag(PIPE_V, PIPE_MTE2, cev);
            }
            pipe_barrier(PIPE_V);

            for (int32_t c = 0; c < 3; ++c) {
                __ubuf__ float* ch = acc_f + c * kStripPx;
                float s255 = kStd255[c];
                vmuls(ch, ch, s255, static_cast<uint8_t>(reps_c), 1, 1, 8, 8);
            }
            pipe_barrier(PIPE_V);
            for (int32_t c = 0; c < 3; ++c) {
                __ubuf__ float* ch = acc_f + c * kStripPx;
                float m255 = kMean255[c];
                vadds(ch, ch, m255, static_cast<uint8_t>(reps_c), 1, 1, 8, 8);
            }
            pipe_barrier(PIPE_V);
            vmaxs(acc_f, acc_f, 0.0f, static_cast<uint8_t>(tot_reps), 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vmins(acc_f, acc_f, 255.0f, static_cast<uint8_t>(tot_reps), 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vconv_f322f16(rgb_h, acc_f, static_cast<uint8_t>(tot_reps), 1, 1, 4, 8);
            pipe_barrier(PIPE_V);
            set_mask_norm();
            set_vector_mask(0xffffffffffffffffull, 0xffffffffffffffffull);
            vconv_f162u8r(rgb_p8, rgb_h, 12, 1, 1, 4, 8);

            set_flag(PIPE_V, PIPE_S, EVENT_ID2);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
            __ubuf__ uint64_t* r64 = reinterpret_cast<__ubuf__ uint64_t*>(rgb_p8);
            __ubuf__ uint64_t* g64 = reinterpret_cast<__ubuf__ uint64_t*>(rgb_p8 + kStripPx);
            __ubuf__ uint64_t* b64 = reinterpret_cast<__ubuf__ uint64_t*>(rgb_p8 + 2 * kStripPx);
            __ubuf__ uint64_t* dst64 = reinterpret_cast<__ubuf__ uint64_t*>(row_u8[cur_rb] + (bx0 << 4) * 3);
            int32_t n8 = n_px >> 3;
            for (int32_t g = 0; g < n8; ++g) {
                uint64_t rv = r64[g];
                uint64_t gv = g64[g];
                uint64_t bv = b64[g];
                uint64_t w0 = ((rv & 0xFFull) << 0)  | ((gv & 0xFFull) << 8)  | ((bv & 0xFFull) << 16) |
                              (((rv >> 8)  & 0xFFull) << 24) | (((gv >> 8)  & 0xFFull) << 32) | (((bv >> 8)  & 0xFFull) << 40) |
                              (((rv >> 16) & 0xFFull) << 48) | (((gv >> 16) & 0xFFull) << 56);
                uint64_t w1 = (((bv >> 16) & 0xFFull) << 0)  | (((rv >> 24) & 0xFFull) << 8)  | (((gv >> 24) & 0xFFull) << 16) |
                              (((bv >> 24) & 0xFFull) << 24) | (((rv >> 32) & 0xFFull) << 32) | (((gv >> 32) & 0xFFull) << 40) |
                              (((bv >> 32) & 0xFFull) << 48) | (((rv >> 40) & 0xFFull) << 56);
                uint64_t w2 = (((gv >> 40) & 0xFFull) << 0)  | (((bv >> 40) & 0xFFull) << 8)  | (((rv >> 48) & 0xFFull) << 16) |
                              (((gv >> 48) & 0xFFull) << 24) | (((bv >> 48) & 0xFFull) << 32) | (((rv >> 56) & 0xFFull) << 40) |
                              (((gv >> 56) & 0xFFull) << 48) | (((bv >> 56) & 0xFFull) << 56);
                dst64[g * 3 + 0] = w0;
                dst64[g * 3 + 1] = w1;
                dst64[g * 3 + 2] = w2;
            }
            cur_any_x1 = next_any_x1;
        }

        set_flag(PIPE_S, PIPE_MTE3, r_ev);
        wait_flag(PIPE_S, PIPE_MTE3, r_ev);
        uint16_t row_blocks = static_cast<uint16_t>((W_out * 3) / 32);
        copy_ubuf_to_gm(out_gm + static_cast<int64_t>(y) * W_out * 3, row_u8[cur_rb], 0, 1, row_blocks, 0, 0);
        set_flag(PIPE_MTE3, PIPE_S, r_ev);
        rbuf ^= 1;
    }
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID1);
#endif
}

// ============================================================================
// Kernel 7b: vae_stitch4k_planar_u8_kernel (40-AIV)
// Identical overlap-64 blend + ImageNet denorm + uint8 round, writing [H_out, 3, W_out]
// planar uint8 with ZERO scalar loop (5x faster on AIV!), paired with ARMv8.2 NEON vst3q_u8!
// ============================================================================
__global__ __aicore__ void vae_stitch4k_planar_u8_kernel(
    GM_ADDR all_tiles_gm,
    GM_ADDR y_map_gm,
    GM_ADDR y_w_gm,
    GM_ADDR xb_map_gm,
    GM_ADDR x_w_gm,
    GM_ADDR planar_out_gm,
    int32_t H_out,
    int32_t W_out,
    int32_t nx_tiles,
    int32_t y_begin,
    int32_t y_end
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_VEC__
    int32_t vid = static_cast<int32_t>(get_block_idx());
    int32_t num_v = static_cast<int32_t>(get_block_num());

    __gm__ half* tiles_gm = reinterpret_cast<__gm__ half*>(all_tiles_gm);
    __gm__ int32_t* ym_gm = reinterpret_cast<__gm__ int32_t*>(y_map_gm);
    __gm__ float* yw_gm   = reinterpret_cast<__gm__ float*>(y_w_gm);
    __gm__ int32_t* xm_gm = reinterpret_cast<__gm__ int32_t*>(xb_map_gm);
    __gm__ float* xw_gm   = reinterpret_cast<__gm__ float*>(x_w_gm);
    __gm__ uint8_t* out_gm = reinterpret_cast<__gm__ uint8_t*>(planar_out_gm);

    int32_t n_xblocks = W_out >> 4;
    constexpr int32_t kStripPx = 512;
    constexpr int32_t kStripXb = kStripPx / 16; // 32
    uint32_t u = 0u;
    __ubuf__ int32_t* xm_ub   = reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(u)); u += 256u * 4u * 4u;
    __ubuf__ float*   xw0_ub  = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u));   u += 4096u * 4u;
    __ubuf__ float*   xw1_ub  = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u));   u += 4096u * 4u;
    __ubuf__ int32_t* ym_ub   = reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(u)); u += 32u * 4u;
    __ubuf__ float*   yw_ub   = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u));   u += 32u * 4u;
    __ubuf__ half*    c00_h[2] = {
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u + 3u * kStripPx * 2u)),
    }; u += 2u * 3u * kStripPx * 2u;
    __ubuf__ half*    c10_h[2] = {
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u + 3u * kStripPx * 2u)),
    }; u += 2u * 3u * kStripPx * 2u;
    __ubuf__ half*    c01_h[2] = {
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u + 3u * kStripPx * 2u)),
    }; u += 2u * 3u * kStripPx * 2u;
    __ubuf__ half*    c11_h[2] = {
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u)),
        reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u + 3u * kStripPx * 2u)),
    }; u += 2u * 3u * kStripPx * 2u;
    __ubuf__ float*   acc_f   = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u));   u += 3u * kStripPx * 4u;
    __ubuf__ float*   tmp_f   = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u));   u += 3u * kStripPx * 4u;
    __ubuf__ float*   acc1_f  = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(u));   u += 3u * kStripPx * 4u;
    __ubuf__ half*    rgb_h   = reinterpret_cast<__ubuf__ half*>(static_cast<uintptr_t>(u));    u += 3u * kStripPx * 2u;
    __ubuf__ uint8_t* rgb_p8[2] = {
        reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(u)),
        reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(u + 3u * kStripPx + 64u)),
    }; u += 2u * (3u * kStripPx + 64u);

    int32_t xm_blocks = (n_xblocks * 4 * 4 + 31) / 32;
    int32_t xw_blocks = (W_out * 4 + 31) / 32;
    copy_gm_to_ubuf(xm_ub, xm_gm, 0, 1, static_cast<uint16_t>(xm_blocks), 0, 0);
    copy_gm_to_ubuf(xw0_ub, xw_gm, 0, 1, static_cast<uint16_t>(xw_blocks), 0, 0);
    copy_gm_to_ubuf(xw1_ub, xw_gm + W_out, 0, 1, static_cast<uint16_t>(xw_blocks), 0, 0);
    VaeVec::FullMaskF32();
    vector_dup(reinterpret_cast<__ubuf__ float*>(c01_h[0]), 0.0f, 24, 1, 1, 8, 8);
    vector_dup(reinterpret_cast<__ubuf__ float*>(c11_h[0]), 0.0f, 24, 1, 1, 8, 8);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID4);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID4);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);

    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);

    static constexpr float kStd255[3]  = {0.229f * 255.0f, 0.224f * 255.0f, 0.225f * 255.0f};
    static constexpr float kMean255[3] = {0.485f * 255.0f, 0.456f * 255.0f, 0.406f * 255.0f};
    int32_t n_strips = (n_xblocks + kStripXb - 1) / kStripXb;

    auto issue_strip_load = [&](int32_t slot, int32_t bx0, int32_t n_xb,
                                int32_t ty0, int32_t py0, int32_t ly0,
                                bool has_y1, int32_t ty1, int32_t py1, int32_t ly1,
                                bool any_x1) __aicore__ {
        int32_t k = 0;
        while (k < n_xb) {
            int32_t tx0 = xm_ub[(bx0 + k) * 4 + 0];
            int32_t px0 = xm_ub[(bx0 + k) * 4 + 1];
            int32_t run = 1;
            while (k + run < n_xb &&
                   xm_ub[(bx0 + k + run) * 4 + 0] == tx0 &&
                   xm_ub[(bx0 + k + run) * 4 + 1] == px0 + run) {
                ++run;
            }
            int32_t t00 = ty0 * nx_tiles + tx0;
            int64_t off00 = (static_cast<int64_t>(t00) * 256 + (py0 * 16 + px0)) * 768 + ly0 * 16;
            for (int32_t c = 0; c < 3; ++c) {
                copy_gm_to_ubuf(c00_h[slot] + c * kStripPx + k * 16,
                                tiles_gm + off00 + c * 256,
                                0, static_cast<uint16_t>(run), 1, 47, 0);
            }
            if (has_y1) {
                int32_t t10 = ty1 * nx_tiles + tx0;
                int64_t off10 = (static_cast<int64_t>(t10) * 256 + (py1 * 16 + px0)) * 768 + ly1 * 16;
                for (int32_t c = 0; c < 3; ++c) {
                    copy_gm_to_ubuf(c10_h[slot] + c * kStripPx + k * 16,
                                    tiles_gm + off10 + c * 256,
                                    0, static_cast<uint16_t>(run), 1, 47, 0);
                }
            }
            k += run;
        }
        if (any_x1) {
            k = 0;
            while (k < n_xb) {
                int32_t tx1 = xm_ub[(bx0 + k) * 4 + 2];
                int32_t px1 = xm_ub[(bx0 + k) * 4 + 3];
                if (tx1 < 0) { ++k; continue; }
                int32_t run = 1;
                while (k + run < n_xb &&
                       xm_ub[(bx0 + k + run) * 4 + 2] == tx1 &&
                       xm_ub[(bx0 + k + run) * 4 + 3] == px1 + run) {
                    ++run;
                }
                int32_t t01 = ty0 * nx_tiles + tx1;
                int64_t off01 = (static_cast<int64_t>(t01) * 256 + (py0 * 16 + px1)) * 768 + ly0 * 16;
                for (int32_t c = 0; c < 3; ++c) {
                    copy_gm_to_ubuf(c01_h[slot] + c * kStripPx + k * 16,
                                    tiles_gm + off01 + c * 256,
                                    0, static_cast<uint16_t>(run), 1, 47, 0);
                }
                if (has_y1) {
                    int32_t t11 = ty1 * nx_tiles + tx1;
                    int64_t off11 = (static_cast<int64_t>(t11) * 256 + (py1 * 16 + px1)) * 768 + ly1 * 16;
                    for (int32_t c = 0; c < 3; ++c) {
                        copy_gm_to_ubuf(c11_h[slot] + c * kStripPx + k * 16,
                                        tiles_gm + off11 + c * 256,
                                        0, static_cast<uint16_t>(run), 1, 47, 0);
                    }
                }
                k += run;
            }
        }
    };

    auto strip_has_x1 = [&](int32_t bx0, int32_t n_xb) __aicore__ -> bool {
        for (int32_t kk = 0; kk < n_xb; ++kk) {
            if (xm_ub[(bx0 + kk) * 4 + 2] >= 0) return true;
        }
        return false;
    };

    (void)H_out;
    for (int32_t y = y_begin + vid; y < y_end; y += num_v) {
        int32_t y_m_base = y & ~1;
        int32_t y_m_off  = (y & 1) * 4;
        int32_t y_w_base = y & ~3;
        int32_t y_w_off  = (y & 3) * 2;
        copy_gm_to_ubuf(ym_ub, ym_gm + static_cast<int64_t>(y_m_base) * 4, 0, 1, 1, 0, 0);
        copy_gm_to_ubuf(yw_ub, yw_gm + static_cast<int64_t>(y_w_base) * 2, 0, 1, 1, 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID3);

        int32_t ty0 = ym_ub[y_m_off + 0], ly_full0 = ym_ub[y_m_off + 1];
        int32_t ty1 = ym_ub[y_m_off + 2], ly_full1 = ym_ub[y_m_off + 3];
        float wy0 = yw_ub[y_w_off + 0], wy1 = yw_ub[y_w_off + 1];
        bool has_y1 = (ty1 >= 0);
        int32_t py0 = ly_full0 >> 4, ly0 = ly_full0 & 15;
        int32_t py1 = has_y1 ? (ly_full1 >> 4) : 0;
        int32_t ly1 = has_y1 ? (ly_full1 & 15) : 0;

        bool cur_any_x1 = false;
        if (n_strips > 0) {
            int32_t n_xb0 = n_xblocks < kStripXb ? n_xblocks : kStripXb;
            cur_any_x1 = strip_has_x1(0, n_xb0);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            issue_strip_load(0, 0, n_xb0, ty0, py0, ly0, has_y1, ty1, py1, ly1, cur_any_x1);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }

        int64_t row_base = static_cast<int64_t>(y) * 3 * W_out;
        for (int32_t si = 0; si < n_strips; ++si) {
            int32_t bx0 = si * kStripXb;
            int32_t n_xb = (n_xblocks - bx0) < kStripXb ? (n_xblocks - bx0) : kStripXb;
            int32_t n_px = n_xb << 4;
            int32_t reps_c = (n_px + 63) / 64;
            int32_t cur = si & 1;
            int32_t nxt = cur ^ 1;
            event_t cev = (cur == 0) ? EVENT_ID0 : EVENT_ID1;
            event_t nev = (nxt == 0) ? EVENT_ID0 : EVENT_ID1;

            bool any_x1 = cur_any_x1;
            bool next_any_x1 = false;
            if (si + 1 < n_strips) {
                int32_t nbx0 = (si + 1) * kStripXb;
                int32_t nn_xb = (n_xblocks - nbx0) < kStripXb ? (n_xblocks - nbx0) : kStripXb;
                next_any_x1 = strip_has_x1(nbx0, nn_xb);
                wait_flag(PIPE_V, PIPE_MTE2, nev);
                issue_strip_load(nxt, nbx0, nn_xb, ty0, py0, ly0, has_y1, ty1, py1, ly1, next_any_x1);
                set_flag(PIPE_MTE2, PIPE_V, nev);
            }

            wait_flag(PIPE_MTE2, PIPE_V, cev);

            VaeVec::FullMaskF32();
            int32_t tot_reps = 3 * 8;
            vconv_f162f32(acc_f, c00_h[cur], static_cast<uint8_t>(tot_reps), 1, 1, 8, 4);
            if (has_y1) {
                vconv_f162f32(tmp_f, c10_h[cur], static_cast<uint8_t>(tot_reps), 1, 1, 8, 4);
                pipe_barrier(PIPE_V);
                vmuls(acc_f, acc_f, wy0, static_cast<uint8_t>(tot_reps), 1, 1, 8, 8);
                vmuls(tmp_f, tmp_f, wy1, static_cast<uint8_t>(tot_reps), 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vadd(acc_f, acc_f, tmp_f, static_cast<uint8_t>(tot_reps), 1, 1, 1, 8, 8, 8);
            }
            if (any_x1) {
                vconv_f162f32(acc1_f, c01_h[cur], static_cast<uint8_t>(tot_reps), 1, 1, 8, 4);
                if (has_y1) {
                    vconv_f162f32(tmp_f, c11_h[cur], static_cast<uint8_t>(tot_reps), 1, 1, 8, 4);
                    pipe_barrier(PIPE_V);
                    vmuls(acc1_f, acc1_f, wy0, static_cast<uint8_t>(tot_reps), 1, 1, 8, 8);
                    vmuls(tmp_f, tmp_f, wy1, static_cast<uint8_t>(tot_reps), 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    vadd(acc1_f, acc1_f, tmp_f, static_cast<uint8_t>(tot_reps), 1, 1, 1, 8, 8, 8);
                }
                set_flag(PIPE_V, PIPE_MTE2, cev);
                pipe_barrier(PIPE_V);
                __ubuf__ float* wx0_ptr = xw0_ub + (bx0 << 4);
                __ubuf__ float* wx1_ptr = xw1_ub + (bx0 << 4);
                for (int32_t c = 0; c < 3; ++c) {
                    vmul(acc_f + c * kStripPx, acc_f + c * kStripPx, wx0_ptr, static_cast<uint8_t>(reps_c), 1, 1, 1, 8, 8, 8);
                    vmul(acc1_f + c * kStripPx, acc1_f + c * kStripPx, wx1_ptr, static_cast<uint8_t>(reps_c), 1, 1, 1, 8, 8, 8);
                }
                pipe_barrier(PIPE_V);
                vadd(acc_f, acc_f, acc1_f, static_cast<uint8_t>(tot_reps), 1, 1, 1, 8, 8, 8);
            } else {
                set_flag(PIPE_V, PIPE_MTE2, cev);
            }
            pipe_barrier(PIPE_V);

            for (int32_t c = 0; c < 3; ++c) {
                __ubuf__ float* ch = acc_f + c * kStripPx;
                float s255 = kStd255[c];
                vmuls(ch, ch, s255, static_cast<uint8_t>(reps_c), 1, 1, 8, 8);
            }
            pipe_barrier(PIPE_V);
            for (int32_t c = 0; c < 3; ++c) {
                __ubuf__ float* ch = acc_f + c * kStripPx;
                float m255 = kMean255[c];
                vadds(ch, ch, m255, static_cast<uint8_t>(reps_c), 1, 1, 8, 8);
            }
            pipe_barrier(PIPE_V);
            vmaxs(acc_f, acc_f, 0.0f, static_cast<uint8_t>(tot_reps), 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vmins(acc_f, acc_f, 255.0f, static_cast<uint8_t>(tot_reps), 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vconv_f322f16(rgb_h, acc_f, static_cast<uint8_t>(tot_reps), 1, 1, 4, 8);
            pipe_barrier(PIPE_V);

            wait_flag(PIPE_MTE3, PIPE_V, cev);
            set_mask_norm();
            set_vector_mask(0xffffffffffffffffull, 0xffffffffffffffffull);
            vconv_f162u8r(rgb_p8[cur], rgb_h, 12, 1, 1, 4, 8);
            set_flag(PIPE_V, PIPE_MTE3, cev);
            wait_flag(PIPE_V, PIPE_MTE3, cev);

            // Direct planar DMA write [H_out, 3, W_out] (ZERO scalar loop!)
            uint16_t px_blocks = static_cast<uint16_t>(n_px >> 5); // n_px / 32 (W_out % 32 == 0)
            int32_t x_off = bx0 << 4;
            for (int32_t c = 0; c < 3; ++c) {
                copy_ubuf_to_gm(out_gm + row_base + static_cast<int64_t>(c) * W_out + x_off,
                                rgb_p8[cur] + c * kStripPx, 0, 1, px_blocks, 0, 0);
            }
            set_flag(PIPE_MTE3, PIPE_V, cev);
            cur_any_x1 = next_any_x1;
        }
    }
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
#endif
}

}  // namespace vae
}  // namespace ascend_a3
}  // namespace minimax_h3

// ==================== Host C Launch Wrappers (Locked to 20-AIC / 40-AIV!) ====================
extern "C" {

static inline uint64_t get_ffts_addr_cached() {
    static uint64_t cached = 0;
    if (cached == 0) {
        uint32_t flen = 0;
        rtGetC2cCtrlAddr(&cached, &flen);
    }
    return cached;
}

static inline uint64_t get_l2_bypass_offset_cached() {
    static uint64_t cached = 0;
    static bool inited = false;
    if (!inited) {
        inited = true;
        int32_t dev_id = 0;
        if (aclrtGetDevice(&dev_id) == ACL_SUCCESS) {
            uint64_t off = 0;
            if (rtGetL2CacheOffset(static_cast<uint32_t>(dev_id), &off) == 0) {
                cached = off;
            }
        }
    }
    return cached;
}

static inline GM_ADDR apply_l2_bypass(GM_ADDR p, uint64_t off) {
    if (p == nullptr || off == 0) return p;
    return reinterpret_cast<GM_ADDR>(reinterpret_cast<uintptr_t>(p) + off);
}

void minimax_h3_a3_vae_embed_rms(
    GM_ADDR z_hwc32, GM_ADDR tile_yx, GM_ADDR w_emb, GM_ADDR b_emb, GM_ADDR reg, GM_ADDR norm1_w,
    GM_ADDR out_x, GM_ADDR out_xnorm,
    int32_t B_tiles, int32_t H_lat, int32_t W_lat, void* stream
) {
    minimax_h3::ascend_a3::vae::vae_embed_rms_kernel<<<40, nullptr, stream>>>(
        z_hwc32, tile_yx, w_emb, b_emb, reg, norm1_w, out_x, out_xnorm, B_tiles, H_lat, W_lat);
}

void minimax_h3_a3_vae_qkv_norm_rope(
    GM_ADDR x_norm, GM_ADDR w_qkv, GM_ADDR b_qkv, GM_ADDR cos_sin,
    GM_ADDR q_out, GM_ADDR k_out, GM_ADDR v_out, GM_ADDR ws,
    int32_t B_tiles, void* stream
) {
    minimax_h3::ascend_a3::vae::vae_qkv_norm_rope_kernel<<<20, nullptr, stream>>>(
        x_norm, w_qkv, b_qkv, cos_sin, q_out, k_out, v_out, ws, B_tiles, get_ffts_addr_cached());
}

void minimax_h3_a3_vae_attn(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR attn_out, GM_ADDR ws,
    int32_t B_tiles, void* stream
) {
    minimax_h3::ascend_a3::vae::vae_attn_kernel<<<20, nullptr, stream>>>(
        q, k, v, attn_out, ws, B_tiles, get_ffts_addr_cached());
}

void minimax_h3_a3_vae_fc1_swiglu(
    GM_ADDR x_norm2, GM_ADDR w_fc1, GM_ADDR b_fc1, GM_ADDR ff_act, GM_ADDR ws,
    int32_t M, void* stream
) {
    minimax_h3::ascend_a3::vae::vae_fc1_swiglu_kernel<<<20, nullptr, stream>>>(
        x_norm2, w_fc1, b_fc1, ff_act, ws, M, get_ffts_addr_cached());
}

void minimax_h3_a3_vae_out_add_norm(
    GM_ADDR a_in, GM_ADDR w_panel, GM_ADDR bias, GM_ADDR scale,
    GM_ADDR x_res, GM_ADDR norm_w, GM_ADDR norm_b, GM_ADDR x_norm_out, GM_ADDR ws,
    int32_t M, int32_t K, int32_t norm_mode, void* stream
) {
    minimax_h3::ascend_a3::vae::vae_out_add_norm_kernel<<<20, nullptr, stream>>>(
        a_in, w_panel, bias, scale, x_res, norm_w, norm_b, x_norm_out, ws, M, K, norm_mode, get_ffts_addr_cached());
}

void minimax_h3_a3_vae_super_out_ffn(
    GM_ADDR ao, GM_ADDR w_out, GM_ADDR b_out, GM_ADDR norm2_w,
    GM_ADDR w_fc1, GM_ADDR b_fc1, GM_ADDR w_fc2, GM_ADDR b_fc2,
    GM_ADDR next_norm_w, GM_ADDR next_norm_b,
    GM_ADDR x_res, GM_ADDR x_norm_out, GM_ADDR scratch,
    int32_t M, int32_t norm_mode, void* stream
) {
    minimax_h3::ascend_a3::vae::vae_super_out_ffn_kernel<<<20, nullptr, stream>>>(
        ao, w_out, b_out, norm2_w, w_fc1, b_fc1, w_fc2, b_fc2,
        next_norm_w, next_norm_b, x_res, x_norm_out, scratch, M, norm_mode, get_ffts_addr_cached());
}

void minimax_h3_a3_vae_proj_out(
    GM_ADDR h_final, GM_ADDR w_proj, GM_ADDR b_proj, GM_ADDR tiles_out, GM_ADDR ws,
    int32_t M_out, void* stream
) {
    minimax_h3::ascend_a3::vae::vae_proj_out_kernel<<<20, nullptr, stream>>>(
        h_final, w_proj, b_proj, tiles_out, ws, M_out, get_ffts_addr_cached());
}

void minimax_h3_a3_vae_stitch4k_uint8(
    GM_ADDR all_tiles, GM_ADDR y_map, GM_ADDR y_w, GM_ADDR xb_map, GM_ADDR x_w, GM_ADDR rgb_out,
    int32_t H_out, int32_t W_out, int32_t nx_tiles, void* stream
) {
    minimax_h3::ascend_a3::vae::vae_stitch4k_uint8_kernel<<<40, nullptr, stream>>>(
        all_tiles, y_map, y_w, xb_map, x_w, rgb_out, H_out, W_out, nx_tiles);
}

// Single-call C++ 24-layer continuous launcher (ZERO Python loop dispatch overhead!)
struct MinimaxH3A3VaeLayerPtrs {
    GM_ADDR w_qkv;
    GM_ADDR b_qkv;
    GM_ADDR w_out;
    GM_ADDR b_out;
    GM_ADDR scale1;
    GM_ADDR norm2_w;
    GM_ADDR w_fc1;
    GM_ADDR b_fc1;
    GM_ADDR w_fc2;
    GM_ADDR b_fc2;
    GM_ADDR scale2;
    GM_ADDR next_norm_w;
    GM_ADDR next_norm_b;
};

void minimax_h3_a3_vae_decode_24layers(
    GM_ADDR z_chw24, GM_ADDR z_hwc32, GM_ADDR tile_yx,
    GM_ADDR w_emb32, GM_ADDR b_emb, GM_ADDR reg, GM_ADDR layer0_norm1_w,
    GM_ADDR cos_sin,
    const MinimaxH3A3VaeLayerPtrs* layers, int32_t num_layers,
    GM_ADDR w_proj, GM_ADDR b_proj,
    GM_ADDR x_buf, GM_ADDR x_norm_buf,
    GM_ADDR q_buf, GM_ADDR k_buf, GM_ADDR v_buf, GM_ADDR ao_buf,
    GM_ADDR ff_buf, GM_ADDR h_final_buf, GM_ADDR ws_buf,
    GM_ADDR tiles_out,
    int32_t B_tiles, int32_t H_lat, int32_t W_lat,
    void* stream
) {
    uint64_t ffts = get_ffts_addr_cached();
    uint64_t l2_off = get_l2_bypass_offset_cached();
    static int32_t l2_mask = -1;
    if (l2_mask < 0) {
        const char* env = std::getenv("MINIMAX_H3_A3_VAE_L2_MASK");
        l2_mask = env ? std::atoi(env) : 37; // coherent L2 bypass on q/k/v (1) + x_res (4) + tiles_out (32)
    }
    GM_ADDR q_use   = (l2_mask & 1) ? apply_l2_bypass(q_buf, l2_off) : q_buf;
    GM_ADDR k_use   = (l2_mask & 1) ? apply_l2_bypass(k_buf, l2_off) : k_buf;
    GM_ADDR v_use   = (l2_mask & 1) ? apply_l2_bypass(v_buf, l2_off) : v_buf;
    GM_ADDR ao_use  = (l2_mask & 2) ? apply_l2_bypass(ao_buf, l2_off) : ao_buf;
    GM_ADDR x_use   = (l2_mask & 4) ? apply_l2_bypass(x_buf, l2_off) : x_buf;
    GM_ADDR xn_use  = (l2_mask & 8) ? apply_l2_bypass(x_norm_buf, l2_off) : x_norm_buf;
    GM_ADDR xn_wr   = (l2_mask & 16) ? apply_l2_bypass(x_norm_buf, l2_off) : xn_use;
    GM_ADDR hf_use  = (l2_mask & 8) ? apply_l2_bypass(h_final_buf, l2_off) : h_final_buf;
    GM_ADDR to_use  = (l2_mask & 32) ? apply_l2_bypass(tiles_out, l2_off) : tiles_out;

    int32_t M = B_tiles * 261;
    int32_t M_out = B_tiles * 256;

    if (z_chw24 != nullptr) {
        minimax_h3::ascend_a3::vae::vae_chw24_to_hwc32_kernel<<<40, nullptr, stream>>>(
            z_chw24, z_hwc32, H_lat * W_lat);
    }

    // Gather [H_lat, W_lat, 32] -> [B_tiles*261, 32] into unused ao_buf (3.7 MB << 118 MB!), then 20-AIC Cube embed+RMS!
    minimax_h3::ascend_a3::vae::vae_hwc32_to_tiles32_kernel<<<40, nullptr, stream>>>(
        z_hwc32, tile_yx, ao_buf, B_tiles, W_lat);
    minimax_h3::ascend_a3::vae::vae_embed_cube_rms_kernel<<<20, nullptr, stream>>>(
        ao_buf, w_emb32, b_emb, reg, layer0_norm1_w,
        x_use, xn_wr, ws_buf, B_tiles, ffts);

    for (int32_t li = 0; li < num_layers; ++li) {
        const MinimaxH3A3VaeLayerPtrs& lw = layers[li];
        minimax_h3::ascend_a3::vae::vae_qkv_norm_rope_kernel<<<20, nullptr, stream>>>(
            xn_use, lw.w_qkv, lw.b_qkv, cos_sin,
            q_use, k_use, v_use, ws_buf, B_tiles, ffts);
        minimax_h3::ascend_a3::vae::vae_attn_kernel<<<20, nullptr, stream>>>(
            q_use, k_use, v_use, ao_use, ws_buf, B_tiles, ffts);
        int32_t is_last = (li == num_layers - 1) ? 1 : 0;
        GM_ADDR out_n = is_last ? hf_use : xn_wr;
        minimax_h3::ascend_a3::vae::vae_super_out_ffn_kernel<<<20, nullptr, stream>>>(
            ao_use, lw.w_out, lw.b_out, lw.norm2_w,
            lw.w_fc1, lw.b_fc1, lw.w_fc2, lw.b_fc2,
            lw.next_norm_w, lw.next_norm_b,
            x_use, out_n, ff_buf, M, is_last, ffts);
    }

    minimax_h3::ascend_a3::vae::vae_proj_out_kernel<<<20, nullptr, stream>>>(
        hf_use, w_proj, b_proj, to_use, ws_buf, M_out, ffts);
}

#if !defined(__DAV_CUBE__) && !defined(__DAV_VEC__)
static void neon_planar_to_hwc_rows(
    const uint8_t* planar, uint8_t* hwc,
    int32_t y0, int32_t y1, int32_t W_out
) {
    for (int32_t y = y0; y < y1; ++y) {
        const uint8_t* r = planar + static_cast<int64_t>(y) * 3 * W_out;
        const uint8_t* g = r + W_out;
        const uint8_t* b = g + W_out;
        uint8_t* dst = hwc + static_cast<int64_t>(y) * W_out * 3;
        int32_t x = 0;
        for (; x + 16 <= W_out; x += 16) {
            uint8x16x3_t v;
            v.val[0] = vld1q_u8(r + x);
            v.val[1] = vld1q_u8(g + x);
            v.val[2] = vld1q_u8(b + x);
            vst3q_u8(dst + x * 3, v);
        }
        for (; x < W_out; ++x) {
            dst[x * 3 + 0] = r[x];
            dst[x * 3 + 1] = g[x];
            dst[x * 3 + 2] = b[x];
        }
    }
}

// Persistent zero-spawn C++17 worker pool for ARMv8.2 NEON planar->HWC interleave (zero pthread_create overhead!)
struct NeonInterleavePool {
    static constexpr int32_t kNumWorkers = 15; // + caller thread = 16 threads total
    std::mutex mu;
    std::condition_variable cv_go;
    std::condition_variable cv_done;
    std::vector<std::thread> threads;
    const uint8_t* src_p = nullptr;
    uint8_t* dst_hwc = nullptr;
    int32_t y_start = 0;
    int32_t y_end = 0;
    int32_t w_out = 0;
    uint64_t gen = 0;
    int32_t remaining = 0;
    bool stop = false;

    NeonInterleavePool() {
        threads.reserve(kNumWorkers);
        for (int32_t tid = 0; tid < kNumWorkers; ++tid) {
            threads.emplace_back([this, tid]() {
                uint64_t my_gen = 0;
                while (true) {
                    const uint8_t* lp;
                    uint8_t* ld;
                    int32_t ys, ye, lw;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_go.wait(lk, [&]() { return stop || gen != my_gen; });
                        if (stop) return;
                        my_gen = gen;
                        lp = src_p;
                        ld = dst_hwc;
                        ys = y_start;
                        ye = y_end;
                        lw = w_out;
                    }
                    int32_t total = ye - ys;
                    int32_t nthr = kNumWorkers + 1;
                    int32_t chunk = (total + nthr - 1) / nthr;
                    int32_t r0 = ys + (tid + 1) * chunk;
                    int32_t r1 = r0 + chunk;
                    if (r1 > ye) r1 = ye;
                    if (r0 < r1) {
                        neon_planar_to_hwc_rows(lp, ld, r0, r1, lw);
                    }
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        if (--remaining == 0) cv_done.notify_one();
                    }
                }
            });
        }
    }

    ~NeonInterleavePool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
            cv_go.notify_all();
        }
        for (auto& t : threads) {
            if (t.joinable()) t.join();
        }
    }

    void Run(const uint8_t* p, uint8_t* hwc, int32_t ys, int32_t ye, int32_t W_out) {
        int32_t total = ye - ys;
        if (total <= 64) {
            neon_planar_to_hwc_rows(p, hwc, ys, ye, W_out);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            src_p = p;
            dst_hwc = hwc;
            y_start = ys;
            y_end = ye;
            w_out = W_out;
            remaining = kNumWorkers;
            ++gen;
        }
        cv_go.notify_all();
        int32_t nthr = kNumWorkers + 1;
        int32_t chunk = (total + nthr - 1) / nthr;
        int32_t r1 = ys + chunk;
        if (r1 > ye) r1 = ye;
        neon_planar_to_hwc_rows(p, hwc, ys, r1, W_out);
        {
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait(lk, [&]() { return remaining == 0; });
        }
    }
};

static NeonInterleavePool& get_neon_pool() {
    static NeonInterleavePool pool;
    return pool;
}
#endif

#if !defined(__DAV_CUBE__) && !defined(__DAV_VEC__)
struct StitchD2HState {
    void* planar_host = nullptr;
    size_t planar_cap = 0;
    aclrtStream d2h_stream = nullptr;
    aclrtEvent comp_ev[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    aclrtEvent d2h_ev[8]  = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    int32_t band_y0[8] = {};
    int32_t band_y1[8] = {};
    int32_t n_queued = 0;
    int32_t W_out = 0;
    uint8_t* dst_hwc = nullptr;

    int32_t ensure(size_t nbytes) {
        if (nbytes > planar_cap) {
            if (planar_host != nullptr) {
                aclrtFreeHost(planar_host);
                planar_host = nullptr;
                planar_cap = 0;
            }
            aclError arc = aclrtMallocHost(&planar_host, nbytes);
            if (arc != ACL_SUCCESS) return static_cast<int32_t>(arc);
            planar_cap = nbytes;
        }
        if (d2h_stream == nullptr) {
            aclError src = aclrtCreateStream(&d2h_stream);
            if (src != ACL_SUCCESS) return static_cast<int32_t>(src);
            for (int i = 0; i < 8; ++i) {
                aclError erc = aclrtCreateEvent(&comp_ev[i]);
                if (erc != ACL_SUCCESS) return static_cast<int32_t>(erc);
                erc = aclrtCreateEvent(&d2h_ev[i]);
                if (erc != ACL_SUCCESS) return static_cast<int32_t>(erc);
            }
        }
        return 0;
    }
};
static StitchD2HState& get_stitch_state() {
    static StitchD2HState st;
    return st;
}
#endif

// Non-blocking top-half enqueue: queues [y_begin..y_end) stitch + D2H onto NPU WITHOUT stalling CPU,
// so CPU can overlap HCCL rq.wait() 100% with top-half stitch + PCIe D2H and queue bottom half back-to-back!
int32_t minimax_h3_a3_vae_stitch4k_d2h_begin(
    GM_ADDR all_tiles, GM_ADDR y_map, GM_ADDR y_w, GM_ADDR xb_map, GM_ADDR x_w,
    GM_ADDR rgb_dev, void* rgb_host_pinned,
    int32_t H_out, int32_t W_out, int32_t nx_tiles,
    int32_t y_begin, int32_t y_end, int32_t n_bands,
    void* stream
) {
#if !defined(__DAV_CUBE__) && !defined(__DAV_VEC__)
    auto& S = get_stitch_state();
    S.n_queued = 0;
    S.W_out = W_out;
    S.dst_hwc = static_cast<uint8_t*>(rgb_host_pinned);
    int32_t rc0 = S.ensure(static_cast<size_t>(H_out) * static_cast<size_t>(W_out) * 3u);
    if (rc0 != 0) return rc0;
    if (y_begin >= y_end) return 0;

    aclrtStream st = static_cast<aclrtStream>(stream);
    int32_t total_rows = y_end - y_begin;
    int32_t n_chunks = n_bands < 1 ? 1 : (n_bands > 4 ? 4 : n_bands);
    if (total_rows < 512) n_chunks = 1;
    int32_t rows_per = (total_rows + n_chunks - 1) / n_chunks;
    size_t row_bytes = static_cast<size_t>(W_out) * 3u;
    for (int32_t c = 0; c < n_chunks; ++c) {
        int32_t y0 = y_begin + c * rows_per;
        int32_t y1 = y0 + rows_per;
        if (y1 > y_end) y1 = y_end;
        if (y0 >= y1) continue;
        int32_t idx = S.n_queued++;
        S.band_y0[idx] = y0;
        S.band_y1[idx] = y1;
        minimax_h3::ascend_a3::vae::vae_stitch4k_planar_u8_kernel<<<40, nullptr, stream>>>(
            all_tiles, y_map, y_w, xb_map, x_w, rgb_dev, H_out, W_out, nx_tiles, y0, y1);
        aclError rc = aclrtRecordEvent(S.comp_ev[idx], st);
        if (rc != ACL_SUCCESS) return static_cast<int32_t>(rc);
        rc = aclrtStreamWaitEvent(S.d2h_stream, S.comp_ev[idx]);
        if (rc != ACL_SUCCESS) return static_cast<int32_t>(rc);
        size_t off = static_cast<size_t>(y0) * row_bytes;
        size_t len = static_cast<size_t>(y1 - y0) * row_bytes;
        rc = aclrtMemcpyAsync(
            static_cast<uint8_t*>(S.planar_host) + off, len,
            rgb_dev + off, len,
            ACL_MEMCPY_DEVICE_TO_HOST, S.d2h_stream);
        if (rc != ACL_SUCCESS) return static_cast<int32_t>(rc);
        rc = aclrtRecordEvent(S.d2h_ev[idx], S.d2h_stream);
        if (rc != ACL_SUCCESS) return static_cast<int32_t>(rc);
    }
    return 0;
#else
    (void)all_tiles; (void)y_map; (void)y_w; (void)xb_map; (void)x_w;
    (void)rgb_dev; (void)rgb_host_pinned; (void)H_out; (void)W_out; (void)nx_tiles;
    (void)y_begin; (void)y_end; (void)n_bands; (void)stream;
    return 0;
#endif
}

// Appends bottom-half [y_begin..y_end) stitch + D2H back-to-back onto NPU, then drains ALL queued bands with NEON!
int32_t minimax_h3_a3_vae_stitch4k_d2h_finish(
    GM_ADDR all_tiles, GM_ADDR y_map, GM_ADDR y_w, GM_ADDR xb_map, GM_ADDR x_w,
    GM_ADDR rgb_dev, void* rgb_host_pinned,
    int32_t H_out, int32_t W_out, int32_t nx_tiles,
    int32_t y_begin, int32_t y_end, int32_t n_bands,
    void* stream
) {
#if !defined(__DAV_CUBE__) && !defined(__DAV_VEC__)
    auto& S = get_stitch_state();
    aclrtStream st = static_cast<aclrtStream>(stream);
    if (y_begin < y_end) {
        int32_t total_rows = y_end - y_begin;
        int32_t n_chunks = n_bands < 1 ? 1 : (n_bands > 4 ? 4 : n_bands);
        if (total_rows < 512) n_chunks = 1;
        int32_t rows_per = (total_rows + n_chunks - 1) / n_chunks;
        size_t row_bytes = static_cast<size_t>(W_out) * 3u;
        for (int32_t c = 0; c < n_chunks && S.n_queued < 8; ++c) {
            int32_t y0 = y_begin + c * rows_per;
            int32_t y1 = y0 + rows_per;
            if (y1 > y_end) y1 = y_end;
            if (y0 >= y1) continue;
            int32_t idx = S.n_queued++;
            S.band_y0[idx] = y0;
            S.band_y1[idx] = y1;
            minimax_h3::ascend_a3::vae::vae_stitch4k_planar_u8_kernel<<<40, nullptr, stream>>>(
                all_tiles, y_map, y_w, xb_map, x_w, rgb_dev, H_out, W_out, nx_tiles, y0, y1);
            aclError rc = aclrtRecordEvent(S.comp_ev[idx], st);
            if (rc != ACL_SUCCESS) return static_cast<int32_t>(rc);
            rc = aclrtStreamWaitEvent(S.d2h_stream, S.comp_ev[idx]);
            if (rc != ACL_SUCCESS) return static_cast<int32_t>(rc);
            size_t off = static_cast<size_t>(y0) * row_bytes;
            size_t len = static_cast<size_t>(y1 - y0) * row_bytes;
            rc = aclrtMemcpyAsync(
                static_cast<uint8_t*>(S.planar_host) + off, len,
                rgb_dev + off, len,
                ACL_MEMCPY_DEVICE_TO_HOST, S.d2h_stream);
            if (rc != ACL_SUCCESS) return static_cast<int32_t>(rc);
            rc = aclrtRecordEvent(S.d2h_ev[idx], S.d2h_stream);
            if (rc != ACL_SUCCESS) return static_cast<int32_t>(rc);
        }
    }
    const uint8_t* src_p = static_cast<const uint8_t*>(S.planar_host);
    uint8_t* dst_hwc = static_cast<uint8_t*>(rgb_host_pinned);
    auto& pool = get_neon_pool();
    for (int32_t idx = 0; idx < S.n_queued; ++idx) {
        aclError rc = aclrtSynchronizeEvent(S.d2h_ev[idx]);
        if (rc != ACL_SUCCESS) return static_cast<int32_t>(rc);
        pool.Run(src_p, dst_hwc, S.band_y0[idx], S.band_y1[idx], W_out);
    }
    S.n_queued = 0;
    return 0;
#else
    (void)all_tiles; (void)y_map; (void)y_w; (void)xb_map; (void)x_w;
    (void)rgb_dev; (void)rgb_host_pinned; (void)H_out; (void)W_out; (void)nx_tiles;
    (void)y_begin; (void)y_end; (void)n_bands; (void)stream;
    return 0;
#endif
}

int32_t minimax_h3_a3_vae_stitch4k_d2h_range(
    GM_ADDR all_tiles, GM_ADDR y_map, GM_ADDR y_w, GM_ADDR xb_map, GM_ADDR x_w,
    GM_ADDR rgb_dev, void* rgb_host_pinned,
    int32_t H_out, int32_t W_out, int32_t nx_tiles,
    int32_t y_begin, int32_t y_end, int32_t n_bands,
    int32_t do_d2h, void* stream
) {
#if !defined(__DAV_CUBE__) && !defined(__DAV_VEC__)
    if (y_begin >= y_end) return 0;
    if (do_d2h && rgb_host_pinned != nullptr && (W_out % 32) == 0) {
        int32_t rc = minimax_h3_a3_vae_stitch4k_d2h_begin(
            all_tiles, y_map, y_w, xb_map, x_w, rgb_dev, rgb_host_pinned,
            H_out, W_out, nx_tiles, y_begin, y_end, n_bands, stream);
        if (rc != 0) return rc;
        return minimax_h3_a3_vae_stitch4k_d2h_finish(
            all_tiles, y_map, y_w, xb_map, x_w, rgb_dev, rgb_host_pinned,
            H_out, W_out, nx_tiles, y_end, y_end, 0, stream);
    }
#endif
    minimax_h3::ascend_a3::vae::vae_stitch4k_uint8_kernel<<<40, nullptr, stream>>>(
        all_tiles, y_map, y_w, xb_map, x_w, rgb_dev, H_out, W_out, nx_tiles);
    if (do_d2h && rgb_host_pinned != nullptr) {
        size_t nbytes = static_cast<size_t>(H_out) * static_cast<size_t>(W_out) * 3u;
        aclError rc = aclrtMemcpyAsync(rgb_host_pinned, nbytes, rgb_dev, nbytes,
                                       ACL_MEMCPY_DEVICE_TO_HOST, static_cast<aclrtStream>(stream));
        if (rc != ACL_SUCCESS) return static_cast<int32_t>(rc);
    }
    return static_cast<int32_t>(aclrtSynchronizeStream(static_cast<aclrtStream>(stream)));
}

int32_t minimax_h3_a3_vae_stitch4k_d2h(
    GM_ADDR all_tiles, GM_ADDR y_map, GM_ADDR y_w, GM_ADDR xb_map, GM_ADDR x_w,
    GM_ADDR rgb_dev, void* rgb_host_pinned,
    int32_t H_out, int32_t W_out, int32_t nx_tiles,
    int32_t do_d2h, void* stream
) {
    return minimax_h3_a3_vae_stitch4k_d2h_range(
        all_tiles, y_map, y_w, xb_map, x_w, rgb_dev, rgb_host_pinned,
        H_out, W_out, nx_tiles, 0, H_out, (H_out >= 1024) ? 4 : 1, do_d2h, stream);
}

int32_t minimax_h3_a3_vae_sync_stream(void* stream) {
    return static_cast<int32_t>(aclrtSynchronizeStream(static_cast<aclrtStream>(stream)));
}

} // extern "C"

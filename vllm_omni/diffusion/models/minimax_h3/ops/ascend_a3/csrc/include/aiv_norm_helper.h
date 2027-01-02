// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

#ifndef VLLM_OMNI_MINIMAX_H3_A3_AIV_NORM_HELPER_H_
#define VLLM_OMNI_MINIMAX_H3_A3_AIV_NORM_HELPER_H_

#include <cstdint>
#include <cce_aicore_intrinsics.h>
#include "arch_traits.h"

namespace minimax_h3 {
namespace ascend_a3 {
namespace cce {

#ifdef __DAV_VEC__

// Reusable AIV vector primitives for dav-2201:
//   - Full-throughput FP16 <-> FP32 & FP32 -> BF16 (round-to-nearest-even) casts
//   - Tree-reduced RMSNorm (for both head_dim=128 and hidden_dim=5376)
//   - 3D RoPE (rot_dim=96 out of head_dim=128) in rotate-half or interleaved layout
//   - FP32 SwiGLU (silu(gate) * up)
struct AivNormHelper {
    // Set full 64-lane FP32 / 128-lane FP16 vector mask in normal mode.
    __aicore__ static inline void SetFullMaskF32() {
        set_mask_norm();
        set_vector_mask(static_cast<uint64_t>(0x0ull), static_cast<uint64_t>(0xffffffffffffffffull));
    }

    __aicore__ static inline void SetFullMaskB16() {
        set_mask_norm();
        set_vector_mask(static_cast<uint64_t>(0xffffffffffffffffull),
                        static_cast<uint64_t>(0xffffffffffffffffull));
    }

    // Zero-fill `num_b16` (multiple of 128) 16-bit elements in UB.
    __aicore__ static inline void ZeroB16(__ubuf__ uint16_t* dst, int32_t num_b16) {
        SetFullMaskB16();
        int32_t total_rep = num_b16 / 128;
        int32_t done = 0;
        while (done < total_rep) {
            int32_t r = total_rep - done;
            if (r > 255) r = 255;
            vector_dup(dst + done * 128, static_cast<uint16_t>(0u),
                       static_cast<uint8_t>(r), 1, 1, 8, 0);
            done += r;
        }
    }

    __aicore__ static inline void SetMaskLanes(uint32_t lanes) {
        set_mask_norm();
        if (lanes >= 64u) {
            set_vector_mask(static_cast<uint64_t>(0x0ull), static_cast<uint64_t>(0xffffffffffffffffull));
        } else {
            uint64_t lo = (1ull << lanes) - 1ull;
            set_vector_mask(static_cast<uint64_t>(0x0ull), lo);
        }
    }

    // Cast `count` (multiple of 64) FP16 elements to FP32.
    __aicore__ static inline void CastF16ToF32(__ubuf__ float* dst, __ubuf__ half* src, int32_t count) {
        SetFullMaskF32();
        int32_t total_rep = count / 64;
        int32_t done = 0;
        while (done < total_rep) {
            int32_t r = total_rep - done;
            if (r > 255) r = 255;
            vconv_f162f32(dst + done * 64, src + done * 64,
                          static_cast<uint8_t>(r), 1, 1, 8, 4);
            done += r;
        }
    }

    // Cast `count` (multiple of 64) FP32 elements to FP16.
    __aicore__ static inline void CastF32ToF16(__ubuf__ half* dst, __ubuf__ float* src, int32_t count) {
        SetFullMaskF32();
        int32_t total_rep = count / 64;
        int32_t done = 0;
        while (done < total_rep) {
            int32_t r = total_rep - done;
            if (r > 255) r = 255;
            vconv_f322f16(dst + done * 64, src + done * 64,
                          static_cast<uint8_t>(r), 1, 1, 4, 8);
            done += r;
        }
    }

    // Cast `count` (multiple of 64) FP32 elements to BF16 (round-to-nearest-even).
    __aicore__ static inline void CastF32ToBF16(__ubuf__ bfloat16_t* dst, __ubuf__ float* src, int32_t count) {
        SetFullMaskF32();
        int32_t total_rep = count / 64;
        int32_t done = 0;
        while (done < total_rep) {
            int32_t r = total_rep - done;
            if (r > 255) r = 255;
            vconv_f322bf16r(dst + done * 64, src + done * 64,
                            static_cast<uint8_t>(r), 1, 1, 4, 8);
            done += r;
        }
    }

    // Cast `count` (multiple of 64) BF16 elements to FP32.
    __aicore__ static inline void CastBF16ToF32(__ubuf__ float* dst, __ubuf__ bfloat16_t* src, int32_t count) {
        SetFullMaskF32();
        int32_t total_rep = count / 64;
        int32_t done = 0;
        while (done < total_rep) {
            int32_t r = total_rep - done;
            if (r > 255) r = 255;
            vconv_bf162f32(dst + done * 64, src + done * 64,
                           static_cast<uint8_t>(r), 1, 1, 8, 4);
            done += r;
        }
    }

    // Vector binary ops for `count` (multiple of 64) contiguous FP32 elements.
    __aicore__ static inline void VecMulF32(__ubuf__ float* dst, __ubuf__ float* a, __ubuf__ float* b, int32_t count) {
        SetFullMaskF32();
        int32_t total_rep = count / 64;
        int32_t done = 0;
        while (done < total_rep) {
            int32_t r = total_rep - done;
            if (r > 255) r = 255;
            vmul(dst + done * 64, a + done * 64, b + done * 64,
                 static_cast<uint8_t>(r), 1, 1, 1, 8, 8, 8);
            done += r;
        }
    }

    __aicore__ static inline void VecAddF32(__ubuf__ float* dst, __ubuf__ float* a, __ubuf__ float* b, int32_t count) {
        SetFullMaskF32();
        int32_t total_rep = count / 64;
        int32_t done = 0;
        while (done < total_rep) {
            int32_t r = total_rep - done;
            if (r > 255) r = 255;
            vadd(dst + done * 64, a + done * 64, b + done * 64,
                 static_cast<uint8_t>(r), 1, 1, 1, 8, 8, 8);
            done += r;
        }
    }

    __aicore__ static inline void VecSubF32(__ubuf__ float* dst, __ubuf__ float* a, __ubuf__ float* b, int32_t count) {
        SetFullMaskF32();
        int32_t total_rep = count / 64;
        int32_t done = 0;
        while (done < total_rep) {
            int32_t r = total_rep - done;
            if (r > 255) r = 255;
            vsub(dst + done * 64, a + done * 64, b + done * 64,
                 static_cast<uint8_t>(r), 1, 1, 1, 8, 8, 8);
            done += r;
        }
    }

    __aicore__ static inline void VecMulsF32(__ubuf__ float* dst, __ubuf__ float* a, float s, int32_t count) {
        SetFullMaskF32();
        int32_t total_rep = count / 64;
        int32_t done = 0;
        while (done < total_rep) {
            int32_t r = total_rep - done;
            if (r > 255) r = 255;
            vmuls(dst + done * 64, a + done * 64, s,
                  static_cast<uint8_t>(r), 1, 1, 8, 8);
            done += r;
        }
    }

    __aicore__ static inline void VecAddsF32(__ubuf__ float* dst, __ubuf__ float* a, float s, int32_t count) {
        SetFullMaskF32();
        int32_t total_rep = count / 64;
        int32_t done = 0;
        while (done < total_rep) {
            int32_t r = total_rep - done;
            if (r > 255) r = 255;
            vadds(dst + done * 64, a + done * 64, s,
                  static_cast<uint8_t>(r), 1, 1, 8, 8);
            done += r;
        }
    }

    // Sum-reduce `count` (multiple of 64) FP32 elements in `buf` (in-place scratch)
    // and return the scalar sum in `out_sum[0]` (must be 32B aligned).
    __aicore__ static inline float ReduceSumF32(__ubuf__ float* buf, __ubuf__ float* scalar_tmp, int32_t count) {
        SetFullMaskF32();
        int32_t chunks = count / 64;
        while (chunks > 1) {
            int32_t half_c = chunks / 2;
            int32_t odd = chunks & 1;
            int32_t done = 0;
            while (done < half_c) {
                int32_t r = half_c - done;
                if (r > 255) r = 255;
                vadd(buf + done * 64, buf + done * 64, buf + (half_c + odd + done) * 64,
                     static_cast<uint8_t>(r), 1, 1, 1, 8, 8, 8);
                done += r;
            }
            pipe_barrier(PIPE_V);
            chunks = half_c + odd;
        }
        // Now 64 floats remain in buf[0..63]. Reduce to 1 float via vcadd.
        vcadd(scalar_tmp, buf, static_cast<uint8_t>(1), 1, 1, 8, 0);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        return scalar_tmp[0];
    }

    // Compute exact FP32 inverse RMS = rsqrt(sum_sq * inv_dim + eps) via vrsqrt + 1 Newton-Raphson step.
    __aicore__ static inline float ComputeInvRmsScalar(float sum_sq, float inv_dim, float eps, __ubuf__ float* scalar_tmp) {
        float mean_sq = sum_sq * inv_dim + eps;
        scalar_tmp[0] = mean_sq;
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        SetMaskLanes(8u);
        vrsqrt(scalar_tmp, scalar_tmp, static_cast<uint8_t>(1), 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        float y = scalar_tmp[0];
        y = y * (1.5f - 0.5f * mean_sq * y * y);
        return y;
    }

    // Batched per-head RMSNorm for `num_rows` contiguous 128-dim FP32 heads in `x` (in-place).
    // `sq_tmp`: scratch of size `num_rows * 128` floats.
    // `reduce_tmp`: scratch of size `>= 128` floats (32B aligned; holds [0..63]=inv_rms, [64..127]=mean_sq).
    // `w_head`: 128-dim FP32 RMSNorm weight.
    __aicore__ static inline void HeadRmsNorm128Inplace(
        __ubuf__ float* x,
        __ubuf__ float* sq_tmp,
        __ubuf__ float* reduce_tmp,
        __ubuf__ float* w_head,
        int32_t num_rows,
        float eps,
        float out_scale = 1.0f) {
        SetFullMaskF32();
        int32_t total_elems = num_rows * 128;
        // 1. sq_tmp = x * x
        VecMulF32(sq_tmp, x, x, total_elems);
        pipe_barrier(PIPE_V);

        // 2. Fold 128 -> 64 per row in-place with non-overlapping stride 16:
        //    sq_tmp[r, 0..63] += sq_tmp[r, 64..127]
        vadd(sq_tmp, sq_tmp, sq_tmp + 64,
             static_cast<uint8_t>(num_rows), 1, 1, 1, 16, 16, 16);
        pipe_barrier(PIPE_V);

        // 3. vcadd across all `num_rows` rows in ONE instruction (srcRepStride = 16)!
        // Result: reduce_tmp[0 .. num_rows - 1] holds sum_sq for each head row.
        vcadd(reduce_tmp, sq_tmp, static_cast<uint8_t>(num_rows), 1, 1, 16, 0);
        pipe_barrier(PIPE_V);

        // 4. mean_sq = reduce_tmp * (1/128) + eps; save mean_sq in reduce_tmp + 64 for NR step!
        int32_t r_pad = ((num_rows + 63) / 64) * 64;
        __ubuf__ float* mean_sq_buf = reduce_tmp + 64;
        VecMulsF32(mean_sq_buf, reduce_tmp, 1.0f / 128.0f, r_pad);
        pipe_barrier(PIPE_V);
        VecAddsF32(mean_sq_buf, mean_sq_buf, eps, r_pad);
        pipe_barrier(PIPE_V);
        SetFullMaskF32();
        vrsqrt(reduce_tmp, mean_sq_buf, static_cast<uint8_t>(r_pad / 64), 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

        // 5. Refine inv_rms with 1 Newton-Raphson step (optionally folding out_scale at zero cost)
        //    and scale each 128-dim row.
        SetFullMaskF32();
        for (int32_t r = 0; r < num_rows; ++r) {
            float y = reduce_tmp[r];
            float msq = mean_sq_buf[r];
            float inv_rms = y * (1.5f - 0.5f * msq * y * y) * out_scale;
            __ubuf__ float* row = x + r * 128;
            vmuls(row, row, inv_rms, static_cast<uint8_t>(2), 1, 1, 8, 8);
        }
        pipe_barrier(PIPE_V);

        // Apply weight w_head[0..127] across all rows in two vector instructions (lo 64 + hi 64)!
        vmul(x, x, w_head,
             static_cast<uint8_t>(num_rows), 1, 1, 1, 16, 16, 0);
        vmul(x + 64, x + 64, w_head + 64,
             static_cast<uint8_t>(num_rows), 1, 1, 1, 16, 16, 0);
        pipe_barrier(PIPE_V);
    }

    // Batched 3D RoPE (rot_dim = 96, pass_dim = 32) on `num_rows` contiguous 128-dim FP32 rows.
    // Mode 0 (rotate-half / NeoX): pairs (i, i + 48) for i in [0..47].
    //   cos_buf, sin_buf: [num_rows, 48] FP32 (contiguous 48 floats = 6 blocks per row).
    //   tmp0, tmp1: scratch each [num_rows * 64] floats.
    __aicore__ static inline void ApplyRope96RotateHalf(
        __ubuf__ float* x,
        __ubuf__ float* cos_buf,
        __ubuf__ float* sin_buf,
        __ubuf__ float* tmp0,
        __ubuf__ float* tmp1,
        int32_t num_rows) {
        // Mask = 48 lanes (exact 6 blocks of 8 FP32 elements!).
        SetMaskLanes(48u);
        // x0 = x[r, 0..47], x1 = x[r, 48..95]; row stride = 128 floats = 16 blocks.
        // cos/sin row stride = 48 floats = 6 blocks (or 64 floats = 8 blocks if padded).
        // We pack cos_buf and sin_buf with 48 floats (6 blocks) stride per row.
        // tmp0 = x0 * cos, tmp1 = x1 * sin -> y0 = tmp0 - tmp1
        vmul(tmp0, x, cos_buf, static_cast<uint8_t>(num_rows), 1, 1, 1, 8, 16, 6);
        vmul(tmp1, x + 48, sin_buf, static_cast<uint8_t>(num_rows), 1, 1, 1, 8, 16, 6);
        pipe_barrier(PIPE_V);
        // Save x0*sin and x1*cos before overwriting x0/x1!
        // Use tmp0/tmp1 carefully: first compute y0 in tmp0, then compute y1 in tmp1!
        vsub(tmp0, tmp0, tmp1, static_cast<uint8_t>(num_rows), 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        // Compute y1 = x1 * cos + x0 * sin
        // Reuse tmp1 for x1 * cos, and overwrite x[0..47] after reading x0 * sin!
        vmul(tmp1, x + 48, cos_buf, static_cast<uint8_t>(num_rows), 1, 1, 1, 8, 16, 6);
        vmul(x + 48, x, sin_buf, static_cast<uint8_t>(num_rows), 1, 1, 1, 16, 16, 6);
        pipe_barrier(PIPE_V);
        vadd(x + 48, tmp1, x + 48, static_cast<uint8_t>(num_rows), 1, 1, 1, 16, 8, 16);
        // Copy y0 from tmp0 -> x[0..47] via vadds(..., 0.0f) (or direct vadd/vmuls).
        vadds(x, tmp0, 0.0f, static_cast<uint8_t>(num_rows), 1, 1, 16, 8);
        pipe_barrier(PIPE_V);
    }

    // Mode 1 (interleaved complex pairs (2i, 2i+1) for i in [0..47]):
    //   cos_full: [num_rows, 96] FP32 = [c0, c0, c1, c1, ..., c47, c47] (stride 96 = 12 blocks)
    //   sin_signed: [num_rows, 96] FP32 = [-s0, +s0, -s1, +s1, ..., -s47, +s47] (stride 96 = 12 blocks)
    //   swap_idx_u32: [96] uint32 byte offsets [4, 0, 12, 8, 20, 16, ...]
    //   tmp0, tmp1: scratch each [num_rows * 128] floats.
    __aicore__ static inline void ApplyRope96Interleaved(
        __ubuf__ float* x,
        __ubuf__ float* cos_full,
        __ubuf__ float* sin_signed,
        __ubuf__ uint32_t* swap_idx_u32,
        __ubuf__ float* tmp0,
        __ubuf__ float* tmp1,
        int32_t num_rows) {
        // For each row, gather swapped pairs [x1, x0, x3, x2, ...] into tmp0[r, 0..95].
        // Split 96 floats into lo 64 (full mask) + hi 32 (mask 32).
        for (int32_t r = 0; r < num_rows; ++r) {
            uint32_t base_addr = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(x + r * 128));
            SetFullMaskF32();
            vgather(reinterpret_cast<__ubuf__ uint32_t*>(tmp0 + r * 128),
                    swap_idx_u32, base_addr, static_cast<uint16_t>(8), static_cast<uint8_t>(1));
            SetMaskLanes(32u);
            vgather(reinterpret_cast<__ubuf__ uint32_t*>(tmp0 + r * 128 + 64),
                    swap_idx_u32 + 64, base_addr, static_cast<uint16_t>(8), static_cast<uint8_t>(1));
        }
        pipe_barrier(PIPE_V);

        // First 64 dims of [0..95] across all rows:
        SetFullMaskF32();
        vmul(tmp1, x, cos_full, static_cast<uint8_t>(num_rows), 1, 1, 1, 16, 16, 12);
        vmul(tmp0, tmp0, sin_signed, static_cast<uint8_t>(num_rows), 1, 1, 1, 16, 16, 12);
        pipe_barrier(PIPE_V);
        vadd(x, tmp1, tmp0, static_cast<uint8_t>(num_rows), 1, 1, 1, 16, 16, 16);

        // Next 32 dims ([64..95]) across all rows:
        SetMaskLanes(32u);
        vmul(tmp1 + 64, x + 64, cos_full + 64, static_cast<uint8_t>(num_rows), 1, 1, 1, 16, 16, 12);
        vmul(tmp0 + 64, tmp0 + 64, sin_signed + 64, static_cast<uint8_t>(num_rows), 1, 1, 1, 16, 16, 12);
        pipe_barrier(PIPE_V);
        vadd(x + 64, tmp1 + 64, tmp0 + 64, static_cast<uint8_t>(num_rows), 1, 1, 1, 16, 16, 16);
        pipe_barrier(PIPE_V);
    }

    // FP32 SwiGLU: out = (gate / (1 + exp(-gate))) * up
    // `count` must be a multiple of 64. `tmp` has size `count` floats.
    __aicore__ static inline void SwiGluF32(
        __ubuf__ float* out,
        __ubuf__ float* gate,
        __ubuf__ float* up,
        __ubuf__ float* tmp,
        int32_t count) {
        SetFullMaskF32();
        int32_t total_rep = count / 64;
        int32_t done = 0;
        while (done < total_rep) {
            int32_t r = total_rep - done;
            if (r > 255) r = 255;
            int32_t off = done * 64;
            // tmp = min(-gate, 88.0f) -> guarantees vexp never overflows to Inf/NaN on extreme L49 inputs
            vmuls(tmp + off, gate + off, -1.0f, static_cast<uint8_t>(r), 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vmins(tmp + off, tmp + off, 88.0f, static_cast<uint8_t>(r), 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            // tmp = exp(min(-gate, 88.0f))
            vexp(tmp + off, tmp + off, static_cast<uint8_t>(r), 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            // tmp = 1 + exp(-gate)
            vadds(tmp + off, tmp + off, 1.0f, static_cast<uint8_t>(r), 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            // out = gate / (1 + exp(-gate))  (exact FP32 vdiv!)
            vdiv(out + off, gate + off, tmp + off,
                 static_cast<uint8_t>(r), 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            // out = silu(gate) * up
            vmul(out + off, out + off, up + off,
                 static_cast<uint8_t>(r), 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            done += r;
        }
    }
};

#endif  // __DAV_VEC__

}  // namespace cce
}  // namespace ascend_a3
}  // namespace minimax_h3

#endif  // VLLM_OMNI_MINIMAX_H3_A3_AIV_NORM_HELPER_H_

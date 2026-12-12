// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
#include <ATen/core/Tensor.h>
#include <ATen/ops/empty_like.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/csrc/utils/pybind.h>

namespace {
constexpr int D_HEAD = 128;
constexpr int kTileBytes = 64 * D_HEAD * sizeof(__nv_bfloat16);
constexpr int kPartialOutputBytes = 2 * kTileBytes;
constexpr float kLog2EScaled = 0x1.0527dcp-3f;

struct Params {
  const bool* mask;
  const int* sizes;
  __nv_bfloat16* out;
  int heads;
  int q_blocks;
  int kv_blocks;
  int tile;
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ uint32_t cluster_ctarank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.aligned;\n\tbarrier.cluster.wait.aligned;\n" ::: "memory");
}

__device__ __forceinline__ uint32_t map_cluster_smem(uint32_t local_smem_u32, uint32_t peer_rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(local_smem_u32), "r"(peer_rank));
  return r;
}

__device__ __forceinline__ float2 ld_cluster_v2_f32(uint32_t peer_addr) {
  float2 v;
  asm volatile("ld.shared::cluster.v2.f32 {%0, %1}, [%2];" : "=f"(v.x), "=f"(v.y) : "r"(peer_addr));
  return v;
}

__device__ __forceinline__ float4 ld_cluster_v4_f32(uint32_t peer_addr) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "r"(peer_addr));
  return v;
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_arrive_expect_tx_u32(uint32_t bar_u32, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar_u32), "r"(bytes)
               : "memory");
}

__device__ __forceinline__ void mbar_wait_u32(uint32_t bar_u32, uint32_t parity) {
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "L_mbar_wait_%=:\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t"
      "@!p bra.uni L_mbar_wait_%=;\n\t}\n" ::"r"(bar_u32),
      "r"(parity)
      : "memory");
}

__device__ __forceinline__ void tma_load_2d_u32(uint32_t dst_u32, const CUtensorMap* tm, uint32_t bar_u32,
                                                int c0, int c1) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], "
      "[%2];" ::"r"(dst_u32),
      "l"((uint64_t)tm), "r"(bar_u32), "r"(c0), "r"(c1)
      : "memory");
}

__device__ __forceinline__ void load_tile(uint32_t dst, const CUtensorMap* map, uint32_t bar, int col,
                                          int row) {
  mbar_arrive_expect_tx_u32(bar, kTileBytes);
  tma_load_2d_u32(dst, map, bar, col, row);
  tma_load_2d_u32(dst + kTileBytes / 2, map, bar, col + 64, row);
}

__device__ __forceinline__ uint32_t sw128_64x128_addr(uint32_t base_u32, int row, int col) {
  const int kb = col >> 6;
  const int kk = col & 63;
  const int sw_kk = kk ^ ((row & 7) << 3);
  return base_u32 + (uint32_t)((kb << 13) + (row << 7) + (sw_kk << 1));
}

__device__ __forceinline__ void load_a_sw128(uint32_t base_u32, int row_base, int col_base, int lane,
                                             uint32_t (&a)[4]) {
  const int matrix = lane >> 3;
  const int row = row_base + (lane & 7) + (matrix & 1) * 8;
  const int col = col_base + (matrix >> 1) * 8;
  const uint32_t addr = sw128_64x128_addr(base_u32, row, col);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
               : "r"(addr)
               : "memory");
}

template <bool Transpose>
__device__ __forceinline__ void ldmatrix_pair(uint32_t addr, uint32_t (&b)[4]) {
  if constexpr (Transpose) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3])
                 : "r"(addr)
                 : "memory");
  } else {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3])
                 : "r"(addr)
                 : "memory");
  }
}

__device__ __forceinline__ uint32_t k_pair_addr(uint32_t base, int kk, int n) {
  return (base ^ ((kk & 3) * 32u)) + (uint32_t)(kk / 4) * 8192u + (uint32_t)n * 1024u;
}

__device__ __forceinline__ uint32_t v_pair_addr(uint32_t base, int kk, int n) {
  return (base ^ ((n & 7) * 16u)) + (uint32_t)(n / 8) * 8192u + (uint32_t)kk * 2048u;
}

__device__ __forceinline__ void mma_bf16_m16n8k16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0,
                                                  uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float exp2f_ftz(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float fast_rcp_f32(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  r = __fmaf_rn(r, __fmaf_rn(-x, r, 1.0f), r);
  return r;
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(lo), "f"(hi));
  return r;
}

__device__ __forceinline__ void mul_f32x2_inplace(float& x0, float& x1, float alpha) {
  asm("{\n\t.reg .b64 vx, va, vr;\n\t"
      "mov.b64 vx, {%0, %1};\n\tmov.b64 va, {%2, %2};\n\t"
      "mul.f32x2 vr, vx, va;\n\tmov.b64 {%0, %1}, vr;\n\t}\n"
      : "+f"(x0), "+f"(x1)
      : "f"(alpha));
}

__device__ __forceinline__ float row_max4(float x) {
  x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 1, 4));
  return fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 2, 4));
}

__device__ __forceinline__ float row_sum4(float x) {
  x += __shfl_xor_sync(0xffffffffu, x, 1, 4);
  return x + __shfl_xor_sync(0xffffffffu, x, 2, 4);
}

__device__ __forceinline__ void store_unnorm_part_swizzled(uint8_t* smem_raw, float2* my_md, int base_r,
                                                           int lane, const float (&output_acc)[16][4],
                                                           float max0, float max1, float denom0,
                                                           float denom1) {
  const int g = lane >> 2;
  const int t_sub = lane & 3;
  const int r0 = base_r + g;
  const int r1 = r0 + 8;
  float2* part_f2 = reinterpret_cast<float2*>(smem_raw);

  if (denom0 > 0.0f && max0 > -INFINITY) {
    if (t_sub == 0) my_md[r0] = make_float2(max0 * kLog2EScaled, denom0);
#pragma unroll
    for (int n = 0; n < 16; ++n) {
      const int c4_sw = ((n << 1) + (t_sub >> 1)) ^ (r0 & 7);
      part_f2[(r0 * 32 + c4_sw) * 2 + (t_sub & 1)] = make_float2(output_acc[n][0], output_acc[n][1]);
    }
  } else {
    if (t_sub == 0) my_md[r0] = make_float2(-INFINITY, 0.0f);
  }

  if (denom1 > 0.0f && max1 > -INFINITY) {
    if (t_sub == 0) my_md[r1] = make_float2(max1 * kLog2EScaled, denom1);
#pragma unroll
    for (int n = 0; n < 16; ++n) {
      const int c4_sw = ((n << 1) + (t_sub >> 1)) ^ (r1 & 7);
      part_f2[(r1 * 32 + c4_sw) * 2 + (t_sub & 1)] = make_float2(output_acc[n][2], output_acc[n][3]);
    }
  } else {
    if (t_sub == 0) my_md[r1] = make_float2(-INFINITY, 0.0f);
  }
}

__device__ __forceinline__ void store_row(__nv_bfloat16* out, const float (&acc)[16][4], int offset,
                                          float denom) {
  auto* dst = reinterpret_cast<uint32_t*>(out);
  const float inv = denom > 0.0f ? fast_rcp_f32(denom) : 0.0f;
#pragma unroll
  for (int n = 0; n < 16; ++n)
    dst[n * 4 + (threadIdx.x & 3)] = pack_bf16x2(acc[n][offset] * inv, acc[n][offset + 1] * inv);
}

template <int CLUSTER_K>
__device__ __noinline__ void merge_cluster(uint32_t sK_u32, size_t stride, __nv_bfloat16* out) {
  static_assert(CLUSTER_K > 0 && 64 % (4 * CLUSTER_K) == 0);
  constexpr int ROWS_PER_CTA = 64 / CLUSTER_K;
  constexpr int ROWS_PER_WARP = ROWS_PER_CTA / 4;
  const int warp = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const uint32_t cta_rank = cluster_ctarank();

  uint32_t peer_part_base[CLUSTER_K];
  uint32_t peer_md_base[CLUSTER_K];
#pragma unroll
  for (int kk = 0; kk < CLUSTER_K; ++kk) {
    const uint32_t p = (cta_rank + static_cast<uint32_t>(kk)) % static_cast<uint32_t>(CLUSTER_K);
    peer_part_base[kk] = map_cluster_smem(sK_u32, p);
    peer_md_base[kk] = map_cluster_smem(sK_u32 + static_cast<uint32_t>(kPartialOutputBytes), p);
  }

  const int cta_row_base = static_cast<int>(cta_rank) * ROWS_PER_CTA;
#pragma unroll
  for (int rw = 0; rw < ROWS_PER_WARP; ++rw) {
    const int r = cta_row_base + warp * ROWS_PER_WARP + rw;
    uint2* dst_u2 = reinterpret_cast<uint2*>(out + r * stride);

    float2 mds[CLUSTER_K];
    float m_glob = -INFINITY;
#pragma unroll
    for (int kk = 0; kk < CLUSTER_K; ++kk) {
      mds[kk] = ld_cluster_v2_f32(peer_md_base[kk] + static_cast<uint32_t>(r * sizeof(float2)));
      if (mds[kk].y > 0.0f) m_glob = fmaxf(m_glob, mds[kk].x);
    }
    float scales[CLUSTER_K];
    float denom_glob = 0.0f;
    if (m_glob > -INFINITY) {
#pragma unroll
      for (int kk = 0; kk < CLUSTER_K; ++kk) {
        scales[kk] = (mds[kk].y > 0.0f && mds[kk].x > -INFINITY) ? exp2f_ftz(mds[kk].x - m_glob) : 0.0f;
        denom_glob = __fmaf_rn(mds[kk].y, scales[kk], denom_glob);
      }
    }
    const float inv_d = (denom_glob > 0.0f) ? fast_rcp_f32(denom_glob) : 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (inv_d > 0.0f) {
      const uint32_t byte_off = static_cast<uint32_t>((r * 32 + (lane ^ (r & 7))) * sizeof(float4));
#pragma unroll
      for (int kk = 0; kk < CLUSTER_K; ++kk) {
        const float w_k = scales[kk] * inv_d;
        if (w_k > 0.0f) {
          const float4 v = ld_cluster_v4_f32(peer_part_base[kk] + byte_off);
          acc0 = __fmaf_rn(w_k, v.x, acc0);
          acc1 = __fmaf_rn(w_k, v.y, acc1);
          acc2 = __fmaf_rn(w_k, v.z, acc2);
          acc3 = __fmaf_rn(w_k, v.w, acc3);
        }
      }
    }
    uint2 pk;
    pk.x = pack_bf16x2(acc0, acc1);
    pk.y = pack_bf16x2(acc2, acc3);
    dst_u2[lane] = pk;
  }
}

struct Keys {
  const bool* mask;
  int cursor, end, halves;
  uint32_t bits = 0;
  int pending = -1;

  __device__ __forceinline__ int next() {
    if (pending >= 0) {
      int key = pending;
      pending = -1;
      return key;
    }
    while (!bits) {
      if (cursor >= end) return -1;
      const int col = cursor + (threadIdx.x & 31);
      bits = __ballot_sync(0xffffffff, col < end && mask[col]);
      cursor += 32;
    }
    const int key = (cursor - 32 + __ffs(bits) - 1) * halves;
    bits &= bits - 1;
    if (halves == 2) pending = key + 1;
    return key;
  }
};

template <int Parts>
__global__ void __launch_bounds__(128, 3)
    forward(const __grid_constant__ CUtensorMap q, const __grid_constant__ CUtensorMap k,
            const __grid_constant__ CUtensorMap v, Params p, int start) {
  constexpr int kFragments = 8;
  const int tid = threadIdx.x;
  const int slab = tid / 32;
  const int lane = tid % 32;
  const int batch = blockIdx.y / p.heads;
  const int col = (blockIdx.y % p.heads) * D_HEAD;
  const int qb = start + blockIdx.x / Parts;
  const int shift = p.tile == 128 ? 1 : 0;
  const int q_row0 = batch * p.q_blocks * p.tile + qb * 64;
  const int kv_base = batch * p.kv_blocks * p.tile;
  const size_t row = static_cast<size_t>(blockIdx.y) * p.q_blocks + (qb >> shift);
  const int rank = Parts == 1 ? 0 : cluster_ctarank();
  Keys keys{p.mask + row * p.kv_blocks, rank * p.kv_blocks / Parts, (rank + 1) * p.kv_blocks / Parts,
            1 << shift};

  extern __shared__ __align__(128) uint8_t smem_raw[];
  const uint32_t sK_u32 = smem_u32(smem_raw);
  const uint32_t sV_u32 = sK_u32 + kTileBytes;
  auto* bars = reinterpret_cast<uint64_t*>(smem_raw + kPartialOutputBytes + (Parts == 1 ? 0 : 64 * sizeof(float2)));
  const uint32_t bar_k_u32 = smem_u32(bars);
  const uint32_t bar_v_u32 = smem_u32(bars + 1);

  if (tid == 0) {
    mbar_init(bars, 1);
    mbar_init(bars + 1, 1);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  __syncthreads();
  if (tid == 0) load_tile(sK_u32, &q, bar_k_u32, col, q_row0);
  mbar_wait_u32(bar_k_u32, 0);
  uint32_t q_frag[8][4];
#pragma unroll
  for (int kk = 0; kk < 8; ++kk) {
    load_a_sw128(sK_u32, slab * 16, kk * 16, lane, q_frag[kk]);
  }
  __syncthreads();

  float output_acc[16][4] = {};
  float max0 = -INFINITY, max1 = -INFINITY;
  float denom0 = 0.f, denom1 = 0.f;
  const uint32_t k_lane_addr = sw128_64x128_addr(sK_u32, (lane & 7) + (lane >> 4) * 8, ((lane >> 3) & 1) * 8);
  const uint32_t v_lane_addr = sw128_64x128_addr(sV_u32, lane & 15, (lane >> 4) * 8);

  int key = keys.next();
  if (tid == 0 && key >= 0) {
    load_tile(sK_u32, &k, bar_k_u32, col, kv_base + key * 64);
    load_tile(sV_u32, &v, bar_v_u32, col, kv_base + key * 64);
  }
  for (int step = 0; key >= 0; ++step) {
    const int valid_cols = max(0, p.sizes[key >> shift]) - ((key & shift) * 64);
    const int next = keys.next();
    const int next_row = kv_base + next * 64;
    const int parity = step & 1;
    mbar_wait_u32(bar_k_u32, parity ^ 1);
    float scores[kFragments][4];
    {
#pragma unroll
      for (int n = 0; n < kFragments; ++n) {
        scores[n][0] = 0.0f;
        scores[n][1] = 0.0f;
        scores[n][2] = 0.0f;
        scores[n][3] = 0.0f;
      }
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
#pragma unroll
        for (int n = 0; n < kFragments; n += 2) {
          uint32_t b[4];
          ldmatrix_pair<false>(k_pair_addr(k_lane_addr, kk, n), b);
          mma_bf16_m16n8k16(scores[n], q_frag[kk], b[0], b[1]);
          mma_bf16_m16n8k16(scores[n + 1], q_frag[kk], b[2], b[3]);
        }
      }
    }
    __syncthreads();
    if (next >= 0 && tid == 0) load_tile(sK_u32, &k, bar_k_u32, col, next_row);

    {
      float tile_max0 = -INFINITY, tile_max1 = -INFINITY;
      if (valid_cols >= 64) {
#pragma unroll
        for (int n = 0; n < kFragments; ++n) {
          tile_max0 = fmaxf(tile_max0, fmaxf(scores[n][0], scores[n][1]));
          tile_max1 = fmaxf(tile_max1, fmaxf(scores[n][2], scores[n][3]));
        }
      } else {
        const int t_sub = tid & 3;
#pragma unroll
        for (int n = 0; n < kFragments; ++n) {
          const int col = n * 8 + 2 * t_sub;
          if (col >= valid_cols) {
            scores[n][0] = -INFINITY;
            scores[n][2] = -INFINITY;
          }
          if (col + 1 >= valid_cols) {
            scores[n][1] = -INFINITY;
            scores[n][3] = -INFINITY;
          }
          tile_max0 = fmaxf(tile_max0, fmaxf(scores[n][0], scores[n][1]));
          tile_max1 = fmaxf(tile_max1, fmaxf(scores[n][2], scores[n][3]));
        }
      }
      tile_max0 = row_max4(tile_max0);
      tile_max1 = row_max4(tile_max1);

      const float next_max0 = fmaxf(max0, tile_max0);
      const float next_max1 = fmaxf(max1, tile_max1);
      const float scaled_max0 = (next_max0 == -INFINITY) ? 0.0f : (next_max0 * kLog2EScaled);
      const float scaled_max1 = (next_max1 == -INFINITY) ? 0.0f : (next_max1 * kLog2EScaled);
      const bool rescale0 = (max0 > -INFINITY) && (next_max0 > max0);
      const bool rescale1 = (max1 > -INFINITY) && (next_max1 > max1);
      const float alpha0 =
          rescale0 ? exp2f_ftz(max0 * kLog2EScaled - scaled_max0) : ((max0 == -INFINITY) ? 0.0f : 1.0f);
      const float alpha1 =
          rescale1 ? exp2f_ftz(max1 * kLog2EScaled - scaled_max1) : ((max1 == -INFINITY) ? 0.0f : 1.0f);
      max0 = next_max0;
      max1 = next_max1;

      float sum0 = 0.0f, sum1 = 0.0f;
      uint32_t prob_frag[kFragments / 2][4];
#pragma unroll
      for (int n = 0; n < kFragments; ++n) {
        const float p0 = exp2f_ftz(scores[n][0] * kLog2EScaled - scaled_max0);
        const float p1 = exp2f_ftz(scores[n][1] * kLog2EScaled - scaled_max0);
        const float p2 = exp2f_ftz(scores[n][2] * kLog2EScaled - scaled_max1);
        const float p3 = exp2f_ftz(scores[n][3] * kLog2EScaled - scaled_max1);
        sum0 += p0 + p1;
        sum1 += p2 + p3;
        prob_frag[n >> 1][(n & 1) * 2 + 0] = pack_bf16x2(p0, p1);
        prob_frag[n >> 1][(n & 1) * 2 + 1] = pack_bf16x2(p2, p3);
      }
      denom0 = denom0 * alpha0 + row_sum4(sum0);
      denom1 = denom1 * alpha1 + row_sum4(sum1);

      if (__any_sync(0xffffffffu, rescale0 || rescale1)) {
        const float a0_eff = rescale0 ? alpha0 : 1.0f;
        const float a1_eff = rescale1 ? alpha1 : 1.0f;
#pragma unroll
        for (int n = 0; n < 16; ++n) {
          mul_f32x2_inplace(output_acc[n][0], output_acc[n][1], a0_eff);
          mul_f32x2_inplace(output_acc[n][2], output_acc[n][3], a1_eff);
        }
      }

      mbar_wait_u32(bar_v_u32, parity);
#pragma unroll
      for (int chunk = 0; chunk < kFragments / 2; ++chunk) {
#pragma unroll
        for (int n = 0; n < 16; n += 2) {
          uint32_t b[4];
          ldmatrix_pair<true>(v_pair_addr(v_lane_addr, chunk, n), b);
          mma_bf16_m16n8k16(output_acc[n], prob_frag[chunk], b[0], b[1]);
          mma_bf16_m16n8k16(output_acc[n + 1], prob_frag[chunk], b[2], b[3]);
        }
      }
    }
    __syncthreads();
    if (next >= 0 && tid == 0) load_tile(sV_u32, &v, bar_v_u32, col, next_row);
    key = next;
  }

  const size_t stride = p.heads * D_HEAD;
  auto* out = p.out + q_row0 * stride + col;
  if constexpr (Parts > 1) {
    auto* md = reinterpret_cast<float2*>(smem_raw + kPartialOutputBytes);
    store_unnorm_part_swizzled(smem_raw, md, slab * 16, lane, output_acc, max0, max1, denom0, denom1);
    cluster_sync();
    merge_cluster<Parts>(sK_u32, stride, out);
    cluster_sync();
  } else {
    const int r = slab * 16 + lane / 4;
    store_row(out + r * stride, output_acc, 0, denom0);
    store_row(out + (r + 8) * stride, output_acc, 2, denom1);
  }
}

CUtensorMap tensor_map(const at::Tensor& x) {
  CUtensorMap tm;
  cuuint64_t dims[] = {static_cast<cuuint64_t>(x.size(2) * D_HEAD),
                       static_cast<cuuint64_t>(x.size(0) * x.size(1))};
  cuuint64_t strides[] = {dims[0] * sizeof(__nv_bfloat16)};
  cuuint32_t box[] = {64, 64}, steps[] = {1, 1};
  auto status = cuTensorMapEncodeTiled(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides,
                                       box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                       CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(status == CUDA_SUCCESS, "ClusterVSA TMA descriptor failed: ", int(status));
  return tm;
}

at::Tensor run(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const at::Tensor& mask,
               const at::Tensor& sizes, int64_t tile, int64_t prefix) {
  TORCH_CHECK(q.is_cuda() && q.dim() == 4 && k.dim() == 4 && k.sizes() == v.sizes(),
              "Expected CUDA BSHD tensors");
  const c10::cuda::CUDAGuard guard(q.device());
  const auto batch = q.size(0), heads = q.size(2);
  TORCH_CHECK((tile == 64 || tile == 128) && batch > 0 && heads > 0 && batch * heads <= 65535,
              "Invalid grid");
  for (const auto* x : {&q, &k, &v}) {
    TORCH_CHECK(x->device() == q.device() && x->scalar_type() == at::kBFloat16 && x->is_contiguous() &&
                    x->size(0) == batch && x->size(2) == heads && x->size(3) == D_HEAD && x->size(1) > 0 &&
                    x->size(1) % tile == 0 && x->size(1) <= INT_MAX / batch &&
                    reinterpret_cast<uintptr_t>(x->data_ptr()) % 16 == 0,
                "Expected aligned, tile-padded BF16 BSHD inputs");
  }
  const int nq = q.size(1) / tile, nk = k.size(1) / tile;
  TORCH_CHECK(mask.device() == q.device() && mask.is_contiguous() && mask.scalar_type() == at::kBool &&
                  mask.sizes() == at::IntArrayRef({batch, heads, nq, nk}),
              "Expected boolean map [B,H,Qblocks,Kblocks]");
  TORCH_CHECK(sizes.device() == q.device() && sizes.is_contiguous() && sizes.scalar_type() == at::kInt &&
                  sizes.dim() == 1 && sizes.numel() == nk,
              "Expected one int32 size per KV block");
  TORCH_CHECK(prefix >= 0 && prefix <= nq, "Invalid prefix block count");
  auto output = at::empty_like(q);
  Params p{mask.data_ptr<bool>(),
           sizes.data_ptr<int>(),
           reinterpret_cast<__nv_bfloat16*>(output.data_ptr()),
           static_cast<int>(heads),
           nq,
           nk,
           static_cast<int>(tile)};
  auto tq = tensor_map(q), tk = tensor_map(k), tv = tensor_map(v);
  auto stream = c10::cuda::getCurrentCUDAStream();
  const int split = prefix * (tile / 64);
  const int blocks = q.size(1) / 64;
  if (split) {
    constexpr int parts = 4;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(split * parts, batch * heads);
    cfg.blockDim = dim3(128);
    cfg.dynamicSmemBytes = kPartialOutputBytes + 64 * sizeof(float2) + 128;
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim = {parts, 1, 1};
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, forward<parts>, tq, tk, tv, p, 0));
  }
  if (split < blocks) {
    forward<1>
        <<<dim3(blocks - split, batch * heads), 128, kPartialOutputBytes + 128, stream>>>(tq, tk, tv, p, split);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return output;
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("run", &run); }

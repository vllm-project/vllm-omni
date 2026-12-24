// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <cute/arch/mma_sm90_desc.hpp>
#include <cute/arch/mma_sm90_gmma.hpp>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>

#include <cstdint>
#include <mutex>
#include <type_traits>

namespace vidu_s3_int8_sm90 {

__device__ __forceinline__ void wgmma_s8_64x128(
    uint64_t desc_a,
    uint64_t desc_b,
    uint32_t (&d)[64],
    bool accumulate) {
  cute::SM90::GMMA::MMA_64x128x32_S32S8S8_SS_TN::fma(
      desc_a,
      desc_b,
      d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
      d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15],
      d[16], d[17], d[18], d[19], d[20], d[21], d[22], d[23],
      d[24], d[25], d[26], d[27], d[28], d[29], d[30], d[31],
      d[32], d[33], d[34], d[35], d[36], d[37], d[38], d[39],
      d[40], d[41], d[42], d[43], d[44], d[45], d[46], d[47],
      d[48], d[49], d[50], d[51], d[52], d[53], d[54], d[55],
      d[56], d[57], d[58], d[59], d[60], d[61], d[62], d[63],
      accumulate ? cute::SM90::GMMA::ScaleOut::One : cute::SM90::GMMA::ScaleOut::Zero);
}

using Barrier = cutlass::arch::ClusterTransactionBarrier;

template <int BLOCK_M, int BLOCK_N, int GS, int STAGES>
struct Cfg {
  static constexpr int BLOCK_K = 128;
  static constexpr int UNITS = BLOCK_K / GS;
  static constexpr int A_BYTES = BLOCK_M * BLOCK_K;
  static constexpr int B_BYTES = BLOCK_N * BLOCK_K;
  static constexpr int SFA_BYTES = UNITS * BLOCK_M * 4;
  static constexpr int SFB_BYTES = UNITS * BLOCK_N * 4;
  static constexpr int STAGE_BYTES = A_BYTES + B_BYTES + SFA_BYTES + SFB_BYTES;
  static constexpr int SMEM = STAGES * STAGE_BYTES + 2 * STAGES * 8 + 1024;
  static constexpr int MATH_WG = BLOCK_M / 64;
  static constexpr int THREADS = 128 + MATH_WG * 128;
  static constexpr int NA = BLOCK_N / 2;
  static constexpr int NC = BLOCK_N / 8;
};

__device__ __forceinline__ uint64_t smem_desc_sw128(const void* ptr) {
  cute::GmmaDescriptor desc;
  desc.bitfield.start_address_ = static_cast<uint32_t>(__cvta_generic_to_shared(ptr)) >> 4;
  desc.bitfield.layout_type_ = 1;
  desc.bitfield.leading_byte_offset_ = 0;
  desc.bitfield.stride_byte_offset_ = 1024 >> 4;
  desc.bitfield.base_offset_ = 0;
  return desc.desc_;
}

__device__ __forceinline__ float exact_i2f(uint32_t v) {
  return static_cast<float>(static_cast<int32_t>(v));
}

template <int BLOCK_M, int BLOCK_N, int GS, int STAGES, int GROUP_M>
__global__ void __launch_bounds__(Cfg<BLOCK_M, BLOCK_N, GS, STAGES>::THREADS, 1)
group_gemm_kernel(
    const __grid_constant__ CUtensorMap tm_a,
    const __grid_constant__ CUtensorMap tm_b,
    const __grid_constant__ CUtensorMap tm_sfa,
    const __grid_constant__ CUtensorMap tm_sfb,
    __nv_bfloat16* __restrict__ out,
    int M,
    int N,
    int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  using C = Cfg<BLOCK_M, BLOCK_N, GS, STAGES>;
  static_assert(BLOCK_N == 128, "64x128 WGMMA");
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  auto smem_a = [&](int s) { return smem + s * C::A_BYTES; };
  auto smem_b = [&](int s) { return smem + STAGES * C::A_BYTES + s * C::B_BYTES; };
  float* sfa_base = reinterpret_cast<float*>(smem + STAGES * (C::A_BYTES + C::B_BYTES));
  float* sfb_base = sfa_base + STAGES * C::UNITS * BLOCK_M;
  auto smem_sfa = [&](int s) { return sfa_base + s * C::UNITS * BLOCK_M; };
  auto smem_sfb = [&](int s) { return sfb_base + s * C::UNITS * BLOCK_N; };
  Barrier* full = reinterpret_cast<Barrier*>(sfb_base + STAGES * C::UNITS * BLOCK_N);
  Barrier* empty = full + STAGES;

  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int producer_warp = C::MATH_WG * 4;

  const int tiles_m = (M + BLOCK_M - 1) / BLOCK_M;
  const int tiles_n = (N + BLOCK_N - 1) / BLOCK_N;
  const int pid = blockIdx.x;
  const int per_group = GROUP_M * tiles_n;
  const int first_m = (pid / per_group) * GROUP_M;
  const int rows = min(tiles_m - first_m, GROUP_M);
  const int tile_m = first_m + (pid % per_group) % rows;
  const int tile_n = (pid % per_group) / rows;
  const int m0 = tile_m * BLOCK_M;
  const int n0 = tile_n * BLOCK_N;
  const int k_stages = K / C::BLOCK_K;

  if (warp == producer_warp && lane == 0) {
    cute::prefetch_tma_descriptor(&tm_a);
    cute::prefetch_tma_descriptor(&tm_b);
    cute::prefetch_tma_descriptor(&tm_sfa);
    cute::prefetch_tma_descriptor(&tm_sfb);
    for (int s = 0; s < STAGES; ++s) {
      full[s].init(1);
      empty[s].init(C::MATH_WG * 4);
    }
    cutlass::arch::fence_barrier_init();
  }
  __syncthreads();

  if (warp >= producer_warp) {
    cutlass::arch::warpgroup_reg_dealloc<40>();
    if (warp == producer_warp && lane == 0) {
      for (int ks = 0; ks < k_stages; ++ks) {
        const int s = ks % STAGES;
        const int phase = (ks / STAGES) & 1;
        empty[s].wait(phase ^ 1);
        uint64_t* bar = reinterpret_cast<uint64_t*>(&full[s]);
        cute::SM90_TMA_LOAD_2D::copy(&tm_a, bar, 0, smem_a(s), ks * C::BLOCK_K, m0);
        cute::SM90_TMA_LOAD_2D::copy(&tm_b, bar, 0, smem_b(s), ks * C::BLOCK_K, n0);
        cute::SM90_TMA_LOAD_2D::copy(&tm_sfa, bar, 0, smem_sfa(s), m0, ks * C::UNITS);
        cute::SM90_TMA_LOAD_2D::copy(&tm_sfb, bar, 0, smem_sfb(s), n0, ks * C::UNITS);
        full[s].arrive_and_expect_tx(C::STAGE_BYTES);
      }
    }
    return;
  }

  cutlass::arch::warpgroup_reg_alloc<232>();
  const int wg = threadIdx.x / 128;
  const int r0 = (warp % 4) * 16 + lane / 4;
  const int r1 = r0 + 8;
  const int cq = (lane % 4) * 2;
  float acc[C::NA];
#pragma unroll
  for (int i = 0; i < C::NA; ++i) {
    acc[i] = 0.f;
  }
  uint32_t d0[C::NA], d1[C::NA];
  const int units_total = k_stages * C::UNITS;

  auto issue = [&](int u, uint32_t (&d)[C::NA], auto sub_c) {
    constexpr int sub = decltype(sub_c)::value;
    const int ks = u / C::UNITS;
    const int s = ks % STAGES;
    if constexpr (sub == 0) {
      full[s].wait((ks / STAGES) & 1);
    }
#pragma unroll
    for (int i = 0; i < C::NA; ++i) {
      cute::warpgroup_fence_operand(d[i]);
    }
    cute::warpgroup_arrive();
#pragma unroll
    for (int k = 0; k < GS / 32; ++k) {
      const uint64_t da = smem_desc_sw128(smem_a(s) + wg * 64 * C::BLOCK_K + sub * GS + k * 32);
      const uint64_t db = smem_desc_sw128(smem_b(s) + sub * GS + k * 32);
      wgmma_s8_64x128(da, db, d, k > 0);
    }
    cute::warpgroup_commit_batch();
  };

  auto promote = [&](int u, uint32_t (&d)[C::NA], auto sub_c) {
    constexpr int sub = decltype(sub_c)::value;
#pragma unroll
    for (int i = 0; i < C::NA; ++i) {
      cute::warpgroup_fence_operand(d[i]);
    }
    const int ks = u / C::UNITS;
    const int s = ks % STAGES;
    const float* sa = smem_sfa(s) + sub * BLOCK_M + wg * 64;
    const float* sb = smem_sfb(s) + sub * BLOCK_N;
    const float a0 = sa[r0];
    const float a1 = sa[r1];
    float2 b[C::NC];
#pragma unroll
    for (int i = 0; i < C::NC; ++i) {
      b[i] = *reinterpret_cast<const float2*>(sb + i * 8 + cq);
    }
    if constexpr (sub == C::UNITS - 1) {
      __syncwarp();
      if (lane == 0) {
        empty[s].arrive();
      }
    }
#pragma unroll
    for (int i = 0; i < C::NC; ++i) {
      acc[i * 4 + 0] = __fmaf_rn(exact_i2f(d[i * 4 + 0]), a0 * b[i].x, acc[i * 4 + 0]);
      acc[i * 4 + 1] = __fmaf_rn(exact_i2f(d[i * 4 + 1]), a0 * b[i].y, acc[i * 4 + 1]);
      acc[i * 4 + 2] = __fmaf_rn(exact_i2f(d[i * 4 + 2]), a1 * b[i].x, acc[i * 4 + 2]);
      acc[i * 4 + 3] = __fmaf_rn(exact_i2f(d[i * 4 + 3]), a1 * b[i].y, acc[i * 4 + 3]);
    }
  };

  using Even = std::integral_constant<int, 0>;
  using Odd = std::integral_constant<int, C::UNITS - 1>;
  issue(0, d0, Even{});
#pragma unroll 1
  for (int u = 0; u + 2 < units_total; u += 2) {
    issue(u + 1, d1, Odd{});
    cute::warpgroup_wait<1>();
    promote(u, d0, Even{});
    issue(u + 2, d0, Even{});
    cute::warpgroup_wait<1>();
    promote(u + 1, d1, Odd{});
  }
  if (units_total & 1) {
    cute::warpgroup_wait<0>();
    promote(units_total - 1, d0, Even{});
  } else {
    issue(units_total - 1, d1, Odd{});
    cute::warpgroup_wait<1>();
    promote(units_total - 2, d0, Even{});
    cute::warpgroup_wait<0>();
    promote(units_total - 1, d1, Odd{});
  }

  const int row0 = m0 + wg * 64 + r0;
  const int row1 = row0 + 8;
#pragma unroll
  for (int i = 0; i < C::NC; ++i) {
    const int col = n0 + i * 8 + cq;
    if (col < N) {
      if (row0 < M) {
        *reinterpret_cast<__nv_bfloat162*>(out + size_t(row0) * N + col) =
            __floats2bfloat162_rn(acc[i * 4 + 0], acc[i * 4 + 1]);
      }
      if (row1 < M) {
        *reinterpret_cast<__nv_bfloat162*>(out + size_t(row1) * N + col) =
            __floats2bfloat162_rn(acc[i * 4 + 2], acc[i * 4 + 3]);
      }
    }
  }
#endif
}

inline CUtensorMap make_tma_2d(
    void* ptr,
    CUtensorMapDataType dtype,
    uint64_t dim0,
    uint64_t dim1,
    uint64_t stride1_bytes,
    uint32_t box0,
    uint32_t box1,
    CUtensorMapSwizzle swizzle) {
  CUtensorMap map{};
  cuuint64_t global_dim[2] = {dim0, dim1};
  cuuint64_t global_strides[1] = {stride1_bytes};
  cuuint32_t box_dim[2] = {box0, box1};
  cuuint32_t elem_strides[2] = {1, 1};
  CUresult res = cuTensorMapEncodeTiled(
      &map,
      dtype,
      2,
      ptr,
      global_dim,
      global_strides,
      box_dim,
      elem_strides,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      swizzle,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed with status ", int(res));
  return map;
}

template <int BM, int BN, int GS, int ST>
void launch_impl(
    const at::Tensor& a,
    const at::Tensor& sfa_t,
    const at::Tensor& b,
    const at::Tensor& sfb_t,
    at::Tensor& out,
    int M,
    int N,
    int K) {
  using C = Cfg<BM, BN, GS, ST>;
  const int groups = K / GS;
  const CUtensorMap tm_a = make_tma_2d(
      a.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, K, M, K, C::BLOCK_K, BM, CU_TENSOR_MAP_SWIZZLE_128B);
  const CUtensorMap tm_b = make_tma_2d(
      b.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, K, N, K, C::BLOCK_K, BN, CU_TENSOR_MAP_SWIZZLE_128B);
  const CUtensorMap tm_sfa = make_tma_2d(
      sfa_t.data_ptr(),
      CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
      M,
      groups,
      static_cast<uint64_t>(sfa_t.size(1)) * 4,
      BM,
      C::UNITS,
      CU_TENSOR_MAP_SWIZZLE_NONE);
  const CUtensorMap tm_sfb = make_tma_2d(
      sfb_t.data_ptr(),
      CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
      N,
      groups,
      static_cast<uint64_t>(sfb_t.size(1)) * 4,
      BN,
      C::UNITS,
      CU_TENSOR_MAP_SWIZZLE_NONE);

  auto kernel = group_gemm_kernel<BM, BN, GS, ST, 8>;
  const int dev_idx = a.device().index();
  static std::mutex attr_mutex;
  static bool attr_set[32] = {};
  if (dev_idx >= 0 && dev_idx < 32 && !attr_set[dev_idx]) {
    std::lock_guard<std::mutex> lock(attr_mutex);
    if (!attr_set[dev_idx]) {
      cudaError_t err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
      TORCH_CHECK(err == cudaSuccess, "cudaFuncSetAttribute failed: ", cudaGetErrorString(err));
      attr_set[dev_idx] = true;
    }
  } else if (dev_idx < 0 || dev_idx >= 32) {
    cudaError_t err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
    TORCH_CHECK(err == cudaSuccess, "cudaFuncSetAttribute failed: ", cudaGetErrorString(err));
  }

  const int tiles = ((M + BM - 1) / BM) * ((N + BN - 1) / BN);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  kernel<<<dim3(tiles), dim3(C::THREADS), C::SMEM, stream>>>(
      tm_a, tm_b, tm_sfa, tm_sfb, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, N, K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void group_gemm(
    at::Tensor out,
    at::Tensor a,
    at::Tensor sfa_t,
    at::Tensor b,
    at::Tensor sfb_t,
    int64_t group_size) {
  TORCH_CHECK(a.is_cuda() && b.is_cuda() && sfa_t.is_cuda() && sfb_t.is_cuda() && out.is_cuda(),
              "vidu_s3_int8_sm90: all tensors must be on CUDA");
  TORCH_CHECK(a.dtype() == at::kChar && b.dtype() == at::kChar, "vidu_s3_int8_sm90: A and B must be int8");
  TORCH_CHECK(sfa_t.dtype() == at::kFloat && sfb_t.dtype() == at::kFloat, "vidu_s3_int8_sm90: scales must be float32");
  TORCH_CHECK(out.dtype() == at::kBFloat16, "vidu_s3_int8_sm90: output must be bfloat16");
  TORCH_CHECK(a.is_contiguous() && b.is_contiguous() && sfa_t.is_contiguous() && sfb_t.is_contiguous() &&
                  out.is_contiguous(),
              "vidu_s3_int8_sm90: all tensors must be contiguous");
  const int64_t m = a.size(0);
  const int64_t k = a.size(1);
  const int64_t n = b.size(0);
  TORCH_CHECK(b.size(1) == k && out.size(0) == m && out.size(1) == n, "vidu_s3_int8_sm90: shape mismatch");
  TORCH_CHECK(group_size == 64 || group_size == 128, "vidu_s3_int8_sm90: group_size must be 64 or 128");
  TORCH_CHECK(k > 0 && k % 128 == 0, "vidu_s3_int8_sm90: K must be positive and a multiple of 128");
  TORCH_CHECK(sfa_t.size(0) == k / group_size && sfa_t.size(1) >= m && sfa_t.size(1) % 4 == 0,
              "vidu_s3_int8_sm90: sfa_t shape must be [groups, padded_m]");
  TORCH_CHECK(sfb_t.size(0) == k / group_size && sfb_t.size(1) == n,
              "vidu_s3_int8_sm90: sfb_t shape must be [groups, N]");
  TORCH_CHECK(n > 0 && n % 8 == 0, "vidu_s3_int8_sm90: N must be positive and divisible by 8");
  if (m == 0) {
    return;
  }
  const c10::cuda::CUDAGuard guard(a.device());
  if (group_size == 64) {
    if (m <= 64) {
      launch_impl<64, 128, 64, 4>(a, sfa_t, b, sfb_t, out, int(m), int(n), int(k));
    } else {
      launch_impl<128, 128, 64, 4>(a, sfa_t, b, sfb_t, out, int(m), int(n), int(k));
    }
  } else {
    if (m <= 64) {
      launch_impl<64, 128, 128, 5>(a, sfa_t, b, sfb_t, out, int(m), int(n), int(k));
    } else {
      launch_impl<128, 128, 128, 5>(a, sfa_t, b, sfb_t, out, int(m), int(n), int(k));
    }
  }
}

}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("group_gemm", &vidu_s3_int8_sm90::group_gemm, "SM90 TMA+WGMMA groupwise INT8 GEMM");
}

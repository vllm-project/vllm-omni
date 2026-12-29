// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
#pragma once

#include "monokernel/pipeline/sync.hpp"
namespace omni::npu {
template <uint32_t H> struct RowOps {
    // H is the width of one Vector tile, independent of the number of image tokens.
    // Reserve the high end for the additional RoPE and residual buffers.
    static_assert(H >= 128 && H % 128 == 0 && 32ULL * H <= CurrentArch::ArchTag::UB_SIZE,
                  "Vector tile width exceeds the per-core UB budget");
    Catlass::Arch::Resource<CurrentArch::ArchTag> mem;
    F32 a, b, tmp, reduce, scalar;
    AscendC::LocalTensor<BF> staging;
    CATLASS_DEVICE RowOps() {
        a = mem.ubBuf.GetBufferByByte<float>(0);
        b = mem.ubBuf.GetBufferByByte<float>(4 * H);
        tmp = mem.ubBuf.GetBufferByByte<float>(8 * H);
        reduce = mem.ubBuf.GetBufferByByte<float>(12 * H);
        scalar = mem.ubBuf.GetBufferByByte<float>(16 * H);
        staging = mem.ubBuf.GetBufferByByte<BF>(20 * H);
    }
    CATLASS_DEVICE void load(F32 dst, GM_ADDR ptr, uint32_t off, uint32_t n = H) {
        AscendC::DataCopy(staging, gm(ptr)[off], n);
        fence();
        AscendC::Cast(dst, staging, AscendC::RoundMode::CAST_NONE, n);
        fence();
    }
    CATLASS_DEVICE void store(GM_ADDR ptr, uint32_t off, F32 src, uint32_t n = H) {
        AscendC::Cast(staging, src, AscendC::RoundMode::CAST_RINT, n);
        fence();
        AscendC::DataCopy(gm(ptr)[off], staging, n);
        fence();
    }
    CATLASS_DEVICE void round(F32 x, uint32_t n) {
        AscendC::Cast(staging, x, AscendC::RoundMode::CAST_RINT, n);
        fence();
        AscendC::Cast(x, staging, AscendC::RoundMode::CAST_NONE, n);
        fence();
    }
    CATLASS_DEVICE float sum(F32 x, uint32_t n) {
        AscendC::ReduceSum(scalar, x, reduce, n);
        fence();
        return scalar.GetValue(0);
    }
    CATLASS_DEVICE void normalize(uint32_t n, bool center, float eps = 1.e-6f) {
        if (center) {
            float bias = -sum(a, n) / n;
            AscendC::Adds(a, a, bias, n);
            fence();
        }
        AscendC::Mul(tmp, a, a, n);
        fence();
        float variance = sum(tmp, n) / n;
        AscendC::Duplicate(scalar, variance + eps, 8);
        fence();
        AscendC::Sqrt(scalar, scalar, 8);
        fence();
        float inv = 1.f / scalar.GetValue(0);
        AscendC::Muls(a, a, inv, n);
        fence();
        round(a, n);
    }
};

} // namespace omni::npu

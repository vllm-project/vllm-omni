// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
#pragma once

#include "megakernel/sync.hpp"
namespace omni::npu {
// One vector worker owns one row. Buffer slices are 4 * H bytes apart and are
// dead before entering CATLASS FA, which uses the same UB.
template <uint32_t H> struct RowOps {
    static_assert(H >= 128 && H % 128 == 0 && H <= 6144, "row must fit Atlas A2 UB");
    Catlass::Arch::Resource<Catlass::Arch::AtlasA2> mem;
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
    // Match the BF16 intermediate stores in the unfused model.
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

template <uint32_t H, bool Center = true>
CATLASS_DEVICE void norm_scale(GM_ADDR x, GM_ADDR scale, GM_ADDR y, uint32_t m, float eps = 1.e-6f) {
    RowOps<H> r;
    r.load(r.b, scale, 0);
    for (uint32_t i = AscendC::GetBlockIdx(); i < m; i += stride()) {
        r.load(r.a, x, i * H);
        r.normalize(H, Center, eps);
        AscendC::Mul(r.a, r.a, r.b, H);
        fence();
        r.store(y, i * H, r.a);
    }
}

template <uint32_t H, bool Center = true>
CATLASS_DEVICE void add_residual(GM_ADDR x, GM_ADDR delta, GM_ADDR gate, GM_ADDR y, uint32_t m,
                                 GM_ADDR scale = nullptr, GM_ADDR norm = nullptr, float eps = 1.e-6f) {
    RowOps<H> r;
    auto coeff = r.mem.ubBuf.template GetBufferByByte<float>(24 * H);
    if (scale)
        r.load(coeff, scale, 0);
    r.load(r.b, gate, 0);
    for (uint32_t i = AscendC::GetBlockIdx(); i < m; i += stride()) {
        r.load(r.a, delta, i * H);
        AscendC::Mul(r.a, r.a, r.b, H);
        fence();
        r.round(r.a, H);
        r.load(r.tmp, x, i * H);
        AscendC::Add(r.a, r.a, r.tmp, H);
        fence();
        r.store(y, i * H, r.a);
        if (scale) {
            // Reuse the rounded residual in UB for the next LayerNorm.
            AscendC::Cast(r.a, r.staging, AscendC::RoundMode::CAST_NONE, H);
            fence();
            r.normalize(H, Center, eps);
            AscendC::Mul(r.a, r.a, coeff, H);
            fence();
            r.store(norm, i * H, r.a);
        }
    }
}

template <uint32_t H, uint32_t Expansion> CATLASS_DEVICE void swiglu(GM_ADDR gate, GM_ADDR up, uint32_t m) {
    RowOps<H> r;
    for (uint32_t i = AscendC::GetBlockIdx(); i < m * Expansion; i += stride()) {
        r.load(r.a, gate, i * H);
        r.load(r.b, up, i * H);
        AscendC::Muls(r.tmp, r.a, -1.f, H);
        fence();
        AscendC::Exp(r.tmp, r.tmp, H);
        fence();
        AscendC::Adds(r.tmp, r.tmp, 1.f, H);
        fence();
        AscendC::Div(r.a, r.a, r.tmp, H);
        fence();
        r.round(r.a, H);
        AscendC::Mul(r.a, r.a, r.b, H);
        fence();
        r.store(gate, i * H, r.a);
    }
}
} // namespace omni::npu

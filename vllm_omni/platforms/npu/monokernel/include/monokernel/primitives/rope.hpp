// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
#pragma once

#include "monokernel/primitives/vector.hpp"
namespace omni::npu {
template <uint32_t Heads> inline void plan_rope(uint32_t *indices) {
    constexpr uint32_t H = Heads * 128;
    for (uint32_t i = 0; i < H; ++i)
        indices[i] = (i ^ 1) * sizeof(float);
    for (uint32_t i = 0; i < 32; ++i) {
        indices[H + i] = i * 2 * sizeof(float);
        indices[H + 32 + i] = (i * 2 + 1) * sizeof(float);
    }
}
template <uint32_t Heads, class Output>
CATLASS_DEVICE void prepare_qkv(GM_ADDR packed, GM_ADDR normQ, GM_ADDR normK, GM_ADDR rope, GM_ADDR indices,
                                uint32_t begin, uint32_t end, const Output &output, float eps = 1.e-6f) {
    static_assert(Heads >= 8 && Heads <= 32 && Heads % 8 == 0);
    constexpr uint32_t D = 128;
    constexpr uint32_t H = Heads * D;
    RowOps<H> r;
    auto index = r.mem.ubBuf.template GetBufferByByte<uint32_t>(24 * H);
    auto cos = r.mem.ubBuf.template GetBufferByByte<float>(28 * H);
    auto sin = r.mem.ubBuf.template GetBufferByByte<float>(29 * H);
    auto even = r.mem.ubBuf.template GetBufferByByte<uint32_t>(30 * H);
    auto odd = even[32];
    AscendC::DataCopy(index, gm<uint32_t>(indices), H);
    AscendC::DataCopy(even, gm<uint32_t>(indices)[H], 64);
    fence();
    for (uint32_t i = begin + AscendC::GetBlockIdx(); i < end; i += stride()) {
        const uint32_t base = i * 3 * H;
        AscendC::DataCopy(r.staging, gm(packed)[base + 2 * H], H);
        fence();
        output.store(r.staging, i, 2);
        AscendC::DataCopy(cos, gm<float>(rope)[i * 2 * D], D);
        AscendC::DataCopy(sin, gm<float>(rope)[i * 2 * D + D], D);
        fence();
        for (uint32_t t = 0; t < 2; ++t) {
            r.load(r.b, t ? normK : normQ, 0, D);
            r.load(r.a, packed, base + t * H);
            AscendC::Mul(r.tmp, r.a, r.a, H);
            fence();

            AscendC::WholeReduceSum<float, true>(r.reduce, r.tmp, (uint64_t)64, 2 * Heads, 1, 1, 8);
            fence();
            AscendC::Gather(r.scalar, r.reduce, even, 0, Heads);
            AscendC::Gather(r.scalar[64], r.reduce, odd, 0, Heads);
            fence();
            AscendC::Add(r.scalar, r.scalar, r.scalar[64], Heads);

            fence();
            AscendC::Muls(r.scalar, r.scalar, 1.f / 128, Heads);
            fence();
            AscendC::Adds(r.scalar, r.scalar, eps, Heads);
            fence();
            AscendC::Sqrt(r.scalar, r.scalar, Heads);

            fence();
            for (uint32_t e = 0; e < Heads; ++e)
                r.scalar.SetValue(e, 1.f / r.scalar.GetValue(e));

            fence();
            AscendC::Brcb(r.reduce.template ReinterpretCast<uint32_t>(),
                          r.scalar.template ReinterpretCast<uint32_t>(), Heads / 8,
                          AscendC::BrcbRepeatParams(1, 8));
            fence();
            for (uint32_t u = 0; u < D; u += 64)
                AscendC::Mul<float, true>(r.a[u], r.a[u], r.reduce, (uint64_t)64, Heads,
                                          AscendC::BinaryRepeatParams(1, 1, 0, 16, 16, 1));
            fence();
            r.round(r.a, H);
            for (uint32_t u = 0; u < D; u += 64)
                AscendC::Mul<float, true>(r.a[u], r.a[u], r.b[u], (uint64_t)64, Heads,
                                          AscendC::BinaryRepeatParams(1, 1, 1, 16, 16, 0));
            fence();
            r.round(r.a, H);
            AscendC::Gather(r.tmp, r.a, index, 0, H);
            fence();
            for (uint32_t u = 0; u < D; u += 64) {
                AscendC::Mul<float, true>(r.tmp[u], r.tmp[u], sin[u], (uint64_t)64, Heads,
                                          AscendC::BinaryRepeatParams(1, 1, 1, 16, 16, 0));
                AscendC::Mul<float, true>(r.a[u], r.a[u], cos[u], (uint64_t)64, Heads,
                                          AscendC::BinaryRepeatParams(1, 1, 1, 16, 16, 0));
            }
            fence();
            AscendC::Add(r.a, r.a, r.tmp, H);
            fence();
            AscendC::Cast(r.staging, r.a, AscendC::RoundMode::CAST_RINT, H);
            fence();
            output.store(r.staging, i, t);
        }
    }
}
} // namespace omni::npu

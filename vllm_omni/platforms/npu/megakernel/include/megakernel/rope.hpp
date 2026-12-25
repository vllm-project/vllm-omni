// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
#pragma once

#include "megakernel/vector.hpp"
namespace omni::npu {
// Adjacent pairs, pre-expanded cos/signed sin. Two fixed 32-entry
// gather tables cover the largest supported head count.
template <uint32_t Heads> inline void plan_rope(uint32_t *indices) {
    constexpr uint32_t H = Heads * 128;
    for (uint32_t i = 0; i < H; ++i)
        indices[i] = (i ^ 1) * sizeof(float);
    for (uint32_t i = 0; i < 32; ++i) {
        indices[H + i] = i * 2 * sizeof(float);
        indices[H + 32 + i] = (i * 2 + 1) * sizeof(float);
    }
}
// Either BSND or a ready-to-send [chunk, peer, QKV, token, head, D]
// buffer. Source heads are contiguous within each peer, then each chunk.
template <uint32_t H>
CATLASS_DEVICE void write_heads(AscendC::LocalTensor<BF> src, GM_ADDR dst, GM_ADDR send, uint32_t token,
                                uint32_t side, uint32_t m, uint32_t peers, uint32_t chunks) {
    if (!peers) {
        AscendC::DataCopy(gm(dst)[token * H], src, H);
    } else {
        uint32_t width = H / (peers * chunks);
        for (uint32_t rank = 0; rank < peers; ++rank)
            for (uint32_t c = 0; c < chunks; ++c) {
                uint32_t row = ((c * peers + rank) * 3 + side) * m + token;
                AscendC::DataCopy(gm(send)[row * width], src[(rank * chunks + c) * width], width);
            }
    }
    fence();
}

// Index tables are copied from the plan once per row group. Each 128-element
// head is reduced as two 64-lane sums and the pair is added in FP32.
template <uint32_t Heads>
CATLASS_DEVICE void prepare_qkv(GM_ADDR packed, GM_ADDR normQ, GM_ADDR normK, GM_ADDR rope, GM_ADDR prefixK,
                                GM_ADDR prefixV, GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR indices,
                                uint32_t begin, uint32_t end, uint32_t p, uint32_t m, uint32_t peers,
                                uint32_t chunks, float eps = 1.e-6f) {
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
    for (uint32_t i = AscendC::GetBlockIdx(); begin == 0 && i < p; i += stride()) {
        AscendC::DataCopy(r.staging, gm(prefixK)[i * H], H);
        fence();
        AscendC::DataCopy(gm(k)[i * H], r.staging, H);
        fence();
        AscendC::DataCopy(r.staging, gm(prefixV)[i * H], H);
        fence();
        AscendC::DataCopy(gm(v)[i * H], r.staging, H);
        fence();
    }
    for (uint32_t i = begin + AscendC::GetBlockIdx(); i < end; i += stride()) {
        const uint32_t base = i * 3 * H;
        AscendC::DataCopy(r.staging, gm(packed)[base + 2 * H], H);
        fence();
        write_heads<H>(r.staging, v, q, p + i, 2, m, peers, chunks);
        AscendC::DataCopy(cos, gm<float>(rope)[i * 2 * D], D);
        AscendC::DataCopy(sin, gm<float>(rope)[i * 2 * D + D], D);
        fence();
        for (uint32_t t = 0; t < 2; ++t) {
            r.load(r.b, t ? normK : normQ, 0, D);
            // One contiguous transfer per token and Q/K side, independent heads.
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
            // Keep the scalar reciprocal to reproduce the original BF16 rounding.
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
            write_heads<H>(r.staging, t ? k : q, q, t * p + i, t, m, peers, chunks);
        }
    }
}
} // namespace omni::npu

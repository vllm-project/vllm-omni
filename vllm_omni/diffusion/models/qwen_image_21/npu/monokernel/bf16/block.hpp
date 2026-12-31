// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
#pragma once

#include "monokernel/primitives/attention.hpp"
#include "monokernel/primitives/norm.hpp"
#include "monokernel/fused/qkv_norm_rope.hpp"
#include "monokernel/fused/gate_up_swiglu.hpp"
#include "monokernel/fused/proj_residual_norm.hpp"

namespace q21 {
using namespace omni::npu;
constexpr uint32_t Heads = 32;
constexpr uint32_t H = Heads * 128;
constexpr uint32_t Expansion = 3;
constexpr uint32_t WindowRows = kGroup * CurrentArch::DrainGroups;
static_assert(WindowRows > 0);
struct Meta {
    uint32_t indices[H + 64];
    AttentionMeta attention;
};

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

struct QkvOutput {
    GlobalPtr q, k, v, prefixK, prefixV;
    uint32_t p, m, peers, chunks, start, cacheRows;

    CATLASS_DEVICE void store(AscendC::LocalTensor<BF> src, uint32_t token, uint32_t side) const {
        GM_ADDR dest = side == 0 ? q : (side == 1 ? k : v);
        // Prefill writes the same rotated K and unmodified V to the persistent
        // per-layer cache and the joint QKV buffer consumed by attention.
        if (side != 0 && start + token < cacheRows)
            AscendC::DataCopy(gm(side == 1 ? prefixK : prefixV)[(start + token) * H], src, H);
        write_heads<H>(src, dest, q, start + token + (side == 0 ? 0 : p), side, m, peers, chunks);
    }

    CATLASS_DEVICE void copy_prefix() const {
        RowOps<H> r;
        for (uint32_t i = AscendC::GetBlockIdx(); i < p; i += stride()) {
            AscendC::DataCopy(r.staging, gm(prefixK)[i * H], H);
            fence();
            AscendC::DataCopy(gm(k)[i * H], r.staging, H);
            fence();
            AscendC::DataCopy(r.staging, gm(prefixV)[i * H], H);
            fence();
            AscendC::DataCopy(gm(v)[i * H], r.staging, H);
            fence();
        }
    }
};

CATLASS_DEVICE void pre_attention(uint32_t m, uint32_t p, GM_ADDR x, GM_ADDR wQkv, GM_ADDR normQ,
                                  GM_ADDR normK, GM_ADDR scale1, GM_ADDR rope, GM_ADDR prefixK,
                                  GM_ADDR prefixV, GM_ADDR meta, GM_ADDR h, GM_ADDR q, GM_ADDR k, GM_ADDR v,
                                  bool normalized, uint32_t peers, uint32_t chunks, uint32_t cacheRows = 0) {
    GM_ADDR qkv = h + 2ULL * m * H;
    if (!normalized) {
        if constexpr (g_coreType == AscendC::AIV) {
            if (cacheRows)
                norm_scale<H>(x, scale1 + H * sizeof(BF), h, cacheRows);
            const uint64_t off = uint64_t(cacheRows) * H * sizeof(BF);
            norm_scale<H>(x + off, scale1, h + off, m - cacheRows);
        }
        from_vector();
    }
    QkvOutput output{q, k, v, prefixK, prefixV, p, m, peers, chunks, 0, cacheRows};
    if constexpr (g_coreType == AscendC::AIV) {
        if (p)
            output.copy_prefix();
    }
    for (uint32_t start = 0; start < m; start += WindowRows) {
        const uint32_t rows = m - start < WindowRows ? m - start : WindowRows;
        output.start = start;
        auto angles = rope + uint64_t(start) * 2 * 128 * sizeof(float);
        QkvNormRope<Heads, QkvOutput>{qkv, normQ, normK, angles, meta, output}.run(
            h + uint64_t(start) * H * sizeof(BF), wQkv, rows);
    }
}

CATLASS_DEVICE void post_attention(uint32_t m, GM_ADDR x, GM_ADDR attn, GM_ADDR wOut, GM_ADDR wGate,
                                   GM_ADDR wUp, GM_ADDR wDown, GM_ADDR gate1, GM_ADDR scale2, GM_ADDR gate2,
                                   GM_ADDR h, GM_ADDR y, GM_ADDR nextScale, uint32_t prefixRows = 0) {
    GM_ADDR gate = h + uint64_t(m) * H * sizeof(BF);
    for (uint32_t start = 0; start < m; start += WindowRows) {
        const uint32_t rows = m - start < WindowRows ? m - start : WindowRows;
        const uint64_t off = uint64_t(start) * H * sizeof(BF);
        GM_ADDR norm = h + off;
        GM_ADDR up = gate + uint64_t(rows) * Expansion * H * sizeof(BF);
        const uint32_t prefix = prefixRows > start ? prefixRows - start : 0;
        ProjectionResidual<H>{gate, x + off, gate1, y + off, scale2, norm, prefix}.run(attn + off, wOut, rows, H);
        GateUpSwiGLU<H, Expansion * H, H>{gate, up}.run(norm, wGate, wUp, rows);
        ProjectionResidual<H>{norm, y + off, gate2, y + off, nextScale, norm, prefix}.run(
            gate, wDown, rows, Expansion * H);
    }
}
} // namespace q21

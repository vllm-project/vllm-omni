// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
#pragma once

#include "megakernel/sync.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/kernel/basic_matmul_preload.hpp"

namespace omni::npu {
struct Bf16 {
    using Input = bfloat16_t;
    using Output = bfloat16_t;
};
struct W8A8 {
    using Input = int8_t;
    using Output = int32_t;
};

// Requires K,N multiples of 256. The vector side must call wait_for_rows()
// and drain() once per kGroup, including the last partial group.
// One sweep per projection. The preload for the first tile of the next
// group stays live across the notification to the vector cores. Gate/Up
// alternate by group so their output becomes usable at the same boundary.
template <typename Policy = Bf16>
CATLASS_DEVICE void project(GM_ADDR x, GM_ADDR w, GM_ADDR y, uint32_t m, uint32_t k, uint32_t n,
                            GM_ADDR w2 = nullptr, GM_ADDR y2 = nullptr) {
    if constexpr (g_coreType == AscendC::AIC) {
        using Input = typename Policy::Input;
        using Output = typename Policy::Output;
        using Row = layout::RowMajor;
        using Packed = layout::zN;
        using A = Gemm::GemmType<Input, Row>;
        using B = Gemm::GemmType<Input, Packed>;
        using C = Gemm::GemmType<Output, Row>;
        using Mmad = Gemm::Block::BlockMmad<Gemm::MmadAtlasA2Preload<true, false>, GemmShape<128, 256, 256>,
                                            GemmShape<128, 256, 64>, A, B, C>;
        constexpr uint32_t group = kGroup;
        Arch::Resource<Arch::AtlasA2> resource;
        Mmad mm(resource);
        Row a(m, k), c(m, n);
        Packed b = Packed::MakeLayout<Input>(k, n);
        auto xa = gm<Input>(x), wb = gm<Input>(w);
        auto yc = gm<Output>(y);
        auto w2b = gm<Input>(w2 ? w2 : w);
        auto y2c = gm<Output>(y2 ? y2 : y);
        uint32_t nx = n / 256, repeat = w2 ? 2 : 1;
        uint32_t tasks = ((m + 127) / 128) * nx;
        uint32_t perGroup = group / 128 * nx;
        uint32_t core = AscendC::GetBlockIdx();
        const uint32_t cores = AscendC::GetBlockNum();
        Gemm::Block::GemmIdentityBlockSwizzle<3, 0> schedule(GemmCoord(m, n, k), MakeCoord(128U, 256U));
        bool first = true;
        for (uint32_t row = 0, g = 0; row < m; row += group, ++g) {
            uint32_t start = g * perGroup;
            uint32_t count = (tasks - start < perGroup) ? tasks - start : perGroup;
            for (uint32_t pass = 0; pass < repeat; ++pass) {
                for (uint32_t j = core; j < count; j += cores) {
                    auto tile = schedule.GetBlockCoord(start + j);
                    auto size = schedule.GetActualBlockShape(tile);
                    bool wrap = j + cores >= count;
                    bool nextPass = wrap && pass + 1 < repeat;
                    uint32_t nextId = wrap ? (nextPass ? start : start + count) + core : start + j + cores;
                    bool hasNext = nextId < tasks;
                    auto next = schedule.GetBlockCoord(hasNext ? nextId : start + j);
                    auto ns = schedule.GetActualBlockShape(next);
                    // Each zN panel holds 32 bytes per input channel.
                    auto wNow = pass ? w2b : wb;
                    auto wNext = (wrap ? nextPass : pass != 0) ? w2b : wb;
                    auto dst = pass ? y2c : yc;
                    mm(xa[(uint64_t)tile.m() * 128 * k], a, wNow[tile.n() * 256 * k], b,
                       dst[(uint64_t)tile.m() * 128 * n + tile.n() * 256], c,
                       xa[(uint64_t)next.m() * 128 * k], wNext[next.n() * 256 * k], size, ns, first, hasNext);
                    first = false;
                }
            }
            Arch::CrossCoreBarrier<0, PIPE_FIX>();
            AscendC::CrossCoreSetFlag<2, PIPE_FIX>(7);
            drain(g, row + group < m ? row + group : m, m);
        }
    }
}
} // namespace omni::npu

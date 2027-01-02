// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
#pragma once

#include "monokernel/pipeline/sync.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"

namespace omni::npu {
struct Bf16 {
    using Input = bfloat16_t;
    using Output = bfloat16_t;
};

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
        using Mmad = CurrentArch::BlockMmad<A, B, C>;
        constexpr uint32_t bm = CurrentArch::L1Tile::M, bn = CurrentArch::L1Tile::N;
        constexpr uint32_t group = kGroup;
        Arch::Resource<typename Mmad::ArchTag> resource;
        Mmad mm(resource);
        Row a(m, k), c(m, n);
        Packed b = Packed::MakeLayout<Input>(k, n);
        auto xa = gm<Input>(x), wb = gm<Input>(w);
        auto yc = gm<Output>(y);
        auto w2b = gm<Input>(w2 ? w2 : w);
        auto y2c = gm<Output>(y2 ? y2 : y);
        uint32_t nx = n / bn, repeat = w2 ? 2 : 1;
        uint32_t tasks = ((m + bm - 1) / bm) * nx;
        uint32_t perGroup = group / bm * nx;
        uint32_t core = AscendC::GetBlockIdx();
        const uint32_t cores = AscendC::GetBlockNum();
        Gemm::Block::GemmIdentityBlockSwizzle<CurrentArch::SwizzleRows, 0> schedule(GemmCoord(m, n, k),
                                                                                   MakeCoord(bm, bn));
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
                    auto wNow = pass ? w2b : wb;
                    auto wNext = (wrap ? nextPass : pass != 0) ? w2b : wb;
                    auto dst = pass ? y2c : yc;
                    mm(xa[(uint64_t)tile.m() * bm * k], a, wNow[tile.n() * bn * k], b,
                       dst[(uint64_t)tile.m() * bm * n + tile.n() * bn], c,
                       xa[(uint64_t)next.m() * bm * k], wNext[next.n() * bn * k], size, ns, first, hasNext);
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

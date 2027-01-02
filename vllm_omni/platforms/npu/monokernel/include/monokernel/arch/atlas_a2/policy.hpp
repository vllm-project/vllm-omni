// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
#pragma once

#include "catlass/arch/resource.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/kernel/basic_matmul_preload.hpp"

namespace omni::npu {
struct AtlasA2Policy {
    using Dispatch = Catlass::Gemm::MmadAtlasA2Preload<true, false>;
    using ArchTag = Dispatch::ArchTag;
    using L1Tile = Catlass::GemmShape<128, 256, 256>;
    using L0Tile = Catlass::GemmShape<128, 256, 64>;

    template <class A, class B, class C>
    using BlockMmad = Catlass::Gemm::Block::BlockMmad<Dispatch, L1Tile, L0Tile, A, B, C>;

    static constexpr uint32_t MaxCores = 24;
    static constexpr uint32_t GroupRows = 384;
    static constexpr uint32_t DrainGroups = 12;
    static constexpr uint32_t SwizzleRows = 3;
    static constexpr bool valid_cores(uint32_t cores) { return cores == 20 || cores == MaxCores; }
    static_assert(GroupRows % (SwizzleRows * L1Tile::M) == 0);
};
} // namespace omni::npu

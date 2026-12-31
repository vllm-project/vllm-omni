// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
#pragma once

#include "monokernel/pipeline/sync.hpp"
#include "catlass/epilogue/block/block_epilogue.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"

namespace omni::npu {
struct AttentionMeta {
    uint32_t qLen, kvLen;
};

namespace dense_fa {
// The A2 FAI blocks accumulate four 128-column K/V tiles per online softmax.
constexpr uint32_t kTile = 128;
constexpr uint32_t kTilesPerGroup = 4;
constexpr uint32_t kColumns = kTilesPerGroup * kTile;
// QK(i) and softmax(i) run ahead of PV(i - 2) and rescale(i - 2).
// Keep all three scores, probabilities and partial outputs live until consumed.
constexpr uint32_t kLead = 2;
constexpr uint32_t kSlots = kLead + 1;
constexpr uint32_t kScores = kTile * kColumns;
constexpr uint32_t kOutput = kTile * kTile;
constexpr uint32_t kBuffers = CurrentArch::MaxCores * kSlots;
constexpr uint64_t kScoreBytes = kBuffers * kScores * sizeof(float);
constexpr uint64_t kProbBytes = kBuffers * kScores * sizeof(BF);
constexpr uint64_t kOutputBytes = kBuffers * kOutput * sizeof(float);

CATLASS_DEVICE uint32_t extent(uint32_t tile, uint32_t remaining) {
    return remaining < tile ? remaining : tile;
}

using Shape = GemmShape<kTile, kTile, kTile>;
using Row = layout::RowMajor;
using Data = Gemm::GemmType<BF, Row>;
using Key = Gemm::GemmType<BF, layout::ColumnMajor>;
using Acc = Gemm::GemmType<float, Row>;
using QK = Gemm::Block::BlockMmad<Gemm::MmadAtlasA2FAIQK<false, false>, Shape, Shape, Data, Key, Acc>;
using PV = Gemm::Block::BlockMmad<Gemm::MmadAtlasA2FAIPV<false, false>, Shape, Shape, Data, Data, Acc>;
using Softmax = Epilogue::Block::BlockEpilogue<Epilogue::EpilogueAtlasA2OnlineSoftmax, Data, Acc, Data>;
using Rescale = Epilogue::Block::BlockEpilogue<Epilogue::EpilogueAtlasA2RescaleO, Data, Acc, Acc>;
static_assert(QK::UNIT_BLOCK_STACK_NUM == kTilesPerGroup && PV::UNIT_BLOCK_STACK_NUM == kTilesPerGroup);

using Event = AscendC::HardEvent;
template <Event E, uint32_t Count, bool Init>
CATLASS_DEVICE void events() {
    for (uint32_t i = 0; i < Count; ++i) {
        if constexpr (Init)
            AscendC::SetFlag<E>(i);
        else
            AscendC::WaitFlag<E>(i);
    }
}

// Prime and drain the producer slots used by the CATLASS FAI blocks.
template <bool Init>
CATLASS_DEVICE void pipeline_events() {
    if constexpr (g_coreType == AscendC::AIC) {
        events<Event::M_MTE1, 4, Init>();
        events<Event::FIX_M, 2, Init>();
        events<Event::MTE1_MTE2, 6, Init>();
    } else {
        events<Event::MTE3_V, 2, Init>();
        events<Event::V_MTE2, 4, Init>();
    }
}
} // namespace dense_fa

inline uint64_t plan_attention(AttentionMeta &meta, uint32_t m, uint32_t p) {
    meta = {m, m + p};
    return dense_fa::kScoreBytes + dense_fa::kProbBytes + dense_fa::kOutputBytes;
}

// Unmasked BSND with one sequence, equal head counts and head dimension 128.
// The prefix is already contiguous with target K/V, so no page lookup is needed.
template <uint32_t Heads>
CATLASS_DEVICE void flash_attention(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR out, GM_ADDR meta, GM_ADDR tmp) {
    using namespace dense_fa;
    static_assert(Heads > 0);
    constexpr uint32_t pitch = Heads * kTile;
    auto lengths = reinterpret_cast<__gm__ AttentionMeta *>(meta);
    uint32_t m = lengths->qLen, kv = lengths->kvLen;
    uint32_t pages = (kv + kTile - 1) / kTile;
    const uint32_t groups = (kv + kColumns - 1) / kColumns;
    const uint32_t tasks = ((m + kTile - 1) / kTile) * Heads;
    const uint32_t core = g_coreType == AscendC::AIC ? AscendC::GetBlockIdx()
                                                     : AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
    auto scores = gm<float>(tmp)[core * kSlots * kScores];
    auto probs = gm(tmp + kScoreBytes)[core * kSlots * kScores];
    auto partial = gm<float>(tmp + kScoreBytes + kProbBytes)[core * kSlots * kOutput];
    Arch::Resource<CurrentArch::ArchTag> resource;
    Arch::CrossCoreFlag qkReady{1}, softmaxReady{2}, pvReady{3};
    pipeline_events<true>();
    if constexpr (g_coreType == AscendC::AIC) {
        QK qk(resource);
        PV pv(resource, QK::L1A_SIZE + 2 * QK::L1B_SIZE);
        AscendC::GlobalTensor<int32_t> unusedTable;
        uint32_t pageSize = kTile, single = 1, heads = Heads;
        for (uint32_t task = core; task < tasks; task += AscendC::GetBlockNum()) {
            const uint32_t first = task / Heads * kTile, head = task % Heads * kTile;
            const uint32_t rows = extent(kTile, m - first);
            auto query = gm(q)[first * pitch + head];
            qk.loadQGM(query, Row(rows, kTile), rows, single, heads);
            for (uint32_t i = 0; i < groups + kLead; ++i) {
                if (i < groups) {
                    uint32_t page = i * kTilesPerGroup;
                    const uint32_t cols = extent(kColumns, kv - i * kColumns);
                    qk(query, gm(k)[head], scores[i % kSlots * kScores], unusedTable, Row(rows, kTile),
                       layout::ColumnMajor(pitch, kColumns), GemmCoord(rows, cols, kTile), page, pages, pageSize,
                       kv, pitch);
                    Arch::CrossCoreSetFlag<2, PIPE_FIX>(qkReady);
                }
                if (i >= kLead) {
                    const uint32_t j = i - kLead, slot = j % kSlots;
                    uint32_t page = j * kTilesPerGroup;
                    const uint32_t cols = extent(kColumns, kv - j * kColumns);
                    // PV waits for softmaxReady internally, after staging V.
                    pv(probs[slot * kScores], gm(v)[head], partial[slot * kOutput], unusedTable, Row(rows, kColumns),
                       Row(kColumns, pitch), GemmCoord(rows, kTile, cols), page, pages, pageSize, kv, pitch,
                       softmaxReady);
                    Arch::CrossCoreSetFlag<2, PIPE_FIX>(pvReady);
                }
            }
        }
    } else {
        Softmax softmax(resource, 0.08838834764831845f); // 1 / sqrt(128)
        Rescale rescale(resource);
        for (uint32_t task = core; task < tasks; task += AscendC::GetBlockNum()) {
            const uint32_t first = task / Heads * kTile, head = task % Heads * kTile;
            const uint32_t rows = extent(kTile, m - first);
            auto dst = gm(out)[first * pitch + head];
            for (uint32_t i = 0; i < groups + kLead; ++i) {
                if (i < groups) {
                    const uint32_t cols = extent(kColumns, kv - i * kColumns), slot = i % kSlots;
                    Row layout(rows, cols, kColumns);
                    Arch::CrossCoreWaitFlag(qkReady);
                    softmax(probs[slot * kScores], scores[slot * kScores], layout, layout,
                            GemmCoord(rows, cols, kTile), i == 0, rows, 1, slot);
                    Arch::CrossCoreSetFlag<2, PIPE_MTE3>(softmaxReady);
                }
                if (i >= kLead) {
                    const uint32_t j = i - kLead, slot = j % kSlots;
                    const uint32_t cols = extent(kColumns, kv - j * kColumns);
                    Arch::CrossCoreWaitFlag(pvReady);
                    rescale(dst, partial[slot * kOutput], Row(m, pitch), Row(rows, kTile),
                            GemmCoord(rows, kTile, cols), rows, 1, j == 0, j + 1 == groups, slot);
                }
            }
        }
    }
    pipeline_events<false>();
}
} // namespace omni::npu

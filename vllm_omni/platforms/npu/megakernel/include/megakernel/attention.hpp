// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
#pragma once

#include "megakernel/sync.hpp"

// CATLASS 41bf90d exposes the device implementation in example 23. Adapt
// its entry point to a device function so FA runs inside the same launch.
#pragma push_macro("CATLASS_GLOBAL")
#undef CATLASS_GLOBAL
#define CATLASS_GLOBAL CATLASS_DEVICE
#include "fai_kernel.cpp"
#pragma pop_macro("CATLASS_GLOBAL")

namespace omni::npu {
// One batch, BSND, equal Q/KV heads, contiguous 128-token pages.
// The example's BF16 kernel and workspace tiling specialize head_dim=128.
constexpr uint64_t kFAUnit = kMaxCores * WORKSPACE_BLOCK_SIZE_DB * 3ULL;
struct AttentionMeta {
    FATilingData fa;
    int64_t qLen, kvLen;
};
inline constexpr uint32_t page_count(uint32_t kvLen) { return (kvLen + 127) / 128; }

template <uint32_t Heads>
inline uint64_t plan_attention(AttentionMeta &data, int32_t *table, uint32_t m, uint32_t p) {
    static_assert(Heads > 0);
    const uint32_t pages = page_count(m + p);
    data = {};
    data.qLen = m;
    data.kvLen = m + p;
    auto &fa = data.fa;
    fa.numHeads = fa.kvHeads = Heads;
    fa.embeddingSize = fa.blockSize = 128;
    fa.batch = 1;
    fa.maxKvSeqlen = m + p;
    fa.numBlocks = fa.maxNumBlocksPerBatch = pages;
    fa.firstBatchTaskNum = fa.totalTaskNum = ((m + 127) / 128) * Heads;
    fa.scaleValue = 0.08838834764831845f;
    fa.mm1OutSize = fa.mm2OutSize = fa.UpdateSize = 4 * kFAUnit;
    fa.smOnlineOutSize = 2 * kFAUnit;
    fa.workSpaceSize = 14 * kFAUnit;
    for (uint32_t i = 0; i < pages; ++i)
        table[i] = i;
    return fa.workSpaceSize;
}

CATLASS_DEVICE void flash_attention(uint64_t ffts, GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR h, GM_ADDR meta,
                                    GM_ADDR table, GM_ADDR faTmp) {
    FAInferBf16(ffts, q, k, v, nullptr, table, h, meta + offsetof(AttentionMeta, qLen),
                meta + offsetof(AttentionMeta, kvLen), faTmp, faTmp + 4 * kFAUnit, faTmp + 6 * kFAUnit,
                faTmp + 10 * kFAUnit, meta + offsetof(AttentionMeta, fa));
}
} // namespace omni::npu

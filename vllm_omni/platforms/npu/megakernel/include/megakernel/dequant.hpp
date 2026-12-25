// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
#pragma once

#include "megakernel/sync.hpp"

namespace omni::npu {
// Symmetric W8A8. Accumulate in INT32, then apply the two FP32 scales
// outside the K reduction. Block-scaled formats require a different MMAD.
CATLASS_DEVICE void dequantize_rows(GM_ADDR acc, GM_ADDR xScale, GM_ADDR wScale, GM_ADDR y, uint32_t begin,
                                    uint32_t end, uint32_t n) {
    Arch::Resource<Arch::AtlasA2> mem;
    auto sums = mem.ubBuf.GetBufferByByte<int32_t>(0);
    auto weight = mem.ubBuf.GetBufferByByte<float>(8192);
    auto tmp = mem.ubBuf.GetBufferByByte<float>(16384);
    auto out = mem.ubBuf.GetBufferByByte<BF>(24576);
    for (uint32_t col = 0; col < n; col += 2048) {
        uint32_t width = (n - col < 2048) ? n - col : 2048;
        AscendC::DataCopy(weight, gm<float>(wScale)[col], width);
        fence();
        for (uint32_t row = begin + AscendC::GetBlockIdx(); row < end; row += stride()) {
            uint64_t offset = (uint64_t)row * n + col;
            float scale = gm<float>(xScale).GetValue(row);
            AscendC::DataCopy(sums, gm<int32_t>(acc)[offset], width);
            fence();
            AscendC::Cast(tmp, sums, AscendC::RoundMode::CAST_NONE, width);
            fence();
            AscendC::Muls(tmp, tmp, scale, width);
            fence();
            AscendC::Mul(tmp, tmp, weight, width);
            fence();
            AscendC::Cast(out, tmp, AscendC::RoundMode::CAST_RINT, width);
            fence();
            AscendC::DataCopy(gm(y)[offset], out, width);
            fence();
        }
    }
}
} // namespace omni::npu

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
#pragma once

#include "monokernel/primitives/gemm.hpp"

namespace omni::npu {
// project() publishes one flag per completed row group, after both projections
// for a paired GEMM. All AIVs consume every flag, including a partial last group.
// Keep the matching drain on both sides before the shared scratch is reused.
template <class Consumer>
CATLASS_DEVICE void gemm_vector(GM_ADDR x, GM_ADDR w, GM_ADDR dst, uint32_t m, uint32_t k, uint32_t n,
                               const Consumer &consume, GM_ADDR w2 = nullptr, GM_ADDR dst2 = nullptr) {
    if constexpr (g_coreType == AscendC::AIC) {
        project(x, w, dst, m, k, n, w2, dst2);
    } else {
        for (uint32_t begin = 0; begin < m; begin += kGroup) {
            const uint32_t end = begin + kGroup < m ? begin + kGroup : m;
            wait_for_rows();
            consume(begin, end);
            drain(begin / kGroup, end, m);
        }
    }
}
} // namespace omni::npu

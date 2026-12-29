// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
#pragma once

#include "monokernel/pipeline/gemm_vector.hpp"
#include "monokernel/primitives/rope.hpp"

namespace omni::npu {
template <uint32_t Heads, class Output> struct QkvNormRope {
    GlobalPtr packed, normQ, normK, rope, indices;
    Output output;

    CATLASS_DEVICE void operator()(uint32_t begin, uint32_t end) const {
        prepare_qkv<Heads>(packed, normQ, normK, rope, indices, begin, end, output);
    }

    CATLASS_DEVICE void run(GM_ADDR x, GM_ADDR weight, uint32_t m) const {
        constexpr uint32_t hidden = Heads * 128;
        gemm_vector(x, weight, packed, m, hidden, 3 * hidden, *this);
    }
};
} // namespace omni::npu

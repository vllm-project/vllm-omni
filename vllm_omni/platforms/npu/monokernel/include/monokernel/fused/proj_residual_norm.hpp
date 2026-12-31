// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
#pragma once

#include "monokernel/pipeline/gemm_vector.hpp"
#include "monokernel/primitives/residual.hpp"

namespace omni::npu {
template <uint32_t Hidden, bool Center = true> struct ProjectionResidual {
    GlobalPtr proj, residual, gate, y, scale, norm;
    // Optional second modulation row for the leading tokens in this window.
    uint32_t prefixRows = 0;

    CATLASS_DEVICE void apply(uint32_t begin, uint32_t end, uint32_t row) const {
        const uint64_t off = sizeof(BF) * uint64_t(begin) * Hidden;
        const uint32_t mod = row * Hidden * sizeof(BF);
        add_residual<Hidden, Center>(residual + off, proj + off, gate + mod, y + off, end - begin,
                                     scale ? scale + mod : nullptr, norm ? norm + off : nullptr);
    }

    CATLASS_DEVICE void operator()(uint32_t begin, uint32_t end) const {
        if (begin < prefixRows) {
            const uint32_t split = prefixRows < end ? prefixRows : end;
            apply(begin, split, 1);
            begin = split;
        }
        if (begin < end)
            apply(begin, end, 0);
    }

    CATLASS_DEVICE void run(GM_ADDR x, GM_ADDR weight, uint32_t m, uint32_t k) const {
        gemm_vector(x, weight, proj, m, k, Hidden, *this);
    }
};
} // namespace omni::npu

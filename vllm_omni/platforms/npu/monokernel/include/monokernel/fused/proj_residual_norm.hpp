// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
#pragma once

#include "monokernel/pipeline/gemm_vector.hpp"
#include "monokernel/primitives/residual.hpp"

namespace omni::npu {
// Both attention output and FFN down projections can optionally emit
// a normalized tensor for the next projection. The residual can alias y.
template <uint32_t Hidden, bool Center = true> struct ProjectionResidual {
    GlobalPtr proj, residual, gate, y, scale, norm;

    CATLASS_DEVICE void operator()(uint32_t begin, uint32_t end) const {
        const uint64_t off = sizeof(BF) * uint64_t(begin) * Hidden;
        add_residual<Hidden, Center>(residual + off, proj + off, gate, y + off, end - begin,
                                     scale, norm ? norm + off : nullptr);
    }

    CATLASS_DEVICE void run(GM_ADDR x, GM_ADDR weight, uint32_t m, uint32_t k) const {
        gemm_vector(x, weight, proj, m, k, Hidden, *this);
    }
};
} // namespace omni::npu

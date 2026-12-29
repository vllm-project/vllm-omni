// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
#pragma once

#include "monokernel/pipeline/gemm_vector.hpp"
#include "monokernel/primitives/swiglu.hpp"

namespace omni::npu {
// Tile divides the intermediate width, independently of the hidden size.
// Gate is overwritten by SiLU(gate) * up after both panels are ready.
template <uint32_t Hidden, uint32_t Width, uint32_t Tile> struct GateUpSwiGLU {
    GlobalPtr gate, up;

    CATLASS_DEVICE void operator()(uint32_t begin, uint32_t end) const {
        const uint64_t offset = sizeof(BF) * uint64_t(begin) * Width;
        swiglu<Tile, Width>(gate + offset, up + offset, end - begin);
    }

    CATLASS_DEVICE void run(GM_ADDR x, GM_ADDR wGate, GM_ADDR wUp, uint32_t m) const {
        static_assert(Hidden % 256 == 0 && Width % 256 == 0);
        gemm_vector(x, wGate, gate, m, Hidden, Width, *this, wUp, up);
    }
};
} // namespace omni::npu

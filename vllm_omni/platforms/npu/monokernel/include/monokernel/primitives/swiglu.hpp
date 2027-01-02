// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
#pragma once

#include "monokernel/primitives/vector.hpp"

namespace omni::npu {
template <uint32_t H, uint32_t Width> CATLASS_DEVICE void swiglu(GM_ADDR gate, GM_ADDR up, uint32_t m) {
    static_assert(Width % H == 0);
    RowOps<H> r;
    for (uint32_t i = AscendC::GetBlockIdx(); i < m * (Width / H); i += stride()) {
        r.load(r.a, gate, i * H);
        r.load(r.b, up, i * H);
        AscendC::Muls(r.tmp, r.a, -1.f, H);
        fence();
        AscendC::Exp(r.tmp, r.tmp, H);
        fence();
        AscendC::Adds(r.tmp, r.tmp, 1.f, H);
        fence();
        AscendC::Div(r.a, r.a, r.tmp, H);
        fence();
        r.round(r.a, H);
        AscendC::Mul(r.a, r.a, r.b, H);
        fence();
        r.store(gate, i * H, r.a);
    }
}
} // namespace omni::npu

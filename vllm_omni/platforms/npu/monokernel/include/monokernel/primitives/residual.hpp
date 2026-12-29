// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
#pragma once

#include "monokernel/primitives/vector.hpp"

namespace omni::npu {
template <uint32_t H, bool Center = true>
CATLASS_DEVICE void add_residual(GM_ADDR x, GM_ADDR delta, GM_ADDR gate, GM_ADDR y, uint32_t m,
                                 GM_ADDR scale = nullptr, GM_ADDR norm = nullptr, float eps = 1.e-6f) {
    RowOps<H> r;
    auto coeff = r.mem.ubBuf.template GetBufferByByte<float>(24 * H);
    if (scale)
        r.load(coeff, scale, 0);
    r.load(r.b, gate, 0);
    for (uint32_t i = AscendC::GetBlockIdx(); i < m; i += stride()) {
        r.load(r.a, delta, i * H);
        AscendC::Mul(r.a, r.a, r.b, H);
        fence();
        r.round(r.a, H);
        r.load(r.tmp, x, i * H);
        AscendC::Add(r.a, r.a, r.tmp, H);
        fence();
        r.store(y, i * H, r.a);
        if (scale) {
            AscendC::Cast(r.a, r.staging, AscendC::RoundMode::CAST_NONE, H);
            fence();
            r.normalize(H, Center, eps);
            AscendC::Mul(r.a, r.a, coeff, H);
            fence();
            r.store(norm, i * H, r.a);
        }
    }
}
} // namespace omni::npu

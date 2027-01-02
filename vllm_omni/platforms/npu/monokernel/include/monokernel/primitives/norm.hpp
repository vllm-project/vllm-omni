// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
#pragma once

#include "monokernel/primitives/vector.hpp"

namespace omni::npu {
template <uint32_t H, bool Center = true>
CATLASS_DEVICE void norm_scale(GM_ADDR x, GM_ADDR scale, GM_ADDR y, uint32_t m, float eps = 1.e-6f) {
    RowOps<H> r;
    r.load(r.b, scale, 0);
    for (uint32_t i = AscendC::GetBlockIdx(); i < m; i += stride()) {
        r.load(r.a, x, i * H);
        r.normalize(H, Center, eps);
        AscendC::Mul(r.a, r.a, r.b, H);
        fence();
        r.store(y, i * H, r.a);
    }
}
} // namespace omni::npu

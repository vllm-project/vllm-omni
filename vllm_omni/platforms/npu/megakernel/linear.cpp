// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

#include "megakernel/gemm.hpp"
#include "megakernel/dequant.hpp"

namespace omni::npu {
// A standalone projection for callers without a fused block. Both entry
// points use the same tiled GEMM and completion protocol as fused callers.
template <typename Policy>
CATLASS_GLOBAL void linear(uint64_t ffts, uint32_t m, uint32_t k, uint32_t n, GM_ADDR x, GM_ADDR w,
                           GM_ADDR out, GM_ADDR acc, GM_ADDR xScale, GM_ADDR wScale) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSyncBaseAddr(ffts);
    project<Policy>(x, w, acc, m, k, n);
    if constexpr (g_coreType == AscendC::AIV) {
        for (uint32_t i = 0; i < m; i += kGroup) {
            uint32_t end = (m - i < kGroup) ? m : i + kGroup;
            wait_for_rows();
            if constexpr (std::is_same_v<Policy, W8A8>) {
                dequantize_rows(acc, xScale, wScale, out, i, end, n);
            }
            drain(i / kGroup, end, m);
        }
    }
}

extern "C" int omni_linear_v2(void *stream, uint32_t cores, uint32_t m, uint32_t k, uint32_t n, uint8_t **a) {
    if (!valid_cores(cores) || !m || !k || !n || k % 256 || n % 256 || !a || !a[0] || !a[1] || !a[2])
        return -1;
    uint64_t addr = 0;
    uint32_t len = 0;
    int status = rtGetC2cCtrlAddr(&addr, &len);
    if (status != 0)
        return status;
    if (a[3] && a[4] && a[5] && k <= 131071) {
        linear<W8A8><<<cores, nullptr, stream>>>(addr, m, k, n, a[0], a[1], a[2], a[3], a[4], a[5]);
    } else if (!a[3] && !a[4] && !a[5]) {
        linear<Bf16><<<cores, nullptr, stream>>>(addr, m, k, n, a[0], a[1], a[2], a[2], nullptr, nullptr);
    } else {
        return -1;
    }
    return 0;
}
} // namespace omni::npu

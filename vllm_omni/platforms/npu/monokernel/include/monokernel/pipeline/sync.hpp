// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
#pragma once

#include "catlass/catlass.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "kernel_operator.h"

extern "C" int rtGetC2cCtrlAddr(uint64_t *, uint32_t *);

namespace omni::npu {
using namespace Catlass;
using F32 = AscendC::LocalTensor<float>;
using BF = bfloat16_t;
using GlobalPtr = GM_ADDR;

template <typename T = BF> CATLASS_DEVICE AscendC::GlobalTensor<T> gm(GM_ADDR addr) {
    AscendC::GlobalTensor<T> t;
    t.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(addr));
    return t;
}

CATLASS_DEVICE void fence() { AscendC::PipeBarrier<PIPE_ALL>(); }
CATLASS_DEVICE uint32_t stride() { return AscendC::GetBlockNum() * AscendC::GetSubBlockNum(); }

CATLASS_DEVICE void from_vector() {
    AscendC::PipeBarrier<PIPE_ALL>();
    if constexpr (g_coreType == AscendC::AIV) {
        Arch::CrossCoreBarrier<0, PIPE_MTE3>();
        AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(6);
    } else {
        AscendC::CrossCoreWaitFlag(6);
    }
}

constexpr uint32_t kMaxCores = 24;
inline constexpr bool valid_cores(uint32_t cores) { return cores == 20 || cores == kMaxCores; }
constexpr uint32_t kGroup = 384;
static_assert(kGroup % (3 * 128) == 0);

CATLASS_DEVICE void drain(uint32_t index, uint32_t end, uint32_t m) {
    if (end == m || index % 12 == 11)
        from_vector();
}

CATLASS_DEVICE void wait_for_rows() { AscendC::CrossCoreWaitFlag(7); }
} // namespace omni::npu

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif
#include <limits>
#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"

namespace H3Ffn {
using namespace Catlass;
using Tag = Arch::AtlasA2;
using E = bfloat16_t;
constexpr uint32_t K = 5376, OUT = 7168, T = 128, PAIR = 2*T;
constexpr uint32_t SLOTS = 3, CORES = 20;
using Scheduler = Gemm::Block::GemmIdentityBlockSwizzle<3, 0>;
using Matmul = Gemm::Block::BlockMmad<
    Gemm::MmadAtlasA2Pingpong<true>, GemmShape<T,PAIR,256>, GemmShape<T,PAIR,64>,
    Gemm::GemmType<E,layout::RowMajor>, Gemm::GemmType<E,layout::nZ>,
    Gemm::GemmType<E,layout::RowMajor>>;
static_assert(std::is_same_v<typename Matmul::ElementAccumulator, float>);
static_assert(K % 256 == 0);

#ifdef __DAV_C220_VEC__
struct Activate {
    AscendC::LocalTensor<E> gate, up, result;
    AscendC::LocalTensor<float> x, y, tmp;
    static constexpr uint32_t L = (T/2)*T;
    static_assert(18 * L <= Tag::UB_SIZE);
    __aicore__ inline Activate(Arch::Resource<Tag> &res) {
        gate   = res.ubBuf.template GetBufferByByte<E>(0);
        up     = res.ubBuf.template GetBufferByByte<E>(2*L);
        result = res.ubBuf.template GetBufferByByte<E>(4*L);
        x      = res.ubBuf.template GetBufferByByte<float>(6*L);
        y      = res.ubBuf.template GetBufferByByte<float>(10*L);
        tmp    = res.ubBuf.template GetBufferByByte<float>(14*L);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }
    __aicore__ inline void apply(AscendC::GlobalTensor<E> src, uint32_t pitch, uint32_t gap,
                                AscendC::GlobalTensor<E> dst, uint32_t rows,
                                Arch::CrossCoreFlag &retired, bool acknowledge) {
        using namespace AscendC;
        uint32_t len = rows*T;
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        DataCopyParams read(rows,T/16,(pitch-T)/16,0);
        DataCopy(gate, src, read);
        DataCopy(up, src[gap], read);
        if (acknowledge) {
            Arch::CrossCoreSetFlag<0x2, PIPE_MTE2>(retired);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Cast(x, gate, RoundMode::CAST_NONE, len);
        Cast(y, up, RoundMode::CAST_NONE, len);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        PipeBarrier<PIPE_V>();
        Muls(tmp, x, -1.0f, len);
        PipeBarrier<PIPE_V>();
        Exp(tmp, tmp, len);
        PipeBarrier<PIPE_V>();
        Adds(tmp, tmp, 1.0f, len);
        PipeBarrier<PIPE_V>();
        Div(x, x, tmp, len);
        PipeBarrier<PIPE_V>();
        Mul(x, x, y, len);
        PipeBarrier<PIPE_V>();
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        Cast(result, x, RoundMode::CAST_RINT, len);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(dst, result, DataCopyParams(rows,T/16,0,(OUT-T)/16));
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
    __aicore__ inline void drain() {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }
};
#endif

__global__ __aicore__ void mix(uint64_t ctrl, GM_ADDR input, GM_ADDR w, GM_ADDR prefix,
                              GM_ADDR ring, GM_ADDR output, uint32_t m, uint32_t cut) {
    AscendC::SetSyncBaseAddr(ctrl);
    Arch::Resource<Tag> res;
    Arch::CrossCoreFlag produced(0), retired(1);
    const uint32_t width = 2*(OUT-cut);
    Scheduler sched(GemmCoord{m,width,K}, MakeCoord(T,PAIR));
    const uint32_t total = sched.GetCoreLoops();
    AscendC::GlobalTensor<E> scratch;
    scratch.SetGlobalBuffer((__gm__ E*)ring);
#ifdef __DAV_C220_CUBE__
    const uint32_t core = AscendC::GetBlockIdx();
    AscendC::GlobalTensor<E> a,b;
    a.SetGlobalBuffer((__gm__ E*)input);
    b.SetGlobalBuffer((__gm__ E*)w);
    layout::RowMajor la(m,K), lc(T,PAIR);
    auto lb = layout::nZ::MakeLayout<E>(K,width);
    Matmul mm(res);
    for (uint32_t idx=core, tick=0; idx<total; idx+=CORES,++tick) {
        auto tile = sched.GetBlockCoord(idx);
        auto extent = sched.GetActualBlockShape(tile);
        const uint32_t slot = (core*SLOTS + tick%SLOTS)*T*PAIR;
        const auto boff = lb.GetOffset(MatrixCoord{0U,tile.n()*PAIR});
        if (tick>=SLOTS) Arch::CrossCoreWaitFlag(retired);
        mm(a[tile.m()*T*K],la,b[boff],lb,scratch[slot],lc,extent);
        Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(produced);
    }
#endif
#ifdef __DAV_C220_VEC__
    const uint32_t core = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
    const uint32_t lane = AscendC::GetSubBlockIdx();
    AscendC::GlobalTensor<E> head,z;
    head.SetGlobalBuffer((__gm__ E*)prefix);
    z.SetGlobalBuffer((__gm__ E*)output);
    Activate act(res);
    const uint32_t headN = cut/T;
    const uint32_t headTasks = ((m+T-1)/T)*headN;
    const uint32_t interval = total/headTasks > 0 ? total/headTasks : 1;
    uint32_t headIdx = core, tick = 0;
    for (uint32_t idx=core; idx<total || headIdx<headTasks; idx+=CORES, ++tick) {
        if (headIdx<headTasks && (idx>=total || tick%interval == 0)) {
            const uint32_t row = (headIdx/headN)*T;
            const uint32_t col = (headIdx%headN)*T;
            const uint32_t count = (m-row < T ? m-row : T)/2;
            const uint32_t first = row+lane*count;
            act.apply(head[first*2*cut+col], 2*cut, cut, z[first*OUT+col], count, retired, false);
            headIdx += CORES;
        }
        if (idx<total) {
            auto tile = sched.GetBlockCoord(idx);
            const uint32_t count = sched.GetActualBlockShape(tile).m()/2;
            const uint32_t first = tile.m()*T + lane*count;
            const uint32_t slot = (core*SLOTS + tick%SLOTS)*T*PAIR;
            Arch::CrossCoreWaitFlag(produced);
            act.apply(scratch[slot+lane*count*PAIR],PAIR,T,z[first*OUT+cut+tile.n()*T],
                      count,retired,idx+SLOTS*CORES<total);
        }
    }
    act.drain();
#endif
    AscendC::PipeBarrier<PIPE_ALL>();
}
}

extern "C" __attribute__((visibility("default"))) void h3_fc1_swiglu(
        uint64_t ctrl, void *stream, uint8_t *gathered, uint8_t *weight, uint8_t *head,
        uint8_t *ring, uint8_t *z, uint32_t m, uint32_t cut) {
    H3Ffn::mix<<<H3Ffn::CORES,nullptr,stream>>>(ctrl,gathered,weight,head,ring,z,m,cut);
}

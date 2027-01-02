// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

#ifndef VLLM_OMNI_MINIMAX_H3_A3_SYNC_PIPE_H_
#define VLLM_OMNI_MINIMAX_H3_A3_SYNC_PIPE_H_

#include <cstdint>
#include <cce_aicore_intrinsics.h>

namespace minimax_h3 {
namespace ascend_a3 {
namespace cce {

// Compile-time encoded FFTS+ cross-core sync message for dav-2201.
// mode = 0: all AIC/AIV across chip; mode = 2: paired 1:2 AIC<->AIV group.
__aicore__ constexpr uint16_t MakeFftsMsg(uint16_t mode, uint16_t flag_id) {
    return static_cast<uint16_t>(0x1u | ((mode & 0x3u) << 4) | ((flag_id & 0xfu) << 8));
}

// Lightweight RAII/static wrapper for intra-core pipe event flags.
template <pipe_t SrcPipe, pipe_t DstPipe>
struct PipeEvent {
    __aicore__ static inline void Signal(event_t eid) {
        set_flag(SrcPipe, DstPipe, eid);
    }
    __aicore__ static inline void Wait(event_t eid) {
        wait_flag(SrcPipe, DstPipe, eid);
    }
};

// 1:2 AIC <-> AIV intra-group synchronization built on FFTS+ hardware flags.
struct FftsGroupSync {
    static constexpr uint16_t kGroupMode = 0x2u;

    __aicore__ static inline void Init(uint64_t ffts_base_addr) {
        set_ffts_base_addr(ffts_base_addr);
    }

    // AIC signals both paired AIV sub-cores after `Pipe` finishes.
#ifdef __DAV_CUBE__
    template <pipe_t Pipe = PIPE_FIX>
    __aicore__ static inline void AicNotifyAiv(uint16_t flag_id) {
        ffts_cross_core_sync(Pipe, MakeFftsMsg(kGroupMode, flag_id));
    }
#endif

    // Each AIV waits for its paired AIC's notification.
    __aicore__ static inline void AivWaitAic(uint16_t flag_id) {
        wait_flag_dev(flag_id);
    }

    // Each AIV signals its paired AIC after `Pipe` finishes consuming the buffer.
#ifdef __DAV_VEC__
    template <pipe_t Pipe = PIPE_MTE2>
    __aicore__ static inline void AivNotifyAic(uint16_t flag_id) {
        ffts_cross_core_sync(Pipe, MakeFftsMsg(kGroupMode, flag_id));
    }
#endif

    // AIC waits until BOTH paired AIV sub-cores have signaled `flag_id`.
    // In dav-2201 FFTS+ mode=2 (1:2 group), hardware reduces both AIV signals into ONE flag event.
    __aicore__ static inline void AicWaitBothAiv(uint16_t flag_id) {
        wait_flag_dev(flag_id);
    }
};

// N-slot ring buffer protocol between 1 AIC producer and 2 AIV consumers.
// Uses hardware FFTS flags [AicReadyBase .. AicReadyBase + NumSlots - 1]
// and [AivDoneBase .. AivDoneBase + NumSlots - 1].
template <int32_t NumSlots, uint16_t AicReadyBase = 0u, uint16_t AivDoneBase = 4u>
struct RingSlotSync {
    static_assert(NumSlots >= 1 && NumSlots <= 4, "RingSlotSync supports 1..4 slots");
    static_assert(AicReadyBase + NumSlots <= 16 && AivDoneBase + NumSlots <= 16,
                  "FFTS flag IDs must be in [0, 15]");

    // AIC side: before writing `step_idx` into `slot = step_idx % NumSlots`,
    // wait for both AIVs to finish reading the previous occupant of `slot`.
    __aicore__ static inline void AicAcquireSlot(int32_t step_idx) {
        if (step_idx >= NumSlots) {
            int32_t slot = step_idx % NumSlots;
            FftsGroupSync::AicWaitBothAiv(static_cast<uint16_t>(AivDoneBase + slot));
        }
    }

    // AIC side: notify both AIVs once PIPE_FIX has flushed `slot` to GM/L2.
#ifdef __DAV_CUBE__
    __aicore__ static inline void AicReleaseSlot(int32_t step_idx) {
        int32_t slot = step_idx % NumSlots;
        FftsGroupSync::AicNotifyAiv<PIPE_FIX>(static_cast<uint16_t>(AicReadyBase + slot));
    }
#endif

    // AIV side: wait for AIC to publish `slot = step_idx % NumSlots`.
    __aicore__ static inline void AivAcquireSlot(int32_t step_idx) {
        int32_t slot = step_idx % NumSlots;
        FftsGroupSync::AivWaitAic(static_cast<uint16_t>(AicReadyBase + slot));
    }

    // AIV side: notify AIC once PIPE_MTE2 has finished reading `slot` into UB.
#ifdef __DAV_VEC__
    __aicore__ static inline void AivReleaseSlot(int32_t step_idx) {
        int32_t slot = step_idx % NumSlots;
        FftsGroupSync::AivNotifyAic<PIPE_MTE2>(static_cast<uint16_t>(AivDoneBase + slot));
    }
#endif

    // AIC side: drain any trailing in-flight AIV notifications before kernel exit
    // so FFTS flag counters return cleanly to zero for subsequent kernel launches.
    __aicore__ static inline void AicDrain(int32_t total_steps) {
        int32_t drain_count = total_steps < NumSlots ? total_steps : NumSlots;
        for (int32_t i = total_steps - drain_count; i < total_steps; ++i) {
            int32_t slot = i % NumSlots;
            FftsGroupSync::AicWaitBothAiv(static_cast<uint16_t>(AivDoneBase + slot));
        }
    }
};

}  // namespace cce
}  // namespace ascend_a3
}  // namespace minimax_h3

#endif  // VLLM_OMNI_MINIMAX_H3_A3_SYNC_PIPE_H_

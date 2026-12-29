// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

#include "block.hpp"

namespace q21 {
extern "C" CATLASS_GLOBAL void q21_pre(uint64_t ffts, uint32_t m, uint32_t p, GM_ADDR x, GM_ADDR wQkv,
                                      GM_ADDR normQ, GM_ADDR normK, GM_ADDR scale, GM_ADDR rope,
                                      GM_ADDR prefixK, GM_ADDR prefixV, GM_ADDR meta, GM_ADDR scratch,
                                      GM_ADDR q, GM_ADDR k, GM_ADDR v) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSyncBaseAddr(ffts);
    pre_attention(m, p, x, wQkv, normQ, normK, scale, rope, prefixK, prefixV, meta, scratch, q, k, v, false, 0, 1);
}

extern "C" CATLASS_GLOBAL void q21_fa(uint64_t ffts, GM_ADDR q, GM_ADDR k, GM_ADDR v,
                                     GM_ADDR out, GM_ADDR meta, GM_ADDR tmp) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSyncBaseAddr(ffts);
    flash_attention(ffts, q, k, v, out, meta + offsetof(Meta, attention), meta + sizeof(Meta), tmp);
    from_vector();
}

extern "C" CATLASS_GLOBAL void q21_post(uint64_t ffts, uint32_t m, GM_ADDR x, GM_ADDR attn, GM_ADDR wOut,
                                       GM_ADDR wGate, GM_ADDR wUp, GM_ADDR wDown, GM_ADDR gate1,
                                       GM_ADDR scale2, GM_ADDR gate2, GM_ADDR scratch, GM_ADDR y) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSyncBaseAddr(ffts);
    post_attention(m, x, attn, wOut, wGate, wUp, wDown, gate1, scale2, gate2, scratch, y, nullptr);
}

enum Phase : uint32_t { Pre = 0, Post = 1, Bridge = 2 };
extern "C" CATLASS_GLOBAL void q21_sp(uint64_t ffts, uint32_t m, uint32_t phase, uint32_t peers,
                                      uint32_t chunks, GM_ADDR x, GM_ADDR wQkv, GM_ADDR wOut, GM_ADDR wGate,
                                      GM_ADDR wUp, GM_ADDR wDown, GM_ADDR normQ, GM_ADDR normK,
                                      GM_ADDR scale1, GM_ADDR gate1, GM_ADDR scale2, GM_ADDR gate2,
                                      GM_ADDR rope, GM_ADDR attn, GM_ADDR q, GM_ADDR meta, GM_ADDR scratch,
                                      GM_ADDR y) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSyncBaseAddr(ffts);
    const uint64_t slab = 2ULL * m * H;
    if (phase != Pre)
        post_attention(m, x, attn, wOut, wGate, wUp, wDown, gate1, scale2, gate2, scratch, y,
                       phase == Bridge ? scale1 : nullptr);
    if (phase != Post)
        pre_attention(m, 0, x, wQkv, normQ, normK, scale1, rope, nullptr, nullptr, meta, scratch, q, q + slab,
                      q + 2 * slab, phase == Bridge, peers, chunks);
}

// Query metadata bytes first, then populate metadata and return the FA scratch bytes.
extern "C" uint64_t q21_plan_v2(uint32_t m, uint32_t p, void *data, uint32_t *windowRows) {
    *windowRows = m < WindowRows ? m : WindowRows;
    const uint32_t pages = page_count(m + p);
    if (!data)
        return sizeof(Meta) + pages * sizeof(int32_t);
    auto &meta = *static_cast<Meta *>(data);
    plan_rope<Heads>(meta.indices);
    auto table = reinterpret_cast<int32_t *>(&meta + 1);
    return plan_attention<Heads>(meta.attention, table, m, p);
}

extern "C" uint32_t omni_monokernel_arch() { return CATLASS_ARCH; }

static int launch_address(uint32_t cores, uint64_t &addr) {
    if (!CurrentArch::valid_cores(cores))
        return -1;
    uint32_t len = 0;
    return rtGetC2cCtrlAddr(&addr, &len);
}

extern "C" int q21_launch_pre_v2(void *stream, uint32_t cores, uint32_t m, uint32_t p, uint8_t **a) {
    uint64_t addr = 0;
    int status = launch_address(cores, addr);
    if (status != 0)
        return status;
    q21_pre<<<cores, nullptr, stream>>>(addr, m, p, a[0], a[1], a[2], a[3], a[4], a[5], a[6],
                                        a[7], a[8], a[9], a[10], a[11], a[12]);
    return 0;
}

extern "C" int q21_launch_fa_v2(void *stream, uint32_t cores, uint8_t **a) {
    uint64_t addr = 0;
    int status = launch_address(cores, addr);
    if (status != 0)
        return status;
    q21_fa<<<cores, nullptr, stream>>>(addr, a[0], a[1], a[2], a[3], a[4], a[5]);
    return 0;
}

extern "C" int q21_launch_post_v2(void *stream, uint32_t cores, uint32_t m, uint8_t **a) {
    uint64_t addr = 0;
    int status = launch_address(cores, addr);
    if (status != 0)
        return status;
    q21_post<<<cores, nullptr, stream>>>(addr, m, a[0], a[1], a[2], a[3], a[4], a[5], a[6],
                                         a[7], a[8], a[9], a[10]);
    return 0;
}

extern "C" int q21_launch_sp_v2(void *stream, uint32_t cores, uint32_t m, uint32_t phase, uint32_t peers,
                                uint32_t chunks, uint8_t **a) {
    if (phase > Bridge || chunks == 0 || chunks > 2 || peers > Heads ||
        (peers && Heads % (peers * chunks)))
        return -1;
    uint64_t addr = 0;
    int status = launch_address(cores, addr);
    if (status != 0)
        return status;
    q21_sp<<<cores, nullptr, stream>>>(addr, m, phase, peers, chunks, a[0], a[1], a[2], a[3], a[4], a[5],
                                       a[6], a[7], a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15],
                                       a[16], a[17]);
    return 0;
}
} // namespace q21

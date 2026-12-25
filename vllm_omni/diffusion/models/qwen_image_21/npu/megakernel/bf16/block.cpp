// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

#include "megakernel/gemm.hpp"
#include "megakernel/attention.hpp"
#include "megakernel/rope.hpp"

namespace q21 {
using namespace omni::npu;
constexpr uint32_t Heads = 32;
constexpr uint32_t H = Heads * 128;
constexpr uint32_t Expansion = 3;
struct Meta {
    uint32_t indices[H + 64];
    AttentionMeta attention;
};

CATLASS_DEVICE void pre_attention(uint32_t m, uint32_t p, GM_ADDR x, GM_ADDR wQkv, GM_ADDR normQ,
                                  GM_ADDR normK, GM_ADDR scale1, GM_ADDR rope, GM_ADDR prefixK,
                                  GM_ADDR prefixV, GM_ADDR meta, GM_ADDR h, GM_ADDR q, GM_ADDR k, GM_ADDR v,
                                  bool normalized, uint32_t peers, uint32_t chunks) {
    GM_ADDR qkv = h + 2ULL * m * H;
    if (!normalized) {
        if constexpr (g_coreType == AscendC::AIV) {
            norm_scale<H>(x, scale1, h, m);
        }
        from_vector();
    }
    project(h, wQkv, qkv, m, H, 3 * H);
    if constexpr (g_coreType == AscendC::AIV)
        for (uint32_t i = 0; i < m; i += kGroup) {
            uint32_t rows = (m - i < kGroup) ? m - i : kGroup;
            wait_for_rows();
            prepare_qkv<Heads>(qkv, normQ, normK, rope, prefixK, prefixV, q, k, v, meta, i, i + rows, p, m,
                               peers, chunks);
            drain(i / kGroup, i + rows, m);
        }
}

CATLASS_DEVICE void post_attention(uint32_t m, GM_ADDR x, GM_ADDR attn, GM_ADDR wOut, GM_ADDR wGate,
                                   GM_ADDR wUp, GM_ADDR wDown, GM_ADDR gate1, GM_ADDR scale2, GM_ADDR gate2,
                                   GM_ADDR h, GM_ADDR y, GM_ADDR nextScale) {
    const uint64_t slab = 2ULL * m * H;
    GM_ADDR proj = h + slab;
    GM_ADDR gate = h + slab;
    GM_ADDR up = gate + Expansion * slab;
    project(attn, wOut, proj, m, H, H);
    if constexpr (g_coreType == AscendC::AIV)
        for (uint32_t i = 0; i < m; i += kGroup) {
            uint32_t rows = (m - i < kGroup) ? m - i : kGroup;
            const uint64_t off = 2ULL * i * H;
            wait_for_rows();
            add_residual<H>(x + off, proj + off, gate1, y + off, rows, scale2, h + off);
            drain(i / kGroup, i + rows, m);
        }
    project(h, wGate, gate, m, H, Expansion * H, wUp, up);
    if constexpr (g_coreType == AscendC::AIV)
        for (uint32_t i = 0; i < m; i += kGroup) {
            uint32_t rows = (m - i < kGroup) ? m - i : kGroup;
            const uint64_t off = 2ULL * i * H;
            wait_for_rows();
            swiglu<H, Expansion>(gate + Expansion * off, up + Expansion * off, rows);
            drain(i / kGroup, i + rows, m);
        }
    project(gate, wDown, h, m, Expansion * H, H);
    if constexpr (g_coreType == AscendC::AIV)
        for (uint32_t i = 0; i < m; i += kGroup) {
            uint32_t rows = (m - i < kGroup) ? m - i : kGroup;
            const uint64_t off = 2ULL * i * H;
            wait_for_rows();
            add_residual<H>(y + off, h + off, gate2, y + off, rows, nextScale, h + off);
            drain(i / kGroup, i + rows, m);
        }
}

extern "C" CATLASS_GLOBAL void q21_block(uint64_t ffts, uint32_t m, uint32_t p, GM_ADDR x, GM_ADDR wQkv,
                                         GM_ADDR wOut, GM_ADDR wGate, GM_ADDR wUp, GM_ADDR wDown,
                                         GM_ADDR normQ, GM_ADDR normK, GM_ADDR scale1, GM_ADDR gate1,
                                         GM_ADDR scale2, GM_ADDR gate2, GM_ADDR rope, GM_ADDR prefixK,
                                         GM_ADDR prefixV, GM_ADDR meta, GM_ADDR scratch, GM_ADDR y) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSyncBaseAddr(ffts);
    const uint64_t slab = 2ULL * m * H;
    const uint64_t kv = 2ULL * ((m + p + 127) / 128 * 128) * H;
    // h and qkv are dead at FA exit. Reuse their space for the MLP.
    GM_ADDR h = scratch;
    GM_ADDR qkv = h + slab;
    GM_ADDR q = qkv + 3 * slab;
    GM_ADDR k = q + slab;
    GM_ADDR v = k + kv;
    GM_ADDR faTmp = v + kv;
    pre_attention(m, p, x, wQkv, normQ, normK, scale1, rope, prefixK, prefixV, meta, h, q, k, v, false, 0, 1);
    flash_attention(ffts, q, k, v, h, meta + offsetof(Meta, attention), meta + sizeof(Meta), faTmp);
    from_vector();
    post_attention(m, x, h, wOut, wGate, wUp, wDown, gate1, scale2, gate2, h, y, nullptr);
}

// The middle launch consumes layer i's attention and prepares layer i+1.
// A spatial shard never includes the replicated prefix in its outgoing KV.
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

// Metadata is prepared once for a decode sequence. Sequential KV pages
// expose contiguous BSND buffers to the paged attention implementation.
extern "C" uint64_t q21_plan(uint32_t m, uint32_t p, void *data) {
    const uint32_t pages = page_count(m + p);
    if (!data)
        return sizeof(Meta) + pages * sizeof(int32_t);
    auto &meta = *static_cast<Meta *>(data);
    plan_rope<Heads>(meta.indices);
    auto table = reinterpret_cast<int32_t *>(&meta + 1);
    auto scratch = plan_attention<Heads>(meta.attention, table, m, p);
    return (5ULL * m + 2ULL * pages * 128) * H * 2 + scratch;
}

extern "C" int q21_launch_zn_v2(void *stream, uint32_t cores, uint32_t m, uint32_t p, uint8_t **a) {
    if (!valid_cores(cores))
        return -1;
    uint64_t addr = 0;
    uint32_t len = 0;
    int status = rtGetC2cCtrlAddr(&addr, &len);
    if (status != 0)
        return status;
    q21_block<<<cores, nullptr, stream>>>(addr, m, p, a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8],
                                          a[9], a[10], a[11], a[12], a[13], a[14], a[15], a[16], a[17]);
    return 0;
}

extern "C" int q21_launch_sp_v2(void *stream, uint32_t cores, uint32_t m, uint32_t phase, uint32_t peers,
                                uint32_t chunks, uint8_t **a) {
    if (!valid_cores(cores) || phase > Bridge || chunks == 0 || chunks > 2 || peers > Heads ||
        (peers && Heads % (peers * chunks)))
        return -1;
    uint64_t addr = 0;
    uint32_t len = 0;
    int status = rtGetC2cCtrlAddr(&addr, &len);
    if (status != 0)
        return status;
    q21_sp<<<cores, nullptr, stream>>>(addr, m, phase, peers, chunks, a[0], a[1], a[2], a[3], a[4], a[5],
                                       a[6], a[7], a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15],
                                       a[16], a[17]);
    return 0;
}

// Compatibility entry points for callers of the original 24-Cube library.
extern "C" int q21_launch_zn(void *stream, uint32_t m, uint32_t p, uint8_t **a) {
    return q21_launch_zn_v2(stream, kMaxCores, m, p, a);
}
extern "C" int q21_launch_sp(void *stream, uint32_t m, uint32_t phase, uint32_t peers, uint32_t chunks,
                             uint8_t **a) {
    return q21_launch_sp_v2(stream, kMaxCores, m, phase, peers, chunks, a);
}
} // namespace q21

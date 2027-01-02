# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Single-token Talker attention over live rows without packing their histories."""

import torch
from vllm.triton_utils import tl, triton

from vllm_omni.model_executor.models.qwen3_tts.tokenizer_12hz.streaming_decoder import _attend_kernel


@triton.jit
def _gqa(q, keys, values, out, slots, positions, width: tl.constexpr, start: tl.constexpr, proj=None):
    row = tl.program_id(0)
    head = tl.program_id(1)
    slot = tl.load(slots + row).to(tl.int64)
    n = tl.load(positions + row) + 1
    d = tl.arange(0, 128)
    offset = (row * 16 + head) * 128 + d
    query = tl.load(q + offset).to(tl.float32)
    acc = tl.zeros([128], tl.float32)
    total = 0.0
    peak = -float("inf")
    for base in range(start, n, 32):
        t = base + tl.arange(0, 32)
        idx = ((slot * width + t[:, None]) * 8 + head // 2) * 128 + d[None, :]
        key = tl.load(keys + idx, t[:, None] < n, 0.0).to(tl.float32)
        value = tl.load(values + idx, t[:, None] < n, 0.0).to(tl.float32)
        score = tl.sum(query[None, :] * key, 1) * (128.0**-0.5)
        score = tl.where(t < n, score, -float("inf"))
        updated = tl.maximum(peak, tl.max(score, 0))
        rescale = tl.exp(peak - updated)
        weight = tl.exp(score - updated)
        acc = acc * rescale + tl.sum(value * weight[:, None], 0)
        total = total * rescale + tl.sum(weight, 0)
        peak = updated
    result = acc / total
    if proj is not None:
        gate = tl.load(proj + row * 6144 + 4096 + head * 128 + d)
        result *= tl.sigmoid(gate.to(tl.float32))
    tl.store(out + offset, result)


def attend_slots(q, keys, values, slots, positions, start, ring):
    q = q.contiguous()
    out = torch.empty_like(q)
    grid = (len(q), 16)
    if ring:
        _attend_kernel[grid](
            q, keys, values, out, slots, positions, 1, 64**-0.5, NH=16, HD=64, RING=72, WINDOW=72, BK=128
        )
    else:
        _gqa[grid](q, keys, values, out, slots, positions, keys.size(1), start)
    return out.view(len(q), 1, -1)


@triton.jit
def _merge_input(code, table, extra, h, ew, hw, out, dim: tl.constexpr):
    row = tl.program_id(0)
    d = tl.arange(0, dim)
    base = row * dim + d
    e = tl.load(table + tl.load(code + row) * dim + d).to(tl.float32)
    if extra is not None:
        e += tl.load(extra + base).to(tl.float32)
    x = tl.load(h + base).to(tl.float32)
    e = e * tl.rsqrt(tl.sum(e * e, 0) / dim + 1e-6)
    x = x * tl.rsqrt(tl.sum(x * x, 0) / dim + 1e-6)
    tl.store(out + row * 2 * dim + d, e * tl.load(ew + d))
    tl.store(out + row * 2 * dim + dim + d, x * tl.load(hw + d))


@triton.jit
def _temporal_qkv(proj, qw, kw, cos, sin, slots, pos, q, keys, values, width: tl.constexpr):
    row = tl.program_id(0)
    head = tl.program_id(1)
    d = tl.arange(0, 128)
    src = proj + row * 6144 + head * 128
    x = tl.load(src + d).to(tl.float32)
    w = tl.load(tl.where(head < 16, qw + d, kw + d)).to(tl.float32)
    x = x * tl.rsqrt(tl.sum(x * x, 0) / 128 + 1e-6) * w
    even, odd = tl.split(tl.reshape(x, (64, 2)))
    idx = row * 64 + tl.arange(0, 64)
    c = tl.load(cos + idx)
    s = tl.load(sin + idx)
    rotated = tl.reshape(tl.join(even * c - odd * s, odd * c + even * s), (128,))
    if head < 16:
        tl.store(q + row * 2048 + head * 128 + d, rotated)
    else:
        offset = ((tl.load(slots + row) * width + tl.load(pos + row)) * 8 + head - 16) * 128
        tl.store(keys + offset + d, rotated)
        tl.store(values + offset + d, tl.load(src + 1024 + d))


def temporal_attention(module, p, code, extra, h, cos, sin, batch):
    """Single-frame Temporal MTP. Finish KV writes before both GQA heads read them."""
    from vllm_omni.model_executor.models.qwen3_tts.tokenizer_12hz.streaming_decoder import _rms_norm_kernel

    n = len(h)
    merged = h.new_empty((n, 1, 2048))
    _merge_input[(n,)](
        code,
        module[p + "embedding.weight"],
        extra,
        h,
        module[p + "e_norm.weight"],
        module[p + "h_norm.weight"],
        merged,
        1024,
    )
    h = h + module.linear(merged, p + "merge")
    z = torch.empty_like(h)
    _rms_norm_kernel[(n,)](h, module[p + "attn_norm.weight"], z, 1e-6, N=1024)
    a = p + "attn."
    proj = module.linear(z, a + "qkvg")
    q = h.new_empty((n, 1, 2048))
    keys, values = batch.storage[batch.layer], batch.storage[batch.layer + 1]
    batch.layer += 2
    _temporal_qkv[(n, 24)](
        proj,
        module[a + "q_norm.weight"],
        module[a + "k_norm.weight"],
        cos,
        sin,
        batch.slots,
        batch.positions,
        q,
        keys,
        values,
        keys.size(1),
        num_warps=1,
    )
    out = torch.empty_like(q)
    _gqa[(n, 16)](q, keys, values, out, batch.slots, batch.positions, keys.size(1), 0, proj)
    h = h + module.linear(out, a + "out")
    _rms_norm_kernel[(n,)](h, module[p + "ffn_norm.weight"], z, 1e-6, N=1024)
    return h + module.linear(module.gated(z, p + "gate", p + "up"), p + "down")

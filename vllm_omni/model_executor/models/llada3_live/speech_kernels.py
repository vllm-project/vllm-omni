# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Single-token Talker attention over live rows without packing their histories."""

import torch
from vllm.triton_utils import tl, triton

from vllm_omni.model_executor.models.qwen3_tts.tokenizer_12hz.streaming_decoder import _attend_kernel


@triton.jit
def _gqa(q, keys, values, out, slots, positions, width: tl.constexpr, start: tl.constexpr):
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
    tl.store(out + offset, acc / total)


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

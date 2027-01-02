# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# SPDX-FileCopyrightText: Copyright (c) 2026 Alibaba Group Holding Limited.
# ruff: noqa: N803

from __future__ import annotations

import contextlib

import torch
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["BH", "SQ", "SK", "NQ", "MAXK"])
def _bsa_fwd_tma(
    Q,
    K,
    V,
    LUT,
    OUT,
    BH,
    SQ,
    SK,
    NQ,
    MAXK,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    QK_SCALE: tl.constexpr,
    STAGES: tl.constexpr,
    WS: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    q_desc = tl.make_tensor_descriptor(Q, shape=[BH, SQ, D], strides=[SQ * D, D, 1], block_shape=[1, BLOCK, D])
    k_desc = tl.make_tensor_descriptor(K, shape=[BH, SK, D], strides=[SK * D, D, 1], block_shape=[1, BLOCK, D])
    v_desc = tl.make_tensor_descriptor(V, shape=[BH, SK, D], strides=[SK * D, D, 1], block_shape=[1, BLOCK, D])
    o_desc = tl.make_tensor_descriptor(OUT, shape=[BH, SQ, D], strides=[SQ * D, D, 1], block_shape=[1, BLOCK, D])
    q = q_desc.load([pid_bh, pid_m * BLOCK, 0]).reshape(BLOCK, D)
    m_i = tl.full((BLOCK,), -float("inf"), tl.float32)
    l_i = tl.zeros((BLOCK,), tl.float32)
    acc = tl.zeros((BLOCK, D), tl.float32)
    lut_row = LUT + (pid_bh * NQ + pid_m) * MAXK
    offs_b = tl.arange(0, BLOCK)
    for i in tl.range(MAXK, num_stages=STAGES, warp_specialize=WS):
        blk = tl.load(lut_row + i)
        if blk >= 0:
            start = blk * BLOCK
            nmask = (start + offs_b) < SK
            k = k_desc.load([pid_bh, start, 0]).reshape(BLOCK, D)
            qk = tl.dot(q, k.T) * QK_SCALE
            qk = tl.where(nmask[None, :], qk, -float("inf"))
            m_new = tl.maximum(m_i, tl.max(qk, 1))
            no_valid = m_new == -float("inf")
            safe_m = tl.where(no_valid, 0.0, m_new)
            p = tl.where(no_valid[:, None], 0.0, tl.math.exp2(qk - safe_m[:, None]))
            alpha = tl.where(no_valid, 1.0, tl.math.exp2(m_i - safe_m))
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None]
            v = v_desc.load([pid_bh, start, 0]).reshape(BLOCK, D)
            acc += tl.dot(p.to(v.dtype), v)
            m_i = m_new
    safe_l = tl.where(l_i > 0.0, l_i, 1.0)
    acc = tl.where(l_i[:, None] > 0.0, acc / safe_l[:, None], 0.0)
    o_desc.store([pid_bh, pid_m * BLOCK, 0], acc.to(OUT.dtype.element_ty).reshape(1, BLOCK, D))


@contextlib.contextmanager
def _tma_allocator(device: torch.device):
    allocation = triton.runtime._allocation
    slot = allocation._allocator
    if slot.get() is not allocation._NULL_ALLOCATOR:
        yield
        return

    def allocate(size, alignment, stream):
        alignment = max(1, alignment)
        buf = torch.empty(size + alignment - 1, device=device, dtype=torch.uint8)
        if stream is not None and stream != torch.cuda.current_stream(device).cuda_stream:
            buf.record_stream(torch.cuda.ExternalStream(stream, device=device))
        return buf.narrow(0, -buf.data_ptr() % alignment, size)

    token = slot.set(allocate)
    try:
        yield
    finally:
        slot.reset(token)


def block_sparse_attention_tma(
    q_flat: torch.Tensor,
    k_flat: torch.Tensor,
    v_flat: torch.Tensor,
    lut_flat: torch.Tensor,
    *,
    maxk: int,
    block_size: int,
    num_warps: int = 8,
    num_stages: int = 2,
    warp_specialize: bool = False,
) -> torch.Tensor:
    bh, sq, d = q_flat.shape
    sk = k_flat.shape[1]
    nq = lut_flat.shape[1]
    out = torch.empty_like(q_flat)
    with _tma_allocator(q_flat.device):
        _bsa_fwd_tma[(nq, bh)](
            q_flat,
            k_flat,
            v_flat,
            lut_flat,
            out,
            bh,
            sq,
            sk,
            nq,
            maxk,
            D=d,
            BLOCK=block_size,
            QK_SCALE=d**-0.5 * 1.4426950408889634,
            STAGES=num_stages,
            WS=warp_specialize,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return out

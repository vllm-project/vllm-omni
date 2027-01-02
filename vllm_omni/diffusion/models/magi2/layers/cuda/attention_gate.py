# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""SM80 gate projection for the released MAGI-2 attention layers."""

from __future__ import annotations

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_omni.platforms import current_omni_platform

_verified: dict[tuple[torch.device, int, bool], bool] = {}


@triton.jit
def _gate_matmul(x, w, partials, rows, block: tl.constexpr, slices: tl.constexpr):
    pid = tl.program_id(0)
    part = pid % slices
    row = pid // slices * block + tl.arange(0, block)
    src = tl.where(row < rows, row, 0)
    head = tl.arange(0, 64)
    k = part * 8 + tl.arange(0, 8)
    acc = tl.full((block, 64), 0.0, tl.float32)
    for start in tl.range(0, 6144, 8 * slices, loop_unroll_factor=2):
        a = tl.load(x + src[:, None] * 6144 + (start + k)[None, :]).to(tl.float32)
        b = tl.load(w + head[:, None] * 6144 + (start + k)[None, :])
        acc = tl.dot(a, tl.trans(b), acc, input_precision="ieee")
    tl.store(partials + (part * rows + row)[:, None] * 64 + head[None, :], acc, mask=row[:, None] < rows)


@triton.jit
def _gate_reduce(partials, out, size, block: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    a = tl.load(partials + i, i < size, 0.0)
    b = tl.load(partials + i + size, i < size, 0.0)
    c = tl.load(partials + i + 2 * size, i < size, 0.0)
    d = tl.load(partials + i + 3 * size, i < size, 0.0)
    tl.store(out + i, (a + b) + (c + d), mask=i < size)


def _project(x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor) -> None:
    rows = x.shape[0]
    slices = 4 if rows < 24576 else 1
    partials = out.new_empty(4, rows, 64) if slices == 4 else out
    _gate_matmul[(triton.cdiv(rows, 64) * slices,)](x, weight, partials, rows, 64, slices, num_warps=2, num_stages=3)
    if slices == 4:
        _gate_reduce[(triton.cdiv(out.numel(), 1024),)](partials, out, out.numel(), 1024)


def try_project_gate(x: torch.Tensor, weight: torch.Tensor, sizes: list[int], modalities: int) -> torch.Tensor | None:
    """Fuse widening into the long video (or shared) projection. Decline unsupported shapes."""
    if (
        not HAS_TRITON
        or torch.is_grad_enabled()
        or torch.is_autocast_enabled("cuda")
        or torch.get_float32_matmul_precision() != "highest"
        or not x.is_cuda
        or not current_omni_platform.is_cuda()
        or x.layout != torch.strided
        or not x.is_contiguous()
        or x.ndim != 2
        or x.shape[1] != 6144
        or x.dtype != torch.bfloat16
        or modalities not in (1, 3)
        or weight.shape != (modalities * 64, 6144)
        or weight.dtype != torch.float32
        or weight.device != x.device
        or weight.layout != torch.strided
        or not weight.is_contiguous()
        or torch.accelerator.current_device_index() != x.get_device()
        or current_omni_platform.is_graph_capturing()
    ):
        return None
    if modalities == 3 and (not isinstance(sizes, list) or len(sizes) != 3 or min(sizes) < 0 or sum(sizes) != len(x)):
        return None
    rows = len(x) if modalities == 1 else sizes[0]
    if rows < 3072 or x.numel() >= 2**31:
        return None
    capability = current_omni_platform.get_device_capability(x.get_device())
    if capability is None or (capability.major, capability.minor) != (8, 0):
        return None
    key = (x.device, rows, modalities == 1)
    verified = _verified.get(key)
    if verified is False:
        return None

    reference = None
    if verified is None:
        reference = torch.nn.functional.linear(x[:rows].float(), weight[:64])
    result = x.new_empty((len(x), 64), dtype=torch.float32)
    video = result[:rows]
    _project(x[:rows], weight[:64], video)
    if reference is not None:
        matches = torch.equal(video.view(torch.int32), reference.view(torch.int32))
        if matches and not reference.any().item():
            return None
        if len(_verified) >= 128:
            _verified.clear()
        _verified[key] = matches
        if not matches:
            return None

    if modalities == 3:
        start = rows
        for i, length in enumerate(sizes[1:], 1):
            if length:
                stop = start + length
                w = weight[i * 64 : (i + 1) * 64]
                torch.mm(x[start:stop].float(), w.t(), out=result[start:stop])
                start = stop
    return result

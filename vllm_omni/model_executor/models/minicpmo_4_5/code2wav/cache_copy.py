# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Copy contiguous frame spans between strided per-request and graph KV rows."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _copy_planes(src, dst, width, shape: tl.constexpr, ss, ds, block: tl.constexpr):
    plane = tl.program_id(1)
    src_base = tl.full((), 0, tl.int64)
    dst_base = tl.full((), 0, tl.int64)
    for index in tl.static_range(4, -1, -1):
        coord = plane % shape[index]
        plane = plane // shape[index]
        src_base += coord.to(tl.int64) * ss[index]
        dst_base += coord.to(tl.int64) * ds[index]
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    data = tl.load(src + src_base + offsets, offsets < width)
    tl.store(dst + dst_base + offsets, data, offsets < width)


def copy_kv_planes(target: torch.Tensor, source: torch.Tensor) -> None:
    if source.ndim != 7 or target.ndim != 7:
        raise ValueError(f"copy_kv_planes expects 7D tensors, got {source.ndim}D and {target.ndim}D")
    width = source.shape[-1] * source.shape[-2]
    block = 1024
    _copy_planes[(triton.cdiv(width, block), source.numel() // width)](
        source, target, width, tuple(source.shape[:-2]), source.stride()[:-2], target.stride()[:-2], block
    )

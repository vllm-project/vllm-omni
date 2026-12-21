# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Gather paged BF16 K/V directly into contiguous head-major ``[1, H, S, D]``."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton


def _validate_kv_inputs(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_ids: torch.Tensor,
    length: int,
) -> tuple[int, int, int, int]:
    if key_cache.ndim != 4 or value_cache.ndim != 4:
        raise ValueError(
            "Head-major K/V gather requires rank-four [num_blocks, block_size, heads, head_dim] caches, "
            f"got {tuple(key_cache.shape)} and {tuple(value_cache.shape)}."
        )
    if key_cache.shape != value_cache.shape:
        raise ValueError(
            "Head-major K/V gather requires matching K/V cache shapes, "
            f"got {tuple(key_cache.shape)} and {tuple(value_cache.shape)}."
        )
    if key_cache.dtype != torch.bfloat16 or value_cache.dtype != torch.bfloat16:
        raise ValueError(f"Head-major K/V gather requires BF16 caches, got {key_cache.dtype} and {value_cache.dtype}.")
    if key_cache.device != value_cache.device:
        raise ValueError("Head-major K/V gather requires K/V caches on the same device.")
    if not key_cache.is_contiguous() or not value_cache.is_contiguous():
        raise ValueError("Head-major K/V gather requires contiguous K/V caches.")
    if block_ids.ndim != 1:
        raise ValueError(f"Head-major K/V gather requires a one-dimensional block table, got {tuple(block_ids.shape)}.")
    _, page_size, heads, dim = key_cache.shape
    if page_size <= 0 or heads <= 0 or dim <= 0:
        raise ValueError(
            "Head-major K/V gather requires positive page size, head count and head dimension, "
            f"got {tuple(key_cache.shape)}."
        )
    if isinstance(length, bool) or not isinstance(length, int):
        raise ValueError(f"Head-major K/V gather length must be an int, got {type(length).__name__}.")
    capacity = block_ids.numel() * page_size
    if length <= 0 or length > capacity:
        raise ValueError(
            f"Head-major K/V gather length {length} must lie in (0, {capacity}] for {block_ids.numel()} pages."
        )
    return page_size, heads, dim, length


def gather_kv_bnsd_reference(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_ids: torch.Tensor,
    length: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference implementation used by tests and CPU validation."""
    page_size, heads, dim, length = _validate_kv_inputs(key_cache, value_cache, block_ids, length)
    positions = torch.arange(length, device=key_cache.device)
    pages = block_ids.index_select(0, torch.div(positions, page_size, rounding_mode="floor")).long()
    offsets = positions.remainder(page_size)
    key = key_cache[pages, offsets].transpose(0, 1).unsqueeze(0).contiguous()
    value = value_cache[pages, offsets].transpose(0, 1).unsqueeze(0).contiguous()
    assert key.shape == (1, heads, length, dim)
    return key, value


@triton.jit
def _gather_kv_head_major_kernel(
    key_ptr,
    value_ptr,
    block_ids_ptr,
    out_key_ptr,
    out_value_ptr,
    length,
    page_size: tl.constexpr,
    heads: tl.constexpr,
    dim: tl.constexpr,
    tile: tl.constexpr,
):
    head = tl.program_id(0)
    token = tl.program_id(1) * tile + tl.arange(0, tile)
    valid = token < length
    page = tl.load(block_ids_ptr + token // page_size, mask=valid, other=0).to(tl.int32)
    physical = page * page_size + token % page_size
    channel = tl.arange(0, dim)
    src = ((physical * heads + head) * dim)[:, None] + channel[None, :]
    dst = ((head * length + token) * dim)[:, None] + channel[None, :]
    key = tl.load(key_ptr + src, mask=valid[:, None], other=0.0)
    value = tl.load(value_ptr + src, mask=valid[:, None], other=0.0)
    tl.store(out_key_ptr + dst, key, mask=valid[:, None])
    tl.store(out_value_ptr + dst, value, mask=valid[:, None])


def gather_kv_bnsd_triton(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_ids: torch.Tensor,
    length: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Experimental single Triton kernel; measured slower than the two-op path below."""
    page_size, heads, dim, length = _validate_kv_inputs(key_cache, value_cache, block_ids, length)
    if key_cache.device.type not in ("npu", "privateuseone"):
        raise ValueError(f"Head-major K/V gather kernel requires an NPU cache, got {key_cache.device}.")
    if not block_ids.is_contiguous():
        block_ids = block_ids.contiguous()
    out_key = torch.empty((1, heads, length, dim), dtype=torch.bfloat16, device=key_cache.device)
    out_value = torch.empty_like(out_key)
    tile = 64
    grid = (heads, triton.cdiv(length, tile))
    _gather_kv_head_major_kernel[grid](
        key_cache,
        value_cache,
        block_ids,
        out_key,
        out_value,
        length,
        page_size,
        heads,
        dim,
        tile,
    )
    return out_key, out_value


def gather_kv_bnsd(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_ids: torch.Tensor,
    length: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather visible paged K/V into contiguous BNSD tensors of the exact valid length.

    On Ascend 950 the page-contiguous CANN ``index_select`` followed by a
    head-major transpose copy measures ~2.5x faster than the per-token Triton
    gather kernel above (0.203 ms vs 0.524 ms for the SP4 28k-token window),
    while still producing the layout that avoids the transposed-input path in
    MindIE-SD block quantization.
    """
    page_size, heads, dim, length = _validate_kv_inputs(key_cache, value_cache, block_ids, length)
    if key_cache.device.type not in ("npu", "privateuseone"):
        raise ValueError(f"Head-major K/V gather requires an NPU cache, got {key_cache.device}.")
    n_blocks = (length + page_size - 1) // page_size
    ids = block_ids[:n_blocks]
    if ids.dtype != torch.long:
        ids = ids.long()
    key = key_cache.index_select(0, ids).flatten(0, 1)[:length].transpose(0, 1).unsqueeze(0).contiguous()
    value = value_cache.index_select(0, ids).flatten(0, 1)[:length].transpose(0, 1).unsqueeze(0).contiguous()
    assert key.shape == value.shape == (1, heads, length, dim)
    return key, value

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""TaoMate streaming Ulysses layouts for QKV and attention output."""

import torch
import torch.distributed as dist
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_omni.platforms import current_omni_platform

_NUM_HEADS = 56
_HEAD_DIM = 128
_BLOCK_SIZE = 1024

if HAS_TRITON:

    @triton.jit
    def _pack_qkv_kernel(
        query_ptr,
        key_ptr,
        value_ptr,
        send_ptr,
        tokens,
        query_token_stride: tl.constexpr,
        query_head_stride: tl.constexpr,
        query_dim_stride: tl.constexpr,
        key_token_stride: tl.constexpr,
        key_head_stride: tl.constexpr,
        key_dim_stride: tl.constexpr,
        value_token_stride: tl.constexpr,
        value_head_stride: tl.constexpr,
        value_dim_stride: tl.constexpr,
        local_heads: tl.constexpr,
        head_dim: tl.constexpr,
        block_size: tl.constexpr,
    ):
        rank = tl.program_id(1)
        shard_width = local_heads * head_dim
        offset = tl.program_id(0) * block_size + tl.arange(0, block_size)
        valid = offset < tokens * shard_width
        token = (offset // shard_width).to(tl.int64)
        shard_column = offset % shard_width
        head = (rank * local_heads + shard_column // head_dim).to(tl.int64)
        dim = (shard_column % head_dim).to(tl.int64)

        q_offset = token * query_token_stride + head * query_head_stride + dim * query_dim_stride
        k_offset = token * key_token_stride + head * key_head_stride + dim * key_dim_stride
        v_offset = token * value_token_stride + head * value_head_stride + dim * value_dim_stride
        wire = ((rank.to(tl.int64) * tokens + token) * 3) * shard_width + shard_column
        tl.store(send_ptr + wire, tl.load(query_ptr + q_offset, mask=valid, other=0), mask=valid)
        tl.store(send_ptr + wire + shard_width, tl.load(key_ptr + k_offset, mask=valid, other=0), mask=valid)
        tl.store(send_ptr + wire + 2 * shard_width, tl.load(value_ptr + v_offset, mask=valid, other=0), mask=valid)


def try_pack_qkv(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    world_size: int,
) -> torch.Tensor | None:
    """Return a contiguous ``[destination, S_local, 3, 1, H_local, D]`` send buffer."""
    if not (
        HAS_TRITON
        and query.device.type == "cuda"
        and current_omni_platform.is_cuda()
        and torch.version.hip is None
        and not torch.compiler.is_compiling()
        and world_size in (2, 4)
        and query.ndim == 3
        and query.shape[1:] == (_NUM_HEADS, _HEAD_DIM)
        and query.shape[0] > 0
        and 3 * query.numel() < 2**31
        and query.shape == key.shape == value.shape
        and query.device == key.device == value.device
        and query.dtype == key.dtype == value.dtype == torch.bfloat16
        and all(
            not (tensor.requires_grad or tensor.is_neg() or tensor.is_conj())
            and all(stride > 0 for stride in tensor.stride())
            for tensor in (query, key, value)
        )
    ):
        return None
    tokens, heads, head_dim = query.shape
    local_heads = heads // world_size
    send = query.new_empty((world_size, tokens, 3, 1, local_heads, head_dim))
    grid = (triton.cdiv(tokens * local_heads * head_dim, _BLOCK_SIZE), world_size)
    with torch.accelerator.device_index(query.device.index):
        _pack_qkv_kernel[grid](
            query,
            key,
            value,
            send,
            tokens,
            *query.stride(),
            *key.stride(),
            *value.stride(),
            local_heads=local_heads,
            head_dim=head_dim,
            block_size=_BLOCK_SIZE,
            num_warps=4,
        )
    return send


def exchange_packed_qkv(send: torch.Tensor, group: dist.ProcessGroup | None) -> torch.Tensor:
    """Exchange the legacy wire payload and expose ``[1, S, 3, H_local, D]``."""
    world_size, tokens, _, _, local_heads, head_dim = send.shape
    receive = torch.empty_like(send)
    dist.all_to_all_single(receive, send, group=group)
    # The batch axis is one and the collective concatenates source ranks in
    # sequence order, so the legacy receive layout is already in memory.
    return receive.view(1, world_size * tokens, 3, local_heads, head_dim)


def exchange_packed_output(output: torch.Tensor, world_size: int, group: dist.ProcessGroup | None) -> torch.Tensor:
    """Exchange ``[S, H_local, D]`` in sequence order and restore ``[S/P, H, D]``.

    Peers must all use this wire order or all use the legacy reverse exchange.
    """
    seq_len, local_heads, head_dim = output.shape
    tokens = seq_len // world_size
    send = output.view(world_size, tokens, local_heads, head_dim).contiguous()
    receive = torch.empty_like(send)
    dist.all_to_all_single(receive, send, group=group)
    return receive.transpose(0, 1).contiguous().view(tokens, world_size * local_heads, head_dim)

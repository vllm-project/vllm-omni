# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Portable destination-major Ulysses exchanges for equal-shaped Q/K/V.

These inference-only helpers use the process group's ordinary all-to-all
implementation, including RCCL on ROCm. They do not use peer-memory mappings,
persistent scratch buffers, or any CUDA-specific communication implementation.
"""

from __future__ import annotations

import torch
import torch.distributed as dist
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_omni.platforms import current_omni_platform

_PACK_HEADS_PER_PROGRAM = 8

if HAS_TRITON:

    @triton.jit
    def _pack_qkv_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        out_ptr,
        q_stride_b,
        q_stride_t,
        q_stride_h,
        k_stride_b,
        k_stride_t,
        k_stride_h,
        v_stride_b,
        v_stride_t,
        v_stride_h,
        batch,
        tokens,
        heads: tl.constexpr,
        local_heads: tl.constexpr,
        head_dim: tl.constexpr,
        padded_dim: tl.constexpr,
        heads_per_program: tl.constexpr,
    ):
        """Copy the Q/K/V rows of one token into the [W, B, S, H_local, 3, D] wire buffer."""
        row = tl.program_id(0).to(tl.int64)
        b = row // tokens
        t = row % tokens
        head = tl.program_id(1) * heads_per_program + tl.arange(0, heads_per_program)
        dims = tl.arange(0, padded_dim)
        mask = (head[:, None] < heads) & (dims[None, :] < head_dim)
        dest = head // local_heads
        local_head = head % local_heads
        out_row = (((dest.to(tl.int64) * batch + b) * tokens + t) * local_heads + local_head) * (3 * head_dim)
        out_offsets = out_row[:, None] + dims[None, :]
        head64 = head.to(tl.int64)[:, None]
        q = tl.load(q_ptr + b * q_stride_b + t * q_stride_t + head64 * q_stride_h + dims[None, :], mask=mask)
        tl.store(out_ptr + out_offsets, q, mask=mask)
        k = tl.load(k_ptr + b * k_stride_b + t * k_stride_t + head64 * k_stride_h + dims[None, :], mask=mask)
        tl.store(out_ptr + out_offsets + head_dim, k, mask=mask)
        v = tl.load(v_ptr + b * v_stride_b + t * v_stride_t + head64 * v_stride_h + dims[None, :], mask=mask)
        tl.store(out_ptr + out_offsets + 2 * head_dim, v, mask=mask)


if HAS_TRITON:

    @triton.jit
    def _unpack_output_kernel(
        in_ptr,
        out_ptr,
        batch,
        tokens,
        world_size: tl.constexpr,
        local_heads: tl.constexpr,
        head_dim: tl.constexpr,
        padded_dim: tl.constexpr,
        heads_per_program: tl.constexpr,
    ):
        """Copy one token from the [W, B, S_local, H_local, D] receive buffer to [B, S_local, W*H_local, D]."""
        row = tl.program_id(0).to(tl.int64)
        b = row // tokens
        t = row % tokens
        head = tl.program_id(1) * heads_per_program + tl.arange(0, heads_per_program)
        dims = tl.arange(0, padded_dim)
        mask = (head[:, None] < world_size * local_heads) & (dims[None, :] < head_dim)
        source = head // local_heads
        local_head = head % local_heads
        in_row = (((source.to(tl.int64) * batch + b) * tokens + t) * local_heads + local_head) * head_dim
        values = tl.load(in_ptr + in_row[:, None] + dims[None, :], mask=mask)
        out_row = (row * (world_size * local_heads) + head.to(tl.int64)) * head_dim
        tl.store(out_ptr + out_row[:, None] + dims[None, :], values, mask=mask)


def _pack_with_kernel(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> bool:
    """Whether the single-launch pack kernel can fill the wire buffer."""
    return (
        HAS_TRITON
        and query.is_cuda
        and not torch.compiler.is_compiling()
        and query.stride(-1) == key.stride(-1) == value.stride(-1) == 1
    )


def packed_qkv_eligible(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, world_size: int) -> bool:
    """The strict S<->H layout supports equal-shaped, equally typed Q/K/V.

    Different local sequence lengths across ranks are not supported, just as
    with the existing strict fixed-split Ulysses exchange. Padded sequence rows
    are ordinary rows and retain their existing positions and masks.
    """
    return (
        world_size > 1
        and query.ndim == 4
        and query.shape == key.shape == value.shape
        and query.dtype == key.dtype == value.dtype
        and query.device == key.device == value.device
        and all(size > 0 for size in query.shape)
        and query.shape[2] % world_size == 0
        and not (query.requires_grad or key.requires_grad or value.requires_grad)
    )


def _synchronize(tensor: torch.Tensor, use_sync: bool) -> None:
    if use_sync and tensor.device.type != "cpu":
        current_omni_platform.synchronize()


def packed_qkv_all_to_all(
    group: dist.ProcessGroup,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    use_sync: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exchange three [B,S_local,H,D] tensors in one collective.

    Unlike stacking Q/K/V before all_to_all_5D, the three strided producers
    copy directly into the wire buffer without a full stacked intermediate.
    The wire order is [destination,B,S_local,H_local,QKV,D]. On receive,
    source-rank order forms the global sequence dimension. In eager GPU
    execution one Triton launch fills the wire buffer from strided Q/K/V views;
    otherwise explicit copy_ calls do, without assuming a common producer.
    Every call owns its send/receive buffers; returned tensors remain valid
    after later calls. With batch size 1 they are strided views of the receive
    buffer, otherwise contiguous allocations.
    """
    world_size = dist.get_world_size(group)
    if not packed_qkv_eligible(query, key, value, world_size):
        raise ValueError("Packed Ulysses Q/K/V requires equal 4D inference tensors and divisible heads")
    batch, tokens, heads, width = query.shape
    local_heads = heads // world_size
    send = torch.empty((world_size, batch, tokens, local_heads, 3, width), dtype=query.dtype, device=query.device)
    if _pack_with_kernel(query, key, value):
        grid = (batch * tokens, triton.cdiv(heads, _PACK_HEADS_PER_PROGRAM))
        _pack_qkv_kernel[grid](
            query,
            key,
            value,
            send,
            *query.stride()[:3],
            *key.stride()[:3],
            *value.stride()[:3],
            batch,
            tokens,
            heads=heads,
            local_heads=local_heads,
            head_dim=width,
            padded_dim=triton.next_power_of_2(width),
            heads_per_program=_PACK_HEADS_PER_PROGRAM,
        )
    else:
        for slot, tensor in enumerate((query, key, value)):
            send[..., slot, :].copy_(
                tensor.reshape(batch, tokens, world_size, local_heads, width).permute(2, 0, 1, 3, 4)
            )
    receive = torch.empty_like(send)
    dist.all_to_all_single(receive, send, group=group)
    _synchronize(query, use_sync)
    outputs = [
        receive[..., slot, :].permute(1, 0, 2, 3, 4).reshape(batch, world_size * tokens, local_heads, width)
        for slot in range(3)
    ]
    return outputs[0], outputs[1], outputs[2]


def packed_output_all_to_all(group: dist.ProcessGroup, output: torch.Tensor, use_sync: bool = False) -> torch.Tensor:
    """Reverse [B,S_global,H_local,D] to [B,S_local,H,D] in one collective."""
    world_size = dist.get_world_size(group)
    if output.ndim != 4 or output.shape[1] % world_size or output.requires_grad:
        raise ValueError("Packed Ulysses output requires a 4D inference tensor and divisible sequence length")
    batch, tokens, local_heads, width = output.shape
    local_tokens = tokens // world_size
    # Destination rank owns a contiguous segment of global sequence rows.
    send = output.reshape(batch, world_size, local_tokens, local_heads, width).permute(1, 0, 2, 3, 4).contiguous()
    receive = torch.empty_like(send)
    dist.all_to_all_single(receive, send, group=group)
    _synchronize(output, use_sync)
    # Source rank owns its original head shard, preserving head order.
    if HAS_TRITON and receive.is_cuda and not torch.compiler.is_compiling():
        result = torch.empty(
            (batch, local_tokens, world_size * local_heads, width), dtype=output.dtype, device=output.device
        )
        grid = (batch * local_tokens, triton.cdiv(world_size * local_heads, _PACK_HEADS_PER_PROGRAM))
        _unpack_output_kernel[grid](
            receive,
            result,
            batch,
            local_tokens,
            world_size=world_size,
            local_heads=local_heads,
            head_dim=width,
            padded_dim=triton.next_power_of_2(width),
            heads_per_program=_PACK_HEADS_PER_PROGRAM,
        )
        return result
    return receive.permute(1, 2, 0, 3, 4).reshape(batch, local_tokens, world_size * local_heads, width).contiguous()

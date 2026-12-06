# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in vision sequence parallelism, preserving full replicated downstream output contracts.

Batch is deliberately disabled. Weights and module boundaries remain owned by
encoder.py, retaining its offloader hooks. Expanding the supported input layouts
requires model-level bitwise validation on the target NPU.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Literal

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .vision_parallel import VisionAllToAll, build_vision_plan, gather_vision_outputs

if TYPE_CHECKING:
    from .encoder import MiniMaxH3Qwen3VLVisionAttention, MiniMaxH3Qwen3VLVisionModel

# The short-segment path was validated with at least this many heads; below it
# the head shard is tiled up and sliced back. This preserves the mathematical
# attention, not a backend-independent guarantee of bitwise equivalence to SP1.
_MIN_SHORT_SEGMENT_HEADS = 8
_SHORT_SEGMENT_MAX_TOKENS = 1024


def row_aligned_call(
    module: torch.nn.Module,
    local: torch.Tensor,
    transport: VisionAllToAll,
    *,
    rows: Literal["token", "merged"] = "token",
) -> torch.Tensor:
    """Keep the baseline kernel shape and row positions for row-wise computation.

    On NPU, smaller Conv/GEMM row counts can change BF16 rounding and eventually
    generated speech. Full-sized compact padding alone is insufficient: original
    row positions must also be retained. This deliberately repeats projection
    work; only attention is distributed. Inputs outside this rank are zero and
    cannot affect its output for Linear, LayerNorm or elementwise activation.
    """
    if rows not in ("token", "merged"):
        raise ValueError("vision row layout must be 'token' or 'merged'")
    merged = rows == "merged"
    indices, count = transport.row_layout(local.device, merged=merged)
    if local.ndim != 2 or local.shape[0] != indices.numel():
        raise ValueError("row-aligned vision input does not match its shard layout")
    full = local.new_zeros((count, local.shape[1]))
    for begin, end, source in transport.row_copy_ranges(merged=merged):
        full[begin:end].copy_(local[source : source + end - begin])
    return module(full).index_select(0, indices)


def segment_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Tile shards below eight heads for segments of at most 1024 tokens.

    Longer segments use the local head shard directly. Both paths can select
    different SDPA kernels/layouts from SP1; bitwise equivalence must be checked
    for the target backend and input. CPU model tests pin fused SDPA and assert
    bytes against SP1; this does not qualify other backends or arbitrary inputs.
    """
    heads = q.shape[1]
    if q.shape[2] <= _SHORT_SEGMENT_MAX_TOKENS and heads < _MIN_SHORT_SEGMENT_HEADS:
        repeat = -(-_MIN_SHORT_SEGMENT_HEADS // heads)
        inputs = [t.repeat(1, repeat, 1, 1).transpose(1, 2).contiguous().transpose(1, 2) for t in (q, k, v)]
        return F.scaled_dot_product_attention(*inputs, dropout_p=0.0, is_causal=False)[:, :heads]
    return F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)


def forward_vision_sp(
    model: MiniMaxH3Qwen3VLVisionModel,
    pixels: torch.Tensor,
    grid: torch.Tensor,
    *,
    group: dist.ProcessGroup,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Shard whole spatial merger groups, exchange heads, then gather all outputs."""
    lengths = tuple(h * w for t, h, w in grid.cpu().tolist() for _ in range(t))
    plan = build_vision_plan(
        lengths, dist.get_world_size(group), num_heads=model.config.num_heads, merge_size=model.spatial_merge_size
    )
    transport = VisionAllToAll(plan, group=group)
    ids = plan.rank_token_indices[transport.rank]
    select = torch.tensor(ids, dtype=torch.long, device=pixels.device)
    # Preserve the original Conv3D batch shape before selecting local tokens.
    hidden = model.patch_embed(pixels).index_select(0, select)
    position = model.fast_pos_embed_interpolate(grid, token_indices=ids)
    hidden = hidden + position
    rope = model.rot_pos_emb(grid).reshape(sum(lengths), -1)
    emb = torch.cat((rope, rope), dim=-1)
    cos, sin = emb.cos().index_select(0, select), emb.sin().index_select(0, select)
    deepstack = []
    # Invoke each original block so DLO pre/post hooks still stage its weights.
    for number, block in enumerate(model.blocks):
        hidden = block(hidden, cu_seqlens=None, position_embeddings=(cos, sin), sequence_parallel=transport)
        if number in model.deepstack_visual_indexes:
            index = model.deepstack_visual_indexes.index(number)
            deepstack.append(model.deepstack_merger_list[index](hidden, sequence_parallel=transport))
    final = model.merger(hidden, sequence_parallel=transport)
    return gather_vision_outputs((final, deepstack), plan, group=group)


def attention_vision_sp(
    attention: MiniMaxH3Qwen3VLVisionAttention,
    hidden: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    transport: VisionAllToAll,
    rotate: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
) -> torch.Tensor:
    """Attention body called inside the original offloader-managed block."""
    qkv = row_aligned_call(attention.qkv, hidden, transport)
    q, k, v = qkv.reshape(hidden.shape[0], 3, attention.num_heads, attention.head_dim).permute(1, 0, 2, 3).unbind(0)
    q, k = rotate(q, k, *position_embeddings)
    q, k, v = [transport.to_heads(tensor).transpose(0, 1).unsqueeze(0) for tensor in (q, k, v)]
    splits = [torch.split(tensor, transport.plan.segment_lengths, dim=2) for tensor in (q, k, v)]
    outputs = [segment_attention(qi, ki, vi) for qi, ki, vi in zip(*splits)]
    full = torch.cat(outputs, dim=2).squeeze(0).transpose(0, 1).contiguous()
    local = transport.to_tokens(full).reshape(hidden.shape[0], attention.num_heads * attention.head_dim)
    return row_aligned_call(attention.proj, local, transport)

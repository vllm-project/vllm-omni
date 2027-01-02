# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2025-2026 SandAI. All Rights Reserved.

"""Ascend NPU multi-head MoE implementation for MAGI-2 and MAGI-2 Preview."""

from __future__ import annotations

import logging
from itertools import accumulate
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
import torch_npu

from vllm_omni.platforms.npu import is_a5

from ...swiglu7_npu import fused_swiglu7_enabled
from ..native.mh_moe import (
    Magi2MultiHeadMoE as NativeMagi2MultiHeadMoE,
)
from ..native.mh_moe import swiglu7_pair

if TYPE_CHECKING:
    from ...modeling import ForwardContext, Magi2MoELayer, Magi2Transformer
    from ...modeling import Magi2MultiHeadMoE as ReleasedMultiHeadMoE

logger = logging.getLogger(__name__)

_GMM_GROUPS_PER_CALL = 1024
MOE_TOKEN_CHUNK = 16384


def _group_tokens(
    x: torch.Tensor, ids: torch.Tensor, num_experts: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    routed, indices, counts, *_ = torch_npu.npu_moe_init_routing_v2(
        x,
        ids,
        active_num=ids.numel(),
        expert_num=num_experts,
        expert_tokens_num_type=0,
        expert_tokens_num_flag=True,
        active_expert_range=[0, num_experts],
        quant_mode=-1,
        row_idx_type=0,
    )
    return routed, indices, counts.to(torch.int64)


def _gmm(x: torch.Tensor, weight: torch.Tensor, groups: torch.Tensor) -> torch.Tensor:
    return torch_npu.npu_grouped_matmul(
        x=[x], weight=[weight], group_list=groups, split_item=2, group_type=0, group_list_type=0
    )[0]


def npu_mh_moe_forward(
    x: torch.Tensor,
    topk_probs: torch.Tensor,
    topk_indices: torch.Tensor,
    num_experts: int,
    w_gate: torch.Tensor,
    w_up: torch.Tensor | None,
    w_down: torch.Tensor,
    *,
    token_chunk: int = MOE_TOKEN_CHUNK,
) -> torch.Tensor:
    """Run the local experts for independently routed MAGI-2 heads.

    Weights use [expert, in, out] layout. Pass packed [gate | up] in w_gate
    with w_up=None. Preview bounds routed activations by token_chunk.
    MAGI-2 sets it to zero because routed_experts already chunks the rows.
    """

    if x.ndim != 3:
        raise ValueError("multi-head MoE input must be [tokens,heads,head_dim]")
    sequence, heads, _ = x.shape
    if topk_probs.shape != topk_indices.shape or topk_indices.ndim != 3:
        raise ValueError("top-k probabilities and indices must have [heads,tokens,k]")
    if topk_indices.shape[:2] != (heads, sequence):
        raise ValueError(
            "top-k routing shape does not match the multi-head MoE input: "
            f"{tuple(topk_indices.shape)} vs {tuple(x.shape)}"
        )
    num_flat_experts = heads * num_experts
    if not 0 < num_experts <= _GMM_GROUPS_PER_CALL:
        raise ValueError(
            f"Ascend grouped MatMul supports at most {_GMM_GROUPS_PER_CALL} local expert groups per call; "
            f"got {num_experts} experts per head."
        )
    if w_gate.shape[0] != num_flat_experts:
        raise ValueError(f"expected {num_flat_experts} flattened experts, got {w_gate.shape[0]}")

    if w_up is None and w_gate.shape[-1] != 2 * w_down.shape[1]:
        raise ValueError("packed gate/up width must be twice the down projection input width")

    if sequence == 0:
        return torch.empty_like(x)
    if w_up is not None:
        w_gate, w_up = w_gate.contiguous(), w_up.contiguous()

    if not 0 < token_chunk < sequence:
        return _gmm_head_batches(x, topk_probs, topk_indices, num_experts, w_gate, w_up, w_down)

    out = torch.empty_like(x)
    for start in range(0, sequence, token_chunk):
        rows = slice(start, start + token_chunk)
        out[rows] = _gmm_head_batches(
            x[rows], topk_probs[:, rows], topk_indices[:, rows], num_experts, w_gate, w_up, w_down
        )
    return out


def _gmm_head_batches(
    x: torch.Tensor,
    topk_probs: torch.Tensor,
    topk_indices: torch.Tensor,
    num_experts: int,
    w_gate: torch.Tensor,
    w_up: torch.Tensor | None,
    w_down: torch.Tensor,
) -> torch.Tensor:
    heads = x.shape[1]
    if heads * num_experts <= _GMM_GROUPS_PER_CALL:
        return _gmm_heads(x, topk_probs, topk_indices, num_experts, w_gate, w_up, w_down)

    # Each head has independent routing IDs. Slice its weight bank in the same
    # order and restart head offsets in each batch, without another HP exchange.
    heads_per_call = _GMM_GROUPS_PER_CALL // num_experts
    out = torch.empty_like(x)
    for start in range(0, heads, heads_per_call):
        stop = min(start + heads_per_call, heads)
        bank = slice(start * num_experts, stop * num_experts)
        out[:, start:stop] = _gmm_heads(
            x[:, start:stop],
            topk_probs[start:stop],
            topk_indices[start:stop],
            num_experts,
            w_gate[bank],
            w_up[bank] if w_up is not None else None,
            w_down[bank],
        )
    return out


def _gmm_heads(
    x: torch.Tensor,
    topk_probs: torch.Tensor,
    topk_indices: torch.Tensor,
    num_experts: int,
    w_gate: torch.Tensor,
    w_up: torch.Tensor | None,
    w_down: torch.Tensor,
) -> torch.Tensor:
    sequence, heads, head_dim = x.shape
    num_flat_experts = heads * num_experts
    top_k = topk_indices.shape[-1]
    flat_x = x.reshape(sequence * heads, head_dim).contiguous()
    head_offsets = torch.arange(heads, device=x.device, dtype=torch.int32).view(1, heads, 1) * num_experts
    flat_ids = (topk_indices.permute(1, 0, 2).int() + head_offsets).reshape(sequence * heads, top_k).contiguous()
    flat_probs = topk_probs.permute(1, 0, 2).contiguous().reshape(sequence * heads, top_k)

    sorted_hidden, expanded_row_idx, groups = _group_tokens(flat_x, flat_ids, num_flat_experts)
    if w_up is None:
        gate_up = _gmm(sorted_hidden, w_gate, groups)
        del sorted_hidden
        hidden = _swiglu7(gate_up)
        del gate_up
    else:
        gate = _gmm(sorted_hidden, w_gate, groups)
        up = _gmm(sorted_hidden, w_up, groups)
        del sorted_hidden
        hidden = swiglu7_pair(gate, up)
        del gate, up
    sorted_output = _gmm(hidden, w_down, groups)
    del hidden
    output = torch_npu.npu_moe_token_unpermute(
        permuted_tokens=sorted_output,
        sorted_indices=torch.abs(expanded_row_idx),
        probs=flat_probs.to(sorted_output.dtype),
    )
    return output.view_as(x)


class Magi2MultiHeadMoE(NativeMagi2MultiHeadMoE):
    """Checkpoint-compatible MAGI-2 MoE with Ascend fused local kernels."""

    def _packed_weights(self) -> torch.Tensor | None:
        """Reuse a resident bank or pack the current offload views for this call."""

        gate, up = self.W_gate, self.W_up
        if (
            not fused_swiglu7_enabled()
            or not self.has_real_moe_heads
            or gate.device.type != "npu"
            or gate.dtype != torch.bfloat16
        ):
            return None
        experts, width, intermediate = gate.shape
        stride = (width * 2 * intermediate, 2 * intermediate, 1)
        if (
            gate.stride() == up.stride() == stride
            and up.storage_offset() == gate.storage_offset() + intermediate
            and gate.untyped_storage().data_ptr() == up.untyped_storage().data_ptr()
        ):
            return gate.as_strided((experts, width, 2 * intermediate), stride)
        return torch.cat((gate, up), dim=-1)

    @torch.no_grad()
    def prepare_bf16_weights(self) -> None:
        """Bind resident parameters at load time, before any offload hooks run."""

        bank = self._packed_weights()
        if bank is not None:
            self.W_gate.data, self.W_up.data = bank.chunk(2, dim=-1)

    def _local_forward(self, x_heads: torch.Tensor) -> torch.Tensor:
        if x_heads.device.type != "npu":
            return super()._local_forward(x_heads)
        probabilities, indices = self._route(x_heads)
        bank = self._packed_weights() if not torch.is_grad_enabled() else None
        return npu_mh_moe_forward(
            x_heads,
            probabilities,
            indices,
            self.num_experts,
            w_gate=bank if bank is not None else self.W_gate,
            w_up=None if bank is not None else self.W_up,
            w_down=self.W_down,
        )


def _swiglu7(gate_up: torch.Tensor) -> torch.Tensor:
    return torch_npu.npu_clipped_swiglu(gate_up, alpha=1.702, limit=7.0, bias=1.0, interleaved=False)


def routed_experts(moe: ReleasedMultiHeadMoE, x: torch.Tensor) -> torch.Tensor:
    """Run MAGI-2 experts between the two HP exchanges, before flattening local heads."""
    rows = x.shape[0]
    if not rows:
        return torch.empty_like(x)
    limit = moe.chunk_rows
    if limit == 0 or rows <= limit:
        return _routed_experts_chunk(moe, x)

    # Balance the tail across the minimum number of calls. Preserve the row order for undispatch.
    chunks = (rows + limit - 1) // limit
    out = torch.empty_like(x)
    for part, target in zip(x.tensor_split(chunks), out.tensor_split(chunks), strict=True):
        target.copy_(_routed_experts_chunk(moe, part))
    return out


def _routed_experts_chunk(moe: ReleasedMultiHeadMoE, x: torch.Tensor) -> torch.Tensor:
    """Route all local heads together using the current DLO weight views."""
    probs, ids = moe._route(x)
    if moe.num_experts > _GMM_GROUPS_PER_CALL:
        # Even a single head would exceed the per-call GMM budget.
        return moe._experts_reference(x, probs, ids)
    return npu_mh_moe_forward(
        x,
        probs,
        ids,
        moe.num_experts,
        w_gate=moe.W_gate_up.transpose(1, 2),
        w_up=None,
        w_down=moe.W_down.transpose(1, 2),
        token_chunk=0,
    )


_D512_OPS = {
    "bf16": ("local_moe_ffn_bf16", "aclnnLocalMoeFfnBf16D512"),
    "mxfp8": ("local_moe_ffn_w8a8", "aclnnLocalMoeFfnW8a8D512"),
    "mxfp4_mxfp8": ("local_moe_ffn_mixed_w4a4_w8a8", "aclnnLocalMoeFfnMixedW4a4W8a8D512"),
}


def _mhmoe_available(mode: str = "bf16") -> bool:
    """Probe the two-stage API and the D512 operator before any HP exchange."""
    try:
        if not is_a5():
            return False
        from mindiesd import fused_mhmoe as mindiesd_fused_mhmoe
        from mindiesd import prepare_mhmoe_weights
        from mindiesd.layers.mhmoe.mhmoe_common import is_op_backend_available

        return (
            callable(prepare_mhmoe_weights)
            and callable(mindiesd_fused_mhmoe)
            and is_op_backend_available(*_D512_OPS[mode])
        )
    except (ImportError, OSError, RuntimeError, AttributeError) as exc:
        logger.debug("MindIE-SD MHMoE is unavailable: %s", exc)
        return False


def enable_mhmoe_if_available(transformer: Magi2Transformer) -> None:
    """Enable fused MHMoE only if every head-parallel rank can use it."""
    from ...attention_parallel import agree_enabled
    from ...modeling import Magi2MoELayer, _npu_kernels_enabled

    layers = [block.mlp for block in transformer.layers if isinstance(block.mlp, Magi2MoELayer)]
    if not layers:
        return
    # MAGI-2 shares one MoE configuration and head group across all routed layers.
    moe = layers[0].moe_mlp
    mode = moe.npu_precision_mode or "bf16"
    # SD constructs its own contiguous HP group in global rank order. With TP=1
    # this must match the entire SP group that owns the local expert banks.
    group = moe.ep_group
    same_layout = group.world_size == 1 or (
        dist.is_initialized() and dist.get_world_size() == group.world_size and dist.get_rank() == group.rank
    )
    eligible = (
        same_layout
        and _npu_kernels_enabled()
        and moe.tp_heads == moe.padded_heads == moe.num_heads
        and not moe.copy_engine
        and (moe.chunk_rows == 0 or moe.chunk_rows >= group.world_size)
        and not (moe.online_fp8 or moe.online_mxfp8)
        and moe.local_heads <= 13
        and moe.num_experts <= 256
        and moe.supports_npu_experts()
        and (_mhmoe_available(mode) if moe.npu_precision_mode else _mhmoe_available())
    )
    enabled = any(agree_enabled(group, eligible and mode == choice) for choice in _D512_OPS)
    if moe.npu_precision_mode:
        if not enabled:
            raise RuntimeError(f"MAGI-2 {mode} requires the matching D512 MHMoE kernel on all HP ranks")
        from .mh_moe_quant import attach_mhmoe_loaders

        for layer in layers:
            attach_mhmoe_loaders(layer)
    for layer in layers:
        layer.use_mhmoe = enabled
    logger.info("MAGI-2 MoE backend: %s", f"MindIE-SD MHMoE {mode}" if enabled else "native")


def _group_sizes(sizes: list[int], start: int, stop: int) -> tuple[int, ...]:
    """Intersect a local chunk with the sorted video, audio and text rows."""
    return tuple(max(0, min(stop, end) - max(start, end - size)) for end, size in zip(accumulate(sizes), sizes))


def fused_mhmoe(layer: Magi2MoELayer, x: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
    """Compute the routed, global shared and modality experts with the selected D512 kernel."""
    from mindiesd import fused_mhmoe as mindiesd_fused_mhmoe
    from mindiesd import prepare_mhmoe_weights

    moe = layer.moe_mlp
    group = moe.ep_group
    world = group.world_size
    if moe.tp_heads != moe.num_heads or moe.padded_heads != moe.num_heads or moe.copy_engine:
        raise ValueError("MAGI-2 MHMoE requires TP=1, evenly sharded heads and no copy engine")
    sizes = ctx.split_sizes
    if len(sizes) != world or sizes[group.rank] != len(x) or sum(ctx.sizes) != len(x):
        raise ValueError("MAGI-2 MHMoE token counts disagree with the local input")
    if not any(sizes):
        return torch.empty_like(x)

    # DLO can reuse a storage slot for another layer. Prepare the current views
    # once per forward and share the bundle only across this layer's chunks.
    first, last = moe.checkpoint_rows("W_gate_up")
    if moe.npu_precision_mode:
        from .mh_moe_quant import get_mx_operands

        operands = get_mx_operands(layer)
    else:
        gate, up = (w.transpose(1, 2).contiguous() for w in moe.W_gate_up.chunk(2, dim=1))
        modalities = layer.modality_gate_up_proj.num_modality
        operands = dict(
            gate_weight=gate,
            up_weight=up,
            down_weight=moe.W_down.transpose(1, 2).contiguous(),
            shared_expert=(layer.shared_gate_up_proj.weight, layer.shared_down_proj.weight),
            modality_expert=(
                layer.modality_gate_up_proj.weight.unflatten(0, (modalities, -1)),
                layer.modality_down_proj.weight.unflatten(0, (modalities, -1)),
            ),
        )
    weights = prepare_mhmoe_weights(
        split_weight=layer.split_linear.weight,
        merge_weight=layer.merge_linear.weight,
        router_weight=moe.router.weight[first:last],
        expert_bias=moe.router.expert_bias[first:last],
        num_experts=moe.num_experts,
        top_k=moe.top_k,
        route_scale=moe.route_scale,
        head_parallel_size=world,
        **operands,
    )

    # SD owns both exchanges. Every rank must enter the same number of
    # collectives, even when its local slice is empty. Bound the exchanged sum.
    chunk_rows = moe.chunk_rows
    limit = max(1, chunk_rows // world) if chunk_rows else max(sizes)
    chunks = (max(sizes) + limit - 1) // limit
    output = torch.empty_like(x) if chunks > 1 else None
    start = 0
    for index, rows in enumerate(x.tensor_split(chunks)):
        counts = tuple(size // chunks + int(index < size % chunks) for size in sizes)
        stop = start + len(rows)
        result = mindiesd_fused_mhmoe(
            rows,
            weights,
            modality_group_sizes=_group_sizes(ctx.sizes, start, stop),
            token_state={"split_sizes": counts} if world > 1 else None,
        )
        if output is None:
            return result
        output[start:stop].copy_(result)
        start = stop
    assert output is not None
    return output


__all__ = ["Magi2MultiHeadMoE", "enable_mhmoe_if_available", "fused_mhmoe", "routed_experts"]

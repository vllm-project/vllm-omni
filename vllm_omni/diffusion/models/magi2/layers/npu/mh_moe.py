# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2025-2026 SandAI. All Rights Reserved.

"""Ascend NPU multi-head MoE implementation for MAGI-2 Preview."""

from __future__ import annotations

import logging
from dataclasses import replace

import torch
import torch_npu

from ..native.mh_moe import (
    Magi2MultiHeadMoE as NativeMagi2MultiHeadMoE,
)
from ..native.mh_moe import swiglu7_pair
from .mindie_fused_mhmoe import (
    FUSED_MHMOE_ENV,
    MindieFusedMHMoEAdapter,
    fused_mhmoe_enabled,
)

logger = logging.getLogger(__name__)
_head_parallel_disabled_warned = False


def npu_mh_moe_forward(
    x: torch.Tensor,
    topk_probs: torch.Tensor,
    topk_indices: torch.Tensor,
    num_experts: int,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
) -> torch.Tensor:
    """Ascend grouped-MatMul path for independently routed MAGI-2 MoE heads."""

    if x.ndim != 3:
        raise ValueError("multi-head MoE input must be [tokens,heads,head_dim]")
    sequence, heads, head_dim = x.shape
    if topk_probs.shape != topk_indices.shape or topk_indices.ndim != 3:
        raise ValueError("top-k probabilities and indices must have [heads,tokens,k]")
    if topk_indices.shape[:2] != (heads, sequence):
        raise ValueError(
            "top-k routing shape does not match the multi-head MoE input: "
            f"{tuple(topk_indices.shape)} vs {tuple(x.shape)}"
        )
    num_flat_experts = heads * num_experts
    if num_flat_experts > 1024:
        raise ValueError(
            "Ascend grouped MatMul supports at most 1024 local expert groups; "
            f"got {heads} heads x {num_experts} experts. Use SP/TP head sharding."
        )
    if w_gate.shape[0] != num_flat_experts:
        raise ValueError(f"expected {num_flat_experts} flattened experts, got {w_gate.shape[0]}")

    top_k = topk_indices.shape[-1]
    flat_x = x.reshape(sequence * heads, head_dim).contiguous()
    head_offsets = torch.arange(heads, device=x.device, dtype=topk_indices.dtype).view(1, heads, 1).mul(num_experts)
    flat_ids = (topk_indices.permute(1, 0, 2).contiguous() + head_offsets).reshape(sequence * heads, top_k)
    flat_ids = flat_ids.to(torch.int32).contiguous()
    flat_probs = topk_probs.permute(1, 0, 2).contiguous().reshape(sequence * heads, top_k)

    routed = torch_npu.npu_moe_init_routing_v2(
        flat_x,
        flat_ids,
        scale=None,
        active_num=flat_x.shape[0] * top_k,
        expert_num=num_flat_experts,
        expert_tokens_num_type=0,
        expert_tokens_num_flag=True,
        active_expert_range=[0, num_flat_experts],
        quant_mode=-1,
        row_idx_type=0,
    )
    sorted_hidden, expanded_row_idx, expert_tokens = routed[:3]
    grouped_kwargs = {
        "split_item": 2,
        "group_list_type": 0,
        "group_type": 0,
        "group_list": expert_tokens.to(torch.int64),
    }
    gate = torch_npu.npu_grouped_matmul(
        x=[sorted_hidden],
        weight=[w_gate],
        **grouped_kwargs,
    )[0]
    up = torch_npu.npu_grouped_matmul(
        x=[sorted_hidden],
        weight=[w_up],
        **grouped_kwargs,
    )[0]
    hidden = swiglu7_pair(gate, up)
    sorted_output = torch_npu.npu_grouped_matmul(
        x=[hidden],
        weight=[w_down],
        **grouped_kwargs,
    )[0]
    output = torch_npu.npu_moe_token_unpermute(
        permuted_tokens=sorted_output,
        sorted_indices=torch.abs(expanded_row_idx),
        probs=flat_probs.to(sorted_output.dtype),
    )
    return output.view_as(x)


class Magi2MultiHeadMoE(NativeMagi2MultiHeadMoE):
    """Checkpoint-compatible MAGI-2 MoE with Ascend fused local kernels."""

    head_parallel_supported = True

    def __init__(self, config, *, ep_group=None) -> None:
        global _head_parallel_disabled_warned
        requested = int(getattr(config, "head_parallel_size", 1) or 1)
        if requested > 1 and not fused_mhmoe_enabled():
            if not _head_parallel_disabled_warned:
                logger.warning(
                    "mhmoe_head_parallel_size=%d%s is ignored because %s is not enabled; keeping the original EP path",
                    requested,
                    " (mhmoe_gather_weight is ignored too)" if getattr(config, "gather_weight", False) else "",
                    FUSED_MHMOE_ENV,
                )
                _head_parallel_disabled_warned = True
            config = replace(config, head_parallel_size=1, gather_weight=False)
        super().__init__(config, ep_group=ep_group)
        # T6: assigned by Magi2PreviewTransformer.set_mhmoe_quant_config();
        # None keeps the S1 BF16 path untouched.
        self.mhmoe_quant_config = None
        # T3/S05: when HEAD parallel is active and the fused path is enabled,
        # lift the replacement point to the Magi2MultiHeadMoELayer boundary
        # and run fused_mhmoe (split/merge + shared experts).
        self._fused_full_enabled = bool(self.head_parallel_size > 1 and fused_mhmoe_enabled())

    def fused_full_enabled(self) -> bool:
        return bool(getattr(self, "_fused_full_enabled", False))

    def set_full_layer(self, value: object | None) -> None:
        """Bind the owning ``Magi2MultiHeadMoELayer`` without an nn.Module child edge.

        ``nn.Module.__setattr__`` registers any Module value in ``_modules`` and
        bypasses descriptors, so assigning the parent layer as an attribute
        would create a parent <-> moe_mlp cycle.  Store it in ``__dict__``
        directly; the property below keeps read access for the adapter.
        """
        object.__setattr__(self, "_full_layer", value)

    @property
    def full_layer(self) -> object | None:
        return self.__dict__.get("_full_layer")

    def forward(
        self,
        x: torch.Tensor,
        modality_group_sizes: object | None = None,
        token_state: dict | None = None,
    ) -> torch.Tensor:
        if self._fused_full_enabled:
            adapter = self._get_fused_adapter()
            if adapter is None:
                raise RuntimeError(
                    "fused_mhmoe backend is unavailable; mhmoe_head_parallel_size>1 requires "
                    "the MindIE-SD fused_mhmoe entry"
                )
            if token_state is None:
                result = adapter.forward_full(x, modality_group_sizes)
            else:
                result = adapter.forward_full(x, modality_group_sizes, token_state=token_state)
            if result is None:
                raise RuntimeError(
                    "fused_mhmoe backend is unavailable; the original EP path cannot serve "
                    "mhmoe_head_parallel_size>1 without a weight re-layout"
                )
            return result
        return super().forward(x)

    def _get_fused_adapter(self):
        state = getattr(self, "_mindie_fused_mhmoe_state", None)
        if state is None:
            if self._fused_full_enabled:
                self._mindie_fused_mhmoe_adapter = MindieFusedMHMoEAdapter.from_layer(self)
                state = "enabled"
            else:
                state = "disabled"
            self._mindie_fused_mhmoe_state = state
        if state == "enabled":
            return self._mindie_fused_mhmoe_adapter
        return None

    def _apply(self, fn, recurse=True):
        """Move parameters and drop fused_mhmoe device views afterwards.

        ``transformer.to("cpu")`` in the conditioning memory window must
        actually release the MoE weights; the adapter's cached detached views
        (and the sharded weight store's buffers) would otherwise keep the old
        NPU storages pinned because they are plain Python objects invisible to
        ``nn.Module._apply``.
        """
        result = super()._apply(fn, recurse)
        adapter = self.__dict__.get("_mindie_fused_mhmoe_adapter")
        if adapter is not None:
            adapter.release_device_state()
        return result

    def ensure_fused_adapter(self) -> None:
        """Create the adapter and bind device views before the layer loop.

        Called once per transformer forward (after the transformer has been
        staged back to the accelerator).  Binding here restores the weight
        store's full-layer registration before ``prefetch_moe_self()`` /
        ``prefetch_moe_next()`` run, so async gathers can still prefetch the
        next layer.  ``_apply`` drops these transient views whenever the module
        is moved back to host, so nothing pins device storage across the
        conditioning memory window.
        """
        if self._fused_full_enabled:
            adapter = self._get_fused_adapter()
            if adapter is not None:
                adapter._ensure_view()

    def prefetch_moe_self(self) -> None:
        adapter = self._get_fused_adapter()
        if adapter is not None:
            adapter.prefetch(getattr(self, "layer_id", None))

    def prefetch_moe_next(self) -> None:
        adapter = self._get_fused_adapter()
        if adapter is not None:
            adapter.prefetch_next(getattr(self, "layer_id", None))

    def _local_forward(self, x_heads: torch.Tensor) -> torch.Tensor:
        probabilities, indices = self._route(x_heads)
        return npu_mh_moe_forward(
            x_heads,
            probabilities,
            indices,
            self.num_experts,
            self.W_gate,
            self.W_up,
            self.W_down,
        )


__all__ = ["Magi2MultiHeadMoE"]

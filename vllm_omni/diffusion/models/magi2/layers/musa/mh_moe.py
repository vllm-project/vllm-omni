# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2025-2026 SandAI. All Rights Reserved.

"""MUSA MAGI-2 BF16 grouped-expert dispatch."""

from __future__ import annotations

import math
import os

import torch

from ...parallel import Magi2ParallelGroup
from ..native.mh_moe import Magi2MultiHeadMoE as NativeMagi2MultiHeadMoE
from ..native.mh_moe import Magi2MultiHeadMoEConfig, torch_mh_moe_forward
from .fused_moe_kernels import global_sort_routes, invoke_fused_moe_bf16, triton_mh_moe_forward

_BF16_MOE_CONFIG = {
    "BLOCK_SIZE_M": 128,
    "BLOCK_SIZE_N": 128,
    "BLOCK_SIZE_K": 64,
    "GROUP_SIZE_M": 16,
    "num_warps": 16,
    "num_stages": 1,
}


def _align_bf16_routes(
    route_ids: torch.Tensor,
    num_experts: int,
    block_size: int,
    buffers: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build route metadata without reading the padded count back to the CPU."""

    flat_ids = route_ids.reshape(-1).to(torch.int32)
    route_count = flat_ids.numel()
    # One sort yields both the route order and the sorted expert ids.
    sorted_experts, order = torch.sort(flat_ids)
    sorted_experts = sorted_experts.long()
    # Expert e owns sorted positions [begins[e], begins[e + 1]), found without atomics.
    expert_bounds = torch.arange(num_experts + 1, device=flat_ids.device, dtype=torch.int64)
    begins = torch.searchsorted(sorted_experts, expert_bounds)
    counts = begins[1:] - begins[:-1]
    padded_counts = ((counts + block_size - 1) // block_size) * block_size
    padded_ends = torch.cumsum(padded_counts, 0)
    positions = torch.arange(route_count, device=flat_ids.device, dtype=torch.int64)
    destinations = (padded_ends - padded_counts - begins[:-1])[sorted_experts] + positions
    if buffers is None:
        buffers = _allocate_bf16_route_buffers(route_count, num_experts, block_size, flat_ids.device)
    sorted_ids, expert_ids, num_padded = buffers
    sorted_ids.fill_(route_count)
    sorted_ids[destinations] = order.to(torch.int32)
    block_starts = torch.arange(0, expert_ids.numel() * block_size, block_size, device=flat_ids.device)
    expert_ids.copy_(torch.searchsorted(padded_ends, block_starts, right=True))
    num_padded.copy_(padded_ends[-1:])
    return sorted_ids, expert_ids, num_padded


def _allocate_bf16_route_buffers(
    route_count: int, num_experts: int, block_size: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Each expert adds at most block_size - 1 padding rows. The kernel uses
    # the device-side padded count to skip programs beyond the live prefix.
    capacity = math.ceil((route_count + num_experts * (block_size - 1)) / block_size) * block_size
    return (
        torch.empty(capacity, device=device, dtype=torch.int32),
        torch.empty(capacity // block_size, device=device, dtype=torch.int32),
        torch.empty(1, device=device, dtype=torch.int32),
    )


def _pack_bf16_w13(w_gate: torch.Tensor, w_up: torch.Tensor) -> torch.Tensor:
    """Pack gate/up weights into adjacent rows for the grouped W13 GEMM."""

    num_experts, hidden_size, intermediate_size = w_gate.shape
    return torch.stack((w_gate.transpose(1, 2), w_up.transpose(1, 2)), dim=2).reshape(
        num_experts, 2 * intermediate_size, hidden_size
    )


def _can_own_fused_w13(weight: torch.Tensor) -> bool:
    """Whether this residency can hold the owned fused weight layout.

    Only BF16 accelerator weights pay for it.  Host and meta parameters never
    reach the fused grouped GEMM, and owning a bank there would spend host
    memory on a layout nothing reads.
    """

    return weight.dtype == torch.bfloat16 and weight.device.type not in ("cpu", "meta")


def _bf16_fused_moe_forward(
    x_heads: torch.Tensor,
    probabilities: torch.Tensor,
    indices: torch.Tensor,
    packed_w13: torch.Tensor,
    w_down: torch.Tensor,
    route_buffers: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    *,
    config: dict[str, int],
) -> torch.Tensor:
    """Run the BF16 grouped GEMM path with head-local routing."""

    num_tokens, num_heads, hidden_size = x_heads.shape
    top_k = probabilities.shape[-1]
    num_experts = packed_w13.shape[0]
    if num_experts % num_heads:
        raise ValueError("expert bank must be divisible by local MoE heads")
    experts_per_head = num_experts // num_heads
    if num_tokens == 0:
        return torch.zeros_like(x_heads)
    # Routes are token-major (token * heads + head), so the GEMMs read x_heads
    # and write the output in its [tokens, heads] layout without permute copies.
    head_offsets = torch.arange(0, num_experts, experts_per_head, device=x_heads.device, dtype=torch.int32)
    token_major_ids = indices.transpose(0, 1).to(torch.int32, memory_format=torch.contiguous_format)
    route_ids = (token_major_ids + head_offsets.view(1, num_heads, 1)).view(num_tokens * num_heads, top_k)
    route_weights = probabilities.transpose(0, 1).reshape(num_tokens * num_heads, top_k).contiguous()
    sorted_ids, expert_ids, num_padded = _align_bf16_routes(route_ids, num_experts, 128, route_buffers)

    hidden = x_heads.reshape(num_tokens * num_heads, hidden_size)
    intermediate_size = packed_w13.shape[1] // 2
    intermediate = torch.empty(
        (num_tokens * num_heads * top_k, intermediate_size), device=x_heads.device, dtype=x_heads.dtype
    )
    invoke_fused_moe_bf16(
        hidden,
        packed_w13,
        intermediate,
        route_weights,
        sorted_ids,
        expert_ids,
        num_padded,
        top_k=top_k,
        config=config,
        fuse_swiglu=True,
    )
    route_output = torch.empty((num_tokens * num_heads, top_k, hidden_size), device=x_heads.device, dtype=x_heads.dtype)
    invoke_fused_moe_bf16(
        intermediate,
        w_down.transpose(1, 2),
        route_output,
        route_weights,
        sorted_ids,
        expert_ids,
        num_padded,
        top_k=1,
        config=config,
        fuse_swiglu=False,
    )
    return route_output.sum(dim=1).view(num_tokens, num_heads, hidden_size)


class _BF16WeightLayout(NativeMagi2MultiHeadMoE):
    """Shared fused-weight ownership; backend subclasses select execution."""

    def __init__(
        self,
        config: Magi2MultiHeadMoEConfig,
        *,
        ep_group: Magi2ParallelGroup | None = None,
    ) -> None:
        super().__init__(config, ep_group=ep_group)
        # Copy-packed W13 fallback, used only when the owned bank below is
        # absent (direct layer construction, host-loaded weights, foreign
        # ``.data`` rebinding).  Non-persistent; built lazily on first use.
        self.register_buffer("_bf16_packed_w13", None, persistent=False)
        self._bf16_packed_w13_key: tuple | None = None
        self._bf16_route_buffers: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        # Owned fused W13 bank.  It stays a plain attribute rather than a
        # buffer: gate/up are views into it, and a buffer would be migrated on
        # its own by ``.to()`` and pin a second full-size bank.
        # ``_owns_fused_layout`` is the sticky request; it outlives the drop
        # ``_apply`` performs, so a device move can rebuild the bank.
        self._owned_w13: torch.Tensor | None = None
        self._owns_fused_layout = False

    def _apply(self, fn, recurse: bool = True):
        # Do not migrate an extra full-size derived weight bank on .to().
        self._bf16_packed_w13 = None
        self._bf16_packed_w13_key = None
        self._bf16_route_buffers = None
        # Detach the bank while the parameters move, then re-attach it and let
        # ``_get_owned_w13`` decide: it survives a move that leaves the aliases
        # alone, and is rebuilt below for modules that own the layout.
        owned_w13 = self._owned_w13
        self._owned_w13 = None
        applied = super()._apply(fn, recurse=recurse)
        self._owned_w13 = owned_w13
        if self._owns_fused_layout and self._get_owned_w13() is None:
            # Giving the layout up here would put a second full-size W13 copy
            # back beside gate/up for every later forward.  The resident
            # pipeline stages the transformer to the host and back around
            # prompt encoding, so this is the routine path, not an edge case.
            self.prepare_owned_layout()
        return applied

    def _get_bf16_packed_w13(self) -> torch.Tensor:
        # When gate/up already live inside one packed bank, that bank *is* the
        # fused layout: return it and never allocate a derived copy beside it.
        owned = self._get_owned_w13()
        if owned is not None:
            return owned
        # In-place loading increments _version; mmap/.data replacement may
        # not. Include object/storage identity and handle inference tensors,
        # which intentionally do not expose a version counter.
        key = tuple(
            (id(weight), weight.data_ptr(), None if weight.is_inference() else weight._version)
            for weight in (self.W_gate, self.W_up)
        )
        packed = self._bf16_packed_w13
        if (
            packed is None
            or self._bf16_packed_w13_key != key
            or packed.device != self.W_gate.device
            or packed.dtype != self.W_gate.dtype
        ):
            # [E, I, 2, D] -> [E, 2I, D]: adjacent rows are gate/up pairs.
            with torch.no_grad():
                packed = _pack_bf16_w13(self.W_gate, self.W_up)
            self._bf16_packed_w13 = packed
            self._bf16_packed_w13_key = key
        return packed

    def _rebind_w13_to_owned_bank(self) -> None:
        """Rebind gate/up into one interleaved packed bank.

        ``_pack_bf16_w13`` produces the fused layout by copying, so a module
        that only uses the packed form still carries the original two banks as
        well.  Allocating one ``[E, 2I, D]`` bank and pointing gate/up at strided
        views inside it makes the fused layout the *only* copy, which is what
        the grouped GEMM wants.  Values, dtypes and state_dict keys are
        unchanged; only the storages differ.
        """

        if self.W_gate.dtype != torch.bfloat16 or self.W_up.dtype != torch.bfloat16:
            raise ValueError("Owned W13 requires BF16 gate and up weights")
        if self._get_owned_w13() is not None:
            return
        packed = torch.empty(
            (self.local_flatten_num_experts, 2 * self.d_expert, self.d_head),
            dtype=self.W_gate.dtype,
            device=self.W_gate.device,
        )
        views = packed.view(self.local_flatten_num_experts, self.d_expert, 2, self.d_head)
        gate = views[:, :, 0, :].transpose(1, 2)
        up = views[:, :, 1, :].transpose(1, 2)
        # Storage surgery on parameters that require grad: copy under no_grad so
        # autograd does not try to track a write into a fresh plain tensor.
        with torch.no_grad():
            gate.copy_(self.W_gate)
            up.copy_(self.W_up)
        self.W_gate.data = gate
        self.W_up.data = up
        self._owned_w13 = packed

    def _get_owned_w13(self) -> torch.Tensor | None:
        """Return the owned W13 bank, or ``None`` once it stops matching."""

        packed = self._owned_w13
        if packed is None:
            return None
        # ``.data = ...`` replacement and dtype or device moves rebind the
        # parameters without touching ``_owned_w13``, so verify device, dtype,
        # pointers and strides.
        expected_stride = (2 * self.d_expert * self.d_head, 1, 2 * self.d_head)
        if (
            packed.device != self.W_gate.device
            or packed.dtype != self.W_gate.dtype
            or self.W_up.device != packed.device
            or self.W_up.dtype != packed.dtype
            or self.W_gate.data_ptr() != packed.data_ptr()
            or self.W_up.data_ptr() != packed.data_ptr() + self.d_head * packed.element_size()
            or self.W_gate.stride() != expected_stride
            or self.W_up.stride() != expected_stride
        ):
            self._owned_w13 = None
            return None
        return packed

    def prepare_owned_layout(self) -> None:
        """Own the fused W13 bank and keep owning it across device moves.

        A no-op on host and meta weights, where the fused path never runs.
        """

        if not _can_own_fused_w13(self.W_gate):
            return
        self._rebind_w13_to_owned_bank()
        self._owns_fused_layout = True

    def prepare_bf16_weights(self) -> None:
        """Materialize derived BF16 weights outside the inference hot path."""

        # Reload may mutate inference tensors without a version counter.
        self._bf16_packed_w13 = None
        self._bf16_packed_w13_key = None
        # Owning the bank *is* the materialization: it already holds the fused
        # layout the grouped GEMM reads, so it replaces the copying pack as well
        # as the separate gate and up banks.
        self.prepare_owned_layout()

    def _get_bf16_route_buffers(self, route_count: int, device: torch.device):
        buffers = self._bf16_route_buffers
        capacity = math.ceil((route_count + self.local_flatten_num_experts * 127) / 128) * 128
        if buffers is None or buffers[0].numel() != capacity or buffers[0].device != device:
            buffers = _allocate_bf16_route_buffers(route_count, self.local_flatten_num_experts, 128, device)
            self._bf16_route_buffers = buffers
        return buffers


class Magi2MultiHeadMoE(_BF16WeightLayout):
    """MUSA experts retain native routing and their original BF16 settings."""

    def _local_forward(self, x_heads: torch.Tensor) -> torch.Tensor:
        probabilities, indices = self._route(x_heads)
        if (
            x_heads.device.type == "musa"
            and x_heads.dtype == torch.bfloat16
            and os.environ.get("MAGI2_DETERMINISTIC", "0") != "1"
            and not torch.compiler.is_compiling()
        ):
            return _bf16_fused_moe_forward(
                x_heads,
                probabilities,
                indices,
                self._get_bf16_packed_w13(),
                self.W_down,
                self._get_bf16_route_buffers(x_heads.shape[0] * self.local_num_heads * self.top_k, x_heads.device),
                config=_BF16_MOE_CONFIG,
            )
        gather_ids, sorted_probs, offsets = global_sort_routes(probabilities, indices, self.num_experts)
        if x_heads.device.type == "musa":
            return triton_mh_moe_forward(
                x_heads,
                gather_ids,
                sorted_probs,
                offsets,
                self.W_gate,
                self.W_up,
                self.W_down,
                deterministic=os.environ.get("MAGI2_DETERMINISTIC", "0") == "1",
            )
        return torch_mh_moe_forward(x_heads, gather_ids, sorted_probs, offsets, self.W_gate, self.W_up, self.W_down)

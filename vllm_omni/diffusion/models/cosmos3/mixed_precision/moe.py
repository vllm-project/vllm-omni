# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Routed-expert (FusedMoE) discovery checks and dispatch for Cosmos3 mixed precision."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from vllm.model_executor.layers.fused_moe.oracle.fp8 import Fp8MoeBackend
from vllm.model_executor.layers.quantization.modelopt import ModelOptFp8MoEMethod
from vllm.triton_utils import HAS_TRITON, tl, triton

from .strategy import _validate_positive_finite_scale

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput

    from .runtime import Cosmos3MixedPrecisionRuntime, PrecisionPath

SUPPORTED_BACKENDS: frozenset[Fp8MoeBackend] = frozenset({Fp8MoeBackend.TRITON, Fp8MoeBackend.FLASHINFER_CUTLASS})


if HAS_TRITON:

    @triton.jit
    def _dequant_experts_kernel(
        weight,
        scale,
        output,
        expert_elems: tl.constexpr,
        scale_stride: tl.constexpr,
        swap_halves: tl.constexpr,
        block: tl.constexpr,
    ):
        expert = tl.program_id(1).to(tl.int64)
        offset = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
        source = offset
        if swap_halves:
            half = expert_elems // 2
            source = tl.where(offset < half, offset + half, offset - half)
        value = tl.load(weight + expert * expert_elems + source, offset < expert_elems, other=0.0).to(tl.float32)
        factor = tl.load(scale + expert * scale_stride)
        # Match PyTorch BF16 rounding (same as linear materialize).
        result = (value * factor).to(tl.bfloat16, fp_downcast_rounding="rtne")
        tl.store(output + expert * expert_elems + offset, result, offset < expert_elems)


def _dequant_expert_weight(weight: torch.Tensor, scale: torch.Tensor, *, swap_halves: bool = False) -> torch.Tensor:
    if HAS_TRITON and weight.is_cuda and weight.is_contiguous():
        output = torch.empty_like(weight, dtype=torch.bfloat16)
        expert_elems = weight.shape[1] * weight.shape[2]
        _dequant_experts_kernel[(triton.cdiv(expert_elems, 1024), weight.shape[0])](
            weight, scale, output, expert_elems, scale.stride(0), swap_halves, 1024, num_warps=4
        )
        return output
    if swap_halves:
        up, gate = weight.chunk(2, dim=1)
        weight = torch.cat([gate, up], dim=1)
    return weight.to(torch.float32, copy=True).mul_(scale).to(torch.bfloat16)


@dataclass(frozen=True)
class RecordedMoE:
    """One routed-expert layer found by ``install``."""

    routed_experts: torch.nn.Module
    base_method: ModelOptFp8MoEMethod
    module_name: str
    path: PrecisionPath


def ensure_supported_moe_method(method: object, module_name: str) -> None:
    """Reject routed experts whose execution MAPS cannot reproduce in A16."""
    if type(method) is not ModelOptFp8MoEMethod:
        raise ValueError(
            f"Cosmos3 mixed precision supports only ModelOpt FP8 routed experts; "
            f"{module_name} uses {type(method).__name__}"
        )
    if method.fp8_backend not in SUPPORTED_BACKENDS:
        supported = ", ".join(sorted(backend.name for backend in SUPPORTED_BACKENDS))
        raise ValueError(
            f"Cosmos3 mixed precision does not support FP8 MoE backend "
            f"{method.fp8_backend.name} for {module_name}; supported: {supported}"
        )
    # Before weight loading this falls back to ``experts_cls.is_monolithic()``.
    if method.is_monolithic:
        raise ValueError(
            f"Cosmos3 mixed precision does not support monolithic MoE kernels ({module_name}); "
            "they route inside the kernel"
        )
    parallel = method.moe.moe_parallel_config
    if parallel.use_ep or parallel.ep_size != 1:
        raise ValueError(f"Cosmos3 mixed precision does not support expert parallel routed experts ({module_name})")
    if parallel.enable_eplb:
        raise ValueError(f"Cosmos3 mixed precision does not support EPLB for routed experts ({module_name})")
    if parallel.tp_size != 1 or parallel.dp_size != 1:
        raise ValueError(
            f"Cosmos3 mixed precision does not support tensor/data parallel routed experts "
            f"({module_name}: tp_size={parallel.tp_size}, dp_size={parallel.dp_size})"
        )


def _expert_scale(layer: torch.nn.Module, name: str, num_experts: int, device: torch.device) -> torch.Tensor:
    scale = getattr(layer, name)
    if scale.numel() != num_experts:
        raise ValueError(
            f"Cosmos3 mixed precision needs one {name} per expert ({num_experts}), got shape {tuple(scale.shape)}"
        )
    values = scale.detach().to(device=device, dtype=torch.float32)
    return values.reshape(num_experts, 1, 1)


def dequantize_fp8_experts(layer: torch.nn.Module, backend: Fp8MoeBackend) -> tuple[torch.Tensor, torch.Tensor]:
    """Rebuild BF16 ``w13`` ([E, 2I, H], [gate; up]) and ``w2`` ([E, H, I]) from the live FP8 experts."""
    # Read on every call: FSDP replaces these with freshly gathered tensors.
    w13 = layer.w13_weight
    w2 = layer.w2_weight
    num_experts = w13.shape[0]
    w13_scale = _expert_scale(layer, "w13_weight_scale", num_experts, w13.device)
    w2_scale = _expert_scale(layer, "w2_weight_scale", num_experts, w2.device)
    # vLLM stores FlashInfer's w13 as [up; gate] (swap_w13_to_w31).
    return (
        _dequant_expert_weight(w13, w13_scale, swap_halves=backend == Fp8MoeBackend.FLASHINFER_CUTLASS),
        _dequant_expert_weight(w2, w2_scale),
    )


def apply_high_moe(
    layer: torch.nn.Module,
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    backend: Fp8MoeBackend,
) -> torch.Tensor:
    """Run the routed experts in A16 from the layer's live FP8 weights."""
    # vLLM defines fused_experts only when Triton is available.
    from vllm.model_executor.layers.fused_moe import fused_experts

    w13, w2 = dequantize_fp8_experts(layer, backend)
    return fused_experts(
        x,
        w13,
        w2,
        topk_weights,
        topk_ids,
        activation=layer.activation,
        apply_router_weight_on_input=layer.apply_router_weight_on_input,
        global_num_experts=layer.global_num_experts,
        expert_map=layer.expert_map,
        quant_config=None,
    )


def install_moe_dispatch(
    method: ModelOptFp8MoEMethod,
    runtime: Cosmos3MixedPrecisionRuntime,
    path: PrecisionPath,
    module_name: str,
) -> None:
    """Dispatch one routed-expert layer between vLLM's FP8 method and A16."""
    if "apply" in vars(method):
        raise RuntimeError(f"Cosmos3 mixed precision already overrides apply for {module_name}")

    # The MoE weight loader branches on the method's class name, so the method
    # cannot be wrapped like the linears; override `apply` on this one object instead.
    def apply(
        layer: torch.nn.Module,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: torch.nn.Module | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor | UnfinalizedMoEOutput:
        # Shared experts are OK as long as they don't run inside the kernel.
        if shared_experts is not None and method.mk_can_overlap_shared_experts:
            raise NotImplementedError(
                f"Cosmos3 mixed precision does not support shared experts run inside the MoE kernel ({module_name})"
            )
        if not runtime.use_high_precision(path):
            return type(method).apply(method, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input)
        return apply_high_moe(layer, x, topk_weights, topk_ids, method.fp8_backend)

    def process_weights_after_loading(layer: torch.nn.Module) -> None:
        """Raise ValueError for invalid expert scales after ModelOpt finalizes them."""
        type(method).process_weights_after_loading(method, layer)
        for name in ("w13_weight_scale", "w2_weight_scale"):
            _validate_positive_finite_scale(getattr(layer, name), f"{module_name}.{name}")

    method.process_weights_after_loading = process_weights_after_loading
    method.apply = apply

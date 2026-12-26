# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# ruff: noqa: N803
"""General logit-biased top-k softmax MoE routing with fused Triton kernel.

Unlike ``ops.topk_softmax(..., e_score_correction_bias=...)`` which adds the bias
after softmax (``softmax(logits) + bias``), Haru-122B-A10B adds the learned
``expert_bias`` directly to the raw float32 router logits for expert selection
(``topk(logits + bias)``) and computes the mixture weights as the softmax of the
unbiased logits of the selected experts.

Reuses vLLM's ``GateLinear(out_dtype=torch.float32)`` (eliminating the redundant
FP32 router GEMM) and fuses selection + gather + softmax into a single CUDA-graph-safe
Triton kernel.
"""

from __future__ import annotations

import torch
from torch import nn
from vllm.distributed.eplb.eplb_state import EplbLayerState
from vllm.model_executor.layers.fused_moe.config import RoutingMethodType
from vllm.model_executor.layers.fused_moe.router.base_router import BaseRouter

from vllm_omni.model_executor.models.haru.pdl import is_pdl_supported

try:
    from vllm.triton_utils import HAS_TRITON as _HAS_TRITON
    from vllm.triton_utils import tl, triton
except ImportError:
    _HAS_TRITON = False

# On SM120, CuteDSL's PDL dot-product GEMM beats cuBLAS up to M=4 (3.2x faster at M=2);
# above M=4 cuBLAS out_dtype=fp32 wins.
_SM120_LL_BF16_MAX_TOKENS = 4


if _HAS_TRITON:

    @triton.jit
    def _biased_logits_topk_softmax_kernel(
        logits_ptr,
        bias_ptr,
        weights_ptr,
        ids_ptr,
        stride_lm,
        stride_wm,
        stride_im,
        M,
        E: tl.constexpr,
        K: tl.constexpr,
        BLOCK_E: tl.constexpr,
        BLOCK_K: tl.constexpr,
        USE_PDL: tl.constexpr,
        EARLY_SIGNAL: tl.constexpr,
    ):
        """Select top-K experts by ``logits + bias`` and write ``softmax(logits[topk])``."""
        m = tl.program_id(0)
        if m >= M:
            if USE_PDL:
                tl.extra.cuda.gdc_wait()
                tl.extra.cuda.gdc_launch_dependents()
            return
        offs = tl.arange(0, BLOCK_E)
        mask = offs < E
        # Prefetch expert_bias before waiting on the router GEMM output.
        bias = tl.load(bias_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if USE_PDL and EARLY_SIGNAL:
            tl.extra.cuda.gdc_launch_dependents()
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        logits = tl.load(logits_ptr + m * stride_lm + offs, mask=mask, other=-float("inf")).to(tl.float32)
        raw_scores = logits + bias
        scores = tl.where(
            mask, tl.where(raw_scores > -3.4028234663852886e38, raw_scores, -3.4028234663852886e38), -float("inf")
        )

        neg_inf = -float("inf")
        k_offs = tl.arange(0, BLOCK_K)
        k_mask = k_offs < K
        sel_logits = tl.full([BLOCK_K], neg_inf, dtype=tl.float32)
        max_val = neg_inf
        for k_idx in tl.static_range(K):
            _, best_id = tl.max(scores, axis=0, return_indices=True)
            best_logit = tl.sum(tl.where(offs == best_id, logits, 0.0), axis=0)
            tl.store(ids_ptr + m * stride_im + k_idx, best_id.to(tl.int32))
            sel_logits = tl.where(k_offs == k_idx, best_logit, sel_logits)
            max_val = tl.maximum(max_val, best_logit)
            scores = tl.where(offs == best_id, neg_inf, scores)

        exps = tl.where(k_mask, tl.exp(sel_logits - max_val), 0.0)
        w = exps / tl.sum(exps, axis=0)
        tl.store(weights_ptr + m * stride_wm + k_offs, w, mask=k_mask)
        if USE_PDL and not EARLY_SIGNAL:
            tl.extra.cuda.gdc_launch_dependents()


def fused_biased_logits_topk_softmax(
    gating_output: torch.Tensor,
    expert_bias: torch.Tensor,
    top_k: int,
    indices_type: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select top-k experts using ``gating_output + expert_bias`` and softmax unbiased logits."""
    out_id_dtype = torch.int32 if indices_type is None else indices_type
    if (
        _HAS_TRITON
        and gating_output.is_cuda
        and gating_output.stride(-1) == 1
        and gating_output.shape[-1] <= 1024
        and top_k <= 32
    ):
        M, E = gating_output.shape
        if M == 0:
            return (
                torch.empty((0, top_k), device=gating_output.device, dtype=torch.float32),
                torch.empty((0, top_k), device=gating_output.device, dtype=out_id_dtype),
            )
        weights = torch.empty((M, top_k), device=gating_output.device, dtype=torch.float32)
        ids = torch.empty((M, top_k), device=gating_output.device, dtype=torch.int32)
        block_e = triton.next_power_of_2(E)
        block_k = triton.next_power_of_2(top_k)
        num_warps = 2 if block_e <= 256 else 4
        use_pdl = is_pdl_supported()
        early_signal = use_pdl and M <= _SM120_LL_BF16_MAX_TOKENS
        launch_kw = {"launch_pdl": True} if use_pdl else {}
        _biased_logits_topk_softmax_kernel[(M,)](
            gating_output,
            expert_bias,
            weights,
            ids,
            gating_output.stride(0),
            weights.stride(0),
            ids.stride(0),
            M,
            E=E,
            K=top_k,
            BLOCK_E=block_e,
            BLOCK_K=block_k,
            USE_PDL=use_pdl,
            EARLY_SIGNAL=early_signal,
            num_warps=num_warps,
            **launch_kw,
        )
        if out_id_dtype != torch.int32:
            ids = ids.to(out_id_dtype)
        return weights, ids

    logits = gating_output.float()
    experts = torch.topk(logits + expert_bias.float(), top_k, dim=-1, sorted=False).indices
    weights = logits.gather(-1, experts).softmax(-1)
    return weights, experts.to(out_id_dtype)


class BiasedLogitsTopKRouter(BaseRouter):
    """MoE router selecting top-k experts by ``router_logits + expert_bias`` with unbiased softmax weights."""

    def __init__(
        self,
        top_k: int,
        global_num_experts: int,
        mlp: nn.Module,
        eplb_state: EplbLayerState | None = None,
    ):
        super().__init__(
            top_k=top_k,
            global_num_experts=global_num_experts,
            eplb_state=eplb_state,
        )
        # Avoid registering mlp as a submodule (would create an nn.Module cycle).
        self.__dict__["_mlp_ref"] = mlp

    @property
    def supports_monolithic_kernels(self) -> bool:
        # Selection uses biased logits but mixture weights use unbiased logits.
        return False

    @property
    def routing_method_type(self) -> RoutingMethodType:
        return RoutingMethodType.Custom

    def _compute_routing(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        indices_type: torch.dtype | None,
        *,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del hidden_states, input_ids
        mlp = self.__dict__["_mlp_ref"]
        return fused_biased_logits_topk_softmax(
            router_logits,
            mlp.expert_bias,
            self.top_k,
            indices_type=indices_type,
        )


def add_expert_bias(layers: nn.ModuleList, top_k: int) -> None:
    """Attach ``expert_bias`` buffers and fused logit-biased routers to every MoE layer."""
    for layer in layers:
        mlp = getattr(layer, "mlp", None)
        if mlp is None or not hasattr(mlp, "experts") or not hasattr(mlp, "gate"):
            continue
        gate, experts = mlp.gate, mlp.experts
        if getattr(experts, "is_monolithic", False):
            raise ValueError(
                "This MoE backend chooses experts inside a monolithic kernel and would ignore "
                "Haru's expert_bias; set moe_backend to cutlass/marlin/humming (NVFP4) or triton (bfloat16)."
            )
        count = int(gate.weight.shape[0])
        mlp.register_buffer("expert_bias", torch.zeros(count, dtype=torch.float32, device=gate.weight.device))
        # Request exact float32 router logits directly from GateLinear via set_out_dtype
        # so cuBLAS fused bf16->fp32 epilogue (and CuteDSL ll_bf16_gemm on SM90+/SM120) activate.
        if not hasattr(gate, "out_dtype"):
            raise RuntimeError(
                f"MoE gate {type(gate).__name__} does not expose out_dtype; cannot guarantee float32 router logits"
            )
        if hasattr(gate, "set_out_dtype") and gate.out_dtype is None:
            gate.set_out_dtype(torch.float32)
        else:
            gate.out_dtype = torch.float32
        # Enable CuteDSL PDL dot-product router GEMM strictly on SM120 for small decode batches
        # (M <= 4), where GateLinear's default SM100-only check leaves SM120 on slower generic GEMM.
        if (
            is_pdl_supported()
            and getattr(gate, "is_unquantized", False)
            and getattr(gate, "bias", None) is None
            and gate.weight.dtype == torch.bfloat16
            and gate.weight.shape[1] % 8 == 0
            and not getattr(gate, "allow_ll_bf16_gemm", False)
        ):
            try:
                import vllm.envs as vllm_envs
                from vllm.model_executor.kernels.linear.cute_dsl.ll_bf16 import (
                    is_available as is_ll_bf16_gemm_available,
                )
                from vllm.platforms import current_platform

                cap = current_platform.get_device_capability()
                if (
                    cap is not None
                    and (cap.major, cap.minor) == (12, 0)
                    and not vllm_envs.VLLM_BATCH_INVARIANT
                    and is_ll_bf16_gemm_available()
                ):
                    gate.allow_ll_bf16_gemm = True
                    gate.LL_BF16_MAX_TOKENS = _SM120_LL_BF16_MAX_TOKENS
            except (ImportError, AttributeError, RuntimeError):
                pass
        experts.router = BiasedLogitsTopKRouter(
            top_k=top_k,
            global_num_experts=count,
            mlp=mlp,
            eplb_state=getattr(experts.router, "eplb_state", None),
        )

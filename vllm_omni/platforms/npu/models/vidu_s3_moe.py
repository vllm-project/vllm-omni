# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Vidu S3 BF16 and online MXFP8 expert execution on Ascend NPUs."""

from dataclasses import dataclass
from functools import lru_cache

import torch
import torch.nn.functional as F
import torch_npu
from torch import Tensor
from vllm.forward_context import ForwardContext, override_forward_context
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.ops.fused_moe.dataclass.fused_experts import build_fused_experts_input
from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput
from vllm_ascend.ops.fused_moe.dataclass.token_dispatcher import (
    MoEAllGatherCombineMetadata,
    MoETokenDispatchInput,
    MoETokenDispatchOutput,
)
from vllm_ascend.ops.fused_moe.moe_comm_method import AllGatherCommImpl
from vllm_ascend.ops.fused_moe.token_dispatcher import TokenDispatcherWithAllGather
from vllm_ascend.quantization.quant_type import QuantType

from .vidu_s3 import grouped_mxfp8_linear


@dataclass(frozen=True)
class _ViduDispatchConfig:
    """Only the local dispatch parameters used by Ascend fused_experts.

    vLLM's full FusedMoEConfig rejects non-gated activations on NPU.
    Vidu owns the rank layout and the MLP, including the single-input GELU.
    """

    num_experts: int
    num_local_experts: int
    expert_start: int
    experts_per_token: int
    activation_situ_beta: float | None = None
    activation_situ_linear_beta: float | None = None


class _ViduEPDispatcher(TokenDispatcherWithAllGather):
    """Dispatch routes on Vidu's existing four-rank group.

    Ascend's default EP dispatcher derives the range from vLLM's text EP
    group. Vidu uses its own group and has already gathered the tokens.
    """

    def __init__(self, config: _ViduDispatchConfig):
        super().__init__(
            top_k=config.experts_per_token,
            num_experts=config.num_experts,
            num_local_experts=config.num_local_experts,
        )
        self.first = config.expert_start
        self.last = self.first + config.num_local_experts

    def token_dispatch(self, token_dispatch_input: MoETokenDispatchInput) -> MoETokenDispatchOutput:
        x = token_dispatch_input.hidden_states
        ids = token_dispatch_input.topk_ids
        owned = (ids >= self.first) & (ids < self.last)
        per_token_scale = token_dispatch_input.routing.pertoken_scale
        routed, rows, counts, scale = DeviceOperator.npu_moe_init_routing(
            x,
            ids,
            active_num=ids.numel(),
            expert_num=self.num_experts,
            active_expert_range=[self.first, self.last],
            scale=per_token_scale,
            quant_mode=-1,
        )
        return MoETokenDispatchOutput(
            hidden_states=routed,
            dynamic_scale=scale if per_token_scale is not None else None,
            group_list=counts.long(),
            group_list_type=1,
            combine_metadata=MoEAllGatherCombineMetadata(
                topk_weights=token_dispatch_input.topk_weights * owned,
                expanded_row_idx=rows,
                restore_shape=x.shape,
            ),
        )


class _ViduExperts(AllGatherCommImpl):
    """Keep Vidu's non-gated GELU between the two local projections."""

    def _get_token_dispatcher(self):
        if self.moe_config.num_local_experts != self.moe_config.num_experts:
            return _ViduEPDispatcher(self.moe_config)
        return super()._get_token_dispatcher()

    def _apply_mlp(self, inputs: MoEMlpComputeInput):
        def project(x: Tensor, weight: Tensor, scale: Tensor | None, dynamic_scale: Tensor | None = None) -> Tensor:
            if scale is not None:
                return grouped_mxfp8_linear(
                    x,
                    weight,
                    scale,
                    inputs.group_list,
                    inputs.group_list_type,
                    DeviceOperator.maybe_normalize_mxfp_scale_layout(dynamic_scale),
                )
            return torch_npu.npu_grouped_matmul(
                [x],
                [weight],
                group_list=inputs.group_list,
                group_list_type=inputs.group_list_type,
                group_type=0,
                split_item=2,
            )[0]

        weights = inputs.weights
        hidden = F.gelu(project(inputs.hidden_states, weights.w1, weights.w1_scale, inputs.dynamic_scale))
        # The Ascend combiner casts router weights to the expert output dtype.
        # Preserve the original FP32 weighting until the final BF16 conversion.
        return project(hidden, weights.w2, weights.w2_scale).float(), None


@lru_cache(maxsize=8)
def _backend(config: _ViduDispatchConfig) -> _ViduExperts:
    return _ViduExperts(config)


def fused_experts(
    x: Tensor,
    weights: Tensor,
    indices: Tensor,
    w1: Tensor,
    w2: Tensor,
    *,
    num_experts: int,
    expert_start: int,
    w1_scale: Tensor | None = None,
    w2_scale: Tensor | None = None,
) -> Tensor:
    """Use the global top-k scores and the expert interval owned by this rank."""
    backend = _backend(_ViduDispatchConfig(num_experts, w1.shape[0], expert_start, indices.shape[1]))
    mxfp8 = w1_scale is not None
    hidden_states = x.contiguous()
    per_token_scale = None
    if mxfp8:
        # Quantize once per token before top-k expansion. Routing's built-in
        # quantization can round differently from the native Vidu MXFP8 path.
        hidden_states, per_token_scale = torch_npu.npu_dynamic_mx_quant(hidden_states, dst_type=torch.float8_e4m3fn)
    inputs = build_fused_experts_input(
        hidden_states=hidden_states,
        pertoken_scale=per_token_scale,
        topk_weights=weights.contiguous(),
        topk_ids=indices.int().contiguous(),
        w1=w1,
        w2=w2,
        activation=MoEActivation.GELU_NO_MUL,
        quant_type=QuantType.W8A8MXFP if mxfp8 else QuantType.NONE,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        mxfp_act_quant_type=torch.float8_e4m3fn if mxfp8 else None,
        mxfp_weight_quant_type=torch.float8_e4m3fn if mxfp8 else None,
        mxfp_scale_dtype=torch_npu.float8_e8m0fnu if mxfp8 else None,
        mxfp_per_token_scale_dtype=torch_npu.float8_e8m0fnu if mxfp8 else None,
        mxfp_use_bf16=mxfp8,
        dynamic_eplb=False,
    )
    # AR diffusion can run without a vLLM text forward context.
    with override_forward_context(ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={})):
        _EXTRA_CTX.moe_comm_method = backend
        return backend.fused_experts(inputs).routed_out.to(x.dtype)

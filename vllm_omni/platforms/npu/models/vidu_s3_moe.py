# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Vidu S3 BF16 expert execution on Ascend NPUs."""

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
    """Dispatch BF16 routes on Vidu's existing four-rank group.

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
        routed, rows, counts, _ = DeviceOperator.npu_moe_init_routing(
            x,
            ids,
            active_num=ids.numel(),
            expert_num=self.num_experts,
            active_expert_range=[self.first, self.last],
            quant_mode=-1,
        )
        return MoETokenDispatchOutput(
            hidden_states=routed,
            dynamic_scale=None,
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
        def project(x: Tensor, weight: Tensor) -> Tensor:
            return torch_npu.npu_grouped_matmul(
                [x],
                [weight],
                group_list=inputs.group_list,
                group_list_type=inputs.group_list_type,
                group_type=0,
                split_item=2,
            )[0]

        hidden = F.gelu(project(inputs.hidden_states, inputs.weights.w1))
        # The Ascend combiner casts router weights to the expert output dtype.
        # Preserve the original FP32 weighting until the final BF16 conversion.
        return project(hidden, inputs.weights.w2).float(), None


@lru_cache(maxsize=8)
def _backend(config: _ViduDispatchConfig) -> _ViduExperts:
    return _ViduExperts(config)


def fused_bf16_experts(
    x: Tensor,
    weights: Tensor,
    indices: Tensor,
    w1: Tensor,
    w2: Tensor,
    *,
    num_experts: int,
    expert_start: int,
) -> Tensor:
    """Use the global top-k scores and the expert interval owned by this rank."""
    backend = _backend(_ViduDispatchConfig(num_experts, w1.shape[0], expert_start, indices.shape[1]))
    inputs = build_fused_experts_input(
        hidden_states=x.contiguous(),
        topk_weights=weights.contiguous(),
        topk_ids=indices.int().contiguous(),
        w1=w1,
        w2=w2,
        activation=MoEActivation.GELU_NO_MUL,
        quant_type=QuantType.NONE,
        dynamic_eplb=False,
    )
    # AR diffusion can run without a vLLM text forward context.
    with override_forward_context(ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={})):
        _EXTRA_CTX.moe_comm_method = backend
        return backend.fused_experts(inputs).routed_out.to(x.dtype)

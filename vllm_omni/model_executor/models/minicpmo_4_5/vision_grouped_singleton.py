# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Ascend BF16 single-frame SigLIP fast path for the Omni-DuplexEval experiment."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
import torch_npu

_NZ = 29
_FRAME_TOKENS = 1032


@dataclass(frozen=True)
class LayerWeights:
    qkv_weight: list[torch.Tensor]
    qkv_bias: list[torch.Tensor]
    fc1_weight: torch.Tensor
    fc2_weight: torch.Tensor


def eligible(vision, hidden_states, attention_mask):
    return (
        vision._grouped_vision_weights is not None
        and attention_mask is None
        and not vision.training
        and hidden_states.ndim == 3
        and hidden_states.shape[:2] == (1, _FRAME_TOKENS)
        and hidden_states.device.type == "npu"
        and hidden_states.dtype == torch.bfloat16
    )


@torch.no_grad()
def prepare(vision):
    if vision.config._attn_implementation != "sdpa" or not vision.encoder.layers:
        return None

    result = []
    for layer in vision.encoder.layers:
        attention = layer.self_attn
        qkv = (attention.q_proj, attention.k_proj, attention.v_proj)
        linears = (*qkv, layer.mlp.fc1, layer.mlp.fc2)
        if attention.head_dim != 72 or any(
            type(linear) is not torch.nn.Linear
            or linear.bias is None
            or linear.weight.device.type != "npu"
            or linear.weight.dtype != torch.bfloat16
            for linear in linears
        ):
            return None

        fc1, fc2 = tuple(torch_npu.npu_format_cast(linear.weight.detach(), _NZ) for linear in linears[-2:])
        if any(torch_npu.get_npu_format(weight) != _NZ for weight in (fc1, fc2)):
            return None

        result.append(
            LayerWeights(
                qkv_weight=[linear.weight.detach().t() for linear in qkv],
                qkv_bias=[linear.bias.detach().float() for linear in qkv],
                fc1_weight=fc1,
                fc2_weight=fc2,
            )
        )
    return tuple(result)


def encode(vision, hidden_states, weights):
    for layer, packed in zip(vision.encoder.layers, weights, strict=True):
        attn = layer.self_attn
        normalized = layer.layer_norm1(hidden_states)
        rows = normalized.view(-1, attn.embed_dim)
        projected = torch_npu.npu_grouped_matmul(
            [rows] * 3, packed.qkv_weight, bias=packed.qkv_bias, split_item=0, group_type=-1
        )
        shape = (1, _FRAME_TOKENS, attn.num_heads, attn.head_dim)
        qkv = [tensor.view(shape) for tensor in projected]
        attended = attn._attend_unpadded(*qkv, attn_mask=None)
        hidden_states = hidden_states + attn.out_proj(attended.reshape_as(normalized))

        mlp = layer.mlp
        intermediate = F.linear(layer.layer_norm2(hidden_states), packed.fc1_weight, mlp.fc1.bias)
        activated = mlp.activation_fn(intermediate)
        hidden_states = hidden_states + F.linear(activated, packed.fc2_weight, mlp.fc2.bias)
    return vision.post_layernorm(hidden_states)

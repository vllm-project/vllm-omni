# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Ascend BF16 single-frame SigLIP fast path."""

import math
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


_GRID = (24, 43)


def fixed_grid_body(resampler, device, dtype):
    h, w = _GRID
    patches = h * w
    attn = resampler.attn
    embed = attn.embed_dim
    heads = attn.num_heads
    head_dim = embed // heads

    pos = resampler.pos_embed.to(device)
    pos = pos[:h, :w, :].reshape(patches, -1).to(dtype)
    pos = torch.nn.utils.rnn.pad_sequence([pos], batch_first=True, padding_value=0.0).permute(1, 0, 2)

    query = resampler._repeat(resampler.ln_q(resampler.query), 1)
    q_count = query.shape[0]
    w_q, w_k, w_v = attn.in_proj_weight.chunk(3)
    b_q, b_k, b_v = attn.in_proj_bias.chunk(3)
    query = F.linear(query, w_q, b_q).view(q_count, heads, head_dim).transpose(0, 1)
    query = query / math.sqrt(head_dim)
    mask = torch.zeros((1, 1, 1, patches), dtype=dtype, device=device)
    mask = mask.expand(-1, heads, -1, -1).reshape(heads, 1, patches)

    def encode(features):
        value = resampler.ln_kv(resampler.kv_proj(features)).permute(1, 0, 2)
        key = F.linear(value + pos, w_k, b_k).view(patches, heads, head_dim).transpose(0, 1)
        value = F.linear(value, w_v, b_v).view(patches, heads, head_dim).transpose(0, 1)
        scores = torch.baddbmm(mask, query, key.transpose(-2, -1))
        out = torch.bmm(F.softmax(scores, dim=-1), value)
        out = out.transpose(0, 1).contiguous().view(q_count, embed)
        out = attn.out_proj(out).view(q_count, 1, embed).permute(1, 0, 2)
        return resampler.ln_post(out) @ resampler.proj

    return encode

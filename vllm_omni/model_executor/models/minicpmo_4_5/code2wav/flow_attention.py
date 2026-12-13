# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Relative self-attention for the FP16 CUDA CosyVoice2 flow encoder."""

import math

import torch
from cosyvoice2.transformer.attention import RelPositionMultiHeadedAttention
from torch import nn
from torch.nn import functional as F

from .dit_fused import _cached


class CudaFlowSelfAttention(RelPositionMultiHeadedAttention):
    def __init__(self, source: RelPositionMultiHeadedAttention):
        nn.Module.__init__(self)
        self.h, self.d_k = source.h, source.d_k
        self.linear_q, self.linear_k, self.linear_v = source.linear_q, source.linear_k, source.linear_v
        self.linear_out, self.linear_pos = source.linear_out, source.linear_pos
        self.pos_bias_u, self.pos_bias_v = source.pos_bias_u, source.pos_bias_v
        self.dropout = source.dropout
        self.train(source.training)

    def forward(self, query, key, value, mask=None, pos_emb=None, cache=None):
        qkv = (self.linear_q, self.linear_k, self.linear_v)
        weights = tuple(layer.weight for layer in qkv)
        biases = tuple(layer.bias for layer in qkv)
        if (
            self.training
            or torch.is_grad_enabled()
            or not query.is_cuda
            or not (
                query.dtype == torch.float16
                or (
                    query.dtype == torch.float32
                    and torch.is_autocast_enabled("cuda")
                    and torch.get_autocast_dtype("cuda") == torch.float16
                )
            )
            or query is not key
            or query is not value
            or pos_emb is None
            or pos_emb.ndim != 3
            or any(b is None for b in biases)
            or any(t.is_inference() for t in (*weights, *biases))
        ):
            kwargs = {k: v for k, v in (("mask", mask), ("pos_emb", pos_emb), ("cache", cache)) if v is not None}
            return super().forward(query, key, value, **kwargs)

        weight, bias = _cached(
            self, "_packed_flow_qkv", (*weights, *biases), lambda: (torch.cat(weights).half(), torch.cat(biases).half())
        )
        batch, width, channels = query.shape
        q, k, v = F.linear(query, weight, bias).view(batch, width, 3, self.h, self.d_k).unbind(2)
        history = torch.cat((k, v), dim=-1).transpose(1, 2)
        if cache is not None and cache.size(0):
            history = torch.cat((cache, history), dim=2)
        keys, values = history.chunk(2, dim=-1)
        positions = self.linear_pos(pos_emb).view(pos_emb.shape[0], -1, self.h, self.d_k).transpose(1, 2)
        positional = torch.matmul((q + self.pos_bias_v).transpose(1, 2), positions.transpose(-1, -2))
        if positional.shape[-1] != keys.shape[2]:
            positional = self.rel_shift(positional)
        additive = positional / math.sqrt(self.d_k)
        if mask is not None and mask.size(2):
            additive = additive.masked_fill(mask[:, None, :, : keys.shape[2]] == 0, float("-inf"))
        result = F.scaled_dot_product_attention((q + self.pos_bias_u).transpose(1, 2), keys, values, attn_mask=additive)
        return self.linear_out(result.transpose(1, 2).reshape(batch, width, channels)), history


def prepare_flow_attention(encoder):
    for layers in (getattr(encoder, "encoders", ()), getattr(encoder, "up_encoders", ())):
        for layer in layers:
            if type(getattr(layer, "self_attn", None)) is RelPositionMultiHeadedAttention:
                layer.self_attn = CudaFlowSelfAttention(layer.self_attn)

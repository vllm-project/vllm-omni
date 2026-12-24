# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Inference-only FastConformer for SherryOmni 1.0, including on Transformers 5.22.

The parameter layout matches Hugging Face CohereAsrV2Encoder. Only the
bidirectional, ungrouped QK-normalized encoder is needed, never the ASR decoder.
"""

import torch
import torch.nn.functional as F
from torch import nn


class _Norm(nn.RMSNorm):
    def forward(self, x):
        y = x.float()
        return self.weight * (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + self.eps)).to(x.dtype)


class _Subsampler(nn.Module):
    def __init__(self, channels, bins, width):
        super().__init__()
        self.layers = nn.ModuleList([nn.Conv2d(1, channels, 3, 2, 1), nn.SiLU()])
        for _ in range(2):
            self.layers.extend(
                [nn.Conv2d(channels, channels, 3, 2, 1, groups=channels), nn.Conv2d(channels, channels, 1), nn.SiLU()]
            )
        self.linear = nn.Linear(channels * (bins // 8), width)

    def forward(self, x, mask):
        lengths = mask.sum(1)
        x = (x * mask.unsqueeze(-1)).unsqueeze(1)
        for layer in self.layers:
            x = layer(x)
            if isinstance(layer, nn.Conv2d):
                if layer.stride[0] == 2:
                    lengths = (lengths + 1) // 2
                    mask = torch.arange(x.size(2), device=x.device) < lengths[:, None]
                x = x * mask[:, None, :, None]
        return self.linear(x.transpose(1, 2).flatten(2)), mask


class _MLP(nn.Module):
    def __init__(self, width, inner):
        super().__init__()
        self.gate_proj = nn.Linear(width, inner)
        self.up_proj = nn.Linear(width, inner)
        self.down_proj = nn.Linear(inner, width)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _Attention(nn.Module):
    def __init__(self, width, heads, eps):
        super().__init__()
        self.heads = heads
        self.q_proj = nn.Linear(width, width, bias=False)
        self.k_proj = nn.Linear(width, width, bias=False)
        self.v_proj = nn.Linear(width, width, bias=False)
        self.o_proj = nn.Linear(width, width)
        self.q_norm = _Norm(width // heads, eps=eps)
        self.k_norm = _Norm(width // heads, eps=eps)

    def forward(self, x, mask, cos, sin):
        def split(y):
            return y.unflatten(-1, (self.heads, -1)).transpose(1, 2)

        def rotate(y):
            left, right = y.chunk(2, dim=-1)
            return y * cos + torch.cat((-right, left), dim=-1) * sin

        q = rotate(self.q_norm(split(self.q_proj(x))))
        k = rotate(self.k_norm(split(self.k_proj(x))))
        y = F.scaled_dot_product_attention(q, k, split(self.v_proj(x)), attn_mask=mask)
        return self.o_proj(y.transpose(1, 2).flatten(2))


class _Convolution(nn.Module):
    def __init__(self, width, kernel):
        super().__init__()
        self.pointwise_conv1 = nn.Conv1d(width, 2 * width, 1)
        self.depthwise_conv = nn.Conv1d(width, width, kernel, padding=kernel // 2, groups=width)
        self.norm = nn.BatchNorm1d(width)
        self.pointwise_conv2 = nn.Conv1d(width, width, 1)

    def forward(self, x, mask):
        y = F.glu(self.pointwise_conv1(x.transpose(1, 2)), dim=1)
        y = self.depthwise_conv(y.masked_fill(~mask[:, None, :], 0))
        return self.pointwise_conv2(F.silu(self.norm(y))).transpose(1, 2)


class _Block(nn.Module):
    def __init__(self, width, inner, heads, kernel, eps):
        super().__init__()
        self.norm_feed_forward1 = _Norm(width, eps=eps)
        self.norm_feed_forward2 = _Norm(width, eps=eps)
        self.norm_self_att = _Norm(width, eps=eps)
        self.norm_conv = _Norm(width, eps=eps)
        self.feed_forward1 = _MLP(width, inner)
        self.feed_forward2 = _MLP(width, inner)
        self.self_attn = _Attention(width, heads, eps)
        self.conv = _Convolution(width, kernel)

    def forward(self, x, mask, attention_mask, cos, sin):
        x = x + 0.5 * self.feed_forward1(self.norm_feed_forward1(x))
        x = x + self.self_attn(self.norm_self_att(x), attention_mask, cos, sin)
        x = x + self.conv(self.norm_conv(x), mask)
        return x + 0.5 * self.feed_forward2(self.norm_feed_forward2(x))


class SherryEncoder(nn.Module):
    def __init__(
        self,
        *,
        hidden_size,
        num_attention_heads,
        intermediate_size,
        num_hidden_layers,
        subsampling_conv_channels,
        num_mel_bins=128,
        conv_kernel_size=9,
        rms_norm_eps=2.44140625e-10,
        rope_parameters=None,
        **kwargs,
    ):
        super().__init__()
        self.head_dim = hidden_size // num_attention_heads
        self.theta = (rope_parameters or {}).get("rope_theta", 10000.0)
        self.subsampler = _Subsampler(subsampling_conv_channels, num_mel_bins, hidden_size)
        self.layers = nn.ModuleList(
            _Block(hidden_size, intermediate_size, num_attention_heads, conv_kernel_size, rms_norm_eps)
            for _ in range(num_hidden_layers)
        )
        self.out_norm = _Norm(hidden_size, eps=rms_norm_eps)

    def forward(self, features, mask):
        x, valid = self.subsampler(features, mask.bool())
        dims = torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=x.device)
        rates = 1.0 / (self.theta ** (dims / self.head_dim))
        # Match Cohere's inverse-frequency buffer cast during training.
        # Position multiplication and trigonometry still run in FP32.
        rates = rates.to(x.dtype).float()
        angles = torch.outer(torch.arange(x.size(1), device=x.device, dtype=torch.float32), rates).repeat(1, 2)
        cos, sin = angles.cos().to(x), angles.sin().to(x)
        # Match Cohere's SDPA dispatch once per batch. Convolutions still
        # need the frame mask even when attention can skip it.
        attention_mask = None if valid.all() else valid[:, None, None, :]
        for block in self.layers:
            x = block(x, valid, attention_mask, cos, sin)
        return self.out_norm(x), valid

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Grouped attention and packed projections shared by the prefix and action expert."""

import torch
import torch.nn.functional as F
from torch import nn

from .vision import rotate
from .weights import Weights


def rms(x, weight):
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * (1.0 + weight)


def split_projection(x, weight, widths):
    if x.device.type == "cpu" and x.dtype == torch.bfloat16:
        return tuple(F.linear(x, w) for w in weight.split(widths, dim=0))
    return F.linear(x, weight).split(widths, dim=-1)


class Attention(nn.Module):
    def __init__(self, w: Weights, key, cfg, *, kv_only=False):
        super().__init__()
        self.dim = cfg["head_dim"]
        self.heads = cfg["num_attention_heads"]
        self.kv_heads = cfg["num_key_value_heads"]
        hidden = cfg["hidden_size"]
        q = self.heads * self.dim
        kv = self.kv_heads * self.dim
        self.kv_only = kv_only
        self.k_norm = w.take(key + "k_norm.weight", (self.dim,))
        if kv_only:
            w.checked_tensor(key + "q_proj.weight", (2 * q, hidden))
            w.checked_tensor(key + "q_norm.weight", (self.dim,))
            w.checked_tensor(key + "o_proj.weight", (hidden, q))
            self.qkv = w.pack(key, hidden, (("k_proj", kv), ("v_proj", kv)))
        else:
            self.widths = (2 * q, kv, kv)
            self.qkv = w.pack(key, hidden, (("q_proj", 2 * q), ("k_proj", kv), ("v_proj", kv)))
            self.q_norm = w.take(key + "q_norm.weight", (self.dim,))
            self.out = w.linear(key + "o_proj", q, hidden)

    def project(self, x, rope):
        def norm_rope(t, weight):
            normalized = rms(t, weight).to(x.dtype)
            return rotate(normalized.transpose(1, 2), *rope)

        if self.kv_only:
            k, v = F.linear(x, self.qkv).chunk(2, -1)
            q = gate = None
        else:
            query, k, v = split_projection(x, self.qkv, self.widths)
            q, gate = query.unflatten(-1, (self.heads, 2 * self.dim)).chunk(2, -1)
            q = norm_rope(q, self.q_norm)
        k = norm_rope(k.unflatten(-1, (self.kv_heads, self.dim)), self.k_norm)
        v = v.unflatten(-1, (self.kv_heads, self.dim)).transpose(1, 2)
        return q, k, v, gate

    def attend(self, q, k, v, gate, *, causal=False, round_gate=True):
        a = F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=True).transpose(1, 2)
        g = gate.float().sigmoid()
        if round_gate:
            g = g.to(a.dtype)
        return self.out((a * g).flatten(2).to(a.dtype))


class MLP(nn.Module):
    def __init__(self, w, key, cfg):
        super().__init__()
        h, m = cfg["hidden_size"], cfg["intermediate_size"]
        self.widths = (m, m)
        self.gate_up = w.pack(key, h, (("gate_proj", m), ("up_proj", m)))
        self.down = w.linear(key + "down_proj", m, h)

    def forward(self, x, round_gate=True):
        gate, up = split_projection(x, self.gate_up, self.widths)
        y = F.silu(gate.float())
        if round_gate:
            y = y.to(x.dtype)
        return self.down((y * up).to(x.dtype))

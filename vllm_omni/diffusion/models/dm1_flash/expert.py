# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Flow matching over the eight visible prefix KV pairs. Only actions evolve."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from .attention import MLP, Attention, rms
from .weights import Weights


class ActionBlock(nn.Module):
    def __init__(self, w, key, cfg):
        super().__init__()
        h = cfg["hidden_size"]
        self.norm1 = w.take(key + "input_layernorm.weight", (h,))
        self.norm2 = w.take(key + "post_attention_layernorm.weight", (h,))
        self.attn = Attention(w, key + "self_attn.", cfg)
        self.mlp = MLP(w, key + "mlp.", cfg)

    def forward(self, x, kv, rope, mods):
        dtype = self.attn.qkv.dtype
        h, attn_gate = adapt(x, self.norm1, mods[0])
        q, k, v, gate = self.attn.project(h.to(dtype), rope)
        keys, values = kv
        keys[:, :, -k.size(2) :].copy_(k)
        values[:, :, -v.size(2) :].copy_(v)
        x = x + self.attn.attend(q, keys, values, gate) * attn_gate
        h, mlp_gate = adapt(x, self.norm2, mods[1])
        return x + self.mlp(h.to(dtype)) * mlp_gate


def adapt(x, weight, modulation):
    scale, shift, gate = modulation.chunk(3, -1)
    return rms(x, weight) * (1.0 + scale) + shift, gate


class Expert(nn.Module):
    def __init__(self, w: Weights, cfg, *, steps=10, horizon=50):
        super().__init__()
        self.horizon = horizon
        self.steps = steps
        h = cfg["hidden_size"]
        key = "model.action_expert."
        self.input = w.linear("model.action_in_proj", 64, h, bias=True, fp32=True)
        self.output = w.linear("model.action_out_proj", h, 64, bias=True, fp32=True)
        self.time_in = w.linear("model.time_mlp_in", h, h, bias=True, fp32=True)
        self.time_out = w.linear("model.time_mlp_out", h, h, bias=True, fp32=True)
        self.layers = nn.ModuleList()
        self.modulators = nn.ModuleList()
        for i in range(cfg["num_hidden_layers"]):
            self.layers.append(ActionBlock(w, key + f"layers.{i}.", cfg))
            for part in ("input", "mlp"):
                self.modulators.append(w.linear(key + f"{part}_time_modulators.{i}", h, 3 * h, bias=True, fp32=True))
        self.norm = w.take(key + "norm.weight", (h,))
        self.modulators.append(w.linear(key + "final_time_modulator", h, 3 * h, bias=True, fp32=True))
        frac = torch.linspace(0, 1, h // 2, dtype=torch.float32, device=w.device)
        self.register_buffer("omega", (0.004 * 1000.0**frac).reciprocal() * (2 * math.pi), persistent=False)
        invalid = torch.ones(64, dtype=torch.bool, device=w.device)
        invalid[7:14] = False
        invalid[21:28] = False
        invalid[63] = False
        self.register_buffer("invalid", invalid, persistent=False)
        self.register_buffer("cached", torch.stack([self.condition(i) for i in range(steps)]), persistent=False)

    def condition(self, step):
        t = torch.full((self.horizon, 1), 1 - step / self.steps, device=self.omega.device, dtype=torch.float32)
        angle = t * self.omega
        embedding = torch.cat((angle.sin(), angle.cos()), -1).unsqueeze(0)
        c = F.silu(self.time_in(embedding))
        c = F.silu(self.time_out(c)[:, :1])
        return torch.stack([mod(c) for mod in self.modulators]).squeeze(1)

    def forward(self, noise, prefix, rope):
        if len(prefix) != len(self.layers) or noise.shape != (1, self.horizon, 64):
            raise ValueError("Incorrect action noise or prefix KV shape")
        x = noise.float().masked_fill(self.invalid, 0.0)
        prefix = [(F.pad(k, (0, 0, 0, self.horizon)), F.pad(v, (0, 0, 0, self.horizon))) for k, v in prefix]
        for mods in self.cached.unbind():
            h = self.input(x)
            for i, layer in enumerate(self.layers):
                h = layer(h, prefix[i], rope, mods[2 * i : 2 * i + 2])
            h, _ = adapt(h, self.norm, mods[-1])
            x = (x - self.output(h) * (1.0 / self.steps)).masked_fill(self.invalid, 0.0)
        return x

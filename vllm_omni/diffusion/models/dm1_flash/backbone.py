# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Qwen3.5 visual and text prefix for the DM1-Flash action expert."""

import torch
import torch.nn.functional as F
from torch import nn

from .attention import MLP, Attention, rms, split_projection
from .weights import Weights


def rotary(positions, inv):
    if positions.ndim == 2:
        axes = torch.arange(len(inv), device=positions.device) % 3
        p = positions.index_select(0, axes).T
    else:
        p = positions[:, None]
    angles = p.float() * inv
    return angles.cos(), angles.sin()


def delta_rule(q, k, v, g, beta):
    if q.is_cuda:
        from vllm.third_party.flash_linear_attention.ops import chunk_gated_delta_rule
    else:
        from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule as chunk_gated_delta_rule

    output, _ = chunk_gated_delta_rule(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        g=g.contiguous(),
        beta=beta.contiguous(),
        use_qk_l2norm_in_kernel=True,
    )
    return output


class DeltaNet(nn.Module):
    def __init__(self, w: Weights, key, cfg):
        super().__init__()
        self.head = cfg["linear_key_head_dim"]
        self.heads = cfg["linear_num_value_heads"]
        self.rep = self.heads // cfg["linear_num_key_heads"]
        self.width = self.heads * self.head
        self.kwidth = self.width // self.rep
        self.conv_size = cfg["linear_conv_kernel_dim"]
        h = cfg["hidden_size"]
        qkv = self.width + 2 * self.kwidth
        self.widths = (qkv, self.width)
        self.in_proj = w.pack(key, h, (("in_proj_qkv", qkv), ("in_proj_z", self.width)))
        self.ba = w.pack(key, h, (("in_proj_b", self.heads), ("in_proj_a", self.heads)))
        self.conv = w.take(key + "conv1d.weight", (qkv, 1, self.conv_size))
        self.dt = w.take(key + "dt_bias", (self.heads,))
        self.register_buffer("neg_a", -w.take(key + "A_log", (self.heads,)).exp())
        self.norm = w.take(key + "norm.weight", (self.head,))
        self.out = w.linear(key + "out_proj", self.width, h)

    def forward(self, x):
        qkv, z = split_projection(x, self.in_proj, self.widths)
        b, a = split_projection(x, self.ba, (self.heads, self.heads))
        conv = F.pad(qkv.transpose(1, 2), (self.conv_size - 1, 0))
        conv = F.conv1d(conv.float(), self.conv, groups=conv.size(1)).transpose(1, 2)
        q, k, v = F.silu(conv).to(x.dtype).split((self.kwidth, self.kwidth, self.width), -1)
        q, k = [t.unflatten(-1, (-1, self.head)).repeat_interleave(self.rep, dim=2) for t in (q, k)]
        v = v.unflatten(-1, (self.heads, self.head))
        core = delta_rule(
            q,
            k,
            v,
            self.neg_a * F.softplus(a.float() + self.dt),
            b.float().sigmoid().to(x.dtype),
        ).float()
        y = core * torch.rsqrt(core.square().mean(-1, keepdim=True) + 1e-6)
        gated = (y.to(x.dtype).float() * self.norm).flatten(2) * F.silu(z.float())
        return self.out(gated.to(x.dtype))


class TextBlock(nn.Module):
    def __init__(self, w: Weights, key, cfg, index):
        super().__init__()
        h = cfg["hidden_size"]
        self.dtype = w.dtype
        self.norm1 = w.take(key + "input_layernorm.weight", (h,))
        if cfg["layer_types"][index] == "full_attention":
            final = index == len(cfg["layer_types"]) - 1
            self.mixer = Attention(w, key + "self_attn.", cfg, kv_only=final)
            if final:
                m = cfg["intermediate_size"]
                w.checked_tensor(key + "post_attention_layernorm.weight", (h,))
                w.checked_tensor(key + "mlp.gate_proj.weight", (m, h))
                w.checked_tensor(key + "mlp.up_proj.weight", (m, h))
                w.checked_tensor(key + "mlp.down_proj.weight", (h, m))
                return
        else:
            self.mixer = DeltaNet(w, key + "linear_attn.", cfg)
        self.norm2 = w.take(key + "post_attention_layernorm.weight", (h,))
        self.mlp = MLP(w, key + "mlp.", cfg)

    def forward(self, x, rope):
        h = rms(x, self.norm1).to(self.dtype)
        kv = None
        if isinstance(self.mixer, Attention):
            q, k, v, gate = self.mixer.project(h, rope)
            kv = (k, v)
            if self.mixer.kv_only:
                return x, kv
            mixed = self.mixer.attend(q, k, v, gate, causal=True, round_gate=False)
        else:
            mixed = self.mixer(h)
        x = x + mixed
        return x + self.mlp(rms(x, self.norm2).to(h.dtype), round_gate=False), kv


class Backbone(nn.Module):
    def __init__(self, w: Weights, cfg):
        super().__init__()
        key = "model.vlm.model.language_model."
        self.embed = w.take(key + "embed_tokens.weight", (cfg["vocab_size"], cfg["hidden_size"]))
        w.checked_tensor(key + "norm.weight", (cfg["hidden_size"],))
        self.layers = nn.ModuleList(TextBlock(w, key + f"layers.{i}.", cfg, i) for i in range(len(cfg["layer_types"])))
        rotary_dim = int(cfg["head_dim"] * cfg["partial_rotary_factor"])
        phase = torch.arange(0, rotary_dim, 2, dtype=torch.float32, device="cpu") / rotary_dim
        self.register_buffer("inv", (cfg["rope_parameters"]["rope_theta"] ** phase).reciprocal().to(w.device))

    def forward(self, ids, image_rows, axes, features):
        x = self.embed.index_select(0, ids)
        x.index_copy_(0, image_rows, features.float())
        x = x.unsqueeze(0)
        rope = rotary(axes, self.inv)
        prefix = []
        for layer in self.layers:
            x, kv = layer(x, rope)
            if kv is not None:
                prefix.append(kv)
        return prefix

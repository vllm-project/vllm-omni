# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Based on Google LLC's magenta_rt/jax/{model,transformer,depthformer}.py (Apache-2.0, 2026).
"""MRT3 Base: batched frame attention and autoregression over RVQ levels."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .constants import (
    ATTENTION_WINDOW,
    CODEBOOK_SIZE,
    INPUT_CODEBOOKS,
    INPUT_VOCAB_SIZE,
    OUTPUT_CODEBOOKS,
    STYLE_CHANNELS,
)
from .weights import Weights

_WINDOW = ATTENTION_WINDOW + 1  # past frames plus the current frame
_RESERVED = 6
_VOCAB = OUTPUT_CODEBOOKS * CODEBOOK_SIZE + _RESERVED
_ENC = "depthformer/encoder/body"
_DEC = "depthformer/decoder"
_DEPTH = _DEC + "/depth_body"


def rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    left, right = x.float().chunk(2, -1)
    return torch.cat((left * cos - right * sin, right * cos + left * sin), -1).to(x.dtype)


def rms(x: Tensor, scale: Tensor) -> Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), scale, 1e-6).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, w: Weights, name: str, size: int, heads: int, capacity: int, *, depth=False, cross=False):
        super().__init__()
        self.heads = heads
        self.width = size // heads
        self.pre = w.bind(name + "/pre_norm/scale", (size,), fp32=True)
        self.post = w.bind(name + "/post_norm/scale", (size,), fp32=True)
        shape = (size, heads, self.width)
        self.out = w.bind(name + "/output_projection/kernel", shape, "output")
        keys = [f"{name}/attention/{kind}_projection/kernel" for kind in ("query", "key", "value")]
        self.query = w.bind(keys[0], shape, "projection") if cross else None
        self.in_proj = w.pack(keys[1:] if cross else keys, shape, "projection")
        self.sink = None if depth else w.bind(name + "/attention/sink_scalars", (heads,), fp32=True)
        length = OUTPUT_CODEBOOKS if depth else _WINDOW
        self.register_buffer("cache", self.out.new_zeros((capacity, length, 2, heads, self.width)), persistent=False)

    def step(self, x, cos, sin, *, source=None, slots=None, index=None, visible=None, decay=None, level=None):
        norm = rms(x, self.pre)
        if self.query is None:
            q, k, v = F.linear(norm, self.in_proj).chunk(3, -1)
        else:
            q = F.linear(norm, self.query)
            k, v = F.linear(source, self.in_proj).chunk(2, -1)
        q = rotate(q.view(-1, self.heads, self.width), cos, sin) * (self.width**-0.5)
        k = rotate(k.view_as(q), cos, sin)
        kv = torch.stack((k, v.view_as(q)), dim=1)
        if level is None:
            # RoPE uses absolute time. Physical order does not affect the
            # softmax; mask and temporal decay use each slot's own ring cursor.
            self.cache[slots, index] = kv
            keys, values = self.cache.index_select(0, slots).unbind(2)
        else:
            # Depth is private to this frame. Every position is overwritten
            # before being read, so this scratch doesn't need a session slot.
            self.cache[: x.shape[0], level].copy_(kv)
            keys, values = self.cache[: x.shape[0], : level + 1].unbind(2)
        scores = torch.einsum("bhd,bthd->bht", q, keys).float()
        if self.sink is not None:
            scores = scores.masked_fill(~visible[:, None], -torch.inf)
            sink = self.sink[None, :, None].expand(x.shape[0], -1, -1)
            scores = torch.cat((sink, scores), -1)
        probs = scores.softmax(-1)[..., -keys.shape[1] :].to(values.dtype)
        if decay is not None:
            # Sequence Layers distance-aware dropout at inference weights
            # probabilities *after* softmax, without renormalizing them.
            probs = (probs * decay[:, None]).to(values.dtype)
        context = torch.einsum("bht,bthd->bhd", probs, values)
        return x + rms(F.linear(context.flatten(1), self.out), self.post)


class Block(nn.Module):
    def __init__(self, w: Weights, name: str, capacity: int, *, depth=False, cross=False):
        super().__init__()
        size, inner, heads = (1024, 4096, 8) if depth else (3072, 8192, 24)
        self.attn = Attention(w, name + "/self_attention", size, heads, capacity, depth=depth)
        self.cross = Attention(w, name + "/cross_attention", size, heads, capacity, cross=True) if cross else None
        ffn = name + "/ffn/"
        self.pre = w.bind(ffn + "pre_norm/scale", (size,), fp32=True)
        self.post = w.bind(ffn + "post_norm/scale", (size,), fp32=True)
        self.up = w.bind(ffn + "ffn_layer1/kernel", (size, inner), "linear")
        self.up_bias = w.bind(ffn + "ffn_layer1/bias", (inner,))
        self.down = w.bind(ffn + "ffn_layer2/kernel", (inner, size), "linear")
        self.down_bias = w.bind(ffn + "ffn_layer2/bias", (size,))

    def step(self, x, cos, sin, *, source=None, decay=None, **context):
        x = self.attn.step(x, cos, sin, decay=decay, **context)
        if self.cross is not None:
            x = self.cross.step(x, cos, sin, source=source, **context)
        y = F.gelu(F.linear(rms(x, self.pre), self.up, self.up_bias), approximate="tanh")
        return x + rms(F.linear(y, self.down, self.down_bias), self.post)


def draw(logits: Tensor, temperature: Tensor, top_k: Tensor, noise: Tensor) -> Tensor:
    """Per-session Gumbel-Max with the JAX threshold rule, including ties."""
    logits = (30 * (logits / 30).tanh()).float()
    cutoff = logits.sort(dim=-1, descending=True).values.gather(1, top_k - 1)
    safe_noise = torch.where(temperature > 0, noise, torch.zeros_like(noise))
    return (logits + temperature * safe_noise).masked_fill(logits < cutoff, -torch.inf).argmax(-1)


class Depthformer(nn.Module):
    def __init__(self, w: Weights, capacity: int):
        super().__init__()
        style = _ENC + "/layers_1/branched_mulan_embedder/mulan_embedder/"
        self.style = w.bind(style + "mulan_dequantizer/embedding", (12372, 768))
        self.adapter = w.bind(style + "depth_input_adapter/kernel", (768, 3072), "linear")
        regular = _ENC + "/layers_1/branched_regular_embedder/regular_embedder/embedding"
        self.regular = w.bind(regular, (8448, 3072))
        self.enc_norm = w.bind(_ENC + "/encoder_ln/scale", (3072,), fp32=True)
        self.enc_bias = w.bind(_ENC + "/encoder_ln/bias", (3072,), fp32=True)
        self.embedding = w.bind(_DEC + "/decoder_embedding/embedding/embedding", (_VOCAB, 3072))
        self.project = w.bind(_DEPTH + "/depth_input_adapter/kernel", (3072, 1024), "linear")
        self.final = w.bind(_DEPTH + "/final_ln/scale", (1024,), fp32=True)
        self.bias = w.bind(_DEPTH + "/final_ln/bias", (1024,), fp32=True)
        self.head = w.bind(_DEPTH + "/to_logits/kernel", (1024, _VOCAB), "linear")
        self.head_bias = w.bind(_DEPTH + "/to_logits/bias", (_VOCAB,))
        self.encoder = nn.ModuleList(Block(w, f"{_ENC}/transformer/x_layers_{i}", capacity) for i in range(10))
        self.temporal = nn.ModuleList(
            Block(w, f"{_DEC}/temporal_body/transformer/x_layers_{i}", capacity, cross=True) for i in range(10)
        )
        self.depth = nn.ModuleList(
            Block(w, f"{_DEPTH}/transformer/x_layers_{i}", capacity, depth=True) for i in range(6)
        )
        device = self.head.device
        self.register_buffer(
            "previous", torch.zeros(capacity, OUTPUT_CODEBOOKS, dtype=torch.long, device=device), persistent=False
        )
        self.register_buffer(
            "levels", torch.arange(OUTPUT_CODEBOOKS, device=device) * CODEBOOK_SIZE + _RESERVED, persistent=False
        )
        self.register_buffer(
            "style_offset", torch.arange(STYLE_CHANNELS, device=device) * INPUT_VOCAB_SIZE + 7, persistent=False
        )
        self.register_buffer(
            "input_offset", torch.arange(INPUT_CODEBOOKS, device=device) * INPUT_VOCAB_SIZE + 7, persistent=False
        )
        self.register_buffer("ring", torch.arange(_WINDOW, device=device), persistent=False)
        self.register_buffer(
            "timescale", 10000 ** (torch.arange(64, device=device, dtype=torch.float32) / 64), persistent=False
        )
        depth_angles = torch.arange(OUTPUT_CODEBOOKS, device=device)[:, None] / self.timescale
        self.register_buffer("depth_cos", depth_angles.cos(), persistent=False)
        self.register_buffer("depth_sin", depth_angles.sin(), persistent=False)

    def reset(self, slots: Tensor) -> None:
        self.previous.index_fill_(0, slots, 0)
        for block in [*self.encoder, *self.temporal]:
            block.attn.cache.index_fill_(0, slots, 0)
            if block.cross is not None:
                block.cross.cache.index_fill_(0, slots, 0)

    def step(
        self, audio: Tensor, controls: Tensor, slots: Tensor, positions: Tensor, noise: Tensor
    ) -> tuple[Tensor, Tensor]:
        style = F.embedding(controls[:, :12].long() + self.style_offset, self.style).sum(1)
        regular = torch.cat((audio + self.input_offset, controls[:, 12:16].long()), 1)
        x = (F.linear(style, self.adapter) + F.embedding(regular, self.regular).mean(1)) * 0.5
        angles = positions[:, None, None].float() / self.timescale
        cos, sin = angles.cos(), angles.sin()
        age = (positions[:, None] - self.ring) % _WINDOW
        context = dict(slots=slots, index=positions % _WINDOW, visible=age <= positions[:, None])
        decay = 1.0 - (0.999 - 0.9 ** age.float()).clamp_min(0)
        for layer in self.encoder:
            x = layer.step(x, cos, sin, **context)
        source = F.layer_norm(x.float(), (3072,), self.enc_norm, self.enc_bias, 1e-6).to(x.dtype)
        previous = self.previous.index_select(0, slots)
        previous = previous.masked_fill(positions[:, None] == 0, 0)  # SOS, not raw code 0
        x = (F.embedding(previous, self.embedding) * math.sqrt(3072)).mean(1)
        for layer in self.temporal:
            x = layer.step(x, cos, sin, source=source, decay=decay, **context)
        hidden = x
        codes = []
        temperature = controls[:, 16:17]
        top_k = controls[:, 17:18].long()
        depth_input = x
        for level in range(OUTPUT_CODEBOOKS):
            x = F.linear(depth_input, self.project)
            for layer in self.depth:
                x = layer.step(x, self.depth_cos[level], self.depth_sin[level], level=level)
            x = F.layer_norm(x.float(), (1024,), self.final, self.bias, 1e-6).to(x.dtype)
            # Only project this level's legal rows, before top-k and noise.
            start = _RESERVED + level * CODEBOOK_SIZE
            region = slice(start, start + CODEBOOK_SIZE)
            logits = F.linear(x, self.head[region], self.head_bias[region])
            code = draw(logits, temperature, top_k, noise[:, level])
            codes.append(code)
            if level + 1 < OUTPUT_CODEBOOKS:
                depth_input = F.embedding(code + start, self.embedding) * math.sqrt(3072)
        raw = torch.stack(codes, 1)
        self.previous.index_copy_(0, slots, raw + self.levels)
        return hidden, raw

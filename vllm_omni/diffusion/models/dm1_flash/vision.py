# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Qwen3.5 vision with independent camera attention and FP32 residuals."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from .weights import Weights


def _positions(table, height, width, dim):
    side = math.isqrt(table.shape[0])

    def merge(x):
        return x.reshape(height // 2, 2, width // 2, 2).transpose(1, 2).reshape(-1)

    y, x = torch.meshgrid(torch.arange(height, device="cpu"), torch.arange(width, device="cpu"), indexing="ij")
    fy, fx = (
        torch.linspace(0, side - 1, size, device="cpu", dtype=torch.float32)[merge(axis)]
        for axis, size in ((y, height), (x, width))
    )
    y0, x0 = fy.long(), fx.long()
    y1, x1 = (y0 + 1).clamp_max(side - 1), (x0 + 1).clamp_max(side - 1)
    dy, dx = fy - y0, fx - x0
    ids = torch.stack((y0 * side + x0, y0 * side + x1, y1 * side + x0, y1 * side + x1))
    alpha = torch.stack(((1 - dy) * (1 - dx), (1 - dy) * dx, dy * (1 - dx), dy * dx))
    a, b, c, d = table[ids.to(table.device)] * alpha.to(table.device)[..., None]
    inv = (10000.0 ** (torch.arange(0, dim // 2, 2, device="cpu", dtype=torch.float32) / (dim // 2))).reciprocal()
    angles = torch.cat([torch.outer(merge(axis).to(table.device).float(), inv.to(table.device)) for axis in (y, x)], -1)
    return a + b + c + d, angles.cos(), angles.sin()


def rotate(x, cos, sin):
    """Partial RoPE with separately rounded Q/K normalization."""
    n = cos.shape[-1]
    left, right = x[..., :n].float(), x[..., n : 2 * n].float()
    return torch.cat(
        ((left * cos - right * sin).to(x.dtype), (right * cos + left * sin).to(x.dtype), x[..., 2 * n :]), -1
    )


class VisionBlock(nn.Module):
    def __init__(self, w, key, cfg):
        super().__init__()
        dim, mid = cfg["hidden_size"], cfg["intermediate_size"]
        self.heads = cfg["num_heads"]
        self.norm1 = w.norm(key + "norm1", dim)
        self.norm2 = w.norm(key + "norm2", dim)
        self.qkv = w.linear(key + "attn.qkv", dim, 3 * dim, bias=True)
        self.proj = w.linear(key + "attn.proj", dim, dim, bias=True)
        self.up = w.linear(key + "mlp.linear_fc1", dim, mid, bias=True)
        self.down = w.linear(key + "mlp.linear_fc2", mid, dim, bias=True)

    def forward(self, x, cos, sin):
        dtype = self.qkv.weight.dtype
        q, k, v = self.qkv(self.norm1(x).to(dtype)).unflatten(-1, (3, self.heads, -1)).transpose(1, 3).unbind(2)
        attn = F.scaled_dot_product_attention(rotate(q, cos, sin), rotate(k, cos, sin), v)
        x = x + self.proj(attn.transpose(1, 2).flatten(2))
        return x + self.down(F.gelu(self.up(self.norm2(x).to(dtype)), approximate="tanh"))


def _image_patches(images: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Arrange RGB patches in spatial merge order and duplicate the temporal slot."""
    views, h, w, _ = images.shape
    p = patch_size
    frames = (images.permute(0, 3, 1, 2).float() - 127.5) / 127.5
    patches = frames.reshape(views, 3, h // (2 * p), 2, p, w // (2 * p), 2, p).permute(0, 2, 5, 3, 6, 1, 4, 7)
    patches = patches.reshape(-1, 3, p, p)
    return torch.stack((patches, patches), dim=2)


class Vision(nn.Module):
    def __init__(self, w: Weights, cfg, height=480, width=640):
        super().__init__()
        key = "model.vlm.model.visual."
        dim, p = cfg["hidden_size"], cfg["patch_size"]
        self.patch = w.take(key + "patch_embed.proj.weight", (dim, 3, 2, p, p), w.dtype)
        self.bias = w.take(key + "patch_embed.proj.bias", (dim,), w.dtype)
        table = w.take(key + "pos_embed.weight", (cfg["num_position_embeddings"], dim))
        positions = _positions(table, height // p, width // p, dim // cfg["num_heads"])
        for name, tensor in zip(("learned", "cos", "sin"), positions, strict=True):
            self.register_buffer(name, tensor, persistent=False)
        self.blocks = nn.ModuleList(VisionBlock(w, key + f"blocks.{i}.", cfg) for i in range(cfg["depth"]))
        self.norm = w.norm(key + "merger.norm", dim)
        self.up = w.linear(key + "merger.linear_fc1", 4 * dim, 4 * dim, bias=True)
        self.down = w.linear(key + "merger.linear_fc2", 4 * dim, cfg["out_hidden_size"], bias=True)

    def forward(self, images):
        """Project RGB patches in spatial merge order and add the learned positions."""
        views = images.shape[0]
        patches = _image_patches(images, self.patch.shape[-1]).to(self.patch.dtype)
        x = F.linear(patches.flatten(1), self.patch.flatten(1), self.bias)
        x = x.reshape(views, -1, self.patch.shape[0]) + self.learned
        for block in self.blocks:
            x = block(x, self.cos, self.sin)
        merged = self.norm(x).reshape(-1, self.up.in_features)
        return self.down(F.gelu(self.up(merged.to(self.patch.dtype))))

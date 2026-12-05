# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Reuse positional embeddings and resampler inputs for 24-by-43 vision grids."""

import math

import torch
import torch.nn.functional as F

_GRID = (24, 43)
_PATCHES = math.prod(_GRID)


class FixedGridVision:
    def __init__(self, vision, resampler):
        self.vision = vision
        self.resampler = resampler
        embed = vision.embeddings
        self.device = embed.patch_embedding.weight.device
        self.dtype = embed.patch_embedding.weight.dtype
        self.pixel_shape = (3, embed.patch_size, embed.patch_size * _PATCHES)
        height, width = _GRID
        self.positions: dict[torch.dtype, torch.Tensor] = {}

        pos = resampler.pos_embed.to(self.device)
        pos = pos[:height, :width, :].reshape(_PATCHES, -1).to(self.dtype)
        self.spatial = torch.nn.utils.rnn.pad_sequence([pos], batch_first=True, padding_value=0.0).permute(1, 0, 2)

        attn = resampler.attn
        query = resampler._repeat(resampler.ln_q(resampler.query), 1)
        self.query_count = query.shape[0]
        self.heads = attn.num_heads
        self.head_dim = attn.embed_dim // self.heads
        w_q, self.w_k, self.w_v = attn.in_proj_weight.chunk(3)
        b_q, self.b_k, self.b_v = attn.in_proj_bias.chunk(3)
        query = F.linear(query, w_q, b_q)
        query = query.view(self.query_count, self.heads, self.head_dim).transpose(0, 1)
        self.query = query / math.sqrt(self.head_dim)
        mask = torch.zeros((1, 1, 1, _PATCHES), dtype=self.dtype, device=self.device)
        self.mask = mask.expand(-1, self.heads, -1, -1).reshape(self.heads, 1, _PATCHES)

    def matches(self, pixels: list[torch.Tensor], sizes: torch.Tensor) -> bool:
        return (
            not self.vision.training
            and not self.resampler.training
            and self.vision._encoder_graph is not None
            and len(pixels) == 1
            and pixels[0].device == self.device
            and pixels[0].dtype == self.dtype
            and pixels[0].shape == self.pixel_shape
            and pixels[0].is_contiguous()
            and isinstance(sizes, torch.Tensor)
            and sizes.device.type == "cpu"
            and sizes.shape == (1, 2)
            and tuple(sizes[0].tolist()) == _GRID
        )

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        embed = self.vision.embeddings
        position_dtype = torch.get_default_dtype()
        positions = self.positions.get(position_dtype)
        if positions is None:
            mask = torch.ones((1, 1, _PATCHES), dtype=torch.bool, device="cpu")
            sizes = torch.tensor([_GRID], dtype=torch.int32, device="cpu")
            ids = embed._create_position_ids(mask, sizes, self.device)
            positions = embed.position_embedding(ids)
            self.positions[position_dtype] = positions
        tokens = embed.patch_embedding(pixels.unsqueeze(0)).flatten(2).transpose(1, 2)
        return self.vision._encoder_graph(tokens + positions, None)

    def resample(self, features: torch.Tensor) -> torch.Tensor:
        resampler = self.resampler
        attn = resampler.attn
        tokens = resampler.ln_kv(resampler.kv_proj(features)).permute(1, 0, 2)
        key = F.linear(tokens + self.spatial, self.w_k, self.b_k)
        value = F.linear(tokens, self.w_v, self.b_v)
        shape = (_PATCHES, self.heads, self.head_dim)
        key = key.view(shape).transpose(0, 1)
        value = value.view(shape).transpose(0, 1)
        scores = torch.baddbmm(self.mask, self.query, key.transpose(-2, -1))
        attended = torch.bmm(F.softmax(scores, dim=-1), value)
        output = attended.transpose(0, 1).contiguous().view(self.query_count, attn.embed_dim)
        output = attn.out_proj(output).view(self.query_count, 1, attn.embed_dim).permute(1, 0, 2)
        return resampler.ln_post(output) @ resampler.proj

    def __call__(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.resample(self.encode(pixels))


@torch.no_grad()
def prepare_fixed_grid(vision, resampler) -> FixedGridVision | None:
    if vision is None or vision._encoder_graph is None:
        return None
    patch = vision.embeddings.patch_embedding.weight
    if (
        patch.device.type != "npu"
        or patch.dtype != torch.bfloat16
        or resampler.query.device != patch.device
        or resampler.query.dtype != patch.dtype
        or resampler.attn.in_proj_bias is None
        or any(size < required for size, required in zip(resampler.max_size, _GRID, strict=True))
    ):
        return None
    return FixedGridVision(vision, resampler)

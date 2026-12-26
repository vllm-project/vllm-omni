# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Decoder half of Ora's FSQ action codec: five action tokens to a normalized (5, 20) chunk."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from pathlib import Path

import torch
from torch import nn

ACTION_DIM = 20


class _TransformerBlock(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.norm_attention = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm_mlp = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        normed = self.norm_attention(tokens)
        tokens = tokens + self.attention(normed, normed, normed, need_weights=False)[0]
        return tokens + self.mlp(self.norm_mlp(tokens))


class _Decoder(nn.Module):
    def __init__(self, width: int, depth: int, latent_positions: int, chunk_length: int, heads: int) -> None:
        super().__init__()
        self.chunk_length = chunk_length
        self.latent_positions_embed = nn.Parameter(torch.zeros(latent_positions, width))
        self.frame_queries = nn.Parameter(torch.zeros(chunk_length, width))
        self.blocks = nn.ModuleList(_TransformerBlock(width, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, ACTION_DIM)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        latents = features + self.latent_positions_embed
        queries = self.frame_queries.expand(len(features), -1, -1)
        tokens = torch.cat((queries, latents), dim=1)
        for block in self.blocks:
            tokens = block(tokens)
        return self.output(self.norm(tokens[:, : self.chunk_length]))


class _FSQFeatures(nn.Module):
    def __init__(self, width: int, levels: tuple[int, ...]) -> None:
        super().__init__()
        self.levels = levels
        self.codebook_size = math.prod(levels)
        self.out_proj = nn.Linear(len(levels), width)
        self.register_buffer("half_span", torch.tensor([(level - 1) / 2 for level in levels]))
        self.register_buffer("grid_shift", torch.tensor([0.5 if level % 2 == 0 else 0.0 for level in levels]))
        self.register_buffer(
            "radix", torch.tensor([math.prod(levels[i + 1 :]) for i in range(len(levels))], dtype=torch.long)
        )

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        levels = torch.tensor(self.levels, device=token_ids.device)
        digits = (token_ids.long().unsqueeze(-1) // self.radix) % levels
        return self.out_proj(digits.float() - self.half_span)


class OraActionDecoder(nn.Module):
    """Frozen FSQ decoder; the checkpoint's encoder and ``quantizer.in_proj`` are not loaded."""

    def __init__(
        self,
        *,
        width: int,
        decoder_depth: int,
        heads: int,
        chunk_length: int,
        latent_positions: int,
        fsq_levels: tuple[int, ...],
        clip_value: float,
        mu_law: float,
    ) -> None:
        super().__init__()
        self.chunk_length = chunk_length
        self.num_tokens = latent_positions
        self.clip_value = clip_value
        self.mu_law = mu_law
        self.quantizer = _FSQFeatures(width, fsq_levels)
        self.decoder = _Decoder(width, decoder_depth, latent_positions, chunk_length, heads)

    @property
    def codebook_size(self) -> int:
        return self.quantizer.codebook_size

    @classmethod
    def from_checkpoint(cls, path: str | Path, expected_sha256: str) -> OraActionDecoder:
        with Path(path).open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != expected_sha256:
            raise ValueError(f"action tokenizer SHA-256 mismatch for {path}: expected {expected_sha256}, got {digest}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        args: Mapping[str, object] = checkpoint["arguments"]
        if (
            args["architecture"] != "h32_conv_fsq"
            or args["rotation_representation"] != "rot6d"
            or args["fsq_groups"] != 1
            or args["factored_gripper"]
            or args["tangent_rotation"]
            or args["per_step_gripper"]
            or args.get("mu_law_gripper", False)
        ):
            raise ValueError(f"unsupported Ora action tokenizer layout: {dict(args)}")
        decoder = cls(
            width=args["width"],
            decoder_depth=args["decoder_depth"],
            heads=args["heads"],
            chunk_length=args["chunk_length"],
            latent_positions=args["latent_positions"],
            fsq_levels=tuple(args["fsq_levels"]),
            clip_value=float(args["clip_value"]),
            mu_law=float(args["mu_law"]),
        )
        state = {
            name: tensor
            for name, tensor in checkpoint["model"].items()
            if name.startswith("decoder.") or (name.startswith("quantizer.") and not name.startswith("quantizer.in_"))
        }
        decoder.load_state_dict(state, strict=True)
        return decoder.eval().requires_grad_(False)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Map ``(batch, num_tokens)`` codebook ids in ``[0, codebook_size)`` to ``(batch, chunk_length, 20)``."""
        if token_ids.dim() != 2 or token_ids.shape[1] != self.num_tokens:
            raise ValueError(f"action token ids must have shape (batch, {self.num_tokens}), got {token_ids.shape}")
        if token_ids.is_floating_point() or token_ids.is_complex() or token_ids.dtype == torch.bool:
            raise ValueError(f"action token ids must be integers, got {token_ids.dtype}")
        if bool(((token_ids < 0) | (token_ids >= self.codebook_size)).any()):
            raise ValueError(f"action token ids must lie in [0, {self.codebook_size})")
        prediction = self.decoder(self.quantizer(token_ids))
        arms = prediction.reshape(len(prediction), self.chunk_length, 2, 10)
        motion = 4.0 * torch.tanh(arms[..., :9] / 4.0)
        if self.mu_law:
            scaled = motion.abs() / self.clip_value
            motion = torch.sign(motion) * torch.expm1(scaled * math.log1p(self.mu_law)) / self.mu_law * self.clip_value
        gripper = arms[..., 9:].sigmoid()
        return torch.cat((motion, gripper), dim=-1).reshape(len(prediction), self.chunk_length, ACTION_DIM)

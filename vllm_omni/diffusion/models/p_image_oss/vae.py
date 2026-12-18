# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""P-Image-OSS VAE decoder.

P-Image-OSS keeps MiniMax-H3's latent space and decodes one latent frame with
MiniMax-H3's video ViT decoder blocks. Only the decoder half is built: the
encoder is needed for image editing, not text-to-image.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import MiniMaxH3VideoViTDecoder3d
from safetensors import safe_open
from torch import nn

from vllm_omni.diffusion.models.minimax_h3.image_vae import (
    MINIMAX_H3_IMAGE_VAE_RATIO,
    _assemble_tiles,
    _split_tiles,
)

# Rotary time coordinate of the decoded frame: frame 0 of the 7-frame grid
# the decoder was trained on, not the 1-frame grid's 0.
FRAME_POSITION = 2.0 * (0.5 / 7) - 1.0
# Decode tiling of the reference VAE, in pixels.
_TILE_SIZE = 256
_TILE_OVERLAP_MIN = 64
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)
_DECODER_PREFIXES = ("decoder.", "post_quant_conv.")


class PImageOSSViTDecoder(MiniMaxH3VideoViTDecoder3d):
    """MiniMax-H3's video ViT decoder for one frame: no temporal patch, fixed frame position."""

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, num_channels, _, height, width = hidden_states.shape

        hidden_states = hidden_states.permute(0, 2, 3, 4, 1).reshape(batch_size, height * width, num_channels)
        hidden_states = self.proj_in(hidden_states)
        num_patches = hidden_states.shape[1]

        register_tokens = self.register_tokens.expand(batch_size, -1, -1).to(hidden_states.dtype)
        cls_token = torch.zeros_like(hidden_states[:, :1, :])
        hidden_states = torch.cat([hidden_states, register_tokens, cls_token], dim=1)

        device = hidden_states.device
        grids = [torch.full((1,), FRAME_POSITION, dtype=torch.float32, device=device)] + [
            2.0 * (torch.arange(0.5, size, dtype=torch.float32, device=device) / size) - 1.0 for size in (height, width)
        ]
        position_ids = torch.stack(torch.meshgrid(*grids, indexing="ij"), dim=-1).flatten(0, 2)
        position_ids = position_ids.unsqueeze(0).expand(batch_size, -1, -1)
        suffix_ids = position_ids.new_zeros((batch_size, self.num_register_tokens + 1, 3))
        rotary_emb = self.rope(torch.cat([position_ids, suffix_ids], dim=1))

        for block in self.transformer_blocks:
            hidden_states = block(hidden_states, rotary_emb)

        # `proj_out` is float32 and the rest of the decoder is not.
        hidden_states = self.norm_out(hidden_states).to(self.proj_out.weight.dtype)
        hidden_states = self.proj_out(hidden_states)[:, :num_patches]

        patch = self.patch_size
        hidden_states = hidden_states.view(batch_size, height, width, self.out_channels, patch, patch)
        hidden_states = hidden_states.permute(0, 3, 1, 4, 2, 5).contiguous()
        return hidden_states.reshape(batch_size, self.out_channels, 1, height * patch, width * patch)


class PImageOSSVAE(nn.Module):
    """Decoder half of P-Image-OSS's ``vae/``: normalized latents to RGB pixels."""

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        channels = int(config["latent_channels"])
        ratio = math.prod(config["spatial_downsample_factors"])
        if ratio != MINIMAX_H3_IMAGE_VAE_RATIO:
            raise ValueError(f"expected a {MINIMAX_H3_IMAGE_VAE_RATIO}x spatial ratio, got {ratio}")
        self.post_quant_conv = nn.Conv3d(channels, channels, kernel_size=1)
        self.decoder = PImageOSSViTDecoder(
            in_channels=channels,
            out_channels=int(config["out_channels"]),
            patch_size=ratio,
            patch_size_t=1,
            num_layers=int(config["decoder_num_layers"]),
            num_attention_heads=int(config["decoder_num_attention_heads"]),
            attention_head_dim=int(config["decoder_attention_head_dim"]),
            num_register_tokens=int(config["decoder_num_register_tokens"]),
            ffn_mult=int(config["decoder_ffn_mult"]),
            rope_theta=float(config["decoder_rope_theta"]),
            rope_dim_ratio=float(config["decoder_rope_dim_ratio"]),
            norm_eps=float(config["decoder_norm_eps"]),
        )
        # The reference keeps the output projection in float32; the rest
        # follows the build dtype.
        self.decoder.proj_out.float()

        fp32 = torch.float32
        for name, values in (("latents_mean", config["latents_mean"]), ("latents_std", config["latents_std"])):
            if len(values) != channels:
                raise ValueError(f"vae {name} must contain {channels} values, got {len(values)}")
            self.register_buffer(name, torch.tensor(values, dtype=fp32).view(1, -1, 1, 1, 1), persistent=False)
        self.register_buffer("pixel_mean", torch.tensor(_IMAGENET_MEAN, dtype=fp32).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("pixel_std", torch.tensor(_IMAGENET_STD, dtype=fp32).view(1, 3, 1, 1), persistent=False)

    @classmethod
    def from_pretrained(cls, path: str | Path) -> PImageOSSVAE:
        """Build on CPU and load the decoder tensors; the encoder tensors are not read."""
        path = Path(path)
        model = cls(json.loads((path / "config.json").read_text(encoding="utf-8")))
        with safe_open(str(path / "diffusion_pytorch_model.safetensors"), framework="pt") as f:
            state = {name: f.get_tensor(name) for name in f.keys() if name.startswith(_DECODER_PREFIXES)}
        model.load_state_dict(state, strict=True)
        return model.eval()

    @torch.inference_mode()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Normalized ``[B, C, 1, h, w]`` latents to ``[B, 3, 16h, 16w]`` float32 pixels in [0, 1]."""
        z = latents.float() * self.latents_std + self.latents_mean
        z = z.to(self.post_quant_conv.weight.dtype)

        ratio = MINIMAX_H3_IMAGE_VAE_RATIO
        y_starts, y_sizes, y_overlaps = _split_tiles(z.shape[-2] * ratio, _TILE_SIZE, _TILE_OVERLAP_MIN)
        x_starts, x_sizes, x_overlaps = _split_tiles(z.shape[-1] * ratio, _TILE_SIZE, _TILE_OVERLAP_MIN)
        rows = [
            [
                self.decoder(self.post_quant_conv(z[..., y // ratio : (y + h) // ratio, x // ratio : (x + w) // ratio]))
                for x, w in zip(x_starts, x_sizes)
            ]
            for y, h in zip(y_starts, y_sizes)
        ]
        image = _assemble_tiles(rows, y_overlaps, x_overlaps)[:, :, 0]
        return (image.float() * self.pixel_std + self.pixel_mean).clamp(0, 1)

# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# SPDX-License-Identifier: Apache-2.0
"""Shared FlashGen / vLLM-Omni 384P SR contract. Tensor geometry is T,H,W."""

import hashlib
import os
from pathlib import Path

import torch

from .latent_upscaler import (
    MiniMaxH3LatentResizer3D,
    MiniMaxH3LatentUpscaler,
    _read_state_dict,
    detect_minimax_h3_upscaler_arch,
    resolve_minimax_h3_latent_upscale_target,
)

POLICY = {
    "version": 1,
    "threshold_px": 768,
    "tier": 1,
    "below": "lbh_2d_conv_v1",
    "at_or_above": "lbh_3d_conv_v1_x2",
    "sha256_2d": "f35307b93a19415acf1ec544148592f2a9c76c67421db5ee41fdfbe6360ecf44",
    "sha256_3d": "4f57821f5837f32f7142b67d815606dbd7550f194e5c769f7d6c3f83b146a5e6",
}
DEFAULT_2D = (
    "/lora/upscaler/minimax_h3_latent_upscaler_2d_conv_v1/minimax_h3_latent_upscaler_2d_conv_v1_bf16.safetensors"
)


def verify(path, digest):
    with Path(path).open("rb") as f:
        checksum = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            checksum.update(chunk)
        if checksum.hexdigest() != digest:
            raise ValueError(f"Unexpected frozen SR weights: {path}")


def build_upscalers(state, stats, device):
    from .lbh_upscale_2d import LatentResizer2D

    path = Path(os.environ.get("H3_SR_2D_PATH") or DEFAULT_2D)
    verify(path, POLICY["sha256_2d"])
    with torch.device("meta"):
        two = LatentResizer2D()
        three = MiniMaxH3LatentResizer3D(detect_minimax_h3_upscaler_arch(state))
    two.load_state_dict(_read_state_dict(path), strict=True, assign=True)
    three.load_state_dict(state, strict=True, assign=True)
    return tuple(
        MiniMaxH3LatentUpscaler(
            net, device=device, dtype=torch.bfloat16, latents_mean=stats[0], latents_std=stats[1], resident=True
        )
        for net in (two, three)
    )


def upscale(two, three, video, size, short_px):
    t, h, w = size
    if t != video.shape[-3] or short_px <= 384 or not 0 <= min(h, w) * 16 - short_px < 64:
        raise ValueError("Requested SR resolution and latent canvas differ")
    target = resolve_minimax_h3_latent_upscale_target(
        latent_height=video.shape[-2], latent_width=video.shape[-1], height=h * 16, width=w * 16
    )
    if short_px < POLICY["threshold_px"]:
        return two.upscale(video.float(), target)
    if (h, w) != tuple(2 * n for n in video.shape[-2:]):
        raise ValueError("3D SR requires an exact spatial 2x canvas")
    return three.upscale(video.float(), target)

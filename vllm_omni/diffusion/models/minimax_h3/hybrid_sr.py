# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# SPDX-License-Identifier: Apache-2.0
"""Shared FlashGen / vLLM-Omni 384P SR contract. Tensor geometry is T,H,W."""

import hashlib
import os
from pathlib import Path

import torch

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


def load_2d(loader, device):
    path = os.environ.get("H3_SR_2D_PATH") or DEFAULT_2D
    verify(path, POLICY["sha256_2d"])
    with torch.random.fork_rng(devices=[]):
        net = loader(path, device)
    if not net.resizer.use_dual_scale:
        raise ValueError("Expected a dual-scale LBH 2D model")
    return net.eval().requires_grad_(False)


def route(short_px):
    if short_px <= 384:
        raise ValueError("Short side <=384 uses the native sampler")
    return "2d" if short_px < POLICY["threshold_px"] else "3d"


def upscale(net2, net3, video, size, mean, std, short_px):
    t, h, w = size
    if t != video.shape[-3] or not (0 <= min(h, w) * 16 - short_px < 64):
        raise ValueError("Requested SR resolution and latent canvas differ")
    normalized = (video.bfloat16() - mean) / std
    if route(short_px) == "2d":
        result = net2(normalized, target_hw=(h, w), enable_chunking=False, tier=POLICY["tier"])
    else:
        if (h, w) != tuple(2 * n for n in video.shape[-2:]):
            raise ValueError("3D SR requires an exact spatial 2x canvas")
        result = net3(normalized, (t, h, w))
    if result.shape[-3:] != (t, h, w):
        raise ValueError("SR failed to preserve the requested video geometry")
    return (result * std + mean).float()

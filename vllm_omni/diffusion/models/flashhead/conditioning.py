# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted from Soul-AILab/SoulX-FlashHead (8ca0f753, Apache-2.0) and
# sgl-project/sglang-omni (a4c04b84, Apache-2.0) for batched inference.
# Copyright 2024-2025 The Alibaba Wan Team Authors and Soul AI Lab.
"""Portrait, streaming audio and color conditioning for FlashHead."""

import math
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

VIDEO_SIZE = 512
GENERATED_FRAMES = 33
MOTION_FRAMES = 9
CHUNK_FRAMES = GENERATED_FRAMES - MOTION_FRAMES
FPS = 25
SAMPLE_RATE = 16_000
CHUNK_SAMPLES = CHUNK_FRAMES * SAMPLE_RATE // FPS
CONTEXT_SAMPLES = 8 * SAMPLE_RATE
_CONTEXT_FRAMES = CONTEXT_SAMPLES * FPS // SAMPLE_RATE
_AUDIO_RADIUS = 2


def _crop_portrait(image: Image.Image) -> np.ndarray:
    if not image.width or not image.height:
        raise ValueError("FlashHead requires a nonempty portrait")
    if Image.MAX_IMAGE_PIXELS is not None and image.width * image.height > Image.MAX_IMAGE_PIXELS:
        raise ValueError("FlashHead portrait exceeds the Pillow pixel limit")
    image = ImageOps.exif_transpose(image).convert("RGB")
    scale = VIDEO_SIZE / min(image.size)
    width, height = (math.ceil(scale * size) for size in image.size)
    left = round((width - VIDEO_SIZE) / 2)
    top = round((height - VIDEO_SIZE) / 2)
    box = (
        left * image.width / width,
        top * image.height / height,
        (left + VIDEO_SIZE) * image.width / width,
        (top + VIDEO_SIZE) * image.height / height,
    )
    return np.asarray(image.resize((VIDEO_SIZE, VIDEO_SIZE), resample=Image.Resampling.BILINEAR, box=box))


def prepare_portraits(images: Sequence[Image.Image], *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Return one normalized RGB reference frame per request as [B, 3, 1, 512, 512]."""
    pixels = torch.from_numpy(np.stack([_crop_portrait(image) for image in images]))
    portraits = pixels.permute(0, 3, 1, 2).contiguous().unsqueeze(2).to(device=device, dtype=dtype)
    return (portraits / 255 - 0.5) * 2


def encode_audio(
    waveforms: np.ndarray,
    feature_extractor: Wav2Vec2FeatureExtractor,
    wav2vec: Wav2Vec2Model,
    *,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Encode the last eight seconds of each stream as [B, 33, 5, 12, 768]."""
    if waveforms.ndim != 2 or not waveforms.shape[0] or waveforms.shape[1] != CONTEXT_SAMPLES:
        raise ValueError(f"Expected a batch of {CONTEXT_SAMPLES}-sample audio windows")
    if waveforms.dtype != np.float32 or not np.isfinite(waveforms).all():
        raise ValueError("Expected finite float32 audio samples")
    values = feature_extractor(list(waveforms), sampling_rate=SAMPLE_RATE, return_tensors="pt").input_values
    with torch.autocast(device_type=wav2vec.device.type, enabled=False):
        rows = values.to(wav2vec.device).split(1)
        features = torch.cat([wav2vec.feature_extractor(row) for row in rows])
        features = F.interpolate(features, size=_CONTEXT_FRAMES, mode="linear", align_corners=True)
        hidden, _ = wav2vec.feature_projection(features.transpose(1, 2))
        encoder = wav2vec.encoder
        hidden = encoder.layer_norm(hidden + encoder.pos_conv_embed(hidden))
        layers = []
        for layer in encoder.layers:
            output = layer(hidden)
            hidden = output[0] if isinstance(output, tuple) else output
            layers.append(hidden[:, -(GENERATED_FRAMES + _AUDIO_RADIUS) :])

    tail = torch.stack(layers, dim=2).to(dtype)
    starts = torch.arange(GENERATED_FRAMES, device=tail.device)
    offsets = torch.arange(2 * _AUDIO_RADIUS + 1, device=tail.device)
    return tail[:, (starts[:, None] + offsets).clamp_max(tail.shape[1] - 1)]


_D65 = (0.95047, 1.0, 1.08883)
_RGB_TO_XYZ = (
    (0.4124564, 0.3575761, 0.1804375),
    (0.2126729, 0.7151522, 0.0721750),
    (0.0193339, 0.1191920, 0.9503041),
)
_XYZ_TO_RGB = (
    (3.2404542, -1.5371385, -0.4985314),
    (-0.9692660, 1.8760108, 0.0415560),
    (0.0556434, -0.2040259, 1.0572252),
)


def _to_lab(video: torch.Tensor) -> torch.Tensor:
    rgb = ((video + 1) / 2).permute(0, 2, 3, 4, 1)
    linear = torch.where(rgb > 0.04045, ((rgb + 0.055) / 1.055).pow(2.4), rgb / 12.92)
    xyz = linear @ linear.new_tensor(_RGB_TO_XYZ).T
    xyz = (xyz / xyz.new_tensor(_D65)).clamp(1e-8, 1.0)
    scaled = torch.where(xyz > 0.008856, xyz.pow(1 / 3), (903.3 * xyz + 16) / 116)
    x, y, z = scaled.unbind(dim=-1)
    return torch.stack((116 * y - 16, 500 * (x - y), 200 * (y - z)), dim=-1)


def _from_lab(lab: torch.Tensor) -> torch.Tensor:
    lightness, a, b = lab.unbind(dim=-1)
    fy = (lightness + 16) / 116
    fx = a / 500 + fy
    fz = fy - b / 200
    x = torch.where(fx**3 > 0.008856, fx**3, (116 * fx - 16) / 903.3)
    y = torch.where(lightness > 903.3 * 0.008856, fy**3, lightness / 903.3)
    z = torch.where(fz**3 > 0.008856, fz**3, (116 * fz - 16) / 903.3)
    xyz = torch.stack((x, y, z), dim=-1) * lab.new_tensor(_D65)
    linear = xyz @ xyz.new_tensor(_XYZ_TO_RGB).T
    rgb = torch.where(linear > 0.0031308, 1.055 * linear.pow(1 / 2.4) - 0.055, 12.92 * linear)
    return (rgb.clamp(0, 1).permute(0, 4, 1, 2, 3) * 2 - 1).contiguous()


def portrait_color_stats(portraits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Cache per-portrait Lab mean and standard deviation as [B, 1, 1, 1, 3]."""
    lab = _to_lab(portraits)
    return lab.mean(dim=(2, 3), keepdim=True), lab.std(dim=(2, 3), correction=0, keepdim=True)


def match_colors(video: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """Match each decoded frame to its own portrait before re-encoding motion."""
    if mean.shape != (video.shape[0], 1, 1, 1, 3) or std.shape != mean.shape:
        raise ValueError("Expected one set of portrait color statistics per video")
    lab = _to_lab(video)
    spread = lab.std(dim=(2, 3), correction=0, keepdim=True)
    spread = torch.where(spread <= 1e-8, torch.ones_like(spread), spread)
    return _from_lab((lab - lab.mean(dim=(2, 3), keepdim=True)) * (std / spread) + mean)


def output_frames(video: torch.Tensor, motion_frames: int = MOTION_FRAMES) -> torch.Tensor:
    """Discard motion history and return RGB bytes [B, frames, H, W, 3]."""
    pixels = ((video[:, :, motion_frames:].float() + 1) / 2).clamp(0, 1) * 255
    return pixels.permute(0, 2, 3, 4, 1).to(torch.uint8).contiguous()

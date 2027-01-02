# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Worker-side patch packing and position buckets for MiniCPM-o 5.5."""

from functools import lru_cache

import numpy as np
import torch
from PIL import Image
from vllm.model_executor.models.idefics2_vision_model import Idefics2VisionEmbeddings

from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import EncoderRequestError

from .geometry import frame_grid


def normalize_pixels(pixels: torch.Tensor) -> torch.Tensor:
    """Normalize a private float32 buffer in the same order as the CPU processor."""
    return pixels.div_(255).sub_(0.5).div_(0.5)


_BITS = 22


@lru_cache(maxsize=32)
def _bicubic_axis(source: int, target: int, device: torch.device):
    """Pillow bicubic (a = -0.5), with truncated and renormalized edge filters."""
    scale = source / target
    width = max(scale, 1.0)
    center = (np.arange(target) + 0.5) * scale
    start = np.maximum((center - 2 * width + 0.5).astype(np.int64), 0)
    index = start[:, None] + np.arange(int(np.ceil(4 * width)))
    x = np.abs((index - center[:, None] + 0.5) * (1.0 / width))
    coeff = np.where(x < 1, (1.5 * x - 2.5) * x * x + 1, -0.5 * (((x - 5) * x + 8) * x - 4))
    coeff[(index >= source) | (x >= 2)] = 0
    coeff /= coeff.cumsum(axis=1)[:, -1:]
    weights = (coeff * (1 << _BITS) + np.copysign(0.5, coeff)).astype(np.int32)
    return torch.from_numpy(index.clip(max=source - 1).reshape(-1)).to(device), torch.from_numpy(weights).to(device)


def resize_filters(
    pixels: torch.Tensor, height: int, width: int, *, device: torch.device | None = None
) -> tuple[torch.Tensor, ...]:
    """Resolve axis tensors before capture so graph inputs outlive the coefficient cache."""
    return tuple(
        tensor
        for dim, target in ((1, width), (0, height))
        if pixels.shape[dim] != target
        for tensor in _bicubic_axis(pixels.shape[dim], target, device or pixels.device)
    )


def resize_rgb(pixels: torch.Tensor, height: int, width: int, filters: tuple[torch.Tensor, ...]) -> torch.Tensor:
    axes = iter(filters)
    for dim, target in ((1, width), (0, height)):
        if pixels.shape[dim] == target:
            continue
        indices, coeff = next(axes), next(axes)
        samples = pixels.index_select(dim, indices).unflatten(dim, coeff.shape)
        weights = coeff[:, :, None] if dim == 1 else coeff[:, :, None, None]
        result = (samples * weights).sum(dim=dim + 1, dtype=torch.int32)
        pixels = result.add_(1 << (_BITS - 1)).bitwise_right_shift_(_BITS).clamp_(0, 255).byte()
    return pixels


def prepare_frame(frame: Image.Image, *, scaled_jpeg: bool = False, pinned_bytes: bool = False) -> dict:
    """Prepare a camera frame for NaViT, deferring small RGB resizes to the worker.

    Keep the checkpoint's PIL bicubic resampling. Scaled JPEG decoding
    trades exact pixel values for lower processing latency.
    """
    rows, cols = frame_grid(*frame.size)
    patch = 14
    target = (cols * patch, rows * patch)
    if scaled_jpeg and frame.format == "JPEG":
        try:
            frame.draft("RGB", target)
            frame.load()
        except (OSError, SyntaxError, ValueError) as exc:
            raise EncoderRequestError("invalid omni duplex video frame payload") from exc
    if frame.mode != "RGB":
        frame = frame.convert("RGB")
    grid = torch.tensor([[rows, cols]], dtype=torch.long, device="cpu")
    horizontal_first = frame.height - target[1] <= max(0, 2 * (frame.width - target[0]))
    if (
        pinned_bytes
        and horizontal_first
        and frame.width <= 2 * target[0]
        and frame.height <= 2 * target[1]
        and max(target) <= 2048
    ):
        rgb = np.asarray(frame)
        pixels = torch.empty(rgb.shape, device="cpu", dtype=torch.uint8, pin_memory=True)
        np.copyto(pixels.numpy(), rgb)
        return {"pixel_values": [[pixels]], "tgt_sizes": [grid], "camera_grid": (rows, cols)}

    image = frame.resize(target, Image.Resampling.BICUBIC)
    patches = np.asarray(image).reshape(rows, patch, cols, patch, 3).transpose(4, 1, 0, 2, 3)
    if pinned_bytes:
        pixels = torch.empty(patches.shape, device="cpu", dtype=torch.uint8, pin_memory=True)
        np.copyto(pixels.numpy(), patches)
    else:
        pixels = normalize_pixels(torch.from_numpy(patches.astype(np.float32, order="C")))
    return {"pixel_values": [[pixels.reshape(3, patch, -1)]], "tgt_sizes": [grid]}


class DuplexVisionEmbeddings(Idefics2VisionEmbeddings):
    """Map each patch to its NaViT bucket without floating-point boundaries."""

    def get_position_ids(self, patch_attention_mask, tgt_sizes=None):
        if tgt_sizes is None:
            return super().get_position_ids(patch_attention_mask)
        mask = patch_attention_mask.flatten(1)
        h, w = tgt_sizes.to(device=mask.device, dtype=torch.long).clamp_min(1).split(1, dim=1)
        indices = torch.arange(mask.shape[1], device=mask.device)
        side = self.num_patches_per_side
        rows = (indices // w) * side // h
        cols = (indices % w) * side // w
        return torch.where(mask, rows * side + cols, 0)


def encode_uniform_frames(model, pixels, sizes, graphs):
    """Run the native ViT with a fixed grid. All patches are valid, including after merging."""
    h, w = sizes[0].tolist()
    split = model.config.insert_layer_id + 1
    merger = getattr(model, "vit_merger", None)
    if (
        split <= 0
        or h <= 0
        or w <= 0
        or h % 4 != 0
        or w % 4 != 0
        or getattr(merger, "window_kernel_size", (2, 2)) != (2, 2)
        or sizes.tolist() != [[h, w]] * len(pixels)
        or any(p.shape[-1] != 14 * h * w for p in pixels)
        or merger is None
    ):
        return None
    patch_weight = getattr(
        getattr(getattr(getattr(model, "vpm", None), "embeddings", None), "patch_embedding", None), "weight", None
    )
    target_dtype = patch_weight.dtype if isinstance(patch_weight, torch.Tensor) else None

    def encode(batch, grid):
        if target_dtype is not None and batch.dtype != target_dtype:
            batch = batch.to(dtype=target_dtype)
        mask = torch.ones((len(batch), 1, h * w), dtype=torch.bool, device=batch.device)
        hidden = model.vpm.embeddings(batch, patch_attention_mask=mask, tgt_sizes=grid)
        layers = model.vpm.encoder.layers
        hidden = model._run_vpm_layers(layers[:split], hidden, None, None)
        merged = []
        for frame in hidden:
            frame = frame + merger._apply_window_attention(merger.layer_norm1(frame), h, w)
            merged.append(merger._apply_mlp_downsample(frame, h, w))
        hidden = model._run_vpm_layers(layers[split:], torch.stack(merged), None, None)
        return tuple(model.merger(model.vpm.post_layernorm(hidden), sizes // 2))

    batch = torch.stack(pixels)
    if batch.device.type == "npu" and target_dtype is not None and batch.dtype != target_dtype:
        batch = batch.to(dtype=target_dtype)
    return list(graphs.run((h, w), encode, batch, sizes.to(batch.device, non_blocking=True)))

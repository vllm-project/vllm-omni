# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Qwen3-Omni encoder input IPC layouts and scheduling token estimates."""

from __future__ import annotations

from typing import Any

import torch
from vllm.model_executor.models.qwen3_omni_moe_thinker import _get_feat_extract_output_lengths

from vllm_omni.distributed.ec_transfer.transport import IpcInputs, mapped_tensors

DEFAULT_QWEN3_ENCODER_TOKEN_BUDGET = 32768
# DeepStack vision embeddings are 4x wider than text hidden_size (8192 * bf16 = 16 KB/token).
QWEN3_IPC_BUFFER_BYTES = 64 * 1024 * 1024


def prepare_image_ipc(payload: dict[str, Any]) -> IpcInputs:
    pixels = payload.get("pixel_values")
    if isinstance(pixels, torch.Tensor) and pixels.device.type == "cpu":
        rest = {k: v for k, v in payload.items() if k != "pixel_values"}
        return IpcInputs("image_ipc", [pixels], (rest,))
    return IpcInputs("image_ipc", [], (payload,))


def prepare_video_ipc(payload: dict[str, Any]) -> IpcInputs:
    pixels = payload.get("pixel_values_videos")
    if isinstance(pixels, torch.Tensor) and pixels.device.type == "cpu":
        rest = {k: v for k, v in payload.items() if k != "pixel_values_videos"}
        return IpcInputs("video_ipc", [pixels], (rest,))
    return IpcInputs("video_ipc", [], (payload,))


def unpack_ipc_payload(operation: str, descriptor: tuple[Any, ...], buffer: torch.Tensor) -> tuple[str, dict[str, Any]]:
    dtype, shapes, rest = descriptor
    (pixels,) = mapped_tensors(dtype, shapes, buffer)
    if operation == "image_ipc":
        return "image", {**rest, "pixel_values": pixels}
    if operation == "video_ipc":
        return "video", {**rest, "pixel_values_videos": pixels}
    raise ValueError(f"Unknown Qwen3-Omni IPC operation {operation!r}")


def estimate_qwen3_encoder_rows(operation: str, payload: dict[str, Any], *, spatial_merge_size: int) -> int:
    if operation == "image":
        grid = payload.get("image_grid_thw")
        if grid is None:
            embeds = payload.get("image_embeds")
            return int(embeds.shape[0]) if isinstance(embeds, torch.Tensor) else 1
        grid_t = torch.as_tensor(grid, dtype=torch.int64).reshape(-1, 3)
        return int((grid_t.prod(-1) // (spatial_merge_size * spatial_merge_size)).sum().item())
    if operation == "video":
        grid = payload.get("video_grid_thw")
        if grid is None:
            embeds = payload.get("video_embeds")
            return int(embeds.shape[0]) if isinstance(embeds, torch.Tensor) else 1
        grid_t = torch.as_tensor(grid, dtype=torch.int64).reshape(-1, 3)
        return int((grid_t.prod(-1) // (spatial_merge_size * spatial_merge_size)).sum().item())
    if operation == "audio":
        lengths = payload.get("audio_feature_lengths")
        if lengths is None:
            return 1
        if isinstance(lengths, list):
            lengths_t = torch.cat([torch.as_tensor(x, dtype=torch.int64).reshape(-1) for x in lengths])
        else:
            lengths_t = torch.as_tensor(lengths, dtype=torch.int64).reshape(-1)
        return int(_get_feat_extract_output_lengths(lengths_t).sum().item())
    raise ValueError(f"Unknown Qwen3-Omni encoder operation {operation!r}")

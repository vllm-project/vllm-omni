# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
#
# Adapted from NVlabs/alpamayo2-edge (Apache-2.0), commit 02f55a7:
#   src/alpamayo2_edge/chat_template.py
#   src/alpamayo2_edge/sample.py (camera profile, canonical frame order)
#   src/alpamayo2_edge/helper.py (per-camera resize, closed thinking block)
"""Prompt construction for Alpamayo 2 Edge trajectory requests."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torchvision.transforms.functional import InterpolationMode, resize
from transformers import PretrainedConfig, PreTrainedTokenizerBase
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

from vllm_omni.model_executor.models.alpamayo2_common.processing import fuse_history_tokens

CAMERA_DISPLAY_NAMES = {
    0: "Front left camera",
    1: "Front camera",
    2: "Front right camera",
    3: "Rear left camera",
    5: "Rear right camera",
    6: "Front telephoto camera",
}
CAMERA_FRAME_COUNTS = {0: 3, 1: 5, 2: 3, 3: 3, 5: 3, 6: 5}
CAMERA_PIXEL_BOUNDS = {
    camera: (163840, 196608) if camera in (1, 6) else (81920, 98304) for camera in CAMERA_FRAME_COUNTS
}
_RESIZE_FACTOR = 32

_SYSTEM_PROMPT = "You are a driving assistant that generates safe and accurate actions."
_DRIVING_TASK = (
    "Your task: output the chain-of-thought reasoning of the driving process, then output the future trajectory."
)
CLOSED_THINKING = "<think></think>"


def canonical_frame_order(camera_indices: torch.Tensor, timestamps: torch.Tensor) -> torch.Tensor:
    """Frame indices sorted by camera, then capture time."""
    by_time = torch.argsort(timestamps, stable=True)
    return by_time[torch.argsort(camera_indices[by_time], stable=True)]


def relative_time_labels(timestamps: torch.Tensor) -> list[str]:
    """``<t=-1.0s>`` labels relative to the last frame (in camera-major order), one decimal."""
    return [f"<t={delta / 1_000_000:z.1f}s>" for delta in (timestamps - timestamps[-1]).tolist()]


def resize_frame(frame: torch.Tensor, camera: int) -> torch.Tensor:
    """Resize a ``(3, H, W)`` uint8 frame to its camera's pixel budget, as the reference does."""
    min_pixels, max_pixels = CAMERA_PIXEL_BOUNDS[camera]
    height, width = smart_resize(*frame.shape[-2:], factor=_RESIZE_FACTOR, min_pixels=min_pixels, max_pixels=max_pixels)
    return resize(frame, [height, width], interpolation=InterpolationMode.BICUBIC)


def build_trajectory_messages(
    camera_indices: Sequence[int],
    timestamps_us: Sequence[int],
    nav_text: str,
    config: PretrainedConfig,
) -> list[dict[str, Any]]:
    """Chat messages for chain-of-thought reasoning followed by a trajectory.

    Frames must already be in camera-major, then time order; each image entry
    stands for the frame at the same position.
    """
    timestamps = torch.as_tensor(timestamps_us, dtype=torch.int64)
    content: list[dict[str, Any]] = []
    previous = None
    for camera, label in zip(camera_indices, relative_time_labels(timestamps), strict=True):
        if config.include_camera_ids and camera != previous:
            content.append({"type": "text", "text": f"{CAMERA_DISPLAY_NAMES[camera]}: "})
        content.append({"type": "text", "text": label})
        content.append({"type": "image"})
        previous = camera
    history = "<|traj_history|>" * int(config.tokens_per_history_traj)
    content += [
        {"type": "text", "text": "\n"},
        {"type": "text", "text": f"<|traj_history_start|>{history}<|traj_history_end|>"},
        {"type": "text", "text": "\n"},
        {"type": "text", "text": f"Navigation input is: {nav_text}"},
        {"type": "text", "text": "\n"},
        {"type": "text", "text": _DRIVING_TASK},
    ]
    return [
        {"role": "system", "content": [{"type": "text", "text": _SYSTEM_PROMPT}]},
        {"role": "user", "content": content},
    ]


def build_trajectory_prompt(
    tokenizer: PreTrainedTokenizerBase,
    config: PretrainedConfig,
    *,
    frames: Sequence[torch.Tensor],
    camera_indices: Sequence[int],
    timestamps_us: Sequence[int],
    nav_text: str,
    ego_history_xyz: torch.Tensor,
) -> dict[str, Any]:
    """Reasoning-stage prompt: token ids with the encoded ego history fused in, and the resized frames.

    ``frames`` holds ``N`` uint8 ``(3, H, W)`` frames (a list, or one
    ``(N, 3, H, W)`` tensor) with one camera index and capture timestamp
    (microseconds) per frame, in any order; frames are sorted by camera, then
    time. A frame already resized to its camera's budget keeps its size.
    """
    cameras = torch.as_tensor(camera_indices, dtype=torch.int64)
    timestamps = torch.as_tensor(timestamps_us, dtype=torch.int64)
    order = canonical_frame_order(cameras, timestamps)
    cameras, timestamps = cameras[order].tolist(), timestamps[order].tolist()
    images = [resize_frame(frames[index], camera) for index, camera in zip(order.tolist(), cameras, strict=True)]

    messages = build_trajectory_messages(cameras, timestamps, nav_text, config)
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if not prompt.endswith(CLOSED_THINKING):
        raise ValueError(f"The checkpoint chat template must end the generation prompt with {CLOSED_THINKING}")
    prompt_ids = torch.tensor(tokenizer.encode(prompt))
    return {
        "prompt_token_ids": fuse_history_tokens(prompt_ids, ego_history_xyz, config).tolist(),
        "multi_modal_data": {"image": images},
    }

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The MiniMax and HuggingFace Teams. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Ported verbatim from OpenSenseNova/SenseNova-Realita (Apache-2.0) at a1441c2c15a4f2fae312bacb2f58ed23d1605ebc,
# sensenova_realita/packing.py; only the imports differ.

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

VIDEO_TAG = 0
TEXT_TAG = 1
AUDIO_TAG = 2
FPS = 24
FRAMES_PER_CHUNK = 17
LATENTS_PER_CHUNK = 5
PIXEL_MEAN = (0.485, 0.456, 0.406)
PIXEL_STD = (0.229, 0.224, 0.225)
AUDIO_LATENTS_PER_SECOND = 40
AUDIO_CHANNELS = 2

_ROPE_FRAME_RESCALE = 5.0 / 3.0
_ROPE_FRAMES_PER_LATENT = (1, 4, 4, 4, 4)
_ROPE_SPATIAL_SCALE = 32


@dataclass(frozen=True)
class PackedSequence:
    sequence_length: int
    position_ids: torch.Tensor
    token_tags: torch.Tensor
    video_indices: torch.Tensor
    audio_indices: torch.Tensor
    text_indices: torch.Tensor
    num_condition_video_rows: int = 0
    num_condition_audio_rows: int = 0


@dataclass(frozen=True)
class ImageReferenceGeometry:
    latent_height: int
    latent_width: int
    num_latent_frames: int = 1

    def num_video_rows(self, patch_size: tuple[int, int, int]) -> int:
        patch_t, patch_h, patch_w = patch_size
        return (
            self.num_latent_frames
            // patch_t
            * (self.latent_height // patch_h)
            * (self.latent_width // patch_w)
        )


def video_latent_num_frames(num_frames: int) -> int:
    if num_frames % FRAMES_PER_CHUNK != LATENTS_PER_CHUNK:
        raise ValueError(f"num_frames must have form 17*n+5, got {num_frames}")
    return (num_frames - LATENTS_PER_CHUNK) // FRAMES_PER_CHUNK * LATENTS_PER_CHUNK + 2


def audio_latent_num_frames(num_frames: int) -> int:
    return int(round(num_frames / FPS * AUDIO_LATENTS_PER_SECOND))


def patchify_video_latents(
    latents: torch.Tensor, patch_size: tuple[int, int, int] = (1, 2, 2)
) -> torch.Tensor:
    patch_t, patch_h, patch_w = patch_size
    batch, channels, frames, height, width = latents.shape
    if frames % patch_t or height % patch_h or width % patch_w:
        raise ValueError(
            f"latent shape {tuple(latents.shape)} is not divisible by {patch_size}"
        )
    latents = latents.reshape(
        batch,
        channels,
        frames // patch_t,
        patch_t,
        height // patch_h,
        patch_h,
        width // patch_w,
        patch_w,
    )
    latents = latents.permute(0, 2, 4, 6, 1, 3, 5, 7)
    return latents.reshape(-1, channels * patch_t * patch_h * patch_w).contiguous()


def unpatchify_video_tokens(
    rows: torch.Tensor,
    num_latent_frames: int,
    latent_height: int,
    latent_width: int,
    channels: int = 24,
    patch_size: tuple[int, int, int] = (1, 2, 2),
) -> torch.Tensor:
    patch_t, patch_h, patch_w = patch_size
    rows = rows.reshape(
        -1,
        num_latent_frames // patch_t,
        latent_height // patch_h,
        latent_width // patch_w,
        channels,
        patch_t,
        patch_h,
        patch_w,
    )
    rows = rows.permute(0, 4, 1, 5, 2, 6, 3, 7)
    return rows.reshape(
        -1, channels, num_latent_frames, latent_height, latent_width
    ).contiguous()


def unpack_audio_tokens(rows: torch.Tensor, num_audio_latents: int) -> torch.Tensor:
    rows = rows.reshape(AUDIO_CHANNELS, num_audio_latents, rows.shape[-1])
    return rows.permute(0, 2, 1).contiguous()


def spatial_position_grid(dim: int, patch: int, sqrt_area: float) -> torch.Tensor:
    ratio = dim / sqrt_area
    left = (1.0 - ratio) / 2.0
    grid = np.linspace(left, left + ratio, dim // patch, endpoint=False)
    return torch.from_numpy(grid * _ROPE_SPATIAL_SCALE).to(torch.float64)


def temporal_position_grid(num_latent_frames: int, origin: float) -> torch.Tensor:
    spans = torch.tensor(
        [
            _ROPE_FRAME_RESCALE
            * _ROPE_FRAMES_PER_LATENT[index % len(_ROPE_FRAMES_PER_LATENT)]
            for index in range(num_latent_frames)
        ],
        dtype=torch.float64,
    )
    return origin + torch.cat(
        [torch.zeros(1, dtype=torch.float64), spans[:-1].cumsum(0)]
    )


def frame_position_grid(
    latent_height: int, latent_width: int, patch_h: int, patch_w: int
) -> tuple[torch.Tensor, torch.Tensor]:
    sqrt_area = np.sqrt(latent_height * latent_width)
    height_grid = spatial_position_grid(latent_height, patch_h, sqrt_area)
    width_grid = spatial_position_grid(latent_width, patch_w, sqrt_area)
    grids = torch.meshgrid(height_grid, width_grid, indexing="ij")
    return torch.stack([grid.reshape(-1) for grid in grids], -1), width_grid


def build_row_timesteps(
    layout: PackedSequence,
    *,
    video_timestep: float,
    audio_timestep: float,
    condition_video_timestep: float = 0.999,
    condition_audio_timestep: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    row_timesteps = torch.full(
        (layout.sequence_length,), video_timestep, dtype=torch.float32
    )
    row_timesteps[layout.video_indices[: layout.num_condition_video_rows]] = (
        condition_video_timestep
    )
    row_timesteps[layout.audio_indices[layout.num_condition_audio_rows :]] = (
        audio_timestep
    )
    if layout.num_condition_audio_rows:
        row_timesteps[layout.audio_indices[: layout.num_condition_audio_rows]] = (
            condition_audio_timestep
        )
    return torch.unique(row_timesteps, sorted=True, return_inverse=True)


def build_image_presentation(
    tokenizer,
    prompt: str,
    image_token_counts: list[int],
    num_audio_references: int = 0,
) -> tuple[list[int], list[int]]:
    def text(value: str) -> tuple[list[int], list[int]]:
        ids = tokenizer(value, add_special_tokens=False)["input_ids"]
        return ids, [TEXT_TAG] * len(ids)

    vision_start = tokenizer.convert_tokens_to_ids("<|vision_start|>")
    image_pad = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    vision_end = tokenizer.convert_tokens_to_ids("<|vision_end|>")
    token_ids: list[int] = []
    token_tags: list[int] = []

    def emit(ids: list[int], tags: list[int]) -> None:
        token_ids.extend(ids)
        token_tags.extend(tags)

    for index, token_count in enumerate(image_token_counts, start=1):
        emit(*text(f"<Picture {index}>: "))
        vision_ids = [vision_start] + [image_pad] * token_count + [vision_end]
        emit(vision_ids, [VIDEO_TAG] * len(vision_ids))
    for index in range(1, num_audio_references + 1):
        emit(*text(f"<Audio {index}>: "))
    emit(*text(prompt))
    return token_ids, token_tags

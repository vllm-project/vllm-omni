# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# SPDX-FileCopyrightText: Copyright (c) 2026 Alibaba Group Holding Limited.
# Camera and token-layout arithmetic adapted from SolarWM, Copyright 2026 SolarWM Contributors (Apache-2.0).
# Camera projective arithmetic also derives from PRoPE, Copyright (c) Authors of
# "PRoPE: Projective Positional Encoding for Multiview Transformers" (MIT; text in NOTICE).

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import torch
from torch import nn
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.logger import init_logger

from vllm_omni.diffusion.distributed.comm import all_to_all_5D, SeqAllToAll4D
from vllm_omni.diffusion.distributed.parallel_state import get_sp_group
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import MiniMaxH3Attention, MiniMaxH3DiTModel

from . import attention as fastpath
from .attention import (
    av_current_attention,
    prepare_sparkar_rotaries,
    sparkar_rollout_attention,
    SparkARAttentionContext,
)
from .rola import SparkARServingRoLa, SparkARServingRoLaConfig, SPARKSTREAMER_ROLA_VERSIONS

CHUNK_AUDIO_NUMERATOR = 85
CHUNK_AUDIO_DENOMINATOR = 3
AUDIO_WINDOW_RULES = ("time_trim", "none")


def audio_latents_for_chunks(num_chunks: int, *, lag_latents: int) -> int:
    if num_chunks <= 0:
        raise ValueError("num_chunks must be positive")
    count = CHUNK_AUDIO_NUMERATOR * num_chunks // CHUNK_AUDIO_DENOMINATOR - int(lag_latents)
    if count <= 0:
        raise ValueError(f"audio lag {lag_latents} leaves no audio for {num_chunks} chunks")
    return count


def audio_chunk_ids(num_audio_latents: int, *, lag_latents: int) -> torch.Tensor:
    if lag_latents < 0:
        raise ValueError("audio lag_latents must be non-negative")
    ends = torch.arange(1, num_audio_latents + 1, dtype=torch.long) + int(lag_latents)
    return (CHUNK_AUDIO_DENOMINATOR * ends + CHUNK_AUDIO_NUMERATOR - 1) // CHUNK_AUDIO_NUMERATOR - 1


def audio_window_start(first_chunk: int) -> int:
    return -(-CHUNK_AUDIO_NUMERATOR * int(first_chunk) // CHUNK_AUDIO_DENOMINATOR)


def audio_time_shift(first_chunk: int) -> float:
    return CHUNK_AUDIO_NUMERATOR * float(first_chunk) / CHUNK_AUDIO_DENOMINATOR


@dataclass(frozen=True)
class SparkARAVPlan:

    num_chunks: int
    num_latents: int
    lag_latents: int
    window_rule: str
    chunk_latents: tuple[torch.Tensor, ...]

    @classmethod
    def build(cls, num_chunks: int, *, lag_latents: int, window_rule: str = "time_trim") -> SparkARAVPlan:
        if window_rule not in AUDIO_WINDOW_RULES:
            raise ValueError(f"audio window rule must be one of {AUDIO_WINDOW_RULES}, got {window_rule!r}")
        latents = audio_latents_for_chunks(num_chunks, lag_latents=lag_latents)
        owner = audio_chunk_ids(latents, lag_latents=lag_latents)
        chunks = tuple(torch.nonzero(owner == chunk).flatten() for chunk in range(num_chunks))
        if sum(int(c.numel()) for c in chunks) != latents:
            raise ValueError("audio latents fall outside the rollout's chunks")
        for chunk in chunks:
            if chunk.numel() and not bool((chunk[1:] - chunk[:-1] == 1).all()):
                raise ValueError("a chunk's audio latents must be contiguous")
        return cls(num_chunks, latents, int(lag_latents), window_rule, chunks)

    def latents(self, chunk: int) -> torch.Tensor:
        return self.chunk_latents[chunk]

    @staticmethod
    def row_latents(latents: torch.Tensor) -> torch.Tensor:
        return torch.cat((latents, latents))

    def window(self, chunk: int, history_chunks: int) -> tuple[int, list[tuple[int, torch.Tensor | None]]]:
        first = max(0, chunk - history_chunks)
        kept: list[tuple[int, torch.Tensor | None]] = []
        for earlier in range(first, chunk):
            rows = self.row_latents(self.latents(earlier))
            if self.window_rule == "time_trim" and first >= 1 and earlier == first:
                kept.append((earlier, torch.nonzero(rows >= audio_window_start(first)).flatten()))
            else:
                kept.append((earlier, None))
        return first, kept

    def window_row_latents(self, chunk: int, history_chunks: int) -> tuple[int, torch.Tensor]:
        first, kept = self.window(chunk, history_chunks)
        parts = []
        for earlier, rows in kept:
            latents = self.row_latents(self.latents(earlier))
            parts.append(latents if rows is None else latents[rows])
        parts.append(self.row_latents(self.latents(chunk)))
        return first, torch.cat(parts)


def audio_positions(
    row_latents: torch.Tensor,
    *,
    num_text: int,
    first_chunk: int,
    width_first: float,
    width_last: float,
    channel_rows: tuple[int, ...],
) -> torch.Tensor:
    positions = torch.zeros((int(row_latents.numel()), 3), dtype=torch.float64, device=row_latents.device)
    positions[:, 0] = float(num_text) + row_latents.to(torch.float64) - audio_time_shift(first_chunk)
    start = 0
    for rows in channel_rows:
        if rows % 2:
            raise ValueError("an audio block must have as many right-channel rows as left-channel rows")
        positions[start : start + rows // 2, 2] = width_first
        positions[start + rows // 2 : start + rows, 2] = width_last
        start += rows
    if start != positions.shape[0]:
        raise ValueError("audio channel blocks do not cover the rows")
    return positions


WAN_FIXED_FX = 969.6969696969696 / (960.0 * 2.0)
WAN_FIXED_FY = 969.6969696969696 / (540.0 * 2.0)


def invert_se3(value: torch.Tensor) -> torch.Tensor:
    output = torch.zeros_like(value)
    rotation = value[..., :3, :3].transpose(-1, -2)
    output[..., :3, :3] = rotation
    output[..., :3, 3] = -torch.einsum("...ij,...j->...i", rotation, value[..., :3, 3])
    output[..., 3, 3] = 1
    return output


@dataclass(frozen=True)
class CameraCondition:
    viewmats: torch.Tensor
    intrinsics: torch.Tensor
    geometry: FullLengthGeometry


def prepare_camera(
    c2w: torch.Tensor,
    intrinsics: torch.Tensor,
    *,
    num_frames: int,
    height: int = 768,
    width: int = 1344,
    intrinsics_normalized: bool = False,
    device: torch.device | str | None = None,
) -> CameraCondition:
    geometry = full_length_geometry(num_frames)
    views = torch.as_tensor(c2w, dtype=torch.float32, device=device)
    if views.ndim == 3:
        views = views.unsqueeze(0)
    if views.ndim != 4 or views.shape[1:] != (num_frames, 4, 4) or not bool(torch.isfinite(views).all()):
        raise ValueError("camera c2w must be finite [T,4,4] or [B,T,4,4] with one pose per frame")
    bottom = views.new_tensor((0, 0, 0, 1)).expand_as(views[..., 3, :])
    rotation = views[..., :3, :3]
    identity = torch.eye(3, dtype=views.dtype, device=views.device).expand_as(rotation)
    if (
        not torch.allclose(views[..., 3, :], bottom, atol=1e-4, rtol=0)
        or not torch.allclose(rotation.transpose(-1, -2) @ rotation, identity, atol=1e-4, rtol=0)
        or not torch.allclose(torch.linalg.det(rotation), views.new_ones(views.shape[:2]), atol=1e-4, rtol=0)
    ):
        raise ValueError("camera c2w must contain proper rigid transforms with no scale or axis flip")

    K = torch.as_tensor(intrinsics, dtype=torch.float32, device=views.device)
    if K.ndim == 2:
        K = K[None, None]
    elif K.ndim == 3:
        K = K[None]
    if (
        K.ndim != 4
        or K.shape[-2:] != (3, 3)
        or K.shape[0] not in (1, views.shape[0])
        or K.shape[1] not in (1, num_frames)
        or not bool(torch.isfinite(K).all())
    ):
        raise ValueError("camera intrinsics must be finite [3,3], [T,3,3] or [B,T,3,3]")
    K = K.expand(views.shape[0], num_frames, -1, -1).clone()
    if height <= 0 or width <= 0:
        raise ValueError("source image dimensions must be positive")
    if not intrinsics_normalized:
        K[..., 0, :] /= width
        K[..., 1, :] /= height
    if (
        not bool((K[..., (0, 1), (0, 1)] > 0).all())
        or not torch.allclose(K[..., 2, :], K.new_tensor((0, 0, 1)).expand_as(K[..., 2, :]), atol=1e-5, rtol=0)
        or not bool((K[..., 0, 1].abs() <= 1e-5).all())
        or not bool((K[..., 1, 0].abs() <= 1e-5).all())
    ):
        raise ValueError("camera intrinsics must be no-skew pinhole matrices with positive focal lengths")
    relative = invert_se3(views) @ views[:, :1]
    relative[:, 0] = torch.eye(4, dtype=views.dtype, device=views.device)
    indices = torch.tensor((0, *geometry.camera_indices), dtype=torch.long, device=views.device)
    return CameraCondition(
        relative.index_select(1, indices).contiguous(), K.index_select(1, indices).contiguous(), geometry
    )


def logd4_relative_viewmats(viewmats: torch.Tensor) -> torch.Tensor:
    if viewmats.shape[-2:] != (4, 4) or not viewmats.is_floating_point():
        raise ValueError("view matrices must be floating tensors ending in [4,4]")
    compute_dtype = torch.float64 if viewmats.dtype == torch.float64 else torch.float32
    translation = viewmats[..., :3, 3].to(compute_dtype)
    radius = torch.linalg.vector_norm(translation, dim=-1, keepdim=True)
    scale = torch.where(radius > 0, torch.log1p(radius) / (4 * radius.clamp_min(torch.finfo(compute_dtype).tiny)), 0)
    output = viewmats.clone()
    output[..., :3, 3] = (translation * scale).to(viewmats.dtype)
    return output


def _suffix_transforms(viewmats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    projection = torch.zeros_like(viewmats)
    projection[..., 0, 0] = WAN_FIXED_FX
    projection[..., 1, 1] = WAN_FIXED_FY
    projection[..., 2, 2] = projection[..., 3, 3] = 1
    inverse_K = torch.zeros_like(projection)
    inverse_K[..., 0, 0] = 1 / projection[..., 0, 0]
    inverse_K[..., 1, 1] = 1 / projection[..., 1, 1]
    inverse_K[..., 2, 2] = inverse_K[..., 3, 3] = 1
    projection = torch.einsum("...ij,...jk->...ik", projection, viewmats)
    inverse = torch.einsum("...ij,...jk->...ik", invert_se3(viewmats), inverse_K)
    return projection.transpose(-1, -2), inverse, projection


def _project_suffix(features: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    suffix = features[..., 96:128]
    projected = torch.einsum("bsij,bhspj->bhspi", matrix.to(features), suffix.reshape(*suffix.shape[:-1], 8, 4))
    return torch.cat((features[..., :96], projected.flatten(-2)), -1)


def prope_matrices(
    query_viewmats: torch.Tensor,
    key_viewmats: torch.Tensor,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    query_matrix, _, output_matrix = _suffix_transforms(logd4_relative_viewmats(query_viewmats.to(dtype)))
    _, kv_matrix, _ = _suffix_transforms(logd4_relative_viewmats(key_viewmats.to(dtype)))
    return query_matrix, kv_matrix, output_matrix


def apply_prope_matrices(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    matrices: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]:
    query_matrix, kv_matrix, output_matrix = matrices

    def output_basis(output: torch.Tensor) -> torch.Tensor:
        return _project_suffix(output, output_matrix)

    return (
        _project_suffix(q, query_matrix),
        _project_suffix(k, kv_matrix),
        _project_suffix(v, kv_matrix),
        output_basis,
    )


def prope_qkv_separate(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    query_viewmats: torch.Tensor,
    query_K: torch.Tensor,
    key_viewmats: torch.Tensor,
    key_K: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]:
    if (
        q.ndim != 4
        or k.ndim != 4
        or k.shape != v.shape
        or q.shape[:2] != k.shape[:2]
        or q.shape[-1] != 128
        or k.shape[-1] != 128
    ):
        raise ValueError("H3 PRoPE requires BHSD queries and matching BHSD keys/values, D=128")
    for features, views, K in ((q, query_viewmats, query_K), (k, key_viewmats, key_K)):
        if views.shape != (features.shape[0], features.shape[2], 4, 4) or K.shape != (
            features.shape[0],
            features.shape[2],
            3,
            3,
        ):
            raise ValueError("H3 PRoPE cameras must have one matrix per attention row")
        if views.device != features.device or K.device != features.device:
            raise ValueError("H3 PRoPE cameras and features must be on the same device")
    return apply_prope_matrices(q, k, v, prope_matrices(query_viewmats, key_viewmats, q.dtype))


def prope_rank_qk_separate(
    q: torch.Tensor,
    k: torch.Tensor,
    *,
    query_viewmats: torch.Tensor,
    query_K: torch.Tensor,
    key_viewmats: torch.Tensor,
    key_K: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if q.ndim != 4 or k.ndim != 4 or q.shape[-1] != k.shape[-1] or q.shape[-1] < 128:
        raise ValueError("Rank PRoPE requires BHSD Q/K tensors with matching rank >= 128")
    for features, views, K in ((q, query_viewmats, query_K), (k, key_viewmats, key_K)):
        if views.shape != (features.shape[0], features.shape[2], 4, 4) or K.shape != (
            features.shape[0],
            features.shape[2],
            3,
            3,
        ):
            raise ValueError("Rank PRoPE cameras must have one matrix per attention row")
        if views.device != features.device or K.device != features.device:
            raise ValueError("Rank PRoPE cameras and features must be on the same device")

    query_matrix, _, _ = _suffix_transforms(logd4_relative_viewmats(query_viewmats.to(q.dtype)))
    _, key_matrix, _ = _suffix_transforms(logd4_relative_viewmats(key_viewmats.to(k.dtype)))

    def project(features: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
        prefix, suffix = features[..., :-32], features[..., -32:]
        projected = torch.einsum(
            "bsij,bhspj->bhspi",
            matrix.to(features),
            suffix.reshape(*suffix.shape[:-1], 8, 4),
        )
        return torch.cat((prefix, projected.flatten(-2)), -1)

    return project(q, query_matrix), project(k, key_matrix)


@dataclass(frozen=True)
class FullLengthGeometry:
    source_frames: int
    decoded_frames: int
    decode_latents: int
    rollout_latents: int
    camera_indices: tuple[int, ...]
    tail_camera_rows: int


def full_length_geometry(source_frames: int) -> FullLengthGeometry:
    if isinstance(source_frames, bool) or not isinstance(source_frames, int) or source_frames < 22:
        raise ValueError("SparkStreamer requires at least 22 consecutive frames")
    periods = (source_frames - 5 + 16) // 17
    decode_latents = 5 * periods + 2
    rollout_latents = (decode_latents + 4) // 5 * 5
    indices, source_index, tail = [0], 0, 0
    for index in range(rollout_latents - 1):
        source_index += (1, 4, 4, 4, 4)[index % 5]
        if source_index < source_frames:
            indices.append(source_index)
        else:
            indices.append(indices[-1])
            tail += 1
    return FullLengthGeometry(source_frames, 17 * periods + 5, decode_latents, rollout_latents, tuple(indices), tail)


def native_video_position_grid(
    num_latent_frames: int,
    latent_height: int,
    latent_width: int,
    *,
    patch_size: tuple[int, int, int] = (1, 2, 2),
    origin: float = 0.0,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    pt, ph, pw = patch_size
    if pt != 1 or ph <= 0 or pw <= 0 or latent_height <= 0 or latent_width <= 0:
        raise ValueError("H3 requires temporal patch size one and positive spatial dimensions")
    if latent_height % ph or latent_width % pw or num_latent_frames < 0:
        raise ValueError("H3 latent grid must be divisible by its patch size")
    area = math.sqrt(latent_height * latent_width)

    def axis(size: int, patch: int) -> torch.Tensor:
        ratio = size / area
        return (
            torch.arange(size // patch, device=device, dtype=torch.float64) / (size // patch) * ratio
            + (1.0 - ratio) / 2.0
        ) * 32.0

    h, w = torch.meshgrid(axis(latent_height, ph), axis(latent_width, pw), indexing="ij")
    spatial = torch.stack((h.flatten(), w.flatten()), -1)
    times = torch.empty(num_latent_frames, dtype=torch.float64, device=device)
    if num_latent_frames:
        times[0] = origin
        cadence = torch.tensor((1, 4, 4, 4, 4), dtype=torch.float64, device=device)
        offsets = cadence[torch.arange(num_latent_frames - 1, device=device) % 5] * (5.0 / 3.0)
        times[1:] = origin + offsets.cumsum(0)
    return torch.cat(
        (times[:, None, None].expand(-1, spatial.shape[0], 1), spatial[None].expand(num_latent_frames, -1, -1)), -1
    ).reshape(-1, 3)


@dataclass(frozen=True)
class SparkARPackedLayout:
    position_ids: torch.Tensor
    token_tags: torch.Tensor
    video_indices: torch.Tensor
    audio_indices: torch.Tensor
    text_indices: torch.Tensor
    condition_indices: torch.Tensor
    condition_video_indices: torch.Tensor
    noisy_video_indices: torch.Tensor
    rows_per_video_frame: int
    latent_height: int
    latent_width: int
    patch_size: tuple[int, int, int] = (1, 2, 2)

    @property
    def sequence_length(self) -> int:
        return self.position_ids.shape[0]

    @property
    def num_condition_video_rows(self) -> int:
        return self.condition_video_indices.numel()

    @property
    def noisy_video_output_slice(self) -> slice:
        return slice(self.num_condition_video_rows, self.video_indices.numel())

    @property
    def target_video_output_slice(self) -> slice:
        return self.noisy_video_output_slice

    def transformer_kwargs(self) -> dict[str, torch.Tensor]:
        return {
            name: getattr(self, name)
            for name in ("position_ids", "token_tags", "video_indices", "audio_indices", "text_indices")
        }


def build_layout(
    text_token_tags: torch.Tensor,
    num_video_latents: int = 5,
    latent_height: int = 48,
    latent_width: int = 84,
    num_audio_latents: int = 263,
    *,
    device: torch.device | str | None = None,
) -> SparkARPackedLayout:
    tags = torch.as_tensor(text_token_tags, device=device)
    if tags.ndim != 1 or tags.numel() == 0 or not bool(((tags == 0) | (tags == 1)).all()):
        raise ValueError("Qwen text_token_tags must be a nonempty vector containing zero or one")
    if tags.dtype.is_floating_point or tags.dtype == torch.bool:
        raise ValueError("Qwen text_token_tags must have integer dtype")
    tags = tags.long()
    if num_video_latents <= 0 or num_audio_latents < 0:
        raise ValueError("H3 video length must be positive and audio length nonnegative")
    video_grid = native_video_position_grid(
        num_video_latents, latent_height, latent_width, origin=float(tags.numel()), device=tags.device
    )
    rows = latent_height // 2 * (latent_width // 2)
    num_text, num_audio = tags.numel(), num_audio_latents * 2
    audio_start, video_start = num_text + rows, num_text + rows + num_audio
    total = video_start + num_video_latents * rows

    def indices(start: int, stop: int) -> torch.Tensor:
        return torch.arange(start, stop, dtype=torch.long, device=tags.device)

    positions = torch.zeros((total, 3), dtype=torch.float64, device=tags.device)
    positions[:num_text, 0] = indices(0, num_text)
    positions[num_text:audio_start] = video_grid[:rows]
    if num_audio_latents:
        positions[audio_start:video_start, 0] = (
            torch.arange(num_audio_latents, dtype=torch.float64, device=tags.device) + num_text
        ).repeat(2)
        width_grid = video_grid[:rows, 2]
        positions[audio_start : audio_start + num_audio_latents, 2] = width_grid[0]
        positions[audio_start + num_audio_latents : video_start, 2] = width_grid[-1]
    positions[video_start:] = video_grid
    anchor = indices(num_text, audio_start)
    current = indices(video_start, total)
    return SparkARPackedLayout(
        position_ids=positions,
        token_tags=torch.cat(
            (tags, tags.new_zeros(rows), tags.new_full((num_audio,), 2), tags.new_zeros(num_video_latents * rows))
        ),
        video_indices=torch.cat((anchor, current)),
        audio_indices=indices(audio_start, video_start),
        text_indices=indices(0, num_text),
        condition_indices=indices(0, audio_start),
        condition_video_indices=anchor,
        noisy_video_indices=current,
        rows_per_video_frame=rows,
        latent_height=latent_height,
        latent_width=latent_width,
    )


def build_row_timesteps(
    layout: SparkARPackedLayout,
    video_timestep: float | torch.Tensor,
    audio_timestep: float | torch.Tensor,
    *,
    text_timestep: float = 1.0,
    condition_video_timestep: float = 0.999,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = layout.position_ids.device

    def scalar(value: float | torch.Tensor) -> torch.Tensor:
        result = torch.as_tensor(value, device=device, dtype=torch.float32)
        if (
            result.numel() != 1
            or not bool(torch.isfinite(result).all())
            or not bool(((result >= 0) & (result <= 1)).all())
        ):
            raise ValueError("H3 timesteps must be finite scalars in [0,1]")
        return result.reshape(())

    times = torch.empty(layout.sequence_length, dtype=torch.float32, device=device)
    times[layout.text_indices] = scalar(text_timestep)
    times[layout.condition_video_indices] = scalar(condition_video_timestep)
    times[layout.audio_indices] = scalar(audio_timestep)
    times[layout.noisy_video_indices] = scalar(video_timestep)
    return torch.unique(times, sorted=True, return_inverse=True)


def patchify_video(latents: torch.Tensor, patch_size: tuple[int, int, int] = (1, 2, 2)) -> torch.Tensor:
    if latents.ndim != 5:
        raise ValueError("video latents must have shape [B,C,T,H,W]")
    batch, channels, frames, height, width = latents.shape
    pt, ph, pw = patch_size
    if min(pt, ph, pw) <= 0 or frames % pt or height % ph or width % pw:
        raise ValueError("video latent shape must be divisible by patch size")
    return (
        latents.reshape(batch, channels, frames // pt, pt, height // ph, ph, width // pw, pw)
        .permute(0, 2, 4, 6, 1, 3, 5, 7)
        .reshape(batch, -1, channels * pt * ph * pw)
    )


def unpatchify_video(
    rows: torch.Tensor,
    frames: int,
    height: int,
    width: int,
    patch_size: tuple[int, int, int] = (1, 2, 2),
) -> torch.Tensor:
    pt, ph, pw = patch_size
    if rows.ndim != 3 or min(pt, ph, pw) <= 0 or frames % pt or height % ph or width % pw:
        raise ValueError("invalid H3 patch rows or latent dimensions")
    if rows.shape[1] != frames // pt * (height // ph) * (width // pw) or rows.shape[2] % (pt * ph * pw):
        raise ValueError("H3 patch rows do not match the requested latent grid")
    channels = rows.shape[2] // (pt * ph * pw)
    return (
        rows.reshape(rows.shape[0], frames // pt, height // ph, width // pw, channels, pt, ph, pw)
        .permute(0, 4, 1, 5, 2, 6, 3, 7)
        .reshape(rows.shape[0], channels, frames, height, width)
    )


class _AdalnProjectionCache:

    def __init__(self, proj: nn.Module, device: torch.device, *, resident: bool = False) -> None:
        self.proj = proj
        self.device = device
        self.resident = resident
        self.entries: dict[str, tuple[Any, ...]] = {}
        self.hits = 0
        self.misses = 0
        self.bytes = 0
        self._original_forward = proj.forward
        self._host_weight: torch.Tensor | None = None

    @staticmethod
    def _digest(t_emb: torch.Tensor) -> str:
        source = t_emb.detach()
        if source.device.type != "cpu":
            source = source.cpu()
        return hashlib.blake2b(source.contiguous().numpy().tobytes(), digest_size=16).hexdigest()

    def prepare_resident_parts(self) -> None:
        if self.resident:
            return
        proj = self.proj
        linear = proj.linear
        weight = linear.weight
        if self._host_weight is None:
            host = weight.detach().to("cpu", copy=True)
            self._host_weight = host.pin_memory() if not host.is_pinned() else host
        proj._offload_weights = False
        proj._weight_stager = None
        bias = getattr(linear, "bias", None)
        if isinstance(bias, torch.Tensor) and bias.device.type == "cpu":
            bias.data = bias.detach().to(self.device, copy=True)

    def _project(self, t_emb: torch.Tensor) -> tuple[Any, ...]:
        if self.resident:
            return self._original_forward(t_emb)
        proj = self.proj
        linear = proj.linear
        assert self._host_weight is not None
        device_weight = self._host_weight.to(self.device, non_blocking=False)
        weight = linear.weight
        try:
            weight.data = device_weight
            bias = getattr(linear, "bias", None)
            if isinstance(bias, torch.Tensor) and bias.device.type == "cpu":
                bias.data = bias.detach().to(device_weight.device, copy=True)
            if weight.device.type != device_weight.device.type:
                raise RuntimeError(f"AdaLN weight swap did not take effect ({weight.device})")
            return self._original_forward(t_emb)
        finally:
            weight.data = self._host_weight
            del device_weight
    def prime(self, pairs: list[tuple[str, torch.Tensor]]) -> None:
        missing = [(key, t) for key, t in pairs if key not in self.entries]
        if not missing:
            return
        if self.resident:
            for key, t_emb in missing:
                self.entries[key] = self._original_forward(t_emb)
                self.bytes += sum(v.numel() * v.element_size() for v in self.entries[key])
                self.misses += 1
            return
        linear = self.proj.linear
        assert self._host_weight is not None
        device_weight = self._host_weight.to(self.device, non_blocking=False)
        weight = linear.weight
        try:
            weight.data = device_weight
            bias = getattr(linear, "bias", None)
            if isinstance(bias, torch.Tensor) and bias.device.type == "cpu":
                bias.data = bias.detach().to(device_weight.device, copy=True)
            for key, t_emb in missing:
                value = self._original_forward(t_emb)
                self.entries[key] = value
                self.bytes += sum(v.numel() * v.element_size() for v in value)
                self.misses += 1
        finally:
            weight.data = self._host_weight
            del device_weight

    def forward(self, t_emb: torch.Tensor) -> tuple[Any, ...]:
        key = self._digest(t_emb)
        cached = self.entries.get(key)
        if cached is not None:
            self.hits += 1
            return cached
        self.misses += 1
        value = self._project(t_emb)
        self.bytes += sum(v.numel() * v.element_size() for v in value)
        self.entries[key] = value
        return value

    def report(self) -> str:
        return (
            f"entries={len(self.entries)} hits={self.hits} misses={self.misses} "
            f"cached={self.bytes / 2**20:.1f} MiB"
        )


def _is_resident(weight: torch.Tensor) -> bool:
    return weight.device.type != "cpu"


def _has_forward_hooks(module: nn.Module) -> bool:
    from torch.nn.modules import module as module_hooks

    return bool(
        module_hooks._global_forward_pre_hooks
        or module_hooks._global_forward_hooks
        or any(child._forward_pre_hooks or child._forward_hooks for child in module.modules())
    )


def _patch(proj: nn.Module, device: torch.device, caches: list[_AdalnProjectionCache], *, resident: bool) -> None:
    cache = _AdalnProjectionCache(proj, device, resident=resident)
    cache.prepare_resident_parts()
    proj.forward = cache.forward
    caches.append(cache)


def install_adaln_precompute(transformer: nn.Module, *, device: torch.device | None = None) -> dict[str, Any]:
    from vllm_omni.platforms import current_omni_platform

    device = device or current_omni_platform.get_torch_device(torch.accelerator.current_device_index())
    caches: list[_AdalnProjectionCache] = []
    skipped = 0

    def add(proj: nn.Module) -> None:
        nonlocal skipped
        linear = getattr(proj, "linear", None)
        weight = getattr(linear, "weight", None)
        if linear is None or not isinstance(weight, torch.Tensor):
            skipped += 1
            return
        if _has_forward_hooks(linear):
            skipped += 1
            return
        _patch(proj, device, caches, resident=_is_resident(weight))

    for block in transformer.blocks:
        proj = getattr(block, "adaln_proj", None)
        if proj is not None:
            add(proj)

    final = getattr(transformer, "final_layer", None)
    final_proj = getattr(final, "adaln_proj", None) if final is not None else None
    if final_proj is not None:
        add(final_proj)

    if not caches:
        raise ValueError("AdaLN precompute found no projections to patch")
    transformer._adaln_precompute_caches = caches
    return {"patched": len(caches), "skipped": skipped}


def prime(transformer: nn.Module, t_embs: list[torch.Tensor]) -> dict[str, int]:
    caches = getattr(transformer, "_adaln_precompute_caches", None) or []
    if not caches or not t_embs:
        return {"primed": 0, "plans": len(t_embs)}
    pairs = [(_AdalnProjectionCache._digest(t), t) for t in t_embs]
    primed = 0
    for cache in caches:
        if any(key not in cache.entries for key, _ in pairs):
            cache.prime(pairs)
            primed += 1
    return {"primed": primed, "plans": len(t_embs)}


def report_adaln_precompute(transformer: nn.Module) -> str:
    caches = getattr(transformer, "_adaln_precompute_caches", None) or []
    hits = sum(c.hits for c in caches)
    misses = sum(c.misses for c in caches)
    cached = sum(c.bytes for c in caches)
    return (
        f"[adaln-precompute] projections={len(caches)} hits={hits} misses={misses} "
        f"cached={cached / 2**20:.1f} MiB"
    )


def is_writing() -> bool:
    from .pipeline import is_writing as _is_writing

    return _is_writing()

_SPARKAR_ATTENTION: ContextVar[SparkARAttentionContext | None] = ContextVar("sparkstreamer_h3_attention", default=None)

logger = init_logger(__name__)


class SparkARAttention(MiniMaxH3Attention):

    def __init__(
        self,
        native: MiniMaxH3Attention,
        layer: int,
        rola_config: SparkARServingRoLaConfig | None = None,
        *,
        writer_rola: bool = False,
    ) -> None:
        nn.Module.__init__(self)
        self.qkv_proj = native.qkv_proj
        self.out_proj = native.out_proj
        self.q_norm = native.q_norm
        self.k_norm = native.k_norm
        self.rope = native.rope
        self.attention = native.attention
        self.to_gate_compress = None
        self.vdn = None
        self.total_num_heads = native.total_num_heads
        self.num_heads = native.num_heads
        self.num_kv_heads = native.num_kv_heads
        self.head_dim = native.head_dim
        self.rot_dim = native.rot_dim
        self._prefix = native._prefix
        self.layer = layer
        self.rola = (
            SparkARServingRoLa(
                self.head_dim,
                self.total_num_heads,
                rola_config,
                device=native.q_norm.weight.device,
                dtype=native.q_norm.weight.dtype,
            )
            if rola_config is not None and rola_config.enabled
            else None
        )
        self.rola_context = (
            SparkARServingRoLa(
                self.head_dim,
                self.total_num_heads,
                rola_config,
                device=native.q_norm.weight.device,
                dtype=native.q_norm.weight.dtype,
            )
            if writer_rola and self.rola is not None
            else None
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        rope_table: torch.Tensor | None,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        packed_total: int | None = None,
        num_requests: int = 1,
        sp_seq_lens: list[int] | None = None,
        video_layout: Any = None,
        vsa_prefix_segments: tuple[int, ...] = (),
        vdn_window: Any = None,
        **_extra: Any,
    ) -> torch.Tensor:
        del rope_table, cu_seqlens, max_seqlen, sp_seq_lens, video_layout, vsa_prefix_segments
        if num_requests != 1 or vdn_window is not None:
            raise ValueError("SparkStreamer attention supports one rollout and dense attention")
        run = fastpath.RUN.get()
        if run is not None:
            return fastpath.attention_fast(self, x, run)
        control = _SPARKAR_ATTENTION.get()
        if control is None:
            raise RuntimeError("SparkStreamer native attention requires a SparkARAttentionContext")
        qkv, _ = self.qkv_proj(x)
        q_size = self.num_heads * self.head_dim
        kv_size = self.num_kv_heads * self.head_dim
        query, key, value = qkv.split((q_size, kv_size, kv_size), dim=-1)
        query = self.q_norm(query.reshape(1, x.shape[0], self.num_heads, self.head_dim))
        key = self.k_norm(key.reshape(1, x.shape[0], self.num_kv_heads, self.head_dim))
        value = value.reshape(1, x.shape[0], self.num_kv_heads, self.head_dim)

        av_fast = fastpath.AV_RUN.get()
        if av_fast is not None:
            ulysses = av_fast.world > 1
            group = av_fast.group if ulysses else None
        else:
            strategy = self.attention._get_active_parallel_strategy()
            ulysses = bool(strategy.enabled)
            group = None
            if ulysses:
                if strategy.name != "ulysses":
                    raise NotImplementedError("SparkStreamer raw KV attention supports pure Ulysses sequence parallelism")
                group = get_sp_group().ulysses_group
        if ulysses:
            exchanged = all_to_all_5D(torch.stack((query, key, value), dim=2), scatter_idx=3, gather_idx=1, group=group)
            query, key, value = exchanged.unbind(2)
        condition_rows = int(control.layout.condition_indices.numel())
        capture = fastpath.CAPTURE_TARGET.get()
        if capture is not None:
            prefix = condition_rows + (0 if control.av_plan is not None else int(control.layout.audio_indices.numel()))
            capture.prefix_kv[(fastpath.role(capture), self.layer)] = (
                key[:, :prefix].clone(), value[:, :prefix].clone()
            )
        global_rows = query.shape[1]
        if packed_total is not None and global_rows != packed_total:
            raise RuntimeError("SparkStreamer Ulysses exchange did not restore the full packed sequence")
        valid_rows = int(control.layout.sequence_length) - (condition_rows if av_fast is not None else 0)
        if global_rows < valid_rows:
            raise ValueError("SparkStreamer packed sequence is shorter than its attention layout")
        if self.rola is not None:
            head_offset = int(getattr(self.qkv_proj, "tp_rank", 0) or 0) * self.num_heads
            if ulysses:
                local_heads = query.shape[2]
                head_offset += int(get_sp_group().ulysses_rank) * local_heads
            rola = self.rola_context if self.rola_context is not None and is_writing() else self.rola
            control = replace(control, rola=rola, rola_head_offset=head_offset)
        if av_fast is not None:
            condition_key, condition_value = av_fast.prefix_kv[(fastpath.role(av_fast), self.layer)]
            output = av_current_attention(
                query[:, :valid_rows], key[:, :valid_rows], value[:, :valid_rows], control=control, layer=self.layer,
                condition_key=condition_key, condition_value=condition_value,
            )
        else:
            output = sparkar_rollout_attention(
                query[:, :valid_rows], key[:, :valid_rows], value[:, :valid_rows], control=control, layer=self.layer
            )
        if global_rows > valid_rows:
            output = torch.cat((output, torch.zeros_like(query[:, valid_rows:])), dim=1)
        if ulysses:
            output = SeqAllToAll4D.apply(group, output, 1, 2, False)
        output, _ = self.out_proj(output.reshape(x.shape[0], q_size))
        return output


class SparkARTransformer(MiniMaxH3DiTModel):

    _cache_dit_adapter_config = None

    def __init__(self, od_config: Any, quant_config: Any = None, *, diffusers_weights: bool | None = None) -> None:
        if quant_config is not None and getattr(quant_config, "get_name", lambda: None)() not in (
            "sparkstreamer_qat",
            "sparkstreamer_qat_noop",
            "qat_noop",
            "qat",
        ):
            raise NotImplementedError(
                f"SparkStreamer supports only QAT quantization, got {type(quant_config).__name__}"
            )
        from .config import _as_bool

        model_config = getattr(od_config, "model_config", None) or {}
        self._model_config = dict(model_config)
        allow_tp = _as_bool(model_config.get("sparkstreamer_allow_tp"), default=False)
        if get_tensor_model_parallel_world_size() != 1:
            if not allow_tp:
                raise NotImplementedError(
                    "SparkStreamer supports tensor_parallel_size=1; set "
                    "model_config.sparkstreamer_allow_tp=True to enable the experimental "
                    f"tp={get_tensor_model_parallel_world_size()} path"
                )
            logger.warning(
                "SparkStreamer running with tensor_parallel_size=%d (experimental, sparkstreamer_allow_tp=True)",
                get_tensor_model_parallel_world_size(),
            )
        parallel = od_config.parallel_config
        for field in ("ring_degree", "allgather_degree", "cfg_parallel_size", "pipeline_parallel_size"):
            if int(getattr(parallel, field, 1) or 1) != 1:
                raise NotImplementedError(f"SparkStreamer does not support {field}>1")
        if getattr(parallel, "ulysses_mode", "strict") != "strict":
            raise NotImplementedError("SparkStreamer requires strict Ulysses sequence parallelism")
        if bool(getattr(parallel, "ulysses_a2a_permute", False)):
            raise NotImplementedError("SparkStreamer does not support ulysses_a2a_permute")
        if bool(getattr(parallel, "use_hsdp", False)):
            raise NotImplementedError("SparkStreamer does not support HSDP")
        super().__init__(od_config, quant_config, diffusers_weights=diffusers_weights)
        self.rola_config = SparkARServingRoLaConfig(
            enabled=_as_bool(model_config.get("sparkstreamer_rola_enabled"), default=False),
            topk_ratio=float(model_config.get("sparkstreamer_rola_topk_ratio", 0.1)),
            rank=int(model_config.get("sparkstreamer_rola_rank", 128)),
            block_size=int(model_config.get("sparkstreamer_rola_block_size", 64)),
            provider=str(model_config.get("sparkstreamer_rola_provider", "auto")),
            force_current_block=_as_bool(model_config.get("sparkstreamer_rola_force_current_block"), default=True),
            fallback=str(model_config.get("sparkstreamer_rola_fallback", "dense")),
            dense_chunks=int(model_config.get("sparkstreamer_rola_dense_chunks", 1)),
        )
        self.rola_checkpoint_path = model_config.get("sparkstreamer_rola_checkpoint_path")
        if self.arch.attention_head_dim != 128 or self.arch.rope_inv_freq_len != 16:
            raise ValueError("SparkStreamer requires 128-channel heads and 96-channel native MM-RoPE")
        if tuple(self.arch.patch_size) != (1, 2, 2):
            raise ValueError("SparkStreamer requires the released (1,2,2) video patch geometry")
        writer_rola = _as_bool(model_config.get("sparkstreamer_sgf_plus_split_rola"), default=False)
        for layer, block in enumerate(self.blocks):
            block.attn = SparkARAttention(block.attn, layer, self.rola_config, writer_rola=writer_rola)
        qkv = self.blocks[0].attn.qkv_proj
        self._activation_dtype = getattr(qkv, "orig_dtype", None) or qkv.weight.dtype

    def install_block_offload(self, count: int) -> int:
        if count <= 0:
            return 0

        device = next(self.blocks[0].attn.qkv_proj.parameters()).device
        if device.type != "cuda":
            raise ValueError("SparkStreamer block offload requires CUDA-resident weights")
        if count > len(self.blocks):
            raise ValueError(f"cannot offload {count} of {len(self.blocks)} blocks")

        blocks = list(self.blocks)[-count:]
        staged_parts = [
            [module for name, module in block.named_children() if name != "adaln_proj"]
            for block in blocks
        ]
        staged_ids = {id(block) for block in blocks} | {
            id(part) for parts in staged_parts for part in parts
        }
        self._staged_module_names = tuple(
            name for name, module in self.named_modules() if id(module) in staged_ids
        )
        mode = str(self._model_config.get("sparkstreamer_offload_mode", "sync")).strip().lower()
        if mode == "streaming":
            from .cache import StreamingBlockStager

            stager = StreamingBlockStager(blocks, device, parts=staged_parts)
            stager.install()
            self._block_stager = stager
            return len(blocks)

        from vllm_omni.diffusion.offloader.module_residency import (
            BoundedAllocatorCache,
            PinnedModuleStager,
        )

        min_free = float(self._model_config.get("sparkstreamer_offload_min_free", 0.10))
        if mode == "profile":
            from .cache import ProfiledStager

            wrappers = []
            for index, block in enumerate(blocks):
                retention = BoundedAllocatorCache(device, min_free_fraction=min_free) if min_free > 0 else None
                wrapper = ProfiledStager(staged_parts[index], device, cache_retention=retention)
                block.register_forward_pre_hook(lambda m, a, _w=wrapper: _w.pre_forward(m))
                block.register_forward_hook(lambda m, a, o, _w=wrapper: _w.post_forward(m))
                wrappers.append(wrapper)
            self._block_profilers = wrappers
            return len(blocks)

        def hooks(stager: PinnedModuleStager):
            def pre_forward(module: nn.Module, args: tuple) -> None:
                stager.load()
                return None

            def post_forward(module: nn.Module, args: tuple, output: Any) -> None:
                stager.offload()
                return None

            return pre_forward, post_forward

        for index, block in enumerate(blocks):
            retention = BoundedAllocatorCache(device, min_free_fraction=min_free) if min_free > 0 else None
            stager = PinnedModuleStager(staged_parts[index], device, cache_retention=retention)
            pre_forward, post_forward = hooks(stager)
            block.register_forward_pre_hook(pre_forward)
            block.register_forward_hook(post_forward)
        return len(blocks)

    def optional_rola_parameter_names(self) -> set[str]:
        return {
            name
            for name, _ in self.named_parameters()
            if ".attn.rola." in name or ".attn.rola_context." in name
        }

    def load_rola_weights(
        self, state: Mapping[str, torch.Tensor] | None = None, contract: Mapping[str, Any] | None = None
    ) -> set[str]:
        if state is not None:
            if self.rola_checkpoint_path:
                raise ValueError(
                    "the Stage1-R checkpoint carries its RoLa; do not also set sparkstreamer_rola_checkpoint_path"
                )
            if not self.rola_config.enabled:
                raise ValueError("this checkpoint was trained with RoLa; set sparkstreamer_rola_enabled=true")
            self.check_rola_contract(contract)
        elif not self.rola_checkpoint_path:
            return set()
        else:
            if not self.rola_config.enabled:
                raise ValueError("sparkstreamer_rola_checkpoint_path requires sparkstreamer_rola_enabled=true")
            path = Path(self.rola_checkpoint_path)
            if not path.is_file():
                raise FileNotFoundError(f"SparkStreamer RoLa checkpoint does not exist: {path}")
            if path.suffix == ".safetensors":
                from safetensors import safe_open
                from safetensors.torch import load_file

                with safe_open(str(path), "pt") as handle:
                    metadata = handle.metadata() or {}
                if "rola_config" in metadata:
                    self.check_rola_contract(
                        {"version": metadata.get("rola_version"), "config": json.loads(metadata["rola_config"])}
                    )
                state = load_file(str(path), device="cpu")
            else:
                state = torch.load(str(path), map_location="cpu", weights_only=True)
            if not isinstance(state, dict):
                raise ValueError("SparkStreamer RoLa checkpoint must contain a tensor mapping")
        parameters = dict(self.named_parameters())
        loaded: set[str] = set()
        with torch.no_grad():
            for name, value in state.items():
                native = name.removeprefix("transformer.")
                parameter = parameters.get(native)
                if parameter is None or (".attn.rola." not in native and ".attn.rola_context." not in native):
                    raise ValueError(f"unexpected SparkStreamer RoLa sidecar parameter: {name}")
                if tuple(parameter.shape) != tuple(value.shape):
                    raise ValueError(
                        f"SparkStreamer RoLa sidecar shape differs for {native}: "
                        f"expected {tuple(parameter.shape)}, got {tuple(value.shape)}"
                    )
                parameter.copy_(value.to(device=parameter.device, dtype=parameter.dtype))
                loaded.add(native)
        expected = self.optional_rola_parameter_names()
        if loaded != expected:
            missing = sorted(expected - loaded)
            extra = sorted(loaded - expected)
            raise ValueError(f"SparkStreamer RoLa sidecar is incomplete: missing={missing[:4]}, extra={extra[:4]}")
        return loaded

    def check_rola_contract(self, contract: Mapping[str, Any] | None) -> None:
        if not isinstance(contract, Mapping) or not isinstance(contract.get("config"), Mapping):
            raise ValueError("trained SparkStreamer RoLa must state its version and config")
        if contract.get("version") not in SPARKSTREAMER_ROLA_VERSIONS:
            raise ValueError(f"unsupported SparkStreamer RoLa version {contract.get('version')!r}")
        trained = contract["config"]
        runtime = self.rola_config
        for key in ("topk_ratio", "rank", "block_size", "force_current_block"):
            if key not in trained or trained[key] != getattr(runtime, key):
                raise ValueError(
                    f"SparkStreamer RoLa {key}={getattr(runtime, key)!r} differs from the trained {trained.get(key)!r}"
                )
        from .rola import _LOWRANK_ENABLED

        if not _LOWRANK_ENABLED:
            raise ValueError(
                "trained SparkStreamer RoLa needs its low-rank branch; "
                "set model_config.sparkstreamer_rola_lowrank=True"
            )
        if trained.get("dense_chunks", 1) != runtime.dense_chunks:
            raise ValueError(
                f"SparkStreamer RoLa dense_chunks={runtime.dense_chunks!r} differs from "
                f"the trained {trained.get('dense_chunks', 1)!r}"
            )

    def predict_video(
        self,
        prompt: torch.Tensor,
        anchor_rows: torch.Tensor,
        current_latents: torch.Tensor,
        audio_rows: torch.Tensor,
        layout: SparkARPackedLayout,
        video_t: float | torch.Tensor,
        audio_t: float | torch.Tensor,
        context: SparkARAttentionContext,
        *,
        keyframe_timestep: float = 0.999,
        return_audio: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if current_latents.ndim != 5 or current_latents.shape[:3] != (1, self.arch.latents_dim, 5):
            raise ValueError("SparkStreamer prediction requires [1,24,5,H,W] current latents")
        if current_latents.shape[-2:] != (layout.latent_height, layout.latent_width):
            raise ValueError("SparkStreamer current latent resolution differs from its packed layout")
        if context.layout is not layout:
            raise ValueError("SparkStreamer prediction and attention must share one packed layout")
        device = current_latents.device
        video_rows = torch.cat((anchor_rows, patchify_video(current_latents, layout.patch_size)), dim=1)
        width = self.arch.latents_dim * 4
        if video_rows.shape != (1, int(layout.video_indices.numel()), width):
            raise ValueError("SparkStreamer anchor/video rows differ from the packed layout")
        if audio_rows.shape != (1, int(layout.audio_indices.numel()), self.arch.audio_latents_dim):
            raise ValueError("SparkStreamer audio rows differ from the packed layout")
        if prompt.ndim == 3 and prompt.shape[0] == 1:
            prompt = prompt[0]
        if prompt.shape != (int(layout.text_indices.numel()), self.arch.text_dim):
            raise ValueError("SparkStreamer text embeddings differ from the packed layout")
        total = int(layout.sequence_length)
        ulysses_size = int(getattr(self.parallel_config, "ulysses_degree", 1) or 1)
        packed_rows = ((total + ulysses_size - 1) // ulysses_size) * ulysses_size
        x = current_latents.new_zeros((1, packed_rows, width))
        x.index_copy_(1, layout.video_indices.to(device), video_rows.to(device))
        audio = audio_rows.new_zeros((1, packed_rows, self.arch.audio_latents_dim))
        audio.index_copy_(1, layout.audio_indices.to(device), audio_rows)
        timesteps, inverse = build_row_timesteps(
            layout, video_t, audio_t, text_timestep=1.0, condition_video_timestep=keyframe_timestep
        )
        if packed_rows > total:
            row_times = torch.cat((timesteps[inverse], timesteps.new_ones(packed_rows - total)))
            timesteps, inverse = torch.unique(row_times, sorted=True, return_inverse=True)
        token_tags = torch.full((packed_rows,), -1, dtype=torch.long, device=device)
        token_tags[:total] = layout.token_tags.to(device)
        position_ids = torch.zeros((1, packed_rows, 3), dtype=layout.position_ids.dtype, device=device)
        position_ids[0, :total] = layout.position_ids.to(device)
        cu_seqlens = torch.tensor(
            [0, total] if total == packed_rows else [0, total, packed_rows], dtype=torch.int32, device=device
        )
        text_rows = int(layout.text_indices.numel())
        psp = {"cu_seqlens_q": cu_seqlens, "max_seqlen_q": total, "num_requests": 1}
        refiner_psp = {
            "cu_seqlens_q": torch.tensor([0, text_rows], dtype=torch.int32, device=device),
            "max_seqlen_q": text_rows,
        }
        output, audio_output = self(
            sparkar_context=context,
            x=x,
            audio_x=audio,
            prompt_embeds=prompt,
            img_position_ids=position_ids,
            unique_timesteps=timesteps,
            inverse_indices=inverse,
            token_tags=token_tags,
            img_pos_info={"position_ids": layout.video_indices},
            audio_pos_info={"position_ids": layout.audio_indices},
            text_pos_info={"position_ids": layout.text_indices},
            img_pos_for_infer_output_info={"position_ids": layout.noisy_video_indices},
            update_mask=torch.ones(int(layout.noisy_video_indices.numel()), device=device),
            packed_seq_params=psp,
            refiner_packed_seq_params=refiner_psp,
        )
        video = unpatchify_video(output.unsqueeze(0), 5, layout.latent_height, layout.latent_width, layout.patch_size)
        if not return_audio:
            return video
        rows = int(audio_rows.shape[1])
        if rows % 2 or audio_output.shape != (rows, self.arch.audio_latents_dim):
            raise RuntimeError("SparkStreamer audio velocity rows differ from the chunk's stereo audio rows")
        audio = audio_output.reshape(1, 2, rows // 2, self.arch.audio_latents_dim).permute(0, 1, 3, 2)
        return video, audio

    def forward(self, *, sparkar_context: SparkARAttentionContext, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        if not isinstance(sparkar_context, SparkARAttentionContext):
            raise TypeError("SparkStreamer forward requires SparkARAttentionContext")
        if _SPARKAR_ATTENTION.get() is not None:
            raise RuntimeError("SparkStreamer attention contexts cannot be nested")
        context = prepare_sparkar_rotaries(
            sparkar_context, self.rope, dtype=getattr(self, "_activation_dtype", None)
        )
        from .attention import set_active_prefix_rows

        _sp = int(getattr(self.parallel_config, "sequence_parallel_size", 1) or 1)
        set_active_prefix_rows(
            0 if _sp > 1 else int(context.layout.condition_indices.numel())
        )
        token = _SPARKAR_ATTENTION.set(context)
        try:
            return super().forward(**kwargs)
        finally:
            set_active_prefix_rows(0)
            _SPARKAR_ATTENTION.reset(token)

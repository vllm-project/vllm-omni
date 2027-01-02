# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# SPDX-FileCopyrightText: Copyright (c) 2026 Alibaba Group Holding Limited.
# Chunk-causal attention, camera and layout arithmetic adapted from SolarWM,
# Copyright 2026 SolarWM Contributors (Apache-2.0).
# Camera projective arithmetic also derives from PRoPE, Copyright (c) Authors of
# "PRoPE: Projective Positional Encoding for Multiview Transformers" (MIT; text in NOTICE).

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Protocol

import torch
import torch.nn.functional as F

from . import runtime as _cache_mod
from .rola import SparkARServingRoLa

if TYPE_CHECKING:
    from .transformer import SparkARPackedLayout

Rotary = tuple[torch.Tensor, torch.Tensor]
RawKVEntry = tuple[int, torch.Tensor, torch.Tensor]

_MAX_WINDOW_ROTARY_ENTRIES = 12
_WINDOW_ROTARY_CACHE: OrderedDict[tuple, Rotary] = OrderedDict()


def reset_window_rotary_cache() -> None:
    _WINDOW_ROTARY_CACHE.clear()


def _prope_matrices(*args, **kwargs):
    from .transformer import prope_matrices

    return prope_matrices(*args, **kwargs)


def _apply_prope_matrices(*args, **kwargs):
    from .transformer import apply_prope_matrices

    return apply_prope_matrices(*args, **kwargs)


def _native_video_position_grid(*args, **kwargs):
    from .transformer import native_video_position_grid

    return native_video_position_grid(*args, **kwargs)


class SparkARServingKVCache(Protocol):
    def history(self, layer: int, chunk_index: int) -> Sequence[RawKVEntry]: ...

    def stage(self, layer: int, chunk_index: int, key: torch.Tensor, value: torch.Tensor) -> None: ...


@dataclass(frozen=True)
class SparkARAttentionContext:
    layout: SparkARPackedLayout
    viewmats: torch.Tensor
    intrinsics: torch.Tensor
    chunk_index: int
    cache: Any
    commit_cache: bool = False
    prefix_rotary: Rotary | None = None
    window_rotaries: dict[int, Rotary] | None = None
    prefix_view: torch.Tensor | None = None
    prefix_intrinsics: torch.Tensor | None = None
    segment_cameras: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None
    prope_matrices: tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], ...] | None = None
    rola: SparkARServingRoLa | None = None
    rola_head_offset: int = 0
    av_plan: Any = None
    av_window: tuple | None = None
    av_audio_rotary: Rotary | None = None


def _history_chunks(control: SparkARAttentionContext) -> int:
    return int(getattr(control.cache, "history_chunks", _cache_mod.HISTORY_CHUNKS))


def prepare_sparkar_rotaries(
    control: SparkARAttentionContext,
    rope: Callable[[torch.Tensor], torch.Tensor],
    *,
    dtype: torch.dtype | None = None,
) -> SparkARAttentionContext:
    layout = control.layout
    device = layout.position_ids.device
    prefix = int(layout.condition_indices.numel()) + int(layout.audio_indices.numel())
    condition_rows = int(layout.condition_indices.numel())
    rows_per_frame = int(layout.rows_per_video_frame)
    if control.av_plan is not None:
        return _prepare_av(control, rope, dtype=dtype)

    def rotary(positions: torch.Tensor) -> Rotary:
        frequencies = rope(positions.unsqueeze(0))
        return frequencies.cos(), frequencies.sin()

    index = control.chunk_index
    first = max(0, index - _history_chunks(control))
    local_frames = (index - first + 1) * 5
    origin = float(layout.text_indices.numel())
    cache_key = (
        id(rope),
        local_frames,
        layout.latent_height,
        layout.latent_width,
        layout.patch_size,
        origin,
        str(device),
    )
    cached_rotary = _WINDOW_ROTARY_CACHE.get(cache_key)
    if cached_rotary is not None:
        _WINDOW_ROTARY_CACHE.move_to_end(cache_key)
        rotations = {local_frames: cached_rotary}
    else:
        positions = _native_video_position_grid(
            local_frames,
            layout.latent_height,
            layout.latent_width,
            patch_size=layout.patch_size,
            origin=origin,
            device=device,
        )
        computed = rotary(positions)
        _WINDOW_ROTARY_CACHE[cache_key] = computed
        while len(_WINDOW_ROTARY_CACHE) > _MAX_WINDOW_ROTARY_ENTRIES:
            _WINDOW_ROTARY_CACHE.popitem(last=False)
        rotations = {local_frames: computed}

    prefix_view = torch.eye(4, device=device, dtype=torch.float32).repeat(1, prefix, 1, 1)
    prefix_intrinsics = torch.eye(3, device=device, dtype=torch.float32).repeat(1, prefix, 1, 1)
    anchor_rows = layout.condition_video_indices.to(device=device, dtype=torch.long)
    prefix_view[:, anchor_rows] = control.viewmats[:, :1].to(device=device)
    prefix_intrinsics[:, anchor_rows] = control.intrinsics[:, :1].to(device=device)

    def camera_for_frames(start: int, stop: int) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            control.viewmats[:, 1 + start : 1 + stop].to(device).repeat_interleave(rows_per_frame, dim=1),
            control.intrinsics[:, 1 + start : 1 + stop].to(device).repeat_interleave(rows_per_frame, dim=1),
        )

    condition_camera = (prefix_view[:, :condition_rows], prefix_intrinsics[:, :condition_rows])
    prefix_camera = (prefix_view, prefix_intrinsics)
    window_camera = camera_for_frames(first * 5, (index + 1) * 5)
    current_camera = camera_for_frames(index * 5, (index + 1) * 5)
    key_camera = tuple(torch.cat((p, w), dim=1) for p, w in zip(prefix_camera, window_camera, strict=True))
    segment_cameras = (
        (condition_camera, condition_camera),
        ((prefix_view[:, condition_rows:prefix], prefix_intrinsics[:, condition_rows:prefix]), prefix_camera),
        (current_camera, key_camera),
    )
    build_dtype = dtype if dtype is not None else torch.bfloat16
    matrices = tuple(_prope_matrices(qc[0], kc[0], build_dtype) for qc, kc in segment_cameras)
    return replace(
        control,
        prefix_rotary=rotary(layout.position_ids[:prefix]),
        window_rotaries=rotations,
        prefix_view=prefix_view,
        prefix_intrinsics=prefix_intrinsics,
        segment_cameras=segment_cameras,
        prope_matrices=matrices,
    )


def _prepare_av(
    control: SparkARAttentionContext,
    rope: Callable[[torch.Tensor], torch.Tensor],
    *,
    dtype: torch.dtype | None = None,
) -> SparkARAttentionContext:
    from .transformer import audio_positions

    layout = control.layout
    device = layout.position_ids.device
    plan = control.av_plan
    condition_rows = int(layout.condition_indices.numel())
    own_rows = int(layout.audio_indices.numel())
    rows_per_frame = int(layout.rows_per_video_frame)
    index = control.chunk_index
    if own_rows != 2 * int(plan.latents(index).numel()):
        raise ValueError(
            f"SparkStreamer AV chunk {index} carries {own_rows} audio rows, its plan {2 * plan.latents(index).numel()}"
        )

    def rotary(positions: torch.Tensor) -> Rotary:
        frequencies = rope(positions.unsqueeze(0))
        return frequencies.cos(), frequencies.sin()

    first, kept = plan.window(index, _history_chunks(control))
    local_frames = (index - first + 1) * 5
    origin = float(layout.text_indices.numel())
    video_grid = _native_video_position_grid(
        local_frames,
        layout.latent_height,
        layout.latent_width,
        patch_size=layout.patch_size,
        origin=origin,
        device=device,
    )
    width_grid = video_grid[:rows_per_frame, 2]
    window_rows = []
    blocks = []
    for earlier, rows in kept:
        latents = plan.row_latents(plan.latents(earlier))
        latents = latents if rows is None else latents[rows]
        window_rows.append(latents)
        blocks.append(int(latents.numel()))
    own = plan.row_latents(plan.latents(index))
    window_rows.append(own)
    blocks.append(int(own.numel()))
    positions = audio_positions(
        torch.cat(window_rows).to(device),
        num_text=int(origin),
        first_chunk=first,
        width_first=float(width_grid[0]),
        width_last=float(width_grid[-1]),
        channel_rows=tuple(blocks),
    )
    audio_keys = int(positions.shape[0])

    prefix_view = torch.eye(4, device=device, dtype=torch.float32).repeat(1, condition_rows, 1, 1)
    prefix_intrinsics = torch.eye(3, device=device, dtype=torch.float32).repeat(1, condition_rows, 1, 1)
    anchor_rows = layout.condition_video_indices.to(device=device, dtype=torch.long)
    prefix_view[:, anchor_rows] = control.viewmats[:, :1].to(device=device)
    prefix_intrinsics[:, anchor_rows] = control.intrinsics[:, :1].to(device=device)

    def camera_for_frames(start: int, stop: int) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            control.viewmats[:, 1 + start : 1 + stop].to(device).repeat_interleave(rows_per_frame, dim=1),
            control.intrinsics[:, 1 + start : 1 + stop].to(device).repeat_interleave(rows_per_frame, dim=1),
        )

    def identity(rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.eye(4, device=device, dtype=torch.float32).repeat(1, rows, 1, 1),
            torch.eye(3, device=device, dtype=torch.float32).repeat(1, rows, 1, 1),
        )

    condition_camera = (prefix_view, prefix_intrinsics)
    window_camera = camera_for_frames(first * 5, (index + 1) * 5)
    current_camera = camera_for_frames(index * 5, (index + 1) * 5)
    key_camera = tuple(
        torch.cat(parts, dim=1) for parts in zip(condition_camera, identity(audio_keys), window_camera, strict=True)
    )
    segment_cameras = (
        (condition_camera, condition_camera),
        (identity(own_rows), key_camera),
        (current_camera, key_camera),
    )
    build_dtype = dtype if dtype is not None else torch.bfloat16
    m0 = _prope_matrices(segment_cameras[0][0][0], segment_cameras[0][1][0], build_dtype)
    m1 = _prope_matrices(segment_cameras[1][0][0], segment_cameras[1][1][0], build_dtype)
    m2_q, _, m2_o = _prope_matrices(segment_cameras[2][0][0], segment_cameras[2][0][0], build_dtype)
    matrices = (m0, m1, (m2_q, m1[1], m2_o))
    return replace(
        control,
        prefix_rotary=rotary(layout.position_ids[:condition_rows]),
        window_rotaries={local_frames: rotary(video_grid)},
        prefix_view=prefix_view,
        prefix_intrinsics=prefix_intrinsics,
        segment_cameras=segment_cameras,
        prope_matrices=matrices,
        av_window=tuple(kept),
        av_audio_rotary=rotary(positions),
    )


def apply_mm_rope(hidden: torch.Tensor, rotary: Rotary) -> torch.Tensor:
    cos, sin = rotary
    rotary_dim = cos.shape[-1]
    if cos.shape != sin.shape or cos.shape[0] != hidden.shape[1] or rotary_dim > hidden.shape[-1]:
        raise ValueError("SparkStreamer MM-RoPE shape does not match its attention segment")
    if rotary_dim % 2:
        raise ValueError("SparkStreamer MM-RoPE requires an even rotary dimension")
    selected, passthrough = hidden[..., :rotary_dim], hidden[..., rotary_dim:]
    first, second = selected.chunk(2, dim=-1)
    rotated = torch.cat((-second, first), dim=-1)
    cos = cos.to(device=hidden.device, dtype=hidden.dtype)[None, :, None, :]
    sin = sin.to(device=hidden.device, dtype=hidden.dtype)[None, :, None, :]
    return torch.cat((selected * cos + rotated * sin, passthrough), dim=-1).contiguous()


def _slice_rotary(rotary: Rotary, start: int, stop: int) -> Rotary:
    return rotary[0][start:stop], rotary[1][start:stop]


def _cat_rotary(first: Rotary, second: Rotary) -> Rotary:
    return torch.cat((first[0], second[0])), torch.cat((first[1], second[1]))


def _sdpa(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    return F.scaled_dot_product_attention(
        query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2), dropout_p=0.0, is_causal=False
    ).transpose(1, 2)


def _calculator(control: SparkARAttentionContext, dtype: torch.dtype, attend=None):
    attend = _sdpa if attend is None else attend
    if control.segment_cameras is None or control.prope_matrices is None:
        raise ValueError("SparkStreamer camera tables must be prepared before attention")
    if control.prope_matrices[0][0].dtype != dtype:
        segment_matrices = tuple(_prope_matrices(qc[0], kc[0], dtype) for qc, kc in control.segment_cameras)
    else:
        segment_matrices = control.prope_matrices

    def calculate(q, k, v, qrotary, krotary, matrices):
        q = apply_mm_rope(q, qrotary)
        k = apply_mm_rope(k, krotary)
        q, k, v, output_basis = _apply_prope_matrices(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), matrices)
        output = attend(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return output_basis(output.transpose(1, 2)).transpose(1, 2)

    return calculate, segment_matrices


def _av_groups(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    control: SparkARAttentionContext,
    layer: int,
    calculate,
    segment_matrices,
    outputs: list[torch.Tensor],
) -> torch.Tensor:
    layout = control.layout
    condition_rows = int(layout.condition_indices.numel())
    own_rows = int(layout.audio_indices.numel())
    rows_per_frame = int(layout.rows_per_video_frame)
    index = control.chunk_index
    first = max(0, index - _history_chunks(control))
    history = control.cache.history(layer, index)
    audio_history = control.cache.audio_history(layer, index)
    expected_chunks = list(range(first, index))
    if [entry[0] for entry in history] != expected_chunks or [entry[0] for entry in audio_history] != expected_chunks:
        raise RuntimeError(f"SparkStreamer AV raw KV history differs at layer={layer}, chunk={index}")
    kept = dict(control.av_window or ())
    audio_keys, audio_values = [], []
    for chunk, audio_key, audio_value in audio_history:
        rows = kept.get(chunk)
        if rows is not None:
            rows = rows.to(audio_key.device)
            audio_key, audio_value = audio_key[:, rows], audio_value[:, rows]
        audio_keys.append(audio_key)
        audio_values.append(audio_value)
    video_start = condition_rows + own_rows
    cond_k, cond_v = key[:, :condition_rows], value[:, :condition_rows]
    own_query, current_query = query[:, condition_rows:video_start], query[:, video_start:]
    own_key, own_value = key[:, condition_rows:video_start], value[:, condition_rows:video_start]
    current_key, current_value = key[:, video_start:], value[:, video_start:]

    audio_rows = sum(part.shape[1] for part in audio_keys) + own_rows
    if control.av_audio_rotary is None or control.av_audio_rotary[0].shape[0] != audio_rows:
        raise RuntimeError(f"SparkStreamer AV audio window has {audio_rows} rows, its rotary a different count")
    assert control.window_rotaries is not None and control.prefix_rotary is not None
    assert control.segment_cameras is not None
    local_frames = (index - first + 1) * 5
    window_rotary = control.window_rotaries[local_frames]
    condition_rotary = _slice_rotary(control.prefix_rotary, 0, condition_rows)
    key_rotary = _cat_rotary(_cat_rotary(condition_rotary, control.av_audio_rotary), window_rotary)
    video_history_rows = sum(entry[1].shape[1] for entry in history)
    total_key_rows = condition_rows + audio_rows + video_history_rows + current_key.shape[1]
    if total_key_rows != key_rotary[0].shape[0]:
        raise RuntimeError("SparkStreamer AV keys and their rotary differ in length")
    own_rotary = _slice_rotary(control.av_audio_rotary, audio_rows - own_rows, audio_rows)
    current_rotary = _slice_rotary(window_rotary, (local_frames - 5) * rows_per_frame, local_frames * rows_per_frame)

    visible_key = torch.cat((cond_k, *audio_keys, own_key, *(entry[1] for entry in history), current_key), dim=1)
    visible_value = torch.cat(
        (cond_v, *audio_values, own_value, *(entry[2] for entry in history), current_value), dim=1
    )
    outputs.append(calculate(own_query, visible_key, visible_value, own_rotary, key_rotary, segment_matrices[1]))
    use_rola = control.rola is not None and control.rola.config.enabled and index >= control.rola.config.dense_chunks
    if not use_rola:
        outputs.append(
            calculate(current_query, visible_key, visible_value, current_rotary, key_rotary, segment_matrices[2])
        )
    else:
        assert control.rola is not None
        current_camera, key_camera = control.segment_cameras[2]
        prefix_rows = condition_rows + audio_rows
        rola_output = control.rola(
            current_query.transpose(1, 2),
            visible_key.transpose(1, 2),
            visible_value.transpose(1, 2),
            prefix_rows=prefix_rows,
            current_key_start=prefix_rows + video_history_rows,
            head_offset=control.rola_head_offset,
            query_rotary=current_rotary,
            key_rotary=key_rotary,
            query_viewmats=current_camera[0],
            query_k=current_camera[1],
            key_viewmats=key_camera[0],
            key_k=key_camera[1],
        )
        outputs.append(rola_output.transpose(1, 2))
    if control.commit_cache:
        control.cache.stage(layer, index, current_key, current_value)
        control.cache.stage_audio(layer, index, own_key, own_value)
    return torch.cat(outputs, dim=1)


def sparkar_rollout_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    control: SparkARAttentionContext,
    layer: int,
    attend: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] = _sdpa,
) -> torch.Tensor:
    layout = control.layout
    condition_rows = int(layout.condition_indices.numel())
    prefix = condition_rows + int(layout.audio_indices.numel())
    rows_per_frame = int(layout.rows_per_video_frame)
    chunk_rows = 5 * rows_per_frame
    expected = prefix + chunk_rows
    if query.ndim != 4 or query.shape != key.shape or query.shape != value.shape:
        raise ValueError("SparkStreamer attention requires equal [B,S,H,D] Q/K/V tensors")
    if query.shape[0] != 1 or query.shape[1] != expected or query.shape[-1] != 128:
        raise ValueError(f"SparkStreamer attention requires [1,{expected},H,128], got {tuple(query.shape)}")
    if condition_rows <= 0 or rows_per_frame <= 0:
        raise ValueError("SparkStreamer attention requires a nonempty condition prefix and spatial grid")
    if control.chunk_index < 0:
        raise ValueError("SparkStreamer chunk_index must be non-negative")
    if control.prefix_rotary is None or control.window_rotaries is None:
        raise ValueError("SparkStreamer rotaries must be prepared before attention")
    if control.commit_cache and torch.is_grad_enabled():
        raise RuntimeError("SparkStreamer raw KV commits require a no-grad clean forward")
    frames_needed = 1 + (control.chunk_index + 1) * 5
    if (
        control.viewmats.ndim != 4
        or control.intrinsics.ndim != 4
        or control.viewmats.shape[:2] != control.intrinsics.shape[:2]
        or control.viewmats.shape[0] != query.shape[0]
        or control.viewmats.shape[1] < frames_needed
    ):
        raise ValueError("SparkStreamer camera metadata must cover the anchor and current latent chunk")

    calculate, segment_matrices = _calculator(control, query.dtype, attend)
    prefix_rotary = control.prefix_rotary
    condition_rotary = _slice_rotary(prefix_rotary, 0, condition_rows)
    outputs = [
        calculate(
            query[:, :condition_rows],
            key[:, :condition_rows],
            value[:, :condition_rows],
            condition_rotary,
            condition_rotary,
            segment_matrices[0],
        )
    ]
    if control.av_plan is not None:
        return _av_groups(
            query,
            key,
            value,
            control=control,
            layer=layer,
            calculate=calculate,
            segment_matrices=segment_matrices,
            outputs=outputs,
        )
    if prefix > condition_rows:
        outputs.append(
            calculate(
                query[:, condition_rows:prefix],
                key[:, :prefix],
                value[:, :prefix],
                _slice_rotary(prefix_rotary, condition_rows, prefix),
                prefix_rotary,
                segment_matrices[1],
            )
        )

    index = control.chunk_index
    first = max(0, index - _history_chunks(control))
    history = control.cache.history(layer, index)
    if [entry[0] for entry in history] != list(range(first, index)):
        raise RuntimeError(f"SparkStreamer raw KV history differs at layer={layer}, chunk={index}")
    expected_history_shape = (query.shape[0], chunk_rows, query.shape[2], query.shape[3])
    for _, history_key, history_value in history:
        if (
            history_key.shape != expected_history_shape
            or history_value.shape != expected_history_shape
            or history_key.device != key.device
            or history_value.device != value.device
            or history_key.dtype != key.dtype
            or history_value.dtype != value.dtype
        ):
            raise ValueError("SparkStreamer raw KV history geometry, dtype or device differs from the current chunk")
    history_keys = [entry[1] for entry in history]
    history_values = [entry[2] for entry in history]
    history_rows = sum(part.shape[1] for part in history_keys)
    current_key, current_value = key[:, prefix:], value[:, prefix:]
    visible_key = torch.cat((key[:, :prefix], *history_keys, current_key), dim=1)
    visible_value = torch.cat((value[:, :prefix], *history_values, current_value), dim=1)

    local_frames = (index - first + 1) * 5
    rotary = control.window_rotaries[local_frames]
    current_rotary = _slice_rotary(rotary, (local_frames - 5) * rows_per_frame, local_frames * rows_per_frame)
    current_query = query[:, prefix:]
    current_key_rotary = _cat_rotary(prefix_rotary, rotary)
    assert control.segment_cameras is not None
    current_camera, key_camera = control.segment_cameras[2]
    if (
        control.rola is None
        or not control.rola.config.enabled
        or control.chunk_index < control.rola.config.dense_chunks
    ):
        outputs.append(
            calculate(
                current_query,
                visible_key,
                visible_value,
                current_rotary,
                current_key_rotary,
                segment_matrices[2],
            )
        )
    else:
        rola_output = control.rola(
            current_query.transpose(1, 2),
            visible_key.transpose(1, 2),
            visible_value.transpose(1, 2),
            prefix_rows=prefix,
            current_key_start=prefix + history_rows,
            head_offset=control.rola_head_offset,
            query_rotary=current_rotary,
            key_rotary=current_key_rotary,
            query_viewmats=current_camera[0],
            query_k=current_camera[1],
            key_viewmats=key_camera[0],
            key_k=key_camera[1],
        )
        outputs.append(rola_output.transpose(1, 2))
    if control.commit_cache:
        control.cache.stage(layer, index, current_key, current_value)
    return torch.cat(outputs, dim=1)

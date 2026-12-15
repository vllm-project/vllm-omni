# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Ported verbatim from OpenSenseNova/SenseNova-Realita (Apache-2.0) at a1441c2c15a4f2fae312bacb2f58ed23d1605ebc,
# sensenova_realita/streaming.py; only the imports differ.
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from vllm_omni.diffusion.models.sensenova_realita.policy import AttentionConfig
from vllm_omni.diffusion.models.sensenova_realita.packing import (
    AUDIO_CHANNELS,
    AUDIO_TAG,
    VIDEO_TAG,
    ImageReferenceGeometry,
    PackedSequence,
    frame_position_grid,
    temporal_position_grid,
)

CacheKey = tuple[str, int]
GLOBAL_KEY: CacheKey = ("global", -1)
REFERENCE_KEY: CacheKey = ("reference", -1)


def prompt_key(index: int) -> CacheKey:
    return "prompt", index


def chunk_key(index: int) -> CacheKey:
    return "chunk", index


def audio_chunk_key(index: int) -> CacheKey:
    return "audio_chunk", index


def _ceil_boundary(value: float) -> int:
    nearest = round(value)
    return (
        nearest
        if math.isclose(value, nearest, rel_tol=0.0, abs_tol=1e-9)
        else math.ceil(value)
    )


def build_chunk_specs(
    num_latent_frames: int,
    num_audio_latents: int,
    policy: AttentionConfig,
) -> list[tuple[int, int, int, int]]:
    relative_times = temporal_position_grid(num_latent_frames, 0.0)
    specs = []
    frame_start = 0
    audio_start = 0
    while frame_start < num_latent_frames:
        frame_end = min(frame_start + policy.chunk_size, num_latent_frames)
        audio_end = (
            num_audio_latents
            if frame_end == num_latent_frames
            else min(
                _ceil_boundary(float(relative_times[frame_end])),
                num_audio_latents,
            )
        )
        if audio_end < audio_start:
            raise ValueError("audio chunk boundaries must be monotonic")
        specs.append((frame_start, frame_end, audio_start, audio_end))
        frame_start, audio_start = frame_end, audio_end
    if audio_start != num_audio_latents:
        raise RuntimeError("streaming chunks did not cover all audio latents")
    return specs


@dataclass(frozen=True)
class StreamingPlan:
    global_position_ids: torch.Tensor
    global_token_tags: torch.Tensor
    reference_position_ids: torch.Tensor
    reference_token_tags: torch.Tensor
    num_reference_video_rows: int
    num_reference_audio_rows: int
    prompt_position_ids: tuple[torch.Tensor, ...]
    prompt_token_tags: tuple[torch.Tensor, ...]
    target_position_ids: torch.Tensor
    target_token_tags: torch.Tensor
    chunk_specs: torch.Tensor
    segment_starts: torch.Tensor
    num_latent_frames: int
    latent_height: int
    latent_width: int
    num_audio_latents: int
    policy: AttentionConfig
    patch_size: tuple[int, int, int] = (1, 2, 2)

    def __post_init__(self) -> None:
        if len(self.prompt_position_ids) != len(self.prompt_token_tags):
            raise ValueError("prompt metadata lengths differ")
        starts = self.segment_starts.tolist()
        if starts != sorted(set(starts)) or not starts or starts[0] != 0:
            raise ValueError("motion segments must be unique, sorted, and start at 0")
        if len(starts) != len(self.prompt_position_ids):
            raise ValueError("one prompt is required per motion segment")
        max_sinks = max(
            len(self.segment_sink_indices(index)) for index in range(len(starts))
        )
        required = max_sinks + self.policy.audio_latest_chunk_num - 1
        if self.policy.media_rope_max_chunk_offset < required:
            raise ValueError(
                "media_rope_max_chunk_offset="
                f"{self.policy.media_rope_max_chunk_offset} "
                f"must be at least {required}"
            )

    @property
    def rows_per_frame(self) -> int:
        return (self.latent_height // self.patch_size[1]) * (
            self.latent_width // self.patch_size[2]
        )

    @property
    def num_chunks(self) -> int:
        return self.chunk_specs.shape[0]

    def segment_index(self, chunk_index: int) -> int:
        if not 0 <= chunk_index < self.num_chunks:
            raise IndexError(f"invalid chunk {chunk_index}")
        return int(
            torch.searchsorted(
                self.segment_starts, torch.tensor(chunk_index), right=True
            ).item()
            - 1
        )

    def chunk_slices(self, chunk_index: int) -> tuple[slice, slice]:
        frame_start, frame_end, audio_start, audio_end = map(
            int, self.chunk_specs[chunk_index].tolist()
        )
        return (
            slice(frame_start * self.rows_per_frame, frame_end * self.rows_per_frame),
            slice(audio_start, audio_end),
        )

    def _chunk_row_slice(self, chunk_index: int) -> slice:
        video, audio = self.chunk_slices(chunk_index)
        return slice(
            video.start + AUDIO_CHANNELS * audio.start,
            video.stop + AUDIO_CHANNELS * audio.stop,
        )

    def chunk_audio_row_slice(self, chunk_index: int) -> slice:
        video, audio = self.chunk_slices(chunk_index)
        video_rows = video.stop - video.start
        audio_rows = AUDIO_CHANNELS * (audio.stop - audio.start)
        return slice(video_rows, video_rows + audio_rows)

    def entry_position_ids(self, key: CacheKey) -> torch.Tensor:
        kind, index = key
        if key == GLOBAL_KEY:
            return self.global_position_ids
        if key == REFERENCE_KEY:
            return self.reference_position_ids
        if kind == "prompt" and 0 <= index < len(self.prompt_position_ids):
            return self.prompt_position_ids[index]
        if kind in {"chunk", "audio_chunk"} and 0 <= index < self.num_chunks:
            positions = self.target_position_ids[self._chunk_row_slice(index)]
            if kind == "audio_chunk":
                return positions[self.chunk_audio_row_slice(index)]
            return positions
        raise KeyError(f"unknown cache entry {key}")

    def _layout(
        self,
        positions: torch.Tensor,
        tags: torch.Tensor,
        video_rows: int,
        audio_rows: int,
        *,
        condition_video_rows: int = 0,
        condition_audio_rows: int = 0,
    ) -> PackedSequence:
        count = positions.shape[0]
        return PackedSequence(
            sequence_length=count,
            position_ids=positions,
            token_tags=tags,
            video_indices=torch.arange(video_rows),
            audio_indices=torch.arange(video_rows, video_rows + audio_rows),
            text_indices=torch.arange(video_rows + audio_rows, count),
            num_condition_video_rows=condition_video_rows,
            num_condition_audio_rows=condition_audio_rows,
        )

    def global_layout(self) -> PackedSequence:
        return self._layout(
            self.global_position_ids,
            self.global_token_tags,
            0,
            0,
        )

    def reference_layout(self) -> PackedSequence:
        return self._layout(
            self.reference_position_ids,
            self.reference_token_tags,
            self.num_reference_video_rows,
            self.num_reference_audio_rows,
            condition_video_rows=self.num_reference_video_rows,
            condition_audio_rows=self.num_reference_audio_rows,
        )

    def prompt_layout(self, prompt_index: int) -> PackedSequence:
        return self._layout(
            self.prompt_position_ids[prompt_index],
            self.prompt_token_tags[prompt_index],
            0,
            0,
        )

    def chunk_layout(self, chunk_index: int) -> PackedSequence:
        positions = self.chunk_position_ids(chunk_index, chunk_index)
        video, audio = self.chunk_slices(chunk_index)
        video_rows = video.stop - video.start
        audio_rows = AUDIO_CHANNELS * (audio.stop - audio.start)
        return self._layout(
            positions,
            self.target_token_tags[self._chunk_row_slice(chunk_index)],
            video_rows,
            audio_rows,
        )

    def fixed_keys(self) -> tuple[CacheKey, ...]:
        keys = []
        if self.policy.sink_text_condition:
            keys.append(GLOBAL_KEY)
        if self.policy.sink_ref_condition:
            keys.append(REFERENCE_KEY)
        return tuple(keys)

    def segment_sink_indices(self, segment: int) -> tuple[int, ...]:
        if not 0 <= segment < self.segment_starts.numel():
            raise IndexError(f"invalid segment {segment}")
        count = self.policy.sink_chunk_num
        start = int(self.segment_starts[segment])
        if segment == 0:
            end = (
                int(self.segment_starts[1])
                if self.segment_starts.numel() > 1
                else self.num_chunks
            )
            return tuple(range(min(count, end)))
        return tuple(range(start - count, start))

    def _rope_window(self, current: int) -> tuple[tuple[int, ...], int, int]:
        segment = self.segment_index(current)
        sinks = self.segment_sink_indices(segment)
        segment_start = int(self.segment_starts[segment])
        origin = sinks[0] if sinks else segment_start
        return sinks, origin, current - origin

    def chunk_position_ids(
        self, chunk: int, current: int, *, audio_only: bool = False
    ) -> torch.Tensor:
        if not 0 <= chunk <= current < self.num_chunks:
            raise ValueError(
                f"invalid rolling chunks: chunk={chunk}, current={current}"
            )
        key = audio_chunk_key(chunk) if audio_only else chunk_key(chunk)
        positions = self.entry_position_ids(key)
        sinks, origin, current_local = self._rope_window(current)
        source_origin = self.entry_position_ids(chunk_key(origin))[0, 0]
        target_origin = self.entry_position_ids(chunk_key(0))[0, 0]
        segment_shift = target_origin - source_origin
        if chunk in sinks or current_local <= self.policy.media_rope_max_chunk_offset:
            shift = segment_shift
        else:
            max_slot_chunk = origin + self.policy.media_rope_max_chunk_offset
            max_time = (
                self.entry_position_ids(chunk_key(max_slot_chunk))[0, 0] + segment_shift
            )
            current_time = self.entry_position_ids(chunk_key(current))[0, 0]
            shift = max_time - current_time
        if not bool(shift):
            return positions
        shifted = positions.clone()
        shifted[:, 0] += shift
        return shifted

    def prefix_position_ids(
        self, keys: tuple[CacheKey, ...], current: int
    ) -> torch.Tensor:
        positions = [
            self.chunk_position_ids(index, current, audio_only=kind == "audio_chunk")
            if kind in {"chunk", "audio_chunk"}
            else self.entry_position_ids((kind, index))
            for kind, index in keys
        ]
        return (
            torch.cat(positions)
            if positions
            else self.global_position_ids.new_empty((0, 3))
        )

    def clean_history_indices(self, chunk: int) -> tuple[int, ...]:
        segment = self.segment_index(chunk)
        history = {
            index for index in self.segment_sink_indices(segment) if index < chunk
        }
        history.update(range(max(0, chunk - self.policy.latest_chunk_num + 1), chunk))
        return tuple(sorted(history))

    def recent_audio_indices(self, chunk: int) -> range:
        # Keep audio history across switches for use after the first chunk.
        return range(max(0, chunk - self.policy.audio_latest_chunk_num + 1), chunk)

    def _history_keys(self, chunk: int, segment: int) -> tuple[CacheKey, ...]:
        if chunk == int(self.segment_starts[segment]):
            return tuple(
                chunk_key(index)
                for index in self.segment_sink_indices(segment)
                if index < chunk
            )
        full = set(self.clean_history_indices(chunk))
        return tuple(
            chunk_key(index) if index in full else audio_chunk_key(index)
            for index in sorted(full.union(self.recent_audio_indices(chunk)))
        )

    def cached_history_indices(self, next_chunk: int) -> tuple[int, ...]:
        history = set(self.clean_history_indices(next_chunk))
        segment = self.segment_index(next_chunk)
        if segment + 1 < self.segment_starts.numel():
            history.update(
                index
                for index in self.segment_sink_indices(segment + 1)
                if index < next_chunk
            )
        return tuple(sorted(history))

    def clean_prefix_keys(self, chunk: int) -> tuple[CacheKey, ...]:
        return self.fixed_keys() + self._history_keys(chunk, self.segment_index(chunk))

    def noisy_prefix_keys(self, chunk: int) -> tuple[CacheKey, ...]:
        segment = self.segment_index(chunk)
        return (
            self.fixed_keys()
            + (prompt_key(segment),)
            + self._history_keys(chunk, segment)
        )


def build_streaming_plan(
    *,
    text_token_tags: tuple[torch.Tensor, ...],
    references: list[ImageReferenceGeometry],
    num_reference_audio_latents: int,
    num_latent_frames: int,
    latent_height: int,
    latent_width: int,
    num_audio_latents: int,
    segment_starts: tuple[int, ...],
    policy: AttentionConfig,
    patch_size: tuple[int, int, int] = (1, 2, 2),
) -> StreamingPlan:
    if len(text_token_tags) < 2 or len(text_token_tags) != len(segment_starts) + 1:
        raise ValueError("global tags and one tag block per prompt are required")
    if not references or num_reference_audio_latents < 0:
        raise ValueError("valid image and audio reference geometry is required")
    patch_t, patch_h, patch_w = patch_size
    if (
        patch_t != 1
        or patch_h < 1
        or patch_w < 1
        or num_latent_frames < 1
        or num_audio_latents < 1
        or latent_height % patch_h
        or latent_width % patch_w
        or any(not tags.numel() for tags in text_token_tags)
    ):
        raise ValueError("invalid streaming geometry")
    if tuple(sorted(set(segment_starts))) != segment_starts or segment_starts[0] != 0:
        raise ValueError("segment starts must be unique, sorted, and start at 0")
    specs = build_chunk_specs(num_latent_frames, num_audio_latents, policy)
    if segment_starts[-1] >= len(specs):
        raise ValueError("motion segment starts outside target")
    if any(start < policy.sink_chunk_num for start in segment_starts[1:]):
        raise ValueError("each prompt switch must fit the sink window")

    frame_grid, width_grid = frame_position_grid(
        latent_height, latent_width, patch_h, patch_w
    )
    global_tags = text_token_tags[0].long().cpu()
    global_count = global_tags.numel()
    global_positions = torch.zeros(global_count, 3, dtype=torch.float64)
    global_positions[:, 0] = torch.arange(global_count, dtype=torch.float64)

    reference_positions = []
    reference_tags = []
    video_rows = 0
    for index, reference in enumerate(references):
        rows = reference.num_video_rows(patch_size)
        spatial, _ = frame_position_grid(
            reference.latent_height,
            reference.latent_width,
            patch_h,
            patch_w,
        )
        positions = torch.zeros(rows, 3, dtype=torch.float64)
        positions[:, 0] = global_count + index
        positions[:, 1:] = spatial
        reference_positions.append(positions)
        reference_tags.append(torch.full((rows,), VIDEO_TAG, dtype=torch.long))
        video_rows += rows
    audio_rows = num_reference_audio_latents * AUDIO_CHANNELS
    if audio_rows:
        positions = torch.zeros(audio_rows, 3, dtype=torch.float64)
        times = (
            global_count
            + len(references)
            + torch.arange(num_reference_audio_latents, dtype=torch.float64)
        )
        positions[:, 0] = times.repeat(AUDIO_CHANNELS)
        positions[:, 2] = width_grid[[0, -1]].repeat_interleave(
            num_reference_audio_latents
        )
        reference_positions.append(positions)
        reference_tags.append(torch.full((audio_rows,), AUDIO_TAG, dtype=torch.long))

    ref_end = global_count + len(references) + num_reference_audio_latents
    prompt_origin = policy.motion_prompt_origin
    prompt_lengths = [int(tags.numel()) for tags in text_token_tags[1:]]
    media_origin = policy.media_origin
    if prompt_origin < ref_end or media_origin < prompt_origin + max(prompt_lengths):
        raise ValueError("RoPE origins overlap preceding conditions")
    prompt_positions = tuple(
        torch.stack(
            (
                prompt_origin + torch.arange(tags.numel(), dtype=torch.float64),
                torch.zeros(tags.numel(), dtype=torch.float64),
                torch.zeros(tags.numel(), dtype=torch.float64),
            ),
            dim=1,
        )
        for tags in text_token_tags[1:]
    )

    frame_times = temporal_position_grid(num_latent_frames, float(media_origin))
    target_positions = []
    target_tags = []
    for frame_start, frame_end, audio_start, audio_end in specs:
        video_positions = torch.zeros(
            (frame_end - frame_start) * frame_grid.shape[0],
            3,
            dtype=torch.float64,
        )
        video_positions[:, 0] = frame_times[frame_start:frame_end].repeat_interleave(
            frame_grid.shape[0]
        )
        video_positions[:, 1:] = frame_grid.repeat(frame_end - frame_start, 1)
        audio_count = audio_end - audio_start
        audio_positions = torch.zeros(
            AUDIO_CHANNELS * audio_count, 3, dtype=torch.float64
        )
        audio_positions[:, 0] = (
            media_origin + torch.arange(audio_start, audio_end, dtype=torch.float64)
        ).repeat(AUDIO_CHANNELS)
        audio_positions[:, 2] = width_grid[[0, -1]].repeat_interleave(audio_count)
        target_positions.extend((video_positions, audio_positions))
        target_tags.extend(
            (
                torch.full((video_positions.shape[0],), VIDEO_TAG, dtype=torch.long),
                torch.full((audio_positions.shape[0],), AUDIO_TAG, dtype=torch.long),
            )
        )

    return StreamingPlan(
        global_position_ids=global_positions,
        global_token_tags=global_tags,
        reference_position_ids=torch.cat(reference_positions),
        reference_token_tags=torch.cat(reference_tags),
        num_reference_video_rows=video_rows,
        num_reference_audio_rows=audio_rows,
        prompt_position_ids=prompt_positions,
        prompt_token_tags=tuple(tags.long().cpu() for tags in text_token_tags[1:]),
        target_position_ids=torch.cat(target_positions),
        target_token_tags=torch.cat(target_tags),
        chunk_specs=torch.tensor(specs, dtype=torch.long),
        segment_starts=torch.tensor(segment_starts, dtype=torch.long),
        num_latent_frames=num_latent_frames,
        latent_height=latent_height,
        latent_width=latent_width,
        num_audio_latents=num_audio_latents,
        policy=policy,
        patch_size=patch_size,
    )

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Shared types for midway interaction handlers."""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from threading import Lock
from typing import Literal

import torch

# Wire payload for one modality track. Handlers validate keys they need.
InteractionPayload = Mapping[str, object]

# Shared command semantics across modalities that support them.
# Prompt specialization narrows this to ``"target"`` only.
InteractionMode = Literal["target", "velocity"]

# Include coalesced event IDs: acknowledgements also occupy pending memory.
MAX_PENDING_INTERACTION_EVENTS = 256


def synchronized_monotonic_time(stamp: float | None = None) -> float:
    """Return a monotonic timestamp shared across DiT ranks.

    ``submit_interaction`` and chunk-boundary apply run as collectives, but
    ``time.monotonic()`` is rank-local. Under USP/SP, inter-rank skew that
    straddles a ``1/fps`` bucket edge would schedule the same event onto
    different frames per shard. Rank 0's stamp is broadcast (callers may pass
    a local sample; non-source ranks' values are ignored).
    """
    if stamp is None:
        stamp = time.monotonic()
    if not torch.distributed.is_initialized():
        return stamp
    try:
        from vllm_omni.diffusion.distributed.parallel_state import get_world_group

        group = get_world_group()
    except Exception:
        return stamp
    if group.world_size <= 1:
        return stamp
    return group.broadcast_object(stamp, src=0)


@dataclass(frozen=True)
class ChunkMediaSpec:
    """Decoded media extent and latent step count for one generation chunk.

    Attributes:
        num_media_frames: Number of frames in this chunk when decoded into playable media.
        fps: Frames per second of the media.
        num_latent_frames: Number of latent frames in this chunk (internal DiT units).
    """

    num_media_frames: int
    fps: float
    num_latent_frames: int

    def __post_init__(self) -> None:
        if self.num_media_frames <= 0:
            raise ValueError(f"ChunkMediaSpec.num_media_frames must be > 0, got {self.num_media_frames}")
        if self.num_latent_frames <= 0:
            raise ValueError(f"ChunkMediaSpec.num_latent_frames must be > 0, got {self.num_latent_frames}")
        if self.fps <= 0:
            raise ValueError(f"ChunkMediaSpec.fps must be > 0, got {self.fps}")

    @property
    def duration_s(self) -> float:
        return float(self.num_media_frames) / float(self.fps)


@dataclass(frozen=True)
class InteractionBoundaryContext:
    """Engine-clock boundary and the previous chunk's observation window."""

    boundary_at: float
    window_opened_at: float | None = None
    window_end_at: float | None = None

    def __post_init__(self) -> None:
        values = (self.boundary_at, self.window_opened_at, self.window_end_at)
        if any(
            value is not None
            and (
                isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0
            )
            for value in values
        ):
            raise ValueError("interaction boundary timestamps must be finite and non-negative")
        if (self.window_opened_at is None) != (self.window_end_at is None):
            raise ValueError("interaction window requires both endpoints")
        if self.window_opened_at is not None and self.window_end_at is not None:
            if not self.window_opened_at < self.window_end_at <= self.boundary_at:
                raise ValueError("interaction window must precede the resume boundary")


@dataclass(kw_only=True)
class InteractionEvent:
    """Shared envelope for one queued or in-flight interaction command. **Intended to be subclassed**.

    Example:
    - ``QueuedPromptEvent`` in ``vllm_omni.diffusion.interaction.modality_handlers.prompt``
    - ``QueuedCameraEvent`` in ``vllm_omni.diffusion.interaction.modality_handlers.camera``
    """

    event_id: str
    received_at: float
    mode: InteractionMode
    transition_chunks: int
    elapsed_transition_chunks: float = 0.0


@dataclass
class InteractionSession:
    """Request-local session base for one interaction modality. **Intended to be subclassed**.

    Concrete modalities subclass this and store their own pending/active state.
    ``last_boundary_at`` is available for frame-scheduled modalities; chunk-LWW
    modalities may ignore it.

    Example:
    - ``PromptSession`` in ``vllm_omni.diffusion.interaction.modality_handlers.prompt``
    - ``CameraSession`` in ``vllm_omni.diffusion.interaction.modality_handlers.camera``
    """

    lock: Lock = field(default_factory=Lock, repr=False)
    last_boundary_at: float | None = None


def resolve_event_frame_offset(
    *,
    received_at: float,
    previous_boundary_at: float | None,
    num_frames: int,
    fps: float,
) -> int:
    """Map an event arrival time onto ``[0, num_frames - 1]`` for this chunk.

    * Uses ``floor((received_at - previous_boundary_at) * fps)``.
    * Events without a prior boundary (or with non-positive fps) map to frame 0.
    * Offsets past the represented media window are clamped to the final frame.
    """
    num_frames = max(int(num_frames), 1)
    if previous_boundary_at is None or fps <= 0:
        return 0
    offset = math.floor((received_at - previous_boundary_at) * float(fps))
    if offset < 0:
        return 0
    if offset >= num_frames:
        return num_frames - 1
    return int(offset)


@dataclass
class InteractionChunkMetadata:
    """Per-modality (or merged) event-id bookkeeping for one chunk boundary."""

    started_event_ids: list[str] = field(default_factory=list)
    active_event_ids: list[str] = field(default_factory=list)
    completed_event_ids: list[str] = field(default_factory=list)
    coalesced_event_ids: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, list[str]]:
        metadata = {
            "started_event_ids": list(self.started_event_ids),
            "active_event_ids": list(self.active_event_ids),
            "completed_event_ids": list(self.completed_event_ids),
        }
        if self.coalesced_event_ids:
            metadata["coalesced_event_ids"] = list(self.coalesced_event_ids)
        return metadata


def merge_interaction_metadata(
    metas: list[InteractionChunkMetadata],
) -> InteractionChunkMetadata:
    """Merge per-handler metadata while preserving order and de-duplicating ids.

    An event whose parts reach several handlers is completed only when no
    handler still reports it active without completing it, so a part that
    finishes early does not complete an event whose other part runs on.
    """
    started: list[str] = []
    active: list[str] = []
    completed: list[str] = []
    coalesced: list[str] = []
    seen_started: set[str] = set()
    seen_active: set[str] = set()
    seen_completed: set[str] = set()
    seen_coalesced: set[str] = set()
    for meta in metas:
        for event_id in meta.started_event_ids:
            if event_id not in seen_started:
                seen_started.add(event_id)
                started.append(event_id)
        for event_id in meta.active_event_ids:
            if event_id not in seen_active:
                seen_active.add(event_id)
                active.append(event_id)
        for event_id in meta.completed_event_ids:
            if event_id not in seen_completed:
                seen_completed.add(event_id)
                completed.append(event_id)
        for event_id in meta.coalesced_event_ids:
            if event_id not in seen_coalesced:
                seen_coalesced.add(event_id)
                coalesced.append(event_id)
    running = {
        event_id for meta in metas for event_id in meta.active_event_ids if event_id not in meta.completed_event_ids
    }
    completed = [event_id for event_id in completed if event_id not in running]
    acknowledged = seen_started | seen_active | seen_completed
    coalesced = [event_id for event_id in coalesced if event_id not in acknowledged]
    return InteractionChunkMetadata(
        started_event_ids=started,
        active_event_ids=active,
        completed_event_ids=completed,
        coalesced_event_ids=coalesced,
    )

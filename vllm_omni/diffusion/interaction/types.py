# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Shared types for midway interaction handlers."""

from __future__ import annotations

import json
import math
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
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


def _clone_session_field(value: object) -> object:
    if isinstance(value, list):
        return list(value)
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, set):
        return set(value)
    if isinstance(value, deque):
        return deque(value, maxlen=value.maxlen)
    clone = getattr(value, "clone", None)
    if callable(clone) and not isinstance(value, torch.Tensor):
        return clone()
    return value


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

    def snapshot(self) -> dict[str, object]:
        """Return a shallow structural snapshot of all mutable session fields under ``lock``."""
        with self.lock:
            return {key: _clone_session_field(value) for key, value in self.__dict__.items() if key != "lock"}

    def restore(self, saved: Mapping[str, object]) -> None:
        """Restore mutable session fields from a :meth:`snapshot` dictionary under ``lock``."""
        with self.lock:
            for key in list(self.__dict__.keys()):
                if key != "lock" and key not in saved:
                    delattr(self, key)
            for key, value in saved.items():
                if key != "lock":
                    setattr(self, key, _clone_session_field(value))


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
    return InteractionChunkMetadata(
        started_event_ids=started,
        active_event_ids=active,
        completed_event_ids=completed,
        coalesced_event_ids=coalesced,
    )


@dataclass(frozen=True)
class ReferenceTimelineChange:
    """One scheduled reference-image list update starting at ``start`` seconds."""

    start: float
    images: tuple[str, ...]


def parse_reference_timeline(
    timeline: str | Path | Sequence[object],
    *,
    duration: float | None = None,
    resolve_path: Callable[[object], str] | None = None,
    max_file_bytes: int | None = None,
    max_references: int | None = None,
) -> list[ReferenceTimelineChange]:
    """Validate and normalize a reference-image timeline JSON list or file path."""
    base_dir: Path | None = None
    file_path: Path | None = None
    if isinstance(timeline, Path):
        file_path = Path(resolve_path(str(timeline))) if resolve_path is not None else timeline.resolve()
    elif isinstance(timeline, str):
        text = timeline.strip()
        if not text:
            raise ValueError("reference_timeline must be a JSON list or path to a JSON file")
        if text.startswith("["):
            try:
                raw = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError("reference_timeline is not valid timeline JSON") from exc
        else:
            file_path = Path(resolve_path(text)) if resolve_path is not None else Path(text).resolve()
    elif isinstance(timeline, (list, tuple)):
        raw = timeline
    else:
        raise ValueError("reference_timeline must be a JSON list or path to a JSON file")

    if file_path is not None:
        if not file_path.is_file():
            raise ValueError(f"reference_timeline file does not exist: {file_path}")
        try:
            if max_file_bytes is not None and file_path.stat().st_size > max_file_bytes:
                raise ValueError(f"reference_timeline file exceeds {max_file_bytes} bytes.")
        except OSError as exc:
            raise ValueError(f"reference_timeline is not valid JSON: {file_path}") from exc
        try:
            raw = json.loads(file_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"reference_timeline is not valid JSON: {file_path}") from exc
        base_dir = file_path.parent

    if not isinstance(raw, (list, tuple)):
        raise ValueError("reference_timeline must be a JSON list")

    changes: list[ReferenceTimelineChange] = []
    previous_start: float | None = None
    for index, item in enumerate(raw):
        if not isinstance(item, dict) or set(item.keys()) != {"start", "images"}:
            raise ValueError(f"reference_timeline item {index} must be an object with exact keys 'start' and 'images'")
        raw_start = item["start"]
        if isinstance(raw_start, bool) or not isinstance(raw_start, (int, float)):
            raise ValueError(f"reference_timeline item {index} start must be a number")
        start = float(raw_start)
        if not math.isfinite(start) or start < 0.0:
            raise ValueError(f"reference_timeline item {index} start must be finite and non-negative")
        if previous_start is not None and start <= previous_start:
            raise ValueError(f"reference_timeline item {index} start must be strictly increasing")
        previous_start = start

        raw_images = item["images"]
        if not isinstance(raw_images, (list, tuple)):
            raise ValueError(f"reference_timeline item {index} images must be a list of image paths")
        if max_references is not None and len(raw_images) > max_references:
            raise ValueError(f"reference_timeline item {index} accepts at most {max_references} reference images")
        resolved_images: list[str] = []
        for image_index, image_path in enumerate(raw_images):
            if resolve_path is not None:
                if not isinstance(image_path, str) or not image_path.strip():
                    raise ValueError(
                        f"reference_timeline item {index} image {image_index} must be a non-empty path string"
                    )
                candidate_str = (
                    str(base_dir / image_path)
                    if base_dir is not None and not Path(image_path).is_absolute()
                    else image_path
                )
                resolved_images.append(resolve_path(candidate_str))
            else:
                if not isinstance(image_path, (str, Path)) or not str(image_path).strip():
                    raise ValueError(
                        f"reference_timeline item {index} image {image_index} must be a non-empty path string"
                    )
                candidate = Path(image_path)
                if base_dir is not None and not candidate.is_absolute():
                    candidate = base_dir / candidate
                resolved_images.append(str(candidate.resolve()))
        changes.append(ReferenceTimelineChange(start=start, images=tuple(resolved_images)))

    if duration is not None:
        duration = float(duration)
        if not math.isfinite(duration) or duration <= 0.0:
            raise ValueError("duration must be positive")
        changes = [change for change in changes if change.start < duration]
    return changes

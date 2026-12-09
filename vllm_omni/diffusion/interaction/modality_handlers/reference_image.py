# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Reference-image interaction handler for mid-stream visual conditioning swaps."""

from __future__ import annotations

import base64
import io
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from PIL import Image, ImageOps
from typing_extensions import override

from vllm_omni.diffusion.interaction.modality_handlers.base import InteractionHandler
from vllm_omni.diffusion.interaction.types import (
    MAX_PENDING_INTERACTION_EVENTS,
    InteractionChunkMetadata,
    InteractionEvent,
    InteractionMode,
    InteractionPayload,
    InteractionSession,
)
from vllm_omni.diffusion.worker.utils import StepRequestState


@dataclass(kw_only=True)
class QueuedReferenceImageEvent(InteractionEvent):
    """Last-write-wins reference image update staged for the next chunk boundary."""

    mode: InteractionMode = "target"
    images: tuple[Image.Image, ...]
    encoded_references: Any = None


@dataclass
class ReferenceImageSession(InteractionSession):
    """Request-local reference-image session under ``state.interaction_sessions['reference_image']``."""

    pending_event: QueuedReferenceImageEvent | None = None
    coalesced_event_ids: list[str] = field(default_factory=list)
    active_event: QueuedReferenceImageEvent | None = None
    active_references: Any = None
    version: int = 0


def _decode_single_image(item: object) -> Image.Image:
    if isinstance(item, Image.Image):
        return ImageOps.exif_transpose(item)
    if isinstance(item, dict):
        data_url = item.get("data_url") or item.get("image_base64") or item.get("base64")
        if isinstance(data_url, str):
            return _decode_single_image(data_url)
        path = item.get("path") or item.get("image_path")
        if isinstance(path, str):
            return _decode_single_image(path)
        raise ValueError("reference image entry must contain data_url, image_base64, or path")
    if isinstance(item, str):
        raw = item.strip()
        if raw.startswith("data:"):
            _, _, encoded = raw.partition(",")
            raw_bytes = base64.b64decode(encoded, validate=True)
            with Image.open(io.BytesIO(raw_bytes)) as img:
                img.load()
                return ImageOps.exif_transpose(img).copy()
        path = Path(raw)
        if path.is_file():
            with Image.open(path) as img:
                img.load()
                return ImageOps.exif_transpose(img).copy()
        try:
            raw_bytes = base64.b64decode(raw, validate=True)
            with Image.open(io.BytesIO(raw_bytes)) as img:
                img.load()
                return ImageOps.exif_transpose(img).copy()
        except Exception as exc:
            raise ValueError(f"reference image must be a valid image path or base64 payload: {exc}") from exc
    raise ValueError(f"unsupported reference image entry type: {type(item).__name__}")


class ReferenceImageInteractionHandler(InteractionHandler):
    """Queue mid-stream reference image swaps and apply them at chunk boundaries."""

    modality: ClassVar[str] = "reference_image"
    lazy_initialize_session: ClassVar[bool] = True

    def __init__(
        self,
        *,
        encode_references: Callable[[Sequence[Image.Image], StepRequestState], Any] | None = None,
        min_images: int = 1,
        max_images: int = 2,
    ) -> None:
        self._encode_references = encode_references
        self._min_images = min_images
        self._max_images = max_images

    def _extract_images(self, payload: InteractionPayload) -> tuple[Image.Image, ...]:
        raw = payload.get("images")
        if raw is None:
            raw = payload.get("reference_images")
        if raw is None:
            raw = payload.get("reference_image_paths")
        if raw is None:
            raise ValueError("reference_image interaction payload must include 'images' or 'reference_images'")
        if isinstance(raw, (str, bytes, Image.Image, dict)):
            items: Sequence[object] = (raw,)
        elif isinstance(raw, Sequence):
            items = raw
        else:
            raise ValueError("reference_image payload 'images' must be a sequence")
        if not self._min_images <= len(items) <= self._max_images:
            raise ValueError(
                f"reference_image interaction requires {self._min_images} to {self._max_images} images, "
                f"got {len(items)}"
            )
        return tuple(_decode_single_image(item) for item in items)

    @override
    def validate_payload(
        self,
        state: StepRequestState,
        *,
        event_id: str,
        payload: InteractionPayload,
        transition_chunks: int | None,
    ) -> None:
        del state, event_id, transition_chunks
        self._extract_images(payload)

    @override
    def enqueue(
        self,
        state: StepRequestState,
        *,
        event_id: str,
        received_at: float,
        payload: InteractionPayload,
        transition_chunks: int | None,
    ) -> None:
        images = self._extract_images(payload)
        encoded = self._encode_references(images, state) if self._encode_references is not None else images
        session = state.interaction_sessions.get(self.modality)
        if not isinstance(session, ReferenceImageSession):
            session = ReferenceImageSession()
            state.interaction_sessions[self.modality] = session
        with session.lock:
            if session.pending_event is not None:
                if len(session.coalesced_event_ids) >= MAX_PENDING_INTERACTION_EVENTS:
                    raise RuntimeError("too many coalesced reference_image interaction events")
                session.coalesced_event_ids.append(session.pending_event.event_id)
            session.pending_event = QueuedReferenceImageEvent(
                event_id=event_id,
                received_at=received_at,
                transition_chunks=0 if transition_chunks is None else max(0, int(transition_chunks)),
                images=images,
                encoded_references=encoded,
            )

    @override
    def apply_at_chunk_boundary(
        self,
        state: StepRequestState,
        *,
        boundary_at: float,
        chunk_index: int | None = None,
        num_media_frames: int | None = None,
        fps: float | None = None,
        num_latent_frames: int | None = None,
    ) -> InteractionChunkMetadata | None:
        del chunk_index, num_media_frames, fps, num_latent_frames
        session = state.interaction_sessions.get(self.modality)
        if not isinstance(session, ReferenceImageSession):
            return None
        with session.lock:
            session.last_boundary_at = boundary_at
            pending = session.pending_event
            if pending is None:
                return None
            coalesced = list(session.coalesced_event_ids)
            session.coalesced_event_ids.clear()
            session.pending_event = None
            session.active_event = pending
            session.active_references = pending.encoded_references
            session.version += 1
            return InteractionChunkMetadata(
                started_event_ids=[pending.event_id],
                active_event_ids=[pending.event_id],
                completed_event_ids=[pending.event_id],
                coalesced_event_ids=coalesced,
            )

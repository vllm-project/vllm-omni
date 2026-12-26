# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

import torch
from PIL import Image
from typing_extensions import override

from vllm_omni.diffusion.interaction.modality_handlers.base import InteractionHandler
from vllm_omni.diffusion.interaction.modality_handlers.prompt import PromptInteractionHandler
from vllm_omni.diffusion.interaction.types import (
    MAX_PENDING_INTERACTION_EVENTS,
    InteractionChunkMetadata,
    InteractionEvent,
    InteractionMode,
    InteractionPayload,
    InteractionSession,
)
from vllm_omni.diffusion.worker.utils import StepRequestState

from .utils import MAX_AVATAR_REFERENCES


class ViduS3PromptInteractionHandler(PromptInteractionHandler):
    @classmethod
    @override
    def from_pipeline(cls, pipeline):
        handler = cls(encode_prompt=pipeline.encode_prompt, device=pipeline.device, dtype=torch.bfloat16)
        handler.task = pipeline.task
        return handler

    @override
    def validate_payload(
        self, state: StepRequestState, *, event_id: str, payload: InteractionPayload, transition_chunks: int | None
    ) -> None:
        if self.task != "avatar":
            raise ValueError("Vidu S3 Editing does not support mid-stream prompt updates")
        prompt = payload.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be non-empty")
        super().validate_payload(state, event_id=event_id, payload=payload, transition_chunks=transition_chunks)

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
        self.validate_payload(state, event_id=event_id, payload=payload, transition_chunks=transition_chunks)
        super().enqueue(state, event_id=event_id, received_at=received_at, payload=payload, transition_chunks=0)


@dataclass(kw_only=True)
class QueuedReferenceEvent(InteractionEvent):
    mode: InteractionMode = "target"
    target_latents: tuple[torch.Tensor, ...]


@dataclass
class ReferenceSession(InteractionSession):
    pending_event: QueuedReferenceEvent | None = None
    coalesced_event_ids: list[str] = field(default_factory=list)
    active_latents: tuple[torch.Tensor, ...] = ()
    version: int = 0


class ViduS3ReferenceInteractionHandler(InteractionHandler):
    modality: ClassVar[str] = "reference"
    lazy_initialize_session: ClassVar[bool] = True
    max_images: ClassVar[int | None] = MAX_AVATAR_REFERENCES

    def __init__(
        self,
        *,
        encode_references: Callable[..., tuple[torch.Tensor, ...]],
        validate_references: Callable[..., list[tuple[str | Path | Image.Image, tuple[int, int]]]],
        task: str,
        check_ar_grid: bool = True,
    ) -> None:
        self._encode_references = encode_references
        self._validate_references = validate_references
        self.task = task
        self._check_ar_grid = check_ar_grid

    @classmethod
    @override
    def from_pipeline(cls, pipeline) -> ViduS3ReferenceInteractionHandler:
        return cls(
            encode_references=pipeline.encode_avatar_references,
            validate_references=pipeline.validate_avatar_references,
            task=pipeline.task,
            check_ar_grid=bool(pipeline.od_config.step_execution),
        )

    def _validate_and_extract(
        self,
        state: StepRequestState,
        *,
        event_id: str,
        payload: InteractionPayload,
        transition_chunks: int | None,
    ) -> tuple[list[tuple[str | Path | Image.Image, tuple[int, int]]], str]:
        if self.task != "avatar":
            raise ValueError("Vidu S3 Editing does not support mid-stream reference updates")
        if not event_id:
            raise ValueError("event_id must be non-empty")
        rollout = state.extra.get("vidu_s3")
        if state.prompt_embeds is None or rollout is None:
            raise ValueError(
                "reference_update is not allowed before initial generation has started "
                f"(request_id={state.request_id!r})"
            )
        if transition_chunks is not None and (
            isinstance(transition_chunks, bool) or not isinstance(transition_chunks, int) or transition_chunks < 0
        ):
            raise ValueError("transition_chunks must be >= 0")

        session = state.interaction_sessions.get(self.modality)
        if isinstance(session, ReferenceSession):
            with session.lock:
                pending_count = len(session.coalesced_event_ids) + int(session.pending_event is not None)
                if pending_count >= MAX_PENDING_INTERACTION_EVENTS:
                    raise ValueError("too many pending reference interactions; wait for the next chunk boundary")

        unknown = set(payload.keys()) - {"reference_image_paths", "images"}
        if unknown:
            raise ValueError(f"Unsupported reference interaction keys: {', '.join(sorted(unknown))}")

        has_paths = payload.get("reference_image_paths") is not None
        has_images = payload.get("images") is not None
        if has_paths == has_images:
            raise ValueError("reference interaction requires exactly one of reference_image_paths or images")

        items: Sequence[str | Path | Image.Image]
        if has_paths:
            raw_paths = payload["reference_image_paths"]
            if not isinstance(raw_paths, (list, tuple)):
                raise ValueError("reference_image_paths must be a list of image paths")
            if len(raw_paths) > MAX_AVATAR_REFERENCES:
                raise ValueError(f"Avatar accepts at most {MAX_AVATAR_REFERENCES} reference images")
            for path in raw_paths:
                if not isinstance(path, (str, Path)) or not str(path).strip():
                    raise ValueError("reference_image_paths entries must be non-empty path strings")
            items = list(raw_paths)
        else:
            raw_images = payload["images"]
            if not isinstance(raw_images, (list, tuple)):
                raise ValueError("reference images must be a list of PIL images")
            if len(raw_images) > MAX_AVATAR_REFERENCES:
                raise ValueError(f"Avatar accepts at most {MAX_AVATAR_REFERENCES} reference images")
            for image in raw_images:
                if not isinstance(image, Image.Image):
                    raise ValueError("reference images entries must be PIL images")
            items = list(raw_images)

        resolution = rollout.resolution
        prepared = self._validate_references(items, resolution=resolution, check_ar_grid=self._check_ar_grid)
        return prepared, resolution

    @override
    def validate_payload(
        self, state: StepRequestState, *, event_id: str, payload: InteractionPayload, transition_chunks: int | None
    ) -> None:
        self._validate_and_extract(
            state,
            event_id=event_id,
            payload=payload,
            transition_chunks=transition_chunks,
        )

    @override
    def prepare_payload(
        self, state: StepRequestState, *, event_id: str, payload: InteractionPayload, transition_chunks: int | None
    ) -> tuple[list[tuple[str | Path | Image.Image, tuple[int, int]]], str]:
        return self._validate_and_extract(
            state,
            event_id=event_id,
            payload=payload,
            transition_chunks=transition_chunks,
        )

    @override
    def enqueue_prepared(
        self,
        state: StepRequestState,
        *,
        event_id: str,
        received_at: float,
        payload: InteractionPayload,
        transition_chunks: int | None,
        prepared: object,
    ) -> None:
        del payload, transition_chunks
        if not isinstance(prepared, tuple) or len(prepared) != 2:
            raise TypeError("Expected prepared Avatar reference payload tuple")
        prepared_items, resolution = prepared
        sources = [source for source, _ in prepared_items]
        target_sizes = [size for _, size in prepared_items]
        target_latents = (
            self._encode_references(
                sources,
                resolution=resolution,
                target_sizes=target_sizes,
                check_ar_grid=self._check_ar_grid,
            )
            if sources
            else ()
        )

        session = state.interaction_sessions.setdefault(self.modality, ReferenceSession())
        assert isinstance(session, ReferenceSession)
        with session.lock:
            if session.pending_event is not None:
                if session.pending_event.received_at > received_at:
                    session.coalesced_event_ids.append(event_id)
                    return
                session.coalesced_event_ids.append(session.pending_event.event_id)
            session.pending_event = QueuedReferenceEvent(
                event_id=event_id,
                received_at=received_at,
                transition_chunks=0,
                target_latents=target_latents,
            )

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
        prepared = self.prepare_payload(
            state,
            event_id=event_id,
            payload=payload,
            transition_chunks=transition_chunks,
        )
        self.enqueue_prepared(
            state,
            event_id=event_id,
            received_at=received_at,
            payload=payload,
            transition_chunks=transition_chunks,
            prepared=prepared,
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
        assert isinstance(session, ReferenceSession)

        started_event_ids: list[str] = []
        active_event_ids: list[str] = []
        completed_event_ids: list[str] = []

        with session.lock:
            session.last_boundary_at = boundary_at
            pending_event = session.pending_event
            session.pending_event = None
            coalesced_event_ids = session.coalesced_event_ids
            session.coalesced_event_ids = []

            if pending_event is not None:
                session.active_latents = pending_event.target_latents
                session.version += 1
                started_event_ids.append(pending_event.event_id)
                active_event_ids.append(pending_event.event_id)
                completed_event_ids.append(pending_event.event_id)

        return InteractionChunkMetadata(
            started_event_ids=started_event_ids,
            active_event_ids=active_event_ids,
            completed_event_ids=completed_event_ids,
            coalesced_event_ids=coalesced_event_ids,
        )

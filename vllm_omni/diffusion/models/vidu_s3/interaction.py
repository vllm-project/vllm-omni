# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Chunk-boundary inputs of a stepwise Vidu S3 rollout: prompt updates and duplex units."""

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import ClassVar

import torch
from typing_extensions import override

from vllm_omni.diffusion.interaction.modality_handlers.base import InteractionHandler
from vllm_omni.diffusion.interaction.modality_handlers.prompt import PromptInteractionHandler
from vllm_omni.diffusion.interaction.types import (
    MAX_PENDING_INTERACTION_EVENTS,
    InteractionChunkMetadata,
    InteractionPayload,
    InteractionSession,
)
from vllm_omni.diffusion.worker.utils import StepRequestState
from vllm_omni.model_executor.models.vidu_s3.duplex.config import UNIT_KEY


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
        if self.task != "avatar" and UNIT_KEY not in state.interaction_sessions:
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


@dataclass
class ViduS3UnitSession(InteractionSession):
    """Units of a duplex rollout, one per chunk in arrival order."""

    #: Unit of the chunk being rendered; ``None`` holds the request at the chunk boundary.
    current: InteractionPayload | None = None
    pending: deque[tuple[str, InteractionPayload]] = field(default_factory=deque)


class ViduS3UnitInteractionHandler(InteractionHandler):
    """Queue duplex units and hand one to each chunk.

    ``prepare_encode`` creates the session from the unit that opened the request,
    so a rollout with a planned length refuses units.
    """

    modality: ClassVar[str] = UNIT_KEY

    @override
    def validate_payload(
        self, state: StepRequestState, *, event_id: str, payload: InteractionPayload, transition_chunks: int | None
    ) -> None:
        del event_id, transition_chunks
        session = state.interaction_sessions.get(UNIT_KEY)
        if not isinstance(session, ViduS3UnitSession):
            raise ValueError("Vidu S3 units need a request that was opened with one")
        if not isinstance(payload, Mapping) or not payload:
            raise ValueError("A Vidu S3 unit must be a non-empty mapping")
        if len(session.pending) >= MAX_PENDING_INTERACTION_EVENTS:
            raise ValueError("too many pending Vidu S3 units")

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
        del received_at
        self.validate_payload(state, event_id=event_id, payload=payload, transition_chunks=transition_chunks)
        session = state.interaction_sessions[UNIT_KEY]
        assert isinstance(session, ViduS3UnitSession)
        session.pending.append((event_id, payload))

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
        session = state.interaction_sessions[UNIT_KEY]
        assert isinstance(session, ViduS3UnitSession)
        session.last_boundary_at = boundary_at
        session.current = None
        if not session.pending:
            return None
        event_id, session.current = session.pending.popleft()
        return InteractionChunkMetadata(started_event_ids=[event_id], completed_event_ids=[event_id])

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Interaction coordinator to be co-owned by a pipeline and a runner."""

from __future__ import annotations

from contextlib import ExitStack
from typing import TYPE_CHECKING

from vllm_omni.diffusion.distributed.utils import sync_world_stage_errors
from vllm_omni.diffusion.interaction.registry import STRUCTURED_HANDLER_REGISTRY
from vllm_omni.diffusion.interaction.types import (
    InteractionChunkMetadata,
    InteractionPayload,
    merge_interaction_metadata,
    synchronized_monotonic_time,
)
from vllm_omni.diffusion.models.interface import SupportsInteractionApply, supports_interaction_apply
from vllm_omni.diffusion.worker.utils import StepRequestState

if TYPE_CHECKING:
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.interaction.modality_handlers.base import InteractionHandler


class InteractionCoordinator:
    """Handles mid-way interaction inputs for one loaded pipeline.

    Request-local session state lives on ``StepRequestState.interaction_sessions``;
    this object is request-agnostic.
    """

    def __init__(
        self,
        handlers: dict[str, InteractionHandler],
        *,
        model_class_name: str | None = None,
    ) -> None:
        self._handlers = handlers
        self.model_class_name = model_class_name

    @classmethod
    def build(cls, pipeline: object, od_config: OmniDiffusionConfig) -> InteractionCoordinator:
        model_class_name = od_config.model_class_name
        handlers: dict[str, InteractionHandler] = {}

        if supports_interaction_apply(pipeline):
            for modality, handler_cls in STRUCTURED_HANDLER_REGISTRY.get(model_class_name or "", {}).items():
                handlers[modality] = handler_cls.from_pipeline(pipeline)

        return cls(handlers, model_class_name=model_class_name)

    def has_modality(self, modality: str) -> bool:
        return modality in self._handlers

    @property
    def needs_chunk_media(self) -> bool:
        """Whether any registered handler needs chunk media/latent counts + fps."""
        return any(handler.needs_chunk_media for handler in self._handlers.values())

    def get_handler(self, modality: str) -> InteractionHandler:
        handler = self._handlers.get(modality)
        if handler is None:
            raise ValueError(
                f"interaction modality {modality!r} is not supported by pipeline {self.model_class_name!r}"
            )
        return handler

    def enqueue(
        self,
        state: StepRequestState,
        *,
        modality: str,
        event_id: str,
        received_at: float,
        payload: InteractionPayload,
        transition_chunks: int | None,
    ) -> None:
        """Fan out enqueue to handlers in stable order (prompt first)."""
        handler = self.get_handler(modality)
        handler.enqueue(
            state,
            event_id=event_id,
            received_at=received_at,
            payload=payload,
            transition_chunks=transition_chunks,
        )

    def enqueue_parts(
        self,
        state: StepRequestState,
        *,
        parts: list[tuple[str, InteractionPayload]],
        event_id: str,
        received_at: float,
        transition_chunks: int | None,
    ) -> ExitStack:
        """Enqueue locally and hand rollback callbacks to the worker for its commit vote."""
        with ExitStack() as rollback:
            with sync_world_stage_errors("Interaction preparation"):
                if not parts:
                    raise ValueError("interaction event requires prompt and/or multi_modal_data")
                modalities = [modality for modality, _ in parts]
                repeated = sorted({modality for modality in modalities if modalities.count(modality) > 1})
                if repeated:
                    raise ValueError(f"interaction event carries more than one part for modality {repeated[0]!r}")

                prepared_parts = []
                for modality, payload in parts:
                    handler = self.get_handler(modality)
                    rollback.callback(handler.restore_state, state, handler.snapshot_state(state))
                    prepared = handler.prepare_payload(
                        state, event_id=event_id, payload=payload, transition_chunks=transition_chunks
                    )
                    prepared_parts.append((handler, payload, prepared))

            received_at = synchronized_monotonic_time(received_at)
            for handler, payload, prepared in prepared_parts:
                # A later track may enter a collective even if this one runs locally.
                with sync_world_stage_errors(f"Interaction {handler.modality} enqueue"):
                    handler.enqueue_prepared(
                        state,
                        event_id=event_id,
                        received_at=received_at,
                        payload=payload,
                        transition_chunks=transition_chunks,
                        prepared=prepared,
                    )
            return rollback.pop_all()

    def maybe_prepare_initial_session(
        self,
        state: StepRequestState,
        pipeline: SupportsInteractionApply,
    ) -> InteractionChunkMetadata:
        """Materialize non-lazy modality sessions before chunk 0 denoise.

        Handlers with ``lazy_initialize_session=False`` (e.g. camera) must exist
        before the first chunk even with no client enqueue.
        """
        num_media_frames: int | None = None
        fps: float | None = None
        num_latent_frames: int | None = None
        if any(
            (not handler.lazy_initialize_session) and handler.needs_chunk_media for handler in self._handlers.values()
        ):
            media = pipeline.peek_chunk_media(state)
            num_media_frames = media.num_media_frames
            fps = media.fps
            num_latent_frames = media.num_latent_frames

        context = state.interaction_boundary
        boundary_at = context.boundary_at if context is not None else synchronized_monotonic_time()
        chunk_index = state.chunk_index
        metas: list[InteractionChunkMetadata] = []
        for handler in self._handlers_in_apply_order():
            if handler.lazy_initialize_session:
                continue
            meta = handler.apply_at_chunk_boundary(
                state,
                boundary_at=boundary_at,
                chunk_index=chunk_index,
                num_media_frames=num_media_frames,
                fps=fps,
                num_latent_frames=num_latent_frames,
            )
            if meta is not None:
                metas.append(meta)
        return merge_interaction_metadata(metas)

    def apply_at_chunk_boundary(
        self,
        state: StepRequestState,
        *,
        boundary_at: float,
        chunk_index: int | None = None,
        num_media_frames: int | None = None,
        fps: float | None = None,
        num_latent_frames: int | None = None,
    ) -> InteractionChunkMetadata:
        """Fan out chunk-boundary apply to handlers in stable order (prompt first)."""
        if chunk_index is None:
            chunk_index = state.chunk_index
        if state.interaction_boundary is not None:
            boundary_at = state.interaction_boundary.boundary_at
        metas: list[InteractionChunkMetadata] = []
        for handler in self._handlers_in_apply_order():
            if handler.lazy_initialize_session and handler.modality not in state.interaction_sessions:
                # Lazy modalities skip apply until the first enqueue creates the session.
                continue
            meta = handler.apply_at_chunk_boundary(
                state,
                boundary_at=boundary_at,
                chunk_index=chunk_index,
                num_media_frames=num_media_frames,
                fps=fps,
                num_latent_frames=num_latent_frames,
            )
            if meta is not None:
                metas.append(meta)
        return merge_interaction_metadata(metas)

    def _handlers_in_apply_order(self) -> list[InteractionHandler]:
        ordered: list[InteractionHandler] = []
        if "prompt" in self._handlers:
            ordered.append(self._handlers["prompt"])
        for modality, handler in self._handlers.items():
            if modality == "prompt":
                continue
            ordered.append(handler)
        return ordered

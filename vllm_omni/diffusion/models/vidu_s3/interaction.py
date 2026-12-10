# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from collections.abc import Sequence

import torch
from PIL import Image
from typing_extensions import override

from vllm_omni.diffusion.interaction.modality_handlers.prompt import PromptInteractionHandler
from vllm_omni.diffusion.interaction.modality_handlers.reference_image import ReferenceImageInteractionHandler
from vllm_omni.diffusion.interaction.types import InteractionPayload
from vllm_omni.diffusion.worker.utils import StepRequestState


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


class ViduS3ReferenceImageInteractionHandler(ReferenceImageInteractionHandler):
    """Mid-stream reference image swap handler for Vidu S3 Editing."""

    @classmethod
    @override
    def from_pipeline(cls, pipeline):
        def _encode(images: Sequence[Image.Image], state: StepRequestState):
            return pipeline.encode_reference_images(images, state)

        handler = cls(encode_references=_encode, min_images=1, max_images=2)
        handler.task = pipeline.task
        return handler

    @override
    def validate_payload(
        self, state: StepRequestState, *, event_id: str, payload: InteractionPayload, transition_chunks: int | None
    ) -> None:
        if self.task != "editing":
            raise ValueError("Vidu S3 Avatar does not support mid-stream reference_image updates")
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
        if self.task != "editing":
            raise ValueError("Vidu S3 Avatar does not support mid-stream reference_image updates")
        super().enqueue(state, event_id=event_id, received_at=received_at, payload=payload, transition_chunks=0)

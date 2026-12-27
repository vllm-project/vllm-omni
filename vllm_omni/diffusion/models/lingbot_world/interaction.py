# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Mid-generation camera interaction for LingBot World."""

from __future__ import annotations

from collections.abc import Mapping

from typing_extensions import override

from vllm_omni.diffusion.interaction.modality_handlers.camera import SE3DeltaCameraHandler
from vllm_omni.diffusion.interaction.types import InteractionPayload
from vllm_omni.diffusion.models.lingbot_world.actions import (
    CAMERA_ACTION_SCRIPT_KEY,
    PREPROCESSED_CAMERA_ACTION_SCRIPT_KEY,
)
from vllm_omni.diffusion.models.lingbot_world.camera import (
    CAMERA_EMBEDDING_CACHE_KEY,
    CAMERA_REPLAY_CONFLICT_ERROR,
    PREPROCESSED_CAMERA_TRAJECTORY_KEY,
)
from vllm_omni.diffusion.worker.utils import StepRequestState


class LingBotCameraInteractionHandler(SE3DeltaCameraHandler):
    """SE3 camera timeline that refuses live events while a request replays its camera.

    A request that carries ``camera_action_script`` or ``action_path`` owns the
    camera for the whole rollout. A live event is refused here, before it is
    queued, so only that event fails and the replay keeps streaming.
    """

    @override
    def validate_payload(
        self,
        state: StepRequestState,
        *,
        event_id: str,
        payload: InteractionPayload,
        transition_chunks: int | None,
    ) -> None:
        replay_source = _camera_replay_source(state)
        if replay_source is not None:
            raise ValueError(CAMERA_REPLAY_CONFLICT_ERROR.format(source=replay_source))
        super().validate_payload(
            state,
            event_id=event_id,
            payload=payload,
            transition_chunks=transition_chunks,
        )


def _camera_replay_source(state: StepRequestState) -> str | None:
    """Name the request-scoped camera input this request replays, if any.

    The pre-processed sampling arguments exist from request creation; the
    step-execution copies only after ``prepare_encode``.
    """
    extra_args = getattr(state.sampling, "extra_args", None)
    if not isinstance(extra_args, Mapping):
        extra_args = {}
    if (
        extra_args.get(PREPROCESSED_CAMERA_ACTION_SCRIPT_KEY) is not None
        or state.extra.get(CAMERA_ACTION_SCRIPT_KEY) is not None
    ):
        return "camera_action_script"
    if (
        extra_args.get(PREPROCESSED_CAMERA_TRAJECTORY_KEY) is not None
        or state.extra.get(CAMERA_EMBEDDING_CACHE_KEY) is not None
    ):
        return "action_path"
    return None


__all__ = ["LingBotCameraInteractionHandler"]

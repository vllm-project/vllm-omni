# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from vllm_omni.engine.duplex.config import DuplexCapabilities
from vllm_omni.model_executor.models.vidu_s3.duplex.config import (
    AVATAR_CHUNK_PERIOD_MS,
    EDITING_CHUNK_PERIOD_MS,
)


def vidu_s3_capabilities(*, task: str, max_sessions: int = 1) -> DuplexCapabilities:
    """What a Vidu S3 session advertises in ``session.created``.

    Vidu S3 is input-clocked video generation: every client unit (0.5 s of
    speech for Avatar; one camera frame, then four at a time for Editing)
    renders one video chunk, sent as ``response.output_audio.delta`` with the frames in ``video``. The
    model never decides to listen or speak and has no text output, so there are
    no commits, no barge-in and no chat completions. Reference images arrive as
    ``input_image`` conversation items; the prompt is the session instructions.
    """
    avatar = task == "avatar"
    supports_multi_session = max_sessions > 1
    return DuplexCapabilities(
        supported_output_modalities=frozenset({"audio", "video"}),
        default_output_modalities=("audio",),
        supports_model_native_turn_policy=True,
        supports_external_turn_signal=False,
        supports_client_commit=False,
        supports_barge_in=False,
        supports_playback_ack=True,
        supports_input_append=True,
        supports_replace_latest_chunk=False,
        supports_reencode_context=False,
        supports_rollback_to_checkpoint=False,
        supports_turn_commit_only=False,
        supports_model_internal_state=True,
        supports_stage_resumption=True,
        supports_core_resumable_request=True,
        supports_stage_connector_handoff=False,
        supports_independent_io_streams=True,
        supports_realtime_endpoint=True,
        supports_multi_session=supports_multi_session,
        supports_multi_session_same_replica=False,
        supports_session_lease=True,
        supports_session_resume=False,
        session_admission_mode="engine_managed",
        supports_audio_truncate=False,
        supports_chat_completions=False,
        requires_model_runner_kv=True,
        requires_native_stage_role=False,
        # Avatar is driven by speech only; Editing by camera frames only.
        required_input_modalities=frozenset({"audio"}) if avatar else frozenset({"video"}),
        optional_input_modalities=frozenset(),
        supports_image_input=True,
        adapter_patterns=["diffusion_stream"],
        signal_sources=["client_event"],
        stage_handoff_transport=None,
        chunk_period_ms=AVATAR_CHUNK_PERIOD_MS if avatar else EDITING_CHUNK_PERIOD_MS,
        target_barge_in_latency_ms=None,
    )


__all__ = ["vidu_s3_capabilities"]

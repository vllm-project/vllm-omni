# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from vllm_omni.engine.duplex.config import DuplexCapabilities

from .input import CHUNK_PERIOD_MS


def magenta_realtime_3_capabilities(*, max_sessions: int) -> DuplexCapabilities:
    multi = max_sessions > 1
    return DuplexCapabilities(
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
        supports_multi_session=multi,
        supports_multi_session_same_replica=multi,
        supports_session_lease=True,
        supports_session_resume=False,
        session_admission_mode="engine_managed",
        supports_audio_truncate=False,
        supports_chat_completions=False,
        required_input_modalities=frozenset({"audio"}),
        optional_input_modalities=frozenset(),
        supported_output_modalities=frozenset({"audio"}),
        default_output_modalities=("audio",),
        requires_model_runner_kv=False,
        requires_native_stage_role=True,
        adapter_patterns=["scheduler_data_plane"],
        signal_sources=["model_native", "client_event"],
        stage_handoff_transport=None,
        chunk_period_ms=CHUNK_PERIOD_MS,
        target_barge_in_latency_ms=None,
    )


__all__ = ["magenta_realtime_3_capabilities"]

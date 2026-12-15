# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniCPM-o 4.5 pipeline topology (frozen).

Stage 0: Thinker — multimodal understanding + text generation.
Stage 1: Talker  — MiniCPMTTS, emits codec tokens.
Stage 2: Code2Wav — codec tokens to the final audio waveform.

The thinker -> talker bridge uses ``llm2tts``. The talker -> Code2Wav bridge
streams request-routed codec chunks.

``minicpmo_4_5_thinker_only`` keeps only Stage 0. A deploy config selects it
through its ``pipeline`` key; checkpoint auto-detection keeps the full pipeline.
"""

import dataclasses

from vllm_omni.config.live_session import LiveSessionConfig
from vllm_omni.config.stage_config import (
    PipelineConfig,
    StageExecutionType,
    StagePipelineConfig,
)
from vllm_omni.model_executor.models.minicpmo_4_5.config import MINICPMO_NPU_AR_WORKER

_PROC = "vllm_omni.model_executor.stage_input_processors.minicpmo_4_5_omni"
_DEPLOY_CONFIG_KEY_ALIASES = {
    "enable_per_request_rope": "per_request_rope",
    "minicpmo_request_rope": "per_request_rope",
    "minicpmo_resampler_max_frames": "vision_resampler_max_frames",
    "minicpmo_talker_refill_coalesce": "coalesce_kstep_refill",
    "minicpmo_talker_wide_graph_capacity": "wide_decode_graph_max_context",
    "minicpmo_code2wav_sync_primary": "code2wav_primary_sync_scheduling",
}
_STAGE_DEPLOY_CONFIG_KEY_ALIASES = {
    1: {"minicpmo_talker_replica_route": "replica_routing_policy"},
    2: {"minicpmo_vocoder_replica_route": "replica_routing_policy"},
}
_SCHEDULER_WINDOW_POLICY = (
    "vllm_omni.model_executor.models.minicpmo_4_5.duplex.window_kv.MiniCPMO45SchedulerWindowPolicy"
)
MINICPMO45_REFERENCE_AUDIO_KEY = "_minicpmo45_reference_audio"
_CODEC_EOS_TOKEN_ID = 6561  # tts_config.num_audio_tokens - 1


def _talker_stop_token_ids() -> list[int]:
    """Stage 1's default stop id: the codec EOS of the one-frame head.

    The deploy config that arms the multi-frame decode (stage 1's
    ``speculative_config``, under ``platforms.npu``) collapses the vLLM-level
    head to the two-wide continue/stop row, where the codec EOS can never
    appear; that same config adds the stop marker (1) through its
    ``default_sampling_params``, and ``merge_sampling_constraints`` unions both
    lists. The marker therefore travels with the block that needs it, and this
    default covers every deployment without one.

    A deployment that keeps the marker here instead ends every one-frame
    request on the first ordinary codec id 1.
    """
    return [_CODEC_EOS_TOKEN_ID]


MINICPMO_4_5_PIPELINE = PipelineConfig(
    model_type="minicpmo_4_5",
    default_deploy_config_name="minicpmo_4_5.yaml",
    model_arch="MiniCPMO45OmniForConditionalGeneration",
    deploy_config_key_aliases=_DEPLOY_CONFIG_KEY_ALIASES,
    stage_deploy_config_key_aliases=_STAGE_DEPLOY_CONFIG_KEY_ALIASES,
    duplex_plugin="vllm_omni.model_executor.models.minicpmo_4_5.duplex.plugin.MiniCPMO45DuplexPlugin",
    live_session_config=LiveSessionConfig(
        live_session_processor=(
            "vllm_omni.model_executor.models.minicpmo_4_5.live.processor:MiniCPMO45LiveSessionProcessor"
        ),
        logits_processor={
            0: "vllm_omni.model_executor.models.minicpmo_4_5.live.logits_processor:MiniCPMOLiveLogitsProcessor"
        },
    ),
    # MiniCPM-o 4.5's HF config.json reports `model_type="minicpmo"` and
    # `architectures=["MiniCPMO"]` — both shared verbatim with older MiniCPM-o
    # 1.0 / 2.6 checkpoints. The only field distinguishing the generations is
    # the top-level ``version`` string, so we register both the shared
    # ``MiniCPMO`` arch (for auto-detection) and the 4.5-specific arch (for
    # repos that opt into the explicit name later), then pin the routing to
    # 4.5 via ``hf_config_predicate``. Without the predicate, loading a 2.6
    # checkpoint would also intersect ``["MiniCPMO"]`` here and get routed
    # into the 4.5 pipeline, which would then fail at load time.
    hf_architectures=("MiniCPMO", "MiniCPMO45OmniForConditionalGeneration"),
    hf_config_predicate=lambda c: str(getattr(c, "version", "")) == "4.5" and getattr(c, "vocab_size", None) != 151749,
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="llm",
            worker_cls_by_platform={"npu": MINICPMO_NPU_AR_WORKER},
            execution_type=StageExecutionType.LLM_AR,
            input_sources=(),
            final_output=True,
            final_output_type="text",
            owns_tokenizer=True,
            scheduler_window_policy=_SCHEDULER_WINDOW_POLICY,
            requires_multimodal_data=True,
            engine_output_type="latent",
            supports_native_mrv2_data_plane=True,
            supports_duplex_mrv2=True,
            sampling_constraints={
                "detokenize": True,
                # The llm2tts bridge discards this boundary and every row
                # after it, so stop Stage 0 as soon as either valid
                # MiniCPM-o 4.5 turn terminator is sampled.
                "stop_token_ids": [151704, 151645],
            },
        ),
        StagePipelineConfig(
            stage_id=1,
            model_stage="tts",
            worker_cls_by_platform={"npu": MINICPMO_NPU_AR_WORKER},
            execution_type=StageExecutionType.LLM_AR,
            input_sources=(0,),
            hf_config_name="tts_config",
            engine_output_type="latent",
            custom_process_input_func=f"{_PROC}.llm2tts",
            custom_process_next_stage_input_func=f"{_PROC}.tts2code2wav_full_payload",
            async_chunk_process_next_stage_input_func=f"{_PROC}.tts2code2wav_async_chunk",
            supports_native_mrv2_data_plane=True,
            supports_duplex_mrv2=True,
            sampling_constraints={
                "detokenize": False,
                # The stop id has to be one the vLLM-level head can actually
                # emit, and that head changes shape when the K-frame loop is
                # armed -- see _talker_stop_token_ids.
                "stop_token_ids": _talker_stop_token_ids(),
            },
        ),
        StagePipelineConfig(
            stage_id=2,
            model_stage="code2wav",
            execution_type=StageExecutionType.LLM_GENERATION,
            input_sources=(1,),
            final_output=True,
            final_output_type="audio",
            engine_output_type="audio",
            model_arch="MiniCPMO45Code2Wav",
            retains_state_across_chunks=True,
            supports_native_mrv2_data_plane=True,
            supports_duplex_mrv2=True,
            sync_process_input_func=f"{_PROC}.tts2code2wav_token_only",
            # Sends the reference audio with the async-chunk placeholder so
            # Code2Wav can prepare it while it waits for chunk 0.
            async_chunk_prewarm_payload_func=f"{_PROC}.code2wav_prewarm_payload",
            sampling_constraints={"detokenize": True},
            requires_full_payload_input=True,
        ),
    ),
)

MINICPMO_4_5_THINKER_ONLY_PIPELINE = PipelineConfig(
    model_type="minicpmo_4_5_thinker_only",
    default_deploy_config_name="minicpmo_4_5_duplex_thinker_only.yaml",
    model_arch="MiniCPMO45OmniForConditionalGeneration",
    deploy_config_key_aliases=_DEPLOY_CONFIG_KEY_ALIASES,
    duplex_plugin="vllm_omni.model_executor.models.minicpmo_4_5.duplex.plugin.MiniCPMO45DuplexPlugin",
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="llm",
            worker_cls_by_platform={"npu": MINICPMO_NPU_AR_WORKER},
            execution_type=StageExecutionType.LLM_AR,
            input_sources=(),
            final_output=True,
            final_output_type="text",
            owns_tokenizer=True,
            scheduler_window_policy=_SCHEDULER_WINDOW_POLICY,
            requires_multimodal_data=True,
            engine_output_type="latent",
            supports_native_mrv2_data_plane=True,
            supports_duplex_mrv2=True,
            sampling_constraints={
                "detokenize": True,
                # The native duplex decoder continues through the checkpoint's EOS tokens.
                "ignore_eos": True,
                "stop_token_ids": [151705, 151718, 151721],
            },
        ),
    ),
)


# Opt-in turn profile (minicpmo_4_5_turn_chunked.yaml): the Talker starts on
# the first block of reply tokens, as HF ``streaming_generate`` does, instead
# of the whole reply when the Thinker finishes.
MINICPMO_4_5_TURN_CHUNKED_PIPELINE = dataclasses.replace(
    MINICPMO_4_5_PIPELINE,
    model_type="minicpmo_4_5_turn_chunked",
    default_deploy_config_name="minicpmo_4_5_turn_chunked.yaml",
    # Selected by the deploy profile only, for turn serving; architecture
    # inference and native duplex keep the default pipeline.
    duplex_plugin=None,
    hf_architectures=(),
    hf_config_predicate=None,
    stages=(
        MINICPMO_4_5_PIPELINE.stages[0],
        dataclasses.replace(
            MINICPMO_4_5_PIPELINE.stages[1],
            custom_process_input_func=f"{_PROC}.llm2tts_chunked",
            # After a block is appended the request carries only its newest
            # condition, so a replay from zero would rebuild the earlier
            # conditions and codes as placeholders.
            recompute_preemption="fail",
        ),
        *MINICPMO_4_5_PIPELINE.stages[2:],
    ),
)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Qwen3-Omni-MoE pipeline topology (frozen).

Stage 0: Thinker — multimodal understanding + text generation
Stage 1: Talker  — text embeddings → RVQ codec codes
Stage 2: Code2Wav — RVQ codes → audio waveform
"""

from dataclasses import replace

from transformers import AutoConfig, Qwen3OmniMoeConfig, Qwen3OmniMoeThinkerConfig
from vllm.logger import init_logger

from vllm_omni.config.endpoint_policy import EndpointRestriction, OmniServingCapability
from vllm_omni.config.stage_config import (
    PipelineConfig,
    StageExecutionType,
    StagePipelineConfig,
    pipeline_cfg_resolver,
)

_PROC = "vllm_omni.model_executor.stage_input_processors.qwen3_omni"

logger = init_logger(__name__)

QWEN3_OMNI_PIPELINE = PipelineConfig(
    model_type="qwen3_omni_moe",
    default_session_mode="turn",
    duplex_plugin="vllm_omni.model_executor.models.qwen3_omni.duplex.plugin.Qwen3OmniDuplexPlugin",
    default_deploy_config_name="qwen3_omni_moe.yaml",
    model_arch="Qwen3OmniMoeForConditionalGeneration",
    endpoint_restrictions=(
        EndpointRestriction(
            OmniServingCapability.COMPLETIONS,
            "Qwen3-Omni requires chat template structure for thinker-talker handoff. Use /v1/chat/completions instead.",
        ),
    ),
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="thinker",
            execution_type=StageExecutionType.LLM_AR,
            input_sources=(),
            final_output=True,
            final_output_type="text",
            owns_tokenizer=True,
            requires_multimodal_data=True,
            hf_config_name="thinker_config",
            engine_output_type="latent",
            custom_process_next_stage_input_func=(f"{_PROC}.thinker2talker_full_payload"),
            async_chunk_process_next_stage_input_func=(f"{_PROC}.thinker2talker_async_chunk"),
            # Takes effect only when the deploy selects model_runner v2 for this stage.
            # Duplex commits each utterance as a fresh request, so the turn-mode
            # native data plane also serves duplex. Resumable DFlash speech
            # acknowledges each segment before publishing to that plane.
            supports_native_mrv2_data_plane=True,
            supports_duplex_mrv2=True,
            sampling_constraints={"detokenize": True},
        ),
        StagePipelineConfig(
            stage_id=1,
            model_stage="talker",
            execution_type=StageExecutionType.LLM_AR,
            input_sources=(0,),
            hf_config_name="talker_config",
            engine_output_type="latent",
            sync_process_input_func=f"{_PROC}.thinker2talker_token_only",
            custom_process_next_stage_input_func=(f"{_PROC}.talker2code2wav_full_payload"),
            async_chunk_process_next_stage_input_func=(f"{_PROC}.talker2code2wav_async_chunk"),
            # Each stage can use MRv2 when its deploy selects model_runner v2.
            supports_native_mrv2_data_plane=True,
            supports_duplex_mrv2=True,
            sampling_constraints={
                "detokenize": False,
                "stop_token_ids": [2150],
            },
            requires_full_payload_input=True,
            # A decode step feeds the code predictor's summed embedding plus the
            # thinker's text_step into PagedAttention, but only the layer-0
            # codec id enters the token stream. Replaying the prompt after a
            # preemption cannot rebuild layers 1..7 or last_talker_hidden, so
            # fail the request instead of resuming it from frame 0.
            recompute_preemption="fail",
        ),
        StagePipelineConfig(
            stage_id=2,
            model_stage="code2wav",
            execution_type=StageExecutionType.LLM_GENERATION,
            input_sources=(1,),
            final_output=True,
            final_output_type="audio",
            hf_config_name="thinker_config",
            engine_output_type="audio",
            supports_native_mrv2_data_plane=True,
            supports_duplex_mrv2=True,
            sampling_constraints={"detokenize": True},
            requires_full_payload_input=True,
        ),
    ),
)

QWEN3_OMNI_RESUMABLE_PIPELINE = replace(
    QWEN3_OMNI_PIPELINE,
    model_type="qwen3_omni_moe_resumable",
    # Scheduler-owned chunk publication confirms the segment boundary before
    # forwarding Thinker's committed tokens and Talker's codec frames.
    stages=tuple(replace(stage, supports_native_mrv2_data_plane=False) for stage in QWEN3_OMNI_PIPELINE.stages),
)

QWEN3_OMNI_THINKER_ONLY_PIPELINE = PipelineConfig(
    model_type="qwen3_omni_moe_thinker_only",
    model_arch="Qwen3OmniMoeForConditionalGeneration",
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="thinker",
            execution_type=StageExecutionType.LLM_AR,
            input_sources=(),
            final_output=True,
            final_output_type="text",
            owns_tokenizer=True,
            requires_multimodal_data=True,
            hf_config_name="thinker_config",
            engine_output_type="text",
            sampling_constraints={"detokenize": True},
        ),
    ),
)


@pipeline_cfg_resolver(config_type=(Qwen3OmniMoeConfig, Qwen3OmniMoeThinkerConfig))
def resolve_qwen3_omni_pipeline(
    hf_config: Qwen3OmniMoeConfig | Qwen3OmniMoeThinkerConfig,
) -> PipelineConfig:
    """Select the right pipeline variant based on the HF config, since some variants,
    e.g., Qwen3-Omni-30B-A3B-Captioner, are thinker only.

    By default, we load the full pipeline, as this is the common case.
    """
    if isinstance(hf_config, Qwen3OmniMoeThinkerConfig):
        # Post-eff4de9be3, upstream get_config unwraps _THINKER_MODEL_TYPES
        # checkpoints, so this resolver receives the bare thinker config,
        # which carries neither enable_audio_output nor talker_config.
        # Reload the top-level checkpoint config — the same reload
        # OmniStageConfig.draw_hf_text_config performs — to read the variant
        # signal; on failure keep the documented full-pipeline default.
        name_or_path = getattr(hf_config, "name_or_path", None)
        top_config = None
        if name_or_path:
            try:
                top_config = AutoConfig.from_pretrained(name_or_path)
            except Exception as e:
                logger.debug(f"Failed to reload top-level config from {name_or_path}: {e}")
        if top_config is not None:
            hf_config = top_config
    # If we have a config and it explicitly disabled audio input, load thinker only
    if not getattr(hf_config, "enable_audio_output", True):
        return QWEN3_OMNI_THINKER_ONLY_PIPELINE
    return QWEN3_OMNI_PIPELINE

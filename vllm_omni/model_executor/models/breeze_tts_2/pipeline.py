# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from vllm_omni.config.endpoint_policy import speech_only_endpoint_restrictions
from vllm_omni.config.stage_config import PipelineConfig, StageExecutionType, StagePipelineConfig

BREEZE_TTS_2_PIPELINE = PipelineConfig(
    model_type="breeze",
    endpoint_restrictions=speech_only_endpoint_restrictions("Breeze-TTS-2"),
    model_arch="BreezeForConditionalGeneration",
    default_deploy_config_name="breeze_tts_2.yaml",
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="breeze_tts_2",
            execution_type=StageExecutionType.LLM_AR,
            supports_native_mrv2_data_plane=True,
            input_sources=(),
            owns_tokenizer=True,
            engine_output_type="latent",
            scheduler_cls="vllm_omni.core.sched.omni_cfg_ar_scheduler.OmniCFGARScheduler",
            prompt_expand_func="vllm_omni.model_executor.stage_input_processors.breeze_tts_2.expand_cfg_prompts",
            async_chunk_process_next_stage_input_func=(
                "vllm_omni.model_executor.stage_input_processors.breeze_tts_2.talker2code2wav_async_chunk"
            ),
            # INFERENG-12000: kept literal — 2051 is the audio vocab-size
            # boundary (audio_vocab_size), not an eos; the config's
            # eos_token_id (1) is unrelated and ignore_eos is set.
            sampling_constraints={"detokenize": False, "stop_token_ids": [2051], "ignore_eos": True, "min_tokens": 0},
        ),
        StagePipelineConfig(
            stage_id=1,
            model_stage="breeze_tts_2_codec",
            model_arch="BreezeCode2Wav",
            execution_type=StageExecutionType.LLM_GENERATION,
            supports_native_mrv2_data_plane=True,
            input_sources=(0,),
            final_output=True,
            final_output_type="audio",
            engine_output_type="audio",
            retains_state_across_chunks=True,
            sampling_constraints={"detokenize": True},
        ),
    ),
)

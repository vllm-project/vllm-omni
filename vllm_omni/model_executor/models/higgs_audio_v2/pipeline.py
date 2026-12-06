# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""higgs-audio v2 pipeline: Talker (text -> 8-codebook codec) -> Code2Wav (codec -> 24 kHz PCM)."""

from vllm_omni.config.stage_config import (
    LazyCfgValue,
    PipelineConfig,
    StageExecutionType,
    StagePipelineConfig,
)

_PROC = "vllm_omni.model_executor.stage_input_processors.higgs_audio_v2"

HIGGS_AUDIO_V2_PIPELINE = PipelineConfig(
    model_type="higgs_audio_v2",
    default_deploy_config_name="higgs_audio_v2.yaml",
    model_arch="HiggsAudioV2ForConditionalGeneration",
    hf_architectures=("HiggsAudioV2ForConditionalGeneration",),
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="higgs_audio_v2",
            execution_type=StageExecutionType.LLM_AR,
            supports_native_mrv2_data_plane=True,
            input_sources=(),
            owns_tokenizer=True,
            engine_output_type="latent",
            async_chunk_process_next_stage_input_func=(f"{_PROC}.talker2code2wav_async_chunk"),
            sampling_constraints={
                "detokenize": False,
                # Two stop signals for Stage-0:
                #   * eos_token_id = 128009: declared by the checkpoint config
                #     (bosonai/higgs-audio-v2-generation-3B-base), resolved per
                #     checkpoint via LazyCfgValue.
                #   * 128012 = audio eos, forced by the talker's
                #     _apply_audio_mode_bias at audio-ramp completion; matches
                #     upstream HiggsAudioModel._sample_audio_tokens override.
                #     INFERENG-12000: kept literal — AutoConfig loads the
                #     *native* transformers HiggsAudioV2Config for this
                #     model_type, and that class declares no
                #     audio_eos_token_id.
                "stop_token_ids": [LazyCfgValue("eos_token_id"), 128012],
            },
            # Audio-code history is folded into decode embeddings and cannot
            # be reconstructed by replaying only the text-token prefix.
            recompute_preemption="fail",
        ),
        StagePipelineConfig(
            stage_id=1,
            model_stage="code2wav",
            execution_type=StageExecutionType.LLM_GENERATION,
            supports_native_mrv2_data_plane=True,
            input_sources=(0,),
            final_output=True,
            final_output_type="audio",
            engine_output_type="audio",
            model_arch="HiggsAudioV2Code2WavForConditionalGeneration",
            sync_process_input_func=f"{_PROC}.talker2code2wav",
            sampling_constraints={"detokenize": True},
        ),
    ),
)

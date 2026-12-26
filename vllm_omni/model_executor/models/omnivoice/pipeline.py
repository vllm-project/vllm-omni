# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""OmniVoice pipeline topology (frozen).

Single-stage diffusion model for text-to-speech.
Stage 0: DiT — text → iterative unmasking → codebook tokens → DAC decode → 24kHz audio

Reverb-TTS, a pruned and CFG-distilled OmniVoice, runs the same topology with
its own pipeline class and deploy config.
"""

from dataclasses import replace

from transformers import PretrainedConfig

from vllm_omni.config.stage_config import (
    PipelineConfig,
    StageExecutionType,
    StagePipelineConfig,
)

OMNIVOICE_PIPELINE = PipelineConfig(
    model_type="omnivoice",
    default_deploy_config_name="omnivoice.yaml",
    model_arch="OmniVoicePipeline",
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="dit",
            execution_type=StageExecutionType.DIFFUSION,
            input_sources=(),
            final_output=True,
            final_output_type="audio",
            owns_tokenizer=False,
            requires_multimodal_data=False,
            engine_output_type="audio",
        ),
    ),
)

REVERB_PIPELINE = replace(
    OMNIVOICE_PIPELINE,
    model_type="reverb_tts",
    default_deploy_config_name="reverb_tts.yaml",
    model_arch="ReverbPipeline",
)


def resolve_omnivoice_pipeline(hf_config: PretrainedConfig | None = None) -> PipelineConfig | None:
    """OmniVoice, or Reverb-TTS for a checkpoint that declares the ``ReverbModel`` architecture.

    Reverb-TTS checkpoints keep ``model_type: omnivoice`` in their config.json.
    Another model's config resolves to None.
    """
    from vllm_omni.transformers_utils.configs.omnivoice import OmniVoiceConfig

    if hf_config is None:
        return OMNIVOICE_PIPELINE
    if not isinstance(hf_config, OmniVoiceConfig):
        return None
    return REVERB_PIPELINE if "ReverbModel" in (hf_config.architectures or ()) else OMNIVOICE_PIPELINE

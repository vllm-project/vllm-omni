# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Qwen3-TTS pipeline: Talker (text → RVQ codec) → Code2Wav (codec → audio).

Chunked vs end-to-end mode is dispatched from ``deploy.async_chunk``.
"""

from dataclasses import replace

from transformers import PretrainedConfig

from vllm_omni.config.endpoint_policy import speech_only_endpoint_restrictions
from vllm_omni.config.stage_config import (
    DeployConfig,
    PipelineConfig,
    StageExecutionType,
    StagePipelineConfig,
)
from vllm_omni.outputs.output_modality import (
    TensorAccumulationStrategy,
    register_key_accumulation_strategy,
)

_PROC = "vllm_omni.model_executor.stage_input_processors.qwen3_tts"

# The talker's codec-frame keys are not waveform chunks, so they must not go
# through the AUDIO modality's waveform-tuned default (CONCAT_LAST) whenever
# a stage carrying them consolidates its output under that modality (e.g. an
# AUDIO-typed final stage that forwards them directly instead of routing
# through code2wav): ``codes.audio`` grows one row per decode step along
# dim 0, and ``codes.ref`` re-emits the constant reference-context matrix
# unchanged at every step.
register_key_accumulation_strategy("codes.audio", TensorAccumulationStrategy.CONCAT_DIM0)
register_key_accumulation_strategy("codes.ref", TensorAccumulationStrategy.REPLACE)
# code2wav's client key for the frames it decoded: [frames, codebooks] per step.
register_key_accumulation_strategy("codec_frames", TensorAccumulationStrategy.CONCAT_DIM0)

QWEN3_TTS_PIPELINE = PipelineConfig(
    model_type="qwen3_tts",
    endpoint_restrictions=speech_only_endpoint_restrictions("Qwen3-TTS"),
    default_deploy_config_name="qwen3_tts.yaml",
    # Pipeline-level default; the code2wav stage overrides per-stage below.
    model_arch="Qwen3TTSTalkerForConditionalGeneration",
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="qwen3_tts",
            execution_type=StageExecutionType.LLM_AR,
            input_sources=(),
            owns_tokenizer=True,
            engine_output_type="latent",
            prompt_transform_func="vllm_omni.model_executor.models.qwen3_tts.prompt_checks.check_tts_prompt",
            async_chunk_process_next_stage_input_func=(f"{_PROC}.talker2code2wav_async_chunk"),
            supports_native_mrv2_data_plane=True,
            custom_process_next_stage_input_func=f"{_PROC}.talker2code2wav_full_payload",
            sampling_constraints={
                "detokenize": False,
                "stop_token_ids": [2150],
            },
            # talker_mtp sums the residual codebook embeddings and adds
            # text_step; neither is in the token stream (vllm-project/vllm-omni#6179).
            recompute_preemption="fail",
        ),
        StagePipelineConfig(
            stage_id=1,
            model_stage="code2wav",
            execution_type=StageExecutionType.LLM_GENERATION,
            input_sources=(0,),
            final_output=True,
            final_output_type="audio",
            engine_output_type="audio",
            model_arch="Qwen3TTSCode2Wav",
            supports_native_mrv2_data_plane=True,
            # ``sync_process_input_func`` is the only input-proc override for
            # this stage in sync (non-async-chunk) mode: a length-only
            # ``_token_only`` placeholder.  The bulk codec payload itself
            # ships via the worker connector from stage 0's
            # ``talker2code2wav_full_payload`` producer.  Under async_chunk
            # mode no pre-stage processing is needed -- chunks deliver
            # directly to the consumer.
            sync_process_input_func=f"{_PROC}.talker2code2wav_token_only",
            sampling_constraints={"detokenize": True},
            extras={"tts_args": {"max_instructions_length": 500}},
            requires_full_payload_input=True,
        ),
    ),
)


# Single-stage variant: the Talker decodes each frame with the stateful
# streaming codec decoder and emits PCM as the final output (enable with the
# ``talker_stream_decode`` model option). No Code2Wav stage, no connector.
QWEN3_TTS_FUSED_PIPELINE = PipelineConfig(
    model_type="qwen3_tts_fused",
    endpoint_restrictions=speech_only_endpoint_restrictions("Qwen3-TTS"),
    default_deploy_config_name="qwen3_tts_fused_single_gpu.yaml",
    single_stage_async_chunk=True,
    model_arch="Qwen3TTSTalkerForConditionalGeneration",
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="qwen3_tts",
            execution_type=StageExecutionType.LLM_AR,
            input_sources=(),
            owns_tokenizer=True,
            prompt_transform_func="vllm_omni.model_executor.models.qwen3_tts.prompt_checks.check_tts_prompt",
            final_output=True,
            final_output_type="audio",
            # The API output processor tags ``model_outputs`` by this modality.
            engine_output_type="audio",
            supports_running_prefix_cache_reset=False,
            supports_native_mrv2_data_plane=True,
            sampling_constraints={
                "detokenize": False,
                "stop_token_ids": [2150],
            },
            # talker_mtp sums the residual codebook embeddings and adds
            # text_step; neither is in the token stream (vllm-project/vllm-omni#6179).
            recompute_preemption="fail",
        ),
    ),
)


_QWEN3_TTS_CUDA_DEFAULT_PIPELINE = replace(
    QWEN3_TTS_FUSED_PIPELINE,
    model_type="qwen3_tts",
)


# Minimum total GPU memory required to auto-select the single-stage fused
# profile at its shipped ``gpu_memory_utilization: 0.5`` and ``max_num_seqs: 128``
# (~11.8 GiB non-KV footprint for weights, projected text table, MTP graphs and
# 128-slot streaming codec graphs, which leaves no KV budget on 24 GiB cards).
_FUSED_DEFAULT_MIN_MEMORY_BYTES = 32 * 1024**3


def _truthy_option(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return False


def deploy_config_requests_stream_decode(deploy_config: DeployConfig) -> bool:
    """Return True when stage 0 of an explicit deploy config opts into ``talker_stream_decode``."""
    for stage in deploy_config.stages:
        if stage.stage_id != 0:
            continue
        extra = stage.engine_extras.get("additional_config")
        if isinstance(extra, dict) and _truthy_option(extra.get("talker_stream_decode")):
            return True
    if isinstance(deploy_config.platforms, dict):
        cuda_override = deploy_config.platforms.get("cuda")
        if isinstance(cuda_override, dict):
            for stage in cuda_override.get("stages") or ():
                if isinstance(stage, dict) and stage.get("stage_id") == 0:
                    extra = stage.get("additional_config")
                    if isinstance(extra, dict) and _truthy_option(extra.get("talker_stream_decode")):
                        return True
    return False


def resolve_qwen3_tts_pipeline(hf_config: PretrainedConfig | None = None) -> PipelineConfig | None:
    """Default to the single-stage fused pipeline on >= 32 GiB CUDA GPUs, keeping two-stage elsewhere.

    Queries total device memory via NVML without initializing CUDA in the parent
    process, following :func:`resolve_cosyvoice3_pipeline`. Explicit
    ``--deploy-config`` paths still take precedence over this default.
    """
    from vllm.platforms import current_platform

    from vllm_omni.platforms import current_omni_platform

    if hf_config is not None and getattr(hf_config, "model_type", None) != "qwen3_tts":
        return None
    if current_omni_platform.is_cuda():
        try:
            total_mem = current_platform.get_device_total_memory()
        except Exception:
            total_mem = 0
        if total_mem >= _FUSED_DEFAULT_MIN_MEMORY_BYTES:
            return _QWEN3_TTS_CUDA_DEFAULT_PIPELINE
    return QWEN3_TTS_PIPELINE

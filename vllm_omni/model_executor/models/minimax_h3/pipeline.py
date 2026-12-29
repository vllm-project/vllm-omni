# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from collections.abc import Collection
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vllm_omni.config.omni_config import StageConfigType
    from vllm_omni.config.stage_config import StageConfig

from vllm_omni.config.stage_config import (
    PipelineConfig,
    StageExecutionType,
    StagePipelineConfig,
)

_PROCESSOR = "vllm_omni.model_executor.stage_input_processors.minimax_h3"
_CHECKPOINT = "vllm_omni.model_executor.models.minimax_h3.checkpoint"
_DIFFUSION_PIPELINE = "vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3"
_DECODER_PIPELINE = "vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_decoder"

MINIMAX_H3_PIPELINE = PipelineConfig(
    model_type="minimax_h3_disaggregated",
    default_deploy_config_name="minimax_h3_disaggregated.yaml",
    startup_lora_stage_id=1,
    stage_cli_aliases={"text_encoder_tp_size": (0, "tensor_parallel_size")},
    model_arch="MiniMaxH3Encoder",
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="encoder",
            execution_type=StageExecutionType.LLM_AR,
            input_sources=(),
            owns_tokenizer=True,
            requires_multimodal_data=True,
            model_arch="MiniMaxH3Encoder",
            supports_native_mrv2_data_plane=True,
            engine_output_type="latent",
            prompt_transform_func=f"{_PROCESSOR}.prepare_encoder_prompt",
            custom_process_next_stage_input_func=f"{_PROCESSOR}.encoder2diffusion_full_payload",
            sampling_constraints={
                "max_tokens": 1,
                "temperature": 0.0,
                "detokenize": False,
            },
            model_path_resolver=f"{_CHECKPOINT}.resolve_minimax_h3_model_root",
        ),
        StagePipelineConfig(
            stage_id=1,
            model_stage="dit",
            execution_type=StageExecutionType.DIFFUSION,
            input_sources=(0,),
            final_output=True,
            final_output_type="video",
            requires_multimodal_data=False,
            model_arch="MiniMaxH3Pipeline",
            custom_process_input_func=f"{_PROCESSOR}.encoder2diffusion",
            stage_input_payload_keys=("encoder_output",),
            omni_kv_config={"need_recv_cache": False},
            model_path_resolver=f"{_DIFFUSION_PIPELINE}.resolve_minimax_h3_diffusion_model_path",
            inline_diffusion=True,
        ),
    ),
)


MINIMAX_H3_DECODE_PIPELINE = replace(
    MINIMAX_H3_PIPELINE,
    model_type="minimax_h3_disaggregated_decode",
    default_deploy_config_name="minimax_h3_disaggregated_decode.yaml",
    stages=(
        replace(
            MINIMAX_H3_PIPELINE.stages[0],
            prompt_transform_func=f"{_PROCESSOR}.prepare_encoder_prompt_with_decoder",
        ),
        replace(MINIMAX_H3_PIPELINE.stages[1], final_output=False, final_output_type=None),
        StagePipelineConfig(
            stage_id=2,
            model_stage="vae_decode",
            execution_type=StageExecutionType.DIFFUSION,
            input_sources=(1,),
            final_output=True,
            final_output_type="video",
            model_arch="MiniMaxH3DecoderPipeline",
            custom_process_input_func=f"{_PROCESSOR}.diffusion2decoder",
            model_path_resolver=f"{_DECODER_PIPELINE}.resolve_minimax_h3_decoder_model_path",
            inline_diffusion=True,
        ),
    ),
)

MINIMAX_H3_S0_ONLY_PIPELINE = PipelineConfig(
    model_type="minimax_h3_s0_only",
    default_deploy_config_name="minimax_h3_s0_only.yaml",
    stage_cli_aliases={"text_encoder_tp_size": (0, "tensor_parallel_size")},
    model_arch="MiniMaxH3StandaloneEncoder",
    stages=(
        replace(
            MINIMAX_H3_PIPELINE.stages[0],
            model_arch="MiniMaxH3StandaloneEncoder",
            prompt_transform_func=f"{_PROCESSOR}.prepare_standalone_encoder_prompt",
            custom_process_next_stage_input_func=None,
            # Publish only the client keys the encoder declares
            # (``omni_client_multimodal_output_keys``) through MRv2's
            # client-key-only path: there is no downstream stage, so the
            # pooler/inter-stage copy would only be serialized and discarded.
            # The public output type remains ``latent``.
            engine_output_type="text",
            final_output=True,
            final_output_type="latent",
        ),
    ),
)


_PLACEMENT_FIELDS = frozenset(
    {
        "diffusion_offload_config",
        "enable_cpu_offload",
        "enable_distributed_layerwise_offload",
        "enable_layerwise_offload",
        "enable_submodule_offload",
    }
)


def _component_offload_settings(
    policy: object, decoder_fields: Collection[str]
) -> tuple[dict[str, object], dict[str, object]]:
    from vllm_omni.diffusion.weight_management.startup import execution_offload_facts

    if getattr(policy, "diffusion_offload_config", None) is not None:
        return {}, {}
    facts = execution_offload_facts(policy)
    if not facts.enabled or facts.whole_component_offload:
        return {}, {}

    encoder: dict[str, object] = {
        "_h3_staged_components": ["vae", "text_encoder"],
        "_h3_pin_cpu_memory": getattr(policy, "pin_cpu_memory", True),
    }
    if not _PLACEMENT_FIELDS.isdisjoint(decoder_fields):
        return encoder, {}
    return encoder, {"_h3_staged_components": ["vae"]}


def distribute_component_offload(stages: tuple[StageConfigType, ...]) -> None:
    from vllm_omni.config.omni_config import VllmOmniARStageConfig, VllmOmniDiffusionStageConfig

    by_role = {stage.model_stage: stage for stage in stages}
    encoder, dit, decoder = by_role["encoder"], by_role["dit"], by_role["vae_decode"]
    assert isinstance(encoder, VllmOmniARStageConfig)
    assert isinstance(dit, VllmOmniDiffusionStageConfig)
    assert isinstance(decoder, VllmOmniDiffusionStageConfig)
    decode = decoder.diffusion_config
    encode_settings, decode_settings = _component_offload_settings(
        dit.diffusion_config, getattr(decode, "_omni_explicit_fields", ())
    )
    if encode_settings:
        encoder.runtime_config.additional_config = {
            **(encoder.runtime_config.additional_config or {}),
            **encode_settings,
        }
    if decode_settings:
        decode.additional_config = {**decode.additional_config, **decode_settings}


def distribute_legacy_component_offload(stages: list[StageConfig], cli_overrides: dict[str, Any]) -> None:
    from vllm_omni.config.stage_config import build_stage_runtime_overrides

    by_role = {stage.model_stage: stage for stage in stages}

    def effective_args(stage: StageConfig) -> dict[str, Any]:
        overrides = build_stage_runtime_overrides(stage.stage_id, cli_overrides, warn_dropped=False)
        return {**stage.yaml_engine_args, **overrides}

    policy = SimpleNamespace(**effective_args(by_role["dit"]))
    encoder, decoder = by_role["encoder"], by_role["vae_decode"]
    encode_settings, decode_settings = _component_offload_settings(policy, effective_args(decoder).keys())
    for stage, settings in ((encoder, encode_settings), (decoder, decode_settings)):
        if settings:
            args = stage.yaml_engine_args
            args["additional_config"] = {**(args.get("additional_config") or {}), **settings}

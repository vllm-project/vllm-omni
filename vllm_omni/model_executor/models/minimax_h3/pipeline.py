# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Two-stage MiniMax H3 topology."""

from dataclasses import replace

from vllm_omni.config.stage_config import (
    PipelineConfig,
    StageExecutionType,
    StagePipelineConfig,
)
from vllm_omni.diffusion.capability_resolvers import MINIMAX_H3_CAPABILITIES, MINIMAX_H3_CAPABILITIES_RESOLVER
from vllm_omni.serving_capabilities import declare_capabilities

_PROCESSOR = "vllm_omni.model_executor.stage_input_processors.minimax_h3"
_CHECKPOINT = "vllm_omni.model_executor.models.minimax_h3.checkpoint"
_DIFFUSION_PIPELINE = "vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3"
_DECODER_PIPELINE = "vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_decoder"

MINIMAX_H3_PIPELINE = PipelineConfig(
    serving_capabilities=MINIMAX_H3_CAPABILITIES,
    serving_capabilities_resolver=MINIMAX_H3_CAPABILITIES_RESOLVER,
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
    serving_capabilities=declare_capabilities(
        sources=("vllm_omni/model_executor/models/minimax_h3/pipeline.py",),
        unsupported_reason="outside_standard_operations",
    ),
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

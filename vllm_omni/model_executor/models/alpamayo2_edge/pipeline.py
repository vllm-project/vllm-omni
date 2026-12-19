# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Alpamayo 2 Edge policy topology: reasoning stage, then the trajectory expert."""

from vllm_omni.config.stage_config import (
    PipelineConfig,
    StageExecutionType,
    StagePipelineConfig,
)
from vllm_omni.diffusion.model_metadata import get_diffusion_model_metadata

ALPAMAYO2_EDGE_PIPELINE = PipelineConfig(
    serving_capabilities=get_diffusion_model_metadata("Alpamayo2EdgePipeline").serving_capabilities,
    model_type="alpamayo2_edge",
    default_deploy_config_name="alpamayo2_edge.yaml",
    model_arch="Alpamayo2EdgePolicy",
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="reasoning",
            execution_type=StageExecutionType.LLM_AR,
            input_sources=(),
            final_output=True,
            final_output_type="text",
            owns_tokenizer=True,
            requires_multimodal_data=True,
            engine_output_type="text",
            omni_kv_config={"need_send_cache": True, "per_sample_kv": True},
        ),
        StagePipelineConfig(
            stage_id=1,
            model_stage="expert",
            execution_type=StageExecutionType.DIFFUSION,
            input_sources=(0,),
            final_output=True,
            final_output_type="actions",
            model_arch="Alpamayo2EdgePipeline",
            custom_process_input_func="vllm_omni.model_executor.stage_input_processors.alpamayo2.reasoning2expert",
            omni_kv_config={"need_recv_cache": True},
        ),
    ),
)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MRT3 single-stage native AR pipeline.

The model owns the streaming audio encoder, encoder-decoder transformer,
RVQ depth decoder and streaming SpectroStream decoder.  Keeping these pieces
in one stage avoids a 25 Hz connector hop and lets the frame step be captured
as one CUDA graph at a fixed session batch size.
"""

from vllm_omni.config.stage_config import PipelineConfig, StageExecutionType, StagePipelineConfig
from vllm_omni.serving_capabilities import declare_capabilities

MAGENTA_REALTIME_3_PIPELINE = PipelineConfig(
    serving_capabilities=declare_capabilities(
        unsupported_reason="realtime_session_contract_only",
        sources=("recipes/Google/Magenta-RealTime-3.md",),
    ),
    model_type="magenta_realtime_3",
    model_arch="MagentaRT3ForConditionalGeneration",
    default_deploy_config_name="magenta_realtime_3.yaml",
    duplex_plugin=("vllm_omni.model_executor.models.magenta_realtime_3.duplex.plugin.MagentaRealtime3DuplexPlugin"),
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="magenta_realtime_3",
            execution_type=StageExecutionType.LLM_AR,
            input_sources=(),
            final_output=True,
            final_output_type="audio",
            engine_output_type="audio",
            owns_tokenizer=True,
            supports_native_mrv2_data_plane=True,
            supports_duplex_mrv2=True,
            recompute_preemption="fail",
            sampling_constraints={"detokenize": False},
            mrv2_unsupported_sampling_params=(
                "presence_penalty",
                "frequency_penalty",
                "repetition_penalty",
            ),
        ),
    ),
)

__all__ = ["MAGENTA_REALTIME_3_PIPELINE"]

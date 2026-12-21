# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from vllm.config import CUDAGraphMode

from vllm_omni import platforms
from vllm_omni.config.omni_config import VllmOmniConfig
from vllm_omni.config.stage_config import PipelineConfig


def configure_talker_prefill_grid(pipeline: PipelineConfig, config: VllmOmniConfig) -> None:
    """Extend only the implicit Qwen3-TTS NPU prefill grid after CLI resolution."""
    if pipeline.default_deploy_config_name != "qwen3_tts.yaml" or len(config.stage_configs) != 2:
        return
    stage = config.stage_configs[0]
    compilation = stage.compilation_config
    if (
        platforms.current_omni_platform.device_name != "npu"
        or stage.stage_id != 0
        or not stage.connector_config.async_chunk
        or stage.compilation_config_overridden
        or compilation is None
        or compilation.cudagraph_mode != CUDAGraphMode.FULL_AND_PIECEWISE
        or compilation.prefill_cudagraph_capture_token_sizes is not None
        or compilation.max_prefill_cudagraph_capture_tokens is not None
        or compilation.cudagraph_capture_sizes is not None
        or compilation.max_cudagraph_capture_size is not None
        or compilation.decode_cudagraph_capture_request_sizes is not None
        or compilation.max_decode_cudagraph_capture_requests is not None
        or compilation.max_decode_cudagraph_capture_tokens is not None
        or stage.model_config.enforce_eager
        or not stage.model_config.use_v2_model_runner
        or stage.scheduler_config.max_num_seqs != 64
        or stage.scheduler_config.max_num_batched_tokens != 512
        or stage.speculative_config is not None
        or stage.lora_config is not None
        or stage.parallel_config.tensor_parallel_size != 1
        or stage.parallel_config.pipeline_parallel_size != 1
        or stage.parallel_config.data_parallel_size != 1
    ):
        return
    compilation.prefill_cudagraph_capture_token_sizes = [1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64, 96, 128, 160]

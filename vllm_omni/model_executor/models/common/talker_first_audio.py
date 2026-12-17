# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Shared eligibility; each model separately controls its first-audio opt-in."""

from typing import Any

import torch

from vllm_omni.platforms import current_omni_platform


def supports_talker_first_audio(vllm_config: Any, *, allow_rocm: bool = False) -> bool:
    """Require CUDA (or opt-in ROCm) MRv2 streaming, local single-rank execution and no prefix replay.

    Other configurations retain the regular codec path. These conditions do
    not enable the feature: model-specific options must also accept it.
    """
    if not getattr(vllm_config.model_config, "async_chunk", False):
        return False
    parallel = vllm_config.parallel_config
    supported_platform = current_omni_platform.is_cuda() or (allow_rocm and current_omni_platform.is_rocm())
    return (
        supported_platform
        and torch.device(vllm_config.device_config.device).type == "cuda"
        and parallel.tensor_parallel_size == 1
        and parallel.pipeline_parallel_size == 1
        and parallel.distributed_executor_backend in (None, "uni")
        and not vllm_config.cache_config.enable_prefix_caching
    )

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Qwen-Image-2.1 execution plans. No backend import for ordinary inference."""

import torch

from vllm_omni.monokernel.base import MonoKernelExecutor
from vllm_omni.monokernel.selector import select_executor


def create_executor(model, config, shape) -> MonoKernelExecutor | None:
    options = getattr(config, "additional_config", None) or {}

    def catlass_split() -> MonoKernelExecutor:
        from vllm_omni.diffusion.data import AttentionConfig
        from vllm_omni.platforms import current_omni_platform

        if not current_omni_platform.is_npu():
            raise ValueError("Qwen-Image-2.1 catlass_split requires an Ascend NPU")
        if not model._enforce_eager:
            raise ValueError("Qwen-Image-2.1 catlass_split requires --enforce-eager")
        if config.dtype != torch.bfloat16 or shape != (32, 128, 3, 1e-6):
            raise ValueError("catlass_split requires BF16 and Qwen-Image-2.1 geometry (32 heads, D=128, FFN=3H)")
        if not (model._pointwise_contract_allowed and model._nz_weights_supported):
            raise ValueError("catlass_split requires TP1 with no HSDP, quantization, LoRA or offload")
        if (
            model.prefix_kv_cache_dtype is not None
            or getattr(config, "diffusion_kv_cache_dtype", None)
            or config.diffusion_attention_config != AttentionConfig()
            or config.diffusion_attention_schedule is not None
            or getattr(config, "cache_backend", None) not in (None, "none")
            or getattr(model.parallel_config, "allgather_degree", 1) != 1
            or not model.causal_condition
        ):
            raise ValueError(
                "catlass_split requires default attention, causal prefix KV, no cache backend or allgather"
            )

        from .npu.monokernel.plans.catlass_split import CatlassSplit

        executor = CatlassSplit(chunk_sizes=options.get("ulysses_overlap_chunk_sizes"))
        executor.require_library(model.parallel_config)
        return executor

    return select_executor(
        getattr(config, "monokernel", False),
        options,
        {"catlass_split": catlass_split},
        default="catlass_split",
    )

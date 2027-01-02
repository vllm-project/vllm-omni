# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""``VLLM_BATCH_INVARIANT=1`` for the diffusion pipelines that support it."""

import torch
import vllm.envs as envs
from vllm.logger import init_logger
from vllm.model_executor.determinism import batch_invariant

from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.utils.pipeline_utils import pipeline_supports
from vllm_omni.platforms import current_omni_platform

logger = init_logger(__name__)

_enabled = False


def is_batch_invariant() -> bool:
    """Whether a request gets the same output alone and in a batch in this process."""
    return _enabled


def init_batch_invariance(od_config: OmniDiffusionConfig) -> None:
    """Install vLLM's batch-invariant operators if they make this worker batch-invariant.

    They replace PyTorch's operators in the whole process, so a worker that does not
    support them cannot start after one that does. A pipeline opts in with
    ``supports_batch_invariance = True``, which its subclasses inherit.
    """
    global _enabled
    if not envs.VLLM_BATCH_INVARIANT:
        return
    attention = od_config.diffusion_attention_config
    backend = attention.default.backend.upper() if attention.default and not attention.per_role else None
    regional = od_config.diffusion_compile_granularity == "regional" and od_config.diffusion_compile_dynamic
    requirements = {
        "a pipeline with supports_batch_invariance": pipeline_supports(od_config, "supports_batch_invariance"),
        "bf16 without quantization": od_config.dtype == torch.bfloat16 and od_config.quantization_config is None,
        "one CUDA GPU with compute capability 8.0 or newer": od_config.num_gpus == 1
        and current_omni_platform.is_cuda()
        and current_omni_platform.has_device_capability(80),
        "the TORCH_SDPA attention backend": backend == "TORCH_SDPA" and od_config.diffusion_attention_schedule is None,
        "request mode": not od_config.step_execution,
        "no cache_backend": od_config.cache_backend in (None, "none"),
        "eager execution or regional, dynamic torch.compile": od_config.enforce_eager or regional,
    }
    missing = ", ".join(name for name, met in requirements.items() if not met)
    if missing and _enabled:
        raise RuntimeError(f"This process already runs a batch-invariant model. Another one needs {missing}.")
    if missing:
        logger.warning("VLLM_BATCH_INVARIANT=1 does not make outputs batch-invariant here. It needs %s.", missing)
    elif not _enabled:
        batch_invariant.init_batch_invariance()
        torch.backends.cudnn.allow_tf32 = False
        _enabled = True

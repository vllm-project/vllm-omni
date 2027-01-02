# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Public API for the Cache-DiT diffusion cache backend."""

from cache_dit import ForwardPattern

from vllm_omni.diffusion.cache.cachedit.backend import (
    CUSTOM_DIT_ENABLERS,
    CacheDiTBackend,
    CacheDiTEnableResult,
    cache_summary,
    cached_step_count,
    enable_cache_for_dit,
    is_cached,
    set_separate_cfg,
)
from vllm_omni.diffusion.cache.cachedit.config import (
    CacheDiTAdapterConfig,
    CacheDiTConfig,
)
from vllm_omni.diffusion.cache.cachedit.h3_image import MiniMaxH3ImageResidual
from vllm_omni.diffusion.cache.cachedit.model_specific import (
    BagelCachedAdapter,
    QwenImage21CachedAdapter,
    SensenovaCachedAdapter,
)
from vllm_omni.diffusion.cache.cachedit.model_specific import (
    register_custom_dit_enablers as _register_custom_dit_enablers,
)
from vllm_omni.diffusion.cache.cachedit.runtime import (
    CacheDiTRequestSpec,
    RequestScopedCacheDiTRuntime,
)

_register_custom_dit_enablers()

__all__ = [
    "BagelCachedAdapter",
    "CUSTOM_DIT_ENABLERS",
    "CacheDiTAdapterConfig",
    "CacheDiTBackend",
    "CacheDiTEnableResult",
    "CacheDiTConfig",
    "CacheDiTRequestSpec",
    "ForwardPattern",
    "MiniMaxH3ImageResidual",
    "QwenImage21CachedAdapter",
    "RequestScopedCacheDiTRuntime",
    "SensenovaCachedAdapter",
    "cache_summary",
    "cached_step_count",
    "enable_cache_for_dit",
    "is_cached",
    "set_separate_cfg",
]

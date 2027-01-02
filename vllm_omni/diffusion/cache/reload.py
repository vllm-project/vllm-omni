# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Decide whether a loaded diffusion pipeline can switch its cache without a restart.

Pipelines opt in with ``supports_cache_reload`` after live switches have been
checked against fresh starts. A pipeline that reads the cache settings while it
is being built, or that switches Cache-DiT per request, must not opt in: only a
restart applies a new cache there.
"""

from typing import Any

from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.offloader.config import OffloadStrategy, resolve_offload
from vllm_omni.diffusion.offloader.layerwise_backend import LayerWiseOffloadBackend, LayerwiseOffloadHook

RELOADABLE_CACHE_BACKENDS = ("none", "tea_cache", "cache_dit")


def validate_cache_reload(pipeline: Any, od_config: OmniDiffusionConfig, cache_backend: str) -> None:
    """Raise ``ValueError`` unless the loaded pipeline can switch to ``cache_backend``.

    Whole-model compile is refused because removing a cache leaves a wrapped forward, so
    the graph of a fresh start is not reused. Settings that startup does not combine with
    a cache, or changes because of one, are refused when a cache is turned on.
    """
    if not getattr(pipeline, "supports_cache_reload", False):
        raise ValueError(f"{type(pipeline).__name__} has not enabled cache reloading; restart to change its cache")
    for name in (od_config.cache_backend or "none", cache_backend):
        if name not in RELOADABLE_CACHE_BACKENDS:
            raise ValueError(f"cache_backend={name!r} cannot be reloaded; supported: {RELOADABLE_CACHE_BACKENDS}")
    if od_config.diffusion_compile_granularity == "full" and not od_config.enforce_eager:
        raise ValueError("diffusion_compile_granularity='full' cannot be combined with cache reloading; use 'regional'")
    if cache_backend == "none":
        return

    parallel_config = od_config.parallel_config
    conflicts = {
        "step_execution": od_config.step_execution,
        "weight_transfer_config": od_config.weight_transfer_config is not None,
        "diffusion_attention_schedule": od_config.diffusion_attention_schedule is not None,
        "diffusion_attention_config.strategy": getattr(od_config.diffusion_attention_config, "strategy", None)
        is not None,
        "hsdp_data_parallel": parallel_config.hsdp_data_parallel,
        "AllGather offload across data-parallel ranks": (parallel_config.data_parallel_size or 1) > 1
        and resolve_offload(od_config).any_allgather,
        "distributed layerwise or submodule offload": cache_backend == "tea_cache"
        and resolve_offload(od_config).strategy in (OffloadStrategy.DISTRIBUTED_LAYER_WISE, OffloadStrategy.SUBMODULE),
    }
    active = [name for name, enabled in conflicts.items() if enabled]
    if active:
        raise ValueError(f"cache_backend={cache_backend!r} cannot be enabled together with {', '.join(active)}")


def load_first_blocks(offload_backend: Any) -> None:
    """Load the first block of a DiT with layerwise offload if it is not on the device.

    The last block's hook loads it for the next step, but Cache-DiT skips the last block on a
    cached step. TeaCache reads the first block's weights before that block's own hook runs.
    """
    if isinstance(offload_backend, LayerWiseOffloadBackend):
        for blocks in offload_backend._blocks:
            hook = blocks[0]._hook_registry.get_hook(LayerwiseOffloadHook._HOOK_NAME)
            if not hook.is_materialized:
                hook._prev_hook.prefetch_layer(non_blocking=False)

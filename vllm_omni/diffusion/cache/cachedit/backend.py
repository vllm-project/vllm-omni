# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Generic Cache-DiT backend lifecycle and integration."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from operator import attrgetter
from typing import TYPE_CHECKING, Any, TypeAlias, cast

import cache_dit
import torch.nn as nn
from cache_dit import BlockAdapter, DBCacheConfig
from cache_dit.caching.cache_adapters.cache_adapter import CachedAdapter
from cache_dit.caching.cache_contexts.cache_manager import ContextNotExistError
from vllm.logger import init_logger

from vllm_omni.diffusion.cache.base import CacheBackend
from vllm_omni.diffusion.cache.cachedit.config import (
    CacheDiTAdapterConfig,
    CacheDiTConfig,
)
from vllm_omni.diffusion.data import DiffusionCacheConfig

if TYPE_CHECKING:
    from vllm_omni.diffusion.models.interface import SupportsComponentDiscovery

logger = init_logger(__name__)

RefreshCacheContextFunc: TypeAlias = Callable[[Any, int, bool], None]


def is_cached(target: Any) -> bool:
    """Return whether Cache-DiT currently wraps ``target``."""
    return BlockAdapter.is_cached(target)


def _cfg_parallel_world_size() -> int:
    """Return the CFG-parallel world size, or 1 when the parallel state is not initialized."""
    from vllm_omni.diffusion.distributed.parallel_state import (
        get_classifier_free_guidance_world_size,
        model_parallel_is_initialized,
    )

    if not model_parallel_is_initialized():
        return 1
    return get_classifier_free_guidance_world_size()


def resolve_has_separate_cfg(has_separate_cfg: bool) -> bool:
    """Return the ``has_separate_cfg`` value to hand Cache-DiT on this rank.

    Cache-DiT tells the conditional and unconditional passes apart purely by transformer-call parity:
    with ``has_separate_cfg`` it advances its step counter only on every other call and keeps the
    odd calls in separate ``*_cfg`` buffers. Under CFG parallel each rank runs one branch, i.e. one
    transformer call per denoise step, so the parity bookkeeping halves the step counter: warm-up
    and the cached-step limits cover twice as many real steps and residuals are compared two steps
    apart, which caches far fewer steps. One call per step is the non-separate-CFG contract.

    Multi-branch CFG with more branches than CFG ranks would put two calls on one rank;
    ``CFGParallelMixin`` rejects that topology while Cache-DiT is active (see
    ``_cache_dit_one_call_per_cfg_rank``).
    """
    if not has_separate_cfg:
        return False
    cfg_world_size = _cfg_parallel_world_size()
    if cfg_world_size == 1:
        return True
    logger.info(
        "CFG parallel (size %d) runs one branch per rank: Cache-DiT uses has_separate_cfg=False",
        cfg_world_size,
    )
    return False


def _supports_native_comm_group() -> bool:
    """Return whether installed cache-dit supports ``DBCacheConfig.comm_group``."""
    fields = getattr(DBCacheConfig, "__dataclass_fields__", None)
    return isinstance(fields, dict) and "comm_group" in fields


def _dp_parallel_world_size() -> int:
    """Return the data-parallel world size, or 1 when parallel state is not initialized."""
    from vllm_omni.diffusion.distributed.parallel_state import (
        get_dp_group,
        model_parallel_is_initialized,
    )

    if not model_parallel_is_initialized():
        return 1
    try:
        return int(get_dp_group().world_size)
    except Exception:
        return 1


def _resolve_replica_comm_group() -> Any:
    """Return the replica-local SP or TP ProcessGroup for cache-dit ``similarity()``.

    Returns ``None`` when only one model-parallel rank belongs to this replica or
    when both SP and TP are > 1 (no single combined subgroup exists yet).
    """
    from vllm.distributed import get_tensor_model_parallel_world_size, get_tp_group

    from vllm_omni.diffusion.distributed.parallel_state import (
        get_sequence_parallel_world_size,
        get_sp_group,
        model_parallel_is_initialized,
    )

    if not model_parallel_is_initialized():
        return None
    sp_size = get_sequence_parallel_world_size()
    tp_size = get_tensor_model_parallel_world_size()
    if sp_size > 1 and tp_size == 1:
        grp = get_sp_group()
        return getattr(grp, "device_group", grp)
    if tp_size > 1 and sp_size == 1:
        grp = get_tp_group()
        return getattr(grp, "device_group", grp)
    return None


def _set_cfg_parallel_cache_isolation(
    transformer: nn.Module,
    cfg_world_size: int,
    *,
    has_scoped_comm_group: bool = False,
) -> None:
    """Keep Cache-DiT cache decisions scoped to each CFG-parallel branch or DP replica.

    When a replica/branch-local ``comm_group`` is attached on ``DBCacheConfig``,
    ``cache-dit`` reduces residual statistics strictly within that subgroup, so
    ``_cfg_parallel_only`` must stay ``False`` to preserve synchronization across
    SP/TP shards of the same branch. When no subgroup is needed (single-rank
    branches under CFG parallel or DP > 1), ``_cfg_parallel_only = True`` avoids
    reducing across independent branches or replicas over ``WORLD``.
    """
    context_manager = getattr(transformer, "_context_manager", None)
    if context_manager is None:
        return
    if has_scoped_comm_group:
        context_manager._cfg_parallel_only = False
    else:
        context_manager._cfg_parallel_only = cfg_world_size > 1 or _dp_parallel_world_size() > 1


def _raise_if_unsupported_cfg_parallel_cache() -> None:
    """Reject CFG parallelism combined with SP/TP when cache-dit cannot scope reductions.

    With ``cache-dit`` supporting ``DBCacheConfig.comm_group`` (vipshop/cache-dit#1587),
    pure SP or pure TP inside each CFG branch synchronizes cleanly over the branch-local
    process group. Combinations without a single subgroup (SP > 1 and TP > 1 together) or
    older ``cache-dit`` releases without ``comm_group`` are rejected at enable time.
    """
    cfg_world_size = _cfg_parallel_world_size()
    if cfg_world_size <= 1:
        return
    from vllm.distributed import get_tensor_model_parallel_world_size

    from vllm_omni.diffusion.distributed.parallel_state import (
        get_sequence_parallel_world_size,
    )

    sequence_parallel_world_size = get_sequence_parallel_world_size()
    tensor_parallel_world_size = get_tensor_model_parallel_world_size()
    if sequence_parallel_world_size <= 1 and tensor_parallel_world_size <= 1:
        return
    if _supports_native_comm_group() and _resolve_replica_comm_group() is not None:
        return
    raise ValueError(
        "Cache-DiT does not support CFG parallelism combined with sequence or tensor parallelism "
        f"(cfg_parallel_size={cfg_world_size}, sequence_parallel_size={sequence_parallel_world_size}, "
        f"tensor_parallel_size={tensor_parallel_world_size}). Cache decisions across shards of the "
        "same CFG branch are not synchronized. Disable Cache-DiT or set sequence_parallel_size=1 "
        "and tensor_parallel_size=1."
    )


@dataclass(frozen=True)
class CacheDiTEnableResult:
    """Custom-enabler result with the exact targets needed for teardown."""

    refresh: RefreshCacheContextFunc
    targets: tuple[Any, ...]


CacheDiTEnabler: TypeAlias = Callable[
    [Any, DiffusionCacheConfig],
    RefreshCacheContextFunc | CacheDiTEnableResult,
]

# Model-specific implementations register themselves when the package loads.
CUSTOM_DIT_ENABLERS: dict[str, CacheDiTEnabler] = {}


def _dit_module_names(pipeline: SupportsComponentDiscovery) -> tuple[str, ...]:
    """Return the pipeline DiT attributes that are present at runtime."""
    names = getattr(pipeline, "_dit_modules", None)
    if not isinstance(names, (list, tuple)):
        names = ("transformer",)

    resolved_names = []
    for name in names:
        if not isinstance(name, str):
            continue
        try:
            module = attrgetter(name)(pipeline)
        except AttributeError:
            continue
        if module is not None:
            resolved_names.append(name)
    return tuple(resolved_names)


def cache_summary(pipeline: SupportsComponentDiscovery, details: bool = True) -> None:
    """Log Cache-DiT statistics for every transformer on the pipeline."""

    targets = getattr(pipeline, "_cache_dit_targets", None)
    if targets is None:
        targets = tuple(attrgetter(name)(pipeline) for name in _dit_module_names(pipeline))
    for target in targets:
        if not BlockAdapter.is_cached(target):
            continue
        cache_dit.summary(target, details=details)

    if not targets:
        logger.warning("CacheDiT summary failed; this pipeline has no defined transformer attribute")


def cached_step_count(pipeline: SupportsComponentDiscovery) -> int | None:
    """Steps the last request served from the Cache-DiT cache; None when nothing is cached."""
    targets = getattr(pipeline, "_cache_dit_targets", None)
    if targets is None:
        targets = tuple(attrgetter(name)(pipeline) for name in _dit_module_names(pipeline))
    total = None
    for target in targets:
        if not BlockAdapter.is_cached(target):
            continue
        try:
            stats = cache_dit.summary(target, details=False, logging=False)
        except Exception:
            return None
        total = (total or 0) + max((len(getattr(s, "cached_steps", None) or ()) for s in stats), default=0)
    return total


def set_separate_cfg(transformer: nn.Module, do_true_cfg: bool) -> None:
    """Tell Cache-DiT whether the next request runs CFG.

    Cache-DiT tells the conditional and unconditional passes apart purely by
    transformer-forward parity, so ``enable_separate_cfg`` has to match the
    forwards the request makes on this rank: two per step for sequential CFG,
    one without CFG, and one under CFG parallel, where each rank runs a single
    branch (see ``resolve_has_separate_cfg``). A pipeline whose CFG mode is only
    known per request calls this after the runner's step refresh and before the
    denoise loop. It rebuilds the installed cache context, which drops any
    cached residuals, so it must not be called inside the loop. Only
    ``enable_separate_cfg`` changes in the rebuilt context, and it stays until
    the next call, so call it for every request. Does nothing when Cache-DiT is
    not enabled on ``transformer``.
    """
    if not BlockAdapter.is_cached(transformer):
        return
    cfg_world_size = _cfg_parallel_world_size()
    comm_group = _resolve_replica_comm_group() if _supports_native_comm_group() else None
    _set_cfg_parallel_cache_isolation(
        transformer,
        cfg_world_size,
        has_scoped_comm_group=comm_group is not None,
    )
    # Same rule as resolve_has_separate_cfg, without its log line: this runs once per request.
    enable_separate_cfg = do_true_cfg and cfg_world_size == 1
    refresh_cfg = DBCacheConfig().reset(enable_separate_cfg=enable_separate_cfg)
    if comm_group is not None:
        refresh_cfg.comm_group = comm_group
    cache_dit.refresh_context(
        transformer,
        cache_config=refresh_cfg,
    )


def _default_get_pipeline_transformer(
    pipeline: SupportsComponentDiscovery,
) -> nn.Module:
    return cast(nn.Module, getattr(pipeline, "transformer"))


def _make_pipeline_transformer_getter(
    name: str,
) -> Callable[[SupportsComponentDiscovery], nn.Module]:
    def get_pipeline_transformer(
        pipeline: SupportsComponentDiscovery,
    ) -> nn.Module:
        return cast(nn.Module, attrgetter(name)(pipeline))

    return get_pipeline_transformer


def _clear_steps_computation_mask(transformer: nn.Module) -> None:
    """Drop a retained SCM mask and reset its policy after a non-SCM refresh.

    Cache-DiT's ``BasicCacheConfig.update`` ignores ``None`` values, so
    ``cache_dit.refresh_context`` cannot remove an already installed
    ``steps_computation_mask`` by passing ``None``. Rebuild the contexts first,
    then clear the mask and reset ``steps_computation_policy`` back to
    ``"dynamic"`` on each installed context. Leaving an older mask or static
    policy in place for an unsupported follow-up schedule (such as 3 or 5
    steps) would let the old plan skip steps on the shorter run or retain stale
    SCM policy state.
    """
    context_manager = getattr(transformer, "_context_manager", None)
    context_names = getattr(transformer, "_context_names", None)
    if context_manager is None or not isinstance(context_names, (list, tuple)):
        return
    get_context = getattr(context_manager, "get_context", None)
    if not callable(get_context):
        return
    for context_name in context_names:
        try:
            context = get_context(context_name)
        except ContextNotExistError:
            continue
        cache_config = getattr(context, "cache_config", None)
        if cache_config is not None:
            cache_config.steps_computation_mask = None
            cache_config.steps_computation_policy = "dynamic"


def _build_cache_context_refresh(
    cache_config: DiffusionCacheConfig,
    get_pipeline_transformer: Callable[[SupportsComponentDiscovery], nn.Module] = _default_get_pipeline_transformer,
) -> RefreshCacheContextFunc:
    """Build the cache context refresh callback for one transformer."""

    projected_config = CacheDiTConfig.from_diffusion_config(cache_config)

    def refresh_cache_context(
        pipeline: SupportsComponentDiscovery, num_inference_steps: int, verbose: bool = True
    ) -> None:
        transformer = get_pipeline_transformer(pipeline)
        comm_group = _resolve_replica_comm_group() if _supports_native_comm_group() else None

        explicit_mask: list[int] | None = None
        if projected_config.scm_steps_mask is not None:
            if len(projected_config.scm_steps_mask) == num_inference_steps:
                explicit_mask = list(projected_config.scm_steps_mask)
            else:
                logger.warning(
                    "Ignoring scm_steps_mask of length %d for num_inference_steps=%d",
                    len(projected_config.scm_steps_mask),
                    num_inference_steps,
                )
        elif projected_config.scm_compute_bins is not None and projected_config.scm_cache_bins is not None:
            candidate = cache_dit.steps_mask(
                compute_bins=list(projected_config.scm_compute_bins),
                cache_bins=list(projected_config.scm_cache_bins),
            )
            if len(candidate) == num_inference_steps:
                explicit_mask = candidate
            else:
                logger.warning(
                    "Ignoring custom SCM bins producing length %d for num_inference_steps=%d",
                    len(candidate),
                    num_inference_steps,
                )

        if explicit_mask is not None:
            refresh_config = DBCacheConfig().reset(
                num_inference_steps=num_inference_steps,
                steps_computation_mask=explicit_mask,
                steps_computation_policy=projected_config.scm_steps_policy,
            )
            if comm_group is not None:
                refresh_config.comm_group = comm_group
            if projected_config.force_refresh_step_hint is not None:
                refresh_config.force_refresh_step_hint = projected_config.force_refresh_step_hint
                refresh_config.force_refresh_step_policy = projected_config.force_refresh_step_policy
            cache_dit.refresh_context(transformer, cache_config=refresh_config, verbose=verbose)
            return

        # Cache-DiT has no predefined SCM mask for these small step counts.
        scm_supported_steps = num_inference_steps >= 8 or num_inference_steps in (4, 6)
        if projected_config.scm_steps_mask_policy is None or not scm_supported_steps:
            if projected_config.force_refresh_step_hint is not None or comm_group is not None:
                refresh_config = DBCacheConfig().reset(num_inference_steps=num_inference_steps)
                if comm_group is not None:
                    refresh_config.comm_group = comm_group
                if projected_config.force_refresh_step_hint is not None:
                    # Cache-DiT's ``once`` policy clears the hint after it fires.
                    # Reapply it at every request boundary so a repeated request
                    # with the same configured policy receives the same behavior.
                    refresh_config.force_refresh_step_hint = projected_config.force_refresh_step_hint
                    refresh_config.force_refresh_step_policy = projected_config.force_refresh_step_policy
                cache_dit.refresh_context(transformer, cache_config=refresh_config, verbose=verbose)
            else:
                cache_dit.refresh_context(transformer, num_inference_steps=num_inference_steps, verbose=verbose)
            _clear_steps_computation_mask(transformer)
            return

        refresh_config = DBCacheConfig().reset(
            num_inference_steps=num_inference_steps,
            steps_computation_mask=cache_dit.steps_mask(
                mask_policy=projected_config.scm_steps_mask_policy,
                total_steps=num_inference_steps,
            ),
            steps_computation_policy=projected_config.scm_steps_policy,
        )
        if comm_group is not None:
            refresh_config.comm_group = comm_group
        if projected_config.force_refresh_step_hint is not None:
            refresh_config.force_refresh_step_hint = projected_config.force_refresh_step_hint
            refresh_config.force_refresh_step_policy = projected_config.force_refresh_step_policy
        cache_dit.refresh_context(
            transformer,
            cache_config=refresh_config,
            verbose=verbose,
        )

    return refresh_cache_context


def enable_cache_for_dit(
    pipeline: SupportsComponentDiscovery,
    cache_config: DiffusionCacheConfig,
    block_adapter: BlockAdapter | None = None,
    adapter_cls: type[CachedAdapter] | None = None,
    get_pipeline_transformer: Callable[[SupportsComponentDiscovery], nn.Module] = _default_get_pipeline_transformer,
) -> RefreshCacheContextFunc:
    """Enable Cache-DiT for a standard single-transformer DiT pipeline."""

    _raise_if_unsupported_cfg_parallel_cache()
    projected_config = CacheDiTConfig.from_diffusion_config(cache_config)
    db_cache_config = projected_config.to_db_cache_config()
    comm_group = _resolve_replica_comm_group() if _supports_native_comm_group() else None
    if comm_group is not None:
        db_cache_config.comm_group = comm_group
    calibrator_config = projected_config.to_calibrator_config()

    logger.info(
        "Enabling cache-dit on transformer: Fn=%s, Bn=%s, W=%s",
        db_cache_config.Fn_compute_blocks,
        db_cache_config.Bn_compute_blocks,
        db_cache_config.max_warmup_steps,
    )

    transformer = get_pipeline_transformer(pipeline)
    if block_adapter is not None:
        block_adapter.has_separate_cfg = resolve_has_separate_cfg(block_adapter.has_separate_cfg)
    elif not resolve_has_separate_cfg(True):
        # Cache-DiT's built-in registry adapters (e.g. QwenImage) hard-code has_separate_cfg=True; an
        # explicit enable_separate_cfg on the cache config takes precedence over the adapter's value.
        db_cache_config.enable_separate_cfg = False
    cache_target = transformer if block_adapter is None else block_adapter
    if adapter_cls is not None:
        adapter_cls.apply(
            cache_target,
            cache_config=db_cache_config,
            calibrator_config=calibrator_config,
        )
    elif block_adapter is None:
        try:
            cache_dit.enable_cache(
                cache_target,
                cache_config=db_cache_config,
                calibrator_config=calibrator_config,
            )
        except ValueError as exc:
            raise ValueError(
                "Failed to enable Cache-DiT for pipeline "
                f"{type(pipeline).__name__} with transformer "
                f"{type(transformer).__name__}: no model-declared "
                "_cache_dit_adapter_config or compatible Cache-DiT built-in "
                "adapter was found."
            ) from exc
    else:
        cache_dit.enable_cache(
            cache_target,
            cache_config=db_cache_config,
            calibrator_config=calibrator_config,
        )

    _set_cfg_parallel_cache_isolation(
        transformer,
        _cfg_parallel_world_size(),
        has_scoped_comm_group=comm_group is not None,
    )
    return _build_cache_context_refresh(cache_config, get_pipeline_transformer)


def _maybe_build_block_adapter(
    pipeline: SupportsComponentDiscovery,
    get_pipeline_transformer: Callable[[SupportsComponentDiscovery], nn.Module] = _default_get_pipeline_transformer,
) -> BlockAdapter | None:
    """Build the model-declared block adapter, when one is configured."""

    transformer = get_pipeline_transformer(pipeline)
    adapter_config: CacheDiTAdapterConfig | None = getattr(transformer, "_cache_dit_adapter_config", None)
    if adapter_config is None:
        logger.info(
            "Transformer %s does not declare _cache_dit_adapter_config; "
            "falling back to Cache-DiT's built-in adapter registry.",
            type(transformer).__name__,
        )
        return None

    block_attributes, forward_patterns = zip(*adapter_config.block_forward_patterns.items())
    missing_attributes = [
        block_attribute for block_attribute in block_attributes if not hasattr(transformer, block_attribute)
    ]
    if missing_attributes:
        raise AttributeError(f"Missing Cache-DiT block attributes: {missing_attributes}")

    block_adapter = BlockAdapter(
        transformer=transformer,
        blocks=[getattr(transformer, block_attribute) for block_attribute in block_attributes],
        forward_pattern=list(forward_patterns),
        has_separate_cfg=resolve_has_separate_cfg(adapter_config.has_separate_cfg),
        check_forward_pattern=adapter_config.check_forward_pattern,
    )
    # cache_dit marks the wrapper pipe's class as cached, and for bare-transformer
    # adapters that class is shared process-wide; a marker left by a previous
    # engine would make this enable skip cache-context installation.
    pipe_cls = type(block_adapter.pipe)
    if "_is_cached" in vars(pipe_cls):
        del pipe_cls._is_cached
    return block_adapter


def _maybe_get_cached_adapter_cls(
    pipeline: SupportsComponentDiscovery,
    get_pipeline_transformer: Callable[[SupportsComponentDiscovery], nn.Module] = _default_get_pipeline_transformer,
) -> type[CachedAdapter] | None:
    """Return the custom cached adapter declared by the transformer."""

    transformer = get_pipeline_transformer(pipeline)
    adapter_config: CacheDiTAdapterConfig | None = getattr(transformer, "_cache_dit_adapter_config", None)
    return None if adapter_config is None else adapter_config.cached_adapter_cls


class CacheDiTBackend(CacheBackend):
    """Manage Cache-DiT through the common diffusion cache lifecycle."""

    def __init__(self, cache_config: Any = None):
        if cache_config is None:
            config = DiffusionCacheConfig()
        elif isinstance(cache_config, dict):
            config = DiffusionCacheConfig.from_dict(cache_config)
        else:
            config = cache_config

        super().__init__(config)
        self._refresh_funcs: list[RefreshCacheContextFunc] = []
        self._cache_targets: list[Any] = []

    def enable(self, pipeline: SupportsComponentDiscovery) -> None:
        _raise_if_unsupported_cfg_parallel_cache()
        pipeline_name = type(pipeline).__name__
        custom_enabler = CUSTOM_DIT_ENABLERS.get(pipeline_name)
        self._refresh_funcs = []
        self._cache_targets = []
        if custom_enabler is not None:
            logger.info("Using custom cache-dit enabler for model: %s", pipeline_name)
            result = custom_enabler(pipeline, self.config)
            if isinstance(result, CacheDiTEnableResult):
                self._refresh_funcs = [result.refresh]
                self._cache_targets = list(result.targets)
            else:
                self._refresh_funcs = [result]
                # An enabler that only returns a refresh func decides for itself
                # which DiT modules it wraps, so discover the targets rather than
                # assuming ``pipeline.transformer``: that attribute is None for a
                # Wan2.2 MoE run with boundary_ratio pinned to 1.0 (low-noise
                # expert only), and it also misses ``transformer_2`` in the normal
                # dual-expert case, leaving the second expert's hooks installed
                # after ``disable()``.  ``is_cached`` keeps enablers that
                # intentionally wrap a subset out of the target list.
                self._cache_targets = [
                    transformer
                    for transformer in (attrgetter(name)(pipeline) for name in _dit_module_names(pipeline))
                    if BlockAdapter.is_cached(transformer)
                ]
        else:
            for name in _dit_module_names(pipeline):
                get_transformer = _make_pipeline_transformer_getter(name)
                block_adapter = _maybe_build_block_adapter(pipeline, get_transformer)
                adapter_cls = _maybe_get_cached_adapter_cls(pipeline, get_transformer)
                cache_target = get_transformer(pipeline) if block_adapter is None else block_adapter
                self._refresh_funcs.append(
                    enable_cache_for_dit(
                        pipeline,
                        self.config,
                        block_adapter,
                        adapter_cls,
                        get_transformer,
                    )
                )
                self._cache_targets.append(cache_target)
            if not self._refresh_funcs:
                raise ValueError(f"Pipeline {pipeline_name} has no declared DiT modules for Cache-DiT")

        pipeline._cache_dit_targets = tuple(self._cache_targets)  # type: ignore[attr-defined]
        if getattr(pipeline, "_cache_dit_refresh_for_schedule", None) is None:
            # Pipelines such as Qwen-Image-2.1 can resolve a different schedule
            # than the runner refreshed from (sample_sigmas/request sigmas).
            # Expose the effective schedule callback for those pipelines.
            refresh_funcs = tuple(self._refresh_funcs)

            def _refresh_for_schedule(
                pipeline: SupportsComponentDiscovery,
                timesteps: Any,
                boundary_timestep: Any = None,
                verbose: bool = True,
            ) -> None:
                if timesteps is None:
                    return
                for refresh_func in refresh_funcs:
                    refresh_func(pipeline, len(timesteps), verbose)

            pipeline._cache_dit_refresh_for_schedule = _refresh_for_schedule  # type: ignore[attr-defined]
        # Under CFG parallel, Cache-DiT counts one transformer call per rank as one denoise step
        # (resolve_has_separate_cfg), so CFGParallelMixin must not run two branches on one rank.
        pipeline._cache_dit_one_call_per_cfg_rank = _cfg_parallel_world_size() > 1  # type: ignore[attr-defined]

        self.enabled = True
        logger.info("Cache-dit enabled successfully on %s", pipeline_name)

    def disable(self, pipeline: SupportsComponentDiscovery) -> None:
        """Remove Cache-DiT hooks so later requests use native forwards."""

        if not self.enabled:
            return

        logger.info(
            "Disabling cache-dit on %d DiT target(s) for %s",
            len(self._cache_targets),
            type(pipeline).__name__,
        )
        try:
            for target in self._cache_targets:
                cache_dit.disable_cache(target)
        finally:
            self._refresh_funcs = []
            self._cache_targets = []
            if hasattr(pipeline, "_cache_dit_targets"):
                del pipeline._cache_dit_targets
            pipeline._cache_dit_one_call_per_cfg_rank = False  # type: ignore[attr-defined]
            if hasattr(pipeline, "_cache_dit_refresh_for_schedule"):
                del pipeline._cache_dit_refresh_for_schedule
            self.enabled = False

    def refresh(self, pipeline: SupportsComponentDiscovery, num_inference_steps: int, verbose: bool = True) -> None:
        if not self.enabled or not self._refresh_funcs:
            logger.warning("Cache-dit is not enabled. Cannot refresh cache context.")
            return

        if verbose:
            logger.info(
                "Refreshing cache context for transformer with num_inference_steps: %s",
                num_inference_steps,
            )
        for refresh_func in self._refresh_funcs:
            refresh_func(pipeline, num_inference_steps, verbose)


__all__ = [
    "CUSTOM_DIT_ENABLERS",
    "CacheDiTEnableResult",
    "CacheDiTBackend",
    "cache_summary",
    "enable_cache_for_dit",
    "set_separate_cfg",
]

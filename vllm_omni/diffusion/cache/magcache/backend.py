# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""
MagCache backend implementation.

This module provides the MagCache backend that implements the CacheBackend
interface using the hooks-based MagCache system.
"""

from typing import Any

import torch
from vllm.logger import init_logger

from vllm_omni.diffusion.cache.base import CacheBackend
from vllm_omni.diffusion.cache.magcache.config import MagCacheConfig
from vllm_omni.diffusion.cache.magcache.hook import (
    apply_mag_cache_hook,
)
from vllm_omni.diffusion.cache.magcache.strategy import (
    MagCacheStrategyRegistry,
    get_strategy,
)
from vllm_omni.diffusion.data import DiffusionCacheConfig

logger = init_logger(__name__)


class MagCacheBackend(CacheBackend):
    """
    MagCache implementation using hooks.

    MagCache (Magnitude-based Cache) is an adaptive caching technique that
    speeds up diffusion inference by reusing transformer block computations
    based on accumulated magnitude error between timesteps.

    The backend applies MagCache hooks to the transformer which intercept the
    forward pass and implement the caching logic transparently.

    Example:
        >>> from vllm_omni.diffusion.data import DiffusionCacheConfig
        >>> from vllm_omni.diffusion.cache.magcache.config import MagCacheConfig
        >>> from vllm_omni.diffusion.cache.magcache.strategy import FluxMagCacheStrategy
        >>> cache_config = DiffusionCacheConfig(
        ...     mag_ratios=FluxMagCacheStrategy.FLUX_MAG_RATIOS,
        ...     num_inference_steps=28,
        ...     mag_threshold=0.24,
        ...     mag_max_skip_steps=5,
        ...     mag_retention_ratio=0.1,
        ... )
        >>> backend = MagCacheBackend(cache_config)
        >>> backend.enable(pipeline)
        >>> backend.refresh(pipeline, num_inference_steps=50)
    """

    def __init__(self, config: DiffusionCacheConfig):
        super().__init__(config)
        self._registered = False
        self._magcache_config: MagCacheConfig | None = None
        self._expert_configs: dict[int, MagCacheConfig] = {}
        self._strategy: Any = None
        self._transformer_id: int | None = None
        self._transformer_ids: list[int] = []
        self._last_num_inference_steps: int | None = None
        self._last_boundary_ratio: float | None = None
        self._last_step_split: tuple[int, int] | None = None

    @staticmethod
    def _get_transformers(pipeline: Any) -> list[torch.nn.Module]:
        """Collect active transformer modules from a pipeline.

        Supports both single-transformer pipelines (``pipeline.transformer`` or
        low-noise-only ``pipeline.transformer_2``) and dual-transformer MoE
        pipelines such as Wan 2.2 (``pipeline.transformer`` +
        ``pipeline.transformer_2``).
        """
        transformers: list[torch.nn.Module] = []
        primary = getattr(pipeline, "transformer", None)
        if primary is not None:
            transformers.append(primary)
        secondary = getattr(pipeline, "transformer_2", None)
        if isinstance(secondary, torch.nn.Module) and secondary is not primary:
            transformers.append(secondary)
        return transformers

    @staticmethod
    def _split_dual_transformer_steps(pipeline: Any, num_inference_steps: int) -> tuple[int, int]:
        """Compute ``(n_high, n_low)`` denoising steps for dual-transformer pipelines.

        Mirrors ``Wan22Pipeline.diffuse`` and ``_split_wan22_inference_steps`` in
        Cache-DiT: probes ``pipeline.scheduler.set_timesteps`` with the pipeline's
        ``boundary_ratio`` (default ``0.875``) and flow shift (for UniPC), then
        counts timesteps with ``t >= boundary_timestep`` (high-noise
        ``transformer``) vs ``t < boundary_timestep`` (low-noise
        ``transformer_2``).
        """
        boundary_ratio = getattr(pipeline, "boundary_ratio", None)
        if not isinstance(boundary_ratio, (int, float)) or isinstance(boundary_ratio, bool):
            boundary_ratio = 0.875

        scheduler = getattr(pipeline, "scheduler", None)
        scheduler_cfg = getattr(scheduler, "config", None)
        num_train_timesteps = getattr(scheduler_cfg, "num_train_timesteps", None)
        if (
            scheduler is not None
            and hasattr(scheduler, "set_timesteps")
            and isinstance(num_train_timesteps, (int, float))
            and not isinstance(num_train_timesteps, bool)
        ):
            boundary_timestep = boundary_ratio * num_train_timesteps
            primary = getattr(pipeline, "transformer", None) or getattr(pipeline, "transformer_2", None)
            device: torch.device | str = "cpu"
            if primary is not None:
                try:
                    param_device = next(primary.parameters()).device
                    if param_device.type != "meta":
                        device = param_device
                except StopIteration:
                    pass
            if getattr(pipeline, "_sample_solver", None) == "unipc" and hasattr(pipeline, "_flow_shift"):
                scheduler.set_timesteps(num_inference_steps, device=device, shift=pipeline._flow_shift)
            else:
                scheduler.set_timesteps(num_inference_steps, device=device)
            timesteps = scheduler.timesteps
            n_high = int((timesteps >= boundary_timestep).sum())
            n_low = num_inference_steps - n_high
            return n_high, n_low

        # Fallback when no scheduler is attached (e.g., synthetic unit tests).
        if num_inference_steps <= 0:
            return 0, 0
        if boundary_ratio <= 0.0:
            n_high = num_inference_steps
        elif boundary_ratio >= 1.0:
            n_high = 1
        else:
            n_high = min(num_inference_steps, int(num_inference_steps * (1.0 - boundary_ratio)) + 1)
        return n_high, num_inference_steps - n_high

    @staticmethod
    def _retention_ratio_for_steps(retain_steps: int, expert_steps: int, fallback_ratio: float) -> float:
        """Convert an integer retained-step count into a valid ``(0, 1)`` ratio.

        ``MagCacheHeadHook`` computes ``retention_step = int(retention_ratio * num_inference_steps + 0.5)``.
        Mapping the global retention budget to each expert's local step count
        ensures the high-noise expert protects the full initial coarse-structure
        window (``round(mag_retention_ratio * total_steps)``) instead of only a
        tiny fraction of ``n_high``, while the low-noise expert always computes
        at least its expert-switch step (and any overflow if ``global_retention > n_high``).
        """
        if expert_steps <= 0:
            return fallback_ratio
        if retain_steps <= 0:
            return min(0.49, 0.25 / expert_steps)
        if retain_steps >= expert_steps:
            return max(0.51, (expert_steps - 0.25) / expert_steps)
        return retain_steps / expert_steps

    def _build_expert_config(
        self,
        *,
        transformer_type: str,
        expert_steps: int,
        expert_ratios: torch.Tensor | None,
        retention_ratio: float | None = None,
    ) -> MagCacheConfig:
        """Build a MagCacheConfig for one expert over its local step slice."""
        eff_retention = self.config.mag_retention_ratio if retention_ratio is None else retention_ratio
        if expert_steps <= 0:
            # Degenerate boundary (expert receives 0 steps): a 1-step config
            # always computes (previous_residual is None on step 0) and resets.
            return MagCacheConfig(
                transformer_type=transformer_type,
                threshold=self.config.mag_threshold,
                max_skip_steps=1,
                retention_ratio=self.config.mag_retention_ratio,
                num_inference_steps=1,
                mag_calibrate=self.config.mag_calibrate,
                mag_ratios=None if self.config.mag_calibrate else torch.ones(1),
            )
        return MagCacheConfig(
            transformer_type=transformer_type,
            threshold=self.config.mag_threshold,
            max_skip_steps=self.config.mag_max_skip_steps,
            retention_ratio=eff_retention,
            num_inference_steps=expert_steps,
            mag_calibrate=self.config.mag_calibrate,
            mag_ratios=None if self.config.mag_calibrate else expert_ratios,
        )

    def enable(
        self,
        pipeline: Any,
        num_inference_steps: int | None = None,
        step_split: tuple[int, int] | None = None,
    ) -> None:
        """Enable MagCache on transformer(s) using hooks.

        For single-transformer pipelines, installs the full ``num_inference_steps``
        ratio schedule on the active transformer.

        For dual-transformer MoE pipelines such as Wan 2.2 (both
        ``pipeline.transformer`` and ``pipeline.transformer_2`` present), splits
        the interpolated ``num_inference_steps`` schedule at ``boundary_ratio``:
        - High-noise expert (``transformer``): local step ``j`` maps to global
          step ``j`` via ``full_ratios[:n_high]`` and ``num_inference_steps=n_high``.
        - Low-noise expert (``transformer_2``): local step ``j`` maps to global
          step ``n_high + j`` via ``full_ratios[n_high:]`` and
          ``num_inference_steps=n_low``, starting with a fresh residual state on
          the expert switch so its first step always computes.

        Args:
            pipeline: Diffusion pipeline instance.
            num_inference_steps: Optional override for the denoising step count
                (used by ``refresh`` when a request changes step count or boundary).
            step_split: Optional explicit ``(n_high, n_low)`` expert step counts
                computed from resolved denoising timesteps.
        """
        transformers = self._get_transformers(pipeline)
        if not transformers:
            raise ValueError(f"{type(pipeline).__name__} has no loaded transformer to enable MagCache on")
        transformer = transformers[0]
        transformer_type = transformer.__class__.__name__

        if transformer_type == "Kandinsky6Transformer3DModel":
            from vllm_omni.diffusion.models.kandinsky6.cache_accel import attach_mag_cache

            attach_mag_cache(
                transformer,
                threshold=self.config.mag_threshold,
                max_skip_steps=self.config.mag_max_skip_steps,
                retention_ratio=self.config.mag_retention_ratio,
            )
            self._registered = True
            self.enabled = True
            logger.info("MagCache: Kandinsky 6 step-cache attached (visual/audio velocity reuse)")
            return

        total_steps = num_inference_steps or self.config.num_inference_steps or 28

        mag_ratios = self.config.mag_ratios
        strategy = None

        if mag_ratios is None and not self.config.mag_calibrate:
            strategy = get_strategy(transformer_type)
            original_ratios = strategy.mag_ratios

            if len(original_ratios) != total_steps and hasattr(strategy, "nearest_interp"):
                mag_ratios = strategy.nearest_interp(original_ratios, total_steps)
                logger.info(f"MagCache: Interpolated mag_ratios from {len(original_ratios)} to {total_steps} steps")
            else:
                mag_ratios = original_ratios
                if len(original_ratios) != total_steps:
                    logger.warning(
                        f"MagCache: mag_ratios length ({len(original_ratios)}) != "
                        f"num_inference_steps ({total_steps}), "
                        f"this may cause unexpected behavior"
                    )

            logger.info(f"MagCache: Using mag_ratios from {type(strategy).__name__}")
        elif mag_ratios is not None and not self.config.mag_calibrate:
            mag_ratios_tensor = torch.as_tensor(mag_ratios, dtype=torch.float32)
            strategy = MagCacheStrategyRegistry.get_if_exists(transformer_type)
            if len(mag_ratios_tensor) != total_steps and strategy is not None and hasattr(strategy, "nearest_interp"):
                mag_ratios = strategy.nearest_interp(mag_ratios_tensor, total_steps)
            else:
                mag_ratios = mag_ratios_tensor

        if mag_ratios is None and not self.config.mag_calibrate:
            raise ValueError(
                f"mag_ratios must be provided for MagCache. "
                f"For {transformer_type}, you need to provide mag_ratios or run in calibrate mode."
            )

        self._strategy = strategy
        self._expert_configs = {}

        if len(transformers) == 2:
            if step_split is not None:
                n_high, n_low = step_split
            else:
                n_high, n_low = self._split_dual_transformer_steps(pipeline, total_steps)
            self._last_step_split = (n_high, n_low)
            high_ratios = None if self.config.mag_calibrate or mag_ratios is None else mag_ratios[:n_high]
            low_ratios = None if self.config.mag_calibrate or mag_ratios is None else mag_ratios[n_high:]

            # Preserve the global initial retention window across the dual-expert split:
            # high-noise retains up to global_retention_steps; low-noise always retains
            # at least step 0 (the expert switch) plus any remaining global retention.
            global_retention_steps = int(self.config.mag_retention_ratio * total_steps + 0.5)
            high_ret_ratio = self._retention_ratio_for_steps(
                min(global_retention_steps, n_high),
                n_high,
                self.config.mag_retention_ratio,
            )
            low_ret_ratio = self._retention_ratio_for_steps(
                max(1, global_retention_steps - n_high),
                n_low,
                self.config.mag_retention_ratio,
            )

            high_cfg = self._build_expert_config(
                transformer_type=transformers[0].__class__.__name__,
                expert_steps=n_high,
                expert_ratios=high_ratios,
                retention_ratio=high_ret_ratio,
            )
            low_cfg = self._build_expert_config(
                transformer_type=transformers[1].__class__.__name__,
                expert_steps=n_low,
                expert_ratios=low_ratios,
                retention_ratio=low_ret_ratio,
            )
            self._magcache_config = high_cfg
            self._expert_configs[id(transformers[0])] = high_cfg
            self._expert_configs[id(transformers[1])] = low_cfg

            apply_mag_cache_hook(transformers[0], high_cfg, strategy=strategy)
            apply_mag_cache_hook(transformers[1], low_cfg, strategy=strategy)
            logger.info(
                "MagCache: Dual-transformer split for %s (total=%d -> high=%d, low=%d, boundary_ratio=%s)",
                transformer_type,
                total_steps,
                n_high,
                n_low,
                getattr(pipeline, "boundary_ratio", None),
            )
        else:
            self._last_step_split = None
            single_cfg = self._build_expert_config(
                transformer_type=transformer_type,
                expert_steps=total_steps,
                expert_ratios=mag_ratios,
            )
            self._magcache_config = single_cfg
            self._expert_configs[id(transformer)] = single_cfg
            apply_mag_cache_hook(transformer, single_cfg, strategy=strategy)

        self._transformer_id = id(transformer)
        self._transformer_ids = [id(t) for t in transformers]
        self._last_num_inference_steps = total_steps
        self._last_boundary_ratio = getattr(pipeline, "boundary_ratio", None)
        pipeline._magcache_refresh_for_schedule = self.refresh_for_schedule
        self._registered = True
        self.enabled = True

    def _reset_hook_states(self, transformers: list[torch.nn.Module]) -> None:
        """Reset all MagCache hook states across all CFG contexts."""
        for transformer in transformers:
            blocks_with_hooks = []

            for name, submodule in transformer.named_children():
                if not isinstance(submodule, torch.nn.ModuleList):
                    continue
                for index, block in enumerate(submodule):
                    registry = getattr(block, "_hook_registry", None)
                    if registry is not None and len(registry._hooks) > 0:
                        blocks_with_hooks.append((f"{name}.{index}", block, registry))

            if not blocks_with_hooks:
                logger.warning("No hooks found on transformer blocks, re-registering")
                cfg = self._expert_configs.get(id(transformer), self._magcache_config)
                if cfg is not None:
                    apply_mag_cache_hook(transformer, cfg, strategy=self._strategy)
            else:
                for _name, block, registry in blocks_with_hooks:
                    for hook in registry._hooks.values():
                        if hasattr(hook, "reset_state"):
                            hook.reset_state(block)

    def refresh_for_schedule(
        self,
        pipeline: Any,
        timesteps: torch.Tensor,
        boundary_timestep: float | None,
    ) -> None:
        """Size expert ratio slices to the exact timesteps resolved by ``forward()``.

        Called via ``refresh_cache_for_denoise_schedule`` once per-request
        ``sample_solver``, ``flow_shift``, custom ``timesteps``, and
        ``boundary_ratio`` have been resolved in ``Wan22Pipeline.forward()``.
        """
        total_steps = len(timesteps)
        if total_steps <= 0:
            return

        transformers = self._get_transformers(pipeline)
        current_transformer_ids = [id(t) for t in transformers]
        if len(transformers) == 2:
            if boundary_timestep is None:
                n_high = total_steps
            else:
                n_high = int((timesteps >= boundary_timestep).sum())
            n_low = total_steps - n_high
            target_split: tuple[int, int] | None = (n_high, n_low)
        else:
            target_split = None

        needs_re_register = (
            not self._registered
            or current_transformer_ids != self._transformer_ids
            or total_steps != self._last_num_inference_steps
            or target_split != self._last_step_split
        )
        if needs_re_register:
            self.enable(pipeline, num_inference_steps=total_steps, step_split=target_split)
            return

        self._reset_hook_states(transformers)

    def refresh(self, pipeline: Any, num_inference_steps: int, verbose: bool = True) -> None:
        """Refresh MagCache state for a new generation request.

        Clears all cached residuals and resets counters/accumulators across all
        CFG branch contexts. If ``num_inference_steps``, ``pipeline.boundary_ratio``,
        or the active transformer module(s) changed since the last run, re-slices
        the ratio schedule and re-registers hooks cleanly.
        """
        transformers = self._get_transformers(pipeline)
        current_transformer_ids = [id(t) for t in transformers]
        current_boundary_ratio = getattr(pipeline, "boundary_ratio", None)

        needs_re_register = (
            not self._registered
            or current_transformer_ids != self._transformer_ids
            or (num_inference_steps is not None and num_inference_steps != self._last_num_inference_steps)
            or current_boundary_ratio != self._last_boundary_ratio
        )

        if needs_re_register:
            self.enable(pipeline, num_inference_steps=num_inference_steps)
            return

        self._reset_hook_states(transformers)
        self._transformer_id = current_transformer_ids[0] if current_transformer_ids else None
        self._transformer_ids = current_transformer_ids

    def is_enabled(self) -> bool:
        """Check if MagCache is enabled.

        Returns:
            True if enabled, False otherwise.
        """
        return self.enabled

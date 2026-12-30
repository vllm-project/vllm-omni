# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Configuration types and conversion helpers for Cache-DiT."""

from __future__ import annotations

from dataclasses import dataclass

from cache_dit import (
    CalibratorConfig,
    DBCacheConfig,
    ForwardPattern,
    TaylorSeerCalibratorConfig,
)
try:
    from cache_dit import (
        BRACECalibratorConfig,
        FoCaCalibratorConfig,
        HiCacheCalibratorConfig,
    )
except ImportError:
    FoCaCalibratorConfig = None
    HiCacheCalibratorConfig = None
    BRACECalibratorConfig = None
from cache_dit.caching.cache_adapters.cache_adapter import CachedAdapter
from vllm.logger import init_logger

from vllm_omni.diffusion.data import DiffusionCacheConfig

logger = init_logger(__name__)

# Cache window validated for TaylorSeer order 2 on MiniMax-H3 Ref2VA (#8805).
VALIDATED_TAYLORSEER_MAX_CONTINUOUS_CACHED_STEPS = 4


@dataclass
class CacheDiTAdapterConfig:
    """Describe how Cache-DiT wraps a model's transformer blocks."""

    block_forward_patterns: dict[str, ForwardPattern]
    has_separate_cfg: bool = False
    cached_adapter_cls: type[CachedAdapter] | None = None
    check_forward_pattern: bool = True


@dataclass(frozen=True)
class CacheDiTConfig:
    """Cache-DiT-specific projection of the shared diffusion cache config."""

    Fn_compute_blocks: int = 1
    Bn_compute_blocks: int = 0
    max_warmup_steps: int = 4
    max_cached_steps: int = -1
    residual_diff_threshold: float = 0.24
    max_continuous_cached_steps: int = 3
    enable_taylorseer: bool = False
    taylorseer_order: int = 1
    calibrator_type: str | None = None
    hicache_order: int = 2
    hicache_sigma: float = 0.5
    brace_capacity: int = 3
    brace_gamma: float = 0.7
    modality_audio_calibrator: str | None = None
    modality_text_calibrator: str | None = None
    scm_steps_mask_policy: str | None = None
    scm_compute_bins: tuple[int, ...] | None = None
    scm_cache_bins: tuple[int, ...] | None = None
    scm_steps_mask: tuple[int, ...] | None = None
    scm_steps_policy: str = "dynamic"
    force_refresh_step_hint: int | None = None
    force_refresh_step_policy: str = "once"

    @classmethod
    def from_diffusion_config(cls, config: DiffusionCacheConfig) -> CacheDiTConfig:
        """Project the shared config onto fields consumed by Cache-DiT."""

        compute_bins = getattr(config, "scm_compute_bins", None)
        cache_bins = getattr(config, "scm_cache_bins", None)
        explicit_mask = getattr(config, "scm_steps_mask", None)
        return cls(
            Fn_compute_blocks=config.Fn_compute_blocks,
            Bn_compute_blocks=config.Bn_compute_blocks,
            max_warmup_steps=config.max_warmup_steps,
            max_cached_steps=config.max_cached_steps,
            residual_diff_threshold=config.residual_diff_threshold,
            max_continuous_cached_steps=config.max_continuous_cached_steps,
            enable_taylorseer=config.enable_taylorseer,
            taylorseer_order=config.taylorseer_order,
            calibrator_type=getattr(config, "calibrator_type", None),
            hicache_order=getattr(config, "hicache_order", 2),
            hicache_sigma=getattr(config, "hicache_sigma", 0.5),
            brace_capacity=getattr(config, "brace_capacity", 3),
            brace_gamma=getattr(config, "brace_gamma", 0.7),
            modality_audio_calibrator=getattr(config, "modality_audio_calibrator", None),
            modality_text_calibrator=getattr(config, "modality_text_calibrator", None),
            scm_steps_mask_policy=config.scm_steps_mask_policy,
            scm_compute_bins=tuple(compute_bins) if compute_bins is not None else None,
            scm_cache_bins=tuple(cache_bins) if cache_bins is not None else None,
            scm_steps_mask=tuple(explicit_mask) if explicit_mask is not None else None,
            scm_steps_policy=config.scm_steps_policy,
            force_refresh_step_hint=config.force_refresh_step_hint,
            force_refresh_step_policy=config.force_refresh_step_policy,
        )

    def to_db_cache_config(self) -> DBCacheConfig:
        """Build the third-party cache configuration used during installation."""

        return DBCacheConfig(
            # The request step count is supplied by ``CacheDiTBackend.refresh``.
            num_inference_steps=None,
            Fn_compute_blocks=self.Fn_compute_blocks,
            Bn_compute_blocks=self.Bn_compute_blocks,
            max_warmup_steps=self.max_warmup_steps,
            max_cached_steps=self.max_cached_steps,
            max_continuous_cached_steps=self.max_continuous_cached_steps,
            residual_diff_threshold=self.residual_diff_threshold,
            force_refresh_step_hint=self.force_refresh_step_hint,
            force_refresh_step_policy=self.force_refresh_step_policy,
        )

    def to_calibrator_config(self) -> CalibratorConfig | None:
        """Build the optional residual calibrator configuration."""

        cal = (self.calibrator_type or "").strip().lower() or None
        if cal == "plain":
            return None
        if cal == "foca":
            if FoCaCalibratorConfig is None:
                raise ValueError("calibrator_type='foca' requires cache-dit with FoCaCalibratorConfig support.")
            logger.info("FoCa calibrator enabled")
            return FoCaCalibratorConfig()
        if cal == "hicache":
            if HiCacheCalibratorConfig is None:
                raise ValueError("calibrator_type='hicache' requires cache-dit with HiCacheCalibratorConfig support.")
            logger.info("HiCache calibrator enabled (order=%s, sigma=%s)", self.hicache_order, self.hicache_sigma)
            return HiCacheCalibratorConfig(
                hicache_order=self.hicache_order,
                hicache_sigma=self.hicache_sigma,
            )
        if cal == "brace":
            if BRACECalibratorConfig is None:
                raise ValueError("calibrator_type='brace' requires cache-dit with BRACECalibratorConfig support.")
            logger.info("BRACE calibrator enabled (capacity=%s, gamma=%s)", self.brace_capacity, self.brace_gamma)
            return BRACECalibratorConfig(
                brace_capacity=self.brace_capacity,
                brace_gamma=self.brace_gamma,
            )
        if cal not in (None, "taylorseer"):
            raise ValueError(
                f"Unsupported calibrator_type={self.calibrator_type!r}. "
                "Expected one of ['taylorseer', 'foca', 'hicache', 'brace', 'plain']."
            )
        if not self.enable_taylorseer and cal != "taylorseer":
            return None

        logger.info("TaylorSeer enabled with order=%s", self.taylorseer_order)
        if self.taylorseer_order > 2:
            logger.warning(
                "TaylorSeer order=%s has no validated cache window (#8805 "
                "validated order 2 with max_continuous_cached_steps<=%s); "
                "disable enable_taylorseer unless this configuration has "
                "been validated.",
                self.taylorseer_order,
                VALIDATED_TAYLORSEER_MAX_CONTINUOUS_CACHED_STEPS,
            )
        elif (
            self.taylorseer_order == 2
            and self.max_continuous_cached_steps > VALIDATED_TAYLORSEER_MAX_CONTINUOUS_CACHED_STEPS
        ):
            logger.warning(
                "TaylorSeer order=2 with max_continuous_cached_steps=%s "
                "exceeds the validated cache window (order=2 with "
                "max_continuous_cached_steps=%s): order-2 extrapolation error "
                "grows quadratically with consecutive cached steps and can "
                "produce localized artifacts on Ref2VA videos (#8805). "
                "Disable enable_taylorseer for longer cache windows.",
                self.max_continuous_cached_steps,
                VALIDATED_TAYLORSEER_MAX_CONTINUOUS_CACHED_STEPS,
            )
        return TaylorSeerCalibratorConfig(taylorseer_order=self.taylorseer_order)


__all__ = [
    "CacheDiTAdapterConfig",
    "CacheDiTConfig",
    "VALIDATED_TAYLORSEER_MAX_CONTINUOUS_CACHED_STEPS",
]

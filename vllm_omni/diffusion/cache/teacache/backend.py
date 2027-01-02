# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""
TeaCache backend implementation.

This module provides the TeaCache backend that implements the CacheBackend
interface using the hooks-based TeaCache system.
"""

from typing import Any, Protocol

import torch.nn as nn
from vllm.logger import init_logger

from vllm_omni.diffusion.cache.base import CacheBackend
from vllm_omni.diffusion.cache.teacache.config import _MODEL_COEFFICIENTS, TeaCacheConfig
from vllm_omni.diffusion.cache.teacache.hook import TeaCacheHook, apply_teacache_hook
from vllm_omni.diffusion.data import DiffusionCacheConfig

logger = init_logger(__name__)


class _MammothModa2TeaCachePipeline(Protocol):
    gen_transformer: nn.Module
    transformer: nn.Module


def enable_hunyuan_image3_teacache(pipeline: Any, config: DiffusionCacheConfig) -> None:
    """
    Enable TeaCache for HunyuanImage3 model.

    HunyuanImage3 uses a GPT-based architecture with KV cache, which is incompatible
    with the standard hook-based TeaCache approach. Instead, we store the TeaCacheConfig
    on the pipeline so the denoising loop can implement caching directly.
    """
    teacache_config = TeaCacheConfig(
        transformer_type="HunyuanImage3Pipeline",
        rel_l1_thresh=config.rel_l1_thresh,
        coefficients=config.coefficients,
    )
    pipeline._tea_cache_config = teacache_config

    logger.info(f"TeaCache enabled for HunyuanImage3 with rel_l1_thresh={teacache_config.rel_l1_thresh}")


def enable_bagel_teacache(pipeline: Any, config: DiffusionCacheConfig) -> None:
    """
    Enable TeaCache for Bagel model.
    """
    teacache_config = TeaCacheConfig(
        transformer_type="Bagel",
        rel_l1_thresh=config.rel_l1_thresh,
        coefficients=config.coefficients,
    )
    transformer = pipeline.bagel
    apply_teacache_hook(transformer, teacache_config)
    pipeline.transformer = transformer

    logger.info(
        f"TeaCache applied with rel_l1_thresh={teacache_config.rel_l1_thresh}, "
        f"transformer_class={teacache_config.transformer_type}"
    )


def enable_mammoth_moda2_teacache(pipeline: _MammothModa2TeaCachePipeline, config: DiffusionCacheConfig) -> None:
    """Enable TeaCache for MammothModa2's DiT stage."""
    teacache_config = TeaCacheConfig(
        transformer_type="MammothModa2Transformer2DModel",
        rel_l1_thresh=config.rel_l1_thresh,
        coefficients=config.coefficients,
    )
    transformer = pipeline.gen_transformer
    apply_teacache_hook(transformer, teacache_config)
    pipeline.transformer = transformer

    logger.info(
        f"TeaCache applied with rel_l1_thresh={teacache_config.rel_l1_thresh}, "
        f"transformer_class={teacache_config.transformer_type}"
    )


def enable_sensenova_u1_teacache(pipeline: Any, config: DiffusionCacheConfig) -> None:
    """Enable TeaCache for SenseNova-U1 denoising forwards."""
    teacache_config = TeaCacheConfig(
        transformer_type="SenseNovaU1ForCausalLM",
        rel_l1_thresh=config.rel_l1_thresh,
        coefficients=config.coefficients,
    )
    transformer = pipeline.denoising_transformer
    apply_teacache_hook(transformer, teacache_config)

    logger.info(
        f"TeaCache applied with rel_l1_thresh={teacache_config.rel_l1_thresh}, "
        f"transformer_class={teacache_config.transformer_type}"
    )


def enable_minimax_h3_teacache(pipeline: Any, config: DiffusionCacheConfig) -> None:
    """Enable TeaCache for the calibrated MiniMax-H3 FL2VA partition."""
    partition = getattr(pipeline, "partition", None)
    if partition == "ref2va":
        raise ValueError(
            "TeaCache only supports the MiniMax-H3 FL2VA partition; Ref2VA TeaCache has not been calibrated"
        )
    if partition not in {"fl2va", "combined"}:
        raise ValueError(f"Unsupported MiniMax-H3 partition for TeaCache: {partition!r}")

    teacache_config = TeaCacheConfig(
        transformer_type="MiniMaxH3DiTModel",
        rel_l1_thresh=config.rel_l1_thresh,
        coefficients=config.coefficients,
    )
    apply_teacache_hook(pipeline.transformer, teacache_config)

    if partition == "combined":
        logger.warning(
            "TeaCache is enabled only for MiniMax-H3 FL2VA; "
            "Ref2VA requests on this combined pipeline will run without TeaCache"
        )
    logger.info(
        f"TeaCache applied with rel_l1_thresh={teacache_config.rel_l1_thresh}, "
        "transformer_class=MiniMaxH3DiTModel, partition=FL2VA"
    )


def enable_ming_image_teacache(pipeline: Any, config: DiffusionCacheConfig) -> None:
    """Use the Design or Design-Layer calibration for the shared Ming transformer."""
    threshold = 0.13 if config.rel_l1_thresh is None and pipeline.is_layer_decomposition else config.rel_l1_thresh
    coefficients = config.coefficients
    if coefficients is None and pipeline.is_layer_decomposition:
        coefficients = _MODEL_COEFFICIENTS["MingImageTransformer2DModel:Design-Layer"]
    teacache_config = TeaCacheConfig(
        transformer_type="MingImageTransformer2DModel",
        rel_l1_thresh=threshold,
        coefficients=coefficients,
    )
    apply_teacache_hook(pipeline.transformer, teacache_config)
    logger.info(
        "TeaCache applied to Ming-Image variant=%s with rel_l1_thresh=%s",
        "Design-Layer" if pipeline.is_layer_decomposition else "Design",
        teacache_config.rel_l1_thresh,
    )


def enable_flux2_klein_teacache(pipeline: Any, config: DiffusionCacheConfig) -> None:
    """
    Enable TeaCache for Flux2 Klein model.
    """
    teacache_config = TeaCacheConfig(
        transformer_type="Flux2Klein",
        rel_l1_thresh=config.rel_l1_thresh,
        coefficients=config.coefficients,
    )
    transformer = pipeline.transformer

    apply_teacache_hook(transformer, teacache_config)

    logger.info(
        f"TeaCache applied with rel_l1_thresh={teacache_config.rel_l1_thresh}, "
        f"transformer_class={teacache_config.transformer_type}"
    )


def enable_kandinsky6_teacache(pipeline: Any, config: DiffusionCacheConfig) -> None:
    """TeaCache for Kandinsky 6 via the denoise-loop step cache.

    Coefficients are uncalibrated (see ``K6_TEACACHE_COEFFICIENTS``).
    """
    from vllm_omni.diffusion.models.kandinsky6.cache_accel import attach_tea_cache

    attach_tea_cache(
        pipeline.transformer,
        rel_l1_thresh=config.rel_l1_thresh if config.rel_l1_thresh is not None else 0.2,
        coefficients=tuple(config.coefficients) if config.coefficients is not None else None,
    )
    logger.info(
        "TeaCache: Kandinsky 6 step-cache attached (uncalibrated coefficients, thresh=%s)",
        config.rel_l1_thresh,
    )


def enable_wan_teacache(pipeline: Any, config: DiffusionCacheConfig) -> None:
    """Enable experimental stage-local caching for Wan 1.3B T2V."""
    import torch

    parallel = pipeline.od_config.parallel_config
    transformer = pipeline.transformer
    if transformer is None:
        raise ValueError("Wan TeaCache is limited to the single-expert Wan2.1 T2V 1.3B architecture")
    model_config = transformer.config
    if (
        pipeline.has_transformer_2
        or pipeline.expand_timesteps
        or pipeline.is_dmd
        or model_config.in_channels != 16
        or model_config.num_layers != 30
        or model_config.num_attention_heads != 12
        or model_config.attention_head_dim != 128
    ):
        raise ValueError("Wan TeaCache is limited to the single-expert Wan2.1 T2V 1.3B architecture")
    if (
        parallel.pipeline_parallel_size not in (1, 2)
        or parallel.cfg_parallel_size not in (1, 2)
        or parallel.tensor_parallel_size != 1
        or parallel.sequence_parallel_size != 1
        or getattr(pipeline.od_config, "quantization_config", None) is not None
        or getattr(pipeline.od_config, "quantization", None) is not None
        or transformer.dtype != torch.bfloat16
    ):
        raise ValueError("Wan TeaCache requires BF16, PP/CFG sizes 1 or 2, TP=SP=1 and no quantization")
    if config.wan_profile is not None:
        from vllm_omni.diffusion.cache.teacache.wan_profile import stage_config
        from vllm_omni.diffusion.distributed.parallel_state import get_pp_group

        if config.coefficients is not None or config.rel_l1_thresh is not None:
            raise ValueError("Wan profile cannot be combined with global coefficients or threshold overrides")
        teacache_config = stage_config(
            config.wan_profile,
            model=str(pipeline.od_config.model),
            revision=pipeline.od_config.revision,
            pp_size=parallel.pipeline_parallel_size,
            cfg_size=parallel.cfg_parallel_size,
            pp_rank=get_pp_group().rank_in_group,
        )
        apply_teacache_hook(transformer, teacache_config)
        return
    if config.coefficients is None:
        raise ValueError(
            "Wan TeaCache has no qualified default profile; explicit experimental coefficients are required"
        )
    apply_teacache_hook(
        transformer,
        TeaCacheConfig(
            transformer_type="WanTransformer3DModel",
            rel_l1_thresh=config.rel_l1_thresh,
            coefficients=config.coefficients,
        ),
    )


CUSTOM_TEACACHE_ENABLERS = {
    "Wan22Pipeline": enable_wan_teacache,
    "BagelPipeline": enable_bagel_teacache,
    "Flux2KleinPipeline": enable_flux2_klein_teacache,
    "HunyuanImage3Pipeline": enable_hunyuan_image3_teacache,
    "MingImageDiffusionPipeline": enable_ming_image_teacache,
    "MammothModa2DiTPipeline": enable_mammoth_moda2_teacache,
    "Kandinsky6TI2VAPipeline": enable_kandinsky6_teacache,
    "MiniMaxH3Pipeline": enable_minimax_h3_teacache,
    "SenseNovaU1Pipeline": enable_sensenova_u1_teacache,
}


class TeaCacheBackend(CacheBackend):
    """
    TeaCache implementation using hooks.

    TeaCache (Timestep Embedding Aware Cache) is an adaptive caching technique
    that speeds up diffusion inference by reusing transformer block computations
    when consecutive timestep embeddings are similar.

    The backend applies TeaCache hooks to the transformer which intercept the
    forward pass and implement the caching logic transparently.

    Example:
        >>> from vllm_omni.diffusion.data import DiffusionCacheConfig
        >>> backend = TeaCacheBackend(DiffusionCacheConfig(rel_l1_thresh=0.2))
        >>> backend.enable(pipeline)
        >>> # Generate with cache enabled
        >>> backend.refresh(pipeline, num_inference_steps=50)  # Refresh before each generation
        >>> # Access config attributes: backend.config.rel_l1_thresh
    """

    def enable(self, pipeline: Any) -> None:
        """
        Enable TeaCache on transformer using hooks.

        This creates a TeaCacheConfig from the backend's DiffusionCacheConfig
        and applies the TeaCache hook to the transformer.

        Args:
            pipeline: Diffusion pipeline instance. Extracts transformer and transformer_type:
                     - transformer: pipeline.transformer
                     - transformer_type: pipeline.transformer.__class__.__name__
        """
        # Helper to get pipeline class name
        pipeline_type = pipeline.__class__.__name__

        # Check for pipeline-level custom enablers
        if pipeline_type in CUSTOM_TEACACHE_ENABLERS:
            logger.info(f"Using custom TeaCache enabler for model: {pipeline_type}")
            CUSTOM_TEACACHE_ENABLERS[pipeline_type](pipeline, self.config)
        elif type(getattr(pipeline, "transformer", None)).__name__ == "WanTransformer3DModel":
            # The Wan extractor is keyed by transformer class, which other Wan
            # pipelines (DMD, I2V) share; only Wan22Pipeline has validated guards.
            raise ValueError(
                f"Wan TeaCache supports only Wan22Pipeline (Wan2.1 T2V 1.3B); {pipeline_type} is not supported"
            )
        else:
            transformer = pipeline.transformer
            transformer_type = transformer.__class__.__name__

            # Create TeaCacheConfig from DiffusionCacheConfig with transformer_type
            # Access parameters via attribute access: config.rel_l1_thresh
            try:
                teacache_config = TeaCacheConfig(
                    transformer_type=transformer_type,
                    rel_l1_thresh=self.config.rel_l1_thresh,
                    coefficients=self.config.coefficients,
                )
            except Exception as e:
                logger.error(f"Failed to create TeaCacheConfig: {e}")
                raise ValueError(
                    f"Invalid TeaCache configuration: {e}. "
                    f"Expected keys: rel_l1_thresh, coefficients (optional). "
                    f"transformer_type is automatically extracted from pipeline.transformer.__class__.__name__."
                )

            # Apply hook to transformer
            apply_teacache_hook(transformer, teacache_config)

            logger.info(
                f"TeaCache applied with rel_l1_thresh={teacache_config.rel_l1_thresh}, "
                f"transformer_class={teacache_config.transformer_type}"
            )

        # Mark as enabled
        self.enabled = True

    def refresh(self, pipeline: Any, num_inference_steps: int, verbose: bool = True) -> None:
        """
        Refresh TeaCache state for new generation.

        Clears all cached residuals and resets counters/accumulators.
        Should be called before each generation to ensure clean state.

        Args:
            pipeline: Diffusion pipeline instance. Extracts transformer via pipeline.transformer.
            num_inference_steps: Number of inference steps for the current generation.
                                Currently not used by TeaCache but accepted for interface consistency.
            verbose: Whether to log refresh operations (default: True)
        """
        # HunyuanImage3: tea cache state is managed inside the denoising loop,
        # so refresh is a no-op (state is re-initialized every __call__).
        if (
            hasattr(pipeline, "_tea_cache_config")
            and isinstance(pipeline._tea_cache_config, TeaCacheConfig)
            and pipeline.__class__.__name__ == "HunyuanImage3Pipeline"
        ):
            if verbose:
                logger.debug(f"TeaCache state refreshed for HunyuanImage3 (num_inference_steps={num_inference_steps})")
            return

        # Extract transformer from pipeline
        transformer = pipeline.transformer
        if not hasattr(transformer, "_hook_registry") and hasattr(pipeline, "denoising_transformer"):
            transformer = pipeline.denoising_transformer

        if hasattr(transformer, "_hook_registry"):
            hook = transformer._hook_registry.get_hook(TeaCacheHook._HOOK_NAME)
            if hook is not None:
                transformer._hook_registry.reset_hook(TeaCacheHook._HOOK_NAME)
                if verbose:
                    logger.debug(f"TeaCache state refreshed (num_inference_steps={num_inference_steps})")
            else:
                if verbose:
                    logger.warning("TeaCache hook not found, nothing to refresh")
        else:
            if verbose:
                logger.warning("Transformer has no hook registry, TeaCache may not be applied")

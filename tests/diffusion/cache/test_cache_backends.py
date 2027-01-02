# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""
Unit tests for cache backends (cache-dit and teacache).

This module tests the cache backend implementations:
- CacheDiTBackend: cache-dit acceleration backend
- TeaCacheBackend: TeaCache hook-based backend
- Cache selector function: get_cache_backend
- DiffusionCacheConfig: configuration dataclass
"""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import cache_dit
import pytest
import torch
from cache_dit import DBCacheConfig, ForwardPattern
from cache_dit.caching.cache_contexts.cache_manager import CachedContextManager

from vllm_omni.diffusion.cache.cachedit import (
    CacheDiTAdapterConfig,
    CacheDiTBackend,
    CacheDiTConfig,
    cache_summary,
    set_separate_cfg,
)
from vllm_omni.diffusion.cache.cachedit.backend import _clear_steps_computation_mask
from vllm_omni.diffusion.cache.magcache import MagCacheBackend
from vllm_omni.diffusion.cache.selector import get_cache_backend
from vllm_omni.diffusion.cache.teacache import TeaCacheBackend
from vllm_omni.diffusion.cache.teacache.backend import enable_ming_image_teacache
from vllm_omni.diffusion.cache.teacache.config import _MODEL_COEFFICIENTS
from vllm_omni.diffusion.data import DiffusionCacheConfig

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class TestCacheDiTBackend:
    """Test CacheDiTBackend implementation."""

    def test_config_projection_contains_only_cache_dit_fields(self):
        shared_config = DiffusionCacheConfig(
            Fn_compute_blocks=4,
            max_warmup_steps=8,
            rel_l1_thresh=0.3,
        )

        config = CacheDiTConfig.from_diffusion_config(shared_config)

        assert config.Fn_compute_blocks == 4
        assert config.max_warmup_steps == 8
        assert not hasattr(config, "rel_l1_thresh")

    def test_init_with_dict(self):
        """Test initialization with dictionary config."""
        config_dict = {"Fn_compute_blocks": 4, "max_warmup_steps": 8}
        backend = CacheDiTBackend(config_dict)
        assert backend.config.Fn_compute_blocks == 4
        assert backend.config.max_warmup_steps == 8
        assert backend.enabled is False

    def test_init_with_config_object(self):
        """Test initialization with DiffusionCacheConfig object."""
        config = DiffusionCacheConfig(Fn_compute_blocks=4)
        backend = CacheDiTBackend(config)
        assert backend.config.Fn_compute_blocks == 4
        assert backend.enabled is False

    @patch("vllm_omni.diffusion.cache.cachedit.backend.BlockAdapter")
    @patch("vllm_omni.diffusion.cache.cachedit.backend.cache_dit")
    def test_enable_single_transformer(self, mock_cache_dit, mock_block_adapter):
        """Test enabling cache-dit on single-transformer pipeline."""
        # Mock pipeline
        mock_pipeline = Mock()
        mock_pipeline.__class__.__name__ = "DiTPipeline"
        mock_transformer = Mock()
        mock_transformer._cache_dit_adapter_config = CacheDiTAdapterConfig(
            block_forward_patterns={
                "layers": ForwardPattern.Pattern_0,
            },
        )

        mock_pipeline.transformer = mock_transformer

        # Mock cache_dit functions
        mock_cache_dit.enable_cache = Mock()
        mock_cache_dit.refresh_context = Mock()

        backend = CacheDiTBackend({"Fn_compute_blocks": 2})
        backend.enable(mock_pipeline)

        # Verify cache-dit was enabled
        assert backend.enabled is True
        assert backend._refresh_funcs
        mock_cache_dit.enable_cache.assert_called_once()

    @patch("vllm_omni.diffusion.cache.cachedit.backend.BlockAdapter")
    @patch("vllm_omni.diffusion.cache.cachedit.backend.cache_dit")
    def test_lifecycle_applies_to_every_declared_dit(self, mock_cache_dit, mock_block_adapter):
        """Combined pipelines manage every exact Cache-DiT target."""
        pipeline = Mock()
        pipeline.__class__.__name__ = "MiniMaxH3Pipeline"
        pipeline._dit_modules = ["transformer", "transformers_ref"]
        pipeline.transformer = Mock()
        pipeline.transformers_ref = Mock()
        for transformer in (pipeline.transformer, pipeline.transformers_ref):
            transformer._cache_dit_adapter_config = CacheDiTAdapterConfig(
                block_forward_patterns={"blocks": ForwardPattern.Pattern_3}
            )
        installed_adapters = [Mock(), Mock()]
        mock_block_adapter.side_effect = installed_adapters

        backend = CacheDiTBackend({"Fn_compute_blocks": 2})
        backend.enable(pipeline)
        backend.refresh(pipeline, num_inference_steps=20)
        backend.disable(pipeline)

        assert mock_cache_dit.enable_cache.call_count == 2
        assert mock_cache_dit.refresh_context.call_count == 2
        assert {call.args[0] for call in mock_cache_dit.refresh_context.call_args_list} == {
            pipeline.transformer,
            pipeline.transformers_ref,
        }
        assert [call.args[0] for call in mock_cache_dit.disable_cache.call_args_list] == installed_adapters
        assert backend._refresh_funcs == []
        assert backend._cache_targets == []
        assert not backend.is_enabled()

    @patch("vllm_omni.diffusion.cache.cachedit.backend.cache_dit")
    def test_summary_skips_uncached_nested_dit(self, mock_cache_dit):
        """Only DiT modules with an active Cache-DiT context are summarized."""
        language_model = Mock()
        language_model._is_cached = False
        transformer = Mock()
        transformer._is_cached = True
        transformer.language_model = language_model
        pipeline = SimpleNamespace(
            _dit_modules=["transformer.language_model", "transformer"],
            transformer=transformer,
        )

        cache_summary(pipeline)

        mock_cache_dit.summary.assert_called_once_with(transformer, details=True)

    @patch("vllm_omni.diffusion.cache.cachedit.backend.BlockAdapter")
    @patch("vllm_omni.diffusion.cache.cachedit.backend.cache_dit")
    def test_enable_and_refresh_nested_declared_dit(self, mock_cache_dit, mock_block_adapter):
        """Dotted component paths resolve to their nested DiT module."""
        transformer = Mock()
        transformer._cache_dit_adapter_config = CacheDiTAdapterConfig(
            block_forward_patterns={"blocks": ForwardPattern.Pattern_3}
        )
        pipeline = SimpleNamespace(
            _dit_modules=["language_model.model"],
            language_model=SimpleNamespace(model=transformer),
        )

        backend = CacheDiTBackend({"Fn_compute_blocks": 2})
        backend.enable(pipeline)
        backend.refresh(pipeline, num_inference_steps=20)

        cache_summary(pipeline)
        mock_cache_dit.enable_cache.assert_called_once()
        mock_cache_dit.refresh_context.assert_called_once_with(
            transformer,
            num_inference_steps=20,
            verbose=True,
        )
        mock_cache_dit.summary.assert_called_once_with(
            mock_block_adapter.return_value,
            details=True,
        )

    @patch("vllm_omni.diffusion.cache.cachedit.backend.logger")
    @patch("vllm_omni.diffusion.cache.cachedit.backend.cache_dit")
    def test_enable_without_model_adapter_uses_cache_dit_registry(self, mock_cache_dit, mock_logger):
        """A missing model-declared adapter falls back to Cache-DiT's registry."""

        class BuiltinTransformer:
            pass

        class BuiltinPipeline:
            transformer = BuiltinTransformer()

        pipeline = BuiltinPipeline()
        backend = CacheDiTBackend({"Fn_compute_blocks": 2})

        backend.enable(pipeline)

        assert backend.enabled is True
        assert backend._refresh_funcs
        assert mock_cache_dit.enable_cache.call_args.args[0] is pipeline.transformer
        mock_logger.info.assert_any_call(
            "Transformer %s does not declare _cache_dit_adapter_config; "
            "falling back to Cache-DiT's built-in adapter registry.",
            "BuiltinTransformer",
        )

    @patch("vllm_omni.diffusion.cache.cachedit.backend.cache_dit")
    def test_enable_without_compatible_adapter_has_contextual_error(self, mock_cache_dit):
        """An unsupported fallback reports both pipeline and transformer names."""

        class UnsupportedTransformer:
            pass

        class UnsupportedPipeline:
            transformer = UnsupportedTransformer()

        pipeline = UnsupportedPipeline()
        backend = CacheDiTBackend({"Fn_compute_blocks": 2})
        mock_cache_dit.enable_cache.side_effect = ValueError("unsupported")

        with pytest.raises(
            ValueError,
            match=(
                "Failed to enable Cache-DiT for pipeline UnsupportedPipeline with transformer UnsupportedTransformer"
            ),
        ) as exc_info:
            backend.enable(pipeline)

        assert isinstance(exc_info.value.__cause__, ValueError)
        assert backend.enabled is False
        assert backend._refresh_funcs == []

    @patch("vllm_omni.diffusion.cache.cachedit.backend.BlockAdapter")
    @patch("vllm_omni.diffusion.cache.cachedit.backend.cache_dit")
    def test_refresh(self, mock_cache_dit, mock_block_adapter):
        """Test refreshing cache context with SCM mask policy updates."""
        # Mock pipeline
        mock_pipeline = Mock()
        mock_pipeline.__class__.__name__ = "DiTPipeline"
        mock_transformer = Mock()
        mock_pipeline.transformer = mock_transformer
        mock_transformer._cache_dit_adapter_config = CacheDiTAdapterConfig(
            block_forward_patterns={
                "layers": ForwardPattern.Pattern_0,
            },
        )

        # Mock cache_dit functions
        mock_cache_dit.enable_cache = Mock()
        mock_cache_dit.refresh_context = Mock()
        mock_steps_mask_50 = [1, 0, 1, 0, 1] * 10  # Mock mask for 50 steps
        mock_steps_mask_100 = [1, 0, 1, 0, 1] * 20  # Mock mask for 100 steps
        mock_cache_dit.steps_mask = Mock(side_effect=[mock_steps_mask_50, mock_steps_mask_100])

        # Enable cache-dit with SCM enabled (using mask policy)
        config = DiffusionCacheConfig(
            scm_steps_mask_policy="fast",
            scm_steps_policy="dynamic",
        )
        backend = CacheDiTBackend(config)
        backend.enable(mock_pipeline)

        # First refresh with 50 steps
        backend.refresh(mock_pipeline, num_inference_steps=50)
        # Verify steps_mask was called with mask policy (not direct steps mask)
        mock_cache_dit.steps_mask.assert_called_with(mask_policy="fast", total_steps=50)
        assert mock_cache_dit.steps_mask.call_count == 1

        # Verify refresh_context was called with cache_config (SCM path)
        mock_cache_dit.refresh_context.assert_called_once()
        call_args = mock_cache_dit.refresh_context.call_args
        assert call_args[0][0] == mock_transformer
        # Check that cache_config was passed (not num_inference_steps directly when SCM is enabled)
        assert "cache_config" in call_args[1]
        cache_config_arg = call_args[1]["cache_config"]
        assert cache_config_arg is not None

        # Change num_inference_steps and refresh again
        mock_cache_dit.refresh_context.reset_mock()
        backend.refresh(mock_pipeline, num_inference_steps=100)

        # Verify steps_mask was called again with new num_inference_steps (using mask policy)
        assert mock_cache_dit.steps_mask.call_count == 2
        # Check the last call was with 100 steps and mask policy
        assert mock_cache_dit.steps_mask.call_args_list[-1].kwargs["total_steps"] == 100
        assert mock_cache_dit.steps_mask.call_args_list[-1].kwargs["mask_policy"] == "fast"

        # Verify refresh_context was called again with updated mask
        mock_cache_dit.refresh_context.assert_called_once()
        call_args = mock_cache_dit.refresh_context.call_args
        assert call_args[0][0] == mock_transformer
        assert "cache_config" in call_args[1]
        assert mock_cache_dit.refresh_context.call_count == 1

    @patch("vllm_omni.diffusion.cache.cachedit.backend.BlockAdapter")
    @patch("vllm_omni.diffusion.cache.cachedit.backend.cache_dit")
    def test_refresh_resets_same_step_count(self, mock_cache_dit, mock_block_adapter):
        """Every generation must reset context, even when the step count is unchanged."""
        mock_pipeline = Mock()
        mock_pipeline.__class__.__name__ = "DiTPipeline"
        mock_pipeline.transformer = Mock()
        mock_pipeline.transformer._cache_dit_adapter_config = CacheDiTAdapterConfig(
            block_forward_patterns={"layers": ForwardPattern.Pattern_0}
        )

        backend = CacheDiTBackend(DiffusionCacheConfig())
        backend.enable(mock_pipeline)
        backend.refresh(mock_pipeline, num_inference_steps=20)
        backend.refresh(mock_pipeline, num_inference_steps=20)

        assert mock_cache_dit.refresh_context.call_count == 2

    @patch("vllm_omni.diffusion.cache.cachedit.backend.BlockAdapter")
    @patch("vllm_omni.diffusion.cache.cachedit.backend.cache_dit")
    def test_refresh_rearms_force_refresh_hint(self, mock_cache_dit, mock_block_adapter):
        """A once hint must be restored for every repeated request."""
        pipeline = Mock()
        pipeline.__class__.__name__ = "DiTPipeline"
        pipeline.transformer = Mock()
        pipeline.transformer._cache_dit_adapter_config = CacheDiTAdapterConfig(
            block_forward_patterns={"layers": ForwardPattern.Pattern_0}
        )

        config = DiffusionCacheConfig(
            force_refresh_step_hint=7,
            force_refresh_step_policy="once",
        )
        backend = CacheDiTBackend(config)
        backend.enable(pipeline)
        backend.refresh(pipeline, num_inference_steps=20)
        backend.refresh(pipeline, num_inference_steps=20)

        assert mock_cache_dit.refresh_context.call_count == 2
        for call in mock_cache_dit.refresh_context.call_args_list:
            refresh_config = call.kwargs["cache_config"]
            assert refresh_config.force_refresh_step_hint == 7
            assert refresh_config.force_refresh_step_policy == "once"

    @patch("vllm_omni.diffusion.cache.cachedit.backend.BlockAdapter")
    @patch("vllm_omni.diffusion.cache.cachedit.backend.cache_dit")
    def test_enable_hunyuan_pipeline_uses_model_transformer(self, mock_cache_dit, mock_block_adapter):
        """Test HunyuanImage3 uses pipeline.transformer for cache enable/refresh.

        NOTE: HunyuanImage3 no longer has a custom enabler, so this tests against the generic path.
        """
        mock_pipeline = Mock()
        mock_pipeline.__class__.__name__ = "HunyuanImage3Pipeline"
        mock_pipeline.model = Mock()
        mock_pipeline.model.layers = Mock()
        mock_pipeline.model._cache_dit_adapter_config = CacheDiTAdapterConfig(
            block_forward_patterns={
                "layers": ForwardPattern.Pattern_4,
            },
        )
        # NOTE: pipe.transformer is pipe.model in HunyuanImage3Pipelines
        mock_pipeline.transformer = mock_pipeline.model
        mock_cache_dit.enable_cache = Mock()
        mock_cache_dit.refresh_context = Mock()

        backend = CacheDiTBackend({"Fn_compute_blocks": 2})
        backend.enable(mock_pipeline)

        assert backend.enabled is True
        assert backend._refresh_funcs
        mock_block_adapter.assert_called_once()
        adapter_kwargs = mock_block_adapter.call_args.kwargs
        assert adapter_kwargs["transformer"] is mock_pipeline.model
        assert len(adapter_kwargs["blocks"]) == 1
        assert adapter_kwargs["blocks"][0] == mock_pipeline.model.layers
        assert adapter_kwargs["forward_pattern"][0] == ForwardPattern.Pattern_4
        mock_cache_dit.enable_cache.assert_called_once()

        backend.refresh(mock_pipeline, num_inference_steps=12)
        mock_cache_dit.refresh_context.assert_called_once()
        call_args = mock_cache_dit.refresh_context.call_args
        assert call_args[0][0] is mock_pipeline.model
        assert call_args[1]["num_inference_steps"] == 12

    @patch("vllm_omni.diffusion.cache.cachedit.backend.BlockAdapter")
    @patch("vllm_omni.diffusion.cache.cachedit.backend.cache_dit")
    def test_enable_pipeline_uses_fused_blocks(self, mock_cache_dit, mock_block_adapter):
        """Generic cache path should pick up ``transformer.fused_blocks``."""
        mock_pipeline = Mock()
        mock_pipeline.__class__.__name__ = "FakeFusedBlocksPipeline"
        mock_pipeline.transformer = Mock()
        mock_pipeline.transformer.fused_blocks = Mock()
        mock_pipeline.transformer._cache_dit_adapter_config = CacheDiTAdapterConfig(
            block_forward_patterns={
                "fused_blocks": ForwardPattern.Pattern_0,
            },
            has_separate_cfg=True,
        )

        mock_cache_dit.enable_cache = Mock()
        mock_cache_dit.refresh_context = Mock()

        backend = CacheDiTBackend({"Fn_compute_blocks": 2})
        backend.enable(mock_pipeline)

        assert backend.enabled is True
        assert backend._refresh_funcs
        mock_block_adapter.assert_called_once()
        adapter_kwargs = mock_block_adapter.call_args.kwargs
        assert adapter_kwargs["transformer"] is mock_pipeline.transformer
        assert len(adapter_kwargs["blocks"]) == 1
        assert adapter_kwargs["blocks"][0] == mock_pipeline.transformer.fused_blocks
        assert adapter_kwargs["forward_pattern"][0] == ForwardPattern.Pattern_0
        assert adapter_kwargs["has_separate_cfg"] is True
        mock_cache_dit.enable_cache.assert_called_once()

        backend.refresh(mock_pipeline, num_inference_steps=12)
        mock_cache_dit.refresh_context.assert_called_once()
        call_args = mock_cache_dit.refresh_context.call_args
        assert call_args[0][0] is mock_pipeline.transformer
        assert call_args[1]["num_inference_steps"] == 12

    @pytest.mark.parametrize("num_inference_steps", [1, 7])
    @patch("vllm_omni.diffusion.cache.cachedit.backend.BlockAdapter")
    @patch("vllm_omni.diffusion.cache.cachedit.backend.cache_dit")
    def test_refresh_scm_bypassed_for_unsupported_step_counts(
        self, mock_cache_dit, mock_block_adapter, num_inference_steps
    ):
        """Ensure SCM is bypassed when num_inference_steps < 8 and not in (4, 6),
        because cache_dit.steps_mask() raises for unsupported step count.
        For these cases, we fall back to the non-SCM path to avoid crashing.
        """
        mock_pipeline = Mock()
        mock_pipeline.__class__.__name__ = "DiTPipeline"
        mock_transformer = Mock()
        mock_pipeline.transformer = mock_transformer
        mock_transformer._cache_dit_adapter_config = CacheDiTAdapterConfig(
            block_forward_patterns={
                "layers": ForwardPattern.Pattern_0,
            },
        )

        mock_cache_dit.enable_cache = Mock()
        mock_cache_dit.refresh_context = Mock()
        mock_cache_dit.steps_mask = cache_dit.steps_mask

        # Create a cache config with an scm policy & enable it
        config = DiffusionCacheConfig(scm_steps_mask_policy="fast")
        backend = CacheDiTBackend(config)
        backend.enable(mock_pipeline)

        backend.refresh(mock_pipeline, num_inference_steps=num_inference_steps)

        mock_cache_dit.refresh_context.assert_called_once()
        call_args = mock_cache_dit.refresh_context.call_args
        # Ensure that we properly guard, i.e., cache config is filtered
        assert call_args[0][0] == mock_transformer
        assert call_args[1]["num_inference_steps"] == num_inference_steps
        assert "cache_config" not in call_args[1]


class _TinySCMBlock(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(4, 4)

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        return hidden_states + 0.01 * self.proj(hidden_states)


class _TinySCMTransformer(torch.nn.Module):
    _cache_dit_adapter_config = CacheDiTAdapterConfig(
        block_forward_patterns={"blocks": ForwardPattern.Pattern_3},
        check_forward_pattern=False,
    )

    def __init__(self, num_blocks: int = 3) -> None:
        super().__init__()
        self.blocks = torch.nn.ModuleList([_TinySCMBlock() for _ in range(num_blocks)])

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            hidden_states = block(hidden_states)
        return hidden_states


class _TinyDualBlockListSCMTransformer(torch.nn.Module):
    _cache_dit_adapter_config = CacheDiTAdapterConfig(
        block_forward_patterns={
            "transformer_blocks": ForwardPattern.Pattern_3,
            "single_transformer_blocks": ForwardPattern.Pattern_3,
        },
        check_forward_pattern=False,
    )

    def __init__(self) -> None:
        super().__init__()
        self.transformer_blocks = torch.nn.ModuleList([_TinySCMBlock() for _ in range(3)])
        self.single_transformer_blocks = torch.nn.ModuleList([_TinySCMBlock() for _ in range(3)])

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for block in self.transformer_blocks:
            hidden_states = block(hidden_states)
        for block in self.single_transformer_blocks:
            hidden_states = block(hidden_states)
        return hidden_states


class TestCacheDiTSCMRefresh:
    """Behavioral regression tests for SCM mask/policy cleanup across schedules (#12168)."""

    @torch.no_grad()
    def test_explicit_mask_replays_magi2_schedule(self, request: pytest.FixtureRequest):
        transformer = _TinySCMTransformer(num_blocks=6).eval()
        pipeline = SimpleNamespace(transformer=transformer)
        mask = [1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 0, 1, 0, 0, 1]
        backend = CacheDiTBackend(
            DiffusionCacheConfig(
                Fn_compute_blocks=2,
                Bn_compute_blocks=2,
                max_warmup_steps=8,
                max_continuous_cached_steps=2,
                residual_diff_threshold=0.08,
                enable_taylorseer=True,
                taylorseer_order=2,
                scm_steps_mask=mask,
                scm_steps_policy="static",
            )
        )
        backend.enable(pipeline)
        request.addfinalizer(lambda: backend.disable(pipeline))

        sample = torch.ones(1, 2, 4)
        for _ in range(2):
            backend.refresh(pipeline, num_inference_steps=2, verbose=False)
            ctx = transformer._context_manager.get_context(transformer._context_names[0])
            assert ctx.cache_config.steps_computation_mask is None
            assert ctx.get_steps_computation_policy() == "dynamic"
            transformer(sample)
            transformer(sample)

            backend.refresh(pipeline, num_inference_steps=16, verbose=False)
            for _ in range(16):
                transformer(sample)
            ctx = transformer._context_manager.get_context(transformer._context_names[0])
            assert ctx.cached_steps == [8, 10, 11, 13, 14]

            assert ctx.cache_config.steps_computation_mask == mask

    @pytest.mark.parametrize(
        "mask, policy",
        [([], None), ("10", None), ([0], None), ([1, 2], None), ([1, 0.0], None), ([1, False], None), ([1, 0], "slow")],
    )
    def test_invalid_explicit_mask(self, mask, policy):
        with pytest.raises(ValueError, match="scm_steps_mask"):
            config = DiffusionCacheConfig.from_dict({"scm_steps_mask": mask, "scm_steps_mask_policy": policy})
            CacheDiTConfig.from_diffusion_config(config)

    @pytest.mark.parametrize("force_refresh_step_hint", [None, 2], ids=["plain", "with_force_refresh_hint"])
    def test_refresh_unsupported_schedule_clears_stale_scm_mask_and_policy(
        self,
        request: pytest.FixtureRequest,
        force_refresh_step_hint: int | None,
    ):
        """Refreshing 8-step SCM -> 3-step unsupported schedule clears mask and resets policy."""
        torch.manual_seed(0)
        transformer = _TinySCMTransformer().eval()
        pipeline = type("TinySCMPipeline", (), {})()
        pipeline.transformer = transformer

        config = DiffusionCacheConfig(
            Fn_compute_blocks=1,
            Bn_compute_blocks=0,
            max_warmup_steps=1,
            residual_diff_threshold=0.0,
            scm_steps_mask_policy="ultra",
            scm_steps_policy="static",
            force_refresh_step_hint=force_refresh_step_hint,
            force_refresh_step_policy="once",
        )
        backend = CacheDiTBackend(config)
        backend.enable(pipeline)
        request.addfinalizer(lambda: backend.disable(pipeline))

        expected_mask_8 = cache_dit.steps_mask(mask_policy="ultra", total_steps=8)
        assert len(expected_mask_8) == 8
        assert expected_mask_8[2] == 0

        backend.refresh(pipeline, num_inference_steps=8, verbose=False)
        ctx = transformer._context_manager.get_context(transformer._context_names[0])
        assert ctx.cache_config.num_inference_steps == 8
        assert ctx.cache_config.steps_computation_mask == expected_mask_8
        assert ctx.cache_config.steps_computation_policy == "static"
        assert ctx.get_steps_computation_policy() == "static"

        sample = torch.randn(1, 2, 4)
        with torch.no_grad():
            for _ in range(8):
                transformer(sample)

        backend.refresh(pipeline, num_inference_steps=3, verbose=False)
        ctx = transformer._context_manager.get_context(transformer._context_names[0])
        assert ctx.cache_config.num_inference_steps == 3
        assert ctx.cache_config.steps_computation_mask is None
        assert ctx.cache_config.steps_computation_policy == "dynamic"
        assert transformer._context_manager.get_steps_computation_policy() == "dynamic"
        assert ctx._init_kwargs["cache_config"].steps_computation_mask is None
        assert ctx._init_kwargs["cache_config"].steps_computation_policy == "dynamic"
        if force_refresh_step_hint is not None:
            assert ctx.cache_config.force_refresh_step_hint == force_refresh_step_hint
            assert ctx.cache_config.force_refresh_step_policy == "once"

        set_separate_cfg(transformer, False)
        ctx = transformer._context_manager.get_context(transformer._context_names[0])
        assert ctx.cache_config.steps_computation_mask is None
        assert ctx.cache_config.steps_computation_policy == "dynamic"

        with torch.no_grad():
            for _ in range(3):
                transformer(sample)
        ctx = transformer._context_manager.get_context(transformer._context_names[0])
        assert ctx.cached_steps == []

        backend.refresh(pipeline, num_inference_steps=8, verbose=False)
        ctx = transformer._context_manager.get_context(transformer._context_names[0])
        assert ctx.cache_config.num_inference_steps == 8
        assert ctx.cache_config.steps_computation_mask == expected_mask_8
        assert len(ctx.cache_config.steps_computation_mask) == 8
        assert ctx.cache_config.steps_computation_policy == "static"

    @pytest.mark.parametrize("short_steps", [4, 6])
    def test_refresh_short_supported_to_five_step_transition(
        self,
        request: pytest.FixtureRequest,
        short_steps: int,
    ):
        """Refreshing 4/6-step SCM -> unsupported 5-step clears state, then 4/6-step restores it."""
        transformer = _TinySCMTransformer().eval()
        pipeline = type("TinyShortSchedulePipeline", (), {})()
        pipeline.transformer = transformer

        config = DiffusionCacheConfig(
            Fn_compute_blocks=1,
            Bn_compute_blocks=0,
            max_warmup_steps=1,
            scm_steps_mask_policy="fast",
            scm_steps_policy="static",
        )
        backend = CacheDiTBackend(config)
        backend.enable(pipeline)
        request.addfinalizer(lambda: backend.disable(pipeline))

        expected_mask = cache_dit.steps_mask(mask_policy="fast", total_steps=short_steps)
        assert len(expected_mask) == short_steps

        backend.refresh(pipeline, num_inference_steps=short_steps, verbose=False)
        ctx = transformer._context_manager.get_context(transformer._context_names[0])
        assert ctx.cache_config.num_inference_steps == short_steps
        assert ctx.cache_config.steps_computation_mask == expected_mask
        assert ctx.cache_config.steps_computation_policy == "static"

        backend.refresh(pipeline, num_inference_steps=5, verbose=False)
        ctx = transformer._context_manager.get_context(transformer._context_names[0])
        assert ctx.cache_config.num_inference_steps == 5
        assert ctx.cache_config.steps_computation_mask is None
        assert ctx.cache_config.steps_computation_policy == "dynamic"

        backend.refresh(pipeline, num_inference_steps=short_steps, verbose=False)
        ctx = transformer._context_manager.get_context(transformer._context_names[0])
        assert ctx.cache_config.num_inference_steps == short_steps
        assert ctx.cache_config.steps_computation_mask == expected_mask
        assert ctx.cache_config.steps_computation_policy == "static"

    def test_refresh_unsupported_schedule_clears_scm_across_multiple_contexts(
        self,
        request: pytest.FixtureRequest,
    ):
        """Multi-block-list transformers clear SCM mask and policy on every context."""
        transformer = _TinyDualBlockListSCMTransformer().eval()
        pipeline = type("TinyDualBlockSCMPipeline", (), {})()
        pipeline.transformer = transformer

        config = DiffusionCacheConfig(
            Fn_compute_blocks=1,
            Bn_compute_blocks=0,
            max_warmup_steps=1,
            scm_steps_mask_policy="fast",
            scm_steps_policy="static",
        )
        backend = CacheDiTBackend(config)
        backend.enable(pipeline)
        request.addfinalizer(lambda: backend.disable(pipeline))

        assert len(transformer._context_names) == 2

        backend.refresh(pipeline, num_inference_steps=8, verbose=False)
        for name in transformer._context_names:
            ctx = transformer._context_manager.get_context(name)
            assert len(ctx.cache_config.steps_computation_mask) == 8
            assert ctx.cache_config.steps_computation_policy == "static"

        backend.refresh(pipeline, num_inference_steps=3, verbose=False)
        for name in transformer._context_names:
            ctx = transformer._context_manager.get_context(name)
            assert ctx.cache_config.num_inference_steps == 3
            assert ctx.cache_config.steps_computation_mask is None
            assert ctx.cache_config.steps_computation_policy == "dynamic"

    @pytest.mark.parametrize("force_refresh_step_hint", [None, 2], ids=["plain", "with_force_refresh_hint"])
    def test_wan22_s2v_refresh_handles_unsupported_scm_schedule_and_clears_stale_state(
        self,
        request: pytest.FixtureRequest,
        force_refresh_step_hint: int | None,
    ):
        """Wan2.2 S2V delegates refresh to the shared helper so 3-step SCM refresh never crashes."""
        transformer = _TinySCMTransformer().eval()
        pipeline = type("Wan22S2VPipeline", (), {})()
        pipeline.transformer = transformer

        config = DiffusionCacheConfig(
            Fn_compute_blocks=1,
            Bn_compute_blocks=0,
            max_warmup_steps=1,
            scm_steps_mask_policy="fast",
            scm_steps_policy="static",
            force_refresh_step_hint=force_refresh_step_hint,
            force_refresh_step_policy="once",
        )
        backend = CacheDiTBackend(config)
        backend.enable(pipeline)
        request.addfinalizer(lambda: backend.disable(pipeline))

        backend.refresh(pipeline, num_inference_steps=8, verbose=False)
        ctx = transformer._context_manager.get_context(transformer._context_names[0])
        assert len(ctx.cache_config.steps_computation_mask) == 8
        assert ctx.cache_config.steps_computation_policy == "static"

        backend.refresh(pipeline, num_inference_steps=3, verbose=False)
        ctx = transformer._context_manager.get_context(transformer._context_names[0])
        assert ctx.cache_config.num_inference_steps == 3
        assert ctx.cache_config.steps_computation_mask is None
        assert ctx.cache_config.steps_computation_policy == "dynamic"
        if force_refresh_step_hint is not None:
            assert ctx.cache_config.force_refresh_step_hint == force_refresh_step_hint
            assert ctx.cache_config.force_refresh_step_policy == "once"

        backend.refresh(pipeline, num_inference_steps=8, verbose=False)
        ctx = transformer._context_manager.get_context(transformer._context_names[0])
        assert len(ctx.cache_config.steps_computation_mask) == 8
        assert ctx.cache_config.steps_computation_policy == "static"

    def test_clear_steps_computation_mask_handles_missing_or_unregistered_context(self):
        """Cleanup skips missing metadata or unregistered contexts and still clears later valid ones."""
        bare_module = torch.nn.Module()
        _clear_steps_computation_mask(bare_module)

        missing_get_context_module = torch.nn.Module()
        missing_get_context_module._context_manager = object()
        missing_get_context_module._context_names = ["ctx"]
        _clear_steps_computation_mask(missing_get_context_module)

        non_sequence_names_module = torch.nn.Module()
        non_sequence_names_module._context_manager = CachedContextManager(
            name="missing_names_test", persistent_context=True
        )
        non_sequence_names_module._context_names = "not-a-sequence"
        _clear_steps_computation_mask(non_sequence_names_module)

        manager = CachedContextManager(name="partial_registered_test", persistent_context=True)
        manager.new_context(
            name="registered_ctx",
            cache_config=DBCacheConfig(
                steps_computation_mask=[1, 0, 1, 0],
                steps_computation_policy="static",
            ),
        )
        partial_module = torch.nn.Module()
        partial_module._context_manager = manager
        partial_module._context_names = ["unregistered_ctx", "registered_ctx"]

        _clear_steps_computation_mask(partial_module)

        registered_ctx = manager.get_context("registered_ctx")
        assert registered_ctx.cache_config.steps_computation_mask is None
        assert registered_ctx.cache_config.steps_computation_policy == "dynamic"


class TestTeaCacheBackend:
    """Test TeaCacheBackend implementation."""

    def test_init(self):
        """Test initialization."""
        config = DiffusionCacheConfig(rel_l1_thresh=0.3)
        backend = TeaCacheBackend(config)
        assert backend.config.rel_l1_thresh == 0.3
        assert backend.enabled is False

    @patch("vllm_omni.diffusion.cache.teacache.backend.apply_teacache_hook")
    def test_enable(self, mock_apply_hook):
        """Test enabling TeaCache on pipeline."""
        # Mock pipeline
        mock_pipeline = Mock()
        mock_pipeline.__class__.__name__ = "QwenImagePipeline"
        mock_transformer = Mock()
        mock_transformer.__class__.__name__ = "QwenImageTransformer2DModel"
        mock_pipeline.transformer = mock_transformer

        config = DiffusionCacheConfig(rel_l1_thresh=0.3)
        backend = TeaCacheBackend(config)
        backend.enable(mock_pipeline)

        # Verify hook was applied
        assert backend.enabled is True
        mock_apply_hook.assert_called_once()

    @patch("vllm_omni.diffusion.cache.teacache.backend.apply_teacache_hook")
    def test_enable_uses_generic_default_threshold(self, mock_apply_hook):
        pipeline = Mock()
        pipeline.__class__.__name__ = "QwenImagePipeline"
        pipeline.transformer = Mock()
        pipeline.transformer.__class__.__name__ = "QwenImageTransformer2DModel"

        TeaCacheBackend(DiffusionCacheConfig()).enable(pipeline)
        assert mock_apply_hook.call_args.args[1].rel_l1_thresh == 0.2

    @pytest.mark.parametrize(
        "is_layer_decomposition, default_threshold, coefficient_key",
        [
            (False, 0.3, "MingImageTransformer2DModel"),
            (True, 0.13, "MingImageTransformer2DModel:Design-Layer"),
        ],
        ids=["design", "design_layer"],
    )
    @pytest.mark.parametrize("threshold", [None, 0.25], ids=["default_threshold", "explicit_threshold"])
    @pytest.mark.parametrize(
        "coefficients",
        [None, [1.0, 2.0, 3.0, 4.0, 5.0]],
        ids=["default_coefficients", "custom_coefficients"],
    )
    def test_ming_image_enabler_resolves_variant_config(
        self, mocker, is_layer_decomposition, default_threshold, coefficient_key, threshold, coefficients
    ):
        pipeline = SimpleNamespace(transformer=object(), is_layer_decomposition=is_layer_decomposition)
        apply_hook = mocker.patch("vllm_omni.diffusion.cache.teacache.backend.apply_teacache_hook")
        config = DiffusionCacheConfig(rel_l1_thresh=threshold, coefficients=coefficients)

        enable_ming_image_teacache(pipeline, config)

        resolved_config = apply_hook.call_args.args[1]
        assert resolved_config.rel_l1_thresh == (default_threshold if threshold is None else threshold)
        assert resolved_config.coefficients == (
            _MODEL_COEFFICIENTS[coefficient_key] if coefficients is None else coefficients
        )

    @pytest.mark.parametrize("partition", ["fl2va", "combined"])
    @pytest.mark.parametrize(
        ("configured_threshold", "expected_threshold"),
        [(None, 0.17), (0.2, 0.2)],
    )
    @patch("vllm_omni.diffusion.cache.teacache.backend.apply_teacache_hook")
    def test_minimax_h3_only_enables_fl2va_teacache(
        self,
        mock_apply_hook,
        partition,
        configured_threshold,
        expected_threshold,
    ):
        pipeline = Mock()
        pipeline.__class__.__name__ = "MiniMaxH3Pipeline"
        pipeline.partition = partition
        pipeline.transformer = Mock()
        pipeline.transformer.__class__.__name__ = "MiniMaxH3DiTModel"
        pipeline.transformers_ref = Mock()

        config = (
            DiffusionCacheConfig()
            if configured_threshold is None
            else DiffusionCacheConfig(rel_l1_thresh=configured_threshold)
        )
        backend = TeaCacheBackend(config)
        backend.enable(pipeline)

        mock_apply_hook.assert_called_once()
        transformer, teacache_config = mock_apply_hook.call_args.args
        assert transformer is pipeline.transformer
        assert transformer is not pipeline.transformers_ref
        assert teacache_config.rel_l1_thresh == expected_threshold

    @patch("vllm_omni.diffusion.cache.teacache.backend.apply_teacache_hook")
    def test_minimax_h3_rejects_ref2va_teacache(self, mock_apply_hook):
        pipeline = Mock()
        pipeline.__class__.__name__ = "MiniMaxH3Pipeline"
        pipeline.partition = "ref2va"
        pipeline.transformer = Mock()
        pipeline.transformer.__class__.__name__ = "MiniMaxH3DiTModel"

        backend = TeaCacheBackend(DiffusionCacheConfig())

        with pytest.raises(ValueError, match="only supports the MiniMax-H3 FL2VA partition"):
            backend.enable(pipeline)

        assert backend.enabled is False
        mock_apply_hook.assert_not_called()

    @patch("vllm_omni.diffusion.cache.teacache.backend.apply_teacache_hook")
    def test_enable_with_coefficients(self, mock_apply_hook):
        """Test enabling TeaCache with custom coefficients."""
        mock_pipeline = Mock()
        mock_pipeline.__class__.__name__ = "QwenImagePipeline"
        mock_transformer = Mock()
        mock_transformer.__class__.__name__ = "QwenImageTransformer2DModel"
        mock_pipeline.transformer = mock_transformer

        config = DiffusionCacheConfig(rel_l1_thresh=0.3, coefficients=[1.0, 0.5, 0.2, 0.1, 0.05])
        backend = TeaCacheBackend(config)
        backend.enable(mock_pipeline)

        assert backend.enabled is True
        mock_apply_hook.assert_called_once()

    @patch("vllm_omni.diffusion.cache.teacache.backend.apply_teacache_hook")
    def test_refresh(self, mock_apply_hook):
        """Test refreshing TeaCache state."""
        mock_pipeline = Mock()
        mock_pipeline.__class__.__name__ = "QwenImagePipeline"
        mock_transformer = Mock()
        mock_transformer.__class__.__name__ = "QwenImageTransformer2DModel"
        mock_pipeline.transformer = mock_transformer

        # Mock hook registry
        mock_hook = Mock()
        mock_registry = Mock()
        mock_registry.get_hook = Mock(return_value=mock_hook)
        mock_registry.reset_hook = Mock()
        mock_transformer._hook_registry = mock_registry

        config = DiffusionCacheConfig()
        backend = TeaCacheBackend(config)
        backend.enable(mock_pipeline)

        # Test refresh
        backend.refresh(mock_pipeline, num_inference_steps=50)
        mock_registry.reset_hook.assert_called_once()

    @patch("vllm_omni.diffusion.cache.teacache.backend.apply_teacache_hook")
    def test_enable_mammoth_moda2_uses_gen_transformer(self, mock_apply_hook):
        """MammothModa2 exposes its DiT as gen_transformer, not transformer."""
        mock_pipeline = Mock()
        mock_pipeline.__class__.__name__ = "MammothModa2DiTPipeline"
        mock_pipeline.gen_transformer = Mock()
        del mock_pipeline.transformer

        backend = TeaCacheBackend(DiffusionCacheConfig())
        backend.enable(mock_pipeline)

        assert backend.enabled is True
        mock_apply_hook.assert_called_once()
        transformer_arg, config_arg = mock_apply_hook.call_args.args
        assert transformer_arg is mock_pipeline.gen_transformer
        assert config_arg.transformer_type == "MammothModa2Transformer2DModel"
        assert config_arg.rel_l1_thresh == 0.075
        assert mock_pipeline.transformer is mock_pipeline.gen_transformer

    @patch("vllm_omni.diffusion.cache.teacache.backend.apply_teacache_hook")
    def test_enable_mammoth_moda2_preserves_explicit_threshold(self, mock_apply_hook):
        pipeline = Mock()
        pipeline.__class__.__name__ = "MammothModa2DiTPipeline"
        pipeline.gen_transformer = Mock()
        del pipeline.transformer

        TeaCacheBackend(DiffusionCacheConfig(rel_l1_thresh=0.05)).enable(pipeline)

        assert mock_apply_hook.call_args.args[1].rel_l1_thresh == 0.05

    @patch("vllm_omni.diffusion.cache.teacache.backend.apply_teacache_hook")
    def test_refresh_mammoth_moda2_resets_gen_transformer_hook(self, mock_apply_hook):
        """Refresh should find the hook through the transformer alias set by the enabler."""
        mock_pipeline = Mock()
        mock_pipeline.__class__.__name__ = "MammothModa2DiTPipeline"
        mock_pipeline.gen_transformer = Mock()
        del mock_pipeline.transformer

        backend = TeaCacheBackend(DiffusionCacheConfig())
        backend.enable(mock_pipeline)

        mock_hook = Mock()
        mock_registry = Mock()
        mock_registry.get_hook = Mock(return_value=mock_hook)
        mock_registry.reset_hook = Mock()
        mock_pipeline.gen_transformer._hook_registry = mock_registry

        backend.refresh(mock_pipeline, num_inference_steps=12)

        mock_registry.reset_hook.assert_called_once_with("teacache")


class TestCacheSelector:
    """Test cache backend selector function."""

    def test_get_cache_backend_none(self):
        """Test getting None backend."""
        backend = get_cache_backend(None, None)
        assert backend is None

        backend = get_cache_backend("none", None)
        assert backend is None

    def test_get_cache_backend_cache_dit(self):
        """Test getting cache-dit backend."""
        config_dict = {"Fn_compute_blocks": 4}
        backend = get_cache_backend("cache_dit", config_dict)
        assert isinstance(backend, CacheDiTBackend)
        assert backend.config.Fn_compute_blocks == 4

    def test_get_cache_backend_tea_cache(self):
        """Test getting teacache backend."""
        config_dict = {"rel_l1_thresh": 0.3}
        backend = get_cache_backend("tea_cache", config_dict)
        assert isinstance(backend, TeaCacheBackend)
        assert backend.config.rel_l1_thresh == 0.3

    def test_get_cache_backend_invalid(self):
        """Test getting invalid backend raises error."""
        with pytest.raises(ValueError, match="Unsupported cache backend"):
            get_cache_backend("invalid_backend", {})


class TestMagCacheBackend:
    """Test MagCacheBackend implementation."""

    def test_init(self):
        """Test initialization."""
        config = DiffusionCacheConfig(mag_threshold=0.1, mag_max_skip_steps=2, mag_calibrate=True)
        backend = MagCacheBackend(config)
        assert backend.config.mag_threshold == 0.1
        assert backend.config.mag_max_skip_steps == 2
        assert backend.enabled is False

    @patch("vllm_omni.diffusion.cache.magcache.backend.apply_mag_cache_hook")
    def test_enable(self, mock_apply_hook):
        """Test enabling MagCache on pipeline."""
        mock_pipeline = Mock()
        mock_pipeline.__class__.__name__ = "FluxPipeline"
        mock_transformer = Mock()
        mock_transformer.__class__.__name__ = "FluxTransformer2DModel"
        mock_pipeline.transformer = mock_transformer

        mock_ratios = [1.0] * 28
        config = DiffusionCacheConfig(
            mag_ratios=mock_ratios,
        )
        backend = MagCacheBackend(config)
        backend.enable(mock_pipeline)

        assert backend.enabled is True
        mock_apply_hook.assert_called_once()

        call_args = mock_apply_hook.call_args
        assert call_args[0][0] == mock_transformer

    @patch("vllm_omni.diffusion.cache.magcache.backend.apply_mag_cache_hook")
    def test_enable_with_calibration(self, mock_apply_hook):
        """Test enabling MagCache in calibration mode."""
        mock_pipeline = Mock()
        mock_pipeline.__class__.__name__ = "FluxPipeline"
        mock_transformer = Mock()
        mock_transformer.__class__.__name__ = "FluxTransformer2DModel"
        mock_pipeline.transformer = mock_transformer

        config = DiffusionCacheConfig(
            mag_calibrate=True,
        )
        backend = MagCacheBackend(config)
        backend.enable(mock_pipeline)

        assert backend.enabled is True
        mock_apply_hook.assert_called_once()

    def test_refresh(self):
        """Test refreshing MagCache state calls enable when not registered."""
        mock_pipeline = Mock()
        mock_pipeline.__class__.__name__ = "FluxPipeline"
        mock_transformer = Mock()
        mock_transformer.__class__.__name__ = "FluxTransformer2DModel"
        mock_pipeline.transformer = mock_transformer

        mock_transformer.named_children = Mock(return_value=[])

        mock_ratios = [1.0] * 28
        config = DiffusionCacheConfig(
            mag_ratios=mock_ratios,
        )
        backend = MagCacheBackend(config)

        assert backend._registered is False
        backend.refresh(mock_pipeline, num_inference_steps=50)
        assert backend._registered is True

    def test_is_enabled(self):
        """Test is_enabled method."""
        mock_ratios = [1.0] * 28
        config = DiffusionCacheConfig(mag_ratios=mock_ratios)
        backend = MagCacheBackend(config)
        assert backend.is_enabled() is False

    def test_get_mag_cache_backend(self):
        """Test getting MagCache backend via selector."""
        mock_ratios = [1.0] * 28
        config_dict = {
            "mag_ratios": mock_ratios,
            "num_inference_steps": 28,
            "threshold": 0.06,
            "max_skip_steps": 3,
            "retention_ratio": 0.2,
        }
        backend = get_cache_backend("mag_cache", config_dict)
        assert backend is not None
        assert isinstance(backend, MagCacheBackend)
        assert backend.config.threshold == 0.06

    @patch("vllm_omni.diffusion.cache.magcache.backend.apply_mag_cache_hook")
    def test_enable_single_block(self, mock_apply_hook):
        """Test enabling MagCache on single transformer block."""
        mock_pipeline = Mock()
        mock_pipeline.__class__.__name__ = "FluxPipeline"

        mock_block = Mock()
        mock_block.__class__.__name__ = "FluxTransformer2DModel"
        mock_blocks = [mock_block]

        mock_transformer = Mock()
        mock_transformer.__class__.__name__ = "FluxTransformer2DModel"
        mock_transformer.blocks = mock_blocks
        mock_pipeline.transformer = mock_transformer

        mock_ratios = [1.0] * 28
        config = DiffusionCacheConfig(
            mag_ratios=mock_ratios,
        )
        backend = MagCacheBackend(config)
        backend.enable(mock_pipeline)

        assert backend.enabled is True
        mock_apply_hook.assert_called_once()

        call_args = mock_apply_hook.call_args
        assert call_args[0][0] == mock_transformer

    @patch("vllm_omni.diffusion.cache.magcache.backend.apply_mag_cache_hook")
    def test_enable_multi_block(self, mock_apply_hook):
        """Test enabling MagCache on multiple transformer blocks."""
        mock_pipeline = Mock()
        mock_pipeline.__class__.__name__ = "FluxPipeline"

        mock_blocks = [Mock() for _ in range(24)]

        mock_transformer = Mock()
        mock_transformer.__class__.__name__ = "FluxTransformer2DModel"
        mock_transformer.blocks = mock_blocks
        mock_pipeline.transformer = mock_transformer

        mock_ratios = [1.0] * 28
        config = DiffusionCacheConfig(
            mag_ratios=mock_ratios,
        )
        backend = MagCacheBackend(config)
        backend.enable(mock_pipeline)

        assert backend.enabled is True
        mock_apply_hook.assert_called_once()

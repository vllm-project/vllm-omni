# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CPU tests for Helios TeaCache support.

Covers the pieces a GPU run would otherwise be the first to exercise:

  * the extractor reuses the transformer's own prepare/run/finalize path, so a
    cache-context round trip reproduces a full forward;
  * inside one token layout TeaCache skips blocks on a near-identical step and
    the skipped output equals the computed one;
  * a layout change (history component added or dropped, chunk boundary,
    pyramid stage) forces a full forward even when the threshold is huge, so a
    stale residual is never added to a differently shaped hidden state;
  * the TeaCache backend installs ``_cache_chunk_refresh`` and resetting it
    clears the hook state, which is what the pipeline calls at each chunk.
"""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_omni.diffusion.cache.teacache.backend import TeaCacheBackend
from vllm_omni.diffusion.cache.teacache.config import TeaCacheConfig
from vllm_omni.diffusion.cache.teacache.extractors import extract_helios_context
from vllm_omni.diffusion.cache.teacache.hook import TeaCacheHook, apply_teacache_hook
from vllm_omni.diffusion.config import set_current_diffusion_config
from vllm_omni.diffusion.data import AttentionConfig, DiffusionCacheConfig
from vllm_omni.diffusion.models.helios.helios_transformer import HeliosTransformer3DModel
from vllm_omni.diffusion.models.helios.pipeline_helios import HeliosPipeline

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

# Tiny but architecturally faithful config: 2 layers, guidance cross-attention,
# zero-history timestep, multi-term memory patches.
TINY_MODEL_KWARGS = dict(
    patch_size=(1, 2, 2),
    num_attention_heads=4,
    attention_head_dim=32,
    in_channels=4,
    out_channels=4,
    text_dim=64,
    freq_dim=32,
    ffn_dim=128,
    num_layers=2,
    rope_dim=(12, 10, 10),
    rope_theta=10000.0,
    guidance_cross_attn=True,
    zero_history_timestep=True,
    has_multi_term_memory_patch=True,
    is_amplify_history=False,
)

BATCH = 1
CUR_FRAMES, LAT_H, LAT_W = 2, 4, 6
HIST_FRAMES = 1
TEXT_LEN = 5


@pytest.fixture(autouse=True)
def setup_tp_group():
    """Keep the vLLM TP layers on the single-rank path."""
    with patch("vllm.model_executor.layers.linear.get_tensor_model_parallel_world_size", return_value=1):
        with patch("vllm.distributed.parallel_state.get_tp_group") as mock_get_tp_group:
            tp_group = MagicMock()
            tp_group.world_size = 1
            tp_group.rank_in_group = 0
            mock_get_tp_group.return_value = tp_group
            yield


@contextmanager
def _sdpa_env():
    """Pin TORCH_SDPA so the CPU tests never select a CUDA-only backend."""
    od_config = SimpleNamespace(
        diffusion_attention_config=AttentionConfig(default="TORCH_SDPA"),
        parallel_config=SimpleNamespace(ring_degree=1),
    )
    with set_current_diffusion_config(od_config):
        yield


def _build_model() -> HeliosTransformer3DModel:
    torch.manual_seed(0)
    model = HeliosTransformer3DModel(**TINY_MODEL_KWARGS)
    model.eval()
    return model


def _inputs(*, with_history: bool = True) -> dict[str, torch.Tensor]:
    torch.manual_seed(1)
    kwargs: dict[str, torch.Tensor] = {
        "hidden_states": torch.randn(BATCH, 4, CUR_FRAMES, LAT_H, LAT_W),
        "timestep": torch.tensor([500.0]),
        "encoder_hidden_states": torch.randn(BATCH, TEXT_LEN, TINY_MODEL_KWARGS["text_dim"]),
    }
    if with_history:
        kwargs["indices_latents_history_short"] = torch.tensor([[0]])
        kwargs["latents_history_short"] = torch.randn(BATCH, 4, HIST_FRAMES, LAT_H, LAT_W)
    return kwargs


@pytest.mark.cpu
def test_extractor_round_trip_matches_full_forward():
    """CacheContext.run + postprocess must reproduce model(...).sample."""
    with _sdpa_env():
        model = _build_model()
        kwargs = _inputs()

        reference = model(**kwargs).sample

        ctx = extract_helios_context(model, **kwargs)
        output = ctx.postprocess(ctx.run_transformer_blocks()[0])

        assert ctx.modulated_input.shape == ctx.hidden_states.shape
        assert ctx.modulated_input.shape[:2] == (BATCH, 12 + 6)
        # postprocess mirrors the native forward return contract (return_dict=True
        # yields Transformer2DModelOutput), so unwrap .sample to compare tensors.
        torch.testing.assert_close(output.sample, reference, atol=1e-5, rtol=1e-5)


@pytest.mark.cpu
def test_teacache_skips_blocks_within_one_layout():
    """A near-identical step reuses the residual instead of rerunning blocks."""
    with _sdpa_env():
        model = _build_model()
        apply_teacache_hook(model, TeaCacheConfig(transformer_type="HeliosTransformer3DModel", rel_l1_thresh=1e6))

        kwargs = _inputs()
        executed: list[int] = []
        original_run_blocks = model.run_blocks

        def counting_run_blocks(prep):
            executed.append(1)
            return original_run_blocks(prep)

        model.run_blocks = counting_run_blocks

        first = model(**kwargs).sample
        second = model(**kwargs).sample

        assert len(executed) == 1, "second identical step should have been served from cache"
        torch.testing.assert_close(second, first, atol=0.0, rtol=0.0)


@pytest.mark.cpu
def test_layout_change_forces_full_forward():
    """A different token layout must never reuse the previous residual."""
    with _sdpa_env():
        model = _build_model()
        apply_teacache_hook(model, TeaCacheConfig(transformer_type="HeliosTransformer3DModel", rel_l1_thresh=1e6))

        executed: list[int] = []
        original_run_blocks = model.run_blocks

        def counting_run_blocks(prep):
            executed.append(1)
            return original_run_blocks(prep)

        model.run_blocks = counting_run_blocks

        model(**_inputs(with_history=True))
        model(**_inputs(with_history=False))

        assert len(executed) == 2, "layout change must fall back to a full forward"


@pytest.mark.cpu
def test_backend_installs_chunk_refresh_that_resets_hook_state():
    """The TeaCache backend exposes the boundary refresh the pipeline calls."""
    with _sdpa_env():
        model = _build_model()
        pipeline = SimpleNamespace(transformer=model)

        backend = TeaCacheBackend(DiffusionCacheConfig(rel_l1_thresh=1e6))
        backend.enable(pipeline)

        assert callable(getattr(pipeline, "_cache_chunk_refresh", None))

        model(**_inputs())
        model(**_inputs())

        hook = model._hook_registry.get_hook(TeaCacheHook._HOOK_NAME)
        assert hook._forward_cnt == 2

        pipeline._cache_chunk_refresh(4)

        assert hook._forward_cnt == 0, "chunk refresh must restart the step counter"


@pytest.mark.cpu
def test_pipeline_refresh_helper_is_a_noop_without_a_cache():
    """HeliosPipeline._refresh_step_cache must stay inert when no cache is on."""
    pipeline = SimpleNamespace()
    HeliosPipeline._refresh_step_cache(pipeline, 5)

    calls: list[int] = []
    pipeline._cache_chunk_refresh = calls.append
    HeliosPipeline._refresh_step_cache(pipeline, 5)
    HeliosPipeline._refresh_step_cache(pipeline, 0)

    assert calls == [5], "only positive step counts may reach the backend"

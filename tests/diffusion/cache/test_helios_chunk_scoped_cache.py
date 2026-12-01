# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Chunk-scoped step-cache tests for Helios.

Helios runs ``num_chunks`` independent denoise schedules back to back in one
request, and the pyramid path reschedules once per stage, while Cache-DiT and
TeaCache both count steps against the request's ``num_inference_steps``.

These CPU tests pin the three consequences that a per-chunk GPU run would
otherwise be the first to notice:

  * after a boundary reset the first step of a new schedule always computes
    (counter and L1 accumulator are cleared, not just the cached residual);
  * the Cache-DiT side forwards each schedule's own step count (chunks do not
    share a count, stages change it);
  * the pipeline wires the reset at both boundaries (per chunk in
    ``prepare_next_chunk``, per stage at the pyramid switch) and stays inert
    when no cache is enabled.
"""

from __future__ import annotations

import inspect
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_omni.diffusion.cache.cachedit.backend import CacheDiTBackend
from vllm_omni.diffusion.cache.teacache.config import TeaCacheConfig
from vllm_omni.diffusion.cache.teacache.hook import TeaCacheHook, apply_teacache_hook
from vllm_omni.diffusion.config import set_current_diffusion_config
from vllm_omni.diffusion.data import AttentionConfig, DiffusionCacheConfig
from vllm_omni.diffusion.models.helios.helios_transformer import HeliosTransformer3DModel
from vllm_omni.diffusion.models.helios.pipeline_helios import HeliosPipeline

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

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
    with patch("vllm.model_executor.layers.linear.get_tensor_model_parallel_world_size", return_value=1):
        with patch("vllm.distributed.parallel_state.get_tp_group") as mock_get_tp_group:
            tp_group = MagicMock()
            tp_group.world_size = 1
            tp_group.rank_in_group = 0
            mock_get_tp_group.return_value = tp_group
            yield


@contextmanager
def _sdpa_env():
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


def _inputs() -> dict[str, torch.Tensor]:
    torch.manual_seed(1)
    return {
        "hidden_states": torch.randn(BATCH, 4, CUR_FRAMES, LAT_H, LAT_W),
        "timestep": torch.tensor([500.0]),
        "encoder_hidden_states": torch.randn(BATCH, TEXT_LEN, TINY_MODEL_KWARGS["text_dim"]),
        "indices_latents_history_short": torch.tensor([[0]]),
        "latents_history_short": torch.randn(BATCH, 4, HIST_FRAMES, LAT_H, LAT_W),
    }


@pytest.mark.cpu
def test_chunk_reset_makes_the_first_step_of_a_new_schedule_compute():
    """A chunk boundary must clear the accumulator, not only the residual."""
    with _sdpa_env():
        model = _build_model()
        apply_teacache_hook(model, TeaCacheConfig(transformer_type="HeliosTransformer3DModel", rel_l1_thresh=1e6))

        executed: list[int] = []
        original_run_blocks = model.run_blocks

        def counting_run_blocks(prep):
            executed.append(1)
            return original_run_blocks(prep)

        model.run_blocks = counting_run_blocks

        inputs = _inputs()
        pipeline = SimpleNamespace(transformer=model, _cache_chunk_refresh=None)

        # Chunk 1: step 1 computes, step 2 is served from cache.
        model(**inputs)
        model(**inputs)
        assert len(executed) == 1

        # Chunk 2 starts: the pipeline calls the installed refresh with the
        # chunk's own step count before step 1.
        def refresh(num_steps: int) -> None:
            model._hook_registry.reset_hook(TeaCacheHook._HOOK_NAME)

        pipeline._cache_chunk_refresh = refresh
        HeliosPipeline._refresh_step_cache(pipeline, 4)

        # Same input, same layout: only the reset can make this step compute.
        model(**inputs)

        assert len(executed) == 2, "first step of a new chunk must not reuse the previous chunk's residual"


@pytest.mark.cpu
@pytest.mark.parametrize("chunk_steps", [[4, 6], [8, 5, 3]])
def test_cache_dit_chunk_refresh_forwards_each_schedule_step_count(chunk_steps):
    """Chunks must not share a step count; each boundary passes its own."""
    backend = CacheDiTBackend(DiffusionCacheConfig())

    seen: list[int] = []

    def fake_cache_dit_refresh(pipeline, num_inference_steps, verbose=True):
        seen.append(num_inference_steps)

    backend._refresh_funcs = [fake_cache_dit_refresh]
    pipeline = SimpleNamespace()

    backend._install_chunk_refresh(pipeline)
    assert callable(pipeline._cache_chunk_refresh)

    for steps in chunk_steps:
        pipeline._cache_chunk_refresh(steps)

    assert seen == chunk_steps


@pytest.mark.cpu
def test_cache_dit_disable_drops_the_chunk_refresh():
    """A disabled cache must not leave a stale boundary hook on the pipeline."""
    backend = CacheDiTBackend(DiffusionCacheConfig())
    backend._refresh_funcs = [lambda *args, **kwargs: None]
    pipeline = SimpleNamespace(_cache_dit_targets=())

    backend._install_chunk_refresh(pipeline)
    assert hasattr(pipeline, "_cache_chunk_refresh")

    backend.enabled = True
    with patch("vllm_omni.diffusion.cache.cachedit.backend.cache_dit.disable_cache", lambda target: None):
        backend.disable(pipeline)

    assert not hasattr(pipeline, "_cache_chunk_refresh")


@pytest.mark.cpu
def test_pipeline_resets_at_chunk_and_pyramid_stage_boundaries():
    """Both boundaries must call the reset; neither may be dropped silently."""
    chunk_src = inspect.getsource(HeliosPipeline.prepare_next_chunk)
    assert "_refresh_step_cache" in chunk_src
    # The helper is new, so it must not carry the base-class ``@override`` that
    # belongs on ``prepare_next_chunk`` (it drifted there once in review).
    assert "@override" in chunk_src
    assert "@override" not in inspect.getsource(HeliosPipeline._refresh_step_cache)

    stage_src = inspect.getsource(HeliosPipeline._step_scheduler_stage2)
    assert "_refresh_step_cache" in stage_src

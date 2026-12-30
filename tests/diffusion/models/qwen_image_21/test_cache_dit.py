# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CPU behavioral tests for Qwen-Image-2.1 Cache-DiT support."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.cache.cachedit import CacheDiTBackend, set_separate_cfg
from vllm_omni.diffusion.cache.teacache import TeaCacheBackend
from vllm_omni.diffusion.config import set_current_diffusion_config
from vllm_omni.diffusion.data import AttentionConfig, DiffusionCacheConfig, OmniDiffusionConfig
from vllm_omni.diffusion.models.qwen_image_21 import pipeline_qwen_image_21 as pipeline_module
from vllm_omni.diffusion.models.qwen_image_21.pipeline_qwen_image_21 import (
    DEFAULT_NUM_INFERENCE_STEPS,
    QwenImage21Pipeline,
)
from vllm_omni.diffusion.models.qwen_image_21.qwen_image_21_transformer import (
    QwenImage21KVCache,
    QwenImage21Transformer2DModel,
)
from vllm_omni.diffusion.worker import diffusion_model_runner as runner_module

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.fixture(autouse=True)
def _stub_tp_group(monkeypatch):
    """CPU tests construct the transformer without distributed initialization."""
    import vllm.distributed as vd
    import vllm.distributed.parallel_state as ps

    stub = SimpleNamespace(world_size=1, rank_in_group=0)
    monkeypatch.setattr(ps, "get_tp_group", lambda: stub, raising=False)
    monkeypatch.setattr(vd, "get_tp_group", lambda: stub, raising=False)
    monkeypatch.setattr(vd, "get_tensor_model_parallel_world_size", lambda: 1, raising=False)
    monkeypatch.setattr(vd, "get_tensor_model_parallel_rank", lambda: 0, raising=False)


@pytest.fixture(autouse=True)
def _torch_sdpa():
    od_config = OmniDiffusionConfig(
        diffusion_attention_config=AttentionConfig(default="TORCH_SDPA"),
        enforce_eager=True,
    )
    with set_current_diffusion_config(od_config):
        yield


def _tiny_transformer(*, cache_backend: str = "none") -> QwenImage21Transformer2DModel:
    torch.manual_seed(0)
    transformer = QwenImage21Transformer2DModel(
        od_config=OmniDiffusionConfig(cache_backend=cache_backend),
        num_layers=3,
        num_attention_heads=2,
        attention_head_dim=8,
        in_channels=4,
        out_channels=4,
        context_in_dim=8,
        axes_dims_rope=(2, 2, 4),
    )
    transformer.eval()
    # vLLM linear layers leave their storage for the checkpoint loader; the
    # CPU-only test has no checkpoint, so give every parameter a finite scale.
    with torch.no_grad():
        for parameter in transformer.parameters():
            if parameter.is_floating_point():
                parameter.normal_(mean=0.0, std=0.05)
    return transformer


def _make_pipeline(transformer):
    pipeline = type("QwenImage21CacheTestPipeline", (), {})()
    pipeline.transformer = transformer
    return pipeline


@contextmanager
def _cache_enabled(
    transformer,
    *,
    scm_policy: str | None = None,
    scm_steps_policy: str = "dynamic",
    max_warmup_steps: int = 1,
    residual_diff_threshold: float = 10.0,
):
    pipeline = _make_pipeline(transformer)
    backend = CacheDiTBackend(
        DiffusionCacheConfig(
            Fn_compute_blocks=1,
            Bn_compute_blocks=1,
            max_warmup_steps=max_warmup_steps,
            residual_diff_threshold=residual_diff_threshold,
            scm_steps_mask_policy=scm_policy,
            scm_steps_policy=scm_steps_policy,
        )
    )
    backend.enable(pipeline)
    try:
        yield pipeline, backend
    finally:
        backend.disable(pipeline)


def _cache_context(transformer):
    return transformer._context_manager.get_context(transformer._context_names[0])


def _new_cache(transformer):
    return QwenImage21KVCache({} for _ in range(transformer.num_transformer_blocks))


def _clone_cache(cache):
    return QwenImage21KVCache(
        {
            branch: {name: tensor.clone() for name, tensor in branch_cache.items()}
            for branch, branch_cache in layer_cache.items()
        }
        for layer_cache in cache
    )


def _inputs():
    generator = torch.Generator().manual_seed(1234)
    return {
        "hidden_states": torch.randn(1, 4, 4, generator=generator),
        "encoder_hidden_states": torch.randn(1, 2, 8, generator=generator),
        "img_shapes": [[(1, 2, 2)]],
        "img_mask": torch.tensor([[False, False, True]]),
    }


@torch.no_grad()
def _forward(transformer, cache, inputs, *, branch: str, step: int):
    return transformer(
        **inputs,
        timestep=torch.tensor([float(step + 1)]),
        encoder_hidden_states_mask=None,
        attention_kwargs={"attn_path": "auto"},
        kv_cache=cache,
        cache_branch=branch,
        return_dict=False,
    )[0]


def _prefill_cache(transformer, inputs, *, branches: tuple[str, ...] = ("cond",)):
    cache = _new_cache(transformer)
    for branch in branches:
        _forward(transformer, cache, inputs, branch=branch, step=0)
    return cache


def _decode(transformer, cache, inputs, *, branches: tuple[str, ...] = ("cond",), step: int):
    outputs = []
    for branch in branches:
        outputs.append(_forward(transformer, cache, inputs, branch=branch, step=step))
    return outputs


def test_runner_keeps_cache_dit_but_disables_teacache_for_qwen(monkeypatch):
    pipeline = SimpleNamespace(supports_cache_dit=True)
    od_config = SimpleNamespace(
        model_class_name="QwenImage21Pipeline",
        cache_backend="cache_dit",
        cache_config=DiffusionCacheConfig(),
        diffusion_attention_schedule=None,
    )

    cache_dit = CacheDiTBackend(DiffusionCacheConfig())
    cache_dit.enable = MagicMock()
    monkeypatch.setattr(runner_module, "get_cache_backend", lambda *_: cache_dit)
    monkeypatch.setattr(runner_module, "adopt_request_scoped_cache_dit", lambda *_: False)
    monkeypatch.setattr(runner_module.InteractionCoordinator, "build", lambda *args, **kwargs: None)
    runner = object.__new__(runner_module.DiffusionModelRunner)
    runner.pipeline = pipeline
    runner.od_config = od_config

    runner._install_runtime_services(enable_pec=False, pec_size=0)

    assert runner.cache_backend is cache_dit
    assert runner.od_config.cache_backend == "cache_dit"
    cache_dit.enable.assert_called_once_with(pipeline)

    teacache = TeaCacheBackend(DiffusionCacheConfig())
    monkeypatch.setattr(runner_module, "get_cache_backend", lambda *_: teacache)
    runner = object.__new__(runner_module.DiffusionModelRunner)
    runner.pipeline = pipeline
    runner.od_config = SimpleNamespace(
        model_class_name="QwenImage21Pipeline",
        cache_backend="tea_cache",
        cache_config=DiffusionCacheConfig(),
        diffusion_attention_schedule=None,
    )

    runner._install_runtime_services(enable_pec=False, pec_size=0)

    assert runner.cache_backend is None
    assert runner.od_config.cache_backend is None


def test_transformer_partial_shells_use_available_blocks():
    transformer = QwenImage21Transformer2DModel.__new__(QwenImage21Transformer2DModel)
    nn.Module.__init__(transformer)
    transformer.causal_block = True
    backend = SimpleNamespace(supports_piecewise_spans=True)
    transformer.transformer_blocks = [SimpleNamespace(attn=SimpleNamespace(attn=SimpleNamespace(attn_backend=backend)))]

    assert transformer.num_transformer_blocks == 1
    assert transformer._cache_dit_wrapped_blocks() is False
    assert transformer._resolve_attn_path("auto", False, False) == "piecewise"

    transformer.transformer_blocks = []
    assert transformer._resolve_attn_path("auto", False, False) == "mask"


def test_effective_cache_dit_policy_disables_decode_graphs():
    transformer = _tiny_transformer(cache_backend="cache_dit")

    assert transformer.enable_cuda_graph_decode is False
    assert transformer._decode_graph_manager is None


def test_qwen_cache_dit_skips_prefill_and_switches_cfg_halves():
    transformer = _tiny_transformer()
    assert transformer._decode_graph_manager is not None
    transformer._decode_graph_manager.try_decode = MagicMock(side_effect=AssertionError("decode graph replayed"))
    inputs = _inputs()

    with _cache_enabled(transformer) as (pipeline, backend):
        backend.refresh(pipeline, 4, verbose=False)
        set_separate_cfg(transformer, False)
        cache = _prefill_cache(transformer, inputs)
        context = _cache_context(transformer)
        assert context.executed_steps == 1
        assert all("cond" in layer for layer in cache)
        assert transformer._resolve_attn_path("auto", False, False) in {"mask", "piecewise"}

        _decode(transformer, cache, inputs, step=0)
        _decode(transformer, cache, inputs, step=1)
        _decode(transformer, cache, inputs, step=2)
        context = _cache_context(transformer)
        assert context.executed_steps == 4
        assert context.cached_steps

        backend.refresh(pipeline, 2, verbose=False)
        set_separate_cfg(transformer, True)
        cache = _prefill_cache(transformer, inputs, branches=("cond", "uncond"))
        assert _cache_context(transformer).executed_steps == 1

        _decode(transformer, cache, inputs, branches=("cond", "uncond"), step=0)
        context = _cache_context(transformer)
        assert context.cache_config.enable_separate_cfg is True
        assert context.executed_steps == 2
        assert context.transformer_executed_steps == 4

        set_separate_cfg(transformer, False)
        assert _cache_context(transformer).cache_config.enable_separate_cfg is False


def test_qwen_cache_dit_reads_per_layer_kv_cache_across_skipped_blocks():
    transformer = _tiny_transformer()
    inputs = _inputs()
    counts = [0, 0, 0]
    handles = []

    with _cache_enabled(transformer) as (pipeline, backend):
        for index, block in enumerate(transformer._original_transformer_blocks):
            handles.append(
                block.register_forward_hook(
                    lambda _module, _args, _output, index=index: counts.__setitem__(index, counts[index] + 1)
                )
            )

        backend.refresh(pipeline, 3, verbose=False)
        set_separate_cfg(transformer, False)
        cache = _prefill_cache(transformer, inputs)

        for index in range(3):
            counts[index] = 0
        _decode(transformer, cache, inputs, step=0)
        assert counts == [1, 1, 1]
        for index in range(3):
            counts[index] = 0
        baseline = _decode(transformer, cache, inputs, step=1)[0]
        assert counts == [1, 0, 1]
        assert 2 in _cache_context(transformer).cached_steps
        assert torch.isfinite(baseline).all()

        for index in range(3):
            sequence_cache = _clone_cache(cache)
            backend.refresh(pipeline, 3, verbose=False)
            set_separate_cfg(transformer, False)
            for layer in range(3):
                counts[layer] = 0
            _decode(transformer, sequence_cache, inputs, step=0)
            sequence_cache[index]["cond"]["key"].add_(5.0)
            for layer in range(3):
                counts[layer] = 0
            perturbed = _decode(transformer, sequence_cache, inputs, step=1)[0]
            assert counts == [1, 0, 1]
            assert torch.isfinite(perturbed).all()
            if index == 1:
                torch.testing.assert_close(perturbed, baseline, rtol=1e-5, atol=1e-6)
            else:
                assert not torch.allclose(perturbed, baseline, rtol=1e-5, atol=1e-6)

        for handle in handles:
            handle.remove()


def test_qwen_cache_dit_refreshes_from_effective_schedule_with_scm():
    transformer = _tiny_transformer(cache_backend="cache_dit")
    inputs = _inputs()

    with _cache_enabled(transformer, scm_policy="fast", scm_steps_policy="static") as (pipeline, backend):
        backend.refresh(pipeline, 20, verbose=False)
        set_separate_cfg(transformer, False)
        context = _cache_context(transformer)
        assert context.cache_config.num_inference_steps == 20
        assert len(context.cache_config.steps_computation_mask) == 20

        cache = _prefill_cache(transformer, inputs)
        assert _cache_context(transformer).executed_steps == 1
        for step in range(19):
            _decode(transformer, cache, inputs, step=step)
        assert _cache_context(transformer).executed_steps == 20

        # A request with an omitted step count uses the pipeline's 50-step
        # default. The runner cannot refresh from it before forward() resolves
        # the effective schedule, so the pipeline refreshes its own context.
        timesteps = torch.linspace(1.0, 0.0, 50)
        pipeline._cache_dit_refresh_for_schedule(pipeline, timesteps, None)
        set_separate_cfg(transformer, False)
        context = _cache_context(transformer)
        assert context.cache_config.num_inference_steps == 50
        assert len(context.cache_config.steps_computation_mask) == 50
        assert context.executed_steps == 0

        cache = _prefill_cache(transformer, inputs)
        for step in range(49):
            _decode(transformer, cache, inputs, step=step)
        assert _cache_context(transformer).executed_steps == 50


def test_qwen_cache_dit_clears_scm_mask_for_smaller_schedule():
    """A 5-step follow-up has no predefined SCM mask; a 20-step one must not leak."""

    transformer = _tiny_transformer(cache_backend="cache_dit")
    inputs = _inputs()

    with _cache_enabled(
        transformer,
        scm_policy="ultra",
        scm_steps_policy="static",
        residual_diff_threshold=0.0,
    ) as (pipeline, backend):
        backend.refresh(pipeline, 20, verbose=False)
        set_separate_cfg(transformer, False)
        context = _cache_context(transformer)
        assert context.cache_config.num_inference_steps == 20
        assert len(context.cache_config.steps_computation_mask) == 20
        # The 20-step ultra plan caches step 4, which is the final step of a
        # follow-up 5-step request if the old mask is retained.
        assert context.cache_config.steps_computation_mask[4] == 0

        cache = _prefill_cache(transformer, inputs)
        for step in range(19):
            _decode(transformer, cache, inputs, step=step)
        assert _cache_context(transformer).executed_steps == 20

        timesteps = torch.linspace(1.0, 0.0, 5)
        pipeline._cache_dit_refresh_for_schedule(pipeline, timesteps, None)
        set_separate_cfg(transformer, False)
        context = _cache_context(transformer)
        assert context.cache_config.num_inference_steps == 5
        assert context.cache_config.steps_computation_mask is None

        cache = _prefill_cache(transformer, inputs)
        for step in range(4):
            _decode(transformer, cache, inputs, step=step)
        context = _cache_context(transformer)
        assert context.executed_steps == 5
        # With the mask gone and the threshold disabled, every step computes;
        # the old static mask would have cached the final step.
        assert not context.cached_steps


def test_pipeline_refreshes_cache_from_resolved_timesteps_before_cfg(monkeypatch):
    pipeline = QwenImage21Pipeline.__new__(QwenImage21Pipeline)
    nn.Module.__init__(pipeline)
    pipeline.vae_scale_factor = 16
    pipeline._max_length = 8
    pipeline._attention_kwargs = {}
    pipeline.transformer = SimpleNamespace()
    events: list[object] = []
    timesteps = torch.arange(8, dtype=torch.float32)
    ctx = {
        "prompt_embeds": torch.zeros(1, 2, 8),
        "prompt_embeds_mask": torch.ones(1, 2, dtype=torch.bool),
        "negative_prompt_embeds": None,
        "negative_prompt_embeds_mask": None,
        "img_mask": torch.tensor([[False, False, True]]),
        "negative_img_mask": None,
        "latents": torch.zeros(1, 4, 4),
        "image_latents": None,
        "img_shapes": [[(1, 2, 2)]],
        "timesteps": timesteps,
        "do_true_cfg": False,
    }
    prepared = {}

    def prepare_generation_context(**kwargs):
        prepared.update(kwargs)
        return ctx

    pipeline._prepare_generation_context = prepare_generation_context
    pipeline._cache_dit_refresh_for_schedule = lambda _pipeline, steps, boundary: events.append(
        ("refresh", len(steps), boundary)
    )

    def diffuse(*args, **kwargs):
        events.append("diffuse")
        return ctx["latents"]

    def decode(*args, **kwargs):
        events.append("decode")
        return args[0]

    pipeline.diffuse = diffuse
    pipeline._decode_latents = decode
    monkeypatch.setattr(
        pipeline_module,
        "set_separate_cfg",
        lambda *_args, **_kwargs: events.append("cfg"),
    )
    monkeypatch.setattr(
        pipeline_module,
        "split_diffusion_output_by_request",
        lambda *_args, **_kwargs: "output",
    )
    sampling = SimpleNamespace(
        height=64,
        width=64,
        num_inference_steps=50,
        sigmas=[1.0, 0.5, 0.2],
        max_sequence_length=8,
        num_outputs_per_prompt=1,
        true_cfg_scale=1.0,
        output_type="latent",
    )
    request = SimpleNamespace(
        prompts=["prompt"],
        sampling_params_list=[sampling],
        collate_request_generators=lambda *_args: None,
        collate_request_tensors=lambda *_args: None,
    )

    result = pipeline.forward(request)

    assert result == "output"
    assert prepared["num_inference_steps"] == DEFAULT_NUM_INFERENCE_STEPS
    assert prepared["sigmas"] == sampling.sigmas
    assert events == [("refresh", 8, None), "cfg", "diffuse", "decode"]

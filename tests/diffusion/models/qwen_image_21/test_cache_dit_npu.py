# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Ascend NPU device tests for Qwen-Image-2.1 Cache-DiT support."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import cache_dit
import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.cache.cachedit import CacheDiTBackend, set_separate_cfg
from vllm_omni.diffusion.config import set_current_diffusion_config
from vllm_omni.diffusion.data import AttentionConfig, DiffusionCacheConfig, OmniDiffusionConfig
from vllm_omni.diffusion.models.qwen_image_21.qwen_image_21_transformer import (
    QwenImage21KVCache,
    QwenImage21Transformer2DModel,
)
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cache]


@dataclass(frozen=True)
class _SingleCardTPGroup:
    world_size: int = 1
    rank_in_group: int = 0


@pytest.fixture(autouse=True)
def _stub_tp_group(monkeypatch):
    """Run single-card NPU transformer tests without distributed process groups."""
    import vllm.distributed as vd
    import vllm.distributed.parallel_state as ps

    stub = _SingleCardTPGroup()
    monkeypatch.setattr(ps, "get_tp_group", lambda: stub, raising=False)
    monkeypatch.setattr(vd, "get_tp_group", lambda: stub, raising=False)
    monkeypatch.setattr(vd, "get_tensor_model_parallel_world_size", lambda: 1, raising=False)
    monkeypatch.setattr(vd, "get_tensor_model_parallel_rank", lambda: 0, raising=False)


def _require_npu() -> torch.device:
    if not current_omni_platform.is_npu() or not torch.npu.is_available():
        pytest.skip("Ascend NPU device is not available")
    return torch.device("npu:0")


def _tiny_npu_transformer(
    device: torch.device,
    *,
    attn_backend: str | None = None,
) -> tuple[QwenImage21Transformer2DModel, OmniDiffusionConfig]:
    attn_cfg = AttentionConfig(default=attn_backend) if attn_backend is not None else AttentionConfig()
    od_config = OmniDiffusionConfig(
        diffusion_attention_config=attn_cfg,
        enforce_eager=True,
        cache_backend="cache_dit",
    )
    with set_current_diffusion_config(od_config):
        torch.manual_seed(0)
        transformer = QwenImage21Transformer2DModel(
            od_config=od_config,
            num_layers=3,
            num_attention_heads=2,
            attention_head_dim=128,
            in_channels=16,
            out_channels=16,
            context_in_dim=32,
            axes_dims_rope=(16, 56, 56),
        ).eval()
        with torch.no_grad():
            for param in transformer.parameters():
                if param.is_floating_point():
                    param.normal_(mean=0.0, std=0.02)
        transformer = transformer.to(device=device, dtype=torch.bfloat16)
    return transformer, od_config


def _make_pipeline(transformer: QwenImage21Transformer2DModel):
    pipeline = type("QwenImage21NPUCacheTestPipeline", (), {})()
    pipeline.transformer = transformer
    return pipeline


@contextmanager
def _cache_enabled(
    transformer: QwenImage21Transformer2DModel,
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


def _cache_context(transformer: QwenImage21Transformer2DModel):
    return transformer._context_manager.get_context(transformer._context_names[0])


def _new_kv_cache(transformer: QwenImage21Transformer2DModel) -> QwenImage21KVCache:
    return QwenImage21KVCache({} for _ in range(transformer.num_transformer_blocks))


def _npu_inputs(device: torch.device, *, seed: int = 42) -> dict[str, object]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return {
        "hidden_states": torch.randn(1, 16, 16, generator=gen).to(device=device, dtype=torch.bfloat16),
        "encoder_hidden_states": torch.randn(1, 4, 32, generator=gen).to(device=device, dtype=torch.bfloat16),
        "img_shapes": [[(1, 4, 4)]],
        "img_mask": torch.tensor([[False, False, False, False, True, True, True, True]], device=device),
    }


@torch.no_grad()
def _forward_step(
    transformer: QwenImage21Transformer2DModel,
    kv_cache: QwenImage21KVCache,
    inputs: dict[str, object],
    *,
    device: torch.device,
    branch: str,
    step: int,
) -> torch.Tensor:
    return transformer(
        **inputs,
        timestep=torch.tensor([float(step + 1)], device=device),
        encoder_hidden_states_mask=None,
        attention_kwargs={"attn_path": "auto"},
        kv_cache=kv_cache,
        cache_branch=branch,
        return_dict=False,
    )[0]


@hardware_test(res={"npu": "A2"}, num_cards=1)
@pytest.mark.parametrize("attn_backend", [None, "TORCH_SDPA"], ids=["default_npu", "torch_sdpa"])
def test_qwen_cache_dit_npu_bf16_prefill_decode_and_disable(attn_backend: str | None):
    """Verify BF16 prefill, eager inplace-residual decode caching, and clean disable on Atlas A2."""
    device = _require_npu()
    assert cache_dit.platforms.current_platform.device_type == "npu"

    transformer, od_config = _tiny_npu_transformer(device, attn_backend=attn_backend)
    inputs = _npu_inputs(device)

    with set_current_diffusion_config(od_config), _cache_enabled(transformer) as (pipeline, backend):
        assert transformer._cache_dit_wrapped_blocks() is True
        expected_path = "piecewise" if attn_backend is None else "mask"
        assert transformer._resolve_attn_path("auto", False, False) == expected_path
        backend.refresh(pipeline, 4, verbose=False)
        set_separate_cfg(transformer, False)

        kv_cache = _new_kv_cache(transformer)
        outputs = [_forward_step(transformer, kv_cache, inputs, device=device, branch="cond", step=s) for s in range(4)]
        torch.npu.synchronize()

        context = _cache_context(transformer)
        assert all("cond" in layer for layer in kv_cache)
        assert context.executed_steps == 4
        assert len(context.cached_steps) > 0
        for out in outputs:
            assert out.device.type == "npu"
            assert out.dtype == torch.bfloat16
            assert torch.isfinite(out).all()

    assert transformer._cache_dit_wrapped_blocks() is False


@hardware_test(res={"npu": "A2"}, num_cards=1)
def test_qwen_cache_dit_npu_cfg_branch_switch_and_block_skip():
    """Verify separate CFG branch execution and middle-block skipping on Ascend NPU."""
    device = _require_npu()
    transformer, od_config = _tiny_npu_transformer(device, attn_backend=None)
    cond_inputs = _npu_inputs(device, seed=42)
    uncond_inputs = {**cond_inputs, "encoder_hidden_states": _npu_inputs(device, seed=99)["encoder_hidden_states"]}
    branch_inputs = {"cond": cond_inputs, "uncond": uncond_inputs}
    counts = [0, 0, 0]
    handles = []

    with set_current_diffusion_config(od_config), _cache_enabled(transformer) as (pipeline, backend):
        for idx, block in enumerate(transformer._original_transformer_blocks):
            handles.append(
                block.register_forward_hook(lambda _mod, _args, _out, idx=idx: counts.__setitem__(idx, counts[idx] + 1))
            )
        try:
            backend.refresh(pipeline, 3, verbose=False)
            set_separate_cfg(transformer, True)
            kv_cache = _new_kv_cache(transformer)

            for branch in ("cond", "uncond"):
                _forward_step(transformer, kv_cache, branch_inputs[branch], device=device, branch=branch, step=0)
            assert _cache_context(transformer).executed_steps == 1
            assert all("cond" in layer and "uncond" in layer for layer in kv_cache)

            counts[:] = [0, 0, 0]
            for branch in ("cond", "uncond"):
                _forward_step(transformer, kv_cache, branch_inputs[branch], device=device, branch=branch, step=1)
            assert counts == [2, 2, 2]

            counts[:] = [0, 0, 0]
            outs = [
                _forward_step(transformer, kv_cache, branch_inputs[branch], device=device, branch=branch, step=2)
                for branch in ("cond", "uncond")
            ]
            torch.npu.synchronize()
            assert counts == [2, 0, 2]
            assert all(torch.isfinite(out).all() for out in outs)
            assert not torch.allclose(outs[0], outs[1])

            context = _cache_context(transformer)
            assert context.cache_config.enable_separate_cfg is True
            assert context.executed_steps == 3
            assert context.transformer_executed_steps == 6

            set_separate_cfg(transformer, False)
            assert _cache_context(transformer).cache_config.enable_separate_cfg is False
        finally:
            for handle in handles:
                handle.remove()


@hardware_test(res={"npu": "A2"}, num_cards=1)
def test_qwen_cache_dit_npu_scm_schedule_switch_clears_mask():
    """Verify static SCM schedule switching (20 -> 5 steps) clears stale masks on NPU."""
    device = _require_npu()
    transformer, od_config = _tiny_npu_transformer(device, attn_backend=None)
    inputs = _npu_inputs(device)

    with (
        set_current_diffusion_config(od_config),
        _cache_enabled(
            transformer,
            scm_policy="ultra",
            scm_steps_policy="static",
            residual_diff_threshold=0.0,
        ) as (pipeline, backend),
    ):
        backend.refresh(pipeline, 20, verbose=False)
        set_separate_cfg(transformer, False)
        context = _cache_context(transformer)
        assert context.cache_config.num_inference_steps == 20
        assert len(context.cache_config.steps_computation_mask) == 20
        assert context.cache_config.steps_computation_mask[4] == 0

        kv_cache = _new_kv_cache(transformer)
        for step in range(20):
            _forward_step(transformer, kv_cache, inputs, device=device, branch="cond", step=step)
        assert _cache_context(transformer).executed_steps == 20

        timesteps = torch.linspace(1.0, 0.0, 5)
        pipeline._cache_dit_refresh_for_schedule(pipeline, timesteps, None)
        set_separate_cfg(transformer, False)
        context = _cache_context(transformer)
        assert context.cache_config.num_inference_steps == 5
        assert context.cache_config.steps_computation_mask is None

        kv_cache = _new_kv_cache(transformer)
        outs = [
            _forward_step(transformer, kv_cache, inputs, device=device, branch="cond", step=step) for step in range(5)
        ]
        torch.npu.synchronize()
        context = _cache_context(transformer)
        assert context.executed_steps == 5
        assert not context.cached_steps
        assert all(torch.isfinite(out).all() for out in outs)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""
Unit tests for the MagCache hook forward numerics.

The cached MagCache residual is the residual of the whole block stack
(tail output - head input). On a skipped step the head hook applies it
once; every other hooked block must pass its inputs through unchanged,
matching the reference implementation in diffusers.hooks.mag_cache.
"""

import pytest
import torch
import torch.nn as nn

from vllm_omni.diffusion.cache.magcache.config import MagCacheConfig
from vllm_omni.diffusion.cache.magcache.hook import (
    _MAG_CACHE_LEADER_BLOCK_HOOK,
    apply_mag_cache_hook,
)
from vllm_omni.diffusion.hooks.base import HookRegistry

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _CountingBlock(nn.Module):
    """Toy dual-stream block: adds a constant delta to hidden_states.

    Returns (encoder_hidden_states, hidden_states) to match the default
    TransformerBlockMetadata(return_hidden_states_index=1,
    return_encoder_hidden_states_index=0) registered by the hook.
    """

    def __init__(self, delta: float):
        super().__init__()
        self.delta = delta
        self.forward_calls = 0

    def forward(self, hidden_states, encoder_hidden_states):
        self.forward_calls += 1
        return encoder_hidden_states, hidden_states + self.delta


class _ToyTransformer(nn.Module):
    def __init__(self, n_blocks: int, delta: float = 1.0):
        super().__init__()
        self.blocks = nn.ModuleList(_CountingBlock(delta) for _ in range(n_blocks))

    def forward(self, hidden_states, encoder_hidden_states):
        for block in self.blocks:
            encoder_hidden_states, hidden_states = block(hidden_states, encoder_hidden_states)
        return hidden_states

    @property
    def total_forward_calls(self) -> int:
        return sum(block.forward_calls for block in self.blocks)


def _make_config(num_inference_steps: int = 2) -> MagCacheConfig:
    # retention_ratio=0.5 with 2 steps -> retention_step = 1: step 0 always
    # computes, step 1 with mag_ratio 1.0 accumulates zero error, which is a
    # guaranteed cache hit.
    return MagCacheConfig(
        transformer_type="Toy",
        threshold=0.24,
        max_skip_steps=5,
        retention_ratio=0.5,
        num_inference_steps=num_inference_steps,
        mag_ratios=torch.ones(num_inference_steps),
    )


def test_skipped_step_applies_full_stack_residual_once():
    n_blocks, delta = 3, 1.0
    model = _ToyTransformer(n_blocks=n_blocks, delta=delta)
    apply_mag_cache_hook(model, _make_config())

    x = torch.zeros(1, 4, 8)
    e = torch.zeros(1, 2, 8)

    # Step 0 computes and caches residual = tail_output - head_input.
    out_computed = model(x, e)
    assert torch.allclose(out_computed, x + n_blocks * delta)
    assert model.total_forward_calls == n_blocks

    # Step 1 is a cache hit: no block computes, and the cached residual is
    # applied exactly once, so the output matches the computed step.
    out_skipped = model(x, e)
    assert model.total_forward_calls == n_blocks, "step 1 was not skipped"
    assert torch.allclose(out_skipped, out_computed), (
        f"cached residual over-applied on skip: expected "
        f"{out_computed.flatten()[0].item()}, got {out_skipped.flatten()[0].item()}"
    )


def test_single_block_advances_schedule_on_skip():
    model = _ToyTransformer(n_blocks=1)
    apply_mag_cache_hook(model, _make_config(num_inference_steps=2))

    x = torch.zeros(1, 4, 8)
    e = torch.zeros(1, 2, 8)

    model(x, e)  # step 0: computed
    assert model.total_forward_calls == 1
    model(x, e)  # step 1: cache hit
    assert model.total_forward_calls == 1, "step 1 was not skipped"

    # The head hook is also the tail here, so a skipped step must still
    # advance the schedule; step 1 was the last step, which resets the
    # state for the next inference run.
    registry = HookRegistry.check_if_exists_or_initialize(model.blocks[0])
    hook = registry.get_hook(_MAG_CACHE_LEADER_BLOCK_HOOK)
    state = hook.state_manager.get_state()
    assert state.step_index == 0
    assert state._is_first_step
    assert state.previous_residual is None

    # A new run therefore starts by computing, not by replaying the stale
    # residual from the previous run.
    model(x, e)
    assert model.total_forward_calls == 2, "new run reused stale skip state"


class _SingleStreamBlock(nn.Module):
    """Toy single-stream block matching WanTransformerBlock's single-tensor return."""

    def __init__(self, delta: float):
        super().__init__()
        self.delta = delta
        self.forward_calls = 0

    def forward(self, hidden_states):
        self.forward_calls += 1
        return hidden_states + self.delta


class WanTransformer3DModel(nn.Module):
    """Minimal WanTransformer3DModel stand-in for MagCache strategy/backend tests."""

    def __init__(self, n_blocks: int = 2, delta: float = 1.0):
        super().__init__()
        self.blocks = nn.ModuleList(_SingleStreamBlock(delta) for _ in range(n_blocks))

    def forward(self, hidden_states):
        for block in self.blocks:
            hidden_states = block(hidden_states)
        return hidden_states

    @property
    def total_forward_calls(self) -> int:
        return sum(block.forward_calls for block in self.blocks)


def test_wan22_magcache_strategy_registration_and_single_stream_skip():
    from vllm_omni.diffusion.cache.magcache.strategy import (
        Wan22MagCacheStrategy,
        get_strategy,
    )

    strategy = get_strategy("WanTransformer3DModel")
    assert isinstance(strategy, Wan22MagCacheStrategy)
    assert len(strategy.mag_ratios) == 40

    interpolated = strategy.nearest_interp(strategy.mag_ratios, 20)
    assert len(interpolated) == 20

    meta = strategy.register_block_metadata(_SingleStreamBlock)
    assert meta is not None
    assert meta.return_hidden_states_index == 0
    assert meta.return_encoder_hidden_states_index is None

    model = WanTransformer3DModel(n_blocks=2, delta=1.5)
    apply_mag_cache_hook(model, _make_config(num_inference_steps=2), strategy=strategy)

    x = torch.zeros(1, 4, 8)
    out0 = model(x)
    assert torch.allclose(out0, x + 3.0)
    assert model.total_forward_calls == 2

    out1 = model(x)
    assert model.total_forward_calls == 2, "single-stream Wan block step 1 was not skipped"
    assert torch.allclose(out1, out0)


def test_magcache_backend_enables_and_refreshes_dual_transformers():
    from types import SimpleNamespace

    from vllm_omni.diffusion.cache.magcache.backend import MagCacheBackend
    from vllm_omni.diffusion.data import DiffusionCacheConfig

    t1 = WanTransformer3DModel(n_blocks=2, delta=1.0)
    t2 = WanTransformer3DModel(n_blocks=2, delta=2.0)
    pipeline = SimpleNamespace(transformer=t1, transformer_2=t2)

    cache_cfg = DiffusionCacheConfig(
        num_inference_steps=2,
        mag_threshold=0.24,
        mag_max_skip_steps=5,
        mag_retention_ratio=0.5,
        mag_ratios=torch.ones(2),
    )
    backend = MagCacheBackend(cache_cfg)
    backend.enable(pipeline)

    x = torch.zeros(1, 4, 8)
    assert torch.allclose(t1(x), x + 2.0)
    assert torch.allclose(t2(x), x + 4.0)
    assert t1.total_forward_calls == 2
    assert t2.total_forward_calls == 2

    # Refresh resets both transformers so the next call computes fresh.
    backend.refresh(pipeline, num_inference_steps=2)
    t1(x)
    t2(x)
    assert t1.total_forward_calls == 4
    assert t2.total_forward_calls == 4


class _LinearTimestepScheduler:
    """Minimal scheduler exposing descending timesteps from 1000..0 for boundary-split tests."""

    def __init__(self, num_train_timesteps: int = 1000):
        self.config = type("Cfg", (), {"num_train_timesteps": num_train_timesteps})()
        self.timesteps = torch.empty(0)

    def set_timesteps(self, num_inference_steps: int, device=None, shift=None):
        self.timesteps = torch.linspace(self.config.num_train_timesteps, 0.0, num_inference_steps + 1)[:-1]


def _get_head_hook(model: nn.Module):
    registry = HookRegistry.check_if_exists_or_initialize(model.blocks[0])
    return registry.get_hook(_MAG_CACHE_LEADER_BLOCK_HOOK)


def test_dual_expert_wan22_ratio_slicing_and_expert_switch():
    """Verify per-expert ratio slicing, local-to-global step mapping, and fresh expert switch."""
    from types import SimpleNamespace

    from vllm_omni.diffusion.cache.magcache.backend import MagCacheBackend
    from vllm_omni.diffusion.data import DiffusionCacheConfig

    t_high = WanTransformer3DModel(n_blocks=2, delta=1.0)
    t_low = WanTransformer3DModel(n_blocks=2, delta=2.0)
    scheduler = _LinearTimestepScheduler(num_train_timesteps=1000)
    pipeline = SimpleNamespace(
        transformer=t_high,
        transformer_2=t_low,
        scheduler=scheduler,
        boundary_ratio=0.75,
    )

    # 10 timesteps: [1000, 900, 800, 700, 600, 500, 400, 300, 200, 100]
    # boundary_timestep = 750 -> high=[1000, 900, 800] (3 steps), low=[700..100] (7 steps)
    distinct_ratios = torch.linspace(1.0, 0.991, 10)
    cache_cfg = DiffusionCacheConfig(
        num_inference_steps=10,
        mag_threshold=0.24,
        mag_max_skip_steps=2,
        mag_retention_ratio=0.2,
        mag_ratios=distinct_ratios,
    )
    backend = MagCacheBackend(cache_cfg)
    backend.enable(pipeline)

    assert backend._last_step_split == (3, 7)
    high_hook = _get_head_hook(t_high)
    low_hook = _get_head_hook(t_low)
    assert high_hook.config.num_inference_steps == 3
    assert low_hook.config.num_inference_steps == 7
    assert torch.allclose(high_hook.config.mag_ratios, distinct_ratios[:3])
    assert torch.allclose(low_hook.config.mag_ratios, distinct_ratios[3:])

    # Simulate the full 10-step Wan 2.2 denoising loop with timestep-based routing.
    x = torch.zeros(1, 4, 8)
    boundary_ts = pipeline.boundary_ratio * scheduler.config.num_train_timesteps
    high_computes, high_skips, low_computes, low_skips = 0, 0, 0, 0
    low_first_step_computed = None

    for t in scheduler.timesteps:
        if t >= boundary_ts:
            before = t_high.total_forward_calls
            out = t_high(x)
            assert torch.allclose(out, x + 2.0)
            if t_high.total_forward_calls > before:
                high_computes += 1
            else:
                high_skips += 1
        else:
            before = t_low.total_forward_calls
            out = t_low(x)
            assert torch.allclose(out, x + 4.0)
            computed = t_low.total_forward_calls > before
            if low_first_step_computed is None:
                low_first_step_computed = computed
            if computed:
                low_computes += 1
            else:
                low_skips += 1

    # Expert switch step MUST compute fresh on transformer_2 (never skip on step 0).
    assert low_first_step_computed is True
    assert high_computes + high_skips == 3
    assert low_computes + low_skips == 7
    assert high_skips >= 1
    assert low_skips >= 1


def test_dual_expert_refresh_updates_step_count_and_boundary():
    """Changing num_inference_steps or boundary_ratio in refresh() must re-slice both experts."""
    from types import SimpleNamespace

    from vllm_omni.diffusion.cache.magcache.backend import MagCacheBackend
    from vllm_omni.diffusion.data import DiffusionCacheConfig

    t_high = WanTransformer3DModel(n_blocks=2, delta=1.0)
    t_low = WanTransformer3DModel(n_blocks=2, delta=2.0)
    scheduler = _LinearTimestepScheduler(num_train_timesteps=1000)
    pipeline = SimpleNamespace(
        transformer=t_high,
        transformer_2=t_low,
        scheduler=scheduler,
        boundary_ratio=0.8,
    )

    backend = MagCacheBackend(
        DiffusionCacheConfig(
            num_inference_steps=10,
            mag_threshold=0.24,
            mag_max_skip_steps=5,
            mag_retention_ratio=0.1,
        )
    )
    backend.enable(pipeline)
    assert backend._last_step_split == (3, 7)  # 1000, 900, 800 >= 800

    # Change both step count (10 -> 20) and boundary_ratio (0.8 -> 0.6).
    pipeline.boundary_ratio = 0.6
    backend.refresh(pipeline, num_inference_steps=20)
    assert backend._last_step_split == (9, 11)  # 1000, 950, ..., 600 >= 600

    high_hook = _get_head_hook(t_high)
    low_hook = _get_head_hook(t_low)
    assert high_hook.config.num_inference_steps == 9
    assert low_hook.config.num_inference_steps == 11
    assert len(high_hook.config.mag_ratios) == 9
    assert len(low_hook.config.mag_ratios) == 11


def test_magcache_isolates_cfg_positive_and_negative_branches():
    """Positive and negative CFG passes must keep separate residuals and step indices."""
    model = WanTransformer3DModel(n_blocks=2, delta=0.0)

    def _fwd_block0(hidden_states):
        model.blocks[0].forward_calls += 1
        delta = 1.0 if getattr(model, "cfg_branch", None) == "positive" else -2.0
        return hidden_states + delta

    def _fwd_block1(hidden_states):
        model.blocks[1].forward_calls += 1
        return hidden_states

    model.blocks[0].forward = _fwd_block0  # type: ignore[method-assign]
    model.blocks[1].forward = _fwd_block1  # type: ignore[method-assign]

    from vllm_omni.diffusion.cache.magcache.strategy import get_strategy

    apply_mag_cache_hook(model, _make_config(num_inference_steps=2), strategy=get_strategy("WanTransformer3DModel"))
    x = torch.zeros(1, 4, 8)

    # Step 0: both positive and negative branches must compute fresh.
    model.cfg_branch = "positive"
    pos0 = model(x)
    model.cfg_branch = "negative"
    neg0 = model(x)
    assert torch.allclose(pos0, x + 1.0)
    assert torch.allclose(neg0, x - 2.0)
    assert model.total_forward_calls == 4

    # Step 1: both branches skip using their OWN cached residual (no leakage!).
    model.cfg_branch = "positive"
    pos1 = model(x)
    model.cfg_branch = "negative"
    neg1 = model(x)
    assert model.total_forward_calls == 4
    assert torch.allclose(pos1, x + 1.0)
    assert torch.allclose(neg1, x - 2.0)


def test_magcache_low_noise_only_and_zero_step_expert_fallback():
    """Supports low-noise-only checkpoints (transformer=None) and boundary_ratio=1.0."""
    from types import SimpleNamespace

    from vllm_omni.diffusion.cache.magcache.backend import MagCacheBackend
    from vllm_omni.diffusion.data import DiffusionCacheConfig

    # Case 1: Only transformer_2 loaded
    t_low_only = WanTransformer3DModel(n_blocks=2, delta=1.0)
    pipe_low = SimpleNamespace(transformer=None, transformer_2=t_low_only)
    backend = MagCacheBackend(DiffusionCacheConfig(num_inference_steps=4))
    backend.enable(pipe_low)
    assert _get_head_hook(t_low_only).config.num_inference_steps == 4

    # Case 2: Dual-transformer where boundary_ratio=1.01 gives n_high=0, n_low=4
    t_high = WanTransformer3DModel(n_blocks=2, delta=1.0)
    t_low = WanTransformer3DModel(n_blocks=2, delta=2.0)
    pipe_edge = SimpleNamespace(
        transformer=t_high,
        transformer_2=t_low,
        scheduler=_LinearTimestepScheduler(1000),
        boundary_ratio=1.01,
    )
    backend2 = MagCacheBackend(DiffusionCacheConfig(num_inference_steps=4))
    backend2.enable(pipe_edge)
    assert backend2._last_step_split == (0, 4)
    assert _get_head_hook(t_high).config.num_inference_steps == 1
    assert _get_head_hook(t_low).config.num_inference_steps == 4
    # A 1-step fallback expert always computes (never skips) if called.
    x = torch.zeros(1, 4, 8)
    t_high(x)
    t_high(x)
    assert t_high.total_forward_calls == 4


def test_dual_expert_refresh_for_denoise_schedule_per_request_boundary():
    """refresh_for_schedule must align expert slices with per-request timesteps/boundary."""
    from types import SimpleNamespace

    from vllm_omni.diffusion.cache.magcache.backend import MagCacheBackend
    from vllm_omni.diffusion.data import DiffusionCacheConfig

    t_high = WanTransformer3DModel(n_blocks=2, delta=1.0)
    t_low = WanTransformer3DModel(n_blocks=2, delta=2.0)
    # Engine boundary_ratio is None (per-request boundary_ratio passed to forward()).
    pipeline = SimpleNamespace(
        transformer=t_high,
        transformer_2=t_low,
        scheduler=_LinearTimestepScheduler(num_train_timesteps=1000),
        boundary_ratio=None,
    )

    ratios = [1.0 + 0.01 * i for i in range(12)]
    backend = MagCacheBackend(
        DiffusionCacheConfig(
            num_inference_steps=12,
            mag_ratios=ratios,
            mag_threshold=0.24,
            mag_max_skip_steps=5,
            mag_retention_ratio=0.1,
        )
    )
    backend.enable(pipeline)
    assert hasattr(pipeline, "_magcache_refresh_for_schedule")

    # Simulate Wan22Pipeline.forward() resolving a 12-step non-uniform schedule
    # with a per-request boundary_timestep=750.0 (5 high-noise, 7 low-noise steps).
    timesteps = torch.tensor([999.0, 960.0, 910.0, 840.0, 760.0, 700.0, 620.0, 520.0, 410.0, 290.0, 170.0, 50.0])
    pipeline._magcache_refresh_for_schedule(pipeline, timesteps, 750.0)

    assert backend._last_step_split == (5, 7)
    high_hook = _get_head_hook(t_high)
    low_hook = _get_head_hook(t_low)
    assert high_hook.config.num_inference_steps == 5
    assert low_hook.config.num_inference_steps == 7
    assert torch.allclose(high_hook.config.mag_ratios, torch.tensor(ratios[:5]))
    assert torch.allclose(low_hook.config.mag_ratios, torch.tensor(ratios[5:]))

    # Subsequent request with a different boundary_timestep=500.0 (8 high, 4 low).
    pipeline._magcache_refresh_for_schedule(pipeline, timesteps, 500.0)
    assert backend._last_step_split == (8, 4)
    assert _get_head_hook(t_high).config.num_inference_steps == 8
    assert _get_head_hook(t_low).config.num_inference_steps == 4
    assert torch.allclose(_get_head_hook(t_low).config.mag_ratios, torch.tensor(ratios[8:]))


def test_dual_expert_global_aligned_retention_budget():
    """Dual-expert retention_ratio protects the global initial steps, not just a fraction of n_high."""
    from types import SimpleNamespace

    from vllm_omni.diffusion.cache.magcache.backend import MagCacheBackend
    from vllm_omni.diffusion.data import DiffusionCacheConfig

    t_high = WanTransformer3DModel(n_blocks=2, delta=1.0)
    t_low = WanTransformer3DModel(n_blocks=2, delta=2.0)
    pipeline = SimpleNamespace(
        transformer=t_high,
        transformer_2=t_low,
        scheduler=_LinearTimestepScheduler(num_train_timesteps=1000),
        boundary_ratio=0.875,
    )

    backend = MagCacheBackend(
        DiffusionCacheConfig(
            num_inference_steps=28,
            mag_threshold=0.12,
            mag_max_skip_steps=2,
            mag_retention_ratio=0.25,
        )
    )
    # Explicit split=(12, 16) matching Wan 2.2 UniPC (shift=5.0) at 28 steps, b=0.875.
    backend.enable(pipeline, num_inference_steps=28, step_split=(12, 16))
    high_cfg = _get_head_hook(t_high).config
    low_cfg = _get_head_hook(t_low).config
    # Global retention = int(0.25 * 28 + 0.5) = 7 steps -> 7 on high, 1 (switch step) on low.
    assert int(high_cfg.retention_ratio * high_cfg.num_inference_steps + 0.5) == 7
    assert int(low_cfg.retention_ratio * low_cfg.num_inference_steps + 0.5) == 1

    # Overflow case: global retention (int(0.5 * 10 + 0.5) = 5) > n_high (3) -> high retains all 3, low retains 2.
    backend_overflow = MagCacheBackend(
        DiffusionCacheConfig(
            num_inference_steps=10,
            mag_threshold=0.12,
            mag_max_skip_steps=2,
            mag_retention_ratio=0.5,
        )
    )
    backend_overflow.enable(pipeline, num_inference_steps=10, step_split=(3, 7))
    h_ov = _get_head_hook(t_high).config
    l_ov = _get_head_hook(t_low).config
    assert int(h_ov.retention_ratio * h_ov.num_inference_steps + 0.5) == 3
    assert int(l_ov.retention_ratio * l_ov.num_inference_steps + 0.5) == 2


@pytest.mark.parametrize(("num_steps", "boundary_ratio", "expected"), [(10, 0.75, (3, 7)), (2, 0.875, (1, 1))])
def test_dual_expert_fallback_split_matches_linear_scheduler(num_steps, boundary_ratio, expected):
    from types import SimpleNamespace

    from vllm_omni.diffusion.cache.magcache.backend import MagCacheBackend

    sched_pipeline = SimpleNamespace(
        scheduler=_LinearTimestepScheduler(num_train_timesteps=1000),
        boundary_ratio=boundary_ratio,
    )
    fallback_pipeline = SimpleNamespace(boundary_ratio=boundary_ratio)

    sched_split = MagCacheBackend._split_dual_transformer_steps(sched_pipeline, num_steps)
    fallback_split = MagCacheBackend._split_dual_transformer_steps(fallback_pipeline, num_steps)
    assert sched_split == expected
    assert fallback_split == sched_split


def test_custom_registered_strategy_used_for_user_supplied_mag_ratios():
    from types import SimpleNamespace

    from vllm_omni.diffusion.cache.magcache.backend import MagCacheBackend
    from vllm_omni.diffusion.cache.magcache.strategy import (
        MagCacheStrategyRegistry,
        Wan22MagCacheStrategy,
        register_strategy,
    )
    from vllm_omni.diffusion.data import DiffusionCacheConfig

    class CustomTestTransformer3DModel(WanTransformer3DModel):
        pass

    cls_name = CustomTestTransformer3DModel.__name__
    register_strategy(cls_name, Wan22MagCacheStrategy())
    try:
        model = CustomTestTransformer3DModel(n_blocks=2, delta=1.0)
        pipeline = SimpleNamespace(transformer=model)
        backend = MagCacheBackend(
            DiffusionCacheConfig(
                num_inference_steps=6,
                mag_threshold=0.2,
                mag_max_skip_steps=2,
                mag_retention_ratio=0.2,
                mag_ratios=[1.0, 0.99, 0.98],
            )
        )
        backend.enable(pipeline)
        hook = _get_head_hook(model)
        assert hook.config.mag_ratios is not None
        assert len(hook.config.mag_ratios) == 6
    finally:
        MagCacheStrategyRegistry._registry.pop(cls_name, None)

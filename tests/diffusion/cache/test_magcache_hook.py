# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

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
    assert len(strategy.mag_ratios) == 50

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

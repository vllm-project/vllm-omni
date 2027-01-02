# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import pytest
import torch
from vllm.lora.layers.base_linear import BaseLinearLayerWithLoRA

from vllm_omni.lora.layers import base_linear as omni_base_linear
from vllm_omni.lora.layers.base_linear import OmniBaseLinearLayerWithLoRA

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


# The caps are keyed by the base-layer class name, so these stand in for the
# vLLM linear classes without pulling in a distributed process group.
class QKVParallelLinear(torch.nn.Module):
    pass


class MergedColumnParallelLinear(torch.nn.Module):
    pass


class ColumnParallelLinear(torch.nn.Module):
    pass


class _Config:
    def __init__(self, max_lora_rank: int):
        self.max_lora_rank = max_lora_rank
        self.fully_sharded_loras = False


def _layer(base_cls):
    layer = OmniBaseLinearLayerWithLoRA.__new__(OmniBaseLinearLayerWithLoRA)
    torch.nn.Module.__init__(layer)
    layer.base_layer = base_cls()
    return layer


@pytest.fixture(autouse=True)
def _clear_env(monkeypatch):
    monkeypatch.delenv(omni_base_linear.PER_LAYER_MAX_RANK_ENV, raising=False)
    omni_base_linear._per_layer_max_rank.cache_clear()
    yield
    omni_base_linear._per_layer_max_rank.cache_clear()


def test_without_caps_the_config_is_unchanged():
    config = _Config(512)
    assert _layer(QKVParallelLinear)._capped_lora_config(config) is config


def test_class_cap_and_default_fallback(monkeypatch):
    monkeypatch.setenv(
        omni_base_linear.PER_LAYER_MAX_RANK_ENV,
        '{"QKVParallelLinear": 384, "default": 128}',
    )
    config = _Config(512)
    assert _layer(QKVParallelLinear)._capped_lora_config(config).max_lora_rank == 384
    assert _layer(MergedColumnParallelLinear)._capped_lora_config(config).max_lora_rank == 128
    assert _layer(ColumnParallelLinear)._capped_lora_config(config).max_lora_rank == 128
    # The original config object is never mutated.
    assert config.max_lora_rank == 512


def test_cap_at_or_above_global_rank_is_ignored(monkeypatch):
    monkeypatch.setenv(omni_base_linear.PER_LAYER_MAX_RANK_ENV, '{"default": 512}')
    config = _Config(512)
    assert _layer(ColumnParallelLinear)._capped_lora_config(config) is config
    monkeypatch.setenv(omni_base_linear.PER_LAYER_MAX_RANK_ENV, '{"default": 64}')
    omni_base_linear._per_layer_max_rank.cache_clear()
    assert _layer(ColumnParallelLinear)._capped_lora_config(config).max_lora_rank == 64


def test_allocation_uses_the_capped_rank(monkeypatch):
    monkeypatch.setenv(omni_base_linear.PER_LAYER_MAX_RANK_ENV, '{"QKVParallelLinear": 384, "default": 128}')
    seen = []
    monkeypatch.setattr(
        BaseLinearLayerWithLoRA,
        "create_lora_weights",
        lambda self, max_loras, lora_config, model_config=None: seen.append(lora_config.max_lora_rank),
    )
    _layer(QKVParallelLinear)._allocate_lora_buffers(1, _Config(512))
    _layer(ColumnParallelLinear)._allocate_lora_buffers(1, _Config(512))
    assert seen == [384, 128]


@pytest.mark.parametrize(
    "spec",
    ["[128]", '{"default": 0}', '{"default": -1}', '{"default": 1.5}', '{"default": true}', "{"],
)
def test_invalid_specs_are_rejected(monkeypatch, spec):
    monkeypatch.setenv(omni_base_linear.PER_LAYER_MAX_RANK_ENV, spec)
    with pytest.raises(ValueError):
        _layer(ColumnParallelLinear)._capped_lora_config(_Config(512))


def _buffers(rank: int):
    return (torch.zeros(1, 1, rank, 4),)


def test_set_lora_rejects_a_factor_above_the_cap(monkeypatch):
    layer = _layer(QKVParallelLinear)
    layer.lora_a_stacked = _buffers(128)
    monkeypatch.setattr(BaseLinearLayerWithLoRA, "set_lora", lambda *args, **kwargs: None)
    with pytest.raises(ValueError, match="exceeds the 128-row buffer"):
        layer.set_lora(0, torch.zeros(256, 4), torch.zeros(4, 256))
    with pytest.raises(ValueError, match="exceeds the 128-row buffer"):
        layer.set_lora(0, [torch.zeros(256, 4), None], [torch.zeros(4, 256), None])


def test_set_lora_accepts_a_factor_that_fits(monkeypatch):
    layer = _layer(QKVParallelLinear)
    layer.lora_a_stacked = _buffers(128)
    calls = []
    monkeypatch.setattr(BaseLinearLayerWithLoRA, "set_lora", lambda *args, **kwargs: calls.append(args))
    layer.set_lora(0, torch.zeros(128, 4), torch.zeros(4, 128))
    assert len(calls) == 1
    assert layer._diffusion_lora_active_slices == (True,)

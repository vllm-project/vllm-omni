# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.cache.exact_projection_cache import ExactProjectionCache
from vllm_omni.diffusion.hooks import HookRegistry, ModelHook
from vllm_omni.diffusion.weight_management.interfaces import WeightBackend
from vllm_omni.diffusion.weight_management.startup import clear_process_weight_backend, set_process_weight_backend

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture
def unified():
    owner = object()
    set_process_weight_backend(WeightBackend.UNIFIED, owner=owner)
    try:
        yield
    finally:
        clear_process_weight_backend(owner=owner)


@pytest.fixture(autouse=True)
def tp1(monkeypatch):
    import vllm.distributed

    monkeypatch.setattr(vllm.distributed, "get_tensor_model_parallel_world_size", lambda: 1)


@pytest.mark.parametrize("replacement", ["placeholder", "view", "dtype"])
def test_unified_cached_value_survives_same_object_storage_rebinding(unified, replacement):
    cache = ExactProjectionCache()
    linear = nn.Linear(2, 2, bias=False)
    value = torch.tensor([[1.0, 2.0]])
    calls = []

    def compute():
        calls.append(True)
        return linear(value)

    with torch.no_grad():
        original = linear.weight.clone()
        cache.prepare(value)
        expected = cache.project("projection", linear, value, compute).clone()
        if replacement == "placeholder":
            linear.weight.data = torch.empty(0)
        elif replacement == "dtype":
            linear.weight.data = torch.empty(0, dtype=torch.float64)
        else:
            linear.weight.data = torch.cat((torch.zeros(2), original.flatten())).narrow(0, 2, 4).reshape(2, 2)
        assert torch.equal(cache.project("projection", linear, value, compute), expected)
        linear.weight.data = original.clone()
        assert torch.equal(cache.project("projection", linear, value, compute), expected)
    assert calls == [True]


def test_unbound_zero_binding_keeps_hits_and_generation_invalidates_copies(unified):
    cache = ExactProjectionCache()
    linear = nn.Linear(2, 2, bias=False)
    generation = [0]
    value = torch.ones(1, 2)
    calls = []

    def compute():
        calls.append(True)
        return linear(value)

    with torch.no_grad():
        cache.prepare(value)
        cache.project("projection", linear, value, compute)
        cache.bind_weight_generation(lambda: generation[0])
        cache.project("projection", linear, value, compute)
        assert len(calls) == 1
        linear.weight.copy_(torch.full_like(linear.weight, 2))
        generation[0] += 1
        assert torch.equal(cache.project("projection", linear, value, compute), linear(value))
        assert len(calls) == 2


@pytest.mark.parametrize(
    "change",
    [
        "parameter",
        "buffer",
        "quant_method",
        "slices",
        "stacked_a",
        "stacked_b",
        "inactive_stacked_a",
        "inactive_stacked_b",
    ],
)
def test_unified_object_and_execution_identity_changes_invalidate(unified, change):
    cache = ExactProjectionCache()
    linear = nn.Linear(2, 2, bias=False)
    linear.register_buffer("scale", torch.ones(1))
    linear.quant_method = object()
    linear.lora_a_stacked = (torch.ones(1, 2),)
    linear.lora_b_stacked = (torch.ones(2, 1),)
    linear._diffusion_lora_active_slices = (not change.startswith("inactive"),)
    value = torch.ones(1, 2)
    calls = []

    def compute():
        calls.append(True)
        result = linear(value) * linear.scale
        if linear._diffusion_lora_active_slices[0]:
            result = result + value @ linear.lora_a_stacked[0].T @ linear.lora_b_stacked[0].T
        return result

    with torch.no_grad():
        cache.prepare(value)
        cache.project("projection", linear, value, compute)
        cache.project("projection", linear, value, compute)
        if change == "parameter":
            linear.weight = nn.Parameter(linear.weight.clone() + 1)
        elif change == "buffer":
            linear.scale = torch.full_like(linear.scale, 2)
        elif change == "quant_method":
            linear.quant_method = object()
        elif change == "slices":
            linear._diffusion_lora_active_slices = (False,)
        elif change in ("stacked_a", "inactive_stacked_a"):
            linear.lora_a_stacked = (torch.full_like(linear.lora_a_stacked[0], 2),)
        else:
            linear.lora_b_stacked = (torch.full_like(linear.lora_b_stacked[0], 2),)
        actual = cache.project("projection", linear, value, compute)
        assert len(calls) == 2
        expected = compute()
        assert torch.equal(actual, expected)


def test_unified_inference_tensor_cache_never_needs_weight_versions(unified):
    with torch.inference_mode():
        linear = nn.Linear(2, 2)
        value = torch.ones(1, 2)
        cache = ExactProjectionCache()
        calls = []

        def compute():
            calls.append(True)
            return linear(value)

        cache.prepare(value)
        expected = cache.project("projection", linear, value, compute)
        assert torch.equal(cache.project("projection", linear, value, compute), expected)
        assert calls == [True]


def test_unified_signature_does_not_read_tensor_payload_or_version(unified, monkeypatch):
    linear = nn.Linear(2, 2)
    linear.register_buffer("scale", torch.ones(1))
    cache = ExactProjectionCache()

    def forbidden(*args):
        raise AssertionError("cache identity read tensor storage/version")

    monkeypatch.setattr(torch.Tensor, "data_ptr", forbidden)
    monkeypatch.setattr(torch.Tensor, "_version", property(forbidden))
    first = cache._cache_signature(linear)
    assert cache._cache_signature(linear) == first


def test_hookregistry_does_not_disable_unified_projection_reuse(unified):
    linear = nn.Linear(2, 2)
    HookRegistry.get_or_create(linear).register_hook("weight_runtime", ModelHook())
    cache = ExactProjectionCache()
    value = torch.ones(1, 2)
    calls = []

    def compute():
        calls.append(True)
        return linear(value)

    with torch.no_grad():
        cache.prepare(value)
        expected = cache.project("projection", linear, value, compute)
        assert torch.equal(cache.project("projection", linear, value, compute), expected)
    assert calls == [True]


def test_legacy_cache_signature_delegates_existing_signature(monkeypatch):
    cache = ExactProjectionCache()
    marker = (object(),)
    monkeypatch.setattr(cache, "_signature", lambda module: marker)

    def forbidden():
        pytest.fail("legacy signature read unified generation")

    cache.bind_weight_generation(forbidden)
    assert cache._cache_signature(nn.Linear(2, 2)) is marker

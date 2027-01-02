# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU tensor regressions for opt-in prebinding and zero-copy ownership transfer."""

import weakref

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.offloader import prebound_storage as storage
from vllm_omni.diffusion.offloader.config import parse_diffusion_offload_config

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.arange(12, dtype=torch.float32).reshape(3, 4))
        self.bias = nn.Parameter(torch.arange(3, dtype=torch.bfloat16))
        self.register_buffer("constant", torch.tensor([9], dtype=torch.int64), persistent=False)


def snapshot(block):
    return {
        name: (tensor, tensor.data_ptr(), tensor.detach().clone())
        for name, tensor in list(block.named_parameters()) + list(block.named_buffers())
    }


def assert_values(block, expected):
    actual = dict(list(block.named_parameters()) + list(block.named_buffers()))
    for name, (identity, _, value) in expected.items():
        assert actual[name] is identity
        assert torch.equal(actual[name], value)


def test_preserves_initialized_and_nonpersistent_values():
    block = Block()
    original = snapshot(block)
    assert storage.prebind_blocks([block], pin_memory=False, owner=block) == 1
    assert_values(block, original)
    with torch.no_grad():
        block.weight.fill_(42)
    assert block.constant.item() == 9
    assert storage.prebind_blocks([block], pin_memory=False, owner=block) == 0


def test_adoption_does_not_allocate_another_host_master(monkeypatch):
    block = Block()
    assert storage.prebind_blocks([block], pin_memory=False, owner=block) == 1
    prebound = storage.get_prebound_storage(block)
    original = torch.empty
    allocations = []

    def count(*args, **kwargs):
        result = original(*args, **kwargs)
        if result.numel():
            allocations.append(result.numel() * result.element_size())
        return result

    monkeypatch.setattr(torch, "empty", count)
    adopted = storage.adopt_prebound_storage(
        dict(block.named_parameters()), dict(block.named_buffers()), prebound, pin_memory=False
    )
    assert adopted is not None and adopted[0] is prebound.flats
    assert allocations == []
    storage.release_prebound_storage(block)
    assert storage.get_prebound_storage(block) is None
    assert sum(t.numel() * t.element_size() for t in adopted[0].values()) == 62


def test_replaced_parameter_mismatch_keeps_values():
    block = Block()
    storage.prebind_blocks([block], pin_memory=False, owner=block)
    prebound = storage.get_prebound_storage(block)
    block.weight = nn.Parameter(torch.ones_like(block.weight))
    before = snapshot(block)
    assert (
        storage.adopt_prebound_storage(
            dict(block.named_parameters()), dict(block.named_buffers()), prebound, pin_memory=False
        )
        is None
    )
    assert_values(block, before)


@pytest.mark.parametrize("kind", ["shared", "view", "prefix", "offset", "lazy"])
def test_unsupported_storage_is_untouched(kind):
    first, second = Block(), Block()
    if kind == "shared":
        second.weight = first.weight
    elif kind == "view":
        first.weight = nn.Parameter(torch.arange(24.0).reshape(3, 8)[:, ::2])
    elif kind == "prefix":
        first.weight = nn.Parameter(torch.arange(16.0)[:12].reshape(3, 4))
    elif kind == "offset":
        first.weight = nn.Parameter(torch.arange(16.0)[4:].reshape(3, 4))
    else:
        first.weight = nn.UninitializedParameter()
    pointer = None if kind == "lazy" else first.weight.data_ptr()
    assert (
        storage.prebind_blocks(
            [first, second] if kind == "shared" else [first], pin_memory=False, owner=nn.ModuleList([first, second])
        )
        == 0
    )
    if pointer is not None:
        assert first.weight.data_ptr() == pointer
    assert storage.get_prebound_storage(first) is None


def test_allocation_failure_leaves_current_block_intact(monkeypatch):
    block = Block()
    before = snapshot(block)
    original = torch.empty
    calls = 0

    def fail(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise MemoryError("injected host allocation failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", fail)
    with pytest.raises(MemoryError):
        storage.prebind_blocks([block], pin_memory=False, owner=block)
    assert_values(block, before)
    assert all(
        t.data_ptr() == before[name][1] for name, t in list(block.named_parameters()) + list(block.named_buffers())
    )
    assert storage.get_prebound_storage(block) is None


def test_rebind_failure_rolls_back(monkeypatch):
    block = Block()
    before = snapshot(block)
    original = storage.set_tensor_storage
    calls = 0

    def fail(target, value):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected binding failure")
        original(target, value)

    monkeypatch.setattr(storage, "set_tensor_storage", fail)
    with pytest.raises(RuntimeError):
        storage.prebind_blocks([block], pin_memory=False, owner=block)
    assert_values(block, before)
    assert storage.get_prebound_storage(block) is None


def test_pin_policy_mismatch_does_not_mutate():
    block = Block()
    storage.prebind_blocks([block], pin_memory=False, owner=block)
    before = snapshot(block)
    assert (
        storage.adopt_prebound_storage(
            dict(block.named_parameters()),
            dict(block.named_buffers()),
            storage.get_prebound_storage(block),
            pin_memory=True,
        )
        is None
    )
    assert_values(block, before)


@pytest.mark.parametrize("enabled", [False, True])
def test_policy_is_explicit_opt_in(enabled):
    result = parse_diffusion_offload_config(dict(mode="layer", components=["text_encoder"], low_cpu_mem_usage=enabled))
    assert result.low_cpu_mem_usage is enabled
    assert not parse_diffusion_offload_config(dict(mode="layer", components=["text_encoder"])).low_cpu_mem_usage


@pytest.mark.parametrize("value", [1, "true", None])
def test_policy_rejects_non_boolean(value):
    with pytest.raises(TypeError):
        parse_diffusion_offload_config(dict(mode="layer", components=["text_encoder"], low_cpu_mem_usage=value))


def test_alias_outside_selected_blocks_is_preserved():
    first, outside = Block(), Block()
    outside.weight = first.weight
    original = snapshot(first)
    assert storage.prebind_blocks([first], pin_memory=False, owner=nn.ModuleList([first, outside])) == 0
    assert first.weight is outside.weight
    assert_values(first, original)


@pytest.mark.parametrize(("outside_offset", "overlaps"), [(8, True), (16, False)], ids=["overlap", "adjacent"])
def test_distinct_storage_ranges_outside_selected_blocks(outside_offset, overlaps):
    backing = bytearray(32)
    first, outside = nn.Module(), nn.Module()
    first.register_buffer("weight", torch.frombuffer(backing, dtype=torch.float32, count=4))
    outside.register_buffer("weight", torch.frombuffer(backing, dtype=torch.float32, count=4, offset=outside_offset))
    owner = nn.ModuleList([first, outside])
    original_ptr = first.weight.data_ptr()
    assert outside.weight.data_ptr() == original_ptr + outside_offset

    expected = 0 if overlaps else 1
    assert storage.prebind_blocks([first], pin_memory=False, owner=owner) == expected
    if overlaps:
        assert first.weight.data_ptr() == original_ptr
        first.weight[2] = 42
        assert outside.weight[0].item() == 42
    else:
        assert first.weight.data_ptr() != original_ptr


def test_old_storage_released_before_allocating_next_block(monkeypatch):
    first, second = nn.Linear(4, 2, bias=False), nn.Linear(4, 2, bias=False)
    old_storage = weakref.ref(first.weight.untyped_storage())
    owner = nn.ModuleList([first, second])
    before = [snapshot(block) for block in owner]
    original_empty = torch.empty
    allocations = 0

    def check_lifetime(*args, **kwargs):
        nonlocal allocations
        allocations += 1
        if allocations == 2:
            assert old_storage() is None
        return original_empty(*args, **kwargs)

    assert old_storage() is not None
    monkeypatch.setattr(torch, "empty", check_lifetime)
    assert storage.prebind_blocks(owner, pin_memory=False, owner=owner) == 2
    assert allocations == 2
    for block, original in zip(owner, before, strict=True):
        assert_values(block, original)


@pytest.mark.parametrize(
    "mode,components,options",
    [
        ("module", ["text_encoder"], {}),
        ("layer", ["dit"], {}),
        ("layer", ["dit", "text_encoder"], {"dit": {"weight_transfer": "allgather"}}),
    ],
)
def test_low_memory_policy_rejects_other_backends(mode, components, options):
    with pytest.raises(ValueError):
        parse_diffusion_offload_config(
            dict(mode=mode, components=components, layer_options=options, low_cpu_mem_usage=True)
        )

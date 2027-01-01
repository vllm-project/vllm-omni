# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from contextlib import nullcontext
from dataclasses import replace

import pytest
import torch
from torch import nn

from tests.diffusion.weight_management.offload import test_fixed_transaction as fixed_cases
from tests.diffusion.weight_management.offload.conftest import topology
from tests.diffusion.weight_management.offload.test_module_transaction import Storage, write_and_seal
from vllm_omni.diffusion.hooks.base import HookRegistry, ModelHook
from vllm_omni.diffusion.weight_management.components import ComponentDecl, declare_components
from vllm_omni.diffusion.weight_management.errors import RuntimeFault
from vllm_omni.diffusion.weight_management.loader.catalog import build_catalog
from vllm_omni.diffusion.weight_management.offload import runtime as runtime_module
from vllm_omni.diffusion.weight_management.offload.plan import Transport
from vllm_omni.diffusion.weight_management.policy import HostPolicy, parse_policy_choice

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]
fixed_case = fixed_cases.fixed_case


@pytest.fixture
def ring_case(fixed_case, monkeypatch):
    case = configure_case(fixed_case, monkeypatch)
    yield case
    case.runtime.close()


def configure_case(case, monkeypatch):
    from vllm_omni.platforms import current_omni_platform

    platform = case.platform
    compute = platform.Stream()
    monkeypatch.setattr(
        platform.Stream,
        "wait_event",
        lambda self, event: case.events.append(("wait_event", self, event)),
        raising=False,
    )
    monkeypatch.setattr(
        platform.Event, "record", lambda self, stream=None: case.events.append(("record", self, stream)), raising=False
    )
    platform.current_stream = lambda: compute
    platform.stream = lambda stream: nullcontext()
    platform.is_graph_capturing = lambda: False
    monkeypatch.setattr(runtime_module, "current_omni_platform", platform)
    monkeypatch.setattr(current_omni_platform, "current_stream", platform.current_stream, raising=False)
    tx = case.planner.prepare_materialization(case.model, case.plan, case.storage)
    manifest, case.values = write_and_seal(case, tx)
    case.runtime = tx.commit(manifest)
    case.compute = compute
    case.events.clear()
    return case


def forward_block(case, index):
    weight = case.values[f"dit.blocks.{index}.weight"]
    inputs = torch.ones(1, weight.shape[1])
    actual = case.model.dit.blocks[index](inputs)
    assert torch.equal(actual, torch.nn.functional.linear(inputs, weight))
    return actual


@pytest.mark.parametrize("order", [(0, 1, 2, 0), (0, 2, 1, 1, 0, 2), (2, 0, 2, 1)])
def test_ring_forwards_use_only_fixed_backing_through_skips_and_prediction_misses(ring_case, order):
    case = ring_case
    transfer = case.runtime._transfer
    backing = transfer.ring(Transport.RANK_LOCAL).buffer
    address, size = backing.data_ptr(), backing.numel()
    with case.runtime.execution(), case.runtime.grad_mode():
        assert not torch.is_inference_mode_enabled()
        for index in order:
            forward_block(case, index)
            weight = case.model.dit.blocks[index].weight
            assert weight.untyped_storage().data_ptr() == address
            assert all(transfer.record(key).buffer is None for key in case.plan.units)
    assert (
        backing.numel()
        == size
        == sum(sorted((unit.device_bytes for unit in case.plan.units.values()), reverse=True)[:2])
    )
    assert any(event[0] == "wait_event" and event[1] is case.compute for event in case.events)
    assert any(event[0] == "record" and event[2] is case.compute for event in case.events)
    assert not any(event[0] == "wait" for event in case.events)


def test_ring_scope_capture_sleep_and_reload_preserve_fixed_address(ring_case):
    case = ring_case
    backing = case.runtime._transfer.ring(Transport.RANK_LOCAL).buffer
    address = backing.data_ptr()
    with pytest.raises(RuntimeFault, match="execution"):
        forward_block(case, 0)
    with case.runtime.execution(), case.runtime.grad_mode():
        case.platform.is_graph_capturing = lambda: True
        with pytest.raises(RuntimeFault, match="captur"):
            forward_block(case, 0)
        case.platform.is_graph_capturing = lambda: False
        forward_block(case, 0)
    case.runtime.before_sleep()
    assert all(block.weight.numel() == 0 for block in case.model.dit.blocks)
    assert backing.data_ptr() == address and case.storage.close_count == 0
    with pytest.raises(RuntimeFault, match="asleep"):
        with case.runtime.execution():
            pass
    case.runtime.after_wake()
    with case.runtime.execution(), case.runtime.grad_mode():
        forward_block(case, 2)
    assert backing.data_ptr() == address


def test_caught_forward_error_keeps_cache_override_and_allows_next_unit(ring_case):
    case = ring_case
    failure = ValueError("cache forward failed")

    class CacheHook(ModelHook):
        fail = True

        def new_forward(self, module, *args, **kwargs):
            assert module.weight.numel()
            if self.fail:
                self.fail = False
                raise failure
            return self.fn_ref.original_forward(*args, **kwargs)

    cache = CacheHook()
    registry = HookRegistry.get_or_create(case.model.dit.blocks[0])
    registry.register_hook("cache", cache)
    with case.runtime.execution(), case.runtime.grad_mode():
        with pytest.raises(ValueError) as caught:
            forward_block(case, 0)
        assert caught.value is failure
        forward_block(case, 1)
        forward_block(case, 0)
    assert registry.get_hook("cache") is cache
    case.runtime.close()
    assert registry.get_hook("_weight_offload_ring") is None


def test_caught_prefetch_error_resets_entry_before_next_forward(ring_case, monkeypatch):
    case = ring_case
    transfer = case.runtime._transfer
    copy_into = transfer.copy_into
    failure = ValueError("prefetch failed")
    calls = []

    def fail_second(unit_id, destination, *, stream=None):
        calls.append(unit_id)
        if len(calls) == 2:
            raise failure
        copy_into(unit_id, destination, stream=stream)

    monkeypatch.setattr(transfer, "copy_into", fail_second)
    with case.runtime.execution(), case.runtime.grad_mode():
        with pytest.raises(ValueError) as caught:
            forward_block(case, 0)
        assert caught.value is failure
        assert all(block.weight.numel() == 0 for block in case.model.dit.blocks)
        forward_block(case, 2)
        forward_block(case, 0)


@pytest.fixture
def two_dit_case(fixed_case, monkeypatch):
    case = fixed_case

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(2, 2))
            self.inner = nn.Linear(2, 2, bias=False)

        def forward(self, inputs):
            return self.inner(torch.nn.functional.linear(inputs, self.weight))

    model = nn.Module()
    for name in ("first", "second"):
        component = nn.Module()
        component.blocks = nn.ModuleList(Block() for _ in range(2))
        setattr(model, name, component)
    declare_components(
        model, tuple(ComponentDecl(name, "dit", name, repeated_blocks=("blocks",)) for name in ("first", "second"))
    )
    case.model = model
    case.catalog = build_catalog(model)
    case.plan = case.planner.plan(
        case.catalog, topology(), parse_policy_choice("layerwise", None, host=HostPolicy(False, 0))
    )
    case.plan = replace(case.plan, _request=replace(case.plan.host_request(), staging_bytes=32))
    case.plan.bind_groups({})
    case.storage = Storage(case.plan, model)
    case = configure_case(case, monkeypatch)
    yield case
    case.runtime.close()


def test_two_dits_nested_tensor_owners_and_actual_successors_share_one_ring(two_dit_case):
    case = two_dit_case
    inputs = torch.ones(1, 2)
    with case.runtime.execution(), case.runtime.grad_mode():
        for component, index in (("first", 0), ("second", 1), ("first", 1), ("second", 0), ("first", 0)):
            block = getattr(case.model, component).blocks[index]
            actual = block(inputs)
            prefix = f"{component}.blocks.{index}"
            expected = torch.nn.functional.linear(inputs, case.values[prefix + ".weight"])
            expected = torch.nn.functional.linear(expected, case.values[prefix + ".inner.weight"])
            assert torch.equal(actual, expected)
    assert (
        len([event for event in case.events if event[0] == "record" and event[2] is not case.platform.current_stream()])
        >= 5
    )


def test_nested_different_streaming_unit_rejected_before_displacement(two_dit_case):
    case = two_dit_case
    first = case.model.first.blocks[0]
    second = case.model.second.blocks[0]
    saved = case.values["first.blocks.0.weight"]

    class NestedHook(ModelHook):
        def new_forward(self, module, *args, **kwargs):
            with pytest.raises(RuntimeFault, match="active"):
                second(torch.ones(1, 2))
            assert torch.equal(first.weight, saved)
            return self.fn_ref.original_forward(*args, **kwargs)

    HookRegistry.get_or_create(first).register_hook("nested", NestedHook())
    with case.runtime.execution(), case.runtime.grad_mode():
        first(torch.ones(1, 2))
        second(torch.ones(1, 2))


def test_done_event_precedes_reuse_and_ready_follows_actual_copy(ring_case, monkeypatch):
    case = ring_case
    transfer = case.runtime._transfer
    copy_into = transfer.copy_into

    def traced_copy(unit_id, destination, *, stream=None):
        case.events.append(("copy", unit_id, stream))
        copy_into(unit_id, destination, stream=stream)

    monkeypatch.setattr(transfer, "copy_into", traced_copy)
    with case.runtime.execution(), case.runtime.grad_mode():
        for index in (0, 1, 2, 0):
            forward_block(case, index)
    resources = transfer.ring(Transport.RANK_LOCAL)
    waits = [
        (index, event)
        for index, event in enumerate(case.events)
        if event[0] == "wait_event" and event[1] is resources.copy_stream
    ]
    assert waits
    for index, event in waits:
        assert any(
            prior[0] == "record" and prior[1] is event[2] and prior[2] is case.compute for prior in case.events[:index]
        )
        next_copy = next(offset for offset in range(index + 1, len(case.events)) if case.events[offset][0] == "copy")
        assert case.events[next_copy + 1][0] == "record"
        assert case.events[next_copy + 1][2] is resources.copy_stream


def test_failed_drain_preserves_forward_error_and_rejects_future_execution(ring_case, monkeypatch):
    case = ring_case
    original = ValueError("forward failed")

    def failed_drain():
        raise RuntimeError("stream drain failed")

    with monkeypatch.context() as patch:
        patch.setattr(case.runtime._transfer, "drain", failed_drain)
        with pytest.raises(ValueError) as caught:
            with case.runtime.execution(), case.runtime.grad_mode():
                forward_block(case, 0)
                raise original
        assert caught.value is original
        with pytest.raises(RuntimeFault, match="stream drain failed"):
            with case.runtime.execution():
                pass
    assert case.runtime._unavailable == "stream drain failed"


def test_ring_close_is_local_idempotent_and_releases_all_bindings(ring_case, monkeypatch):
    case = ring_case
    resources = case.runtime._transfer.ring(Transport.RANK_LOCAL)

    def forbidden(*args, **kwargs):
        pytest.fail("local close started a collective")

    for name in ("all_gather", "all_gather_into_tensor", "barrier"):
        monkeypatch.setattr(torch.distributed, name, forbidden)
    with case.runtime.execution(), case.runtime.grad_mode():
        forward_block(case, 1)
    case.runtime.close()
    case.runtime.close()
    assert resources.buffer is resources.copy_stream is None
    assert not resources.ready and not resources.done
    assert case.storage.close_count == 1
    assert all(block.weight.numel() == 0 for block in case.model.dit.blocks)
    assert all(
        HookRegistry.get_or_create(block).get_hook("_weight_offload_ring") is None for block in case.model.dit.blocks
    )


@pytest.mark.parametrize("width", [8, 16])
def test_vae_reuses_idle_ring_and_reloads_prefetched_block(fixed_case, monkeypatch, width):
    case = fixed_case
    model = nn.Module()
    model.dit = case.model.dit
    model.decoder = nn.Sequential(nn.Linear(width, width, bias=False), nn.Linear(width, 8, bias=False))
    declare_components(
        model,
        (
            ComponentDecl("dit", "dit", "dit", repeated_blocks=("blocks",)),
            ComponentDecl("decoder", "vae", "decoder"),
        ),
    )
    case.model = model
    case.catalog = build_catalog(model)
    policy = parse_policy_choice(
        None, {"components": {"dit": {"mode": "layer"}, "vae": {"mode": "module"}}}, host=HostPolicy(False, 0)
    )
    case.plan = case.planner.plan(case.catalog, topology(), policy)
    case.plan.bind_groups({})
    case.storage = Storage(case.plan, model)
    case = configure_case(case, monkeypatch)
    backing = case.runtime._transfer.ring(Transport.RANK_LOCAL).buffer
    inputs = torch.ones(1, width)
    expected = inputs @ case.values["decoder.0.weight"].T @ case.values["decoder.1.weight"].T
    try:
        with case.runtime.execution(), case.runtime.grad_mode():
            forward_block(case, 0)
            assert torch.equal(model.decoder(inputs), expected)
            assert model.decoder[0].weight.data_ptr() == backing.data_ptr()
            shares_ring = model.decoder[1].weight.untyped_storage().data_ptr() == backing.data_ptr()
            assert shares_ring == (width == 8)
            forward_block(case, 1)
            assert model.decoder[0].weight.numel() == 0
    finally:
        case.runtime.close()


def test_tp1_embedding_reads_only_requested_host_rows(fixed_case, monkeypatch):
    from types import SimpleNamespace

    from vllm_omni.diffusion.models.minimax_h3.encoder import MiniMaxH3Qwen3VLVocabParallelEmbedding

    case = fixed_case
    model = nn.Module()
    model.dit = case.model.dit
    model.encoder = nn.Module()
    group = SimpleNamespace(rank_in_group=0, world_size=1)
    model.encoder.embed = MiniMaxH3Qwen3VLVocabParallelEmbedding(group, 8, 3, torch.float32)
    model.encoder.blocks = nn.ModuleList([nn.Linear(3, 3, bias=False)])
    declare_components(
        model,
        (
            ComponentDecl("dit", "dit", "dit", repeated_blocks=("blocks",)),
            ComponentDecl("encoder", "text_encoder", "encoder", repeated_blocks=("blocks",)),
        ),
    )
    case.model = model
    case.catalog = build_catalog(model)
    policy = parse_policy_choice(
        None, {"mode": "layer", "components": {"dit": {}, "text_encoder": {}}}, host=HostPolicy(False, 0)
    )
    case.plan = case.planner.plan(case.catalog, topology(), policy)
    case.plan = replace(case.plan, _request=replace(case.plan.host_request(), staging_bytes=32))
    case.plan.bind_groups({})
    case.storage = Storage(case.plan, model)
    configure_case(case, monkeypatch)
    ids = torch.tensor([[3, 1, 3]])
    try:
        with case.runtime.execution(), case.runtime.grad_mode():
            actual = model.encoder.embed(ids)
            assert torch.equal(actual, case.values["encoder.embed.weight"][ids])
            assert model.encoder.embed.weight.numel() == 0
            forward_block(case, 0)
    finally:
        case.runtime.close()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tests.diffusion.weight_management.fakes import make_startup_context
from tests.diffusion.weight_management.offload.conftest import FinalEntry, FinalManifest, topology
from tests.diffusion.weight_management.offload.test_module_transaction import Storage
from vllm_omni.diffusion.weight_management.components import ComponentDecl, declare_components
from vllm_omni.diffusion.weight_management.host.layout import build_layout
from vllm_omni.diffusion.weight_management.host.shard_storage import ShardHostStorage
from vllm_omni.diffusion.weight_management.host.sysapi import SysApi
from vllm_omni.diffusion.weight_management.interfaces import AllGatherGroup
from vllm_omni.diffusion.weight_management.loader.catalog import build_catalog
from vllm_omni.diffusion.weight_management.loader.manifest import expected_manifest
from vllm_omni.diffusion.weight_management.offload import transaction, transfer
from vllm_omni.diffusion.weight_management.offload.plan import Transport
from vllm_omni.diffusion.weight_management.offload.planner import UnifiedOffloader
from vllm_omni.diffusion.weight_management.parameter import copy_parameter_metadata
from vllm_omni.diffusion.weight_management.policy import HostPolicy, parse_policy_choice

pytest_plugins = ["tests.diffusion.weight_management.offload.test_registration_transaction"]

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def local_plan(planner, catalog):
    policy = parse_policy_choice(None, {"components": {"dit": {"mode": "layer"}}}, host=HostPolicy(False, 0))
    plan = planner.plan(catalog, topology(), policy)
    plan = replace(plan, _request=replace(plan.host_request(), staging_bytes=32))
    plan.bind_groups({})
    return plan


@pytest.fixture
def fixed_case(monkeypatch):
    model = nn.Module()
    model.dit = nn.Module()
    model.dit.blocks = nn.ModuleList(nn.Linear(size, 1, bias=False) for size in (3, 80, 130))
    declare_components(model, (ComponentDecl("dit", "dit", "dit", repeated_blocks=("blocks",)),))
    ctx = make_startup_context()
    ctx.od_config.model_class_name = "MiniMaxH3Pipeline"
    catalog = build_catalog(model)
    planner = UnifiedOffloader(ctx)
    plan = local_plan(planner, catalog)
    events: list[tuple[str, object]] = []

    class Stream:
        def synchronize(self):
            events.append(("wait", self))

    class Event:
        pass

    platform = SimpleNamespace(
        empty_cache=lambda: None,
        get_free_memory=lambda device: 100_000,
        Stream=Stream,
        Event=Event,
        synchronize=lambda: None,
    )
    monkeypatch.setattr(transaction, "current_omni_platform", platform)
    monkeypatch.setattr(transfer, "current_omni_platform", platform)
    return SimpleNamespace(
        model=model,
        ctx=ctx,
        catalog=catalog,
        plan=plan,
        planner=planner,
        storage=Storage(plan, model),
        platform=platform,
        events=events,
    )


def seal(case, tx):
    case.storage.connect_writer()
    entries, bindings = [], {}
    for name, decl in case.plan._tensors.items():
        tensor = case.model.get_parameter(name)
        target = tx.target(name)
        target.copy_(tensor)
        tensor.data = target
        bindings[name] = (tensor,)
        entries.append(FinalEntry(name, "dit", decl.shape, decl.dtype, decl.stride, "host", name, decl.aliases))
    manifest = FinalManifest(tuple(entries), bindings)
    case.storage.seal(manifest)
    return manifest


def test_ring_has_one_allocation_and_both_disjoint_positions(fixed_case):
    case = fixed_case
    tx = case.planner.prepare_materialization(case.model, case.plan, case.storage)
    runtime = tx.commit(seal(case, tx))
    resources = runtime._transfer
    ring = resources.ring(Transport.RANK_LOCAL)
    assert case.ctx.memory_pools.events[:2] == ["slots:enter", "slots:exit"]
    records = [resources.record(unit_id) for unit_id in case.plan.units]
    for first in records:
        for second in records:
            if first is second:
                continue
            left = next(iter(first.positions[0].values()))
            right = next(iter(second.positions[1].values()))
            assert left.untyped_storage().data_ptr() == right.untyped_storage().data_ptr() == ring.buffer.data_ptr()
            assert left.data_ptr() + first.unit.device_bytes <= right.data_ptr()
    runtime.close()
    assert ring.buffer is None and case.storage.close_count == 1


class TaggedParameter(nn.Parameter):
    __slots__ = ("partition",)


@pytest.fixture
def replica_case(fixed_case, monkeypatch):
    case = fixed_case
    case.ctx = replace(case.ctx, rank=1, world_size=3)
    case.planner = UnifiedOffloader(case.ctx)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda value: 3)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda value: 1)
    return case


def plan_shards(case, **other_components):
    components = {"dit": {"mode": "layer", "weight_transfer": "allgather"}, **other_components}
    policy = parse_policy_choice(None, {"components": components}, host=HostPolicy(False, 0))
    topo = replace(topology(), world_size=3, coordinates=topology().coordinates * 3)
    plan = case.planner.plan(case.catalog, topo, policy)
    case.plan = replace(plan, _request=replace(plan.host_request(), staging_bytes=32))
    groups = {"dit": (AllGatherGroup("dit", (0, 1, 2), object()),)}
    case.plan.bind_groups(groups)
    layout = build_layout(case.plan.host_request(), expected_manifest(case.catalog))
    layout.bind_groups(groups)
    return topo, layout


@pytest.fixture
def shard_case(replica_case):
    case = replica_case
    for block in case.model.dit.blocks:
        block.a = TaggedParameter(torch.ones(1), requires_grad=False)
        block.a.loader_tag = "keep"
        block.a.partition = 7
        block.z = nn.Parameter(torch.ones(1))
        block.tie = block.a
    case.catalog = build_catalog(case.model)
    _, layout = plan_shards(case)
    case.storage = ShardHostStorage(layout, SysApi())
    case.host_layout = layout
    return case


def write_shards(case, tx, *, swap=False):
    case.storage.connect_writer()
    entries, bindings = [], {}
    for name, decl in case.plan._tensors.items():
        tensor = case.model.get_parameter(name)
        target = tx.target(name)
        if swap:
            if not target.is_meta:
                target.copy_(tensor)
            replacement = tensor.__class__.__new__(tensor.__class__, target, requires_grad=tensor.requires_grad)
            copy_parameter_metadata(tensor, replacement)
            torch.utils.swap_tensors(tensor, replacement)
        else:
            target.copy_(tensor)
            tensor.data = target
        case.storage.note_written(name)
        for alias in (name, *decl.aliases):
            bindings[alias] = (tensor,)
        component = name.split(".")[0]
        entries.append(FinalEntry(name, component, decl.shape, decl.dtype, decl.stride, "host", name, decl.aliases))
    return FinalManifest(tuple(entries), bindings)


def seal_shards(case, tx):
    manifest = write_shards(case, tx, swap=True)
    case.storage.seal(manifest)
    return manifest


def test_shards_have_separate_slots_order_buffers_and_zero_copy_owned_sources(shard_case):
    case = shard_case
    original = case.model.dit.blocks[1].a
    tx = case.planner.prepare_materialization(case.model, case.plan, case.storage)
    manifest = seal_shards(case, tx)
    assert original.is_meta and original.partition == 7
    runtime = tx.commit(manifest)
    resources = runtime._transfer
    ring = resources.ring(Transport.ALLGATHER)
    slots = resources.shard_slots
    expected_slot = (case.plan.device_demand.shard_slot_bytes - 3 * 8) // 2
    assert len(slots) == 2 and all(slot.buffer.numel() == expected_slot for slot in slots)
    addresses = {
        ring.buffer.data_ptr(),
        *(slot.buffer.data_ptr() for slot in slots),
        resources.order_receives["dit"].data_ptr(),
    }
    assert len(addresses) == 4 and resources.order_receives["dit"].shape == (3,)
    for unit in case.plan.units.values():
        record = resources.record(unit.unit_id)
        ranges = case.storage.ranges(unit)
        assert len(record.sources) == len(ranges) == len(record.groups) == 1
        assert record.order.dtype == torch.int64 and record.order.numel() == 1
        assert record.sources[0].data_ptr() == ranges[0].address
        assert record.sources[0].numel() == ranges[0].length == record.groups[0].segment_bytes
        assert record.sources[0].dtype == torch.uint8
        assert len(record.shard_views) == 2
        assert record.shard_views[0][0].data_ptr() == slots[0].buffer.data_ptr()
        assert record.shard_views[1][0].data_ptr() == slots[1].buffer.data_ptr()
    assert len({resources.record(key).order.item() for key in case.plan.units}) == len(case.plan.units)
    assert case.model.dit.blocks[1].a is original is case.model.dit.blocks[1].tie
    assert type(original) is TaggedParameter and not original.requires_grad and original.loader_tag == "keep"
    assert original.device.type == "cpu" and original.numel() == 0 and original.partition == 7
    unit = next(unit for unit in case.plan.units.values() if "dit.blocks.1.a" in unit.tensors)
    resources.activate(unit.unit_id, resources.record(unit.unit_id).positions[0])
    assert case.model.dit.blocks[1].a is original is case.model.dit.blocks[1].tie
    assert original.numel() == 1 and original.partition == 7 and original.loader_tag == "keep"
    runtime.close()
    assert all(slot.buffer is None for slot in slots)


@pytest.mark.parametrize("corruption", ["count", "length", "bounds"])
def test_invalid_owned_shards_fail_commit_even_with_pinning_disabled(shard_case, corruption):
    from vllm_omni.diffusion.weight_management.errors import CommitError

    case = shard_case
    tx = case.planner.prepare_materialization(case.model, case.plan, case.storage)
    manifest = seal_shards(case, tx)
    ranges = case.storage.ranges

    def broken(unit):
        spans = ranges(unit)
        if corruption == "count":
            return spans + spans
        if corruption == "length":
            return [replace(spans[0], length=spans[0].length + 1)]
        return [replace(spans[0], address=spans[0].mapping.address - 1)]

    case.storage.ranges = broken
    with pytest.raises(CommitError):
        tx.commit(manifest)
    tx.abort()
    tx.abort()


@pytest.mark.parametrize("growth", [False, True])
def test_replacement_rebuilds_final_ring_views_or_rejects_growth(fixed_case, growth):
    from tests.diffusion.weight_management.offload.conftest import registered_catalog
    from vllm_omni.diffusion.weight_management.errors import CommitError

    case = fixed_case
    name = "dit.blocks.2.weight"
    case.catalog = registered_catalog(
        case.model, {"dit": replace(case.catalog.entries["dit"], finalize_replaced=(name,))}
    )
    case.plan = local_plan(case.planner, case.catalog)
    case.storage = Storage(case.plan, case.model)
    tx = case.planner.prepare_materialization(case.model, case.plan, case.storage)
    manifest = seal(case, tx)
    size = 500 if growth else 70
    replacement = torch.ones(1, size)
    case.model.dit.blocks[2].weight.data = replacement
    case.storage.views[name] = replacement
    manifest = replace(
        manifest,
        entries=tuple(
            replace(entry, shape=(1, size), stride=(size, 1)) if entry.name == name else entry
            for entry in manifest.entries
        ),
    )
    if growth:
        with pytest.raises(CommitError, match="ring demand"):
            tx.commit(manifest)
        tx.abort()
    else:
        runtime = tx.commit(manifest)
        record = runtime._transfer.record(case.plan.placement(name).unit_id)
        assert record.positions[0][name].shape == (1, size)
        assert record.sources[0].data_ptr() == replacement.data_ptr()
        assert (
            runtime._transfer.ring(Transport.RANK_LOCAL).buffer.numel()
            == case.plan.rings[Transport.RANK_LOCAL].buffer_bytes
        )
        runtime.close()


def test_use_loader_rejects_streaming_without_scheduling(fixed_case):
    from vllm_omni.diffusion.weight_management.errors import RuntimeFault

    case = fixed_case
    tx = case.planner.prepare_materialization(case.model, case.plan, case.storage)
    runtime = tx.commit(seal(case, tx))
    with pytest.raises(RuntimeFault, match="rank-local use Unit"):
        runtime._transfer.load(next(iter(case.plan.units)))
    with runtime.grad_mode():
        assert not torch.is_inference_mode_enabled()
    runtime.close()


@pytest.mark.parametrize("failure", ["ring", "stream", "event"])
def test_preparation_failure_releases_fixed_resources_without_storage_ownership(fixed_case, monkeypatch, failure):
    import weakref

    from vllm_omni.diffusion.weight_management.errors import PrepareError

    case = fixed_case
    allocated = []
    empty = torch.empty

    def allocate(*args, **kwargs):
        tensor = empty(*args, **kwargs)
        allocated.append(weakref.ref(tensor))
        return tensor

    def fail():
        raise ValueError("injected fixed preparation failure")

    monkeypatch.setattr(torch, "empty", allocate)
    if failure == "ring":
        monkeypatch.setattr(case.platform, "Stream", fail)
    elif failure == "stream":
        monkeypatch.setattr(case.platform, "Event", fail)
    else:
        event = case.platform.Event
        count = 0

        def second_event():
            nonlocal count
            count += 1
            if count == 2:
                return fail()
            return event()

        monkeypatch.setattr(case.platform, "Event", second_event)
    with pytest.raises(PrepareError):
        case.planner.prepare_materialization(case.model, case.plan, case.storage)
    assert case.storage.close_count == 0
    assert all(reference() is None for reference in allocated)


@pytest.mark.parametrize("inference", [False, True])
@pytest.mark.parametrize("fixture_name", ["fixed_case", "shard_case"])
def test_views_and_placeholders_are_normal_tensors_under_outer_grad_modes(request, fixture_name, inference):
    case = request.getfixturevalue(fixture_name)
    mode = torch.inference_mode() if inference else torch.no_grad()
    with mode:
        tx = case.planner.prepare_materialization(case.model, case.plan, case.storage)
        assert torch.is_inference_mode_enabled() is inference
        assert not torch.is_grad_enabled()
    runtime = tx.commit(seal_shards(case, tx) if fixture_name == "shard_case" else seal(case, tx))
    record = runtime._transfer.record(next(iter(case.plan.units)))
    assert all(not tensor.is_inference() for position in record.positions for tensor in position.values())
    assert not case.model.dit.blocks[0].weight.is_inference()
    assert all(not slot.buffer.is_inference() for slot in runtime._transfer.shard_slots)
    if record.order is not None:
        assert not record.order.is_inference()
        assert record.order._version == 0
    assert next(iter(record.positions[0].values()))._version == 0
    runtime.close()


@pytest.mark.parametrize("missing", [True, False])
def test_prepare_validates_canonical_host_partition_before_allocations(fixed_case, missing):
    from vllm_omni.diffusion.weight_management.errors import PrepareError

    case = fixed_case
    requests = case.plan.host_request().units
    case.plan = replace(
        case.plan,
        _request=replace(case.plan.host_request(), units=requests[:-1] if missing else (*requests, requests[0])),
    )
    case.plan.bind_groups({})
    with pytest.raises(PrepareError, match="coverage"):
        case.planner.prepare_materialization(case.model, case.plan, case.storage)
    assert not case.ctx.memory_pools.events and case.storage.close_count == 0


def test_shared_ledger_close_drains_then_unregisters_then_staging_then_placeholders(registration_case, monkeypatch):
    import weakref

    from tests.diffusion.weight_management.offload.test_module_transaction import write_and_seal

    case = registration_case
    case.plan = replace(case.plan, registration_limit_bytes=4096)
    case.plan.bind_groups({})
    events = []
    unregister, storage_close = case.platform.unregister_host_range, case.storage.close

    def trace(cls, method, event):
        original = getattr(cls, method)

        def logged(owner):
            events.append(event)
            return original(owner)

        monkeypatch.setattr(cls, method, logged)

    def unregister_logged(address):
        assert all(reference() is not None for reference in stages)
        events.append("unregister")
        unregister(address)

    def storage_logged():
        assert all(reference() is None for reference in stages)
        assert all(param.numel() == 0 for param in case.model.parameters())
        events.append("host")
        storage_close()

    trace(transfer.UnitTransfer, "drain", "drain")
    trace(transfer.UnitRecord, "close", "device")
    trace(transfer._Stage, "close", "stage")
    trace(transfer._Binding, "close", "placeholder")
    case.platform.unregister_host_range = unregister_logged
    case.storage.close = storage_logged
    tx = case.planner.prepare_materialization(case.model, case.plan, case.storage)
    runtime = tx.commit(write_and_seal(case, tx)[0])
    stages = [weakref.ref(stage.buffer) for stage in runtime._transfer._staging]
    runtime.close()
    completed = tuple(events)
    runtime.close()
    tx.abort()
    assert tuple(events) == completed
    assert events[0] == "drain" and events[-1] == "host"
    assert max(i for i, event in enumerate(events) if event == "device") < events.index("unregister")
    assert events.index("unregister") < events.index("stage") < events.index("placeholder")
    assert events.count("drain") == events.count("unregister") == events.count("host") == 1
    assert events.count("stage") == 2

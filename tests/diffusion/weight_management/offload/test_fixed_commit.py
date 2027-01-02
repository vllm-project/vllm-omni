# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from dataclasses import replace

import pytest
import torch
from torch import nn

from tests.diffusion.weight_management.offload.conftest import registered_catalog, topology
from tests.diffusion.weight_management.offload.test_fixed_transaction import (
    local_plan,
    plan_shards,
    seal,
    seal_shards,
    write_shards,
)
from tests.diffusion.weight_management.offload.test_module_transaction import Storage, write_and_seal
from vllm_omni.diffusion.weight_management.components import ComponentDecl, declare_components
from vllm_omni.diffusion.weight_management.errors import CommitError, LifecycleError
from vllm_omni.diffusion.weight_management.host.election import ElectionRecord, ElectionResources
from vllm_omni.diffusion.weight_management.host.layout import build_layout
from vllm_omni.diffusion.weight_management.host.shard_storage import ShardHostStorage
from vllm_omni.diffusion.weight_management.host.share import SharePlan, ShareSet
from vllm_omni.diffusion.weight_management.host.storage import CompositeHostStorage
from vllm_omni.diffusion.weight_management.host.sysapi import SysApi
from vllm_omni.diffusion.weight_management.interfaces import AllGatherGroup
from vllm_omni.diffusion.weight_management.loader.catalog import build_catalog
from vllm_omni.diffusion.weight_management.loader.manifest import expected_manifest
from vllm_omni.diffusion.weight_management.offload.plan import Transport
from vllm_omni.diffusion.weight_management.policy import HostPolicy, parse_policy_choice

pytest_plugins = ["tests.diffusion.weight_management.offload.test_fixed_transaction"]
pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_real_waiter_metadata_can_prepare_before_writer_connection(fixed_case):
    case = fixed_case
    layout = build_layout(case.plan.host_request(), expected_manifest(case.catalog))
    layout.bind_groups({})
    fingerprint = "0" * 32
    shared = ShareSet(fingerprint, b"\0fixed-transaction-test", "machine", (0,), 0)
    sharing = SharePlan(fingerprint, True, (shared,), (0,), (None,))
    election = ElectionRecord(0, "remote", fingerprint, 123, 0, True, 0, 2**40, layout.demand(), None)
    storage = CompositeHostStorage(
        case.ctx, layout, topology(), sharing, (election,), "expected", {}, "group", SysApi()
    )
    storage.adopt_resources(ElectionResources())
    tx = case.planner.prepare_materialization(case.model, case.plan, storage)
    with pytest.raises(LifecycleError, match="connected"):
        tx.target(next(iter(case.plan._tensors)))
    tx.abort()
    tx.abort()


def test_mixed_transports_share_only_their_own_ring_and_fixed_pools(replica_case):
    case = replica_case
    model = nn.Module()
    model.dit = case.model.dit
    model.encoder = nn.Module()
    model.encoder.blocks = nn.ModuleList(nn.Linear(size, 1, bias=False) for size in (17, 90))
    declare_components(
        model,
        (
            ComponentDecl("dit", "dit", "dit", repeated_blocks=("blocks",)),
            ComponentDecl("encoder", "text_encoder", "encoder", repeated_blocks=("blocks",)),
        ),
    )
    case.model = model
    case.catalog = build_catalog(model)
    topo, layout = plan_shards(case, text_encoder={"mode": "layer"})
    sharing = SharePlan("0" * 32, False, (), (None,) * 3, (None,) * 3)
    elections = tuple(
        ElectionRecord(rank, "private", None, None, None, None, None, 2**40, layout.demand(), None) for rank in range(3)
    )
    case.storage = CompositeHostStorage(case.ctx, layout, topo, sharing, elections, "expected", {}, "group", SysApi())
    case.storage.adopt_resources(ElectionResources())
    tx = case.planner.prepare_materialization(model, case.plan, case.storage)
    manifest = write_shards(case, tx)
    case.storage.seal(manifest)
    runtime = tx.commit(manifest)
    resources = runtime._transfer
    local, gathered = resources.ring(Transport.RANK_LOCAL), resources.ring(Transport.ALLGATHER)
    assert local.buffer.data_ptr() != gathered.buffer.data_ptr()
    assert local.buffer.numel() == case.plan.rings[Transport.RANK_LOCAL].buffer_bytes
    assert gathered.buffer.numel() == case.plan.rings[Transport.ALLGATHER].buffer_bytes
    runtime.close()


@pytest.mark.parametrize("change", ["shrink", "dtype"])
def test_final_shard_relayout_rebuilds_or_rejects_slot_growth(shard_case, change):
    case = shard_case
    name = "dit.blocks.0.a" if change == "dtype" else "dit.blocks.2.weight"
    case.storage.close()
    case.catalog = registered_catalog(
        case.model, {"dit": replace(case.catalog.entries["dit"], finalize_replaced=(name,))}
    )
    _, layout = plan_shards(case)
    case.storage = ShardHostStorage(layout, SysApi())
    tx = case.planner.prepare_materialization(case.model, case.plan, case.storage)
    manifest = write_shards(case, tx)
    parameter = case.model.get_parameter(name)
    parameter.data = torch.ones((1, 70)) if change == "shrink" else torch.ones(1, dtype=torch.float16)
    manifest = replace(
        manifest,
        entries=tuple(
            replace(entry, shape=tuple(parameter.shape), dtype=parameter.dtype, stride=tuple(parameter.stride()))
            if entry.name == name
            else entry
            for entry in manifest.entries
        ),
    )
    if change == "dtype":
        from vllm_omni.diffusion.weight_management.errors import FinalizeError

        with pytest.raises(FinalizeError):
            case.storage.seal(manifest)
        with pytest.raises(CommitError, match="shard-slot"):
            tx.commit(manifest)
        tx.abort()
    else:
        case.storage.seal(manifest)
        runtime = tx.commit(manifest)
        record = runtime._transfer.record(case.plan.placement(name).unit_id)
        assert record.positions[0][name].shape == (1, 70)
        assert record.groups[0].segment_bytes == case.storage.ranges(record.unit)[0].length
        assert record.sources[0].data_ptr() == case.storage.ranges(record.unit)[0].address
        assert record.assembled_views[0][0].numel() == record.groups[0].padded_bytes
        runtime.close()


def test_final_use_demand_growth_is_rejected_at_commit(module_tx):
    case = module_tx
    name = "text.weight"
    case.catalog = registered_catalog(
        case.model,
        {
            key: replace(entry, finalize_replaced=(name,)) if key == "text" else entry
            for key, entry in case.catalog.entries.items()
        },
    )
    case.plan = case.planner.plan(
        case.catalog, topology(), parse_policy_choice("module", None, host=HostPolicy(False, 0))
    )
    case.plan = replace(case.plan, _request=replace(case.plan.host_request(), staging_bytes=32))
    case.plan.bind_groups({})
    case.storage = Storage(case.plan, case.model)
    tx = case.planner.prepare_materialization(case.model, case.plan, case.storage)
    manifest, _ = write_and_seal(case, tx)
    case.model.text.weight.data = torch.ones(2, 80)
    manifest = replace(
        manifest,
        entries=tuple(
            replace(entry, shape=(2, 80), stride=(80, 1)) if entry.name == name else entry for entry in manifest.entries
        ),
    )
    with pytest.raises(CommitError, match="use demand"):
        tx.commit(manifest)
    tx.abort()


def test_allgather_registration_covers_owned_segments_without_full_meta_sources(shard_case, monkeypatch):
    case = shard_case
    case.plan = replace(case.plan, pin_cpu_memory=True)
    case.plan.bind_groups({"dit": (AllGatherGroup("dit", (0, 1, 2), object()),)})
    calls: list[tuple[object, ...]] = []
    case.platform.host_registration_support = lambda: (True, True)
    case.platform.register_host_range = lambda address, length, **kwargs: calls.append(("register", address, length))
    case.platform.host_range_is_pinned = lambda address: True
    case.platform.unregister_host_range = lambda address: calls.append(("unregister", address))
    tx = case.planner.prepare_materialization(case.model, case.plan, case.storage)
    manifest = seal_shards(case, tx)
    assert any(tensor.is_meta for references in manifest.bindings.values() for tensor in references)
    runtime = tx.commit(manifest)
    assert runtime._transfer._registered_units == frozenset(case.plan.units)
    assert not runtime._transfer._staging
    registered = len([call for call in calls if call[0] == "register"])
    assert registered > 0
    runtime.close()
    assert len([call for call in calls if call[0] == "unregister"]) == registered


def test_order_tensors_are_admitted_as_permanent_extra_bytes(shard_case):
    from vllm_omni.diffusion.weight_management.errors import DeviceCapacityError

    case = shard_case
    demand = case.plan.device_demand
    extra = 8 * sum(unit.transport is Transport.ALLGATHER for unit in case.plan.units.values())
    required = (
        demand.resident_bytes
        + demand.overlay_bytes
        + demand.ring_bytes
        + demand.shard_slot_bytes
        + max(demand.write_transient_bytes, demand.service_use_bytes)
        + extra
    )
    case.platform.get_free_memory = lambda device: required - 1
    with pytest.raises(DeviceCapacityError, match=f"permanent_extra={extra}"):
        case.planner.prepare_materialization(case.model, case.plan, case.storage)
    case.platform.get_free_memory = lambda device: required
    case.planner.prepare_materialization(case.model, case.plan, case.storage).abort()


def test_sole_streaming_unit_reuses_its_single_ring_extent(fixed_case):
    case = fixed_case
    model = nn.Module()
    model.dit = nn.Module()
    model.dit.blocks = nn.ModuleList((nn.Linear(80, 1, bias=False),))
    declare_components(model, (ComponentDecl("dit", "dit", "dit", repeated_blocks=("blocks",)),))
    case.model = model
    case.catalog = build_catalog(model)
    case.plan = local_plan(case.planner, case.catalog)
    case.storage = Storage(case.plan, model)
    tx = case.planner.prepare_materialization(model, case.plan, case.storage)
    runtime = tx.commit(seal(case, tx))
    record = runtime._transfer.record(next(iter(case.plan.units)))
    buffer = runtime._transfer.ring(Transport.RANK_LOCAL).buffer
    assert buffer.numel() == record.unit.device_bytes
    assert next(iter(record.positions[0].values())).data_ptr() == next(iter(record.positions[1].values())).data_ptr()
    runtime.close()


def test_binding_failure_keeps_residency_unpublished_until_abort(module_tx, monkeypatch):
    from vllm_omni.diffusion.weight_management.offload.transfer import UnitTransfer

    case = module_tx
    tx = case.planner.prepare_materialization(case.model, case.plan, case.storage)
    manifest, _ = write_and_seal(case, tx)

    def fail(*args):
        raise ValueError("injected final record binding failure")

    monkeypatch.setattr(UnitTransfer, "bind", fail)
    with pytest.raises(CommitError):
        tx.commit(manifest)
    assert all(entry.fully_resident is None for entry in case.catalog.entries.values())
    assert case.storage.close_count == 0
    tx.abort()
    assert case.storage.close_count == 1


@pytest.mark.parametrize("destination", ["dtype", "short", "shape", "device"])
def test_copy_into_rejects_invalid_destinations_before_copying(fixed_case, monkeypatch, destination):
    from vllm_omni.diffusion.weight_management.errors import RuntimeFault

    case = fixed_case
    tx = case.planner.prepare_materialization(case.model, case.plan, case.storage)
    runtime = tx.commit(seal(case, tx))
    unit_id = next(iter(case.plan.units))
    buffers = {
        "dtype": torch.empty(1024),
        "short": torch.empty(0, dtype=torch.uint8),
        "shape": torch.empty(2, 1024, dtype=torch.uint8),
        "device": torch.empty(1024, dtype=torch.uint8, device="meta"),
    }

    def forbidden_copy(*args, **kwargs):
        pytest.fail("invalid destination reached a payload copy")

    monkeypatch.setattr(torch.Tensor, "copy_", forbidden_copy)
    with pytest.raises(RuntimeFault, match="destination"):
        runtime._transfer.copy_into(unit_id, buffers[destination])
    runtime.close()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""AllGather transfer from full host views spread across several mappings."""

import mmap
from dataclasses import replace

import pytest
import torch
from torch import nn

from tests.diffusion.weight_management.offload.conftest import topology
from tests.diffusion.weight_management.offload.test_fixed_transaction import seal
from tests.diffusion.weight_management.offload.test_module_transaction import Storage
from vllm_omni.diffusion.weight_management.errors import CommitError
from vllm_omni.diffusion.weight_management.host.local_storage import Mapping, MemoryRange, merged_ranges
from vllm_omni.diffusion.weight_management.host.sysapi import HostMapping
from vllm_omni.diffusion.weight_management.interfaces import AllGatherGroup
from vllm_omni.diffusion.weight_management.loader.catalog import build_catalog
from vllm_omni.diffusion.weight_management.offload.planner import UnifiedOffloader
from vllm_omni.diffusion.weight_management.policy import HostPolicy, parse_policy_choice

pytest_plugins = ["tests.diffusion.weight_management.offload.test_fixed_transaction"]
pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]
PAGE = mmap.PAGESIZE


def mapped_case(case, monkeypatch, rank, pin):
    first = nn.Linear(5, 1, bias=False)
    first.a = nn.Parameter(torch.arange(5.0))
    first.b = nn.Parameter(torch.tensor([5.0]))
    first.small = nn.Parameter(torch.tensor([10.0], dtype=torch.float16))
    first.large = nn.Parameter(torch.arange(3 * PAGE // 8, dtype=torch.float64))
    first.weight.data.copy_(torch.arange(6.0, 11.0))
    case.model.dit.blocks = nn.ModuleList([first, nn.Linear(1, 1, bias=False)])
    case.catalog = build_catalog(case.model)
    policy = parse_policy_choice(
        None,
        {"components": {"dit": {"mode": "layer", "weight_transfer": "allgather"}}},
        host=HostPolicy(pin, 0),
    )
    case.planner = UnifiedOffloader(replace(case.ctx, rank=rank, world_size=3, policy=policy))
    topo = replace(topology(), world_size=3, coordinates=topology().coordinates * 3)
    plan = case.planner.plan(case.catalog, topo, policy)
    case.plan = replace(plan, _request=replace(plan.host_request(), staging_bytes=32))
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 3)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group: rank)
    case.plan.bind_groups({"dit": (AllGatherGroup("dit", (0, 1, 2), object()),)})

    storage = case.storage = Storage(case.plan, case.model)
    monkeypatch.setattr(storage, "ranges", lambda unit: merged_ranges(case.spans, unit.tensors))
    case.spans = {}
    pages = {"0.a": 2, "0.b": 0, "0.weight": 0, "0.small": 1, "0.large": 3, "1.weight": 6}
    owners = [HostMapping(-1, 7 * PAGE), HostMapping(-1, PAGE)]
    checkpoint, shared = (torch.frombuffer(owner.buffer, dtype=torch.uint8) for owner in owners)
    for name, decl in case.plan._tensors.items():
        key = name.removeprefix("dit.blocks.")
        data = shared if key == "0.b" else checkpoint
        kind = "shared" if data is shared else "checkpoint"
        mapping = Mapping(kind, data.data_ptr(), data.numel(), kind)
        offset = pages[key] * PAGE
        storage.views[name] = data[offset : offset + decl.nbytes].view(decl.dtype).view(decl.shape)
        case.spans[name] = MemoryRange(mapping.address + offset, decl.nbytes, mapping, data is checkpoint)
    case.calls = []
    case.platform.host_registration_support = lambda: (True, True)
    case.platform.register_host_range = lambda address, length, **kw: case.calls.append((address, length))
    case.platform.host_range_is_pinned = lambda address: True
    case.platform.unregister_host_range = lambda address: None
    tx = case.planner.prepare_materialization(case.model, case.plan, storage)
    return tx, seal(case, tx), owners


@pytest.mark.parametrize("pin", [False, True])
@pytest.mark.parametrize("rank", [0, 1, 2])
def test_full_mappings_transfer_only_owned_fragments_and_zero_padding(fixed_case, monkeypatch, rank, pin):
    case = fixed_case
    tx, manifest, owners = mapped_case(case, monkeypatch, rank, pin)
    expected = {name: tensor.clone() for name, tensor in case.storage.views.items()}
    runtime = tx.commit(manifest)
    transfer = runtime._transfer
    try:
        assert bool(transfer._staging) != pin
        for key in case.plan.units:
            record = transfer.record(key)
            destination = transfer.shard_slots[0].buffer.fill_(255)
            transfer.copy_into(key, destination)
            for group, view in zip(record.groups, record.shard_views[0]):
                flat = torch.cat([expected[t.name].flatten() for t, _ in record.layout if t.dtype == group.dtype])
                data = flat.view(torch.uint8)
                start = rank * group.segment_bytes
                part = data[start : start + group.segment_bytes]
                assert torch.equal(view[: part.numel()], part)
                assert not view[part.numel() :].any()
            if rank and record.unit.tensors == ("dit.blocks.1.weight",):
                assert not record.spans
        if rank == 1:
            record = transfer.record(case.plan.placement("dit.blocks.0.a").unit_id)
            expected_pieces = [("a", 16, 4), ("b", 0, 4), ("weight", 0, 8), ("large", PAGE, PAGE)]
            assert [(raw.data_ptr(), raw.numel()) for raw, _ in record.spans] == [
                (case.spans[f"dit.blocks.0.{name}"].address + offset, size) for name, offset, size in expected_pieces
            ]
        large = case.spans["dit.blocks.0.large"].address
        registered = {ptr for address, size in case.calls for ptr in range(address, address + size, PAGE)}
        assert registered.intersection(range(large, large + 3 * PAGE, PAGE)) == (
            {large + rank * PAGE} if pin else set()
        )
        assert len(registered) == ((4, 4, 2)[rank] if pin else 0)
    finally:
        runtime.close()
        for owner in owners:
            owner.close()


def test_full_mapping_checks_unowned_tensor_coverage_without_pinning(fixed_case, monkeypatch):
    case = fixed_case
    tx, manifest, owners = mapped_case(case, monkeypatch, 1, False)
    name = "dit.blocks.1.weight"
    case.spans[name] = replace(case.spans[name], length=1)
    try:
        with pytest.raises(CommitError, match="outside its sealed ranges"):
            tx.commit(manifest)
    finally:
        tx.abort()
        for owner in owners:
            owner.close()

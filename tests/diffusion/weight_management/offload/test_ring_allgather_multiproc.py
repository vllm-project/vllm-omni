# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import time
from contextlib import nullcontext
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch import nn

from tests.diffusion.weight_management.fakes import make_startup_context
from tests.diffusion.weight_management.offload.conftest import FinalEntry, FinalManifest, topology
from vllm_omni.diffusion.weight_management.backing import FileSource, FileStamp
from vllm_omni.diffusion.weight_management.components import (
    ComponentDecl,
    OverlaySlotDecl,
    ShardGroupSpec,
    declare_components,
)
from vllm_omni.diffusion.weight_management.host.election import ElectionRecord, ElectionResources
from vllm_omni.diffusion.weight_management.host.layout import build_layout
from vllm_omni.diffusion.weight_management.host.share import SharePlan
from vllm_omni.diffusion.weight_management.host.storage import CompositeHostStorage
from vllm_omni.diffusion.weight_management.host.sysapi import SysApi
from vllm_omni.diffusion.weight_management.interfaces import AllGatherGroup, ParallelCoordinate
from vllm_omni.diffusion.weight_management.loader.catalog import build_catalog
from vllm_omni.diffusion.weight_management.loader.manifest import expected_manifest
from vllm_omni.diffusion.weight_management.offload import ring, runtime, transaction, transfer, transport
from vllm_omni.diffusion.weight_management.offload.plan import Transport
from vllm_omni.diffusion.weight_management.offload.planner import UnifiedOffloader
from vllm_omni.diffusion.weight_management.policy import HostPolicy, parse_policy_choice

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.parallel]


class Stream:
    def __init__(self):
        self.actions = []

    def synchronize(self):
        self.actions.append(("synchronize",))

    def wait_event(self, event):
        self.actions.append(("wait", event))


class Event:
    def __init__(self):
        self.actions = []
        self.complete = True

    def record(self, stream=None):
        self.actions.append(("record", stream))

    def synchronize(self):
        self.actions.append(("synchronize",))

    def query(self):
        return self.complete


def make_case(
    monkeypatch,
    rank,
    world_size,
    group,
    *,
    device="cpu",
    platform=None,
    groups=None,
    shard_groups=None,
    local=False,
    extras=False,
    pin=False,
    checkpoint=None,
):
    model = nn.Module()
    groups = {"dit": (AllGatherGroup("dit", tuple(range(world_size)), group),)} if groups is None else groups
    declarations = []
    for component_index, name in enumerate((*groups, *(("encoder",) if local and rank % 2 else ()))):
        component = nn.Module()
        component.blocks = nn.ModuleList(nn.Linear(size, 1, bias=False) for size in (3, 67, 129))
        spec = None if shard_groups is None else shard_groups.get(name)
        for index, block in enumerate(component.blocks):
            block.weight.data.copy_(
                torch.arange(block.weight.numel()).reshape_as(block.weight)
                + 10 * index
                + 100 * component_index
                + (1000 * spec.rank if spec is not None else 0)
            )
            block.extra = nn.Parameter(torch.arange(3 + index, dtype=torch.bfloat16))
        setattr(model, name, component)
        declarations.append(
            ComponentDecl(
                name,
                "text_encoder" if name == "encoder" or extras else "dit",
                name,
                repeated_blocks=("blocks",),
                shard_group=spec,
            )
        )
    if extras:
        model.dit.blocks[0].register_buffer("scratch", torch.arange(7), persistent=False)
        model.resident = nn.Linear(4, 4)
        model.use = nn.Linear(4, 4)
        declarations.extend(
            (ComponentDecl("resident", "dit", "resident"), ComponentDecl("use", "image_encoder", "use"))
        )
    values = {name: value.detach().clone() for name, value in model.named_parameters()}
    declare_components(model, tuple(declarations))
    ctx = replace(make_startup_context(), rank=rank, world_size=world_size, device=torch.device(device))
    ctx.od_config.model_class_name = "MiniMaxH3Pipeline"
    planner = UnifiedOffloader(ctx)
    catalog = build_catalog(
        model, overlay_slots=(OverlaySlotDecl("overlay", "dit.blocks.0", (2, 2), torch.float32),) if extras else ()
    )
    policy = parse_policy_choice(
        None,
        {
            "components": {
                "text_encoder" if extras else "dit": {"mode": "layer", "weight_transfer": "allgather"},
                **({"image_encoder": {"mode": "module"}} if extras else {}),
                **({"text_encoder": {"mode": "layer"}} if local else {}),
            }
        },
        host=HostPolicy(pin, 1 if pin else 0),
    )
    topo = replace(
        topology(),
        world_size=world_size,
        coordinates=tuple(
            replace(topology().coordinates[0], dp=ParallelCoordinate(world_size, item)) for item in range(world_size)
        ),
    )
    plan = planner.plan(catalog, topo, policy)
    plan = replace(plan, _request=replace(plan.host_request(), staging_bytes=32))
    plan.bind_groups(groups)
    expected = expected_manifest(catalog)
    if checkpoint is not None:
        offsets = {}
        data = bytearray()
        for name, value in values.items():
            if name.startswith("dit.blocks.1."):
                continue
            data.extend(bytes(-len(data) % value.element_size()))
            offsets[name] = len(data)
            data.extend(value.view(torch.uint8).numpy().tobytes())
        if rank == 0:
            checkpoint.write_bytes(data)
        dist.barrier()
        stamp = FileStamp.from_stat(checkpoint.stat())
        sources = {k: FileSource(str(checkpoint), offset, values[k].nbytes, stamp) for k, offset in offsets.items()}
        expected = replace(expected, file_sources=sources)
    layout = build_layout(plan.host_request(), expected)
    layout.bind_groups(groups)
    sharing = SharePlan("0" * 32, False, (), (None,) * world_size, (None,) * world_size)
    elections = tuple(
        ElectionRecord(item, "private", None, None, None, None, None, 2**40, layout.demand(), None)
        for item in range(world_size)
    )
    storage = CompositeHostStorage(ctx, layout, topo, sharing, elections, "expected", {}, "group", SysApi())
    storage.adopt_resources(ElectionResources())
    compute = Stream()
    if platform is None:
        platform = SimpleNamespace(
            Stream=Stream,
            Event=Event,
            stream=lambda stream: nullcontext(),
            current_stream=lambda: compute,
            synchronize=lambda: None,
            empty_cache=lambda: None,
            get_free_memory=lambda device: 1_000_000,
            is_graph_capturing=lambda: False,
        )
    for module in (transaction, transfer, transport, ring, runtime):
        monkeypatch.setattr(module, "current_omni_platform", platform, raising=False)
    tx = planner.prepare_materialization(model, plan, storage)
    storage.connect_writer()
    entries, bindings = [], {}
    for name, decl in plan._tensors.items():
        parameter = model.get_parameter(name)
        target = tx.target(name)
        host = target is not None
        if target is None:
            with ctx.memory_pools.weights():
                target = values[name].to(device=ctx.device, copy=True)
        elif not target.is_meta:
            target.copy_(values[name])
        replacement = nn.Parameter(target, requires_grad=parameter.requires_grad)
        torch.utils.swap_tensors(parameter, replacement)
        if host:
            storage.note_written(name)
        bindings[name] = (parameter,)
        entries.append(
            FinalEntry(
                name,
                name.split(".")[0],
                decl.shape,
                decl.dtype,
                decl.stride,
                "host" if host else "device",
                name if host else None,
                decl.aliases,
            )
        )
    manifest = FinalManifest(tuple(entries), bindings)
    storage.seal(manifest)
    result = tx.commit(manifest)
    return SimpleNamespace(
        model=model, values=values, runtime=result, transfer=result._transfer, plan=plan, storage=storage
    )


def check_forwards(case, orders=((0, 2, 1), (0, 1, 2), (2, 0, 2, 1)), *, component="dit"):
    backing = case.transfer.ring(Transport.ALLGATHER).buffer
    address, size = backing.data_ptr(), backing.numel()
    for order in orders:
        with case.runtime.execution(), case.runtime.grad_mode():
            for index in order:
                block = getattr(case.model, component).blocks[index]
                expected = case.values[f"{component}.blocks.{index}.weight"]
                inputs = torch.ones(1, expected.shape[1], device=backing.device)
                assert torch.equal(block(inputs).cpu(), nn.functional.linear(inputs.cpu(), expected))
                for name in ("weight", "extra"):
                    assert torch.equal(getattr(block, name).cpu(), case.values[f"{component}.blocks.{index}.{name}"])
                state = next(
                    record
                    for record in case.transfer._units.values()
                    if record.unit.roots == (f"{component}.blocks.{index}",)
                )
                for group in state.groups:
                    raw = sum(extent.nbytes for extent, _ in state.layout if extent.dtype == group.dtype)
                    offset = block.weight.untyped_storage().data_ptr()
                    assert offset == address
                    position = case.runtime._rings[Transport.ALLGATHER].position(state.unit.unit_id)
                    assert not state.assembled_views[position][state.groups.index(group)][raw:].count_nonzero()
        assert all(
            parameter.numel() == 0
            for name in case.plan.components
            if name != "encoder"
            for parameter in getattr(case.model, name).parameters()
        )
        assert backing.data_ptr() == address and backing.numel() == size


def worker(rank, world_size, rendezvous, scenario):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=world_size, timeout=timedelta(seconds=20)
    )
    try:
        with pytest.MonkeyPatch.context() as monkeypatch:
            groups = {"dit": (AllGatherGroup("dit", tuple(range(world_size)), dist.group.WORLD),)}
            specs = {}
            if scenario in {"overlap", "mismatch"}:
                if scenario == "overlap":
                    members = ((0, 2), (1, 3))
                    pairs = [dist.new_group(ranks, timeout=timedelta(seconds=20)) for ranks in members]
                    groups["other"] = tuple(
                        AllGatherGroup("other", ranks, value if rank in ranks else None)
                        for ranks, value in zip(members, pairs)
                    )
                    specs["other"] = ShardGroupSpec("other", 2, rank % 2)
                else:
                    groups["other"] = (AllGatherGroup("other", tuple(range(world_size)), dist.group.WORLD),)
            case = make_case(
                monkeypatch,
                rank,
                world_size,
                dist.group.WORLD,
                groups=groups,
                shard_groups=specs,
                local=scenario == "overlap",
                checkpoint=Path(rendezvous.removeprefix("file://")).with_name("weights")
                if scenario == "mapped"
                else None,
            )
            try:
                if scenario == "mismatch":
                    component = "dit" if rank == 0 else "other"
                    with pytest.raises(RuntimeError, match="order mismatch"):
                        with case.runtime.execution(), case.runtime.grad_mode():
                            getattr(case.model, component).blocks[0](torch.ones(1, 3))
                    assert case.transfer.unsafe_assembly
                else:
                    check_forwards(case)
                    if scenario == "overlap":
                        check_forwards(case, component="other")
                        identities = tuple(
                            case.transfer.record(key).order.item()
                            for key, unit in case.plan.units.items()
                            if unit.component == "dit"
                        )
                        received = [None] * world_size
                        dist.all_gather_object(received, identities)
                        assert len(set(received)) == 1
                        for order in ((0, 2, 1), (0, 1, 2)):
                            with case.runtime.execution(), case.runtime.grad_mode():
                                for index in order:
                                    for name in ("dit", "encoder", "other"):
                                        if not hasattr(case.model, name):
                                            continue
                                        block = getattr(case.model, name).blocks[index]
                                        expected = case.values[f"{name}.blocks.{index}.weight"]
                                        inputs = torch.ones(1, expected.shape[1])
                                        assert torch.equal(block(inputs), nn.functional.linear(inputs, expected))
            finally:
                case.runtime.close()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "world_size,scenario", [(2, "bytes"), (2, "mapped"), (4, "bytes"), (4, "overlap"), (2, "mismatch")]
)
def test_real_gloo_shards_reconstruct_repeated_skipped_and_mispredicted_units(tmp_path, world_size, scenario):
    context = torch.multiprocessing.spawn(
        worker, args=(world_size, f"file://{tmp_path / 'rendezvous'}", scenario), nprocs=world_size, join=False
    )
    deadline = time.monotonic() + 240
    try:
        while not context.join(timeout=5):
            assert time.monotonic() < deadline, "bounded distributed runtime test timed out"
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=10)

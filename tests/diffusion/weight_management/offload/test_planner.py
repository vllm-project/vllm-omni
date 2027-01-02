# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from dataclasses import replace

import pytest
import torch
from torch import nn

from tests.diffusion.weight_management.fakes import make_startup_context
from tests.diffusion.weight_management.offload.conftest import topology
from vllm_omni.diffusion.weight_management.components import ComponentDecl, ShardGroupSpec, declare_components
from vllm_omni.diffusion.weight_management.errors import GroupConfirmationError, LifecycleError, PlanningError
from vllm_omni.diffusion.weight_management.host.layout import build_layout
from vllm_omni.diffusion.weight_management.interfaces import AllGatherGroup, ParallelCoordinate
from vllm_omni.diffusion.weight_management.loader.catalog import build_catalog
from vllm_omni.diffusion.weight_management.loader.manifest import expected_manifest
from vllm_omni.diffusion.weight_management.offload.plan import Transport, Trigger, UnitKind
from vllm_omni.diffusion.weight_management.offload.planner import UnifiedOffloader
from vllm_omni.diffusion.weight_management.policy import HostPolicy, parse_policy_choice

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class Block(nn.Module):
    def __init__(self, size=3):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(size, device="meta"))

    def forward(self, value):
        return value


class Body(nn.Module):
    def __init__(self, sizes=(3, 80, 0)):
        super().__init__()
        self.root_weight = nn.Parameter(torch.empty(2, device="meta"))
        self.blocks = nn.ModuleList(Block(size) for size in sizes)
        self.tail = Block(5)


def inputs(*decls):
    model = nn.Module()
    for decl in decls:
        setattr(model, decl.name, Body())
    declare_components(model, decls)
    return model


def policy(**settings):
    return parse_policy_choice(None, {"components": settings}, host=HostPolicy(True, 0))


def plan(model, document, *, ranks=1, rank=0, coords=None, records=()):
    ctx = replace(make_startup_context(), rank=rank, world_size=ranks)
    ctx.od_config.model_class_name = "MiniMaxH3Pipeline"
    base = topology()
    topo = replace(base, world_size=ranks, coordinates=coords or base.coordinates * ranks, records=records)
    catalog = build_catalog(model)
    return UnifiedOffloader(ctx).plan(catalog, topo, document), catalog


def test_layer_blocks_root_remainder_and_no_evictor():
    model = inputs(ComponentDecl("dit", "dit", "dit", repeated_blocks=("blocks",)))
    actual, _ = plan(model, policy(dit={"mode": "layer"}))
    assert tuple(actual.units) == ("dit/block/dit.blocks.0", "dit/block/dit.blocks.1")
    assert all(unit.trigger is Trigger.RING for unit in actual.units.values())
    assert actual.components["dit"].resident_tensors == ("dit.root_weight", "dit.blocks.2.weight", "dit.tail.weight")
    assert not actual.components["dit"].fully_resident
    assert actual.rings[Transport.RANK_LOCAL].buffer_bytes == 768
    assert actual.rings[Transport.RANK_LOCAL].successors == {
        "dit/block/dit.blocks.0": "dit/block/dit.blocks.1",
        "dit/block/dit.blocks.1": "dit/block/dit.blocks.0",
    }


def test_allgather_layout_signature_request_and_atomic_binding(monkeypatch):
    model = inputs(ComponentDecl("dit", "dit", "dit", repeated_blocks=("blocks",)))
    actual, catalog = plan(model, policy(dit={"mode": "layer", "weight_transfer": "allgather"}), ranks=3, rank=1)
    component = actual.components["dit"]
    assert (component.group_size, component.group_index, component.cold_start) == (3, 1, "thin")
    assert actual.rank == 1
    assert {n for unit in actual.host_request().units if unit.backend == "sharded" for n in unit.tensors} == frozenset(
        {"dit.blocks.0.weight", "dit.blocks.1.weight"}
    )
    expected = expected_manifest(catalog)
    from vllm_omni.diffusion.weight_management.host.manager import HostWeightManagerImpl

    manager = HostWeightManagerImpl(replace(make_startup_context(), rank=1, world_size=3))
    host = manager.layout(actual, expected)
    assert host.sharded[0].group_size == 3
    assert host.sharded[0].group_index == 1
    assert actual.host_request().transient_bytes == 320
    assert len(actual.collective_signature()["dit"]) == 32
    assert actual.rings[Transport.ALLGATHER].successors["dit/block/dit.blocks.1"] is None
    group = object()
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda value: 3)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda value: 0)
    groups = {"dit": (AllGatherGroup("dit", (0, 1, 2), group),)}
    with pytest.raises(GroupConfirmationError, match="dit"):
        actual.bind_groups(groups)
    assert not actual._bound
    with pytest.raises(GroupConfirmationError):
        host.bind_groups(groups)
    assert not host._bound
    with pytest.raises(LifecycleError):
        actual.group("dit")
    monkeypatch.setattr(torch.distributed, "get_rank", lambda value: 1)
    actual.bind_groups(groups)
    host.bind_groups(groups)
    assert host._bound and actual.group("dit") is group
    with pytest.raises(LifecycleError):
        actual.bind_groups(groups)


def test_resident_role_count_spans_components_and_service_sums():
    model = inputs(
        ComponentDecl("z", "dit", "z", repeated_blocks=("blocks",)),
        ComponentDecl("a", "dit", "a", repeated_blocks=("blocks",)),
        ComponentDecl("encoder", "text_encoder", "encoder", repeated_blocks=("blocks",)),
    )
    actual, _ = plan(
        model, policy(dit={"mode": "layer", "resident_layers": 3}, text_encoder={"mode": "layer", "resident_layers": 1})
    )
    assert actual.units["z/resident"].roots == ("z.blocks.0", "z.blocks.1")
    assert actual.units["a/resident"].roots == ("a.blocks.0",)
    assert "a/block/a.blocks.1" in actual.units
    assert actual.units["encoder/remainder/encoder.tail"].trigger is Trigger.USE
    assert actual.placement("encoder.root_weight").residency == "device"
    assert actual.device_demand.service_use_bytes == 512
    assert actual.registration_order[:2] == ("a/block/a.blocks.1", "encoder/block/encoder.blocks.1")
    assert any(
        event.event == "unit_resident" and event.fields["reason"] == "resident_layers_cover_all_blocks"
        for event in actual.describe()
    )
    with pytest.raises(TypeError):
        actual.describe()[0].fields["changed"] = True


def test_named_groups_use_registration_order_and_replace_blocks():
    model = inputs(
        ComponentDecl("dit", "dit", "dit", repeated_blocks=("blocks",), unit_groups={"named": ("tail", "blocks.*")})
    )
    actual, _ = plan(model, policy(dit={"mode": "layer", "units": "named"}))
    assert tuple(actual.units) == ("dit/group/dit.blocks.0", "dit/group/dit.blocks.1", "dit/group/dit.tail")
    assert all(unit.kind is UnitKind.GROUP for unit in actual.units.values())


def test_empty_group_path_targets_each_root_and_wildcard_only_its_children():
    model = nn.Module()
    model.first, model.second = Body(), Body()
    declare_components(
        model, (ComponentDecl("dit", "dit", ("first", "second"), unit_groups={"roots": ("",), "children": ("*",)}),)
    )
    roots, _ = plan(model, policy(dit={"mode": "layer", "units": "roots"}))
    assert [unit.roots for unit in roots.units.values()] == [("first",), ("second",)]
    assert roots.components["dit"].resident_tensors == ()
    children, _ = plan(model, policy(dit={"mode": "layer", "units": "children"}))
    assert [unit.roots for unit in children.units.values()] == [("first.tail",), ("second.tail",)]
    with pytest.raises(PlanningError, match="nested unit-group"):
        plan(model, policy(dit={"mode": "layer", "units": ["roots", "children"]}))


@pytest.mark.parametrize("role", ["text_encoder", "image_encoder", "vae"])
def test_named_group_remainder_stays_resident_without_host_ranges(role):
    model = inputs(
        ComponentDecl("encoder", role, "encoder", unit_groups={"chosen": ("blocks.0",)}),
        ComponentDecl("dit", "dit", "dit"),
    )
    actual, catalog = plan(model, policy(encoder={"mode": "layer", "units": "chosen"}))
    assert tuple(actual.units) == ("encoder/group/encoder.blocks.0",)
    unit = actual.units["encoder/group/encoder.blocks.0"]
    assert unit.kind is UnitKind.GROUP and unit.trigger is Trigger.RING
    assert unit.tensors == ("encoder.blocks.0.weight",)
    assert actual.placement("encoder.blocks.0.weight").residency == "host"
    resident = ("encoder.root_weight", "encoder.blocks.1.weight", "encoder.blocks.2.weight", "encoder.tail.weight")
    assert actual.components["encoder"].resident_tensors == resident
    assert all(actual.placement(name).residency == "device" for name in resident)
    host = build_layout(actual.host_request(), expected_manifest(catalog))
    assert tuple(tensor.name for file in host.local_files for tensor in file.tensors) == ("encoder.blocks.0.weight",)
    assert not host.sharded


@pytest.mark.parametrize(
    "groups,match",
    [
        ({"selected": ("missing.*",)}, "missing"),
        ({"selected": ("blocks.2",)}, "tensor-owning"),
        ({"selected": ("blocks",)}, "tensor-owning"),
        ({"different": ("tail",)}, "unknown unit-group"),
    ],
)
def test_invalid_named_groups(groups, match):
    model = inputs(ComponentDecl("dit", "dit", "dit", unit_groups=groups))
    with pytest.raises(PlanningError, match=match):
        plan(model, policy(dit={"mode": "layer", "units": "selected"}))


def test_nested_named_groups_rejected():
    model = inputs(ComponentDecl("dit", "dit", "dit", unit_groups={"selected": ("tail", "tail.child")}))
    model.dit.tail.child = Block()
    with pytest.raises(PlanningError, match="nested"):
        plan(model, policy(dit={"mode": "layer", "units": "selected"}))


def test_alias_ties_merge_blocks_but_reject_outside_binding():
    decl = ComponentDecl("dit", "dit", "dit", repeated_blocks=("blocks",))
    model = inputs(decl)
    model.dit.blocks[1].weight = model.dit.blocks[0].weight
    actual, _ = plan(model, policy(dit={"mode": "layer"}))
    assert tuple(actual.units) == ("dit/block/dit.blocks.0",)
    assert actual.units["dit/block/dit.blocks.0"].roots == ("dit.blocks.0", "dit.blocks.1")
    assert actual.placement("dit.blocks.0.weight") is actual.placement("dit.blocks.1.weight")
    model = inputs(decl)
    model.dit.tail.weight = model.dit.blocks[0].weight
    with pytest.raises(PlanningError, match="block/outside-block tie.*dit.blocks.0.weight"):
        plan(model, policy(dit={"mode": "layer"}))


def test_initial_layer_alias_merges_streaming_tie_into_use_group():
    model = inputs(
        ComponentDecl("dit", "dit", "dit", repeated_blocks=("blocks",)),
        ComponentDecl("encoder", "text_encoder", "encoder"),
    )
    model.dit.blocks[1].weight = model.dit.blocks[0].weight
    actual, _ = plan(model, policy(dit={"mode": "layer", "resident_layers": 1}))
    assert tuple(actual.units) == ("dit/resident",)
    assert actual.units["dit/resident"].trigger is Trigger.USE
    assert not actual.rings and actual.triggers == frozenset({"encoder"})


def test_mixed_rings_and_shard_slot_budget():
    model = inputs(
        ComponentDecl("dit", "dit", "dit", repeated_blocks=("blocks",)),
        ComponentDecl("encoder", "text_encoder", "encoder", repeated_blocks=("blocks",)),
    )
    actual, _ = plan(
        model, policy(dit={"mode": "layer", "weight_transfer": "allgather"}, text_encoder={"mode": "layer"}), ranks=3
    )
    assert set(actual.rings) == {Transport.RANK_LOCAL, Transport.ALLGATHER}
    assert actual.device_demand.ring_bytes == 1536
    assert actual.device_demand.shard_slot_bytes == 2 * 256 + 3 * 8
    assert actual.device_demand.service_use_bytes == 256


def test_declared_shard_coordinate_cohorts_and_inconsistency():
    decl = ComponentDecl("dit", "dit", "dit", repeated_blocks=("blocks",), shard_group=ShardGroupSpec("encoder", 2, 1))
    document = policy(dit={"mode": "layer", "weight_transfer": "allgather"})
    local, _ = plan(inputs(decl), document, ranks=2, rank=1)
    assert set(local.rings) == {Transport.RANK_LOCAL}
    assert not local.host_request().sharded
    assert local.components["dit"].group_size is None
    assert local.components["dit"].weight_transfer is Transport.RANK_LOCAL
    actual, _ = plan(inputs(decl), document, ranks=6, rank=3)
    assert (actual.components["dit"].group_size, actual.components["dit"].group_index) == (3, 1)
    with pytest.raises(PlanningError, match="inconsistent shard"):
        plan(inputs(decl), document, ranks=5, rank=3)
    with pytest.raises(PlanningError, match="inconsistent shard"):
        plan(inputs(decl), document, ranks=6, rank=2)


def test_tp_ep_coordinates_bound_group_candidates():
    base = topology().coordinates[0]
    coords = tuple(
        replace(base, tp=ParallelCoordinate(2, tp), ep=ParallelCoordinate(2, ep))
        for _ in range(3)
        for tp in range(2)
        for ep in range(2)
    )
    model = inputs(ComponentDecl("dit", "dit", "dit", repeated_blocks=("blocks",)))
    actual, _ = plan(
        model, policy(dit={"mode": "layer", "weight_transfer": "allgather"}), ranks=12, rank=7, coords=coords
    )
    assert (actual.components["dit"].group_size, actual.components["dit"].group_index) == (3, 1)


def test_capacity_observations_only_guard_fit_and_never_change_layout():
    from vllm_omni.diffusion.weight_management.host.record import LocalRecord

    records = (
        LocalRecord(0, 12, "host", "machine", None, (), 10_000, "test"),
        LocalRecord(1, 13, "host", "machine", None, (), 20_000, "test"),
        LocalRecord(2, 14, "other", "elsewhere", None, (), 1, "test"),
    )
    declarations = (
        ComponentDecl("dit", "dit", "dit", repeated_blocks=("blocks",)),
        ComponentDecl("vae", "vae", "vae"),
    )
    document = policy(dit={"mode": "layer", "weight_transfer": "allgather"}, vae={"mode": "module"})
    first, _ = plan(inputs(*declarations), document, ranks=3, records=records)
    second, _ = plan(
        inputs(*declarations),
        document,
        ranks=3,
        records=tuple(replace(r, pid=r.pid + 100, available_bytes=5000) for r in records),
    )
    assert first.units == second.units and first.rings == second.rings
    assert first.collective_signature() == second.collective_signature()
    with pytest.raises(PlanningError, match="vae.*local capacity|local capacity.*vae"):
        plan(inputs(*declarations), document, ranks=3, records=(replace(records[0], available_bytes=100),))
    plan(inputs(*declarations), document, ranks=3, records=(replace(records[0], available_bytes=None),))


def test_failed_later_group_does_not_publish_earlier_binding(monkeypatch):
    model = inputs(
        ComponentDecl("dit", "dit", "dit", repeated_blocks=("blocks",)),
        ComponentDecl("encoder", "text_encoder", "encoder", repeated_blocks=("blocks",)),
    )
    actual, _ = plan(
        model,
        policy(
            dit={"mode": "layer", "weight_transfer": "allgather"},
            text_encoder={"mode": "layer", "weight_transfer": "allgather"},
        ),
        ranks=2,
    )
    group = object()
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda value: 2)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda value: 0)
    with pytest.raises(GroupConfirmationError, match="encoder"):
        actual.bind_groups({"dit": (AllGatherGroup("dit", (0, 1), group),)})
    assert not actual._groups and not actual._bound


def test_pending_legacy_and_actual_encoder_cache_facts_are_validated():
    model = inputs(ComponentDecl("encoder", "text_encoder", "encoder", repeated_blocks=("blocks",)))
    document = policy(encoder={"mode": "layer", "weight_transfer": "allgather"})
    with pytest.raises(PlanningError, match="pending resident"):
        plan(model, replace(document, pending_resident_layers=1))
    ctx = make_startup_context()
    ctx.od_config.model_class_name = "MiniMaxH3Pipeline"
    ctx.od_config.parallel_config.data_parallel_size = 2
    ctx.od_config.enable_prompt_embed_cache = True
    with pytest.raises(PlanningError, match="prompt embedding cache"):
        UnifiedOffloader(ctx).plan(build_catalog(model), topology(), document)


def test_root_direct_tensor_tied_to_remainder_stays_resident():
    model = inputs(
        ComponentDecl("encoder", "text_encoder", "encoder", repeated_blocks=("blocks",)),
        ComponentDecl("dit", "dit", "dit"),
    )
    model.encoder.tail.weight = model.encoder.root_weight
    actual, _ = plan(model, policy(text_encoder={"mode": "layer"}))
    assert actual.placement("encoder.root_weight").residency == "device"
    assert actual.placement("encoder.tail.weight").residency == "device"
    assert all(unit.kind is not UnitKind.REMAINDER for unit in actual.units.values())


@pytest.mark.parametrize(
    "actual_ranks,present,size,index",
    [
        ((0, 0), True, 2, 0),
        ((1, 2), True, 2, 0),
        ((0, 1), False, 2, 0),
        ((0, 1), True, 3, 0),
        ((0, 1), True, 2, 1),
        ((1, 0), True, 2, 1),
    ],
)
def test_group_binding_rejects_membership_and_actual_coordinate_mismatch(
    monkeypatch, actual_ranks, present, size, index
):
    model = inputs(ComponentDecl("dit", "dit", "dit", repeated_blocks=("blocks",)))
    actual, _ = plan(model, policy(dit={"mode": "layer", "weight_transfer": "allgather"}), ranks=2)
    group = object() if present else None
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda value: size)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda value: index)
    with pytest.raises(GroupConfirmationError):
        actual.bind_groups({"dit": (AllGatherGroup("dit", actual_ranks, group),)})
    assert not actual._groups and not actual._bound


def test_shard_cold_path_uses_finality_and_replacement_facts():
    from tests.diffusion.weight_management.offload.conftest import registered_catalog

    decl = ComponentDecl("dit", "dit", "dit", repeated_blocks=("blocks",))
    document = policy(dit={"mode": "layer", "weight_transfer": "allgather"})
    for shapes_final, replacements in ((False, ()), (True, ("dit.blocks.0.weight",))):
        model = inputs(decl)
        catalog = build_catalog(model)
        entry = replace(catalog.entries["dit"], shapes_final=shapes_final, finalize_replaced=replacements)
        catalog = registered_catalog(model, {"dit": entry})
        ctx = make_startup_context()
        ctx.od_config.model_class_name = "MiniMaxH3Pipeline"
        actual = UnifiedOffloader(ctx).plan(
            catalog, replace(topology(), world_size=2, coordinates=topology().coordinates * 2), document
        )
        assert actual.cold_start("dit") == "full_then_trim"
        assert actual.host_request().sharded["dit"].cold_start == "full_then_trim"


def test_signatures_ignore_group_index_local_units_and_are_detached():
    decls = (
        ComponentDecl("dit", "dit", "dit", repeated_blocks=("blocks",)),
        ComponentDecl("encoder", "text_encoder", "encoder"),
    )
    document = policy(dit={"mode": "layer", "weight_transfer": "allgather"}, text_encoder={"mode": "module"})
    first, _ = plan(inputs(*decls), document, ranks=3, rank=0)
    model = inputs(*decls)
    model.encoder.tail.weight = nn.Parameter(torch.empty(1000, device="meta"))
    second, _ = plan(model, document, ranks=3, rank=2)
    assert first.collective_signature() == second.collective_signature()
    signature = first.collective_signature()
    signature.clear()
    assert len(first.collective_signature()) == 1
    model = inputs(*decls)
    model.dit.blocks[0].weight = nn.Parameter(torch.empty(4, device="meta"))
    changed, _ = plan(model, document, ranks=3)
    assert changed.collective_signature() != first.collective_signature()


@pytest.mark.parametrize("n,k", [(3, 5), (16, 16), (1, 1)])
def test_native_fp8_metadata_scratch_bound_includes_both_outputs(n, k):
    from types import SimpleNamespace

    from vllm.model_executor.kernels.linear.fp8.cutlass import CutlassFp8LinearKernel

    from tests.diffusion.weight_management.offload.conftest import registered_catalog
    from vllm_omni.diffusion.weight_management.components import TensorDecl, TransientNeed
    from vllm_omni.diffusion.weight_management.loader.quant import _per_tensor_fp8
    from vllm_omni.diffusion.weight_management.offload.plan import storage_span

    model = inputs(ComponentDecl("dit", "dit", "dit"))
    layer = nn.Module()
    layer.weight = nn.Parameter(torch.empty(n, k, dtype=torch.bfloat16, device="meta"))
    layer.quant_method = SimpleNamespace(fp8_linear=object.__new__(CutlassFp8LinearKernel), requantization_source=None)
    layer.tp_size = 1
    spec = _per_tensor_fp8(layer)
    outputs = tuple(
        TensorDecl(
            f"dit.{output.name}", (), "dit", "quant_output", output.shape, output.dtype, output.stride, True, None
        )
        for output in spec.outputs
    )
    final_bytes = sum(storage_span(t.shape, t.dtype, t.stride) for t in outputs)
    assert final_bytes == ((k + 15) // 16 * 16) * ((n + 15) // 16 * 16) + 4
    initial = build_catalog(model)
    catalog = registered_catalog(
        model,
        {"dit": replace(initial.entries["dit"], tensors=outputs)},
        write_transient=TransientNeed(11, layer.weight.nbytes),
    )
    actual = UnifiedOffloader(make_startup_context()).plan(catalog, topology(), None)
    assert catalog.write_transient.quant_layer_bytes == n * k * 2
    assert actual.device_demand.write_transient_bytes == 11 + n * k * 2 + 2 * final_bytes + 8 * 8
    assert actual.device_demand.write_transient_bytes >= 11 + n * k * 2 + n * k + final_bytes + 8 * 8


def test_layer_final_outputs_fixed_overlays_data_and_dynamic_slots():
    from tests.diffusion.weight_management.offload.conftest import registered_catalog
    from vllm_omni.diffusion.weight_management.components import OverlaySlotDecl

    model = inputs(ComponentDecl("dit", "dit", "dit", repeated_blocks=("blocks",)))
    initial = build_catalog(model)
    entry = initial.entries["dit"]
    tensor = next(tensor for tensor in entry.tensors if tensor.name == "dit.blocks.0.weight")
    quant = replace(tensor, name="dit.blocks.0.quant", kind="quant_output", dtype=torch.int8)
    overlay = replace(tensor, name="dit.blocks.0.fixed", kind="fixed_overlay")
    data = replace(tensor, name="dit.blocks.0.data", kind="data", source="sidecar")
    catalog = registered_catalog(
        model,
        {"dit": replace(entry, tensors=(*entry.tensors, quant, overlay, data))},
        wrapped_layers=("dit.blocks.0",),
        overlay_slots=(OverlaySlotDecl("slot", "dit.blocks.0", (4,), torch.float32),),
    )
    ctx = make_startup_context()
    ctx.od_config.model_class_name = "MiniMaxH3Pipeline"
    actual = UnifiedOffloader(ctx).plan(catalog, topology(), policy(dit={"mode": "layer"}))
    first = actual.units["dit/block/dit.blocks.0"]
    assert {quant.name, overlay.name, tensor.name} == set(first.tensors)
    assert actual.placement(data.name).residency == "device"
    assert actual.device_demand.overlay_bytes == 16
    assert "slot" not in first.tensors


def test_named_group_cannot_split_wrapper():
    from tests.diffusion.weight_management.offload.conftest import registered_catalog

    model = inputs(ComponentDecl("dit", "dit", "dit", unit_groups={"inside": ("tail.child",)}))
    model.dit.tail.child = Block()
    initial = build_catalog(model)
    catalog = registered_catalog(model, initial.entries, wrapped_layers=("dit.tail",))
    ctx = make_startup_context()
    ctx.od_config.model_class_name = "MiniMaxH3Pipeline"
    with pytest.raises(PlanningError, match="atomic wrapper"):
        UnifiedOffloader(ctx).plan(catalog, topology(), policy(dit={"mode": "layer", "units": "inside"}))


def test_layer_skip_is_explicit_and_resident_use_without_evictor_is_permanent():
    from vllm_omni.diffusion.weight_management.policy import ComponentSetting, Mode, Selector

    model = inputs(ComponentDecl("dit", "dit", "dit", repeated_blocks=()))
    document = policy(dit={"mode": "layer"})
    document = replace(document, selectors=(Selector("dit", "role", ComponentSetting(Mode.LAYER), "error", "skip"),))
    actual, _ = plan(model, document)
    assert not actual.units and actual.components["dit"].fully_resident
    assert any(event.event == "component_skipped" for event in actual.describe())
    model = inputs(ComponentDecl("dit", "dit", "dit", repeated_blocks=("blocks",)))
    actual, _ = plan(model, policy(dit={"mode": "layer", "resident_layers": 2}))
    assert not actual.units and actual.components["dit"].fully_resident
    assert any(event.event == "unit_resident" for event in actual.describe())


def test_plan_does_not_retain_model_graph():
    import gc
    import weakref

    model = inputs(ComponentDecl("dit", "dit", "dit", repeated_blocks=("blocks",)))
    reference = weakref.ref(model)
    actual, _ = plan(model, policy(dit={"mode": "layer"}))
    del model
    gc.collect()
    assert reference() is None
    assert len(actual.units) == 2


@pytest.mark.parametrize("on_missing", ["error", "skip"])
def test_data_only_blocks_do_not_create_empty_streaming_units(on_missing):
    from tests.diffusion.weight_management.offload.conftest import registered_catalog

    model = inputs(ComponentDecl("dit", "dit", "dit", repeated_blocks=("blocks",)))
    initial = build_catalog(model)
    entry = initial.entries["dit"]
    tensors = tuple(
        replace(tensor, kind="data", source="sidecar") if tensor.module.startswith("dit.blocks.") else tensor
        for tensor in entry.tensors
    )
    catalog = registered_catalog(model, {"dit": replace(entry, tensors=tensors)})
    document = policy(dit={"mode": "layer"})
    document = replace(document, selectors=(replace(document.selectors[0], if_no_blocks=on_missing),))
    ctx = make_startup_context()
    ctx.od_config.model_class_name = "MiniMaxH3Pipeline"
    if on_missing == "error":
        with pytest.raises(PlanningError, match="no repeated blocks.*use module mode"):
            UnifiedOffloader(ctx).plan(catalog, topology(), document)
        return
    actual = UnifiedOffloader(ctx).plan(catalog, topology(), document)
    assert not actual.units and not actual.rings
    assert actual.components["dit"].fully_resident
    assert all(actual.placement(tensor.name).residency == "device" for tensor in tensors)


@pytest.mark.parametrize("cold_start", ["thin", "full_then_trim"])
def test_sharded_cold_start_uses_actual_host_admission(cold_start):
    from vllm_omni.diffusion.weight_management.errors import HostCapacityError
    from vllm_omni.diffusion.weight_management.host.admission import admit
    from vllm_omni.diffusion.weight_management.host.election import ElectionRecord
    from vllm_omni.diffusion.weight_management.host.record import LocalRecord
    from vllm_omni.diffusion.weight_management.host.share import SharePlan

    gib = 1024**3
    model = inputs(ComponentDecl("dit", "dit", "dit", repeated_blocks=("blocks",)))
    model.dit.blocks = nn.ModuleList(Block(gib // 16) for _ in range(32))
    catalog = build_catalog(model)
    catalog.entries["dit"].shapes_final = cold_start == "thin"
    context = replace(make_startup_context(), world_size=8)
    context.od_config.model_class_name = "MiniMaxH3Pipeline"
    base = topology()
    records = tuple(
        LocalRecord(rank, 100 + rank, f"host{rank}", f"machine{rank}", None, (), 4 * gib, "fixture")
        for rank in range(8)
    )
    topo = replace(base, world_size=8, records=records, coordinates=base.coordinates * 8)
    actual = UnifiedOffloader(context).plan(
        catalog, topo, policy(dit={"mode": "layer", "weight_transfer": "allgather"})
    )
    assert actual.components["dit"].cold_start == cold_start
    demand = build_layout(actual.host_request(), expected_manifest(catalog)).demand()
    assert demand.shard_bytes == gib
    required = (
        demand.local_bytes
        + demand.shard_bytes
        + demand.cold_extra_bytes
        + demand.staging_bytes
        + demand.transient_bytes
    )
    assert required == (5 * gib // 2 if cold_start == "thin" else 39 * gib // 4)
    sharing = SharePlan(topo.deployment_id, False, (), (None,) * 8, (None,) * 8)
    elections = tuple(
        ElectionRecord(rank, "none", None, None, None, None, None, None, demand, None) for rank in range(8)
    )
    if cold_start == "thin":
        admit(topo, sharing, elections)
    else:
        with pytest.raises(HostCapacityError, match="host capacity exceeded"):
            admit(topo, sharing, elections)
    enough = replace(topo, records=tuple(replace(record, available_bytes=required) for record in records))
    admit(enough, sharing, elections)
    below = replace(topo, records=tuple(replace(record, available_bytes=required - 1) for record in records))
    with pytest.raises(HostCapacityError, match="host capacity exceeded"):
        admit(below, sharing, elections)


@pytest.mark.parametrize("kind", ["module", "remainder"])
def test_allgather_still_rejects_oversized_rank_local_content(kind):
    from vllm_omni.diffusion.weight_management.host.record import LocalRecord

    gib = 1024**3
    role = "vae" if kind == "module" else "text_encoder"
    declarations = (
        ComponentDecl("dit", "dit", "dit", repeated_blocks=("blocks",)),
        ComponentDecl("aux", role, "aux", repeated_blocks=("blocks",)),
    )
    model = inputs(*declarations)
    model.aux.tail = Block(5 * gib // 4)
    document = policy(
        dit={"mode": "layer", "weight_transfer": "allgather"},
        aux={"mode": "module"} if kind == "module" else {"mode": "layer", "weight_transfer": "allgather"},
    )
    records = tuple(
        LocalRecord(rank, 100 + rank, f"host{rank}", f"machine{rank}", None, (), 4 * gib, "fixture")
        for rank in range(8)
    )
    with pytest.raises(PlanningError, match="aux.*unsharded host component part"):
        plan(model, document, ranks=8, records=records)

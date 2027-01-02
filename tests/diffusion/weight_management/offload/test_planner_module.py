# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Pure module/rank-local placement without runtime activation."""

from dataclasses import FrozenInstanceError, replace

import pytest
import torch
from torch import nn

from tests.diffusion.weight_management.fakes import make_startup_context
from tests.diffusion.weight_management.offload.conftest import registered_catalog, topology
from vllm_omni.diffusion.weight_management.components import (
    CatalogEntry,
    ComponentDecl,
    TensorDecl,
    TransientNeed,
    declare_components,
)
from vllm_omni.diffusion.weight_management.errors import PlanningError
from vllm_omni.diffusion.weight_management.offload.plan import Transport, Trigger, UnitKind, unit_layout
from vllm_omni.diffusion.weight_management.offload.planner import UnifiedOffloader
from vllm_omni.diffusion.weight_management.policy import (
    ComponentSetting,
    HostPolicy,
    Mode,
    Selector,
    WeightTransfer,
    parse_policy_choice,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def component(name, role, *, count=3, aliases=(), kind="parameter", dtype=torch.float32):
    """Declare a tensor-bearing component using metadata alone."""
    tensor = TensorDecl(f"{name}.weight", aliases, name, kind, (count,), dtype, (1,), True, None)
    return CatalogEntry(ComponentDecl(name, role, name), (name,), (), (tensor,), (), False, True, (), None)


_PIPELINES: list[nn.Module] = []


@pytest.fixture(autouse=True)
def retain_registered_pipelines():
    yield
    _PIPELINES.clear()


def catalog(*entries, **facts):
    model = nn.Module()
    for entry in entries:
        child = nn.Module()
        child.weight = nn.Parameter(torch.empty(1, device="meta"))
        setattr(model, entry.decl.name, child)
    declare_components(model, tuple(entry.decl for entry in entries))
    _PIPELINES.append(model)
    return registered_catalog(model, {entry.decl.name: entry for entry in entries}, **facts)


@pytest.fixture
def module_policy():
    """Use the supported preset rather than another policy parser."""
    return parse_policy_choice("module", None, host=HostPolicy(False, 123))


@pytest.fixture
def offloader():
    """Create the real resource-free planner with model-class context."""
    ctx = make_startup_context()
    ctx.od_config.model_class_name = "MiniMaxH3Pipeline"
    return UnifiedOffloader(ctx)


def test_large_module_reserves_segment_tail_without_padding_host_weights(offloader, module_policy):
    size = (10 << 20) + 4
    entries = catalog(component("dit", "dit", count=size // 4), component("text", "text_encoder"))
    plan = offloader.plan(entries, topology(), module_policy)
    unit = plan.units["dit/module"]
    assert unit.nbytes == size
    assert unit.device_bytes == plan.device_demand.service_use_bytes == 12 << 20


def test_module_partition_aliases_order_and_resident_vae(offloader, module_policy):
    """Selected components own one use Unit; VAE retains permanent storage."""
    entries = catalog(
        component("text", "text_encoder", count=5, aliases=("text_tie.weight",)),
        component("dit", "dit", count=80),
        component("video", "vae", count=7),
    )
    plan = offloader.plan(entries, topology(), module_policy)
    assert tuple(plan.units) == ("text/module", "dit/module")
    unit = plan.units["text/module"]
    assert (unit.kind, unit.trigger, unit.transport, unit.order) == (
        UnitKind.MODULE,
        Trigger.USE,
        Transport.RANK_LOCAL,
        -1,
    )
    assert unit.roots == unit.hook_targets == ("text",)
    assert unit.tensors == ("text.weight",) and unit.nbytes == 20 and unit.device_bytes == 256
    assert plan.units["dit/module"].device_bytes == 512
    assert plan.placement("text.weight") is plan.placement("text_tie.weight")
    assert plan.placement("text.weight").residency == "host"
    assert plan.placement("text.weight").backend == "local"
    assert plan.placement("video.weight").residency == "device"
    assert plan.components["video"].fully_resident and not plan.components["video"].selected
    assert plan.yielders == {"text/module": frozenset({"dit"}), "dit/module": frozenset({"text"})}
    assert not plan.triggers and not plan.rings and plan.collective_signature() == {}
    assert plan.registration_order == ("dit/module", "text/module")
    assert plan.device_demand.resident_bytes == 28
    assert plan.device_demand.service_use_bytes == 512
    assert not plan.pin_cpu_memory and plan.registration_limit_bytes == 123
    request = plan.host_request()
    assert [(u.unit_id, u.component, u.backend, u.tensors) for u in request.units] == [
        ("text/module", "text", "local", ("text.weight",)),
        ("dit/module", "dit", "local", ("dit.weight",)),
    ]
    assert request.staging_bytes == 2 * 256 * 1024**2 and not request.sharded and request.shapes_final
    with pytest.raises(FrozenInstanceError):
        request.units[0].component = "changed"
    with pytest.raises(TypeError):
        plan.yielders["text/module"] = frozenset()


@pytest.mark.parametrize("roles", [("dit",), ("text_encoder", "image_encoder"), ("dit", "vae", "other")])
def test_no_local_evictor_promotes_to_permanent(offloader, module_policy, roles, caplog):
    """A preset flag alone cannot claim offload when nothing can evict it."""
    entries = catalog(*(component(f"part{i}", role) for i, role in enumerate(roles)))
    with caplog.at_level("INFO"):
        plan = offloader.plan(entries, topology(), module_policy)
    assert not plan.units and not plan.yielders and not plan.triggers and not plan.host_request().units
    assert plan.host_request().staging_bytes == 0
    assert all(placement.fully_resident for placement in plan.components.values())
    assert plan.device_demand.resident_bytes == len(roles) * 12 and plan.device_demand.service_use_bytes == 0
    assert "no_yielding_component" in caplog.text


def test_selected_vae_role_table_and_use_peak(offloader, module_policy):
    """Typed role selection uses the published local yielding relationships."""
    policy = replace(
        module_policy,
        selectors=(*module_policy.selectors, Selector("vae", "role", ComponentSetting(Mode.MODULE), "ignore", "error")),
    )
    entries = catalog(
        component("dit", "dit"),
        component("text", "text_encoder"),
        component("image", "image_encoder"),
        component("video", "vae"),
        component("audio", "vae"),
    )
    plan = offloader.plan(entries, topology(), policy)
    assert plan.yielders["video/module"] == frozenset({"dit", "text", "image", "audio"})
    assert plan.yielders["dit/module"] == frozenset({"text", "image", "video", "audio"})
    assert plan.device_demand.service_use_bytes == 768


def test_dtype_layout_data_residency_and_transients(offloader, module_policy):
    """Source-backed data remains resident while persistent and overlay tensors follow their owner."""
    base = component("dit", "dit")
    weight = replace(base.tensors[0], dtype=torch.float16, shape=(2, 3), stride=(8, 2))
    buffer = replace(weight, name="dit.buffer", kind="buffer", shape=(), stride=(), dtype=torch.float32)
    overlay = replace(weight, name="dit.overlay", kind="fixed_overlay", shape=(2,), stride=(1,))
    data = replace(weight, name="dit.data", kind="data", shape=(7,), stride=(1,), source="sidecar")
    entries = catalog(
        replace(base, tensors=(data, weight, buffer, overlay), shapes_final=False),
        component("text", "text_encoder"),
        write_transient=TransientNeed(11, 17),
    )
    plan = offloader.plan(entries, topology(), module_policy)
    unit = plan.units["dit/module"]
    assert unit.tensors == ("dit.overlay", "dit.weight", "dit.buffer")
    assert unit.nbytes == 34 and unit.device_bytes == 512
    assert plan.components["dit"].resident_tensors == ("dit.data",)
    assert plan.placement("dit.data").residency == "device" and plan.device_demand.resident_bytes == 14
    assert plan.device_demand.write_transient_bytes == 28
    assert plan.host_request().transient_bytes == 26 + 11 and not plan.host_request().shapes_final


def test_planning_is_pure_and_preserves_declaration_order(offloader, module_policy, monkeypatch):
    entries = catalog(component("z_text", "text_encoder"), component("a_dit", "dit"))

    def forbidden(*args, **kwargs):
        pytest.fail("planning acquired runtime resources")

    from vllm_omni.diffusion.weight_management.offload import transaction

    monkeypatch.setattr(torch, "empty", forbidden)
    monkeypatch.setattr(torch, "zeros", forbidden)
    monkeypatch.setattr(transaction.current_omni_platform, "get_free_memory", forbidden)
    plan = offloader.plan(entries, topology(), module_policy)
    assert tuple(plan.units) == ("z_text/module", "a_dit/module")
    assert dict(entries.discovered_blocks) == {"z_text": (), "a_dit": ()}
    assert not offloader.ctx.memory_pools.events


def test_unmatched_keys_are_deferred_and_invalid_settings_fail(offloader, module_policy):
    """Keep local misses for point 1 and reject unavailable typed transports."""
    policy = replace(
        module_policy, selectors=(*module_policy.selectors, Selector("absent", "name", None, "error", "error"))
    )
    plan = offloader.plan(catalog(component("dit", "dit")), topology(), policy)
    assert plan.unmatched_policy_keys() == frozenset({"absent"})
    invalid = replace(
        policy,
        selectors=(
            Selector("dit", "role", ComponentSetting(Mode.MODULE, WeightTransfer.ALLGATHER), "ignore", "error"),
        ),
    )
    with pytest.raises(PlanningError, match="module settings require rank-local"):
        offloader.plan(catalog(component("dit", "dit")), topology(), invalid)


def test_cross_component_aliases_rejected_when_offloaded(offloader, module_policy):
    """Even weak metadata aliases cannot acquire two independently movable owners."""
    entries = catalog(component("dit", "dit", aliases=("text.shared_weight",)), component("text", "text_encoder"))
    entries.require_complete()
    with pytest.raises(PlanningError, match="dit.*text|text.*dit"):
        offloader.plan(entries, topology(), module_policy)
    resident = offloader.plan(catalog(*entries.entries.values()), topology(), None)
    assert not resident.units
    assert resident.placement("dit.weight") is resident.placement("text.shared_weight")


def test_shared_resident_data_does_not_merge_movable_units(offloader, module_policy):
    """Resident source data can be shared even when unrelated weights move."""
    dit = component("dit", "dit")
    text = component("text", "text_encoder")
    data = replace(dit.tensors[0], name="dit.data", aliases=("text.data",), kind="data", source="sidecar")
    entries = catalog(replace(dit, tensors=(*dit.tensors, data)), text)
    plan = offloader.plan(entries, topology(), module_policy)
    assert tuple(plan.units) == ("dit/module", "text/module")
    assert plan.placement("dit.data") is plan.placement("text.data")
    assert plan.placement("dit.data").residency == "device"


@pytest.mark.parametrize("preset", ["layerwise", "distributed-layerwise"])
def test_layer_policy_without_blocks_never_becomes_module(offloader, preset):
    entries = catalog(component("dit", "dit"), component("encoder", "text_encoder"))
    policy = parse_policy_choice(preset, None, host=HostPolicy(True, 0))
    with pytest.raises(PlanningError, match="no repeated blocks"):
        offloader.plan(entries, topology(), policy)


def test_module_weight_stays_vector_aligned_after_small_bias():
    base = component("vae", "vae").tensors[0]
    bias = replace(base, name="vae.bias", dtype=torch.bfloat16, shape=(12,), stride=(1,))
    weight = replace(bias, name="vae.weight", shape=(16, 8, 1, 1, 1), stride=(8, 1, 1, 1, 1))
    ((_, start), (_, offset)), size = unit_layout([weight, bias], kind=UnitKind.MODULE)
    assert start == 0
    assert offset >= bias.nbytes and offset % 16 == 0
    assert offset + weight.nbytes <= size

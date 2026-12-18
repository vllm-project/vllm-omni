# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tests.diffusion.weight_management.fakes import make_startup_context
from tests.diffusion.weight_management.offload.conftest import registered_catalog, topology
from vllm_omni.diffusion.weight_management.components import (
    ComponentDecl,
    declare_components,
    repeated_block_paths,
)
from vllm_omni.diffusion.weight_management.errors import ConstructionError, LifecycleError, PlanningError
from vllm_omni.diffusion.weight_management.loader.catalog import build_catalog
from vllm_omni.diffusion.weight_management.offload.discovery import _expand_containers, discover_blocks
from vllm_omni.diffusion.weight_management.offload.planner import UnifiedOffloader
from vllm_omni.diffusion.weight_management.policy import HostPolicy, parse_policy_choice

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class Block(nn.Module):
    def __init__(self, size=4):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(size, device="meta"))

    def forward(self, value):
        return value


class InheritedBlock(Block):
    pass


class NoForward(nn.Module):
    def __init__(self, size=4):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(size, device="meta"))


class ListSubclass(nn.ModuleList):
    pass


class CustomContainer(nn.Module):
    def __iter__(self):
        raise AssertionError("do not iterate custom containers")


def pair(size=4, cls=Block, container=nn.ModuleList):
    elements = [cls(size), cls(size)]
    return container(*elements) if issubclass(container, nn.Sequential) else container(elements)


def assemble(body, *, repeated=None, extra=()):
    model = nn.Module()
    model.body = body
    declare_components(model, (ComponentDecl("body", "dit", "body", repeated_blocks=repeated), *extra))
    return model, build_catalog(model)


def forbidden_legacy():
    pytest.fail("unified query evaluated legacy expression")


def test_global_threshold_registration_order_and_custom_containers():
    body = CustomContainer()
    body.small = pair(3)
    body.quarter = pair(4)
    body.large = pair(16, InheritedBlock, ListSubclass)
    body.nested = CustomContainer()
    body.nested.blocks = pair(5)
    body.sequential = pair(40, container=nn.Sequential)
    model, catalog = assemble(body)
    assert discover_blocks(catalog) == {"body": ("quarter", "large", "nested.blocks")}
    assert tuple(path for path, _ in _expand_containers(catalog, "body", ("quarter", "large"))) == (
        "body.quarter",
        "body.large",
    )
    assert model.body is body


@pytest.mark.parametrize(
    "elements,expected",
    [
        ([Block(0), Block(0)], ()),
        ([Block(4)], ()),
        ([Block(4), InheritedBlock(4)], ()),
        ([Block(4), Block(4), NoForward(0)], ("",)),
        ([NoForward(4), NoForward(4)], ()),
        ([Block(4), Block(4)], ("",)),
    ],
)
def test_positive_elements_class_and_forward(elements, expected):
    model, catalog = assemble(nn.ModuleList(elements))
    assert discover_blocks(catalog)["body"] == expected
    assert tuple(path for path, _ in _expand_containers(catalog, "body", expected)) == (("body",) if expected else ())
    assert model.body is not None


def test_qualified_outer_lists_suppress_nested_lists_only_after_global_threshold():
    body = CustomContainer()
    outer = pair(0)
    for block in outer:
        block.inner = pair(4)
    body.outer = outer
    body.later = pair(80)
    model, catalog = assemble(body)
    assert discover_blocks(catalog)["body"] == ("later",)
    body.later = pair(16)
    catalog = build_catalog(model)
    assert discover_blocks(catalog)["body"] == ("outer", "later")


def test_tied_bindings_outside_candidate_and_module_alias_positions():
    body = CustomContainer()
    body.outside = Block(20)
    body.blocks = pair(0)
    body.blocks[0].weight = body.outside.weight
    body.blocks[1].weight = body.outside.weight
    body.alias = body.blocks
    body.duplicate = nn.ModuleList([body.outside, body.outside])
    model, catalog = assemble(body)
    assert discover_blocks(catalog)["body"] == ("blocks", "duplicate")
    expanded = _expand_containers(catalog, "body", ("blocks", "duplicate"))
    assert tuple(path for path, _ in expanded) == ("body.blocks", "body.duplicate")
    assert len(catalog.entries["body"].tensors) == 1
    assert model.body.blocks[0].weight is model.body.outside.weight


def test_multiple_roots_and_carved_aliases_preserve_owned_order():
    model = nn.Module()
    first = CustomContainer()
    first.local = pair(4)
    first.inner = CustomContainer()
    first.inner.blocks = pair(100)
    first.foreign_alias = first.inner
    second = CustomContainer()
    second.blocks = pair(8)
    model.wrapper = SimpleNamespace(first=first, second=second)
    declare_components(
        model,
        (
            ComponentDecl("outer", "dit", ("wrapper.first", "wrapper.second")),
            ComponentDecl("inner", "text_encoder", "wrapper.first.inner"),
        ),
    )
    catalog = build_catalog(model)
    assert discover_blocks(catalog) == {"outer": ("local", "blocks"), "inner": ("blocks",)}
    assert tuple(path for path, _ in _expand_containers(catalog, "outer", ("local", "blocks"))) == (
        "wrapper.first.local",
        "wrapper.second.blocks",
    )


def test_final_quant_overlay_data_and_strided_extents_count_once(monkeypatch):
    body = CustomContainer()
    body.final = pair(1)
    body.other = pair(20)
    model, initial = assemble(body)
    entry = initial.entries["body"]
    first, second = entry.tensors[:2]
    final = (
        replace(first, shape=(2, 3), stride=(8, 2), kind="quant_output", aliases=("body.final.0.tie",)),
        replace(first, name="body.final.0.overlay", kind="fixed_overlay", shape=(4,), stride=(1,), aliases=()),
        replace(first, name="body.final.0.data", kind="data", shape=(3,), stride=(1,), aliases=(), source="sidecar"),
        second,
        *entry.tensors[2:],
    )
    catalog = registered_catalog(model, {"body": replace(entry, tensors=final)})

    def no_payload(*args, **kwargs):
        pytest.fail("discovery read live tensor extent or allocated")

    monkeypatch.setattr(torch.Tensor, "numel", no_payload)
    monkeypatch.setattr(torch.Tensor, "untyped_storage", no_payload)
    monkeypatch.setattr(torch, "empty", no_payload)
    assert discover_blocks(catalog)["body"] == ("final", "other")
    assert all(tensor.device.type == "meta" for tensor in model.parameters())


@pytest.mark.parametrize("repeated", [(), ("second", "first")])
def test_explicit_override_order_and_empty_do_not_write(repeated, unified, mocker):
    body = CustomContainer()
    body.first = pair(4, container=nn.Sequential)
    body.second = nn.ModuleList([NoForward(2)])
    model, catalog = assemble(body, repeated=repeated)
    write = mocker.spy(catalog, "set_discovered_blocks")
    assert repeated_block_paths(model, "body", legacy=forbidden_legacy) == repeated
    assert discover_blocks(catalog) == {"body": repeated}
    assert tuple(path for path, _ in _expand_containers(catalog, "body", repeated)) == tuple(
        f"body.{path}" for path in repeated
    )
    assert not catalog.discovered_blocks
    write.assert_not_called()


@pytest.mark.parametrize(
    "mutation,match",
    [
        (lambda body: delattr(body, "blocks"), "missing"),
        (lambda body: setattr(body, "blocks", Block()), "ModuleList"),
        (lambda body: body.blocks.append(NoForward()), "equal element classes"),
    ],
)
def test_override_revalidates_mutated_model(mutation, match):
    body = CustomContainer()
    body.blocks = pair()
    model, catalog = assemble(body, repeated=("blocks",))
    mutation(body)
    with pytest.raises(PlanningError, match=match):
        discover_blocks(catalog)
    assert model.body is body and not catalog.discovered_blocks


def test_explicit_foreign_container_is_rejected_at_planning():
    body = CustomContainer()
    body.blocks = pair()
    body.local = Block()
    model, catalog = assemble(body, repeated=("blocks",), extra=(ComponentDecl("inner", "vae", "body.blocks"),))
    with pytest.raises(PlanningError, match="foreign or carved"):
        discover_blocks(catalog)
    assert model.body is body


@pytest.mark.parametrize("repeated", [("blocks", "blocks.0"), ("absent",), ("weight",)])
def test_construction_validation_remains_strict(repeated):
    body = CustomContainer()
    body.weight = Block()
    body.blocks = pair()
    with pytest.raises(ConstructionError):
        assemble(body, repeated=repeated)


def test_auto_results_are_written_once_and_queries_are_read_only(unified, mocker):
    body = CustomContainer()
    body.blocks = pair()
    model, catalog = assemble(body)
    with pytest.raises(LifecycleError, match="not been planned"):
        repeated_block_paths(model, "body", legacy=forbidden_legacy)
    write = mocker.spy(catalog, "set_discovered_blocks")
    assert discover_blocks(catalog) == {"body": ("blocks",)}
    write.assert_called_once_with("body", ("blocks",))
    del body.blocks
    for _ in range(3):
        assert repeated_block_paths(model, "body", legacy=forbidden_legacy) == ("blocks",)
    assert write.call_count == 1
    with pytest.raises(LifecycleError, match="already recorded"):
        discover_blocks(catalog)
    with pytest.raises(LifecycleError, match="unknown component"):
        repeated_block_paths(model, "missing", legacy=forbidden_legacy)


def test_empty_automatic_results_are_also_single_assignment():
    model, catalog = assemble(Block())
    assert discover_blocks(catalog) == {"body": ()}
    with pytest.raises(LifecycleError, match="already recorded"):
        discover_blocks(catalog)
    assert model.body is not None


@pytest.mark.parametrize("repeated", [None, ("",)])
def test_hsdp_skips_walk_and_write_even_without_live_pipeline(unified, mocker, repeated):
    model, initial = assemble(pair(), repeated=repeated)
    catalog = registered_catalog(model, {"body": replace(initial.entries["body"], hsdp_managed=True)})
    write = mocker.spy(catalog, "set_discovered_blocks")
    assert repeated_block_paths(model, "body", legacy=forbidden_legacy) == (repeated or ())
    del model
    assert discover_blocks(catalog) == {"body": ()}
    write.assert_not_called()


def test_unbound_non_hsdp_catalog_fails_lifecycle():
    model, catalog = assemble(pair())
    del model
    with pytest.raises(LifecycleError, match="no live pipeline"):
        discover_blocks(catalog)


def test_legacy_query_calls_closure_once_without_catalog(mocker):
    callback = mocker.Mock(return_value=["legacy.blocks"])
    assert repeated_block_paths(nn.Module(), "unknown", legacy=callback) == ("legacy.blocks",)
    callback.assert_called_once_with()


@pytest.mark.parametrize("policy_name", ["none", "module"])
def test_planner_records_selected_and_unselected_without_layer_units(policy_name, mocker):
    model = nn.Module()
    model.dit = CustomContainer()
    model.dit.blocks = pair()
    model.vae = CustomContainer()
    model.vae.layers = pair()
    declare_components(model, (ComponentDecl("dit", "dit", "dit"), ComponentDecl("vae", "vae", "vae")))
    catalog = build_catalog(model)
    write = mocker.spy(catalog, "set_discovered_blocks")
    policy = parse_policy_choice(policy_name, None, host=HostPolicy(False, 0))
    context = make_startup_context()
    context.od_config.model_class_name = "MiniMaxH3Pipeline"
    plan = UnifiedOffloader(context).plan(catalog, topology(), policy)
    assert plan.components["dit"].discovered_blocks == ("blocks",)
    assert plan.components["vae"].discovered_blocks == ("layers",)
    assert write.call_args_list == [mocker.call("dit", ("blocks",)), mocker.call("vae", ("layers",))]
    assert not plan.rings and not plan.units and not plan.triggers


@pytest.mark.parametrize("kind", ["parameter", "buffer", "data", "quant_output", "fixed_overlay"])
def test_each_final_tensor_kind_uses_final_dtype_not_live_preweights(kind):
    body = CustomContainer()
    body.final = pair(1000)
    body.large = pair(16)
    model, initial = assemble(body)
    entry = initial.entries["body"]
    tensors = tuple(
        replace(
            tensor,
            kind=kind,
            shape=(8,),
            stride=(1,),
            dtype=torch.float16,
            source="sidecar" if kind == "data" else None,
        )
        if tensor.module.startswith("body.final.")
        else tensor
        for tensor in entry.tensors
    )
    catalog = registered_catalog(model, {"body": replace(entry, tensors=tensors)})
    assert discover_blocks(catalog)["body"] == ("final", "large")


def test_aliases_inside_one_element_do_not_inflate_global_threshold():
    body = CustomContainer()
    body.quarter = pair(4)
    body.large = pair(16)
    for block in body.large:
        block.tie = Block(0)
        block.tie.weight = block.weight
    model, catalog = assemble(body)
    assert discover_blocks(catalog)["body"] == ("quarter", "large")
    assert len(catalog.entries["body"].tensors) == 4
    assert model.body is body


class SequentialSubclass(nn.Sequential):
    pass


@pytest.mark.parametrize("container", [ListSubclass, SequentialSubclass])
def test_explicit_root_container_accepts_singleton_without_forward(container):
    elements = [NoForward()]
    root = container(*elements) if issubclass(container, nn.Sequential) else container(elements)
    model, catalog = assemble(root, repeated=("",))
    assert discover_blocks(catalog) == {"body": ("",)}
    assert _expand_containers(catalog, "body", ("",)) == (("body", model.body),)
    assert not catalog.discovered_blocks


def test_explicit_empty_container_is_valid_when_component_has_other_weights():
    body = CustomContainer()
    body.weight = Block()
    body.empty = nn.ModuleList()
    model, catalog = assemble(body, repeated=("empty",))
    assert discover_blocks(catalog) == {"body": ("empty",)}
    assert _expand_containers(catalog, "body", ("empty",)) == (("body.empty", model.body.empty),)


@pytest.mark.parametrize("explicit", [False, True])
def test_canonical_expansion_distinguishes_same_relative_path_across_roots(explicit):
    model = nn.Module()
    model.first = CustomContainer()
    model.first.blocks = pair(16)
    model.second = CustomContainer()
    model.second.blocks = pair(1)
    model.second.wide = pair(64)
    declare_components(
        model, (ComponentDecl("body", "dit", ("first", "second"), repeated_blocks=("blocks",) if explicit else None),)
    )
    catalog = build_catalog(model)
    expected = ("blocks",) if explicit else ("blocks", "wide")
    assert discover_blocks(catalog) == {"body": expected}
    expanded = _expand_containers(catalog, "body", ("blocks",))
    assert tuple(path for path, _ in expanded) == (("first.blocks", "second.blocks") if explicit else ("first.blocks",))

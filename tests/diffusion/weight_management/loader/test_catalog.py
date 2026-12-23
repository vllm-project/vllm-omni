# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from __future__ import annotations

import gc
import weakref
from collections.abc import Callable, MutableMapping
from dataclasses import fields, replace
from operator import setitem
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.weight_management.components import (
    AdapterLocation,
    CatalogEntry,
    ComponentDecl,
    FixedAdapter,
    OverlaySlotDecl,
    ShardGroupSpec,
    TensorDecl,
    catalog,
    declare_components,
    invalidate_catalog,
    pipeline_of,
)
from vllm_omni.diffusion.weight_management.errors import ConstructionError, LifecycleError, PlanningError
from vllm_omni.diffusion.weight_management.loader.catalog import build_catalog
from vllm_omni.diffusion.weight_management.loader.manifest import expected_manifest

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


def linear():
    return nn.Linear(2, 2, device="meta")


def pipeline(**modules):
    result = nn.Module()
    for name, module in modules.items():
        setattr(result, name, module)
    return result


def test_explicit_declarations_replace_inference_and_are_one_shot():
    model = pipeline(transformer=linear(), vae=linear())
    model._dit_modules = ["transformer"]
    model._encoder_modules = []
    model._vae_modules = ["vae"]
    model._resident_modules = []
    declare_components(model, [ComponentDecl("z", "other", ("vae", "transformer"))])
    with pytest.raises(ConstructionError, match="once"):
        declare_components(model, [])
    result = build_catalog(model)
    assert result.declaration_order == ("z",)
    assert result.entries["z"].roots == ("vae", "transformer")
    result.require_complete()


def test_explicit_empty_replaces_fallback_and_reports_unowned_paths():
    model = pipeline(transformer=linear())
    declare_components(model, [])
    result = build_catalog(model)
    assert not result.entries
    with pytest.raises(PlanningError) as error:
        result.require_complete()
    assert "transformer.weight" in str(error.value)
    assert "transformer.bias" in str(error.value)


@pytest.mark.parametrize("supported", [False, True])
def test_inference_order_roles_and_tensorless_rank(supported):
    names = ("transformer", "text_encoder", "image_encoder", "vision_encoder", "vae", "resident")
    model = pipeline(**{name: linear() for name in names})
    if supported:
        model._dit_modules = ["transformer", "empty", "missing"]
        model._encoder_modules = ["text_encoder", "image_encoder", "vision_encoder"]
        model._vae_modules = ["vae"]
        model._resident_modules = ["resident"]
    else:
        del model.resident
    model.empty = nn.Identity()
    result = build_catalog(model)
    expected = dict(
        transformer="dit",
        text_encoder="text_encoder",
        image_encoder="image_encoder",
        vision_encoder="image_encoder",
        vae="vae",
    )
    if supported:
        expected["resident"] = "other"
    assert {name: result.entries[name].decl.role for name in result.declaration_order} == expected
    assert tuple(result.entries) == tuple(sorted(expected))
    result.require_complete()


@pytest.mark.parametrize(
    "name,role",
    [
        ("vision_model", "image_encoder"),
        ("gen_image_condition_refiner", "image_encoder"),
        ("conditioning", "image_encoder"),
        ("vae", "vae"),
        ("audio_encoder", "text_encoder"),
    ],
)
def test_encoder_inference_uses_last_path_segment(name, role):
    model = pipeline(box=pipeline(**{name: linear()}))
    model._dit_modules = []
    model._encoder_modules = [f"box.{name}"]
    model._vae_modules = []
    model._resident_modules = []
    result = build_catalog(model)
    assert result.entries[f"box.{name}"].decl.role == role
    result.require_complete()


def test_nested_carving_multiple_roots_and_ordinary_object_traversal():
    transformer = pipeline(proj=linear(), language_model=linear())
    model = pipeline(transformer=transformer, decoder=linear())
    model.policy = SimpleNamespace(model=linear())
    declare_components(
        model,
        [
            ComponentDecl("dit", "dit", "transformer"),
            ComponentDecl("text", "text_encoder", "transformer.language_model"),
            ComponentDecl("vae", "vae", ("decoder", "policy.model")),
        ],
    )
    result = build_catalog(model)
    result.require_complete()
    assert result.entries["dit"].carved == ("transformer.language_model",)
    assert result.owner("transformer.language_model.weight") == "text"
    assert result.module_owner("transformer.language_model") == "text"
    assert result.owner("policy.model.bias") == "vae"
    assert result.entries["vae"].roots == ("decoder", "policy.model")


def test_identity_aliases_have_one_canonical_tensor_and_module():
    layer = linear()
    model = pipeline(transformer=pipeline(first=layer, alias=layer, head=linear()))
    model.transformer.head.weight = layer.weight
    declare_components(model, [ComponentDecl("dit", "dit", ("transformer", "transformer.alias"))])
    result = build_catalog(model)
    result.require_complete()
    entry = result.entries["dit"]
    assert entry.roots == ("transformer", "transformer.first")
    tensors = {item.name: item for item in entry.tensors}
    assert len(tensors) == 3
    assert tensors["transformer.first.weight"].aliases == ("transformer.alias.weight", "transformer.head.weight")
    assert result.owner("transformer.alias.weight") == "dit"
    assert result.module_owner("transformer.alias") == "dit"


def test_ownership_reports_all_missing_and_multiple_alias_paths_at_planning():
    shared = nn.Parameter(torch.empty(2, device="meta"))
    left, right = pipeline(), pipeline()
    left.register_parameter("weight", shared)
    right.register_parameter("weight", shared)
    model = pipeline(left=left, right=right, missing=linear())
    declare_components(model, [ComponentDecl("a", "dit", "left"), ComponentDecl("b", "vae", "right")])
    result = build_catalog(model)
    assert result.ownership_violations
    with pytest.raises(PlanningError) as error:
        result.require_complete()
    for path in ("left.weight", "right.weight", "missing.weight", "missing.bias"):
        assert path in str(error.value)


def test_multiple_enclosing_components_are_invalid_even_after_carving():
    model = pipeline(transformer=pipeline(child=linear(), own=linear()))
    declare_components(
        model,
        [
            ComponentDecl("a", "dit", "transformer"),
            ComponentDecl("b", "dit", "transformer"),
            ComponentDecl("c", "text_encoder", "transformer.child"),
        ],
    )
    result = build_catalog(model)
    with pytest.raises(PlanningError, match="transformer.child"):
        result.require_complete()


def test_persistent_and_source_backed_data_buffers_only():
    root = linear()
    root.register_buffer("persistent", torch.empty(3, device="meta"))
    root.register_buffer("data", torch.empty(4, device="meta"), persistent=False)
    root.register_buffer("rope", torch.empty(5, device="meta"), persistent=False)
    model = pipeline(transformer=root)
    result = build_catalog(model, sources={"transformer.data": "buffer:data"})
    tensors = {item.name: item for item in result.entries["transformer"].tensors}
    assert tensors["transformer.persistent"].kind == "buffer"
    assert tensors["transformer.data"].kind == "data"
    assert tensors["transformer.data"].source == "buffer:data"
    assert tensors["transformer.data"].required
    assert "transformer.rope" not in tensors
    result.require_complete()


def test_quantized_fp32_dtype_error_is_deferred_with_every_path():
    model = pipeline(transformer=linear())
    violations = (
        "transformer.weight: fp32 preservation conflicts with quantization",
        "transformer.bias: runtime fp32 conflicts with quantization",
    )
    result = build_catalog(model, dtype_violations=violations)
    assert result.dtype_violations == violations
    with pytest.raises(PlanningError) as error:
        result.require_complete()
    assert "transformer.weight" in str(error.value)
    assert "transformer.bias" in str(error.value)


def test_absent_declared_roots():
    model = pipeline(empty=nn.Identity())
    model.none = None
    declare_components(model, [ComponentDecl("none", "vae", "none"), ComponentDecl("empty", "text_encoder", "empty")])
    assert not build_catalog(model).entries


def test_repeated_blocks_accepts_equal_classes_and_nonnested_paths():
    model = pipeline(transformer=pipeline(a=nn.ModuleList([linear(), linear()]), b=nn.Sequential(linear())))
    declare_components(model, [ComponentDecl("dit", "dit", "transformer", repeated_blocks=("a", "b"))])
    build_catalog(model).require_complete()


@pytest.mark.parametrize(
    "change,match",
    [
        ({"role": "unknown"}, "role"),
        ({"path": ["transformer"]}, "path"),
        ({"repeated_blocks": ("a", "a")}, "unique"),
        ({"unit_groups": {"good": ["a.*"]}}, "pattern"),
        ({"shard_group": ShardGroupSpec("g", 2, -1)}, "shard_group"),
        ({"shard_group": ShardGroupSpec("g", True, 0)}, "shard_group"),
        ({"repeated_blocks": ["a"]}, "repeated_blocks"),
        ({"repeated_blocks": ("missing",)}, "missing"),
        ({"repeated_blocks": ("own",)}, "ModuleList"),
        ({"repeated_blocks": ("a", "a.0")}, "nested"),
        ({"unit_groups": {"bad-name": ("a.*",)}}, "identifier"),
        ({"unit_groups": {"good": ("a.**",)}}, "pattern"),
        ({"unit_groups": {"good": ("a.x*",)}}, "pattern"),
        ({"unit_groups": {"good": ("a..x",)}}, "pattern"),
        ({"shard_group": ShardGroupSpec("g", 0, 0)}, "shard_group"),
        ({"shard_group": ShardGroupSpec("g", 2, 2)}, "shard_group"),
    ],
)
def test_closed_typed_field_negative_cases(change, match):
    model = pipeline(transformer=pipeline(a=nn.ModuleList([linear()]), own=linear()))
    declare_components(model, [replace(ComponentDecl("dit", "dit", "transformer"), **change)])
    with pytest.raises(ConstructionError, match=match):
        build_catalog(model)


def test_repeated_blocks_rejects_unequal_element_classes():
    model = pipeline(transformer=nn.ModuleList([linear(), nn.ReLU()]))
    declare_components(model, [ComponentDecl("dit", "dit", "transformer", repeated_blocks=("",))])
    with pytest.raises(ConstructionError, match="equal element classes"):
        build_catalog(model)


def test_shard_group_coordinates_must_agree_within_rank():
    model = pipeline(a=linear(), b=linear())
    declare_components(
        model,
        [
            ComponentDecl("a", "dit", "a", shard_group=ShardGroupSpec("g", 2, 0)),
            ComponentDecl("b", "vae", "b", shard_group=ShardGroupSpec("g", 2, 1)),
        ],
    )
    with pytest.raises(ConstructionError, match="shard_group"):
        build_catalog(model)


def test_valid_unit_patterns_are_syntax_only_at_construction():
    model = pipeline(transformer=linear())
    declare_components(
        model, [ComponentDecl("dit", "dit", "transformer", unit_groups={"tail": ("missing.*", "encoder-main.*")})]
    )
    build_catalog(model).require_complete()


def adapter(name="a", target="proj", format="diffusers", apply="fuse"):
    return FixedAdapter(name, AdapterLocation("local", None, None, format), (target,), apply)


@pytest.mark.parametrize(
    "adapters,match",
    [
        ((adapter(), adapter()), "unique"),
        ((adapter(target="missing"),), "target"),
        ((adapter(target="unsupported"),), "supported"),
        ((adapter(format="unregistered"),), "format"),
        ((adapter(apply="unknown"),), "apply"),
    ],
)
def test_fixed_adapter_validation(adapters, match):
    model = pipeline(transformer=pipeline(proj=linear(), unsupported=nn.ReLU()))
    declare_components(model, [ComponentDecl("dit", "dit", "transformer", fixed_adapters=adapters)])
    with pytest.raises(ConstructionError, match=match):
        build_catalog(model)


def test_fixed_adapter_wildcards_and_registered_format():
    model = pipeline(transformer=pipeline(blocks=nn.ModuleList([linear(), linear()])))
    declare_components(
        model, [ComponentDecl("dit", "dit", "transformer", fixed_adapters=(adapter(target="blocks.*"),))]
    )
    build_catalog(model).require_complete()


def test_weak_catalog_table_has_no_pipeline_state_and_rejects_unknown(monkeypatch):
    monkeypatch.setattr("vllm_omni.diffusion.weight_management.components.using_unified_weights", lambda: True)
    model = pipeline(transformer=linear())
    before = set(vars(model))
    result = build_catalog(model)
    assert catalog(model) is result
    assert pipeline_of(result) is model
    assert set(vars(model)) == before
    ref = weakref.ref(model)
    del model
    gc.collect()
    assert ref() is None
    with pytest.raises(LifecycleError):
        pipeline_of(result)
    with pytest.raises(LifecycleError):
        catalog(nn.Module())


def test_catalog_writes_are_one_shot_and_overlay_shape_dtype_checked():
    model = pipeline(transformer=linear())
    slot = OverlaySlotDecl("transformer.lora_a.0", "transformer", (2, 2), torch.float16)
    result = build_catalog(model, overlay_slots=(slot,))
    model.transformer.bind_lora_slot = Mock()
    result.wrapped_layers = ("transformer",)
    result.set_discovered_blocks("transformer", ("transformer",))
    with pytest.raises(LifecycleError):
        result.set_discovered_blocks("transformer", ())
    with pytest.raises(LifecycleError):
        result.bind_overlay_slot(slot.name, torch.empty(2, 2))
    with pytest.raises(LifecycleError):
        result.bind_overlay_slot(slot.name, torch.empty(1, 2, dtype=torch.float16))
    tensor = torch.empty(2, 2, dtype=torch.float16)
    result.bind_overlay_slot(slot.name, tensor)
    assert result.bound_overlay_slots[slot.name] is tensor
    with pytest.raises(LifecycleError):
        result.bind_overlay_slot(slot.name, tensor)
    model.transformer.bind_lora_slot.assert_called_once_with("lora_a", 0, tensor)
    result.set_fully_resident("transformer", False)
    assert result.entries["transformer"].fully_resident is False
    with pytest.raises(LifecycleError):
        result.set_fully_resident("transformer", True)
    with pytest.raises(TypeError):
        setitem(cast(MutableMapping[str, CatalogEntry], result.entries), "new", result.entries["transformer"])


def test_component_decl_has_only_rfc_fields():
    assert tuple(item.name for item in fields(ComponentDecl)) == (
        "name",
        "role",
        "path",
        "repeated_blocks",
        "unit_groups",
        "shard_group",
        "fixed_adapters",
    )
    constructor: Callable[..., ComponentDecl] = ComponentDecl
    with pytest.raises(TypeError):
        constructor("dit", "dit", "transformer", unreviewed=True)


def test_module_alias_outside_declared_root_uses_identity_for_ownership():
    shared = linear()
    model = pipeline(first_alias=shared, transformer=pipeline(child=shared))
    declare_components(model, [ComponentDecl("dit", "dit", "transformer")])
    result = build_catalog(model)
    result.require_complete()
    assert result.owner("first_alias.weight") == "dit"
    assert result.entries["dit"].tensors[0].name == "transformer.child.weight"
    assert result.entries["dit"].tensors[0].aliases == ("first_alias.weight",)


@pytest.mark.parametrize("name", ["transformer_2", "dit", "sr_dit", "language_model", "transformer_blocks", "model"])
def test_all_fallback_dit_attributes(name):
    model = pipeline(**{name: linear()})
    result = build_catalog(model)
    assert result.entries[name].decl.role == "dit"
    result.require_complete()


@pytest.mark.parametrize(
    "name,role",
    [
        ("text_encoder_2", "text_encoder"),
        ("text_encoder_3", "text_encoder"),
        ("mllm", "text_encoder"),
        ("audio_vae", "vae"),
        ("sound_tokenizer", "vae"),
    ],
)
def test_remaining_fallback_encoder_and_vae_attributes(name, role):
    model = pipeline(**{name: linear()})
    result = build_catalog(model)
    assert result.entries[name].decl.role == role
    result.require_complete()


def test_source_backed_data_only_component_is_present_and_canonicalized():
    root = nn.Module()
    data = torch.empty(2, device="meta")
    root.register_buffer("first", data, persistent=False)
    root.register_buffer("alias", data, persistent=False)
    model = pipeline(transformer=root)
    result = build_catalog(model, sources={"transformer.alias": "data:source"})
    result.require_complete()
    (tensor,) = result.entries["transformer"].tensors
    assert (tensor.name, tensor.aliases, tensor.kind, tensor.source) == (
        "transformer.first",
        ("transformer.alias",),
        "data",
        "data:source",
    )


def test_audio_role_and_rank_specific_shard_declarations():
    catalogs = []
    for rank in range(2):
        model = pipeline(audio=linear(), text=linear() if rank == 0 else nn.Identity())
        before = set(vars(model))
        declare_components(
            model,
            [
                ComponentDecl("audio", "audio_encoder", "audio", shard_group=ShardGroupSpec("audio", 2, rank)),
                ComponentDecl("text", "text_encoder", "text"),
            ],
        )
        assert set(vars(model)) == before
        catalogs.append(build_catalog(model))
    assert catalogs[0].declaration_order == ("audio", "text")
    assert catalogs[1].declaration_order == ("audio",)
    group = catalogs[1].entries["audio"].decl.shard_group
    assert group is not None
    assert group.rank == 1


def test_catalog_rejects_unknown_owners_components_and_slots():
    model = pipeline(transformer=linear())
    result = build_catalog(model)
    with pytest.raises(PlanningError, match="missing"):
        result.owner("missing.weight")
    with pytest.raises(PlanningError, match="missing"):
        result.module_owner("missing")
    with pytest.raises(LifecycleError):
        result.set_discovered_blocks("missing", ())
    with pytest.raises(LifecycleError):
        result.set_fully_resident("missing", True)
    with pytest.raises(LifecycleError):
        result.bind_overlay_slot("missing", torch.empty(0))


def test_adapter_format_registry_validates_custom_supported_layer():
    model = pipeline(transformer=pipeline(norm=nn.LayerNorm(2, device="meta")))
    declare_components(
        model, [ComponentDecl("dit", "dit", "transformer", fixed_adapters=(adapter(target="norm", format="norm"),))]
    )
    build_catalog(model, adapter_formats={"norm": lambda layer: isinstance(layer, nn.LayerNorm)}).require_complete()


def test_repeated_block_stacks_can_have_different_homogeneous_classes():
    class DoubleBlock(nn.Linear):
        pass

    class SingleBlock(nn.Linear):
        pass

    model = pipeline(
        transformer=pipeline(
            transformer_blocks=nn.ModuleList([DoubleBlock(2, 2, device="meta") for _ in range(2)]),
            single_transformer_blocks=nn.ModuleList([SingleBlock(2, 2, device="meta") for _ in range(2)]),
        )
    )
    declare_components(
        model,
        [
            ComponentDecl(
                "dit", "dit", "transformer", repeated_blocks=("transformer_blocks", "single_transformer_blocks")
            )
        ],
    )
    build_catalog(model).require_complete()


def test_absent_rank_component_does_not_resolve_repeated_block_paths():
    model = pipeline(transformer=linear(), encoder=nn.Identity())
    declare_components(
        model,
        [
            ComponentDecl("dit", "dit", "transformer"),
            ComponentDecl("encoder", "text_encoder", "encoder", repeated_blocks=("blocks",)),
        ],
    )
    result = build_catalog(model)
    assert result.declaration_order == ("dit",)
    with pytest.raises(PlanningError):
        result.module_owner("encoder")
    result.require_complete()


@pytest.mark.parametrize("explicit", [True, False])
def test_first_declared_or_discovered_alias_is_canonical(explicit):
    layer = linear()
    model = pipeline(original=layer, alias=layer)
    if explicit:
        declare_components(model, [ComponentDecl("dit", "dit", ("alias", "original"))])
        name = "dit"
    else:
        model._dit_modules = ["alias", "original"]
        model._encoder_modules = []
        model._vae_modules = []
        model._resident_modules = []
        name = "alias"
    result = build_catalog(model)
    result.require_complete()
    assert result.entries[name].roots == ("alias",)
    tensor = result.entries[name].tensors[0]
    assert (tensor.name, tensor.aliases) == ("alias.weight", ("original.weight",))
    assert result.module_owner("original") == name


def test_inner_declaration_before_outer_root_preserves_carving():
    model = pipeline(transformer=pipeline(language_model=linear(), proj=linear()))
    declare_components(
        model,
        [
            ComponentDecl("text", "text_encoder", "transformer.language_model"),
            ComponentDecl("dit", "dit", "transformer"),
        ],
    )
    result = build_catalog(model)
    result.require_complete()
    assert result.entries["dit"].carved == ("transformer.language_model",)
    assert result.owner("transformer.language_model.weight") == "text"
    assert result.owner("transformer.proj.weight") == "dit"


def test_fixed_adapter_supports_real_unquantized_vllm_linear_base():
    from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod

    class MetaLinear(LinearBase):
        def __init__(self):
            super().__init__(2, 2, disable_tp=True)
            self.weight = nn.Parameter(torch.empty(2, 2, device="meta"))

    layer = MetaLinear()
    assert isinstance(layer, LinearBase)
    assert isinstance(layer.quant_method, UnquantizedLinearMethod)
    model = pipeline(transformer=pipeline(proj=layer))
    declare_components(model, [ComponentDecl("dit", "dit", "transformer", fixed_adapters=(adapter(),))])
    result = build_catalog(model)
    assert not result.dtype_violations
    result.require_complete()


def test_declaration_weak_table_does_not_keep_pipeline_alive():
    model = pipeline(transformer=linear())
    declare_components(model, [ComponentDecl("dit", "dit", "transformer")])
    ref = weakref.ref(model)
    del model
    gc.collect()
    assert ref() is None


def test_duplicate_component_names_are_construction_errors():
    model = pipeline(a=linear(), b=linear())
    declare_components(model, [ComponentDecl("same", "dit", "a"), ComponentDecl("same", "vae", "b")])
    with pytest.raises(ConstructionError, match="unique"):
        build_catalog(model)


def test_declared_paths_keep_attrgetter_semantics_for_module_dict_keys():
    model = pipeline(encoders=nn.ModuleDict({"encoder-main": linear()}))
    declare_components(model, [ComponentDecl("text", "text_encoder", "encoders.encoder-main")])
    result = build_catalog(model)
    result.require_complete()
    assert result.owner("encoders.encoder-main.weight") == "text"


def test_absent_shared_inner_root_does_not_create_ownership_violations():
    absent = nn.Identity()
    model = pipeline(left=pipeline(proj=linear(), shared=absent), right=pipeline(proj=linear(), shared=absent))
    declare_components(
        model,
        [
            ComponentDecl("left", "dit", "left"),
            ComponentDecl("right", "vae", "right"),
            ComponentDecl("absent", "other", "left.shared"),
        ],
    )
    result = build_catalog(model)
    assert result.declaration_order == ("left", "right")
    assert not result.entries["left"].carved
    assert not result.entries["right"].carved
    result.require_complete()


@pytest.mark.parametrize("ordinary_root", [False, True])
def test_source_backed_data_presence_uses_tensor_identity_across_module_aliases(ordinary_root):
    root = nn.Module()
    root.register_buffer("data", torch.empty(2, device="meta"), persistent=False)
    model = pipeline(original=root, alias=root)
    declared_path = "alias"
    if ordinary_root:
        model.policy = SimpleNamespace(model=root)
        declared_path = "policy.model"
    declare_components(model, [ComponentDecl("data", "other", declared_path)])
    result = build_catalog(model, sources={"original.data": "weights_sources:data"})
    assert result.declaration_order == ("data",)
    result.require_complete()
    assert result.entries["data"].roots == (declared_path,)
    (tensor,) = result.entries["data"].tensors
    assert tensor.name == f"{declared_path}.data"
    assert "original.data" in tensor.aliases
    assert (tensor.kind, tensor.source) == ("data", "weights_sources:data")
    assert result.owner("original.data") == "data"


def test_fixed_adapter_target_accepts_module_alias_without_duplicating_content():
    layer = linear()
    model = pipeline(transformer=pipeline(first=layer, alias=layer))
    declare_components(model, [ComponentDecl("dit", "dit", "transformer", fixed_adapters=(adapter(target="alias"),))])
    result = build_catalog(model)
    result.require_complete()
    tensors = result.entries["dit"].tensors
    assert len(tensors) == 2
    assert (tensors[0].name, tensors[0].aliases) == ("transformer.first.weight", ("transformer.alias.weight",))


@pytest.mark.parametrize("name", ["vae.weight", "alias.weight"])
def test_quantization_output_cannot_shadow_a_tensor_or_alias(name):
    vae = linear()
    model = pipeline(transformer=linear(), vae=vae, alias=vae)
    output = TensorDecl(name, (), "transformer", "quant_output", (2,), torch.float32, (1,), True, None)
    result = build_catalog(model, tensor_replacements={"transformer": (output,)})
    with pytest.raises(PlanningError, match="duplicate tensor name or alias"):
        result.require_complete()
    with pytest.raises(PlanningError, match="no unique component owner"):
        result.owner(name)
    assert result.owner("vae.bias") == "vae"


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("same_owner", [False, True])
def test_partial_replacement_cannot_hide_tied_weight(reverse, same_owner):
    shared = nn.Parameter(torch.empty(2, device="meta"))
    model = pipeline(left=pipeline(weight=shared), right=pipeline(weight=shared))
    roots = ("right", "left") if reverse else ("left", "right")
    declarations = (
        [ComponentDecl("dit", "dit", roots)] if same_owner else [ComponentDecl(root, "dit", root) for root in roots]
    )
    declare_components(model, declarations)
    output = TensorDecl("left.q", (), "left", "quant_output", (2,), torch.float32, (1,), True, None)
    result = build_catalog(model, tensor_replacements={"left": (output,)})
    with pytest.raises(PlanningError, match="partial tensor replacement|multiple ownership") as error:
        expected_manifest(result)
    assert "left.weight" in str(error.value) and "right.weight" in str(error.value)


def test_source_reachable_only_through_an_ordinary_object_alias():
    root = nn.Module()
    root.register_buffer("data", torch.empty(2, device="meta"), persistent=False)
    model = pipeline(original=root, policy=SimpleNamespace(model=root))
    declare_components(model, [ComponentDecl("data", "other", "original")])
    result = build_catalog(model, sources={"policy.model.data": "weights_sources:data"})
    (entry,) = expected_manifest(result).entries
    assert entry.name == "original.data"
    assert result.entries["data"].tensors[0].source == "weights_sources:data"


@pytest.mark.parametrize("field", ["fixed adapter target", "repeated_blocks"])
def test_component_targets_cannot_cross_carved_roots(field):
    text = pipeline(proj=linear(), blocks=nn.ModuleList([linear()]))
    model = pipeline(transformer=pipeline(own=linear(), language_model=text))
    dit = ComponentDecl("dit", "dit", "transformer")
    if field == "repeated_blocks":
        dit = replace(dit, repeated_blocks=("language_model.blocks",))
    else:
        dit = replace(dit, fixed_adapters=(adapter(target="language_model.proj"),))
    declare_components(model, [dit, ComponentDecl("text", "text_encoder", "transformer.language_model")])
    with pytest.raises(ConstructionError, match=field):
        build_catalog(model)


def test_quantization_replacement_cannot_use_a_noncanonical_module_alias():
    layer = linear()
    model = pipeline(transformer=layer, alias=layer)
    output = TensorDecl("transformer.q", (), "transformer", "quant_output", (2,), torch.float32, (1,), True, None)
    with pytest.raises(PlanningError, match="canonical module path"):
        expected_manifest(build_catalog(model, tensor_replacements={"alias": (output,)}))


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("conflict", [False, True])
def test_source_bindings_agree_across_ordinary_aliases(reverse, conflict):
    root = nn.Module()
    root.register_buffer("data", torch.empty(2, device="meta"), persistent=False)
    model = pipeline(original=root, policy=SimpleNamespace(model=root))
    declare_components(model, [ComponentDecl("data", "other", "original")])
    bindings = [("original.data", "source_A"), ("policy.model.data", "source_B" if conflict else "source_A")]
    result = build_catalog(model, sources=dict(reversed(bindings) if reverse else bindings))
    if conflict:
        with pytest.raises(PlanningError, match="conflicting sources") as error:
            expected_manifest(result)
        for path, source in bindings:
            assert path in str(error.value) and source in str(error.value)
    else:
        assert expected_manifest(result).entries[0].name == "original.data"
        assert result.entries["data"].tensors[0].source == "source_A"


@pytest.mark.parametrize(
    "module,name,aliases",
    [
        ("vae", "vae.q", ()),
        ("vae", "transformer.q", ()),
        ("transformer", "vae.q", ()),
        ("transformer", "transformer.q", ("vae.q",)),
    ],
)
def test_quantization_outputs_cannot_cross_components(module, name, aliases):
    model = pipeline(transformer=linear(), vae=linear())
    output = TensorDecl(name, aliases, module, "quant_output", (2,), torch.float32, (1,), True, None)
    result = build_catalog(model, tensor_replacements={"transformer": (output,)})
    with pytest.raises(PlanningError, match="replacement module"):
        expected_manifest(result)


def test_structural_edits_invalidate_the_previous_catalog(unified):
    model = pipeline(transformer=linear())
    declare_components(model, [ComponentDecl("dit", "dit", "transformer")])
    first = build_catalog(model)
    invalidate_catalog(model)
    invalidate_catalog(model)
    with pytest.raises(LifecycleError):
        catalog(model)
    with pytest.raises(LifecycleError, match="invalidated"):
        expected_manifest(first)
    model.transformer = nn.Linear(2, 3, device="meta")
    second = build_catalog(model)
    assert expected_manifest(second).entries[-1].shape == (3, 2)
    third = build_catalog(model)
    assert catalog(model) is third
    with pytest.raises(LifecycleError, match="invalidated"):
        expected_manifest(second)


def test_shared_storage_views_are_distinct_tensor_objects():
    weight = nn.Parameter(torch.ones(4))
    model = pipeline(transformer=pipeline(weight=weight, view=nn.Parameter(weight.view(2, 2))))
    entries = expected_manifest(build_catalog(model)).entries
    assert [(entry.name, entry.aliases) for entry in entries] == [("transformer.view", ()), ("transformer.weight", ())]


@pytest.mark.parametrize("alias_name", ["q", "scale"])
def test_quantization_preserves_mixed_dtypes_and_module_aliases(alias_name):
    layer = linear()
    model = pipeline(transformer=layer, alias=layer)
    outputs = (
        TensorDecl(
            "transformer.q",
            (f"alias.{alias_name}",),
            "transformer",
            "quant_output",
            (2,),
            torch.float8_e4m3fn,
            (1,),
            True,
            None,
        ),
        TensorDecl("transformer.scale", (), "transformer", "quant_output", (1,), torch.float32, (1,), True, None),
    )
    result = build_catalog(model, tensor_replacements={"transformer": outputs})
    if alias_name == "scale":
        with pytest.raises(PlanningError, match="conflicting quantization outputs"):
            expected_manifest(result)
        return
    assert [entry.dtype for entry in expected_manifest(result).entries] == [torch.float8_e4m3fn, torch.float32]
    assert result.owner("alias.q") == "transformer"


@pytest.mark.parametrize("carved", ["transformer.blocks.0", "transformer.blocks.0.proj"])
def test_repeated_block_cannot_be_owned_by_another_component(carved):
    blocks = nn.ModuleList([pipeline(proj=linear()), pipeline(proj=linear())])
    model = pipeline(transformer=pipeline(blocks=blocks))
    declare_components(
        model,
        [
            ComponentDecl("dit", "dit", "transformer", repeated_blocks=("blocks",)),
            ComponentDecl("other", "other", carved),
        ],
    )
    with pytest.raises(ConstructionError, match="repeated_blocks.*declaring component"):
        build_catalog(model)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import weakref
from dataclasses import replace

import pytest
import safetensors
import torch
from safetensors.torch import save_file
from torch import nn
from vllm.model_executor.model_loader.weight_utils import default_weight_loader

from tests.diffusion.weight_management.loader.test_reader import context_for
from tests.diffusion.weight_management.loader.test_writer import Storage, Transaction
from vllm_omni.diffusion.model_loader.construct import BufferSource, WeightSource, declare_weights
from vllm_omni.diffusion.weight_management.components import ComponentDecl, declare_components
from vllm_omni.diffusion.weight_management.errors import ConstructionError, PreflightError
from vllm_omni.diffusion.weight_management.loader.loader import UnifiedLoader
from vllm_omni.diffusion.weight_management.loader.rules import (
    Conversion,
    Initializer,
    KeepFp32,
    MemoryFormatRule,
    RuleTable,
    RuntimeDtype,
    WriteTransform,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

TABLE = RuleTable(f"{__name__}.Part", 1, {})


@pytest.fixture
def load(tmp_path, monkeypatch, unified):
    loaders = []

    def build(table, state, factory, *, dtype=torch.bfloat16, writer=None, later=None, source=None, config=None):
        save_file(state, tmp_path / "model.safetensors")
        if later is not None:
            save_file(later, tmp_path / "later.safetensors")
        ctx = context_for(tmp_path)
        ctx.od_config.dtype = dtype
        vars(ctx.od_config).update(config or {})
        loader = UnifiedLoader(ctx)
        loaders.append(loader)

        def construct():
            model = nn.Module()
            model.part = factory()
            declare_components(model, (ComponentDecl("part", "dit", "part"),))
            sources = [source or WeightSource(str(tmp_path), files=("model.safetensors",))]
            if later is not None:
                sources.append(WeightSource(str(tmp_path), files=("later.safetensors",)))
            declare_weights(model.part, sources=sources, rules=table, writer=writer)
            return model

        monkeypatch.setattr(loader, "_construct", construct)
        model, catalog = loader.build_structure()
        preflight = loader.preflight(catalog, None)
        storage = Storage(preflight.expected_manifest)
        return loader, model, storage, preflight

    try:
        yield build
    finally:
        for loader in loaders:
            loader.close()


def part(**shapes):
    result = nn.Module()
    for name, shape in shapes.items():
        result.register_parameter(name, nn.Parameter(torch.empty(shape)))
    return result


def observe_slices(monkeypatch, state):
    selected: list[tuple[str, int]] = []
    safe_open = safetensors.safe_open

    class Slice:
        def __init__(self, real, key):
            self.real, self.key = real, key

        def __getitem__(self, selection):
            indices = torch.arange(state[self.key].numel()).reshape(state[self.key].shape)[selection]
            selected.extend((self.key, value) for value in indices.flatten().tolist())
            return self.real[selection]

    class Handle:
        def __init__(self, *args, **kwargs):
            self.real = safe_open(*args, **kwargs)

        def __enter__(self):
            self.real.__enter__()
            return self

        def __exit__(self, *args):
            return self.real.__exit__(*args)

        def get_slice(self, key):
            return Slice(self.real.get_slice(key), key)

        def get_tensor(self, key):
            pytest.fail("rule lazy reads must use source slices")

    monkeypatch.setattr(safetensors, "safe_open", Handle)
    return selected


@pytest.mark.parametrize("kind,dim", [("merge", 0), ("merge", 1), ("stack", 0), ("stack", 1), ("stack", 2)])
def test_converted_tp_views_read_exact_source_elements(load, monkeypatch, kind, dim):
    state = {
        name: torch.arange(48, dtype=torch.float32).reshape(6, 8).add(index * 100 + 0.12345)
        for index, name in enumerate(("a", "b"))
    }
    expected = (
        torch.cat(tuple(state.values()), dim=dim) if kind == "merge" else torch.stack(tuple(state.values()), dim=dim)
    )

    def view(tensor):
        return tensor.transpose(0, -1).reshape(-1).narrow(0, 9, 19)

    rule = Conversion(
        kind, "weight", src="[ab]" if kind == "stack" else "", srcs=("a", "b") if kind == "merge" else (), dim=dim
    )
    table = replace(TABLE, conversions=(rule,), keep_fp32=(KeepFp32("weight", "stage_rounded"),))

    def writer(module, weights):
        for name, tensor in weights:
            default_weight_loader(module.weight, view(tensor))

    loader, model, storage, _ = load(table, state, lambda: part(weight=(19,)), writer=writer)
    selected = observe_slices(monkeypatch, state)
    loader.write(model, storage, Transaction(storage))
    loader.finalize(model, storage)
    torch.testing.assert_close(model.part.weight, view(expected).bfloat16().float(), rtol=0, atol=0)
    tags = {name: torch.arange(48).reshape(6, 8).add(index * 48) for index, name in enumerate(state)}
    joined = torch.cat(tuple(tags.values()), dim=dim) if kind == "merge" else torch.stack(tuple(tags.values()), dim=dim)
    wanted = sorted((tuple(state)[int(value) // 48], int(value) % 48) for value in view(joined))
    assert sorted(selected) == wanted
    assert storage.notes == ["part.weight"]


@pytest.mark.parametrize("kind", ["merge", "stack"])
def test_conversions_into_shared_meta_targets_read_zero_payload(load, monkeypatch, kind):
    state = {"a": torch.ones(3, 4), "b": torch.ones(3, 4)}
    table = replace(TABLE, conversions=(Conversion(kind, "weight", src="[ab]", srcs=("a", "b")),))
    shape = (6, 4) if kind == "merge" else (2, 3, 4)
    loader, model, storage, preflight = load(table, state, lambda: part(weight=shape))
    selected = observe_slices(monkeypatch, state)
    entry = preflight.expected_manifest.entries[0]
    storage.views[entry.name] = torch.empty_strided(entry.shape, entry.stride, dtype=entry.dtype, device="meta")
    loader.write(model, storage, Transaction(storage))
    assert selected == []
    assert storage.notes == ["part.weight"]


def test_rename_ignore_rounding_runtime_dtype_ties_and_unwritten_initializer(load):
    source = torch.tensor([1.000123, 3.14159], dtype=torch.float32)
    table = replace(
        TABLE,
        tied=(("alias", "direct"),),
        ignore_on_load=(r"^ignored_.*$",),
        conversions=(Conversion("rename", r"\1", src=r"old\.(.*)"),),
        keep_fp32=(KeepFp32("direct", "checkpoint"), KeepFp32("rounded", "stage_rounded")),
        runtime_dtype=(RuntimeDtype("runtime", torch.float32, platforms=("cpu",)),),
        initializers=(Initializer("missing", "constant", 7),),
    )

    def factory():
        module = part(direct=(2,), alias=(2,), rounded=(2,), missing=(2,))
        module.runtime = part(weight=(2,))
        return module

    state = {
        "old.direct": source,
        "old.rounded": source.clone(),
        "old.runtime.weight": source.clone(),
        "ignored_head": torch.ones(3),
    }
    loader, model, storage, _ = load(table, state, factory)
    loader.write(model, storage, Transaction(storage))
    assert "part.missing" not in storage.notes
    loader.finalize(model, storage)
    assert model.part.alias is model.part.direct
    torch.testing.assert_close(model.part.direct, source, rtol=0, atol=0)
    torch.testing.assert_close(model.part.rounded, source.bfloat16().float(), rtol=0, atol=0)
    torch.testing.assert_close(model.part.runtime.weight, source, rtol=0, atol=0)
    assert torch.equal(model.part.missing, torch.full((2,), 7, dtype=torch.bfloat16))


@pytest.mark.parametrize("kind", ["transpose", "reshape", "fold_weight_norm", "custom"])
@pytest.mark.parametrize("meta", [False, True])
def test_transforms_write_final_storage_once_and_meta_reads_nothing(load, monkeypatch, kind, meta):
    source = torch.arange(6, dtype=torch.float32).reshape(2, 3).add(0.25)
    if kind == "fold_weight_norm":
        state = {"g": torch.ones(2, 1), "v": source}
        transform = WriteTransform(kind, ("weight",), sources=("g", "v"))
        expected = torch._weight_norm(source, state["g"], 0)
    elif kind == "transpose":
        state, transform, expected = {"weight": source}, WriteTransform(kind, ("weight",)), source.t()
    elif kind == "reshape":
        state, transform, expected = (
            {"weight": source},
            WriteTransform(kind, ("weight",), shape=(3, 2)),
            source.reshape(3, 2),
        )
    else:
        state, transform, expected = (
            {"weight": source},
            WriteTransform(kind, ("weight",), on_execution_device=True, fn=f"{__name__}.double"),
            source * 2,
        )
    loader, model, storage, preflight = load(
        replace(TABLE, write_transforms=(transform,)), state, lambda: part(weight=expected.shape)
    )
    selected = observe_slices(monkeypatch, state)
    if meta:
        entry = preflight.expected_manifest.entries[0]
        storage.views[entry.name] = torch.empty_strided(entry.shape, entry.stride, device="meta", dtype=entry.dtype)
    loader.write(model, storage, Transaction(storage))
    assert storage.notes == ["part.weight"]
    if meta:
        assert selected == []
    else:
        loader.finalize(model, storage)
        torch.testing.assert_close(model.part.weight, expected.bfloat16(), rtol=0, atol=0)


def double(value):
    return value * 2


def test_missing_conversion_input_fails_before_allocation(load):
    table = replace(TABLE, conversions=(Conversion("merge", "weight", srcs=("a", "b")),))
    with pytest.raises(PreflightError, match="inputs missing"):
        load(table, {"a": torch.ones(2)}, lambda: part(weight=(4,)))


@pytest.mark.parametrize("dimension", [0, 1])
def test_real_tp_loader_slices_rule_converted_tensor(load, monkeypatch, dimension):
    from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear

    state = {
        name: torch.arange(24, dtype=torch.float32).reshape(6, 4).add(index * 100 + 0.12345)
        for index, name in enumerate(("a", "b"))
    }
    source = torch.cat(tuple(state.values()), dim=0)
    layer_cls = ColumnParallelLinear if dimension == 0 else RowParallelLinear
    layer = layer_cls.__new__(layer_cls)
    nn.Module.__init__(layer)
    layer.tp_rank = 1
    shape = list(source.shape)
    shape[dimension] //= 2

    def factory():
        module = part(weight=shape)
        setattr(module.weight, "output_dim" if dimension == 0 else "input_dim", dimension)
        module.weight.weight_loader = layer.weight_loader
        return module

    loader, model, storage, _ = load(
        replace(TABLE, conversions=(Conversion("merge", "weight", srcs=("a", "b")),)), state, factory
    )
    selected = observe_slices(monkeypatch, state)
    loader.write(model, storage, Transaction(storage))
    loader.finalize(model, storage)
    expected = source.bfloat16().chunk(2, dim=dimension)[1]
    torch.testing.assert_close(model.part.weight, expected, rtol=0, atol=0)
    assert len(selected) == expected.numel()
    if dimension == 0:
        assert {name for name, _ in selected} == {"b"}
    else:
        assert all(value % 4 >= 2 for _, value in selected)


def test_later_source_overrides_same_key_before_single_write(load):
    loader, model, storage, _ = load(
        TABLE, {"weight": torch.zeros(2)}, lambda: part(weight=(2,)), later={"weight": torch.ones(2)}
    )
    loader.write(model, storage, Transaction(storage))
    loader.finalize(model, storage)
    assert torch.equal(model.part.weight, torch.ones(2, dtype=torch.bfloat16))
    assert storage.notes == ["part.weight"]


@pytest.mark.parametrize("kind,value", [("zeros", 0), ("ones", 1), ("constant", 4), ("from_config", 9)])
def test_initializer_kinds_only_fill_unwritten_parameters(load, kind, value):
    def factory():
        module = part(weight=(2,), missing=(2,))
        module.config = {"value": 9}
        return module

    table = replace(
        TABLE,
        initializers=(
            Initializer("missing", kind, value, f"{__name__}.from_config" if kind == "from_config" else None),
            Initializer("weight", "ones"),
        ),
    )
    loader, model, storage, _ = load(table, {"weight": torch.full((2,), 3.0)}, factory)
    loader.write(model, storage, Transaction(storage))
    loader.finalize(model, storage)
    assert torch.equal(model.part.missing, torch.full((2,), value, dtype=torch.bfloat16))
    assert torch.equal(model.part.weight, torch.full((2,), 3, dtype=torch.bfloat16))


def from_config(config):
    return torch.full((2,), config["value"])


@pytest.mark.parametrize("stage", [torch.float32, torch.bfloat16])
def test_preserved_fp32_quantization_conflict_is_deferred_to_planning(tmp_path, monkeypatch, stage, unified):
    from vllm_omni.diffusion.weight_management.errors import PlanningError

    class QuantMethod:
        pass

    ctx = context_for(tmp_path)
    ctx.od_config.dtype = stage
    loader = UnifiedLoader(ctx)

    def construct():
        model = nn.Module()
        model.part = part(weight=(2,))
        model.part.quant_method = QuantMethod()
        declare_components(model, (ComponentDecl("part", "dit", "part"),))
        declare_weights(
            model.part,
            sources=WeightSource(str(tmp_path)),
            rules=replace(TABLE, keep_fp32=(KeepFp32("weight", "checkpoint"),)),
        )
        return model

    monkeypatch.setattr(loader, "_construct", construct)
    try:
        _, catalog = loader.build_structure()
        assert catalog.dtype_violations
        with pytest.raises(PlanningError, match="part.*QuantMethod"):
            catalog.require_complete()
    finally:
        loader.close()


def test_initializer_config_changes_content_identity(load):
    def factory(value):
        def build():
            module = part(weight=(2,), missing=(2,))
            module.config = {"value": value}
            return module

        return build

    table = replace(TABLE, initializers=(Initializer("missing", "from_config", fn=f"{__name__}.from_config"),))
    loader, _, _, preflight = load(table, {"weight": torch.ones(2)}, factory(1))
    first = preflight.content_identities
    loader.close()
    _, _, _, preflight = load(table, {"weight": torch.ones(2)}, factory(2))
    assert first != preflight.content_identities


def test_buffer_source_dtype_rule_uses_planned_values(load, tmp_path):
    def factory():
        module = nn.Module()
        module.register_buffer("scale", torch.empty_strided((2, 3), (1, 2), device="meta"), persistent=False)
        return module

    values = torch.arange(6, dtype=torch.float32).reshape(2, 3) + 0.125
    table = replace(TABLE, runtime_dtype=(RuntimeDtype("", torch.float64),))
    source = BufferSource("scale", str(tmp_path), "model.safetensors", key="scale")
    loader, model, storage, preflight = load(table, {"scale": values}, factory, dtype=torch.float32, source=source)
    entry = preflight.expected_manifest.entries[0]
    assert entry.dtype == torch.float64 and entry.stride == (1, 2)
    loader.write(model, storage, Transaction(storage))
    loader.finalize(model, storage)
    assert storage.notes == ["part.scale"]
    assert model.part.scale.dtype == torch.float64 and model.part.scale.stride() == (1, 2)
    torch.testing.assert_close(model.part.scale, values.double(), rtol=0, atol=0)


@pytest.mark.parametrize("kind", ["runtime", "fp32", "layout"])
@pytest.mark.parametrize("boundary", ["same", "nested", "sibling", "outside"])
@pytest.mark.parametrize("persistent", [True, False])
def test_conflicting_shared_buffer_rules_fail_before_rebinding(
    tmp_path, monkeypatch, kind, boundary, persistent, unified
):
    loader = UnifiedLoader(context_for(tmp_path))
    original = torch.arange(16, dtype=torch.float16).reshape(2, 2, 2, 2)
    model = None

    def table(path):
        if kind == "runtime":
            return replace(TABLE, runtime_dtype=(RuntimeDtype(path, torch.float64),))
        if kind == "fp32":
            return replace(TABLE, keep_fp32=(KeepFp32(f"{path}.scale" if path else "scale", "checkpoint"),))
        return replace(TABLE, memory_format=(MemoryFormatRule(path, "channels_last"),))

    def construct():
        nonlocal model
        model = nn.Module()
        model.part = part(weight=(2,))
        model.part.a = nn.Module()
        model.part.b = nn.Module()
        for module in (model.part.a, model.part.b):
            module.register_buffer("scale", original, persistent=persistent)
        declare_components(model, (ComponentDecl("part", "dit", "part"),))
        source = WeightSource(str(tmp_path))
        if boundary == "outside":
            model.other = model.part.b
            del model.part.b
        if boundary in ("same", "nested"):
            declare_weights(model.part, sources=source, rules=table("a"))
            if boundary == "nested":
                declare_weights(model.part.b, sources=source, rules=TABLE)
        else:
            declare_weights(model.part.a, sources=source, rules=table(""))
            if boundary == "sibling":
                declare_weights(model.part.b, sources=source, rules=None)
        return model

    monkeypatch.setattr(loader, "_construct", construct)
    try:
        with pytest.raises(ConstructionError, match="aliased buffer.*conflicting"):
            loader.build_structure()
        assert model is not None
        other = model.other if boundary == "outside" else model.part.b
        assert model.part.a.scale is other.scale is original
        assert original.dtype == torch.float16
        assert original.stride() == (8, 4, 2, 1)
        assert torch.equal(original.flatten(), torch.arange(16, dtype=torch.float16))
    finally:
        loader.close()


@pytest.mark.parametrize("kind", ["runtime", "fp32", "inactive_fp32", "layout"])
@pytest.mark.parametrize("persistent", [True, False])
def test_compatible_shared_buffer_rules_preserve_identity_and_values(load, kind, persistent):
    original = torch.arange(16, dtype=torch.float16).reshape(2, 2, 2, 2)

    def factory():
        module = part(weight=(2,))
        for name in ("a", "b"):
            child = nn.Module()
            child.register_buffer("scale", original, persistent=persistent)
            module.add_module(name, child)
        return module

    if kind == "runtime":
        table = replace(TABLE, runtime_dtype=(RuntimeDtype("*", torch.float64),))
        expected = original.double()
    elif kind == "fp32":
        table = replace(TABLE, keep_fp32=(KeepFp32("*.scale", "checkpoint"),))
        expected = original.float()
    elif kind == "inactive_fp32":
        table = replace(TABLE, keep_fp32=(KeepFp32("a.scale", "checkpoint", stage_dtypes=(torch.float64,)),))
        expected = original
    else:
        table = replace(TABLE, memory_format=(MemoryFormatRule("*", "channels_last"),))
        expected = original.to(memory_format=torch.channels_last)
    state = {"weight": torch.ones(2)}
    if persistent:
        state["a.scale"] = original + 1
    loader, model, storage, _ = load(table, state, factory)
    assert model.part.a.scale is model.part.b.scale
    assert model.part.a.scale.stride() == expected.stride()
    torch.testing.assert_close(model.part.a.scale, expected, rtol=0, atol=0)
    if persistent:
        expected = expected + 1
    loader.write(model, storage, Transaction(storage))
    loader.finalize(model, storage)
    assert model.part.a.scale is model.part.b.scale
    assert model.part.a.scale.stride() == expected.stride()
    torch.testing.assert_close(model.part.a.scale, expected, rtol=0, atol=0)


@pytest.mark.parametrize("kind", ["merge", "stack"])
def test_conversion_capture_groups_partition_layers_and_sort_experts(load, kind):
    state = {
        f"layer{layer}.expert{expert}": torch.full((2,), layer * 100 + expert, dtype=torch.float32)
        for layer in (0, 1)
        for expert in (2, 10)
    }
    if kind == "merge":
        conversion = Conversion(kind, r"\1.weight", srcs=(r"(layer\d+)\.expert2", r"(layer\d+)\.expert10"))
    else:
        conversion = Conversion(kind, r"\1.weight", src=r"(layer\d+)\.expert\d+")
    shape = (4,) if kind == "merge" else (2, 2)

    def factory():
        module = nn.Module()
        module.layer0 = part(weight=shape)
        module.layer1 = part(weight=shape)
        return module

    loader, model, storage, _ = load(replace(TABLE, conversions=(conversion,)), state, factory)
    loader.write(model, storage, Transaction(storage))
    loader.finalize(model, storage)
    for layer in (0, 1):
        operands = (state[f"layer{layer}.expert2"], state[f"layer{layer}.expert10"])
        expected = torch.cat(operands) if kind == "merge" else torch.stack(operands)
        torch.testing.assert_close(getattr(model.part, f"layer{layer}").weight, expected.bfloat16(), rtol=0, atol=0)


def test_nested_rule_declarations_keep_independent_dtype_and_initializer_ownership(load, tmp_path):
    save_file({"weight": torch.full((2,), 2.0)}, tmp_path / "child.safetensors")
    parent_table = replace(
        TABLE, keep_fp32=(KeepFp32("*", "checkpoint"),), initializers=(Initializer("*", "constant", 7),)
    )
    child_table = replace(TABLE, initializers=(Initializer("missing", "constant", 4),))

    def factory():
        module = part(weight=(2,))
        module.child = part(weight=(2,), missing=(2,))
        declare_weights(
            module.child, sources=WeightSource(str(tmp_path), files=("child.safetensors",)), rules=child_table
        )
        return module

    loader, model, storage, _ = load(parent_table, {"weight": torch.ones(2)}, factory)
    assert model.part.weight.dtype == torch.float32
    assert model.part.child.weight.dtype == model.part.child.missing.dtype == torch.bfloat16
    loader.write(model, storage, Transaction(storage))
    loader.finalize(model, storage)
    assert torch.equal(model.part.child.missing, torch.full((2,), 4, dtype=torch.bfloat16))


_TRANSFORM_OUTPUTS: list[weakref.ReferenceType[torch.Tensor]] = []


def one_live_transform(value):
    if not value.is_meta:
        assert all(reference() is None for reference in _TRANSFORM_OUTPUTS)
    result = value * 2
    if not value.is_meta:
        _TRANSFORM_OUTPUTS.append(weakref.ref(result))
    return result


def test_indivisible_transforms_do_not_retain_multiple_target_payloads(load):
    _TRANSFORM_OUTPUTS.clear()
    table = replace(
        TABLE, write_transforms=(WriteTransform("custom", ("first", "second"), fn=f"{__name__}.one_live_transform"),)
    )
    state = {"first": torch.ones(3), "second": torch.full((3,), 3.0)}
    loader, model, storage, _ = load(table, state, lambda: part(first=(3,), second=(3,)))
    assert not _TRANSFORM_OUTPUTS
    loader.write(model, storage, Transaction(storage))
    loader.finalize(model, storage)
    assert len(_TRANSFORM_OUTPUTS) == 2
    assert all(reference() is None for reference in _TRANSFORM_OUTPUTS)
    assert torch.equal(model.part.first, torch.full((3,), 2, dtype=torch.bfloat16))
    assert torch.equal(model.part.second, torch.full((3,), 6, dtype=torch.bfloat16))


@pytest.mark.parametrize("layout", ["channels_last", "channels_last_3d"])
@pytest.mark.parametrize("enabled", [False, True])
def test_memory_format_conditions_preserve_written_values_and_catalog_strides(load, layout, enabled):
    dims = 2 if layout == "channels_last" else 3
    shape = (3, 2, *((2,) * dims))
    table = replace(
        TABLE,
        memory_format=(
            MemoryFormatRule(
                "conv",
                layout,
                module_type=f"torch.nn.Conv{dims}d",
                config=(("vae_fast_path", "channels_last"),),
                platforms=("cpu",),
            ),
        ),
    )

    def factory():
        module = nn.Module()
        module.conv = getattr(nn, f"Conv{dims}d")(2, 3, 2, bias=False)
        return module

    state = {"conv.weight": torch.arange(torch.tensor(shape).prod()).reshape(shape).float()}
    loader, model, storage, preflight = load(
        table, state, factory, config={"vae_fast_path": "channels_last" if enabled else "off"}
    )
    expected = state["conv.weight"].bfloat16()
    if enabled:
        expected = expected.contiguous(memory_format=getattr(torch, layout))
    assert model.part.conv.weight.stride() == expected.stride()
    assert preflight.expected_manifest.entries[0].stride == expected.stride()
    loader.write(model, storage, Transaction(storage))
    loader.finalize(model, storage)
    assert model.part.conv.weight.stride() == expected.stride()
    torch.testing.assert_close(model.part.conv.weight, expected, rtol=0, atol=0)

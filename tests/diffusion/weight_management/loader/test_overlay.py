# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.lora.request import LoRARequest
from vllm.model_executor import parameter
from vllm.model_executor.layers import linear
from vllm.model_executor.layers.linear import ReplicatedLinear

from tests.diffusion.weight_management.fakes import make_startup_context
from tests.diffusion.weight_management.loader.test_reader import context_for
from tests.diffusion.weight_management.loader.test_writer import Storage, Transaction
from vllm_omni.diffusion.model_loader.construct import WeightSource, declare_weights
from vllm_omni.diffusion.weight_management.components import (
    AdapterLocation,
    ComponentDecl,
    FixedAdapter,
    declare_components,
    weight_generation,
)
from vllm_omni.diffusion.weight_management.errors import PreflightError
from vllm_omni.diffusion.weight_management.loader.adapters import prepare_adapters
from vllm_omni.diffusion.weight_management.loader.catalog import build_catalog
from vllm_omni.diffusion.weight_management.loader.loader import UnifiedLoader
from vllm_omni.diffusion.weight_management.loader.overlay import FixedOverlayLinear, OverlayPlan, dynamic_lora_spec
from vllm_omni.lora.manager import LoRAManager

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def set_tp(monkeypatch, rank, size):
    for module in (parameter, linear):
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: rank)
        monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: size)


@pytest.fixture(autouse=True)
def tp_one(monkeypatch):
    set_tp(monkeypatch, 0, 1)


def overlay_loader(tmp_path, monkeypatch, construct, *, rank=8, dtype=torch.float32):
    ctx = context_for(tmp_path)
    ctx.od_config.dtype = dtype
    ctx.od_config.max_lora_rank = rank
    ctx.od_config.lora_path = None
    loader = UnifiedLoader(replace(ctx, vllm_config=VllmConfig()))
    monkeypatch.setattr(loader, "_construct", construct)
    return loader


def bind_slots(catalog):
    for slot in catalog.overlay_slots:
        catalog.bind_overlay_slot(slot.name, torch.zeros(slot.shape, dtype=slot.dtype))


def zero_base(base):
    base.to_empty(device="cpu")
    base.weight.data.zero_()
    base._cpu_skip_gemm_dispatch = True
    base.quant_method.process_weights_after_loading(base)


def adapter(tmp_path, name, rank, target="first", input_size=3, output_size=4):
    a = torch.arange(rank * input_size, dtype=torch.float32).reshape(rank, input_size) / 10
    b = torch.arange(output_size * rank, dtype=torch.float32).reshape(output_size, rank) / 10
    path = tmp_path / name
    save_adapter(path, "transformer", target, a, b)
    return str(path), a, b


def save_adapter(path, root, target, a, b):
    rank = a.shape[0]
    path.mkdir()
    (path / "adapter_config.json").write_text(
        json.dumps({"r": rank, "lora_alpha": rank, "target_modules": [target], "peft_type": "LORA", "bias": "none"})
    )
    save_file(
        {
            f"base_model.model.{root}.{target}.lora_A.weight": a,
            f"base_model.model.{root}.{target}.lora_B.weight": b,
        },
        path / "adapter_model.safetensors",
    )


def test_manager_load_switch_unload_keeps_structure_and_addresses(unified, tmp_path):
    pipeline = nn.Module()
    pipeline.transformer = nn.Module()
    with torch.device("meta"):
        pipeline.transformer.first = ReplicatedLinear(3, 4, bias=False, disable_tp=True, return_bias=False)
        pipeline.transformer.second = ReplicatedLinear(3, 4, bias=False, disable_tp=True, return_bias=False)
    declare_components(pipeline, [ComponentDecl("dit", "dit", "transformer")])
    plan = OverlayPlan(pipeline, SimpleNamespace(max_lora_rank=8, lora_path=None, dtype=torch.float32))
    catalog = build_catalog(pipeline, overlay=plan)
    assert catalog.wrapped_layers == ("transformer.first", "transformer.second")
    assert plan.dynamic_lora.slot_rank == 8
    assert all(tensor.is_meta for tensor in plan.overlay_tensors)
    assert {tensor.name for tensor in catalog.entries["dit"].tensors} == {
        "transformer.first.weight",
        "transformer.second.weight",
    }
    for layer in plan.wrappers.values():
        zero_base(layer.base_layer)
    bind_slots(catalog)
    tree = tuple((name, id(module)) for name, module in pipeline.named_modules())
    base_weights = tuple(
        (id(layer.base_layer.weight), layer.base_layer.weight.data_ptr()) for layer in plan.wrappers.values()
    )
    slots = tuple((id(tensor), tensor.data_ptr()) for tensor in catalog.bound_overlay_slots.values())
    manager = LoRAManager(pipeline, torch.device("cpu"), torch.float32, max_cached_adapters=2, catalog=catalog)
    first, a, b = adapter(tmp_path, "rank4", 4)
    second, a2, b2 = adapter(tmp_path, "rank2", 2)
    oversize, _, _ = adapter(tmp_path, "rank16", 16)
    request = LoRARequest("first", 1, first)
    manager.add_adapter(request)
    assert weight_generation(pipeline) == 0
    x = torch.tensor([[1.0, 2.0, 3.0]])
    manager.set_active_adapter(request, 0.5)
    assert weight_generation(pipeline) == 1
    torch.testing.assert_close(pipeline.transformer.first(x), (x @ a.T) @ b.T * 0.5)
    torch.testing.assert_close(pipeline.transformer.second(x), torch.zeros(1, 4))
    manager.set_active_adapter(LoRARequest("second", 2, second))
    assert weight_generation(pipeline) == 2
    torch.testing.assert_close(pipeline.transformer.first(x), (x @ a2.T) @ b2.T)
    assert not pipeline.transformer.first.lora_a_stacked[0][0, 0, 2:].any()
    assert not pipeline.transformer.first.lora_b_stacked[0][0, 0, :, 2:].any()
    before = [tensor.clone() for tensor in catalog.bound_overlay_slots.values()]
    with pytest.raises(ValueError, match="--diffusion-max-lora-rank"):
        manager.add_adapter(LoRARequest("oversize", 3, oversize))
    rank6, _, _ = adapter(tmp_path, "rank6", 6)
    with pytest.raises(ValueError, match="--diffusion-max-lora-rank"):
        manager.set_active_adapters([request, LoRARequest("rank6", 4, rank6)])
    assert manager.list_adapters() == [1, 2]
    assert weight_generation(pipeline) == 2
    manager.pin_adapter(1)
    manager.pin_adapter(2)
    with pytest.raises(RuntimeError, match="pinned"):
        manager.add_adapter(LoRARequest("bounded", 5, rank6))
    assert manager.list_adapters() == [1, 2]
    assert weight_generation(pipeline) == 2
    torch.testing.assert_close(pipeline.transformer.first(x), (x @ a2.T) @ b2.T)
    for tensor, value in zip(catalog.bound_overlay_slots.values(), before):
        torch.testing.assert_close(tensor, value)
    manager.remove_adapter(2)
    assert weight_generation(pipeline) == 3
    torch.testing.assert_close(pipeline.transformer.first(x), torch.zeros(1, 4))
    assert tree == tuple((name, id(module)) for name, module in pipeline.named_modules())
    assert base_weights == tuple(
        (id(layer.base_layer.weight), layer.base_layer.weight.data_ptr()) for layer in plan.wrappers.values()
    )
    assert slots == tuple((id(tensor), tensor.data_ptr()) for tensor in catalog.bound_overlay_slots.values())
    manager.set_active_adapter(request, 0.5)
    torch.testing.assert_close(pipeline.transformer.first(x), (x @ a.T) @ b.T * 0.5)
    generation = weight_generation(pipeline)
    manager.close()
    torch.testing.assert_close(pipeline.transformer.first(x), torch.zeros(1, 4))
    assert weight_generation(pipeline) == generation + 1
    assert slots == tuple((id(tensor), tensor.data_ptr()) for tensor in catalog.bound_overlay_slots.values())
    assert tree == tuple((name, id(module)) for name, module in pipeline.named_modules())


class OverlayPipeline(nn.Module):
    def __init__(self, path):
        super().__init__()

        self.transformer = nn.Module()
        self.transformer.first = ReplicatedLinear(3, 4, bias=False, disable_tp=True, return_bias=False)
        self.transformer.alias = self.transformer.first
        declare_components(self, [ComponentDecl("dit", "dit", "transformer")])
        declare_weights(self.transformer, sources=WeightSource(str(path), files=("base.safetensors",)))


def test_dynamic_slot_rank_does_not_change_base_identity(unified, tmp_path, monkeypatch):
    save_file({"first.weight": torch.arange(12.0).reshape(4, 3)}, tmp_path / "base.safetensors")
    identities = []
    for rank in (8, 16):
        with closing(overlay_loader(tmp_path, monkeypatch, lambda: OverlayPipeline(tmp_path), rank=rank)) as loader:
            _, catalog = loader.build_structure()
            identities.append(loader.preflight(catalog, None).content_identities)
    assert identities[0] == identities[1]


class FixedPipeline(nn.Module):
    def __init__(self, root, location, format, dynamic=False, target="proj_in", ordinary=False):
        super().__init__()

        component = nn.Module()
        if dynamic:
            component.proj_in = ReplicatedLinear(3, 4, bias=False, disable_tp=True, return_bias=False)
        else:
            component.proj_in = nn.Linear(3, 4, bias=False)
        component.alias = component.proj_in
        if ordinary:
            self.policy = SimpleNamespace(model=component)
        else:
            self.transformer = component
        declare_components(
            self,
            [
                ComponentDecl(
                    "dit",
                    "dit",
                    "policy.model" if ordinary else "transformer",
                    fixed_adapters=(
                        FixedAdapter("phase", AdapterLocation(str(location), None, None, format), (target,), "overlay"),
                    ),
                )
            ],
        )
        declare_weights(component, sources=WeightSource(str(root), files=("base.safetensors",)))


@pytest.mark.parametrize("format", ["ltx_phase", "longcat_dmd"])
@pytest.mark.parametrize(
    "dynamic,dtype,target,ordinary",
    [
        (False, torch.float32, "proj_in", False),
        (False, torch.bfloat16, "alias", True),
        (True, torch.float32, "alias", False),
        (True, torch.bfloat16, "proj_in", True),
    ],
)
def test_fixed_loader_content_outputs_enablement_and_dynamic_coexistence(
    unified, tmp_path, monkeypatch, format, dynamic, dtype, target, ordinary
):
    base = torch.arange(12, dtype=torch.float32).reshape(4, 3) / 10
    if format == "longcat_dmd":
        base.zero_()
    a = torch.tensor([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])
    b = torch.arange(8, dtype=torch.float32).reshape(4, 2) / 10
    save_file({"proj_in.weight": base}, tmp_path / "base.safetensors")
    if format == "ltx_phase":
        values = {"diffusion_model.patchify_proj.lora_A.weight": a, "diffusion_model.patchify_proj.lora_B.weight": b}
    else:
        prefix = "lora___lorahyphen___proj_in"
        values = {
            prefix + ".lora_down.weight": a,
            prefix + ".lora_up.blocks.0.weight": b[:2, :1].contiguous(),
            prefix + ".lora_up.blocks.1.weight": b[2:, 1:].contiguous(),
            prefix + ".alpha_scale": torch.tensor(0.3),
        }
    location = tmp_path / "adapter.safetensors"
    save_file(values, location)

    def construct():
        return FixedPipeline(tmp_path, location, format, dynamic, target, ordinary)

    with closing(overlay_loader(tmp_path, monkeypatch, construct, rank=8 if dynamic else None, dtype=dtype)) as loader:
        model, catalog = loader.build_structure()
        component = model.policy.model if ordinary else model.transformer
        layer = component.proj_in
        assert isinstance(layer, FixedOverlayLinear)
        assert layer is component.alias
        root_path = "policy.model" if ordinary else "transformer"
        assert catalog.wrapped_layers == (root_path + ".proj_in",)
        assert all(parameter.is_meta for parameter in model.parameters())
        fixed = [tensor for tensor in catalog.entries["dit"].tensors if tensor.kind == "fixed_overlay"]
        assert fixed
        assert bool(catalog.overlay_slots) == dynamic
        preflight = loader.preflight(catalog, None)
        assert all("base_layer" not in entry.name for entry in preflight.expected_manifest.entries)
        names = {entry.name for entry in preflight.expected_manifest.entries}
        storage = Storage(preflight.expected_manifest, names)
        loader.write(model, storage, Transaction(storage))
        loader.finalize(model, storage)
        assert component.proj_in is layer
        if dynamic:
            layer.base_layer.base_layer._cpu_skip_gemm_dispatch = True
            layer.base_layer.base_layer.quant_method.process_weights_after_loading(layer.base_layer.base_layer)
            bind_slots(catalog)
        x = torch.tensor([[1.0, 2.0, 3.0]], dtype=dtype)
        expected = x @ base.to(dtype).T
        if format == "ltx_phase":
            delta = (x @ a.to(dtype).T) @ b.to(dtype).T
        else:
            delta = torch.cat(
                (
                    ((x @ a[:1].to(dtype).T) @ b[:2, :1].to(dtype).T) * torch.tensor(0.3, dtype=dtype),
                    ((x @ a[1:].to(dtype).T) @ b[2:, 1:].to(dtype).T) * torch.tensor(0.3, dtype=dtype),
                ),
                dim=-1,
            )
        with torch.no_grad():
            torch.testing.assert_close(layer(x), expected, rtol=0, atol=0)
            layer.set_enabled("phase", True)
            torch.testing.assert_close(layer(x), expected + delta, rtol=0, atol=0)
            layer.set_enabled("phase", False)
            torch.testing.assert_close(layer(x), expected, rtol=0, atol=0)
        assert all(tensor.kind != "fixed_overlay" or tensor.name in names for tensor in catalog.entries["dit"].tensors)
        assert storage.sealed


@pytest.mark.parametrize("kind", ["column", "row", "merged", "qkv"])
def test_fixed_overlay_uses_real_tp_layout_and_forward(kind, monkeypatch):
    size, rank = (4, 3) if kind == "qkv" else (2, 1)
    set_tp(monkeypatch, rank, size)
    with set_current_vllm_config(VllmConfig()), torch.device("meta"):
        if kind == "qkv":
            base = linear.QKVParallelLinear(8, 2, 4, 2, bias=False, return_bias=False)
            packed, index, rows = ["q", "k", "v"], 1, 4
        elif kind == "merged":
            base = linear.MergedColumnParallelLinear(8, [8, 16], bias=False, return_bias=False)
            packed, index, rows = ["first", "second"], 1, 16
        elif kind == "row":
            base = linear.RowParallelLinear(
                8, 16, bias=False, input_is_parallel=True, reduce_results=False, return_bias=False
            )
            packed, index, rows = [], 0, 16
        else:
            base = linear.ColumnParallelLinear(8, 16, bias=False, return_bias=False)
            packed, index, rows = [], 0, 16
        wrapper = FixedOverlayLinear(base, 2, torch.float32, packed)
        piece = wrapper.add_piece("fixed", torch.empty(2, 8), torch.empty(rows, 2), index)
    a = torch.arange(16, dtype=torch.float32).reshape(2, 8) / 16
    b = torch.arange(rows * 2, dtype=torch.float32).reshape(rows, 2) / 16
    if kind == "row":
        local_a, local_b = a[:, 4:8], b
        offset, width = 0, 16
    elif kind == "qkv":
        local_a, local_b = a, b[2:4]
        offset, width = 2, 6
    else:
        local_a, local_b = a, b[8:16]
        offset, width = (4, 12) if kind == "merged" else (0, 8)
    base.to_empty(device="cpu")
    base._cpu_skip_gemm_dispatch = True
    base.quant_method.process_weights_after_loading(base)
    piece.to_empty(device="cpu")
    with torch.no_grad():
        base.weight.zero_()
        piece.a.copy_(local_a)
        piece.b.copy_(local_b)
        piece.scale.fill_(1)
        wrapper.set_enabled("fixed", True)
        x = torch.arange(local_a.shape[1], dtype=torch.float32).unsqueeze(0)
        expected = torch.zeros(1, width)
        expected[:, offset : offset + local_b.shape[0]] = (x @ local_a.T) @ local_b.T
        torch.testing.assert_close(wrapper(x), expected)
        wrapper.set_enabled("fixed", False)
        torch.testing.assert_close(wrapper(x), torch.zeros_like(expected))


def test_canonical_names_remove_only_recorded_wrapper_depths():
    from vllm_omni.diffusion.weight_management.loader.overlay import canonical_name

    assert canonical_name("layer.base_layer.base_layer.weight", ("layer",)) == "layer.base_layer.weight"
    assert canonical_name("other.base_layer.weight", ("layer",)) == "other.base_layer.weight"
    assert canonical_name("layer.base_layer.base_layer.weight", ("layer",), {"layer": 2}) == "layer.weight"


def test_unified_fused_qkv_activation_uses_global_tp_rows(unified, tmp_path, monkeypatch):
    set_tp(monkeypatch, 3, 4)
    pipeline = nn.Module()
    pipeline.transformer = nn.Module()
    with set_current_vllm_config(VllmConfig()), torch.device("meta"):
        pipeline.transformer.proj = linear.QKVParallelLinear(8, 2, 4, 2, bias=False, return_bias=False)
    declare_components(pipeline, [ComponentDecl("dit", "dit", "transformer")])
    plan = OverlayPlan(pipeline, SimpleNamespace(max_lora_rank=8, lora_path=None, dtype=torch.float32))
    catalog = build_catalog(pipeline, overlay=plan)
    zero_base(pipeline.transformer.proj.base_layer)
    bind_slots(catalog)
    path, a, b = adapter(tmp_path, "qkv", 2, "proj", 8, 16)
    manager = LoRAManager(pipeline, torch.device("cpu"), torch.float32, catalog=catalog)
    try:
        manager.set_active_adapter(LoRARequest("qkv", 1, path))
        x = torch.arange(8, dtype=torch.float32).unsqueeze(0)
        local_b = torch.cat((b[6:8], b[10:12], b[14:16]))
        torch.testing.assert_close(pipeline.transformer.proj(x), (x @ a.T) @ local_b.T)
    finally:
        manager.close()


@pytest.mark.parametrize("name", ["proj", "transformer.proj"])
def test_distill_root_component(unified, tmp_path, monkeypatch, name):
    base = torch.arange(6.0).reshape(2, 3)
    save_file({"proj.weight": base}, tmp_path / "base.safetensors")
    path = tmp_path / "adapter.safetensors"
    a, b = torch.ones(1, 3), torch.ones(2, 1)
    save_file({f"{name}.lora_A.weight": a, f"{name}.lora_B.weight": b}, path)

    def construct():
        model = nn.Module()
        model.proj = nn.Linear(3, 2, bias=False)
        declare_components(model, [ComponentDecl("transformer", "dit", "")])
        declare_weights(model, sources=WeightSource(str(tmp_path), files=("base.safetensors",)))
        return model

    with closing(overlay_loader(tmp_path, monkeypatch, construct, rank=None)) as loader:
        loader.ctx.od_config.lora_path = str(path)
        loader.ctx.od_config.lora_backend = "distill"
        model, catalog = loader.build_structure()
        storage = Storage(loader.preflight(catalog, None).expected_manifest)
        loader.write(model, storage, Transaction(storage))
        loader.finalize(model, storage)
        torch.testing.assert_close(model.proj.weight, base + b @ a)


def test_kohya_numbered_encoder_fusion(unified, tmp_path, monkeypatch):
    base = torch.arange(6.0).reshape(2, 3)
    save_file({"proj.weight": base}, tmp_path / "base.safetensors")
    path = tmp_path / "adapter.safetensors"
    a, b = torch.ones(1, 3), torch.ones(2, 1)
    save_file({"lora_te2_proj.lora_down.weight": a, "lora_te2_proj.lora_up.weight": b}, path)

    def construct():
        model = nn.Module()
        for name in ("text_encoder", "text_encoder_2"):
            encoder = nn.Module()
            encoder.proj = nn.Linear(3, 2, bias=False)
            setattr(model, name, encoder)
            declare_weights(encoder, sources=WeightSource(str(tmp_path), files=("base.safetensors",)))
        return model

    with closing(overlay_loader(tmp_path, monkeypatch, construct, rank=None)) as loader:
        loader.ctx.od_config.lora_path = str(path)
        loader.ctx.od_config.lora_backend = "distill"
        model, catalog = loader.build_structure()
        storage = Storage(loader.preflight(catalog, None).expected_manifest)
        loader.write(model, storage, Transaction(storage))
        loader.finalize(model, storage)
        torch.testing.assert_close(model.text_encoder.proj.weight, base)
        torch.testing.assert_close(model.text_encoder_2.proj.weight, base + b @ a)

    single = nn.Module()
    single.text_encoder = model.text_encoder
    with pytest.raises(PreflightError, match="lora_te2_proj"):
        prepare_adapters(loader.ctx, single, build_catalog(single))
    torch.testing.assert_close(single.text_encoder.proj.weight, base)


def test_overlay_only_formats_cannot_be_silently_fused():
    pipeline = nn.Module()
    pipeline.transformer = nn.Module()
    pipeline.transformer.proj = nn.Linear(3, 4, device="meta")
    fixed = FixedAdapter("phase", AdapterLocation("unopened.safetensors", None, None, "ltx_phase"), ("proj",), "fuse")
    declare_components(pipeline, [ComponentDecl("dit", "dit", "transformer", fixed_adapters=(fixed,))])
    catalog = build_catalog(pipeline)
    context = replace(make_startup_context(), od_config=SimpleNamespace(lora_path=None))
    with pytest.raises(PreflightError, match="fixed overlay"):
        prepare_adapters(context, pipeline, catalog)


def test_startup_single_file_rank_uses_only_native_headers(tmp_path):
    from vllm_omni.diffusion.weight_management.loader.context import StructureContext

    path = tmp_path / "native.safetensors"
    save_file(
        {"transformer.first.lora_A": torch.ones(5, 3), "transformer.first.lora_B": torch.ones(4, 5)},
        path,
        metadata={"key_format": "minimax-h3-native"},
    )
    with StructureContext() as context:
        spec = dynamic_lora_spec(SimpleNamespace(lora_path=str(path), lora_backend="peft"))
        assert spec.slot_rank == 8 and not spec.from_flag
        assert spec.startup_adapter == str(path)
        context.check_violations()


def test_wrapped_quantized_outputs_keep_canonical_source_and_aliases(unified, tmp_path, monkeypatch):
    from tests.diffusion.weight_management.loader.test_quant import TinyMethod, tiny_specs
    from vllm_omni.diffusion.weight_management.loader.quant import register_quantization_method

    register_quantization_method(TinyMethod, tiny_specs)
    values = torch.arange(12, dtype=torch.float32).reshape(4, 3) * 2
    save_file({"first.weight": values}, tmp_path / "base.safetensors")

    def construct():
        pipeline = OverlayPipeline(tmp_path)
        pipeline.transformer.first.quant_method = TinyMethod()
        return pipeline

    with closing(overlay_loader(tmp_path, monkeypatch, construct)) as loader:
        model, catalog = loader.build_structure()
        parameter = model.transformer.first.base_layer.weight
        tensors = catalog.entries["dit"].tensors
        assert all(tensor.kind == "quant_output" and tensor.source == "declared:transformer" for tensor in tensors)
        assert {tensor.name for tensor in tensors} == {"transformer.first.weight", "transformer.first.weight_scale"}
        preflight = loader.preflight(catalog, None)
        storage = Storage(preflight.expected_manifest, {tensor.name for tensor in tensors})
        loader.write(model, storage, Transaction(storage))
        loader.finalize(model, storage)
        assert model.transformer.first is model.transformer.alias
        assert model.transformer.first.base_layer.weight is parameter
        torch.testing.assert_close(parameter, (values / 2).to(torch.int8).T)
        assert model.transformer.first.base_layer.processed


def test_prepare_abort_detaches_forwarded_base_parameter():
    from vllm_omni.diffusion.weight_management.offload.transaction import _detach

    pipeline = nn.Module()
    pipeline.transformer = nn.Module()
    with torch.device("meta"):
        pipeline.transformer.first = ReplicatedLinear(3, 4, bias=False, disable_tp=True)
    declare_components(pipeline, [ComponentDecl("dit", "dit", "transformer")])
    plan = OverlayPlan(pipeline, SimpleNamespace(max_lora_rank=8, lora_path=None, dtype=torch.float32))
    layer = pipeline.transformer.first
    layer.base_layer.to_empty(device="cpu")
    parameter = layer.base_layer.weight
    _detach(layer, "weight", torch.device("cpu"))
    assert layer.base_layer.weight is parameter
    assert parameter.numel() == 0
    assert plan.wrapped_layers == ("transformer.first",)


@pytest.mark.parametrize("owned", [(), ("a",), ("b",), ("scale",), ("b", "scale"), ("a", "b", "scale")])
def test_fixed_overlay_reads_only_owned_factors(owned):
    from vllm_omni.diffusion.weight_management.loader.adapters.types import AdapterEntry, LowRank, TensorRef

    pipeline = nn.Module()
    pipeline.transformer = nn.Linear(3, 4, bias=False)
    declare_components(pipeline, [ComponentDecl("dit", "dit", "transformer")])
    plan = OverlayPlan(pipeline, SimpleNamespace(max_lora_rank=None, lora_path=None, dtype=torch.float32))
    layer = FixedOverlayLinear(pipeline.transformer, 2, torch.float32, [])
    values = {"a": torch.arange(6.0).view(2, 3), "b": torch.arange(8.0).view(4, 2), "scale": torch.tensor(3)}
    piece = layer.add_piece("phase", values["a"], values["b"], 0)
    for name in owned:
        target = getattr(piece, name)
        setattr(piece, name, nn.Parameter(torch.empty_like(target, device="cpu"), requires_grad=False))

    def ref(name):
        tensor = values[name]
        return TensorRef(None, SimpleNamespace(name=name, shape=tensor.shape, dtype=tensor.dtype))

    term = LowRank(ref("a"), ref("b"), ref("scale"))
    entry = AdapterEntry("transformer.weight", (term,), (4, 3))
    plan.fixed_writes.append((layer, piece, (term, entry), 0))
    reads = []

    def read(reference, device):
        reads.append(reference.header.name)
        return values[reference.header.name].to(device)

    plan.write_fixed(SimpleNamespace(read_adapter=read))
    assert sorted(reads) == sorted(owned)
    for name, value in values.items():
        result = getattr(piece, name)
        if name in owned:
            torch.testing.assert_close(result, value / 2 if name == "scale" else value)
        else:
            assert result.is_meta


def test_fixed_overlay_respects_module_conversion_and_traversal():
    layer = FixedOverlayLinear(nn.Linear(3, 4, bias=False), 2, torch.float32, [])
    layer.add_piece("phase", torch.empty(2, 3), torch.empty(4, 2), 0)
    seen: list[nn.Module] = []
    layer.apply(seen.append)
    assert layer.fixed_overlays[0] in seen
    layer.to(dtype=torch.bfloat16)
    assert all(parameter.dtype == torch.bfloat16 for parameter in layer.parameters())

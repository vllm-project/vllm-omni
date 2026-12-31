# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Quantized native layers materialize directly into declared final storage."""

from dataclasses import replace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from vllm.model_executor.model_loader.weight_utils import default_weight_loader

from tests.diffusion.weight_management.fakes import make_startup_context
from tests.diffusion.weight_management.loader.test_reader import record_reads
from tests.diffusion.weight_management.loader.test_writer import ShardedPlan as QuantShardedPlan
from tests.diffusion.weight_management.loader.test_writer import Storage, Transaction, packed_loader
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.model_loader.construct import WeightSource, declare_weights
from vllm_omni.diffusion.weight_management.components import ComponentDecl, declare_components
from vllm_omni.diffusion.weight_management.errors import ConstructionError, WriteError
from vllm_omni.diffusion.weight_management.loader.loader import UnifiedLoader
from vllm_omni.diffusion.weight_management.loader.quant import (
    QuantizationSpec,
    QuantOutputSpec,
    register_quantization_method,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class TinyMethod:
    """A transparent reference transform with separate weight and scale outputs."""

    def __init__(self, scale=2):
        """Retain the transform option that must distinguish shared content."""
        self.scale = scale

    def process_weights_after_loading(self, layer):
        """Transpose a scaled integer weight and retain observable runtime state."""
        layer.weight.data = (layer.weight.detach() / self.scale).to(torch.int8).t()
        layer.register_parameter("weight_scale", nn.Parameter(torch.tensor([float(self.scale)]), requires_grad=False))
        layer.input_scale = None
        layer.processed = True


def tiny_specs(layer):
    """Declare the reference transform independently of payload values."""
    n, k = layer.weight.shape
    outputs = [
        QuantOutputSpec("weight", (k, n), torch.int8, (1, k)),
        QuantOutputSpec("weight_scale", (1,), torch.float32, (1,)),
    ]
    if getattr(layer, "bias", None) is not None:
        outputs.append(QuantOutputSpec("bias", tuple(layer.bias.shape), layer.bias.dtype, tuple(layer.bias.stride())))
    return QuantizationSpec(
        tuple(name for name, _ in layer.named_parameters(recurse=False)),
        tuple(outputs),
        identity=f"tiny-scale-{layer.quant_method.scale}-int8-v1",
    )


class QuantPipeline(nn.Module):
    """A native component using its parameter's original loader."""

    def __init__(self, root):
        """Declare one online layer and its ordinary checkpoint source."""
        super().__init__()
        self.part = nn.Module()
        self.part.weight = nn.Parameter(torch.empty(2, 3), requires_grad=False)
        self.part.weight.weight_loader = default_weight_loader
        self.part.quant_method = TinyMethod()
        declare_components(self, (ComponentDecl("dit", "dit", "part"),))
        declare_weights(self.part, sources=WeightSource(str(root), files=("model.safetensors",)))


@pytest.fixture
def quant_loader(tmp_path, monkeypatch, unified):
    """Build through public Loader while replacing only the native model factory."""
    register_quantization_method(TinyMethod, tiny_specs)
    config = OmniDiffusionConfig(model=str(tmp_path), dtype=torch.float32, enforce_eager=True)
    loader = UnifiedLoader(replace(make_startup_context(), od_config=config))
    monkeypatch.setattr(loader, "_construct", lambda: QuantPipeline(tmp_path))
    save_file({"weight": torch.tensor([[2.0, 4.0, 6.0], [8.0, 10.0, 12.0]])}, tmp_path / "model.safetensors")
    try:
        yield loader
    finally:
        loader.close()


def test_quantized_catalog_and_final_storage(quant_loader, monkeypatch):
    """Final catalog layouts exclude transient preweights and survive binding."""
    install_alias(quant_loader, monkeypatch, nn.Parameter)
    model, catalog = quant_loader.build_structure()
    tensors = {tensor.name: tensor for tensor in catalog.entries["dit"].tensors}
    assert tensors["part.weight"].kind == "quant_output"
    assert tensors["part.weight"].shape == (3, 2)
    assert tensors["part.weight"].dtype == torch.int8
    assert tensors["part.weight_scale"].shape == (1,)
    assert catalog.write_transient.quant_layer_bytes == 24
    assert model.part.weight.is_meta and model.part.weight.shape == (2, 3)
    preflight = quant_loader.preflight(catalog, None)
    (group,) = preflight.expected_manifest.write_groups
    assert group.tensors == ("part.weight", "part.weight_scale")
    storage = Storage(preflight.expected_manifest, set(tensors))
    original = model.part.weight
    quant_loader.write(model, storage, Transaction(storage))
    final = quant_loader.finalize(model, storage)
    assert model.part.weight is model.part.alias is original
    assert not original.requires_grad and original.marker == "preserved"
    assert final.live("part.alias")[0] is original
    assert model.part.processed and model.part.input_scale is None
    assert model.part.weight.stride() == (1, 3)
    assert torch.equal(model.part.weight, torch.tensor([[1, 4], [2, 5], [3, 6]], dtype=torch.int8))
    assert torch.equal(model.part.weight_scale, torch.tensor([2.0]))
    assert set(storage.notes) == set(tensors)
    assert final.live("part.weight")[0].data_ptr() == storage.views["part.weight"].data_ptr()


@pytest.mark.parametrize("mode", ["unfinished", "bypass", "bad_shape", "bad_dtype"])
def test_quantization_rejects_invalid_writes_and_restores_preweights(quant_loader, monkeypatch, mode):
    """Failed loading restores the original meta objects and removes new outputs."""
    if mode.startswith("bad_"):

        def process(method, layer):
            """Produce a deliberately invalid output after ordinary loading."""
            layer.weight.data = torch.ones(7) if mode == "bad_shape" else torch.ones(3, 2).t().t()
            layer.register_parameter("weight_scale", nn.Parameter(torch.ones(1), requires_grad=False))

        monkeypatch.setattr(TinyMethod, "process_weights_after_loading", process)
    model, catalog = quant_loader.build_structure()
    original = model.part.weight
    if mode == "unfinished":
        model.part.load_weights = lambda weights: None
    elif mode == "bypass":

        def bypass(weights):
            """Exercise a custom writer that ignores the intercepted parameter loader."""
            for _, tensor in weights:
                model.part.weight.data.copy_(tensor)

        model.part.load_weights = bypass
    preflight = quant_loader.preflight(catalog, None)
    storage = Storage(preflight.expected_manifest)
    message = "incomplete quantized" if mode == "unfinished" else "bypassed" if mode == "bypass" else "declared layout"
    with pytest.raises(WriteError, match=message):
        quant_loader.write(model, storage, Transaction(storage))
    assert model.part.weight is original and original.is_meta and original.shape == (2, 3)
    assert "weight_scale" not in model.part._parameters


def test_unknown_quantization_method_fails_during_construction(quant_loader, monkeypatch):
    """Unregistered methods cannot defer discovering final storage layouts."""
    original = quant_loader._construct

    def construct():
        """Install an unknown method on the otherwise ordinary native fixture."""
        model = original()
        model.part.quant_method = object()
        return model

    monkeypatch.setattr(quant_loader, "_construct", construct)
    with pytest.raises(ConstructionError, match="unregistered quantization"):
        quant_loader.build_structure()


def test_transform_options_separate_same_layout_shared_content(quant_loader, monkeypatch):
    """The same method and checkpoint with different transforms cannot share bytes."""
    from pathlib import Path

    _, catalog = quant_loader.build_structure()
    first = quant_loader.preflight(catalog, None)
    quant_loader.close()
    other = UnifiedLoader(quant_loader.ctx)

    def construct():
        """Keep the method and layouts fixed while changing one real transform option."""
        model = QuantPipeline(Path(other.ctx.od_config.model))
        model.part.quant_method = TinyMethod(scale=4)
        return model

    monkeypatch.setattr(other, "_construct", construct)
    try:
        _, other_catalog = other.build_structure()
        second = other.preflight(other_catalog, None)
        assert first.expected_manifest.digest() == second.expected_manifest.digest()
        assert first.content_identities != second.content_identities
    finally:
        other.close()


class InferenceParameter(nn.Parameter):
    """A plain parameter subclass with the standard constructor gradient default."""


def install_alias(quant_loader, monkeypatch, parameter_type):
    construct = quant_loader._construct

    def aliased():
        """Expose the same preweight through another registered slot."""
        model = construct()
        original = model.part.weight
        model.part.weight = parameter_type(original, requires_grad=False)
        model.part.weight.__dict__.update(original.__dict__)
        model.part.weight.marker = "preserved"
        model.part.alias = model.part.weight
        return model

    monkeypatch.setattr(quant_loader, "_construct", aliased)


class PackedPart(nn.Module):
    """Packed QKV inputs and a late bias use the model's actual loader signatures."""

    def __init__(self):
        """Declare two preweights whose total coverage triggers one transform."""
        super().__init__()
        self.weight = nn.Parameter(torch.empty(6, 3), requires_grad=False)
        self.bias = nn.Parameter(torch.empty(6), requires_grad=False)
        self.weight.weight_loader = packed_loader
        self.bias.weight_loader = default_weight_loader
        self.quant_method = TinyMethod()

    def load_weights(self, weights):
        """Load QKV first and bias last while retaining original lookup semantics."""
        for name, tensor in weights:
            if name == "z_bias":
                self.bias.weight_loader(self.bias, tensor)
            else:
                self.weight.weight_loader(self.weight, tensor, ("a_q", "b_k", "c_v").index(name))


class PackedPipeline(nn.Module):
    """One component with model-specific mappings into a registered quant layer."""

    def __init__(self, root):
        """Declare the original writer rather than converting checkpoint names in HWM."""
        super().__init__()
        self.part = PackedPart()
        declare_components(self, (ComponentDecl("dit", "dit", "part"),))
        declare_weights(self.part, sources=WeightSource(str(root), files=("model.safetensors",)))


def test_fused_preweights_wait_for_bias_and_preserve_original_loaders(quant_loader, monkeypatch):
    """All Q/K/V regions and the late bias complete before method processing."""
    from pathlib import Path

    root = Path(quant_loader.ctx.od_config.model)
    save_file(
        {
            "a_q": torch.full((2, 3), 2.0),
            "b_k": torch.full((2, 3), 4.0),
            "c_v": torch.full((2, 3), 6.0),
            "z_bias": torch.arange(6.0),
        },
        root / "model.safetensors",
    )
    monkeypatch.setattr(quant_loader, "_construct", lambda: PackedPipeline(root))
    process = TinyMethod.process_weights_after_loading
    observed = []

    def complete(method, layer):
        """Observe original-format preweights at the real method boundary."""
        assert torch.equal(layer.bias, torch.arange(6.0))
        observed.append(layer.weight.detach().clone())
        return process(method, layer)

    monkeypatch.setattr(TinyMethod, "process_weights_after_loading", complete)
    model, catalog = quant_loader.build_structure()
    preflight = quant_loader.preflight(catalog, None)
    storage = Storage(preflight.expected_manifest)
    quant_loader.write(model, storage, Transaction(storage))
    quant_loader.finalize(model, storage)
    assert len(observed) == 1
    assert torch.equal(observed[0][:, 0], torch.tensor([2.0, 2.0, 4.0, 4.0, 6.0, 6.0]))
    assert torch.equal(model.part.weight[0], torch.tensor([1, 1, 2, 2, 3, 3], dtype=torch.int8))
    assert torch.equal(model.part.bias, torch.arange(6.0))


def test_loader_close_releases_quantized_module_references(quant_loader):
    """Retaining a closed Loader does not retain quantized model subtrees."""
    import gc
    import weakref

    model, catalog = quant_loader.build_structure()
    reference = weakref.ref(model.part)
    quant_loader.preflight(catalog, None)
    quant_loader.close()
    del model
    gc.collect()
    assert reference() is None


@pytest.mark.parametrize("real_output", ["weight", "weight_scale", None])
def test_sharded_quant_outputs_read_if_any_target_is_real(quant_loader, monkeypatch, real_output):
    install_alias(quant_loader, monkeypatch, InferenceParameter)
    model, catalog = quant_loader.build_structure()
    original = model.part.weight
    names = ("part.weight", "part.weight_scale")
    preflight = quant_loader.preflight(catalog, QuantShardedPlan(names))
    storage = Storage(preflight.expected_manifest, set(names))
    for entry in preflight.expected_manifest.entries:
        if entry.name != f"part.{real_output}":
            storage.views[entry.name] = torch.empty_strided(entry.shape, entry.stride, dtype=entry.dtype, device="meta")
    reads = record_reads(monkeypatch, preflight.reader_state, lambda file, header, plan: header.name)
    process = TinyMethod.process_weights_after_loading
    processed = []

    def once(method, layer):
        processed.append(True)
        return process(method, layer)

    monkeypatch.setattr(TinyMethod, "process_weights_after_loading", once)
    quant_loader.write(model, storage, Transaction(storage))
    final = quant_loader.finalize(model, storage)
    assert reads == ([] if real_output is None else ["weight"])
    assert processed == [True]
    assert model.part.processed and model.part.input_scale is None
    assert model.part.weight is model.part.alias is original
    assert type(original) is InferenceParameter and not original.requires_grad
    assert original.marker == "preserved"
    assert final.live("part.alias")[0] is original
    expected = {
        "weight": torch.tensor([[1, 4], [2, 5], [3, 6]], dtype=torch.int8),
        "weight_scale": torch.tensor([2.0]),
    }
    for name, value in expected.items():
        actual = getattr(model.part, name)
        if name == real_output:
            assert torch.equal(actual, value)
        else:
            assert actual.is_meta
    assert set(storage.notes) == set(names) and len(storage.notes) == len(names)


@pytest.mark.parametrize("planned", [(), ("part.weight",), ("part.weight_scale",)])
def test_mixed_quant_outputs_require_complete_shard_plan(quant_loader, monkeypatch, planned):
    model, catalog = quant_loader.build_structure()
    plan = QuantShardedPlan(planned) if planned else None
    preflight = quant_loader.preflight(catalog, plan)
    storage = Storage(preflight.expected_manifest)
    entry = next(entry for entry in preflight.expected_manifest.entries if entry.name == "part.weight_scale")
    storage.views[entry.name] = torch.empty_strided(entry.shape, entry.stride, dtype=entry.dtype, device="meta")
    monkeypatch.setattr(preflight.reader_state, "_read", lambda *_: pytest.fail("invalid group read payload"))
    with pytest.raises(WriteError):
        quant_loader.write(model, storage, Transaction(storage))
    assert model.part.weight.is_meta and model.part.weight.shape == (2, 3)
    assert "weight_scale" not in model.part._parameters
    assert storage.notes == []


def test_mixed_sharded_quant_outputs_require_all_host_targets(quant_loader, monkeypatch):
    model, catalog = quant_loader.build_structure()
    names = ("part.weight", "part.weight_scale")
    preflight = quant_loader.preflight(catalog, QuantShardedPlan(names))
    storage = Storage(preflight.expected_manifest, {"part.weight_scale"})
    storage.views["part.weight_scale"] = torch.empty(1, device="meta")
    monkeypatch.setattr(preflight.reader_state, "_read", lambda *_: pytest.fail("invalid group read payload"))
    with pytest.raises(WriteError):
        quant_loader.write(model, storage, Transaction(storage))
    assert storage.notes == []

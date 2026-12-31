# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from tests.diffusion.weight_management.loader.test_reader import (
    context_for,
    make_part,
    native_reader,
    preflight_part,
    record_reads,
)
from vllm_omni.diffusion.model_loader.construct import WeightSource
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.diffusion.weight_management.components import ComponentDecl, declare_components
from vllm_omni.diffusion.weight_management.errors import PreflightError
from vllm_omni.diffusion.weight_management.loader.catalog import build_catalog
from vllm_omni.diffusion.weight_management.loader.context import StructureContext
from vllm_omni.diffusion.weight_management.loader.manifest import expected_manifest
from vllm_omni.diffusion.weight_management.loader.reader import NativeReader
from vllm_omni.diffusion.weight_management.loader.rules.types import Conversion, RuleTable

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_format_rename_transpose_then_fusion_then_tp(tmp_path, monkeypatch):
    class Transpose:
        def adapt(self, values):
            for name, value in values:
                yield name.replace("raw", "adapted"), value.t()

    monkeypatch.setattr(
        "vllm_omni.diffusion.weight_management.loader.checkpoint_formats.adapt_checkpoint",
        lambda adapter, values: dict(adapter.adapt(values)),
    )
    monkeypatch.setattr(DiffusersPipelineLoader, "_get_checkpoint_adapter", lambda *args: Transpose())
    original = torch.arange(12.0).reshape(3, 4)
    save_file({"raw": original}, tmp_path / "weights.safetensors")
    model, catalog, declaration = make_part((WeightSource(str(tmp_path)),), custom=True)
    declaration = replace(
        declaration,
        rules=RuleTable("torch.nn.Linear", 1, {}, conversions=(Conversion("rename", "weight", src="adapted"),)),
    )
    operation = SimpleNamespace(
        format=SimpleNamespace(
            name="difference",
            delta=lambda *args: torch.full((4, 3), 10.0),
            combine=lambda weight, delta, stage: weight + delta,
        ),
        entry=SimpleNamespace(terms=(object(),)),
    )
    adapters = SimpleNamespace(manifests=(), assignments=(), operations={"part.adapted": (operation,)})
    with StructureContext() as context:
        reader = NativeReader(context_for(tmp_path), context.trap, adapters=adapters)
        calls = record_reads(monkeypatch, reader, lambda file, header, plan: plan.meta.numel())
        preflight_part(reader, model, catalog, declaration)
        name, value = next(reader.iter_tensors("part"))
        assert name == "weight" and value.shape == (4, 3)
        view = value[1:3, :]
        torch.empty(view.shape, device="meta").copy_(view)
        assert calls == []
        target = torch.empty(view.shape)
        target.copy_(view)
        assert torch.equal(target, original.t()[1:3, :] + 10)
        assert calls == [6]


def test_unknown_format_driver_rejected_before_payload(tmp_path, monkeypatch):
    class Unknown:
        pass

    save_file({"weight": torch.ones(2, 2)}, tmp_path / "weights.safetensors")
    monkeypatch.setattr(DiffusersPipelineLoader, "_get_checkpoint_adapter", lambda *args: Unknown())
    model, catalog, declaration = make_part((WeightSource(str(tmp_path)),))
    with native_reader(tmp_path) as reader:
        monkeypatch.setattr(reader, "_read", lambda *args: pytest.fail("preflight read payload"))
        with pytest.raises(PreflightError, match="unsupported native checkpoint format driver"):
            preflight_part(reader, model, catalog, declaration)


def test_builtin_modelopt_fp8_dequantization_stays_lazy(tmp_path, monkeypatch):
    from torch import nn

    folder = tmp_path / "transformer"
    folder.mkdir()
    original = torch.arange(4.0).reshape(2, 2).to(torch.float8_e4m3fn)
    save_file(
        {
            "linear.weight": torch.zeros(2, 2).to(torch.float8_e4m3fn),
            "linear.weight_scale": torch.tensor(2.0),
            "other.weight": original,
            "other.weight_scale": torch.tensor(3.0),
        },
        folder / "a.safetensors",
    )
    save_file({"linear.weight": original}, folder / "b.safetensors")
    sources = tuple(
        WeightSource(str(tmp_path), files=(name,), subfolder="transformer")
        for name in ("a.safetensors", "b.safetensors")
    )
    model, catalog, declaration = make_part(sources, custom=True)
    target_model = nn.Module()
    target_model.linear = nn.Linear(2, 2, bias=False, device="meta")
    target_model.other = nn.Linear(2, 2, bias=False, device="meta")
    declaration = replace(declaration, module=target_model)
    ctx = context_for(tmp_path)
    quant = SimpleNamespace(get_name=lambda: "modelopt", is_checkpoint_fp8_serialized=True)
    resolved = []

    def resolve(name):
        resolved.append(name)
        return quant

    ctx.od_config.quantization_config = SimpleNamespace(resolve=resolve)
    with StructureContext() as context:
        reader = NativeReader(ctx, context.trap)
        reads = record_reads(monkeypatch, reader, lambda file, header, plan: f"{file.relative}:{header.key}")
        reader.prepare(
            model,
            catalog,
            {id(target_model): declaration},
            {"part": target_model},
            expected_manifest(catalog),
            bounded=True,
        )
        values = list(reader.iter_tensors("part"))
        assert [name for name, _ in values] == ["linear.weight", "other.weight"]
        assert all(value.dtype == torch.float32 for _, value in values)
        torch.empty(2, 2, device="meta").copy_(values[0][1])
        assert reads == []
        result = torch.empty(2, 2)
        result.copy_(values[0][1])
        assert torch.equal(result, original.float() * 2)
        assert sorted(reads) == ["a.safetensors:linear.weight_scale", "b.safetensors:linear.weight"]
        assert resolved == ["part", "part"]


def test_pipeline_checkpoint_adapter_does_not_transform_other_source_components(tmp_path, monkeypatch):
    from torch import nn

    class Transpose:
        def adapt(self, values):
            for name, value in values:
                yield name.replace(".raw", ".weight"), value.t()

    monkeypatch.setattr(
        "vllm_omni.diffusion.weight_management.loader.checkpoint_formats.adapt_checkpoint",
        lambda adapter, values: dict(adapter.adapt(values)),
    )
    monkeypatch.setattr(
        DiffusersPipelineLoader,
        "_get_checkpoint_adapter",
        lambda self, model, source, safe: Transpose() if source.prefix == "a." else None,
    )
    original = torch.arange(12.0).reshape(3, 4)
    for prefix in ("a", "b"):
        save_file({"raw": original}, tmp_path / f"{prefix}.safetensors")
    model = nn.Module()
    model.a, model.b = nn.Module(), nn.Module()
    model.a.weight = nn.Parameter(torch.empty((4, 3), device="meta"))
    model.b.raw = nn.Parameter(torch.empty((3, 4), device="meta"))
    declare_components(model, (ComponentDecl("dit", "dit", "a"), ComponentDecl("vae", "vae", "b")))
    model.weights_sources = tuple(
        SimpleNamespace(
            model_or_path=str(tmp_path / f"{prefix}.safetensors"),
            subfolder=None,
            revision=None,
            prefix=prefix + ".",
            allow_patterns_overrides=None,
            weight_name_patterns=None,
        )
        for prefix in ("a", "b")
    )
    catalog = build_catalog(model)
    with native_reader(tmp_path) as reader:
        reader.prepare(model, catalog, {}, {"a": model.a, "b": model.b}, expected_manifest(catalog))
        values = dict(reader.iter_tensors(pipeline=True))
        assert set(values) == {"a.weight", "b.raw"}
        for name, expected in (("a.weight", original.t()), ("b.raw", original)):
            target = torch.empty(expected.shape)
            target.copy_(values[name])
            assert torch.equal(target, expected)

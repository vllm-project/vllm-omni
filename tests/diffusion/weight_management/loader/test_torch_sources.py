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
from tests.diffusion.weight_management.loader.test_writer import Storage, Transaction
from vllm_omni.diffusion.model_loader.construct import BufferSource, WeightSource, declare_weights, inspect_checkpoint
from vllm_omni.diffusion.weight_management.components import ComponentDecl, declare_components
from vllm_omni.diffusion.weight_management.errors import ConstructionError, LifecycleError, PreflightError, WriteError
from vllm_omni.diffusion.weight_management.loader.context import StructureContext
from vllm_omni.diffusion.weight_management.loader.loader import UnifiedLoader
from vllm_omni.diffusion.weight_management.loader.reader import NativeReader

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize("suffix", [".pt", ".pth", ".bin", ".checkpoint"])
def test_nested_torch_selected_views_and_meta_copies(tmp_path, monkeypatch, suffix):
    original = torch.arange(120.0).reshape(12, 10).t()
    path = tmp_path / ("weights" + suffix)
    torch.save({"generator": {"raw.weight": original}, "epoch": 1}, path)
    source = WeightSource(str(path), format="torch", nested_key="generator", strip_prefix="raw.")
    with StructureContext() as context:
        reader = NativeReader(context_for(tmp_path), context.trap)
        reader.streams = (reader.resolve("part", source),)
        calls = record_reads(monkeypatch, reader, lambda file, header, plan: plan.meta.numel())
        name, lazy = next(reader.iter_tensors("part"))
        assert name == "weight"
        selected = lazy.t()[2:8:2, 1:5].contiguous().to(torch.float16)
        torch.empty(selected.shape, dtype=selected.dtype, device="meta").copy_(selected)
        assert calls == []
        target = torch.empty(selected.shape, dtype=selected.dtype)
        target.copy_(selected)
        assert torch.equal(target, original.t()[2:8:2, 1:5].to(torch.float16))
        assert calls == [12]
        reader.close()
        with pytest.raises(LifecycleError, match="closed"):
            target.copy_(selected)
        context.check_violations()


@pytest.mark.parametrize("whole", [True, False])
def test_torch_buffer_selects_tensor_root_or_named_entry(tmp_path, whole):
    values = torch.arange(6, dtype=torch.int64).reshape(2, 3)
    path = tmp_path / "buffer.pth"
    torch.save(values if whole else {"saved": values}, path)
    source = BufferSource("table", str(path), path.name, key=None if whole else "saved", format="torch")
    with native_reader(tmp_path, source) as reader:
        name, lazy = next(reader.iter_tensors("part"))
        result = torch.empty_like(values)
        result.copy_(lazy)
        assert name == "table" and lazy.dtype == values.dtype
        assert torch.equal(result, values)


def test_old_torch_serialization_rejected_without_eager_retry(tmp_path, monkeypatch):
    path = tmp_path / "old.pt"
    torch.save({"weight": torch.ones(2, 2)}, path, _use_new_zipfile_serialization=False)
    calls = []
    load = torch.load

    def record(*args, **kwargs):
        calls.append(kwargs)
        return load(*args, **kwargs)

    with StructureContext() as context, monkeypatch.context() as patch:
        patch.setattr(torch, "load", record)
        with pytest.raises(PreflightError, match="mmap"):
            NativeReader(context_for(tmp_path), context.trap).resolve("part", WeightSource(str(path), format="torch"))
        assert len(calls) == 1
        assert all(call.get("mmap") is True and call.get("weights_only") is True for call in calls)


class UnsupportedTensor(torch.Tensor):
    pass


def test_tensor_subclass_rejected_during_metadata_before_materialization(tmp_path):
    path = tmp_path / "subclass.pt"
    torch.save({"weight": torch.ones(2, 2).as_subclass(UnsupportedTensor)}, path)
    with StructureContext() as context:
        with pytest.raises(PreflightError, match="UnsupportedTensor"):
            NativeReader(context_for(tmp_path), context.trap).resolve("part", WeightSource(str(path), format="torch"))


def test_torch_filters_can_exclude_unselected_training_mappings(tmp_path):
    path = tmp_path / "training.pt"
    torch.save({"weight": torch.ones(2, 2), "optimizer": {"momentum": torch.zeros(2, 2)}}, path)
    with native_reader(tmp_path) as reader:
        stream = reader.resolve("part", WeightSource(str(path), format="torch", include=("weight",)))
        assert [tensor.name for file in stream.files for tensor in file.tensors] == ["weight"]


@pytest.mark.parametrize("format", ["torch", "safetensors"])
def test_pipeline_file_detects_actual_container_despite_misleading_suffix(tmp_path, format):
    import json
    import struct

    path = tmp_path / ("weights.safetensors" if format == "torch" else "weights.bin")
    if format == "torch":
        torch.save({"weight": torch.ones(2, 2)}, path)
    else:
        header = json.dumps({"weight": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]}}).encode()
        path.write_bytes((128).to_bytes(8, "little") + header.ljust(128, b" ") + struct.pack("<4f", 1, 1, 1, 1))
    model, catalog, _ = make_part((), custom=True)
    model.weights_sources = (
        SimpleNamespace(
            model_or_path=str(path),
            subfolder=None,
            revision=None,
            prefix="part.",
            allow_patterns_overrides=None,
            weight_name_patterns=None,
        ),
    )
    with native_reader(tmp_path) as reader:
        preflight_part(reader, model, catalog)
        assert reader.streams[0].source.format == format
        _, value = next(reader.iter_tensors(pipeline=True))
        target = torch.empty(2, 2)
        target.copy_(value)
        assert torch.equal(target, torch.ones(2, 2))


@pytest.mark.parametrize("pipeline", [False, True])
def test_later_source_wins_once_before_writing(tmp_path, pipeline):
    save_file({"weight": torch.ones(2, 2)}, tmp_path / "a.safetensors")
    save_file({"weight": torch.full((2, 2), 7.0)}, tmp_path / "b.safetensors")
    sources = tuple(WeightSource(str(tmp_path), files=(name,)) for name in ("a.safetensors", "b.safetensors"))
    model, catalog, declaration = make_part(sources)
    with native_reader(tmp_path) as reader:
        preflight_part(reader, model, catalog, declaration)
        if pipeline:
            reader.streams = tuple(replace(stream, pipeline=True) for stream in reader.streams)
        values = list(reader.iter_tensors("part", pipeline=pipeline))
        assert len(values) == 1
        result = torch.empty(2, 2)
        result.copy_(values[0][1])
        assert torch.equal(result, torch.full((2, 2), 7.0))


def test_inspection_exposes_immutable_metadata_and_revalidates_construction(tmp_path, unified):
    path = tmp_path / "weights.pth"
    torch.save({"model": {"weight": torch.ones(2, 2)}}, path)
    with StructureContext() as context:
        with pytest.raises(ConstructionError, match="weights_only"):
            inspect_checkpoint(path, weights_only=False)
        root = inspect_checkpoint(path)
        assert root.mapping_keys == ("model",) and not root.is_tensor
        metadata = inspect_checkpoint(str(path), format="torch", nested_key="model")
        assert metadata.tensors["weight"].shape == (2, 2)
        assert metadata.tensors["weight"].dtype == torch.float32
        with pytest.raises(TypeError):
            metadata.tensors["new"] = metadata.tensors["weight"]
        context.seal()
        with pytest.raises(LifecycleError):
            inspect_checkpoint(path)
        torch.save({"model": {"weight": torch.ones(3, 3)}}, path)
        reader = NativeReader(context_for(tmp_path), context.trap)
        with pytest.raises(PreflightError, match="changed.*construction"):
            reader.resolve("part", WeightSource(str(path), format="torch", nested_key="model"))
    assert not context.checkpoint_metadata


@pytest.mark.parametrize("value", [torch.ones(2), {"wrong": torch.ones(2)}, {"model": 3}])
def test_missing_or_nonmapping_nested_selection_fails(tmp_path, value):
    path = tmp_path / "invalid.bin"
    torch.save(value, path)
    with StructureContext() as context:
        with pytest.raises(PreflightError, match="nested_key"):
            NativeReader(context_for(tmp_path), context.trap).resolve(
                "part", WeightSource(str(path), format="torch", nested_key="model")
            )


def test_model_relative_file_uses_model_directory_instead_of_cwd(tmp_path, monkeypatch):
    model_path = tmp_path / "model"
    model_path.mkdir()
    path = model_path / "weights.pt"
    torch.save({"weight": torch.ones(2, 2)}, path)
    monkeypatch.chdir(tmp_path)
    with StructureContext() as context:
        reader = NativeReader(context_for(model_path), context.trap)
        stream = reader.resolve("part", WeightSource("weights.pt", format="torch"))
        assert stream.files[0].path == str(path)


@pytest.mark.parametrize("mismatch", [False, True])
@pytest.mark.usefixtures("unified")
def test_torch_buffer_through_actual_writer_preserves_configured_metadata(tmp_path, monkeypatch, mismatch):
    from torch import nn

    torch.save({"weight": torch.tensor([9.0])}, tmp_path / "weight.pt")
    values = torch.arange(6, dtype=torch.float32 if mismatch else torch.int64).reshape(2, 3)
    torch.save(values, tmp_path / "lookup.pth")

    class Pipeline(nn.Module):
        def __init__(self):
            super().__init__()
            self.part = nn.Module()
            self.part.weight = nn.Parameter(torch.empty(1))
            self.part.register_buffer("lookup", torch.empty((2, 3), dtype=torch.int64, device="meta"), persistent=False)
            declare_components(self, (ComponentDecl("dit", "dit", "part"),))
            declare_weights(
                self.part,
                sources=(
                    WeightSource(str(tmp_path / "weight.pt"), format="torch"),
                    BufferSource("lookup", str(tmp_path), "lookup.pth", format="torch"),
                ),
            )

    loader = UnifiedLoader(context_for(tmp_path))
    monkeypatch.setattr(loader, "_construct", Pipeline)
    try:
        model, catalog = loader.build_structure()
        preflight = loader.preflight(catalog, None)
        storage = Storage(preflight.expected_manifest)
        transaction = Transaction(storage)
        if mismatch:
            with pytest.raises(WriteError, match="buffer.*dtype"):
                loader.write(model, storage, transaction)
            assert model.part.weight.is_meta and storage.notes == []
        else:
            loader.write(model, storage, transaction)
            loader.finalize(model, storage)
            assert torch.equal(model.part.lookup, values)
            assert model.part.lookup.dtype == torch.int64
            assert "lookup" in model.part._non_persistent_buffers_set
            assert torch.equal(model.part.weight, torch.tensor([9.0]))
    finally:
        loader.close()

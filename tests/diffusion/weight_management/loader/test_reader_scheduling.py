# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import logging
import threading
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from vllm.config.load import LoadConfig

from tests.diffusion.weight_management.loader.test_reader import (
    context_for,
    make_part,
)
from vllm_omni.diffusion.model_loader.construct import WeightSource
from vllm_omni.diffusion.weight_management.components import ComponentDecl, declare_components
from vllm_omni.diffusion.weight_management.loader.catalog import build_catalog
from vllm_omni.diffusion.weight_management.loader.context import StructureContext
from vllm_omni.diffusion.weight_management.loader.manifest import expected_manifest
from vllm_omni.diffusion.weight_management.loader.reader import NativeReader

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize("mode", ["ordinary", "bounded", "quant", "filtered", "torchao", "torch"])
def test_only_eligible_reads_use_configured_workers(tmp_path, monkeypatch, mode):
    values = {"weight": torch.ones(2, 2)}
    if mode == "torch":
        torch.save(values, tmp_path / "weights.pt")
    else:
        save_file(values, tmp_path / "weights.safetensors")
    source = WeightSource(
        str(tmp_path),
        format="torch" if mode == "torch" else "safetensors",
        include=("weight",) if mode == "filtered" else (),
    )
    model, catalog, declaration = make_part((source,))
    ctx = context_for(tmp_path)
    ctx.od_config.enable_multithread_weight_load = True
    ctx.od_config.num_weight_load_threads = 2
    ctx = replace(
        ctx,
        vllm_config=SimpleNamespace(
            load_config=LoadConfig(safetensors_load_strategy="torchao" if mode == "torchao" else "lazy")
        ),
    )
    with StructureContext() as context:
        reader = NativeReader(ctx, context.trap)
        calls = []
        read = reader._read_sync

        def record(*args):
            calls.append(threading.current_thread().name)
            return read(*args)

        monkeypatch.setattr(reader, "_read_sync", record)
        reader.prepare(
            model,
            catalog,
            {id(model.part): declaration},
            {"part": model.part},
            expected_manifest(catalog),
            {"dit": ["online"]} if mode == "quant" else None,
            bounded=mode == "bounded",
        )
        _, value = next(reader.iter_tensors("part"))
        torch.empty(2, 2, device="meta").copy_(value)
        assert calls == []
        result = torch.empty(2, 2)
        result.copy_(value)
        assert torch.equal(result, values["weight"])
        assert (calls[0] != threading.current_thread().name) == (mode == "ordinary")
        reader.close()


def test_declared_torch_format_uses_pt_index_and_actual_load_config(tmp_path):
    import json

    torch.save({"weight": torch.ones(2, 2)}, tmp_path / "part.pth")
    torch.save({"ignored": torch.zeros(1)}, tmp_path / "extra.bin")
    (tmp_path / "pytorch_model.bin.index.json").write_text(json.dumps({"weight_map": {"weight": "part.pth"}}))
    load_config = LoadConfig(download_dir=str(tmp_path / "cache"), ignore_patterns=["*.unused"])
    ctx = replace(context_for(tmp_path), vllm_config=SimpleNamespace(load_config=load_config))
    with StructureContext() as context:
        reader = NativeReader(ctx, context.trap)
        stream = reader.resolve("part", WeightSource(str(tmp_path), format="torch"))
        assert reader._resolution_loader().load_config is load_config
        assert [file.relative for file in stream.files] == ["part.pth"]


def test_mixed_pipeline_keeps_quant_reads_synchronous_and_attributes_component_bytes(tmp_path, monkeypatch, caplog):
    from torch import nn

    path = tmp_path / "shared.safetensors"
    save_file({"a.weight": torch.ones(2, 2), "b.weight": torch.full((2, 2), 2.0)}, path)
    model = nn.Module()
    model.a = nn.Linear(2, 2, bias=False, device="meta")
    model.b = nn.Linear(2, 2, bias=False, device="meta")
    declare_components(model, (ComponentDecl("dit", "dit", "a"), ComponentDecl("vae", "vae", "b")))
    model.weights_sources = (
        SimpleNamespace(
            model_or_path=str(path),
            subfolder=None,
            revision=None,
            prefix="",
            allow_patterns_overrides=None,
            weight_name_patterns=None,
        ),
    )
    catalog = build_catalog(model)
    ctx = context_for(tmp_path)
    ctx.od_config.enable_multithread_weight_load = True
    ctx.od_config.num_weight_load_threads = 2
    with StructureContext() as context, caplog.at_level(logging.INFO):
        reader = NativeReader(ctx, context.trap)
        calls = {}
        read = reader._read_sync

        def record(file, header, plan):
            calls[header.name] = threading.current_thread().name
            return read(file, header, plan)

        monkeypatch.setattr(reader, "_read_sync", record)
        reader.prepare(
            model, catalog, {}, {"a": model.a, "b": model.b}, expected_manifest(catalog), {"dit": ["online"]}
        )
        values = dict(reader.iter_tensors(pipeline=True))
        for value in values.values():
            torch.empty(value.shape, device="meta").copy_(value)
        assert calls == {}
        for component in ("dit", "vae"):
            assert f"meta_materialized component={component} bytes=0" in caplog.text
        for value in values.values():
            assert value.to(device="meta").is_meta
        assert calls["a.weight"] == threading.current_thread().name
        assert calls["b.weight"] != threading.current_thread().name
        assert "meta_materialized component=dit bytes=16" in caplog.text
        assert "meta_materialized component=vae bytes=16" in caplog.text
        reader.close()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
from dataclasses import FrozenInstanceError, replace
from importlib.metadata import version
from pathlib import Path

import pytest
import torch
from diffusers import ModelMixin
from torch import nn
from vllm.utils.import_utils import resolve_obj_by_qualname

from tests.diffusion.weight_management.loader.test_reader import context_for
from tests.diffusion.weight_management.loader.test_writer import Storage, Transaction
from vllm_omni.diffusion.model_loader.construct import hf_component
from vllm_omni.diffusion.weight_management.components import ComponentDecl, declare_components
from vllm_omni.diffusion.weight_management.errors import ConstructionError
from vllm_omni.diffusion.weight_management.interfaces import WeightBackend
from vllm_omni.diffusion.weight_management.loader.loader import UnifiedLoader
from vllm_omni.diffusion.weight_management.loader.rules import TABLES, DtypeRule, resolve_table, validate_versions
from vllm_omni.diffusion.weight_management.loader.rules.execution import constructor_dtype
from vllm_omni.diffusion.weight_management.loader.rules.generate import draft
from vllm_omni.diffusion.weight_management.loader.rules.umt5_encoder import TABLE
from vllm_omni.diffusion.weight_management.startup import clear_process_weight_backend, set_process_weight_backend

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize("table", tuple(TABLES.values()), ids=tuple(TABLES))
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_checked_in_table_matches_pretrained(table, dtype, tmp_path, monkeypatch):
    if any(version(name) != expected for name, expected in table.validated_with.items()):
        with pytest.raises(ConstructionError, match="installed"):
            resolve_table(table.cls)
        return
    validate_versions(table)
    config_path = Path(__file__).parents[5] / "vllm_omni/diffusion/weight_management/loader/rules/configs"
    cls = resolve_obj_by_qualname(table.cls)
    config_data = json.loads((config_path / f"{table.cls}.json").read_text())
    torch.manual_seed(17)
    initial = cls.from_config(config_data) if issubclass(cls, ModelMixin) else cls(cls.config_class(**config_data))
    initial.save_pretrained(tmp_path)
    dtype_key = "torch_dtype" if issubclass(cls, ModelMixin) else "dtype"
    reference = cls.from_pretrained(tmp_path, **{dtype_key: dtype}).eval()
    owner = object()
    set_process_weight_backend(WeightBackend.UNIFIED, owner=owner)
    ctx = context_for(tmp_path)
    ctx.od_config.dtype = dtype
    loader = UnifiedLoader(ctx)

    def construct():
        pipeline = nn.Module()
        pipeline.encoder = hf_component(cls.from_pretrained, str(tmp_path), **{dtype_key: dtype})
        declare_components(pipeline, (ComponentDecl("encoder", "text_encoder", "encoder"),))
        return pipeline

    monkeypatch.setattr(loader, "_construct", construct)
    try:
        model, catalog = loader.build_structure()
        catalog.require_complete()
        preflight = loader.preflight(catalog, None)
        storage = Storage(preflight.expected_manifest, ())
        loader.write(model, storage, Transaction(storage))
        loader.finalize(model, storage)
        for getter in ("named_parameters", "named_buffers"):
            expected = dict(getattr(reference, getter)(remove_duplicate=False))
            actual = dict(getattr(model.encoder, getter)(remove_duplicate=False))
            assert actual.keys() == expected.keys()
            for name, tensor in expected.items():
                candidate = actual[name]
                assert (candidate.shape, candidate.dtype, candidate.stride()) == (
                    tensor.shape,
                    tensor.dtype,
                    tensor.stride(),
                )
                assert torch.equal(
                    candidate.detach().contiguous().reshape(-1).view(torch.uint8),
                    tensor.detach().contiguous().reshape(-1).view(torch.uint8),
                )
            for left in expected:
                for right in expected:
                    assert (actual[left] is actual[right]) == (expected[left] is expected[right])
    finally:
        loader.close()
        clear_process_weight_backend(owner=owner)


def test_table_content_identity_immutability_versions_and_draft():
    table = next(iter(TABLES.values()))
    if version("transformers") == table.validated_with["transformers"]:
        assert resolve_table(table.cls) is table
        assert resolve_table("vllm_omni.diffusion.weight_management.loader.rules.umt5_encoder.TABLE") is table
    with pytest.raises(FrozenInstanceError):
        table.version = 2
    with pytest.raises(TypeError):
        table.validated_with["transformers"] = "bad"
    assert replace(table, version=2).identity != table.identity
    assert replace(table, ignore_on_load=("unused",)).identity != table.identity
    with pytest.raises(ConstructionError, match="installed"):
        validate_versions(replace(table, validated_with={"transformers": "0.0.0"}))
    namespace: dict[str, object] = {}
    exec(draft(table.cls), namespace)
    with pytest.raises(ConstructionError, match="draft"):
        validate_versions(namespace["TABLE"])


def test_constructor_dtype_sources():
    assert constructor_dtype(TABLE, {}, torch.bfloat16) == torch.bfloat16
    with pytest.raises(ConstructionError, match="floating torch dtype"):
        constructor_dtype(TABLE, {}, "bfloat61")
    assert constructor_dtype(replace(TABLE, dtype=DtypeRule("fixed", torch.float64)), {}, None) == torch.float64
    assert (
        constructor_dtype(replace(TABLE, dtype=DtypeRule("config")), {"dtype": "float16"}, torch.float32)
        == torch.float16
    )

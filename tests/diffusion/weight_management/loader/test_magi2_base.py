# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exercise the released MAGI-2 layouts through unified checkpoint reads."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from tests.diffusion.models.magi2.test_magi2_model import _checkpoint_dir, _is_expert_bank, _oracle, _tiny_config
from tests.diffusion.weight_management.loader.test_reader import context_for
from tests.diffusion.weight_management.loader.test_writer import Storage, Transaction
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.diffusion.models.magi2 import modeling, text_encoder
from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup
from vllm_omni.diffusion.weight_management.components import ComponentDecl, declare_components
from vllm_omni.diffusion.weight_management.loader.loader import UnifiedLoader

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture
def load_native(tmp_path, monkeypatch, unified):
    ctx = context_for(tmp_path)
    ctx.od_config.dtype = torch.bfloat16
    loader = UnifiedLoader(ctx)
    reads = []

    def load(construct):
        monkeypatch.setattr(loader, "_construct", construct)
        model, catalog = loader.build_structure()
        catalog.require_complete()
        preflight = loader.preflight(catalog, None)
        reader = preflight.reader_state
        record_read = reader._record_read

        def record(file, header, layout):
            reads.append((header.key, layout.shape, layout.storage_offset()))
            record_read(file, header, layout)

        monkeypatch.setattr(reader, "_record_read", record)
        manifest = preflight.expected_manifest
        storage = Storage(manifest, {entry.name for entry in manifest.entries})
        loader.write(model, storage, Transaction(storage))
        loader.finalize(model, storage)
        return model, reads

    try:
        yield load
    finally:
        loader.close()


def test_magi2_base_reads_local_expert_rows(tmp_path, monkeypatch, load_native):
    tiny = _tiny_config()
    config = replace(tiny, num_heads_kv=8, moe=replace(tiny.moe, num_heads=16))
    oracle = _oracle(config)
    base = tmp_path / "base"
    base.mkdir()
    _checkpoint_dir(oracle, str(base))
    save_file({"mean": torch.zeros(1)}, base / "audio_latent_stats.safetensors")
    world, rank = 8, 5
    monkeypatch.setattr(modeling, "get_magi2_ulysses_group", lambda: Magi2ParallelGroup(None, world, rank))

    def construct():
        pipeline = nn.Module()
        pipeline.transformer = modeling.Magi2Transformer(config)
        pipeline.weights_sources = [
            DiffusersPipelineLoader.ComponentSource(str(tmp_path), "base", None, prefix="transformer.")
        ]
        pipeline.load_weights = pipeline.transformer.load_weights
        declare_components(pipeline, (ComponentDecl("transformer", "dit", "transformer"),))
        return pipeline

    model, reads = load_native(construct)
    expected = oracle.state_dict()
    actual = model.transformer.state_dict()
    assert actual.keys() == expected.keys()
    assert len(reads) == len(expected)
    for name, shape, offset in reads:
        value = expected[name]
        if _is_expert_bank(name):
            value = value.chunk(world)[rank]
        assert shape == value.shape
        assert offset == value.storage_offset()
        torch.testing.assert_close(actual[name], value, rtol=0, atol=0)


def test_magi2_base_loads_visual_and_truncated_language_model(tmp_path, monkeypatch, load_native):
    from transformers import AutoProcessor, Qwen3_5Config, Qwen3_5ForConditionalGeneration

    config_dir = Path(__file__).parents[4] / "vllm_omni/diffusion/weight_management/loader/rules/configs"
    config = Qwen3_5Config(**json.loads((config_dir / "transformers.Qwen3_5Model.json").read_text()))
    checkpoint = Qwen3_5ForConditionalGeneration(config)
    state = checkpoint.state_dict()
    state["mtp.fc.weight"] = torch.ones(1)
    checkpoint.save_pretrained(tmp_path, state_dict=state)
    monkeypatch.setattr(AutoProcessor, "from_pretrained", lambda *args, **kwargs: SimpleNamespace(chat_template="test"))
    monkeypatch.setattr(text_encoder, "NUM_DECODER_LAYERS", config.text_config.num_hidden_layers)
    monkeypatch.setattr(text_encoder, "FEATURE_DIM", config.text_config.hidden_size)
    monkeypatch.setattr(text_encoder, "FEATURE_LAYER", 0)
    reference = text_encoder.Magi2TextEncoder(str(tmp_path)).model.state_dict()

    def construct():
        pipeline = nn.Module()
        pipeline.encoder = text_encoder.Magi2TextEncoder(str(tmp_path))
        declare_components(pipeline, (ComponentDecl("encoder", "text_encoder", "encoder"),))
        return pipeline

    model, reads = load_native(construct)
    actual = model.encoder.model.state_dict()
    assert actual.keys() == reference.keys()
    assert {key for key, _, _ in reads} == {"model." + name for name in reference}
    for name, tensor in reference.items():
        torch.testing.assert_close(actual[name], tensor, rtol=0, atol=0)

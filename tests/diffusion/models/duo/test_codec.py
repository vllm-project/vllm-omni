# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json

import pytest
import torch
from diffusers import AutoencoderKLMiniMaxH3Audio

from vllm_omni.diffusion.models.duo.vae_bridge import load_codec

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_audio_statistics_do_not_shadow_diffusers_config(tmp_path, monkeypatch):
    config = dict(latent_channels=2, latents_mean=[1.0, 2.0], latents_std=[3.0, 4.0])
    path = tmp_path / "audio_vae"
    path.mkdir()
    (path / "config.json").write_text(json.dumps(config))
    model = AutoencoderKLMiniMaxH3Audio.__new__(AutoencoderKLMiniMaxH3Audio)
    torch.nn.Module.__init__(model)
    model.register_to_config(**config)
    monkeypatch.setattr(AutoencoderKLMiniMaxH3Audio, "from_pretrained", lambda path: model)

    loaded = load_codec("audio", tmp_path, trust_remote_code=False)

    assert loaded is model and loaded.config.latents_mean == config["latents_mean"]
    torch.testing.assert_close(loaded.duo_latents_mean, torch.tensor(config["latents_mean"]))
    torch.testing.assert_close(loaded.duo_latents_std, torch.tensor(config["latents_std"]))
    assert "duo_latents_mean" in dict(loaded.named_buffers())


def test_loaded_weight_names_survive_adapter_wrapping(monkeypatch):
    from vllm_omni.diffusion.models.duo import pipeline

    model = pipeline.DuoPipeline.__new__(pipeline.DuoPipeline)
    torch.nn.Module.__init__(model)
    model.transformer = torch.nn.Sequential(torch.nn.Linear(2, 2))
    model.options = dict(adapter_path="adapter.safetensors", adapter_modules=[])
    before = set(dict(model.named_parameters()))
    model.transformer.load_weights = lambda weights: {"0.weight", "0.bias"}

    def wrap(transformer, path, *, target_modules):
        transformer[0] = torch.nn.Sequential(transformer[0])

    monkeypatch.setattr(pipeline, "load_training_adapter", wrap)
    loaded = model.load_weights(iter(()))

    assert before <= loaded
    assert set(dict(model.named_parameters())) <= loaded

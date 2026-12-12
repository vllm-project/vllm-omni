# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Keep shared timestep precision independent of model projection weights."""

from contextlib import nullcontext

import pytest
import torch

from tests.diffusion.models.cosmos3.test_cosmos3_transformer import _tiny_cosmos3_config
from vllm_omni.diffusion.data import OmniDiffusionConfig, TransformerConfig
from vllm_omni.diffusion.models.cosmos3 import transformer_cosmos3

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.usefixtures("_single_rank_tensor_parallel")]


def make_model(monkeypatch, dtype, modality):
    monkeypatch.setattr(transformer_cosmos3, "_get_ulysses_state", lambda: (1, 0, None))
    config = _tiny_cosmos3_config(action_gen=modality == "action", max_action_dim=4, num_embodiment_domains=2)
    model = transformer_cosmos3.Cosmos3VFMTransformer(
        OmniDiffusionConfig(model=None, tf_model_config=TransformerConfig.from_dict(config), dtype=torch.float32),
        sound_gen=modality == "sound",
        sound_dim=3 if modality == "sound" else None,
        sound_latent_fps=20 if modality == "sound" else None,
    ).eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.uniform_(-0.25, 0.25)
    model.proj_in.to(dtype)
    if modality == "action":
        model.action_proj_in.to(dtype)
        model.action_modality_embed.data = model.action_modality_embed.data.to(dtype)
    if modality == "sound":
        model.audio_proj_in.to(dtype)
    return model


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("modality", ["video", "action", "sound"])
def test_projection_precision_does_not_change_latent_or_timestep_dtype(monkeypatch, dtype, modality):
    monkeypatch.delenv("COSMOS3_STRICT_PRECISION", raising=False)
    model = make_model(monkeypatch, dtype, modality)
    latents = torch.randn(1, 2, 1, 2, 2, dtype=torch.float32)
    timestep = torch.tensor([123.456], dtype=torch.float32)
    inputs = []
    model.proj_in.register_forward_pre_hook(lambda module, args: inputs.append(args[0].dtype))
    if modality == "action":
        model.action_proj_in.register_forward_pre_hook(lambda module, args: inputs.append(args[0].dtype))
    embeddings = []
    model.time_embedder.register_forward_hook(lambda module, args, result: embeddings.append(result.detach().clone()))
    with torch.autocast("cpu", dtype=dtype) if dtype != torch.float32 else nullcontext():
        prep = model._gen_preprocess(
            latents,
            timestep,
            torch.tensor([[1, 2]]),
            torch.ones(1, 2, dtype=torch.long),
            (1, 2, 2),
            action_latents=torch.randn(1, 16, 4) if modality == "action" else None,
            sound_latents=torch.randn(1, 3, 4) if modality == "sound" else None,
        )
    assert inputs == [torch.float32] * (2 if modality == "action" else 1)
    assert embeddings[0].dtype == prep.time_embed.dtype == torch.float32
    torch.testing.assert_close(prep.time_embed, embeddings[0], rtol=0, atol=0)
    assert latents.dtype == torch.float32


def test_forward_preserves_action_timesteps_after_request_preparation_refactor(monkeypatch):
    model = make_model(monkeypatch, torch.float32, "action")
    seen = []
    model.time_embedder.register_forward_pre_hook(lambda module, args: seen.append(args[0].detach().clone()))
    times = torch.linspace(0, 1000, 16).reshape(1, 16)
    with torch.inference_mode():
        result = model(
            hidden_states=torch.randn(1, 2, 1, 2, 2),
            timestep=torch.tensor([500.0]),
            text_ids=torch.tensor([[1, 2]]),
            text_mask=torch.ones(1, 2, dtype=torch.long),
            video_shape=(1, 2, 2),
            action_latents=torch.randn(1, 16, 4),
            action_timesteps=times,
        )
    assert len(seen) == 2
    torch.testing.assert_close(seen[1], times.flatten() * model.timestep_scale, rtol=0, atol=0)
    assert result[1].shape == (1, 16, 4)

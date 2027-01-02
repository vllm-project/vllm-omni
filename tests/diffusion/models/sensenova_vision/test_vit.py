# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU checks for the two-stage SenseNova SigLIP encoder."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from vllm_omni.model_executor.models.bagel.bagel import OmniBagelForConditionalGeneration
from vllm_omni.model_executor.models.sensenova_vision.sensenova_vision import (
    OmniSenseNovaVisionForConditionalGeneration,
)

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def vision(mocker):
    # Keep a real state dict and the same module paths as vLLM's SigLIP tower.
    tower = nn.Module()
    tower.embeddings = nn.Module()
    tower.embeddings.patch_embedding = nn.Conv2d(3, 8, kernel_size=2, stride=2)
    tower.encoder = nn.Module()
    tower.encoder.layers = nn.ModuleList([nn.Module(), nn.Module()])
    for layer in tower.encoder.layers:
        layer.self_attn = nn.Module()
        layer.self_attn.num_heads_per_partition = 2
        layer.self_attn.attn = nn.Identity()

    def init(model, **kwargs):
        nn.Module.__init__(model)
        model.vit_model = nn.Module()
        model.vit_model.vision_model = tower

    mocker.patch.object(OmniBagelForConditionalGeneration, "__init__", init)
    config = SimpleNamespace(model_config=SimpleNamespace(hf_config=SimpleNamespace(llm_config=SimpleNamespace())))
    checkpoint = tower.state_dict()
    model = OmniSenseNovaVisionForConditionalGeneration(vllm_config=config)
    model.vit_model.vision_model.load_state_dict(checkpoint, strict=True)
    return model.vit_model.vision_model


def test_linear_patch_order_and_checkpoint_layout(vision, mocker):
    projection = vision.embeddings.patch_embedding
    pixels = torch.arange(2 * 3 * 6 * 10, dtype=torch.float32).reshape(2, 3, 6, 10)
    patches = F.unfold(pixels, kernel_size=2, stride=2).transpose(1, 2)
    expected = F.linear(patches, projection.weight.flatten(1), projection.bias)
    linear = mocker.spy(F, "linear")
    output = projection(pixels)
    linear.assert_called_once()
    assert output.shape == (2, 8, 3, 5)
    torch.testing.assert_close(output.flatten(2).transpose(1, 2), expected)


def test_vision_attention_matches_single_stage_mask(vision, mocker):
    q, k, v = torch.randn(2, 15, 24, generator=torch.Generator().manual_seed(0)).chunk(3, dim=-1)
    heads = [x.reshape(2, 15, 2, 4).transpose(1, 2) for x in (q, k, v)]
    expected = F.scaled_dot_product_attention(*heads, attn_mask=torch.zeros(2, 1, 15, 15))
    sdpa = mocker.spy(F, "scaled_dot_product_attention")
    for layer in vision.encoder.layers:
        actual = layer.self_attn.attn(q, k, v)
        torch.testing.assert_close(actual, expected.transpose(1, 2).reshape(2, 15, 8))
        assert sdpa.call_args.kwargs["attn_mask"].numel() == 15

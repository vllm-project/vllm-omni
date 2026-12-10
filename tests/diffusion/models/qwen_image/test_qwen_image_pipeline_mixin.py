# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.models.qwen_image.pipeline_mixin import (
    QwenImagePipelineMixin,
    retrieve_latents,
)
from vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image import QwenImagePipeline
from vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image_edit import QwenImageEditPipeline
from vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image_edit_plus import QwenImageEditPlusPipeline
from vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image_layered import QwenImageLayeredPipeline
from vllm_omni.diffusion.models.qwen_image_21 import pipeline_qwen_image_21

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

PIPELINE_CLASSES = [
    QwenImagePipeline,
    QwenImageEditPipeline,
    QwenImageEditPlusPipeline,
    QwenImageLayeredPipeline,
]


class _FakeLatentDist:
    def mode(self) -> torch.Tensor:
        return torch.tensor([2.0])

    def sample(self, generator: torch.Generator | None = None) -> torch.Tensor:
        return torch.tensor([1.0]) if generator is None else torch.tensor([4.0])


class _FakeLatentDistOutput:
    def __init__(self) -> None:
        self.latent_dist = _FakeLatentDist()


class _FakeLatentsOutput:
    def __init__(self, latents: torch.Tensor) -> None:
        self.latents = latents


class _FakeEmptyOutput:
    pass


class _FakeVAEConfig:
    latents_mean = [1.0, 2.0]
    latents_std = [2.0, 4.0]


class _FakeVAE:
    config = _FakeVAEConfig()

    def encode(self, img: torch.Tensor) -> _FakeLatentsOutput:
        return _FakeLatentsOutput(img * 2.0)


def _make_stub_pipeline(pipeline_cls: type) -> QwenImagePipelineMixin:
    pipeline = object.__new__(pipeline_cls)
    nn.Module.__init__(pipeline)
    pipeline.vae_scale_factor = 8
    pipeline.tokenizer_max_length = 1024
    pipeline.latent_channels = 2
    return pipeline


@pytest.mark.parametrize("pipeline_cls", PIPELINE_CLASSES)
def test_qwen_image_pipelines_inherit_shared_mixin(pipeline_cls: type):
    assert issubclass(pipeline_cls, QwenImagePipelineMixin)
    assert pipeline_cls.check_inputs is QwenImagePipelineMixin.check_inputs
    assert pipeline_cls._extract_masked_hidden is QwenImagePipelineMixin._extract_masked_hidden
    assert pipeline_cls._encode_vae_image is QwenImagePipelineMixin._encode_vae_image


def test_qwen_image_21_reuses_shared_retrieve_latents():
    assert pipeline_qwen_image_21.retrieve_latents is retrieve_latents


def test_retrieve_latents_modes_and_error():
    gen = torch.Generator()
    assert retrieve_latents(_FakeLatentDistOutput(), sample_mode="argmax").item() == 2.0
    assert retrieve_latents(_FakeLatentDistOutput(), generator=gen, sample_mode="sample").item() == 4.0
    torch.testing.assert_close(retrieve_latents(_FakeLatentsOutput(torch.tensor([3.0]))), torch.tensor([3.0]))

    with pytest.raises(AttributeError, match="Could not access latents"):
        retrieve_latents(_FakeEmptyOutput())


@pytest.mark.parametrize("pipeline_cls", PIPELINE_CLASSES)
def test_check_inputs_validation_and_keyword_wiring(pipeline_cls: type):
    pipeline = _make_stub_pipeline(pipeline_cls)

    pipeline.check_inputs(prompt="a cat", height=64, width=64)
    pipeline.check_inputs(
        "a cat",
        64,
        64,
        negative_prompt="blurry",
        max_sequence_length=512,
    )

    with pytest.raises(ValueError, match="Cannot forward both `prompt`"):
        pipeline.check_inputs(prompt="a cat", height=64, width=64, prompt_embeds=torch.zeros(1, 2, 4))

    with pytest.raises(ValueError, match="Provide either `prompt` or `prompt_embeds`"):
        pipeline.check_inputs(prompt=None, height=64, width=64)

    with pytest.raises(ValueError, match="`prompt` has to be of type"):
        pipeline.check_inputs(prompt=123, height=64, width=64)

    with pytest.raises(ValueError, match="Cannot forward both `negative_prompt`"):
        pipeline.check_inputs(
            prompt="a cat",
            height=64,
            width=64,
            negative_prompt="bad",
            negative_prompt_embeds=torch.zeros(1, 2, 4),
        )

    with pytest.raises(ValueError, match="prompt_embeds_mask"):
        pipeline.check_inputs(prompt=None, height=64, width=64, prompt_embeds=torch.zeros(1, 2, 4))

    with pytest.raises(ValueError, match="negative_prompt_embeds_mask"):
        pipeline.check_inputs(
            prompt="a cat",
            height=64,
            width=64,
            negative_prompt_embeds=torch.zeros(1, 2, 4),
        )

    with pytest.raises(ValueError, match="max_sequence_length"):
        pipeline.check_inputs(prompt="a cat", height=64, width=64, max_sequence_length=2048)


def test_extract_masked_hidden_splits_valid_tokens():
    pipeline = _make_stub_pipeline(QwenImagePipeline)
    hidden = torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(2, 4, 3)
    mask = torch.tensor([[1, 1, 0, 0], [1, 0, 1, 1]])

    parts = pipeline._extract_masked_hidden(hidden, mask)

    assert len(parts) == 2
    torch.testing.assert_close(parts[0], hidden[0, :2])
    torch.testing.assert_close(parts[1], hidden[1, [0, 2, 3]])


def test_encode_vae_image_normalizes_single_and_list_generators():
    pipeline = _make_stub_pipeline(QwenImageEditPipeline)
    pipeline.vae = _FakeVAE()
    image = torch.tensor([[[[[2.0]]], [[[3.0]]]], [[[[4.0]]], [[[5.0]]]]])

    out_single = pipeline._encode_vae_image(image, generator=torch.Generator())
    out_list = pipeline._encode_vae_image(image, generator=[torch.Generator(), torch.Generator()])

    expected = torch.tensor([[[[[1.5]]], [[[1.0]]]], [[[[3.5]]], [[[2.0]]]]])
    torch.testing.assert_close(out_single, expected)
    torch.testing.assert_close(out_list, expected)

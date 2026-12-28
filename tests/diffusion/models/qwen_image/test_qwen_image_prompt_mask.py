# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image import QwenImagePipeline

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.mark.parametrize(("num_images", "rows"), [(1, [0, 1]), (2, [0, 0, 1, 1])])
def test_qwen_image_prompt_mask_order_with_cfg(num_images: int, rows: list[int]):
    pipeline: QwenImagePipeline = object.__new__(QwenImagePipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.device = torch.device("cpu")
    pipeline.tokenizer_max_length = 3
    pipeline.vae_scale_factor = 8
    pipeline.transformer = SimpleNamespace(in_channels=16, guidance_embeds=False)
    pipeline.check_cfg_parallel_validity = lambda *_: True
    pipeline.prepare_timesteps = lambda *_: (torch.tensor([1.0]), 1)

    positive = torch.tensor([[1.0, 0.0, 0.0], [2.0, 3.0, 4.0]])
    negative = torch.tensor([[5.0, 6.0, 0.0], [7.0, 0.0, 0.0]])
    context = pipeline._prepare_generation_context(
        prompt=None,
        negative_prompt=None,
        prompt_embeds=positive.unsqueeze(-1),
        prompt_embeds_mask=positive.ne(0),
        negative_prompt_embeds=negative.unsqueeze(-1),
        negative_prompt_embeds_mask=negative.ne(0),
        num_images_per_prompt=num_images,
        true_cfg_scale=4.0,
        guidance_scale=1.0,
        height=16,
        width=16,
        num_inference_steps=1,
        sigmas=None,
        generator=torch.Generator(),
        max_sequence_length=3,
    )

    assert context["do_true_cfg"]
    for key, values in (("prompt_embeds", positive), ("negative_prompt_embeds", negative)):
        expected = values[rows]
        torch.testing.assert_close(context[key], expected.unsqueeze(-1))
        torch.testing.assert_close(context[f"{key}_mask"], expected.ne(0))

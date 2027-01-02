# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU regression tests for HunyuanVideo 1.5 conditioning and denoising."""

import PIL.Image
import pytest
import torch
from diffusers import FlowMatchEulerDiscreteScheduler

from vllm_omni.diffusion.models.hunyuan_video import HunyuanVideo15I2VPipeline, HunyuanVideo15Pipeline
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.inputs.data import OmniDiffusionSamplingParams, OmniTextPrompt

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def _pipeline(cls, mocker):
    mocker.patch(
        "vllm_omni.diffusion.models.hunyuan_video.pipeline_hunyuan_video_1_5.current_omni_platform"
    ).is_available.return_value = False
    pipe = cls.__new__(cls)
    torch.nn.Module.__init__(pipe)
    pipe.device = torch.device("cpu")
    pipe.set_progress_bar_config(disable=True)
    pipe.num_channels_latents = 2
    pipe.vae_scale_factor_temporal = 4
    pipe.vae_scale_factor_spatial = 16
    pipe.vision_num_semantic_tokens = 3
    pipe.vision_states_dim = 4
    pipe.scheduler = FlowMatchEulerDiscreteScheduler()
    pipe.transformer = mocker.MagicMock(spec=["transformer_blocks"])
    pipe.transformer.transformer_blocks[0].norm1.linear.weight = torch.ones(1)

    def predict_text_value(hidden_states, encoder_hidden_states, **kwargs):
        return (torch.full_like(hidden_states[:, :2], encoder_hidden_states.item()),)

    pipe.transformer.side_effect = predict_text_value
    pipe.vae = mocker.MagicMock(dtype=torch.float32)
    pipe.vae.config.scaling_factor = 2.0
    pipe.vae.decode.side_effect = lambda x, return_dict: (x + 1,)
    pipe._get_mllm_prompt_embeds = mocker.MagicMock(
        side_effect=[(torch.ones(1, 1, 1), torch.ones(1, 1)), (torch.zeros(1, 1, 1), torch.ones(1, 1))]
    )
    pipe._get_byte5_prompt_embeds = mocker.MagicMock(return_value=(torch.zeros(1, 1, 1), torch.ones(1, 1)))
    return pipe


@pytest.mark.parametrize("cls", [HunyuanVideo15Pipeline, HunyuanVideo15I2VPipeline])
@pytest.mark.parametrize("guidance", [1.0, 6.0])
def test_forward_conditioning(cls, guidance, mocker):
    pipe = _pipeline(cls, mocker)
    pipe.use_meanflow = guidance == 1.0
    is_i2v = cls is HunyuanVideo15I2VPipeline
    prompt = OmniTextPrompt(prompt="a wave", negative_prompt="blur")
    if is_i2v:
        prompt["multi_modal_data"] = {"image": [PIL.Image.new("L", (48, 32), 7), PIL.Image.new("RGB", (48, 32))]}
        pipe._get_image_embeds = mocker.MagicMock(return_value=torch.ones(1, 3, 4))
        pipe._get_image_latents = mocker.MagicMock(return_value=torch.full((1, 2, 1, 2, 3), 5.0))

    params = OmniDiffusionSamplingParams(
        height=32,
        width=48,
        num_frames=5,
        num_inference_steps=2,
        guidance_scale=guidance,
        seed=42,
    )
    req = OmniDiffusionRequest(prompt=prompt, sampling_params=params, request_id="wave")
    output = pipe(DiffusionRequestBatch([req]), output_type="latent" if pipe.use_meanflow else "np").output

    expected = torch.randn((1, 2, 2, 2, 3), generator=torch.Generator().manual_seed(42))
    step_delta = -0.5 * guidance
    final = expected + step_delta + step_delta
    if pipe.use_meanflow:
        pipe.vae.decode.assert_not_called()
        assert torch.equal(output, final)
    else:
        pipe.vae.decode.assert_called_once()
        assert torch.equal(output, final / 2 + 1)
    assert pipe.num_timesteps == 2
    assert pipe.current_timestep is None
    if is_i2v:
        image = pipe._get_image_embeds.call_args.args[0]
        assert image.mode == "RGB" and image.getpixel((0, 0)) == (7, 7, 7)
        pipe._get_image_latents.assert_called_once_with(image, 32, 48, pipe.device)

    branches = 2 if guidance > 1.0 else 1
    assert pipe.transformer.call_count == 2 * branches
    for index, call in enumerate(pipe.transformer.call_args_list):
        inputs = call.kwargs
        latent, condition, mask = inputs["hidden_states"].split([2, 2, 1], dim=1)
        assert torch.equal(latent, expected + (index // branches) * step_delta)
        assert (condition[:, :, 0] == (5 if is_i2v else 0)).all()
        assert (mask[:, :, 0] == int(is_i2v)).all()
        assert not condition[:, :, 1:].any() and not mask[:, :, 1:].any()
        assert (inputs["image_embeds"] == int(is_i2v)).all()
        assert inputs["encoder_hidden_states"].item() == (index % branches == 0)
        if pipe.use_meanflow:
            assert inputs["timestep_r"].item() == (500 if index == 0 else 0)
        else:
            assert inputs["timestep_r"] is None


@pytest.mark.parametrize("cls", [HunyuanVideo15Pipeline, HunyuanVideo15I2VPipeline])
def test_forward_validates_inputs_before_encoding(cls, mocker):
    pipe = _pipeline(cls, mocker)
    requests = [
        OmniDiffusionRequest(prompt=text, sampling_params=OmniDiffusionSamplingParams(seed=42), request_id=text)
        for text in ("one", "two")
    ]
    with pytest.raises(ValueError, match="Prompt is required"):
        pipe(DiffusionRequestBatch([]))
    with pytest.raises(ValueError, match="single prompt"):
        pipe(DiffusionRequestBatch(requests))
    if cls is HunyuanVideo15I2VPipeline:
        with pytest.raises(ValueError, match="Image is required"):
            pipe(DiffusionRequestBatch(requests[:1]))
    pipe._get_mllm_prompt_embeds.assert_not_called()

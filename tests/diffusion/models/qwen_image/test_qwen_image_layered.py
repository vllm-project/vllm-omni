# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
import torch
from diffusers.image_processor import VaeImageProcessor
from diffusers.schedulers.scheduling_flow_match_euler_discrete import FlowMatchEulerDiscreteScheduler
from pytest_mock import MockerFixture
from torch import nn

from vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image_layered import QwenImageLayeredPipeline
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.mark.parametrize("output_type", [None, "latent"], ids=["default", "latent"])
def test_qwen_image_layered_forward_output_type(mocker: MockerFixture, output_type: str | None) -> None:
    pipeline = QwenImageLayeredPipeline.__new__(QwenImageLayeredPipeline)
    nn.Module.__init__(pipeline)
    pipeline.device = torch.device("cpu")
    pipeline.vae_scale_factor = 8
    pipeline.latent_channels = 1
    pipeline.tokenizer_max_length = 1024
    pipeline.scheduler = FlowMatchEulerDiscreteScheduler()
    pipeline.transformer = SimpleNamespace(in_channels=4, guidance_embeds=False)
    pipeline.text_encoder = SimpleNamespace(dtype=torch.float32)
    decode = mocker.Mock(return_value=(torch.zeros(2, 4, 1, 16, 16),))
    pipeline.vae = SimpleNamespace(
        dtype=torch.float32,
        config=SimpleNamespace(z_dim=1, latents_mean=[0.0], latents_std=[1.0]),
        decode=decode,
    )
    pipeline.image_processor = VaeImageProcessor(vae_scale_factor=16)

    denoised = torch.arange(12, dtype=torch.float32).reshape(1, 3, 4)
    mocker.patch.object(pipeline, "check_cfg_parallel_validity", return_value=True)
    mocker.patch.object(pipeline, "encode_prompt", return_value=(torch.zeros(1, 2, 4), None))
    mocker.patch.object(pipeline, "diffuse", return_value=denoised)
    request = OmniDiffusionRequest(
        request_id="qwen-image-layered-output",
        prompt={
            "prompt": "separate the foreground and background",
            "additional_information": {
                "preprocessed_image": torch.zeros(1, 1, 1, 2, 2),
                "calculated_height": 16,
                "calculated_width": 16,
            },
        },
        sampling_params=OmniDiffusionSamplingParams(
            height=16,
            width=16,
            layers=2,
            num_inference_steps=1,
            true_cfg_scale=1.0,
            latents=torch.zeros_like(denoised),
            output_type=output_type,
        ),
    )

    result = pipeline.forward(DiffusionRequestBatch([request]))

    if output_type == "latent":
        assert result.output is denoised
        decode.assert_not_called()
    else:
        decode.assert_called_once()
        (layers,) = result.output
        assert len(layers) == 2
        assert all(layer.mode == "RGBA" and layer.size == (16, 16) for layer in layers)

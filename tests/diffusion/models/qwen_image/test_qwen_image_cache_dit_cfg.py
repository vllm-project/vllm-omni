# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import inspect
from unittest.mock import patch

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.models.qwen_image.cfg_parallel import QwenImageCFGParallelMixin
from vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image import QwenImagePipeline
from vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image_edit import QwenImageEditPipeline
from vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image_edit_plus import QwenImageEditPlusPipeline
from vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image_layered import QwenImageLayeredPipeline
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


class _Transformer(nn.Module):
    in_channels = 64
    guidance_embeds = False


class _StopBeforeDenoisingError(Exception):
    pass


def _additional_information(pipeline_class: type) -> dict:
    image = torch.zeros(1, 3, 32, 32)
    if pipeline_class is QwenImagePipeline:
        return {}
    if pipeline_class is QwenImageEditPlusPipeline:
        return {
            "condition_images": [image],
            "vae_images": [image],
            "vae_image_sizes": [(32, 32)],
            "calculated_height": 32,
            "calculated_width": 32,
        }
    return {
        "prompt_image": image,
        "preprocessed_image": image,
        "calculated_height": 32,
        "calculated_width": 32,
    }


def _pipeline(pipeline_class: type) -> nn.Module:
    pipeline: nn.Module = object.__new__(pipeline_class)
    nn.Module.__init__(pipeline)
    pipeline.transformer = _Transformer()
    pipeline.text_encoder = nn.Module()
    pipeline.text_encoder.dtype = torch.float32
    pipeline.device = torch.device("cpu")
    pipeline.vae_scale_factor = 8
    pipeline.default_sample_size = 4
    pipeline._attention_kwargs = None
    pipeline.check_inputs = lambda *args, **kwargs: None
    pipeline.check_cfg_parallel_validity = lambda *args, **kwargs: None
    pipeline.encode_prompt = lambda *args, **kwargs: (torch.zeros(1, 4, 8), torch.ones(1, 4, dtype=torch.bool))
    latents = torch.zeros(1, 4, 64)
    if pipeline_class is QwenImagePipeline:
        pipeline.prepare_latents = lambda *args, **kwargs: latents
    else:
        pipeline.prepare_latents = lambda *args, **kwargs: (latents, latents)
    pipeline.prepare_timesteps = lambda *args, **kwargs: (torch.tensor([1.0, 0.5]), 2)
    pipeline.scheduler = None
    return pipeline


def _request(pipeline_class: type, negative_prompt: str | None) -> DiffusionRequestBatch:
    return DiffusionRequestBatch(
        requests=[
            OmniDiffusionRequest(
                prompt={
                    "prompt": "a cat",
                    "negative_prompt": negative_prompt,
                    "additional_information": _additional_information(pipeline_class),
                },
                sampling_params=OmniDiffusionSamplingParams(
                    height=32, width=32, num_inference_steps=2, true_cfg_scale=4.0, seed=0
                ),
                request_id="request-0",
            )
        ]
    )


@pytest.mark.parametrize(
    "pipeline_class",
    [QwenImagePipeline, QwenImageEditPipeline, QwenImageEditPlusPipeline, QwenImageLayeredPipeline],
)
def test_each_request_sets_cache_dit_separate_cfg(pipeline_class: type):
    pipeline = _pipeline(pipeline_class)
    diffuse_signature = inspect.signature(QwenImageCFGParallelMixin.diffuse)
    denoising_cfg: list[bool] = []

    def stop(*args, **kwargs):
        denoising_cfg.append(diffuse_signature.bind(pipeline, *args, **kwargs).arguments["do_true_cfg"])
        raise _StopBeforeDenoisingError

    pipeline.diffuse = stop

    with (
        patch("vllm_omni.diffusion.cache.cachedit.backend.BlockAdapter.is_cached", return_value=True),
        patch("vllm_omni.diffusion.cache.cachedit.backend.cache_dit.refresh_context") as refresh_context,
        patch(f"{pipeline_class.__module__}.retrieve_timesteps", return_value=(torch.tensor([1.0, 0.5]), 2)),
    ):
        for negative_prompt in (" ", None, " "):
            with pytest.raises(_StopBeforeDenoisingError):
                pipeline.forward(_request(pipeline_class, negative_prompt))

    assert all(call.args == (pipeline.transformer,) for call in refresh_context.call_args_list)
    cache_cfg = [call.kwargs["cache_config"].enable_separate_cfg for call in refresh_context.call_args_list]
    assert cache_cfg == denoising_cfg == [True, False, True]

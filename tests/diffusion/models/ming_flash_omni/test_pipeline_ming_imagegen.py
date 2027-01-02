# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch

from vllm_omni.diffusion.cache.prompt_embed_cache import install_prompt_embed_cache
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.models.ming_flash_omni.pipeline_ming_imagegen import (
    MingImagePipeline,
)
from vllm_omni.diffusion.models.ming_image.pipeline import MingImageDiffusionPipeline

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

_MODULE = "vllm_omni.diffusion.models.ming_flash_omni.pipeline_ming_imagegen"


@pytest.mark.parametrize(
    "cache_config",
    [
        pytest.param({}, id="default-coefficients"),
        pytest.param(
            {"coefficients": [1.0, -0.5, 0.1, -0.01, 0.001]},
            id="custom-coefficients",
        ),
    ],
)
def test_constructor_rejects_teacache_before_model_download(mocker, cache_config):
    download_weights = mocker.patch(f"{_MODULE}.download_weights_from_hf_specific")
    od_config = OmniDiffusionConfig(
        model="remote-ming-model",
        cache_backend="tea_cache",
        cache_config=cache_config,
    )

    with pytest.raises(
        NotImplementedError,
        match="TeaCache is not supported by MingImagePipeline",
    ):
        MingImagePipeline(od_config=od_config)

    download_weights.assert_not_called()


@pytest.mark.parametrize("pipeline_cls", [MingImagePipeline, MingImageDiffusionPipeline])
def test_prompt_cache_preserves_request_conditioning(pipeline_cls):
    pipeline = pipeline_cls.__new__(pipeline_cls)
    torch.nn.Module.__init__(pipeline)
    cache = install_prompt_embed_cache(pipeline)

    for value in (1.0, 2.0):
        pipeline._pending_prompt_embeds = [torch.tensor([value])]
        pipeline._pending_negative_prompt_embeds = [torch.tensor([-value])]
        positive, negative = pipeline.encode_prompt(
            prompt=[""],
            negative_prompt=None,
            do_classifier_free_guidance=True,
            prompt_embeds=None,
            negative_prompt_embeds=None,
            device=torch.device("cpu"),
            max_sequence_length=512,
        )
        assert (positive[0].item(), negative[0].item()) == (value, -value)
        pipeline._pending_prompt_embeds = None
        pipeline._pending_negative_prompt_embeds = None

    assert cache is None
    assert "encode_prompt" not in vars(pipeline)

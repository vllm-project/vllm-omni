# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest

from vllm_omni.diffusion.models.sdxl.pipeline_sdxl import StableDiffusionXLPipeline

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def _pipeline() -> StableDiffusionXLPipeline:
    return StableDiffusionXLPipeline.__new__(StableDiffusionXLPipeline)


def test_predict_noise_replays_the_denoise_graph():
    pipe = _pipeline()
    seen: dict[str, dict] = {}

    def unet(**kwargs):
        seen["unet"] = kwargs
        return ("noise",)

    class Runner:
        def __call__(self, **kwargs):
            seen["runner"] = kwargs
            return "replayed"

    pipe.unet = unet
    pipe._denoise_graph_runner = Runner()

    assert pipe.predict_noise(hidden_states="latents", timestep="t") == "replayed"
    assert seen["runner"]["hidden_states"] == "latents"
    assert "unet" not in seen


def test_predict_noise_stays_eager_without_a_runner():
    pipe = _pipeline()
    pipe._denoise_graph_runner = None
    pipe.unet = lambda **kwargs: ("noise",)

    assert pipe.predict_noise(hidden_states="latents") == "noise"

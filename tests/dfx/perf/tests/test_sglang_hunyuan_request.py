# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU contract for Hunyuan's explicit HTTP prompt controls."""

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

pytest.importorskip("sglang")


def test_hunyuan_image_http_preserves_prompt_controls():
    from sglang.multimodal_gen.configs.sample.hunyuan_image3 import HunyuanImage3SamplingParams
    from sglang.multimodal_gen.runtime.entrypoints.openai.protocol import ImageGenerationsRequest
    from sglang.multimodal_gen.runtime.entrypoints.openai.utils import request_model_kwargs
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.hunyuan_image3.prompts import (
        resolve_system_prompt,
    )

    request = ImageGenerationsRequest(
        prompt="Random prompt 0 for benchmarking diffusion models",
        guidance_scale=5.0,
        seed=42,
        bot_task="auto",
        system_prompt="none",
    )
    kwargs = request_model_kwargs(request, HunyuanImage3SamplingParams, "image")
    assert kwargs == {"bot_task": "auto", "system_prompt": "none"}
    sampling = HunyuanImage3SamplingParams(guidance_scale=request.guidance_scale, seed=request.seed, **kwargs)
    assert sampling.guidance_scale == 5.0
    assert sampling.seed == 42
    assert sampling.bot_task == "auto"
    assert resolve_system_prompt(sampling.system_prompt, sampling.bot_task) is None

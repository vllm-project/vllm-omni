# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Qwen-Image declares default_num_inference_steps for cache refresh."""

from vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image import QwenImagePipeline


def test_qwen_image_declares_default_num_inference_steps() -> None:
    # Model runner sizes Cache-DiT / TeaCache context from this attribute when
    # the request omits num_inference_steps (Images API default is None).
    assert QwenImagePipeline.default_num_inference_steps == 50

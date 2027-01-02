# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Qwen-Image-2.1 condition and output images cross the process boundary as uint8.

The pipeline normalizes the uint8 condition pixels and quantizes the decoded image on the device. Both must be
bit-identical to diffusers' VaeImageProcessor CPU path they replace."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from diffusers.image_processor import VaeImageProcessor
from PIL import Image

from vllm_omni.diffusion.models.qwen_image_21 import pipeline_qwen_image_21 as pipeline_module
from vllm_omni.diffusion.models.qwen_image_21.pipeline_qwen_image_21 import (
    _normalize_condition_pixels,
    _quantize_decoded_image,
    get_qwen_image_21_post_process_func,
    get_qwen_image_21_pre_process_func,
)
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.fixture
def model_dir(tmp_path):
    vae_dir = tmp_path / "vae"
    vae_dir.mkdir()
    (vae_dir / "config.json").write_text(json.dumps({"temperal_downsample": [False] * 4}))
    return tmp_path


def _noise_image(size: tuple[int, int], mode: str, seed: int) -> Image.Image:
    channels = {"RGB": 3, "RGBA": 4, "L": 1}[mode]
    pixels = np.random.default_rng(seed).integers(0, 256, (size[1], size[0], channels), dtype=np.uint8)
    return Image.fromarray(pixels[..., 0] if channels == 1 else pixels, mode=mode)


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L"])
@pytest.mark.parametrize("size", [(64, 64), (200, 120), (37, 91)], ids=["same", "down", "up"])
def test_condition_pixels_match_vae_preprocess(model_dir, monkeypatch, mode, size):
    # A small output resolution keeps the resize cheap while still up- and down-sampling.
    monkeypatch.setattr(pipeline_module, "OUTPUT_RESOLUTION", 64)
    image = _noise_image(size, mode, seed=size[0])
    request = OmniDiffusionRequest(
        request_id="io",
        prompt={"prompt": "p", "multi_modal_data": {"image": [image]}},
        sampling_params=OmniDiffusionSamplingParams(num_inference_steps=1, true_cfg_scale=1.0),
    )

    info = get_qwen_image_21_pre_process_func(SimpleNamespace(model=str(model_dir)))(request).prompt[
        "additional_information"
    ]

    (pixels,) = info["vae_images"]
    (width, height) = info["input_image_sizes"][0]
    assert pixels.dtype == torch.uint8
    assert pixels.shape == (1, 4, 1, height, width)
    expected = VaeImageProcessor(vae_scale_factor=8).preprocess(image.convert("RGBA"), height=height, width=width)
    actual = _normalize_condition_pixels(pixels, torch.device("cpu"))
    assert actual.dtype == expected.dtype
    assert torch.equal(actual, expected.unsqueeze(2))


def test_rgb_color_key_condition_keeps_transparency(model_dir, monkeypatch, tmp_path):
    # An RGB PNG with a tRNS color key opens as mode "RGB"; convert("RGBA") maps the key color to alpha 0.
    monkeypatch.setattr(pipeline_module, "OUTPUT_RESOLUTION", 64)
    pixels = np.zeros((64, 64, 3), dtype=np.uint8)
    pixels[:, :32] = (255, 0, 0)
    pixels[:, 32:] = (0, 0, 255)
    path = tmp_path / "color_key.png"
    Image.fromarray(pixels, mode="RGB").save(path, transparency=(255, 0, 0))
    image = Image.open(path)
    assert image.mode == "RGB" and image.info["transparency"] == (255, 0, 0)
    request = OmniDiffusionRequest(
        request_id="io",
        prompt={"prompt": "p", "multi_modal_data": {"image": [image]}},
        sampling_params=OmniDiffusionSamplingParams(num_inference_steps=1, true_cfg_scale=1.0),
    )

    info = get_qwen_image_21_pre_process_func(SimpleNamespace(model=str(model_dir)))(request).prompt[
        "additional_information"
    ]

    (condition,) = info["vae_images"]
    (width, height) = info["input_image_sizes"][0]
    alpha = condition[0, 3, 0]
    assert (width, height) == (64, 64)
    assert torch.all(alpha[:, :32] == 0) and torch.all(alpha[:, 32:] == 255)
    expected = VaeImageProcessor(vae_scale_factor=8).preprocess(image.convert("RGBA"), height=height, width=width)
    assert torch.equal(_normalize_condition_pixels(condition, torch.device("cpu")), expected.unsqueeze(2))


def test_decoded_image_matches_vae_postprocess(model_dir):
    torch.manual_seed(0)
    # Values past [-1, 1] exercise the clamp; exact .5 steps exercise round half to even.
    decoded = torch.cat([torch.rand(2, 4, 8, 8) * 2.4 - 1.2, torch.full((2, 4, 1, 8), 1 / 255.0 - 1)], dim=2)
    for dtype in (torch.float32, torch.bfloat16):
        image = decoded.to(dtype)
        expected = VaeImageProcessor(vae_scale_factor=8).postprocess(image, output_type="pil")
        pixels = _quantize_decoded_image(image)
        assert pixels.dtype == torch.uint8 and pixels.shape == (2, 9, 8, 4)
        for actual, reference in zip(pixels.numpy(), expected):
            assert np.array_equal(actual, np.asarray(reference))

        # The post-process function only wraps the uint8 image.
        wrapped = get_qwen_image_21_post_process_func(SimpleNamespace(model=str(model_dir)))(pixels)
        assert [im.mode for im in wrapped] == ["RGBA", "RGBA"]
        for actual, reference in zip(wrapped, expected):
            assert np.array_equal(np.asarray(actual), np.asarray(reference))

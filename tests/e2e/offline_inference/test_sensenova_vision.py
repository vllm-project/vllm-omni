# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Offline SenseNova-Vision output contracts for both deployment topologies."""

import os

os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

import numpy as np
import pytest
from PIL import Image
from vllm.assets.image import ImageAsset

from tests.helpers.mark import hardware_test
from tests.helpers.runtime import OmniRunner
from tests.helpers.stage_config import get_deploy_config_path
from vllm_omni.model_executor.models.sensenova_vision.decoders import decode_depth, decode_point_map
from vllm_omni.model_executor.models.sensenova_vision.prompt_utils import build_prompt
from vllm_omni.model_extras.sensenova_vision import build_sampling_params, extract_text

RECON3D_PROMPT = (
    "Reconstruct a scene from multiple input images and output one dense 3D "
    "coordinate map per view, all aligned to the first camera's perspective."
)
DEPTH_PROMPT = (
    "Estimate relative depth for each pixel in the image, with closer "
    "objects appearing brighter and distant objects appearing darker. Output "
    "is a grayscale image with pixel values ranging from 0-255."
)
CAPTION_GENERATE_PROMPT = (
    "Please briefly describe the contents of the image. Please respond "
    "with interleaved segmentation masks for the corresponding parts of the "
    "answer."
)
RECON3D_HEIGHT = 256
RECON3D_WIDTH = 512

MODEL_NAME = "RzZ/SenseNova-Vision-7B-MoT"

pytestmark = [
    pytest.mark.slow,
    pytest.mark.diffusion,
    pytest.mark.parametrize(
        "omni_runner",
        [
            (MODEL_NAME, get_deploy_config_path("sensenova_vision.yaml")),
            (MODEL_NAME, get_deploy_config_path("sensenova_vision_single_stage.yaml")),
        ],
        ids=["two-stage", "single-stage"],
        indirect=True,
    ),
]


@pytest.fixture
def boardwalk():
    return ImageAsset("2560px-Gfp-wisconsin-madison-the-nature-boardwalk").pil_image.convert("RGB")


def _generate(omni_runner, modality, text, images=None):
    omni = omni_runner.omni
    prompt = build_prompt(modality, text, images)
    params = build_sampling_params(omni.default_sampling_params_list, modality, steps=2)
    outputs = list(omni.generate(prompts=[prompt], sampling_params_list=params))
    assert outputs, f"No output for {modality}"
    return outputs[-1]


@hardware_test(res={"cuda": "H100", "rocm": "MI325"})
def test_sensenova_vision_text2text(omni_runner: OmniRunner):
    result = _generate(omni_runner, "text2text", "What is the capital of France?")
    assert "paris" in (extract_text(result) or "").lower()


@hardware_test(res={"cuda": "H100", "rocm": "MI325"})
def test_sensenova_vision_img2text(omni_runner: OmniRunner, boardwalk):
    result = _generate(
        omni_runner, "img2text", "What are the main objects in this scene and their relationships?", [boardwalk]
    )
    text = (extract_text(result) or "").lower()
    assert any(word in text for word in ("boardwalk", "walkway", "path")), text


@hardware_test(res={"cuda": "H100", "rocm": "MI325"})
def test_sensenova_vision_text2img(omni_runner: OmniRunner):
    result = _generate(omni_runner, "text2img", "A cute corgi astronaut on the moon, cinematic")
    [image] = result.images
    assert isinstance(image, Image.Image) and image.mode == "RGB"


@hardware_test(res={"cuda": "H100", "rocm": "MI325"})
def test_sensenova_vision_mixed(omni_runner: OmniRunner, boardwalk):
    result = _generate(omni_runner, "mixed", CAPTION_GENERATE_PROMPT, [boardwalk])
    [image] = result.images
    assert isinstance(image, Image.Image)
    caption = result.multimodal_output["metadata"]["text"]["text_output"]
    assert caption.strip() and extract_text(result) == caption


@hardware_test(res={"cuda": "H100", "rocm": "MI325"})
def test_sensenova_vision_depth(omni_runner: OmniRunner, boardwalk):
    result = _generate(omni_runner, "img2dense", DEPTH_PROMPT, [boardwalk])
    [image] = result.images
    depth = decode_depth(image)
    assert depth.shape == (image.height, image.width)
    assert 0 <= depth.min() < depth.max() <= 1


@hardware_test(res={"cuda": "H100", "rocm": "MI325"})
def test_sensenova_vision_recon3d(omni_runner: OmniRunner, boardwalk):
    # Both paths derive the latent grid from the conditioning images.
    first = boardwalk.resize((RECON3D_WIDTH, RECON3D_HEIGHT))
    views = [first, first.transpose(Image.Transpose.FLIP_LEFT_RIGHT)]
    result = _generate(omni_runner, "recon3d", RECON3D_PROMPT, views)
    assert len(result.images) == len(views)
    for raw in result.images:
        assert isinstance(raw, np.ndarray) and raw.dtype == np.float32
        points = decode_point_map(raw)
        assert points.shape == (RECON3D_HEIGHT, RECON3D_WIDTH, 3)
        assert np.isfinite(points).all()

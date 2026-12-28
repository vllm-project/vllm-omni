# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""
End-to-end tests for Bagel with shared memory connector: img2img and text2img.

- img2img: validates output vs reference pixels within a ±12 tolerance on
  CUDA and a ±25 tolerance on ROCm.
- text2img: validates output vs reference pixels within a ±5 tolerance
  (equivalent to `examples/offline_inference/bagel/end2end.py` with
  text2img modality and 14 steps).
"""

import os

os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
from typing import Any

import pytest
from PIL import Image
from vllm.assets.image import ImageAsset

from tests.helpers.mark import hardware_test
from tests.helpers.runtime import OmniRunner
from tests.helpers.stage_config import get_deploy_config_path, modify_stage_config
from vllm_omni.entrypoints.omni import Omni
from vllm_omni.outputs import OmniRequestOutput
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.usefixtures("clean_gpu_memory_between_tests")]

BAGEL_CI_DEPLOY = get_deploy_config_path("ci/bagel.yaml")

# Reference pixel data extracted from the known-good output image
# Generated with seed=52, num_inference_steps=15,
# prompt='Change the grass color to red',
# input image: 2560px-Gfp-wisconsin-madison-the-nature-boardwalk.jpg
# Re-goldened after #10634 aligned BAGEL context framing and image
# preprocessing with reference inference. AMD MERGE builds 16650 and 16651
# produced this identical table on different MI300X agents; build 16652
# differed by at most one channel level. Platform tolerances remain unchanged.
REFERENCE_PIXELS = [
    {"position": (100, 100), "rgb": (155, 173, 215)},
    {"position": (400, 50), "rgb": (106, 145, 216)},
    {"position": (700, 100), "rgb": (120, 161, 233)},
    {"position": (150, 400), "rgb": (183, 46, 71)},
    {"position": (512, 336), "rgb": (222, 187, 176)},
    {"position": (700, 400), "rgb": (174, 10, 47)},
    {"position": (100, 600), "rgb": (120, 23, 45)},
    {"position": (400, 600), "rgb": (155, 13, 40)},
    {"position": (700, 600), "rgb": (111, 97, 100)},
    {"position": (256, 256), "rgb": (179, 202, 221)},
]

# text2img reference pixels (aligned with offline `bagel/end2end.py` text2img, 15 steps)
# "Generated with seed=52, num_inference_steps=15,
# prompt='A cute cat'"
TEXT2IMG_REFERENCE_PIXELS = [
    {"position": (100, 100), "rgb": (115, 113, 94)},
    {"position": (400, 50), "rgb": (159, 160, 144)},
    {"position": (700, 100), "rgb": (164, 151, 123)},
    {"position": (150, 400), "rgb": (120, 121, 107)},
    {"position": (512, 512), "rgb": (165, 133, 127)},
    {"position": (700, 400), "rgb": (217, 130, 66)},
    {"position": (100, 700), "rgb": (191, 168, 152)},
    {"position": (400, 700), "rgb": (130, 96, 77)},
    {"position": (700, 700), "rgb": (247, 203, 140)},
    {"position": (256, 256), "rgb": (167, 156, 150)},
]


# Four H100 (SM90) runs on vLLM 0.35 reproduced a maximum channel delta of 11.
PIXEL_TOLERANCE = 12
# Three independent MI300X MERGE runs reproduced a maximum channel delta of
# 21 at one img2img probe while the other nine probes and text2img remained
# within their existing bounds. Retain four levels of headroom for ROCm drift.
ROCM_PIXEL_TOLERANCE = 25
TEXT2IMG_PIXEL_TOLERANCE = 5

DEFAULT_PROMPT = "<|fim_middle|><|im_start|>Change the grass color to red<|im_end|>"

TEXT2IMG_DEFAULT_PROMPT = "<|im_start|>A cute cat<|im_end|>"

EXPECTED_OUTPUT_SIZE = (1024, 672)


def _load_input_image() -> Image.Image:
    """Load the test input image via vllm's ImageAsset."""
    return ImageAsset("2560px-Gfp-wisconsin-madison-the-nature-boardwalk").pil_image.convert("RGB")


def _configure_sampling_params(omni: Omni, num_inference_steps: int = 15) -> list:
    """Configure sampling parameters for Bagel img2img generation.

    Args:
        omni: The Omni instance to get default params from.
        num_inference_steps: Number of inference steps for the diffusion stage.

    Returns:
        Configured sampling params list.
    """
    params_list = omni.default_sampling_params_list
    if len(params_list) > 1:
        params_list[1].seed = 52
        params_list[1].num_inference_steps = num_inference_steps  # type: ignore
        params_list[1].extra_args = {  # type: ignore
            "cfg_text_scale": 4.0,
            "cfg_img_scale": 1.5,
        }
    return params_list


def _extract_generated_image(omni_outputs: list) -> Image.Image | None:
    """Extract the generated image from Omni outputs.

    Args:
        omni_outputs: List of outputs from omni.generate().

    Returns:
        The first generated PIL Image, or None if no image found.
    """
    for req_output in omni_outputs:
        if images := getattr(req_output, "images", None):
            return images[0]
        if isinstance(req_output, OmniRequestOutput) and req_output:
            stage_out = req_output
            if hasattr(stage_out, "images") and stage_out.images:
                return stage_out.images[0]
    return None


def _validate_pixels(
    image: Image.Image,
    reference_pixels: list[dict[str, Any]] = REFERENCE_PIXELS,
    tolerance: int = PIXEL_TOLERANCE,
) -> None:
    """Validate that image pixels match expected reference values.

    Args:
        image: The PIL Image to validate.
        reference_pixels: List of dicts with 'position' (x, y) and 'rgb' (R, G, B).
        tolerance: Maximum allowed difference per color channel.

    Raises:
        AssertionError: If any pixel differs beyond tolerance.
    """
    mismatches = []
    probes = []
    for ref in reference_pixels:
        x, y = ref["position"]
        expected = ref["rgb"]
        actual = image.getpixel((x, y))[:3]
        probes.append(f'    {{"position": ({x}, {y}), "rgb": {actual}}},')
        if not all(abs(a - e) <= tolerance for a, e in zip(actual, expected)):
            mismatches.append(f"({x}, {y}): expected {expected}, got {actual}")
    # Report every probe, not just the first mismatch: CI does not upload the
    # generated image, so this failure message is the only place the full
    # actual-value table exists when the goldens need to be regenerated.
    assert not mismatches, (
        f"Pixel mismatch at {len(mismatches)} probe(s) (tolerance ±{tolerance}):\n  "
        + "\n  ".join(mismatches)
        + "\nActual values at all probes (paste as the new reference table if re-goldening):\n"
        + "\n".join(probes)
    )


def _img2img_pixel_tolerance() -> int:
    """Keep CUDA's golden strict while allowing observed ROCm variance."""
    if current_omni_platform.is_rocm():
        return ROCM_PIXEL_TOLERANCE
    return PIXEL_TOLERANCE


def _generate_bagel_img2img(
    omni: Omni,
    input_image: Image.Image,
    prompt: str = DEFAULT_PROMPT,
) -> Image.Image:
    """Generate an image using Bagel model with img2img pipeline.

    Args:
        omni: The Omni instance to use for generation.
        input_image: The input PIL Image for img2img.
        prompt: The text prompt for image editing.

    Returns:
        The generated PIL Image.

    Raises:
        AssertionError: If no image is generated or size is incorrect.
    """
    params_list = _configure_sampling_params(omni)

    omni_outputs = list(
        omni.generate(
            prompts=[
                {
                    "prompt": prompt,
                    "multi_modal_data": {"img2img": input_image},
                    "modalities": ["img2img"],
                }
            ],
            sampling_params_list=params_list,
        )
    )

    generated_image = _extract_generated_image(omni_outputs)
    assert generated_image is not None, "No images generated"
    assert generated_image.size == EXPECTED_OUTPUT_SIZE, f"Expected {EXPECTED_OUTPUT_SIZE}, got {generated_image.size}"

    return generated_image


def _generate_bagel_text2img(omni: Omni, prompt: str = TEXT2IMG_DEFAULT_PROMPT) -> Image.Image:
    """Generate an image using Bagel text2img with configured parameters."""
    params_list = _configure_sampling_params(omni)

    omni_outputs = list(
        omni.generate(
            prompts=[{"prompt": prompt, "modalities": ["image"]}],
            sampling_params_list=params_list,
        )
    )

    generated_image = _extract_generated_image(omni_outputs)
    assert generated_image is not None, "No images generated"
    assert generated_image.size == (1024, 1024), f"Expected 1024x1024, got {generated_image.size}"

    return generated_image


def _resolve_deploy_config(config_path: str, run_level: str) -> str:
    """Resolve deploy config based on run level.

    For advanced_model (real weights), strip load_format: dummy so the model
    falls back to loading real weights from HuggingFace.
    """
    if run_level == "advanced_model":
        return modify_stage_config(
            config_path,
            deletes={
                "stages": {
                    0: ["load_format"],
                    1: ["load_format"],
                }
            },
        )
    return config_path


@pytest.mark.advanced_model
@pytest.mark.diffusion
@hardware_test(res={"cuda": "H100", "rocm": "MI325"})
def test_bagel_img2img_shared_memory_connector(run_level):
    """Test Bagel img2img with shared memory connector."""
    input_image = _load_input_image()
    config_path = _resolve_deploy_config(BAGEL_CI_DEPLOY, run_level)
    with OmniRunner(
        "ByteDance-Seed/BAGEL-7B-MoT",
        deploy_config=config_path,
    ) as runner:
        generated_image = _generate_bagel_img2img(runner.omni, input_image)
        if run_level == "advanced_model":
            _validate_pixels(generated_image, tolerance=_img2img_pixel_tolerance())


@pytest.mark.advanced_model
@pytest.mark.diffusion
@hardware_test(res={"cuda": "H100", "rocm": "MI325"})
def test_bagel_text2img_shared_memory_connector(run_level):
    """Test Bagel text2img with shared memory connector."""
    config_path = _resolve_deploy_config(BAGEL_CI_DEPLOY, run_level)
    with OmniRunner(
        "ByteDance-Seed/BAGEL-7B-MoT",
        deploy_config=config_path,
    ) as runner:
        generated_image = _generate_bagel_text2img(runner.omni)
        if run_level == "advanced_model":
            _validate_pixels(
                generated_image,
                reference_pixels=TEXT2IMG_REFERENCE_PIXELS,
                tolerance=TEXT2IMG_PIXEL_TOLERANCE,
            )

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import numpy as np
import pytest
from PIL import Image

from vllm_omni.diffusion.models.flux2.pipeline_flux2 import Flux2Pipeline
from vllm_omni.diffusion.models.flux2_klein.pipeline_flux2_klein import Flux2KleinPipeline
from vllm_omni.diffusion.models.flux_common.image_processor import Flux2ImageProcessor
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def test_reference_image_limits(mocker):
    warning = mocker.patch("vllm_omni.diffusion.models.flux_common.image_processor.logger.warning")
    image = Image.new("RGB", (512, 64))
    assert Flux2ImageProcessor.check_image_input(image, max_area=512 * 64) is image
    warning.assert_not_called()
    assert Flux2ImageProcessor.check_image_input(image, max_area=512 * 64 - 1) is image
    warning.assert_called_once_with("Image area exceeds recommended maximum; resizing will be applied.")
    with pytest.raises(ValueError, match="Image too small: 64x63"):
        Flux2ImageProcessor.check_image_input(Image.new("RGB", (64, 63)))
    with pytest.raises(ValueError, match="Aspect ratio too extreme: 64x513"):
        Flux2ImageProcessor.check_image_input(Image.new("RGB", (64, 513)))


@pytest.mark.parametrize("pipeline_cls", [Flux2Pipeline, Flux2KleinPipeline], ids=["dev", "klein"])
@pytest.mark.parametrize(
    "size, resized, crop",
    [
        ((512, 512), (512, 512), (512, 512)),
        ((1024, 1024), (1024, 1024), (1024, 1024)),
        ((1536, 1024), (1254, 836), (1248, 832)),
    ],
    ids=["below-limit", "at-limit", "oversized"],
)
def test_reference_resize_before_vae_grid_crop(mocker, pipeline_cls, size, resized, crop):
    pipeline = object.__new__(pipeline_cls)
    pipeline.vae_scale_factor = 8
    pipeline._execution_device = "cpu"
    pipeline.image_processor = Flux2ImageProcessor()
    mocker.patch.object(pipeline_cls, "encode_prompt", return_value=(None, None))
    mocker.patch(
        "vllm_omni.diffusion.models.flux2.pipeline_flux2.get_classifier_free_guidance_world_size", return_value=1
    )
    preprocess = mocker.patch.object(pipeline.image_processor, "preprocess", side_effect=StopIteration)

    image = Image.new("RGB", size)
    prompt = {"prompt": "edit", "multi_modal_data": {"image": image}}
    params = OmniDiffusionSamplingParams(guidance_scale=1.0, num_inference_steps=4)
    request = OmniDiffusionRequest(prompt=prompt, sampling_params=params, request_id="resize")
    with pytest.raises(StopIteration):
        pipeline.forward(DiffusionRequestBatch([request]))

    preprocess.assert_called_once()
    received = preprocess.call_args.args[0]
    assert received.size == resized
    if size == resized:
        assert received is image
    kwargs = preprocess.call_args.kwargs
    assert (kwargs["width"], kwargs["height"]) == crop
    assert kwargs["resize_mode"] == "crop"


def test_reference_resize_uses_lanczos_with_custom_limit():
    image = Image.fromarray(np.arange(80 * 160, dtype=np.uint8).reshape(80, 160))
    assert Flux2ImageProcessor._resize_if_exceeds_area(image, 80 * 160) is image
    resized = Flux2ImageProcessor._resize_if_exceeds_area(image, 40 * 80)
    assert resized == image.resize((80, 40), Image.Resampling.LANCZOS)


def test_reference_crop_round_trip():
    processor = Flux2ImageProcessor()
    image = Image.fromarray(np.arange(69 * 83, dtype=np.uint8).reshape(69, 83))
    tensor = processor.preprocess(image, height=64, width=80, resize_mode="crop")
    assert tensor.shape == (1, 3, 64, 80)
    assert processor.postprocess(tensor)[0] == image.crop((1, 2, 81, 66)).convert("RGB")


def test_reference_images_are_centered_on_white():
    left = Image.new("L", (2, 2), 42)
    right = Image.new("RGB", (1, 4), "red")
    combined = Flux2ImageProcessor.concatenate_images([left, right])
    expected = Image.new("RGB", (3, 4), "white")
    expected.paste(left, (0, 1))
    expected.paste(right, (2, 0))
    assert combined == expected

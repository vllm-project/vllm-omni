# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Check image editing and grounded segmentation on the default two-stage server."""

import base64
import os
from io import BytesIO

import pytest
from vllm.assets.image import ImageAsset

from examples.online_serving.sensenova_vision.openai_chat_client import _format_prompt
from tests.helpers.mark import hardware_test
from tests.helpers.runtime import OmniServerParams
from tests.helpers.stage_config import get_deploy_config_path

os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

MODEL = "RzZ/SenseNova-Vision-7B-MoT"
STAGE_CONFIG_PATH = get_deploy_config_path("sensenova_vision.yaml")

IMG2IMG_PROMPT = "Turn this image into a vibrant cartoon-style illustration."
MIXED_PROMPT = (
    "<image> Please briefly describe the contents of the image. Please respond "
    "with interleaved segmentation masks for the corresponding parts of the answer."
)


@pytest.mark.slow
@pytest.mark.core_model
@pytest.mark.advanced_model
@pytest.mark.diffusion
@hardware_test(res={"cuda": "H100", "rocm": "MI325"})
@pytest.mark.parametrize(
    "omni_server",
    [OmniServerParams(model=MODEL, stage_config_path=STAGE_CONFIG_PATH, stage_init_timeout=300)],
    indirect=True,
)
@pytest.mark.parametrize(
    ("modality", "prompt", "mode"),
    [("img2img", IMG2IMG_PROMPT, "edit"), ("mixed", MIXED_PROMPT, "caption_generate")],
    ids=["edit", "grounded-segmentation"],
)
def test_sensenova_vision_image_output(omni_server, openai_client, modality, prompt, mode) -> None:
    # A stride-aligned rectangle should retain its grid without explicit output dimensions.
    image = ImageAsset("2560px-Gfp-wisconsin-madison-the-nature-boardwalk").pil_image.convert("RGB").resize((672, 512))
    buffer = BytesIO()
    image.save(buffer, format="JPEG")
    image_b64 = base64.b64encode(buffer.getvalue()).decode("ascii")
    content = [
        {"type": "text", "text": _format_prompt(modality, prompt)},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
    ]
    extra_body = {
        "num_inference_steps": 2,
        "num_outputs_per_prompt": 1,
        "seed": 42,
        "extra_args": {"sensenova_vision_mode": mode},
    }
    if modality == "img2img":
        extra_body["max_tokens"] = 1

    [response] = openai_client.send_diffusion_request(
        {
            "model": omni_server.model,
            "messages": [{"role": "user", "content": content}],
            "modalities": ["image"],
            "extra_body": extra_body,
        }
    )
    assert response.images is not None
    [result] = response.images
    assert result.size == image.size

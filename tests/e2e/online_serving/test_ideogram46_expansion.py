# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import base64
import io
import os

import pytest
from PIL import Image

from tests.helpers.mark import hardware_marks
from tests.helpers.runtime import OmniServer, OmniServerParams, OnlineOmniClient

MODEL = os.environ.get("IDEOGRAM46_TEST_MODEL")

pytestmark = [
    pytest.mark.full_model,
    pytest.mark.diffusion,
    pytest.mark.skipif(not MODEL, reason="Set IDEOGRAM46_TEST_MODEL to a provisioned BF16 checkpoint."),
]


@pytest.mark.parametrize(
    "omni_server",
    [
        pytest.param(
            OmniServerParams(model=MODEL or "ideogram-ai/Ideogram-4.6-dev", server_args=["--enforce-eager"]),
            marks=hardware_marks(res={"cuda": "H200"}, num_cards=1),
        )
    ],
    indirect=True,
)
def test_text_to_image(omni_server: OmniServer, online_client: OnlineOmniClient):
    payload = {
        "model": omni_server.model,
        "prompt": "A red ceramic teapot on a wooden table.",
        "size": "512x256",
        "num_inference_steps": 12,
        "guidance_scale": 1.0,
        "seed": 42,
        "response_format": "b64_json",
    }
    online_client.send_images_generations_http_request({"json": {**payload, "guidance_scale": 2.0}}, err_code=400)
    online_client.send_images_generations_http_request({"json": {**payload, "size": "512x264"}}, err_code=400)
    online_client.send_images_generations_http_request({"json": {**payload, "sigmas": []}}, err_code=400)
    (response,) = online_client.send_images_generations_http_request({"json": payload})
    assert response.success, response.error_message
    assert isinstance(response.json_body, dict)
    assert len(response.json_body["data"]) == 1
    png = base64.b64decode(response.json_body["data"][0]["b64_json"])
    with Image.open(io.BytesIO(png)) as image:
        assert image.size == (512, 256)
        assert image.mode == "RGB"
        assert any(low < high for low, high in image.getextrema())

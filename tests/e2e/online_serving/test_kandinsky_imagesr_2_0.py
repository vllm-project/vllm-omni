# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Compare multipart ImageSR edits at every supported scale to the vendor reference."""

from io import BytesIO

import pybase64
import pytest
from PIL import Image

from tests.e2e.kandinsky_imagesr_reference import CREATIVITY, MODEL_PATH, UPSCALE_FACTORS, make_imagesr_input
from tests.e2e.kandinsky_imagesr_reference import imagesr_reference as _imagesr_reference
from tests.helpers.client import OnlineOmniClient
from tests.helpers.mark import hardware_test
from tests.helpers.runtime import OmniServer, OmniServerParams

imagesr_reference = _imagesr_reference

pytestmark = [
    pytest.mark.skipif(not MODEL_PATH, reason="Set KANDINSKY_IMAGESR_MODEL_PATH to run."),
    pytest.mark.core_model,
    pytest.mark.advanced_model,
    pytest.mark.diffusion,
]


@hardware_test(res={"cuda": "H100"}, num_cards=1)
@pytest.mark.parametrize(
    "omni_server",
    [
        OmniServerParams(
            model=MODEL_PATH,
            server_args=["--dtype", "bfloat16", "--enforce-eager", "--max-num-seqs", "1"],
            env_dict={"VLLM_WORKER_MULTIPROC_METHOD": "spawn"},
        )
    ],
    indirect=True,
)
def test_imagesr_http_vendor_parity(
    imagesr_reference: dict[int, bytes], omni_server: OmniServer, online_client: OnlineOmniClient
) -> None:
    image = make_imagesr_input()
    with BytesIO() as source:
        image.save(source, format="PNG")
        input_png = source.getvalue()

    for factor in UPSCALE_FACTORS:
        (response,) = online_client.send_images_edits_http_request(
            {
                "data": {
                    "model": omni_server.model,
                    "prompt": "Enhance image",
                    "upscale_factor": str(factor),
                    "creativity": str(CREATIVITY),
                },
                "files": {"image": ("input.png", input_png, "image/png")},
            }
        )
        assert response.success, response.error_message
        payload = response.json_body
        assert isinstance(payload, dict)
        assert len(payload["data"]) == 1
        with Image.open(BytesIO(pybase64.b64decode(payload["data"][0]["b64_json"]))) as output:
            assert output.format == "PNG"
            assert output.size == (image.width * factor, image.height * factor)
            assert output.convert("RGB").tobytes() == imagesr_reference[factor], f"Pixel mismatch at {factor}x"

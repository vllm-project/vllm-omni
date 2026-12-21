# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Full-weight text-to-image tests for diffusion request and server configurations."""

from typing import NamedTuple

import pytest

from tests.helpers.mark import hardware_marks
from tests.helpers.runtime import OmniServer, OmniServerParams, OnlineOmniClient, dummy_messages_from_mix_data

pytestmark = [pytest.mark.diffusion, pytest.mark.slow]

Z_IMAGE_MODEL = "Tongyi-MAI/Z-Image-Turbo"
Z_IMAGE_PROMPT = "A high-detail studio photo of an orange tabby cat sitting on a laptop keyboard."
Z_IMAGE_MARKS = hardware_marks(res={"cuda": "L4", "rocm": "MI300"}, num_cards=4)
Z_IMAGE_SERVER_ARGS = {
    "parallel_cachedit_fp8_ring2_tp2": [
        "--cache-backend",
        "cache_dit",
        "--quantization",
        "fp8",
        "--ring",
        "2",
        "--tensor-parallel-size",
        "2",
    ],
    "parallel_teacache_fp8_ulysses2_ring2": [
        "--cache-backend",
        "tea_cache",
        "--quantization",
        "fp8",
        "--ulysses-degree",
        "2",
        "--ring",
        "2",
    ],
    "layerwise_ulysses2_ring2": ["--enable-layerwise-offload", "--ulysses-degree", "2", "--ring", "2"],
    "layerwise_tp2": ["--enable-layerwise-offload", "--tensor-parallel-size", "2"],
    "layerwise_hsdp": ["--enable-layerwise-offload", "--use-hsdp", "--hsdp-shard-size", "2"],
}


class TextToImageRequest(NamedTuple):
    messages: list[dict[str, object]]
    sampling_params: dict[str, int | float | list[int]]


Z_IMAGE_DEFAULT_SERVER = OmniServerParams(model=Z_IMAGE_MODEL)
Z_IMAGE_SAMPLING_PARAMS = {"num_inference_steps": 2, "guidance_scale": 0.0, "seed": 42}
Z_IMAGE_DEFAULT_MESSAGES = dummy_messages_from_mix_data(content_text=Z_IMAGE_PROMPT)
Z_IMAGE_FEATURE_REQUEST = TextToImageRequest(
    [{"role": "user", "content": Z_IMAGE_PROMPT}],
    {"height": 512, "width": 512, **Z_IMAGE_SAMPLING_PARAMS},
)

TEXT_TO_IMAGE_CASES = [
    pytest.param(
        Z_IMAGE_DEFAULT_SERVER,
        TextToImageRequest(Z_IMAGE_DEFAULT_MESSAGES, {"height": 512, "width": 512, **Z_IMAGE_SAMPLING_PARAMS}),
        id="zimage-default",
        marks=Z_IMAGE_MARKS,
    ),
    pytest.param(
        Z_IMAGE_DEFAULT_SERVER,
        TextToImageRequest(
            Z_IMAGE_DEFAULT_MESSAGES, {"height": [512, 512], "width": [512, 768], **Z_IMAGE_SAMPLING_PARAMS}
        ),
        id="zimage-different_sizes",
        marks=Z_IMAGE_MARKS,
    ),
    *[
        pytest.param(
            OmniServerParams(model=Z_IMAGE_MODEL, server_args=server_args),
            Z_IMAGE_FEATURE_REQUEST,
            id=f"zimage-{case_id}",
            marks=Z_IMAGE_MARKS,
        )
        for case_id, server_args in Z_IMAGE_SERVER_ARGS.items()
    ],
]


@pytest.fixture(scope="module")
def text_to_image_request(request: pytest.FixtureRequest) -> TextToImageRequest:
    return request.param


@pytest.mark.parametrize(("omni_server", "text_to_image_request"), TEXT_TO_IMAGE_CASES, indirect=True)
def test_text_to_image(
    omni_server: OmniServer,
    online_client: OnlineOmniClient,
    text_to_image_request: TextToImageRequest,
) -> None:
    online_client.send_diffusion_request(
        {
            "model": omni_server.model,
            "messages": [message.copy() for message in text_to_image_request.messages],
            "extra_body": text_to_image_request.sampling_params.copy(),
        }
    )

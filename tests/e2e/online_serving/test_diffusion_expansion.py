# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Full-weight text-to-image tests for diffusion feature combinations."""

import pytest

from tests.helpers.mark import hardware_marks
from tests.helpers.runtime import OmniServer, OmniServerParams, OnlineOmniClient

pytestmark = [pytest.mark.diffusion, pytest.mark.slow]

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

TEXT_TO_IMAGE_CASES = [
    pytest.param(
        OmniServerParams(model="Tongyi-MAI/Z-Image-Turbo", server_args=server_args),
        "A high-detail studio photo of an orange tabby cat sitting on a laptop keyboard.",
        {"height": 512, "width": 512, "num_inference_steps": 2, "guidance_scale": 0.0, "seed": 42},
        id=f"zimage-{case_id}",
        marks=Z_IMAGE_MARKS,
    )
    for case_id, server_args in Z_IMAGE_SERVER_ARGS.items()
]


@pytest.mark.parametrize(
    ("omni_server", "prompt", "sampling_params"),
    TEXT_TO_IMAGE_CASES,
    indirect=["omni_server"],
    scope="module",
)
def test_text_to_image_expansion(
    omni_server: OmniServer,
    online_client: OnlineOmniClient,
    prompt: str,
    sampling_params: dict[str, int | float],
) -> None:
    online_client.send_diffusion_request(
        {
            "model": omni_server.model,
            "messages": [{"role": "user", "content": prompt}],
            "extra_body": sampling_params.copy(),
        }
    )

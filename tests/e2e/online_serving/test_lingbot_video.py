# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""
Online serving for ``robbyant/lingbot-video-dense-1.3b``.

``test_text_to_image_001`` and ``test_video_generation_modes_001`` are the
baseline T2I / T2V+TI2V cases. ``test_cfg_off`` and
``test_batch_cfg_extra_params`` are the dense expansion cases. All four are
``slow`` and run from one CUDA weekly E2E job. They share one module-scoped
``omni_server``: pytest reuses that fixture while ``request.param`` compares
equal, so the four cases cold-start the dense checkpoint once.

``--run-level=full_model`` loads real weights (same path as
``advanced_model``) and does not change collection. MoE modes and MoE
offload stay in their own files and weekly job: those deploys use different
server flags. LingBot World stays ``full_model`` in
``test_lingbot_world_v2.py``. AMD nightly still selects the expansion nodes
here with ``-m slow``; the baseline cases have no ROCm mark.

The server args are only ``--model-class-name LingBotVideoPipeline``.
``--default-sampling-params`` is not part of engine init: the CLI JSON is
merged into stage request defaults, dummy warmup builds its own request, and
``build_diffusion_config`` copies only height and width into the paged-KV
profile. LingBot's omitted-field defaults are already 81 frames, 40 steps,
and guidance 6.0, and every case below sets all three on the request.

From ``tests/``::

    pytest -s -v e2e/online_serving/test_lingbot_video.py \
        -m "slow and cuda and diffusion and cards_1" --run-level=full_model
"""

import json
import os

import pytest

from tests.helpers.assertions import assert_video_first_frame_matches
from tests.helpers.mark import hardware_marks
from tests.helpers.media import generate_synthetic_image
from tests.helpers.runtime import OmniServer, OmniServerParams, OpenAIClientHandler

os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

MODEL = "robbyant/lingbot-video-dense-1.3b"
PROMPT = "a robotic arm picks up a red block"
NEGATIVE_PROMPT = "low quality, blurry, watermark, text"

# One object so every case's indirect param compares equal.
_DENSE_SERVER = OmniServerParams(
    model=MODEL,
    server_args=["--model-class-name", "LingBotVideoPipeline"],
)

CUDA_SINGLE_CARD_MARKS = hardware_marks(res={"cuda": ["H100", "B200"]})
# Expansion stays on ROCm MI325. Do not reuse the CUDA-only marks above.
EXPANSION_SINGLE_CARD_MARKS = hardware_marks(res={"cuda": ["H100", "B200"], "rocm": "MI325"})


def _dense_server_cases(marks):
    return [pytest.param(_DENSE_SERVER, id="default", marks=marks)]


@pytest.mark.slow
@pytest.mark.diffusion
@pytest.mark.parametrize("omni_server", _dense_server_cases(CUDA_SINGLE_CARD_MARKS), indirect=True)
def test_text_to_image_001(omni_server: OmniServer, openai_client: OpenAIClientHandler) -> None:
    openai_client.send_images_generations_http_request(
        {
            "json": {
                "model": omni_server.model,
                "prompt": PROMPT,
                "negative_prompt": NEGATIVE_PROMPT,
                "size": "320x192",
                "n": 1,
                "response_format": "b64_json",
                # Text-to-image requires one frame. The pipeline's omitted-field video default is 81.
                "num_frames": 1,
                "num_inference_steps": 2,
                "guidance_scale": 3.0,
                "flow_shift": 3.0,
                "seed": 42,
            }
        }
    )


@pytest.mark.slow
@pytest.mark.diffusion
@pytest.mark.parametrize("omni_server", _dense_server_cases(CUDA_SINGLE_CARD_MARKS), indirect=True)
def test_video_generation_modes_001(omni_server: OmniServer, openai_client: OpenAIClientHandler) -> None:
    request_config = {
        "model": omni_server.model,
        "form_data": {
            "model": omni_server.model,
            "prompt": PROMPT,
            "negative_prompt": NEGATIVE_PROMPT,
            "height": 192,
            "width": 320,
            "num_frames": 9,
            "fps": 24,
            "num_inference_steps": 2,
            "guidance_scale": 3.0,
            "flow_shift": 3.0,
            "seed": 42,
        },
    }
    openai_client.send_video_diffusion_request(request_config)

    synthetic_image = generate_synthetic_image(320, 192, force_regenerate=True, seed=42)
    request_config["form_data"]["prompt"] = "the red block moves slowly while the camera remains fixed"
    # Keep TI2V dimensions model-scoped until /v1/videos forwards raw reference images.
    request_config["form_data"].pop("height")
    request_config["form_data"].pop("width")
    request_config["form_data"]["extra_params"] = json.dumps({"size": "320x192"}, separators=(",", ":"))
    request_config["image_reference"] = f"data:image/jpeg;base64,{synthetic_image['base64']}"
    responses = openai_client.send_video_diffusion_request(request_config)
    assert responses[0].videos
    assert_video_first_frame_matches(
        responses[0].videos[0],
        synthetic_image["np_array"],
        max_mean_absolute_error=0.25,
    )


@pytest.mark.slow
@pytest.mark.diffusion
@pytest.mark.parametrize("omni_server", _dense_server_cases(EXPANSION_SINGLE_CARD_MARKS), indirect=True)
def test_cfg_off(omni_server: OmniServer, openai_client: OpenAIClientHandler) -> None:
    request_config = {
        "model": omni_server.model,
        "form_data": {
            "model": omni_server.model,
            "prompt": PROMPT,
            "height": 192,
            "width": 192,
            "num_frames": 9,
            "fps": 24,
            "num_inference_steps": 2,
            "guidance_scale": 1.0,
            "flow_shift": 3.0,
            "seed": 42,
        },
    }
    openai_client.send_video_diffusion_request(request_config)


@pytest.mark.slow
@pytest.mark.diffusion
@pytest.mark.parametrize("omni_server", _dense_server_cases(EXPANSION_SINGLE_CARD_MARKS), indirect=True)
def test_batch_cfg_extra_params(omni_server: OmniServer, openai_client: OpenAIClientHandler) -> None:
    request_config = {
        "model": omni_server.model,
        "form_data": {
            "model": omni_server.model,
            "prompt": PROMPT,
            "negative_prompt": NEGATIVE_PROMPT,
            "height": 192,
            "width": 320,
            "num_frames": 9,
            "fps": 24,
            "num_inference_steps": 2,
            "guidance_scale": 3.0,
            "flow_shift": 3.0,
            "seed": 42,
            "extra_params": json.dumps({"batch_cfg": True}, separators=(",", ":")),
        },
    }
    openai_client.send_video_diffusion_request(request_config)

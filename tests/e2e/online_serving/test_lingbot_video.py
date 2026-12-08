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

The shared dense server keeps ``--model-class-name LingBotVideoPipeline``
and ``--default-sampling-params``
(``num_frames=81`` / ``num_inference_steps=40`` / ``guidance_scale=6.0``).
Every case below still sets all three fields on the request.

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
DEFAULT_SAMPLING_PARAMS = '{"0":{"num_frames":81,"num_inference_steps":40,"guidance_scale":6.0}}'

# One object so every case's indirect param compares equal.
_DENSE_SERVER = OmniServerParams(
    model=MODEL,
    server_args=[
        "--model-class-name",
        "LingBotVideoPipeline",
        "--default-sampling-params",
        DEFAULT_SAMPLING_PARAMS,
    ],
)

CUDA_SINGLE_CARD_MARKS = hardware_marks(res={"cuda": ["H100", "B200"]})
# Expansion stays on ROCm MI325. Do not reuse the CUDA-only marks above.
EXPANSION_SINGLE_CARD_MARKS = hardware_marks(res={"cuda": ["H100", "B200"], "rocm": "MI325"})


@pytest.fixture(scope="module", autouse=True)
def _isolated_server_storage(tmp_path_factory):
    # Generated videos are saved through ``STORAGE_MANAGER``. The default
    # /tmp/storage may belong to another user on shared hosts, turning every
    # /v1/videos status poll into a 500. Set this before the module-scoped
    # ``omni_server`` subprocess starts (autouse fixtures of the same scope
    # instantiate first); mirrors tests/dfx/reliability/invalid_param_test/conftest.py.
    directory = tmp_path_factory.mktemp("lingbot-video-storage")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("VLLM_OMNI_SERVER_STORAGE__PATH", str(directory))
        yield directory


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
                # Override server DEFAULT_SAMPLING_PARAMS num_frames=81; T2I requires 1.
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

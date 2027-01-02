# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Online smoke for Kandinsky S2V 1.0 Lite and Pro (base or distilled) via ``/v1/videos``.

A square portrait and a 2-second speech track (a WAV data URL in ``audio_reference``)
give 50 frames at 25 fps; two steps keep it short. A request for another frame rate is
a 400. Set ``KANDINSKY_S2V_MODEL`` to a local copy of the checkpoint, or ``MODEL_PREFIX``
to the directory that holds the Hugging Face model tree. Keep the model name in
the path so the test can enable layerwise offload for Pro on one H100.
"""

import base64
import io
import json
import os

import av
import numpy as np
import pytest
import soundfile as sf
from PIL import Image

from tests.helpers.kandinsky_s2v import has_s2v_checkpoint
from tests.helpers.mark import hardware_marks
from tests.helpers.runtime import OmniServer, OmniServerParams, OnlineOmniClient

os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

MODEL = os.environ.get("KANDINSKY_S2V_MODEL", "kandinskylab/Kandinsky-S2V-1.0-Lite-distill-Diffusers")
IS_PRO = "-Pro-" in MODEL
SERVER_ARGS = ["--enforce-eager"]
if IS_PRO:
    SERVER_ARGS.append("--enable-layerwise-offload")
SAMPLE_RATE = 16000
SPEECH_SECONDS = 2
FPS = 25
PROMPT = "A person speaks to the camera."

pytestmark = [
    pytest.mark.full_model,
    pytest.mark.slow,
    pytest.mark.diffusion,
    pytest.mark.skipif(
        not has_s2v_checkpoint(MODEL),
        reason=f"{MODEL} is not on disk; download it or set KANDINSKY_S2V_MODEL / MODEL_PREFIX.",
    ),
    pytest.mark.parametrize(
        "omni_server",
        [
            pytest.param(
                OmniServerParams(model=MODEL, server_args=SERVER_ARGS),
                id=("pro" if IS_PRO else "lite") + ("-distill" if "-distill-" in MODEL else ""),
                marks=hardware_marks(res={"cuda": "H100"}),
            )
        ],
        indirect=True,
    ),
]


def _data_url(payload: bytes, mime: str) -> str:
    """``payload`` as a base64 ``data:`` URL."""
    return f"data:{mime};base64,{base64.b64encode(payload).decode()}"


def _request(**form_data) -> dict:
    """A square portrait and a 2 s speech track as a ``/v1/videos`` multipart request."""
    rng = np.random.default_rng(0)
    portrait = io.BytesIO()
    Image.fromarray(rng.integers(0, 256, (600, 600, 3), dtype=np.uint8)).save(portrait, format="PNG")
    speech = io.BytesIO()
    sf.write(speech, 0.1 * rng.standard_normal(SAMPLE_RATE * SPEECH_SECONDS), SAMPLE_RATE, format="WAV")
    audio_reference = json.dumps({"audio_url": _data_url(speech.getvalue(), "audio/wav")})
    return {
        "data": {"prompt": PROMPT, "audio_reference": audio_reference, **form_data},
        "files": {"input_reference": ("portrait.png", portrait.getvalue(), "image/png")},
        "image_reference": _data_url(portrait.getvalue(), "image/png"),
    }


def test_kandinsky_s2v_video_lasts_as_long_as_the_speech(
    omni_server: OmniServer, online_client: OnlineOmniClient
) -> None:
    """The MP4 has one frame per 40 ms of speech, at 512x512 and 25 fps, with at most one AAC frame of padding."""
    request = _request(num_inference_steps="2", seed="42")
    result = online_client.send_video_diffusion_request(
        {
            "model": omni_server.model,
            "form_data": request["data"] | {"fps": FPS, "width": 512, "height": 512},
            "image_reference": request["image_reference"],
        }
    )[0]
    with av.open(io.BytesIO(result.videos[0])) as container:
        assert len(container.streams.video) == len(container.streams.audio) == 1
        video = container.streams.video[0]
        assert video.average_rate == FPS
        assert (video.width, video.height) == (512, 512)
        video_frames = audio_samples = 0
        for frame in container.decode():
            if isinstance(frame, av.VideoFrame):
                video_frames += 1
            elif isinstance(frame, av.AudioFrame):
                audio_samples += frame.samples
        assert video_frames == SPEECH_SECONDS * FPS
        audio = container.streams.audio[0]
        assert audio.rate > 0
        assert abs(audio_samples - SPEECH_SECONDS * audio.rate) <= 1024


def test_kandinsky_s2v_other_frame_rate_is_a_client_error(
    omni_server: OmniServer, online_client: OnlineOmniClient
) -> None:
    """The model generates 25 fps only; another rate is rejected before generation."""
    online_client.send_videos_sync_http_request(
        _request(num_inference_steps="2", fps="24"), err_code=400, err_message="25 fps"
    )

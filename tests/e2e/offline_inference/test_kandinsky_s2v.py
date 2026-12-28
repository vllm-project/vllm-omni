# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Offline smoke for Kandinsky S2V 1.0 Lite (base or distilled) on the released checkpoint.

A 2-second 16 kHz waveform takes one 5-second chunk, which the pipeline trims to
the speech: 50 frames at 25 fps, carrying the waveform as the audio track. Two
steps keep it short. Set ``KANDINSKY_S2V_MODEL`` to a local copy of the checkpoint, or
``MODEL_PREFIX`` to the directory that holds the Hugging Face model tree.
"""

import os

import numpy as np
import pytest
from PIL import Image

from tests.helpers.client import OfflineOmniClient
from tests.helpers.kandinsky_s2v import has_s2v_checkpoint
from tests.helpers.mark import hardware_test
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

MODEL = os.environ.get("KANDINSKY_S2V_MODEL", "kandinskylab/Kandinsky-S2V-1.0-Lite-distill-Diffusers")
SAMPLE_RATE = 16000
SPEECH_SECONDS = 2
FPS = 25

pytestmark = [
    pytest.mark.full_model,
    pytest.mark.slow,
    pytest.mark.diffusion,
    pytest.mark.skipif(
        not has_s2v_checkpoint(MODEL),
        reason=f"{MODEL} is not on disk; download it or set KANDINSKY_S2V_MODEL / MODEL_PREFIX.",
    ),
    pytest.mark.parametrize("omni_runner", [(MODEL, None, {"enforce_eager": True})], indirect=True),
]


def _request() -> dict:
    """A square portrait and a 2 s waveform, two steps."""
    rng = np.random.default_rng(0)
    portrait = Image.fromarray(rng.integers(0, 256, (600, 600, 3), dtype=np.uint8))
    speech = (0.1 * rng.standard_normal(SAMPLE_RATE * SPEECH_SECONDS)).astype(np.float32)
    return {
        "model": MODEL,
        "prompt": "",
        "images": portrait,
        "audios": speech,
        "sampling_params": OmniDiffusionSamplingParams(num_inference_steps=2, seed=42),
    }


@hardware_test(res={"cuda": "H100"}, num_cards=1)
def test_kandinsky_s2v_video_lasts_as_long_as_the_speech(offline_client: OfflineOmniClient):
    request_config = _request()
    response = offline_client.send_diffusion_request(request_config)
    assert response.images is not None and response.multimodal_output is not None
    video = np.asarray(response.images[0])
    assert video.shape == (1, SPEECH_SECONDS * FPS, 512, 512, 3)
    assert video.dtype == np.uint8 and video.std() > 0
    multimodal = response.multimodal_output
    assert multimodal["fps"] == FPS
    assert multimodal["audio_sample_rate"] == SAMPLE_RATE
    np.testing.assert_array_equal(multimodal["audio"], request_config["audios"])

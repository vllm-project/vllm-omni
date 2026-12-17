# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Offline E2E test for SenseNova-Realita V1.0 RefA2V through the registered pipeline.

Set ``SENSENOVA_REALITA_MODEL`` to run against a local copy of the checkpoint.
"""

import os
from collections.abc import Generator

import numpy as np
import pytest
import soundfile as sf
from PIL import Image

from tests.helpers.mark import hardware_test
from tests.helpers.runtime import OmniRunner
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

MODEL = os.environ.get("SENSENOVA_REALITA_MODEL", "sensenova/SenseNova-Realita-V1.0")
HEIGHT = 384
WIDTH = 384
# Two one-chunk segments: 17 frames, then 17 frames plus the 5-frame tail.
SEGMENTS = [
    {"end_frame": 16, "motion_text": "The person looks at the camera and starts speaking."},
    {"end_frame": 38, "motion_text": "The person nods while speaking."},
]
NUM_FRAMES = 39
FPS = 24
AUDIO_SAMPLE_RATE = 32000

pytestmark = [pytest.mark.advanced_model, pytest.mark.diffusion]


@pytest.fixture(scope="module")
def realita_runner() -> Generator[OmniRunner, None, None]:
    with OmniRunner(MODEL, seed=42, model_class_name="SenseNovaRealitaPipeline") as runner:
        yield runner


@pytest.fixture()
def request_inputs(tmp_path) -> dict:
    sample_rate = 16000
    t = np.arange(2 * sample_rate, dtype=np.float32) / sample_rate
    audio_path = tmp_path / "speech.wav"
    sf.write(audio_path, (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), sample_rate)
    return {
        "prompt": "A person speaks to the camera in a bright room.",
        "multi_modal_data": {"image": Image.new("RGB", (WIDTH, HEIGHT), (130, 104, 88)), "audio": str(audio_path)},
    }


def _sampling(**overrides) -> OmniDiffusionSamplingParams:
    return OmniDiffusionSamplingParams(
        height=HEIGHT, width=WIDTH, seed=42, extra_args={"segments": SEGMENTS}, **overrides
    )


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
def test_sensenova_realita_generates_video_with_driving_audio(realita_runner: OmniRunner, request_inputs: dict):
    outputs = realita_runner.omni.generate(request_inputs, _sampling())
    assert len(outputs) == 1
    output = outputs[0]
    frames = np.asarray(output.images[0] if isinstance(output.images, list) else output.images)
    while frames.ndim > 4:
        frames = frames[0]
    assert frames.shape == (NUM_FRAMES, HEIGHT, WIDTH, 3)
    assert np.isfinite(frames).all() and frames.min() >= 0 and frames.max() <= 1
    assert frames.std() > 0

    media = output.multimodal_output
    assert float(media["fps"]) == FPS
    assert int(media["audio_sample_rate"]) == AUDIO_SAMPLE_RATE
    audio = np.asarray(media["audio"])
    assert audio.shape == (NUM_FRAMES * AUDIO_SAMPLE_RATE // FPS, 2)
    assert np.isfinite(audio).all()


# Keep this test last: a rejected request stops the offline engine the module's tests share.
@hardware_test(res={"rocm": "MI325"}, num_cards=1)
def test_sensenova_realita_rejects_multiple_outputs_per_prompt(realita_runner: OmniRunner, request_inputs: dict):
    with pytest.raises(OmniClientError, match="one video per prompt"):
        realita_runner.omni.generate(request_inputs, _sampling(num_outputs_per_prompt=2))

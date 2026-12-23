# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Offline E2E smoke test of FastPAN2 text-to-video and image-to-video on the released checkpoint.

The checkpoint is private until release: set ``VLLM_OMNI_FASTPAN2_MODEL`` to its Hub ID or a local copy to run it.
"""

import os
from typing import Any

import numpy as np
import pytest
from PIL import Image

from tests.helpers.mark import hardware_test
from tests.helpers.runtime import OmniRunner
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

MODEL = os.environ.get("VLLM_OMNI_FASTPAN2_MODEL")
HEIGHT = 704
WIDTH = 1248
NUM_FRAMES = 17
PROMPT = (
    '{"video_style":"Calm aerial footage in one continuous shot.","lighting":"Soft daylight.",'
    '"perspective_view":"Wide drone view over a white seaside village.","subjects_lifecycle":[],'
    '"init_frame_visual_description":"White houses with blue domes above a calm blue sea.",'
    '"events":[{"event_index":0,"time_range_sec":"0 to 0.7","event_description":"The drone glides right.",'
    '"camera_motion":[{"time_range_sec":"0 to 0.7","camera_motion":["track_right"]}],"contained_actions":[]}],'
    '"quality":{"video_quality":"Sharp, stable.","text_logos_overlays":null,"artifacts":null}}'
)

pytestmark = [
    pytest.mark.advanced_model,
    pytest.mark.diffusion,
    pytest.mark.skipif(MODEL is None, reason="set VLLM_OMNI_FASTPAN2_MODEL to the FastPAN2 checkpoint"),
    pytest.mark.parametrize(
        "omni_runner",
        [
            (
                MODEL,
                None,
                {
                    "model_config": {"guardrails": False},
                    "diffusion_attention_config": {"default": {"backend": "FASTVIDEO_VSA"}},
                },
            )
        ],
        indirect=True,
    ),
]


def _generate(omni_runner: OmniRunner, image: Image.Image | None, **params: Any) -> np.ndarray:
    """Generate one 17-frame 704x1248 video and return its uint8 frames."""
    prompt: dict[str, Any] = {"prompt": PROMPT}
    if image is not None:
        prompt["multi_modal_data"] = {"image": image}
    sampling_params = OmniDiffusionSamplingParams(
        height=HEIGHT, width=WIDTH, num_frames=NUM_FRAMES, seed=1234, **params
    )
    outputs = omni_runner.omni.generate(prompt, sampling_params)
    frames = outputs[0].images
    assert len(frames) == NUM_FRAMES
    return np.stack([np.asarray(frame) for frame in frames])


@hardware_test(res={"cuda": "B200"}, num_cards=1)
@pytest.mark.parametrize("task", ["t2v", "i2v"])
def test_fastpan2_generates_requested_video(omni_runner: OmniRunner, task: str):
    """Both tasks return the requested geometry with real content, through the student path."""
    image = Image.new("RGB", (WIDTH, HEIGHT), (40, 90, 160)) if task == "i2v" else None
    video = _generate(omni_runner, image)
    assert video.shape == (NUM_FRAMES, HEIGHT, WIDTH, 3)
    assert video.std() > 5


@hardware_test(res={"cuda": "B200"}, num_cards=1)
def test_fastpan2_rejects_guidance(omni_runner: OmniRunner):
    """The student samples without CFG, so a guidance scale is refused before dispatch.

    It stays the module's last test: a rejected request stops the offline engine the module's tests share.
    """
    with pytest.raises(OmniClientError, match="without classifier-free guidance"):
        _generate(omni_runner, None, guidance_scale=2.5)

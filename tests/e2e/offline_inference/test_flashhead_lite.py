# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from PIL import Image, ImageDraw

from tests.helpers.mark import hardware_test
from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

_MODEL = os.environ.get("FLASHHEAD_LITE_PATH")
_ENCODER = os.environ.get("FLASHHEAD_WAV2VEC2_PATH")
_SPEECH = Path(__file__).parents[2] / "assets" / "minicpmo_4_5" / "text_stream_number_16k.wav"


@pytest.mark.full_model
@pytest.mark.diffusion
@pytest.mark.skipif(not (_MODEL and _ENCODER), reason="Set FLASHHEAD_LITE_PATH and FLASHHEAD_WAV2VEC2_PATH")
@hardware_test(res={"cuda": "H100"}, num_cards=1)
def test_flashhead_lite_streams_a_partial_final_chunk():
    """Check that the public generator returns synchronized RGB and unpadded speech."""

    portrait = Image.new("RGB", (512, 512), "#88cbc1")
    draw = ImageDraw.Draw(portrait)
    draw.ellipse((100, 64, 412, 430), fill="#ffce96")
    for x in (185, 327):
        draw.ellipse((x - 14, 215, x + 14, 251), fill="#302d4e")
    draw.arc((208, 313, 304, 361), 15, 165, fill="#a83442", width=8)
    wave, rate = sf.read(_SPEECH, dtype="float32")
    prompt = {"prompt": "", "multi_modal_data": {"image": portrait, "audio": (wave, rate)}}
    engine = Omni(
        model=_MODEL,
        model_config={"wav2vec2_path": _ENCODER},
        dtype="bfloat16",
        enforce_eager=True,
        step_execution=True,
        diffusion_streaming_output=True,
    )
    sizes, audio = [], []
    try:
        for output in engine.generate(prompt, OmniDiffusionSamplingParams(seed=42), py_generator=True):
            frames = output.images[0]
            assert frames.shape[1:] == (512, 512, 3) and frames.dtype == np.uint8
            assert np.any(frames[0] != frames[-1])
            sizes.append(len(frames))
            media = output.multimodal_output
            assert (media["fps"], media["audio_sample_rate"]) == (25, rate)
            audio.append(media["audio"][:, 0])
    finally:
        engine.close()
    assert sizes == [24, 24, 10]
    np.testing.assert_array_equal(np.concatenate(audio), wave)

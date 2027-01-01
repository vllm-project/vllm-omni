# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""E2E offline tests for Reverb-TTS: a preset voice and a cloned voice, checked by transcript.

The texts are written out and sent with prepare_text false, so the tests also run without
the optional Verbalis extra.
"""

import os

os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

import numpy as np
import pytest
import soundfile as sf
from vllm.multimodal.media.audio import load_audio

from tests.helpers.mark import hardware_test
from tests.helpers.media import convert_audio_file_to_text, get_asset_path
from tests.helpers.runtime import OmniRunner
from tests.helpers.stage_config import get_deploy_config_path
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

MODEL = "software-mansion/Reverb-TTS"
REF_TEXT = "Okay. Yeah. I resent you. I love you. I respect you. But you know what? You blew it! And thanks to you."

pytestmark = [
    pytest.mark.full_model,
    pytest.mark.slow,
    pytest.mark.tts,
    pytest.mark.parametrize("omni_runner", [(MODEL, get_deploy_config_path("reverb_tts.yaml"))], indirect=True),
]


def _speak(omni_runner: OmniRunner, prompt: dict, tmp_path) -> str:
    """Generate one take with seed 42 and return its English transcript."""
    params = OmniDiffusionSamplingParams(extra_args={"seed": 42, "prepare_text": False})
    outputs = list(omni_runner.omni.generate(prompt, sampling_params_list=[params]))
    assert outputs, "No outputs generated"
    mm = outputs[-1].multimodal_output
    assert mm is not None and mm.get("audio") is not None, "No audio output"
    audio = mm["audio"]
    audio = np.asarray(audio if isinstance(audio, np.ndarray) else audio.cpu().numpy()).squeeze()
    assert int(mm.get("sr", 24000)) == 24000
    assert audio.ndim == 1 and audio.size > 24000 // 2, f"Expected at least half a second of mono audio: {audio.shape}"
    assert np.isfinite(audio).all() and np.sqrt(np.mean(audio**2)) > 0.01
    path = tmp_path / "GENERATED_reverb_offline.wav"
    sf.write(str(path), audio, 24000)
    return convert_audio_file_to_text(str(path), language="en").lower()


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_preset_voice(omni_runner: OmniRunner, tmp_path) -> None:
    prompt = {"prompt": "The weather is nice today, perfect for a walk in the park.", "voice": "en_female_narrator"}
    transcript = _speak(omni_runner, prompt, tmp_path)
    assert "weather" in transcript and "park" in transcript, transcript


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_voice_clone(omni_runner: OmniRunner, tmp_path) -> None:
    audio, sample_rate = load_audio(str(get_asset_path("qwen3_tts/clone_2.wav")), sr=None)
    prompt = {
        "prompt": "Hello, this is a cloned voice speaking.",
        "lang": "en",
        "ref_text": REF_TEXT,
        "multi_modal_data": {"audio": (audio.astype(np.float32), sample_rate)},
        "mm_processor_kwargs": {"sample_rate": sample_rate},
    }
    transcript = _speak(omni_runner, prompt, tmp_path)
    assert "hello" in transcript and "voice" in transcript, transcript

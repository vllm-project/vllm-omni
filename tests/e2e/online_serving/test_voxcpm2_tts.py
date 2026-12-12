# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""
E2E Online tests for VoxCPM2 with text input and audio output.

These tests verify the /v1/audio/speech endpoint works correctly with
actual model inference, not mocks. VoxCPM2 zero-shot needs only ``input``
and a placeholder ``voice`` (``default``); no ``task_type`` / ``ref_text``.
"""

import os

os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

import pytest

from tests.helpers.mark import hardware_test
from tests.helpers.runtime import OmniServerParams
from tests.helpers.stage_config import get_deploy_config_path

MODEL = os.environ.get("VOXCPM2_MODEL", "openbmb/VoxCPM2")
DEFAULT_AUDIO_SPEECH_TIMEOUT_S = 300.0
MAX_CONCURRENT = 4

# VoxCPM2's vocoder emits 48 kHz audio.
_OUTPUT_SAMPLE_RATE = 48_000
# ~0.5 s of 48 kHz mono PCM_16 in WAV (~48k payload + header).
_MIN_AUDIO_BYTES = 40_000

# ASR for the ``advanced_model`` transcript assertion. Default to openai-whisper's
# ``small`` so the CUDA/ROCm lanes keep their existing backend; the A3 Nightly job
# sets ``VOXCPM2_TRANSCRIPT_MODEL=openai/whisper-small`` to load Whisper from the
# image's HF cache instead of the OpenAI CDN.
TRANSCRIPT_MODEL = os.environ.get("VOXCPM2_TRANSCRIPT_MODEL", "small")


def get_prompt(prompt_type="text"):
    """English prompt for zero-shot TTS (Whisper-friendly for advanced_model accuracy)."""
    prompts = {
        "text": "The weather is nice today, perfect for a walk in the park.",
    }
    return prompts.get(prompt_type, prompts["text"])


tts_server_params = [
    pytest.param(
        OmniServerParams(
            model=MODEL,
            stage_config_path=get_deploy_config_path("ci/voxcpm2.yaml"),
            server_args=["--trust-remote-code", "--disable-log-stats"],
        ),
        id="voxcpm2",
    )
]


@pytest.mark.slow
@pytest.mark.tts
@hardware_test(res={"cuda": "L4", "rocm": "MI325", "npu": "A3"}, num_cards=1)
@pytest.mark.parametrize("omni_server", tts_server_params, indirect=True)
def test_text_to_audio_001(omni_server, online_client) -> None:
    """
    Test zero-shot text-to-audio via OpenAI API.
    Deploy Setting: voxcpm2.yaml
    Input Modal: text
    Output Modal: audio
    Input Setting: stream=False
    Datasets: few requests (max_num_seqs=4)
    """
    request_config = {
        "model": omni_server.model,
        "input": get_prompt(),
        "stream": False,
        "timeout": DEFAULT_AUDIO_SPEECH_TIMEOUT_S,
        "response_format": "wav",
        "sample_rate": _OUTPUT_SAMPLE_RATE,
        "voice": "default",
        "min_audio_bytes": _MIN_AUDIO_BYTES,
        "transcript_model": TRANSCRIPT_MODEL,
    }
    online_client.send_audio_speech_request(request_config, request_num=MAX_CONCURRENT)


@pytest.mark.slow
@pytest.mark.tts
@hardware_test(res={"cuda": "L4", "rocm": "MI325", "npu": "A3"}, num_cards=1)
@pytest.mark.parametrize("omni_server", tts_server_params, indirect=True)
def test_text_to_audio_002(omni_server, online_client) -> None:
    """
    Test zero-shot streaming text-to-audio via OpenAI API.
    Deploy Setting: voxcpm2.yaml
    Input Modal: text
    Output Modal: audio
    Input Setting: stream=True
    Datasets: single request
    """
    request_config = {
        "model": omni_server.model,
        "input": get_prompt(),
        "stream": True,
        "stream_format": "audio",
        "timeout": DEFAULT_AUDIO_SPEECH_TIMEOUT_S,
        "response_format": "wav",
        "sample_rate": _OUTPUT_SAMPLE_RATE,
        "voice": "default",
        "min_audio_bytes": _MIN_AUDIO_BYTES,
        "transcript_model": TRANSCRIPT_MODEL,
    }
    online_client.send_audio_speech_request(request_config)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Unit tests for the VoxCPM2 non-streaming badcase guard.

Pure numpy on the CPU: no model, no NPU. The guard mirrors upstream
VoxCPM2's retry_badcase for the non-streaming finalize path; the retry
loop itself (retryable TTSGenerationError -> fresh-seed re-render) is
covered by ``test_serving_speech.py::test_nonstream_retries_retryable_generation_error_once``.
"""

import numpy as np
import pytest

from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest
from vllm_omni.entrypoints.openai.serving_speech import (
    _BADCASE_MARGIN_S,
    _BADCASE_MAX_S_PER_CHAR,
    _BADCASE_MIN_S_PER_CHAR,
    _BADCASE_SILENCE_RMS,
    OmniOpenAIServingSpeech,
    TTSGenerationError,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _GuardHost:
    """Bind the guard method with the calibrated class constants."""

    _BADCASE_MAX_S_PER_CHAR = _BADCASE_MAX_S_PER_CHAR
    _BADCASE_MARGIN_S = _BADCASE_MARGIN_S
    _BADCASE_MIN_S_PER_CHAR = _BADCASE_MIN_S_PER_CHAR
    _BADCASE_SILENCE_RMS = _BADCASE_SILENCE_RMS
    _voxcpm2_badcase_guard = OmniOpenAIServingSpeech._voxcpm2_badcase_guard


_HOST = _GuardHost()
_SR = 48000


def _audio(seconds: float, rms: float = 0.09) -> np.ndarray:
    n = int(seconds * _SR)
    if n == 0 or rms == 0.0:
        return np.zeros(n, dtype=np.float32)
    a = (np.sin(2.0 * np.pi * 220.0 * np.arange(n, dtype=np.float64) / _SR)).astype(np.float32)
    return (a / max(float(np.sqrt(np.mean(a.astype(np.float64) ** 2))), 1e-9) * rms).astype(np.float32)


def _request(text: str) -> OpenAICreateSpeechRequest:
    return OpenAICreateSpeechRequest(input=text)


def _cjk(n: int) -> str:
    return "".join(chr(0x4E00 + i) for i in range(n))


def test_melodization_is_detected_and_retryable():
    # 8 CJK chars at > 0.64 s/char (+ margin) = a singing render.
    text = _cjk(8) + "。"
    audio = _audio(seconds=8 * 0.80, rms=0.05)
    with pytest.raises(TTSGenerationError, match="melodization") as exc_info:
        _HOST._voxcpm2_badcase_guard(audio, _SR, _request(text))
    assert exc_info.value.retryable is True


def test_severe_truncation_is_detected_and_retryable():
    # 14 CJK chars squeezed into well under the 0.10 s/char floor.
    text = _cjk(14) + "。"
    audio = _audio(seconds=14 * 0.05, rms=0.09)
    with pytest.raises(TTSGenerationError, match="truncation") as exc_info:
        _HOST._voxcpm2_badcase_guard(audio, _SR, _request(text))
    assert exc_info.value.retryable is True


def test_runaway_silence_is_detected_and_retryable():
    text = _cjk(8) + "。"
    audio = _audio(seconds=2.0, rms=0.0)
    with pytest.raises(TTSGenerationError, match="silence") as exc_info:
        _HOST._voxcpm2_badcase_guard(audio, _SR, _request(text))
    assert exc_info.value.retryable is True


def test_healthy_speech_passes_through():
    # 0.30 s/char with full-clip RMS ~0.09: inside every threshold.
    text = _cjk(14) + "。"
    audio = _audio(seconds=14 * 0.30, rms=0.09)
    _HOST._voxcpm2_badcase_guard(audio, _SR, _request(text))  # must not raise


def test_english_text_passes_through_unvalidated():
    # The criteria are calibrated on CJK renders; < 2 CJK chars skips.
    audio = _audio(seconds=0.5, rms=0.0)  # even silence is not judged here
    _HOST._voxcpm2_badcase_guard(audio, _SR, _request("Hello world"))


def test_empty_audio_passes_through():
    # Zero-length output is the Audex contract's business, not this guard's.
    _HOST._voxcpm2_badcase_guard(np.zeros(0, dtype=np.float32), _SR, _request(_cjk(8)))


def test_env_gate_disables_the_guard(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_SPEECH_BADCASE_GUARD", "0")
    audio = _audio(seconds=8 * 0.80, rms=0.05)  # would be melodization
    _HOST._voxcpm2_badcase_guard(audio, _SR, _request(_cjk(8) + "。"))


def test_threshold_constants_are_the_calibrated_band():
    assert (_BADCASE_MAX_S_PER_CHAR, _BADCASE_MARGIN_S) == (0.64, 0.4)
    assert (_BADCASE_MIN_S_PER_CHAR, _BADCASE_SILENCE_RMS) == (0.10, 0.004)

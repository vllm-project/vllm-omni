# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Unit tests for the VoxCPM2 non-streaming badcase guard."""

import logging
from types import SimpleNamespace

import numpy as np
import pytest

import vllm_omni.entrypoints.openai.tts_adapters.voxcpm2 as voxcpm2
from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest
from vllm_omni.entrypoints.openai.tts_adapters.base import TTSGenerationError
from vllm_omni.entrypoints.openai.tts_adapters.voxcpm2 import (
    _BADCASE_MARGIN_S,
    _BADCASE_MAX_S_PER_CHAR,
    _BADCASE_MIN_S_PER_CHAR,
    _BADCASE_SILENCE_RMS,
    VoxCPM2Adapter,
)
from vllm_omni.entrypoints.openai.tts_adapters.voxcpm2_digits import spoken_cjk_count, spoken_units_count

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_ADAPTER = VoxCPM2Adapter(SimpleNamespace())
_SR = 48000


class _FakeNormalizer:
    def normalize(self, text: str) -> str:
        return text.replace("3", "三")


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


@pytest.fixture(autouse=True)
def _enable_guard(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_SPEECH_BADCASE_GUARD", "1")


def test_melodization_is_detected_and_retryable():
    text = _cjk(8) + "。"
    audio = _audio(seconds=8 * 0.80, rms=0.05)
    with pytest.raises(TTSGenerationError, match="melodization") as exc_info:
        _ADAPTER.validate_nonstreaming_audio(audio, _SR, _request(text))
    assert exc_info.value.retryable is True


def test_severe_truncation_is_detected_and_retryable():
    # 14 CJK chars squeezed into well under the 0.10 s/char floor.
    text = _cjk(14) + "。"
    audio = _audio(seconds=14 * 0.05, rms=0.09)
    with pytest.raises(TTSGenerationError, match="truncation") as exc_info:
        _ADAPTER.validate_nonstreaming_audio(audio, _SR, _request(text))
    assert exc_info.value.retryable is True


def test_runaway_silence_is_detected_and_retryable():
    text = _cjk(8) + "。"
    audio = _audio(seconds=2.0, rms=0.0)
    with pytest.raises(TTSGenerationError, match="silence") as exc_info:
        _ADAPTER.validate_nonstreaming_audio(audio, _SR, _request(text))
    assert exc_info.value.retryable is True


def test_healthy_speech_passes_through():
    # 0.30 s/char with full-clip RMS ~0.09: inside every threshold.
    text = _cjk(14) + "。"
    audio = _audio(seconds=14 * 0.30, rms=0.09)
    _ADAPTER.validate_nonstreaming_audio(audio, _SR, _request(text))  # must not raise


def test_english_text_passes_through_unvalidated():
    audio = _audio(seconds=0.5, rms=0.0)
    _ADAPTER.validate_nonstreaming_audio(audio, _SR, _request("Hello world"))


def test_empty_audio_passes_through():
    _ADAPTER.validate_nonstreaming_audio(np.zeros(0, dtype=np.float32), _SR, _request(_cjk(8)))


def test_guard_is_off_by_default(monkeypatch):
    monkeypatch.delenv("VLLM_OMNI_SPEECH_BADCASE_GUARD", raising=False)
    audio = _audio(seconds=8 * 0.80, rms=0.05)
    _ADAPTER.validate_nonstreaming_audio(audio, _SR, _request(_cjk(8) + "。"))


@pytest.mark.parametrize("value", ["0", "false", "no", "off", "OFF", " False ", "", "2", "enabled"])
def test_non_truthy_values_keep_guard_off(monkeypatch, value):
    monkeypatch.setenv("VLLM_OMNI_SPEECH_BADCASE_GUARD", value)
    audio = _audio(seconds=8 * 0.80, rms=0.05)
    _ADAPTER.validate_nonstreaming_audio(audio, _SR, _request(_cjk(8) + "。"))


@pytest.mark.parametrize("value", ["1", "true", "on", "yes", " 1 ", "TRUE", "On"])
def test_truthy_values_enable_guard(monkeypatch, value):
    monkeypatch.setenv("VLLM_OMNI_SPEECH_BADCASE_GUARD", value)
    audio = _audio(seconds=8 * 0.80, rms=0.05)
    with pytest.raises(TTSGenerationError, match="melodization"):
        _ADAPTER.validate_nonstreaming_audio(audio, _SR, _request(_cjk(8) + "。"))


def test_rejection_log_does_not_expose_input_text(caplog):
    secret = "绝密用户输入文本请勿写入日志"
    audio = _audio(seconds=len(secret) * 0.80, rms=0.05)
    # vLLM's logger chain sets propagate=False; attach the caplog handler
    # directly unless this environment propagates to the root logger.
    attached = not voxcpm2.logger.propagate
    if attached:
        voxcpm2.logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.WARNING, logger=voxcpm2.logger.name):
            with pytest.raises(TTSGenerationError, match="melodization"):
                _ADAPTER.validate_nonstreaming_audio(audio, _SR, _request(secret), request_id="speech-test-123")
    finally:
        if attached:
            voxcpm2.logger.removeHandler(caplog.handler)
    messages = {r.getMessage() for r in caplog.records if "badcase guard rejected" in r.getMessage()}
    assert len(messages) == 1
    msg = next(iter(messages))
    assert "speech-test-123" in msg
    assert "duration=" in msg
    assert "rms=" in msg
    assert "melodization" in msg
    assert secret not in msg
    assert "绝密" not in msg


def test_threshold_constants_are_the_calibrated_band():
    assert (_BADCASE_MAX_S_PER_CHAR, _BADCASE_MARGIN_S) == (0.64, 0.4)
    assert (_BADCASE_MIN_S_PER_CHAR, _BADCASE_SILENCE_RMS) == (0.10, 0.004)


def test_spoken_cjk_count_uses_the_normalized_text():
    assert spoken_cjk_count("我有3个苹果", _FakeNormalizer()) == 6
    assert spoken_cjk_count("我有3个苹果", None) == 5
    assert spoken_cjk_count("Hello world", _FakeNormalizer()) == 0


def test_mixed_digit_text_is_judged_on_the_spoken_text(monkeypatch):
    monkeypatch.setattr(voxcpm2, "_text_normalizer", lambda: _FakeNormalizer())
    audio = _audio(seconds=5 * 0.75, rms=0.09)
    _ADAPTER.validate_nonstreaming_audio(audio, _SR, _request("我有3个苹果"))  # must not raise


def test_raw_text_denominator_would_false_reject_the_same_audio(monkeypatch):
    monkeypatch.setattr(voxcpm2, "_text_normalizer", lambda: _FakeNormalizer())
    audio = _audio(seconds=5 * 0.75, rms=0.09)
    with pytest.raises(TTSGenerationError, match="melodization"):
        _ADAPTER.validate_nonstreaming_audio(audio, _SR, _request("我有个苹果"))  # 5 spoken chars only


def test_spoken_units_count_covers_cjk_and_non_cjk_words():
    assert spoken_units_count("你好，welcome to our service.", None) == 6
    assert spoken_units_count("Hello world", None) == 2
    assert spoken_units_count("我有3个苹果", _FakeNormalizer()) == 6
    assert spoken_units_count("我有3个苹果", None) == 6


def test_mixed_language_speech_passes_with_non_cjk_units():
    # 2 CJK chars + 4 Latin words = 6 units: 2.5 s exceeds the old 2-char
    # melodization bound (1.68 s) but passes the unit-based bound (4.24 s).
    text = "你好，welcome to our service."
    audio = _audio(seconds=2.5, rms=0.09)
    _ADAPTER.validate_nonstreaming_audio(audio, _SR, _request(text))


def test_mixed_language_melodization_is_still_detected():
    text = "你好，welcome to our service."
    audio = _audio(seconds=5.0, rms=0.09)
    with pytest.raises(TTSGenerationError, match="melodization"):
        _ADAPTER.validate_nonstreaming_audio(audio, _SR, _request(text))


def test_rejection_message_reflects_retry_eligibility():
    text = _cjk(8) + "。"
    audio = _audio(seconds=8 * 0.80, rms=0.05)
    with pytest.raises(TTSGenerationError, match="retrying generation"):
        _ADAPTER.validate_nonstreaming_audio(audio, _SR, _request(text))
    with pytest.raises(TTSGenerationError, match="not retrying"):
        _ADAPTER.validate_nonstreaming_audio(audio, _SR, OpenAICreateSpeechRequest(input=text, seed=7))
    with pytest.raises(TTSGenerationError, match="not retrying"):
        _ADAPTER.validate_nonstreaming_audio(audio, _SR, OpenAICreateSpeechRequest(input=text, max_new_tokens=64))

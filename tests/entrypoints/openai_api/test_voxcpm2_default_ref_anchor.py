# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Unit tests for the VoxCPM2 default reference anchor (zero-shot)."""

import wave
from pathlib import Path

import numpy as np
import pytest

from vllm_omni.entrypoints.openai.tts_adapters.voxcpm2 import (
    _default_ref_anchor,
    resolve_ref_with_default_anchor,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_SR = 48000


def _write_wav(path: Path, seconds: float = 0.1) -> None:
    pcm = (np.sin(2.0 * np.pi * 220.0 * np.arange(int(seconds * _SR), dtype=np.float64) / _SR) * 8000.0).astype(
        np.int16
    )
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(_SR)
        w.writeframes(pcm.tobytes())


def _profile() -> dict:
    return {"voice_name_lower": "uploaded"}


@pytest.fixture(autouse=True)
def _clear_anchor_cache():
    _default_ref_anchor.cache_clear()
    yield
    _default_ref_anchor.cache_clear()


def test_unset_env_returns_none(monkeypatch):
    monkeypatch.delenv("VLLM_OMNI_SPEECH_DEFAULT_REF_WAV", raising=False)
    assert _default_ref_anchor() is None


def test_unreadable_path_warns_and_returns_none(monkeypatch, tmp_path):
    monkeypatch.setenv("VLLM_OMNI_SPEECH_DEFAULT_REF_WAV", str(tmp_path / "missing.wav"))
    assert _default_ref_anchor() is None


def test_valid_wav_is_cached(monkeypatch, tmp_path):
    _write_wav(tmp_path / "anchor.wav")
    monkeypatch.setenv("VLLM_OMNI_SPEECH_DEFAULT_REF_WAV", str(tmp_path / "anchor.wav"))
    first = _default_ref_anchor()
    assert first is not None
    data, sr = first
    assert sr == _SR
    assert isinstance(data, bytes) and len(data) > 0
    second = _default_ref_anchor()
    assert second is first


def test_zero_shot_request_is_anchored(monkeypatch, tmp_path):
    _write_wav(tmp_path / "anchor.wav")
    monkeypatch.setenv("VLLM_OMNI_SPEECH_DEFAULT_REF_WAV", str(tmp_path / "anchor.wav"))
    monkeypatch.delenv("VLLM_OMNI_SPEECH_DEFAULT_REF_TEXT", raising=False)
    ref_audio, ref_sr, ref_text, anchored = resolve_ref_with_default_anchor(None, None, None, None)
    assert anchored is True
    assert ref_audio == _default_ref_anchor()[0]
    assert ref_sr == _SR
    assert ref_text is None


def test_anchor_text_env_fills_missing_ref_text(monkeypatch, tmp_path):
    _write_wav(tmp_path / "anchor.wav")
    monkeypatch.setenv("VLLM_OMNI_SPEECH_DEFAULT_REF_WAV", str(tmp_path / "anchor.wav"))
    monkeypatch.setenv("VLLM_OMNI_SPEECH_DEFAULT_REF_TEXT", "锚点转写文本")
    _, _, ref_text, anchored = resolve_ref_with_default_anchor(None, None, None, None)
    assert anchored is True
    assert ref_text == "锚点转写文本"


def test_request_ref_text_wins_over_the_env(monkeypatch, tmp_path):
    _write_wav(tmp_path / "anchor.wav")
    monkeypatch.setenv("VLLM_OMNI_SPEECH_DEFAULT_REF_WAV", str(tmp_path / "anchor.wav"))
    monkeypatch.setenv("VLLM_OMNI_SPEECH_DEFAULT_REF_TEXT", "env text")
    _, _, ref_text, anchored = resolve_ref_with_default_anchor("request text", None, None, None)
    assert anchored is True
    assert ref_text == "request text"


def test_own_reference_beats_the_anchor(monkeypatch, tmp_path):
    _write_wav(tmp_path / "anchor.wav")
    monkeypatch.setenv("VLLM_OMNI_SPEECH_DEFAULT_REF_WAV", str(tmp_path / "anchor.wav"))
    ref_audio, ref_sr, ref_text, anchored = resolve_ref_with_default_anchor(None, b"own-ref-bytes", 24000, None)
    assert anchored is False
    assert ref_audio == b"own-ref-bytes"
    assert ref_sr == 24000
    assert ref_text is None


def test_uploaded_voice_profile_beats_the_anchor(monkeypatch, tmp_path):
    _write_wav(tmp_path / "anchor.wav")
    monkeypatch.setenv("VLLM_OMNI_SPEECH_DEFAULT_REF_WAV", str(tmp_path / "anchor.wav"))
    ref_audio, ref_sr, ref_text, anchored = resolve_ref_with_default_anchor(None, None, None, _profile())
    assert anchored is False
    assert ref_audio is None
    assert ref_sr is None
    assert ref_text is None

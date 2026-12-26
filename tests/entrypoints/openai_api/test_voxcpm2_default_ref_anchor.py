# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Unit tests for the VoxCPM2 default reference anchor (zero-shot)."""

import wave
from pathlib import Path

import numpy as np
import pytest

from vllm_omni.entrypoints.openai.tts_adapters.voxcpm2 import (
    _default_ref_anchor,
    anchor_cache_created_at,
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


def test_named_voice_that_cannot_load_raises_instead_of_anchor(monkeypatch, tmp_path):
    _write_wav(tmp_path / "anchor.wav")
    monkeypatch.setenv("VLLM_OMNI_SPEECH_DEFAULT_REF_WAV", str(tmp_path / "anchor.wav"))
    with pytest.raises(ValueError, match="could not be loaded"):
        resolve_ref_with_default_anchor(None, None, None, None, request_voice="picked-voice")


def test_default_voice_placeholder_is_anchored(monkeypatch, tmp_path):
    _write_wav(tmp_path / "anchor.wav")
    monkeypatch.setenv("VLLM_OMNI_SPEECH_DEFAULT_REF_WAV", str(tmp_path / "anchor.wav"))
    ref_audio, ref_sr, _ref_text, anchored = resolve_ref_with_default_anchor(
        None, None, None, None, request_voice="default"
    )
    assert anchored is True
    assert ref_audio is not None
    assert ref_sr == _SR


def test_anchor_cache_key_discriminates_transcripts():
    assert anchor_cache_created_at(None) == 0
    assert anchor_cache_created_at("same text") == anchor_cache_created_at("same text")
    assert anchor_cache_created_at("text a") != anchor_cache_created_at("text b")


def _write_stereo_wav(path: Path, seconds: float = 0.1) -> None:
    n = int(seconds * _SR)
    t = np.arange(n) / _SR
    left = (np.sin(2.0 * np.pi * 220.0 * t) * 16000.0).astype(np.int16)
    right = (np.sin(2.0 * np.pi * 440.0 * t) * 16000.0).astype(np.int16)
    interleaved = np.empty(n * 2, dtype=np.int16)
    interleaved[0::2] = left
    interleaved[1::2] = right
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(_SR)
        w.writeframes(interleaved.tobytes())


def test_loader_mixes_stereo_down_to_mono(monkeypatch, tmp_path):
    _write_stereo_wav(tmp_path / "stereo.wav", seconds=0.1)
    monkeypatch.setenv("VLLM_OMNI_SPEECH_DEFAULT_REF_WAV", str(tmp_path / "stereo.wav"))
    data, sr = _default_ref_anchor()
    assert sr == _SR
    frames = len(data) // 4
    assert frames == int(0.1 * _SR)
    mono = np.frombuffer(data, dtype=np.float32)
    assert mono.shape == (frames,)
    n = int(0.1 * _SR)
    t = np.arange(n) / _SR
    left = (np.sin(2.0 * np.pi * 220.0 * t) * 16000.0).astype(np.int16)
    right = (np.sin(2.0 * np.pi * 440.0 * t) * 16000.0).astype(np.int16)
    expected = (left.astype(np.float64) + right.astype(np.float64)) / 2.0 / 32768.0
    assert mono == pytest.approx(expected.astype(np.float32), abs=1e-6)


def test_loader_decodes_24bit(monkeypatch, tmp_path):
    n = 4800
    values = np.linspace(-4000000, 4000000, n).astype(np.int64)
    raw = np.empty(n * 3, dtype=np.uint8)
    v = values.astype(np.int32)
    raw[0::3] = (v & 0xFF).astype(np.uint8)
    raw[1::3] = ((v >> 8) & 0xFF).astype(np.uint8)
    raw[2::3] = ((v >> 16) & 0xFF).astype(np.uint8)
    with wave.open(str(tmp_path / "a24.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(3)
        w.setframerate(_SR)
        w.writeframes(raw.tobytes())
    monkeypatch.setenv("VLLM_OMNI_SPEECH_DEFAULT_REF_WAV", str(tmp_path / "a24.wav"))
    data, sr = _default_ref_anchor()
    assert sr == _SR
    mono = np.frombuffer(data, dtype=np.float32)
    expected = (values.astype(np.float32) / 8388608.0).reshape(-1, 1).mean(axis=1)
    assert mono == pytest.approx(expected, abs=1e-6)

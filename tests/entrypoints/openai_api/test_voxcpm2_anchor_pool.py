# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Unit tests for the VoxCPM2 anchor pool (zero-shot round-robin)."""

import itertools
import sys
import types
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest
from vllm_omni.entrypoints.openai.tts_adapters import voxcpm2
from vllm_omni.entrypoints.openai.tts_adapters.voxcpm2 import (
    VoxCPM2Adapter,
    _anchor_pool,
    anchor_cache_created_at,
    resolve_ref_with_anchor_pool,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_SR = 48000


def _write_wav(path: Path, freq: float = 220.0, seconds: float = 0.1) -> None:
    pcm = (np.sin(2.0 * np.pi * freq * np.arange(int(seconds * _SR), dtype=np.float64) / _SR) * 8000.0).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(_SR)
        w.writeframes(pcm.tobytes())


def _profile() -> dict:
    return {"voice_name_lower": "uploaded"}


@pytest.fixture(autouse=True)
def _clear_anchor_pool():
    _anchor_pool.cache_clear()
    voxcpm2._ANCHOR_POOL_CURSOR = itertools.count()
    yield
    _anchor_pool.cache_clear()
    voxcpm2._ANCHOR_POOL_CURSOR = itertools.count()


def test_unset_env_returns_none(monkeypatch):
    monkeypatch.delenv("VLLM_OMNI_SPEECH_ANCHOR_POOL", raising=False)
    assert _anchor_pool() is None


def test_unreadable_dir_warns_and_returns_none(monkeypatch, tmp_path):
    monkeypatch.setenv("VLLM_OMNI_SPEECH_ANCHOR_POOL", str(tmp_path / "missing"))
    assert _anchor_pool() is None


def test_pool_loads_sorted_wavs_and_skips_non_clips(monkeypatch, tmp_path):
    _write_wav(tmp_path / "b.wav", freq=440.0)
    _write_wav(tmp_path / "a.wav", freq=220.0)
    (tmp_path / "notes.txt").write_text("not a clip", encoding="utf-8")
    (tmp_path / "broken.wav").write_text("not a wav", encoding="utf-8")
    monkeypatch.setenv("VLLM_OMNI_SPEECH_ANCHOR_POOL", str(tmp_path))
    pool = _anchor_pool()
    assert pool is not None
    assert [clip[0] for clip in pool] == ["a.wav", "b.wav"]
    assert all(clip[2] == _SR for clip in pool)


def test_unsupported_sample_width_clip_is_skipped(monkeypatch, tmp_path):
    with wave.open(str(tmp_path / "u8.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(_SR)
        w.writeframes(b"\x80" * 4800)
    monkeypatch.setenv("VLLM_OMNI_SPEECH_ANCHOR_POOL", str(tmp_path))
    assert _anchor_pool() is None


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
    _write_stereo_wav(tmp_path / "stereo.wav")
    monkeypatch.setenv("VLLM_OMNI_SPEECH_ANCHOR_POOL", str(tmp_path))
    pool = _anchor_pool()
    assert pool is not None and len(pool) == 1
    data, sr = pool[0][1], pool[0][2]
    assert sr == _SR
    frames = len(data) // 4
    assert frames == int(0.1 * _SR)
    mono = np.frombuffer(data, dtype=np.float32)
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
    monkeypatch.setenv("VLLM_OMNI_SPEECH_ANCHOR_POOL", str(tmp_path))
    pool = _anchor_pool()
    assert pool is not None and len(pool) == 1
    data, sr = pool[0][1], pool[0][2]
    assert sr == _SR
    mono = np.frombuffer(data, dtype=np.float32)
    expected = (values.astype(np.float32) / 8388608.0).reshape(-1, 1).mean(axis=1)
    assert mono == pytest.approx(expected, abs=1e-6)


def test_round_robin_visits_each_member_in_order(monkeypatch, tmp_path):
    for name, freq in (("a.wav", 220.0), ("b.wav", 330.0), ("c.wav", 440.0)):
        _write_wav(tmp_path / name, freq=freq)
    monkeypatch.setenv("VLLM_OMNI_SPEECH_ANCHOR_POOL", str(tmp_path))
    pool = _anchor_pool()
    names = []
    for i in range(4):
        ref_audio, ref_sr, _ref_text, anchor_speaker = resolve_ref_with_anchor_pool(None, None, None, None)
        assert ref_audio is not None and ref_sr == _SR
        assert anchor_speaker is not None
        names.append(anchor_speaker)
        expected_idx = i % 3
        assert anchor_speaker == f"default_ref_anchor_{expected_idx}_{pool[expected_idx][0]}"
        assert ref_audio == pool[expected_idx][1]
    assert len(set(names[:3])) == 3
    assert names[3] == names[0]


def test_pool_text_env_fills_missing_ref_text_and_request_text_wins(monkeypatch, tmp_path):
    _write_wav(tmp_path / "a.wav")
    monkeypatch.setenv("VLLM_OMNI_SPEECH_ANCHOR_POOL", str(tmp_path))
    monkeypatch.setenv("VLLM_OMNI_SPEECH_ANCHOR_POOL_TEXT", "pool transcript")
    _, _, ref_text, anchor_speaker = resolve_ref_with_anchor_pool(None, None, None, None)
    assert anchor_speaker is not None
    assert ref_text == "pool transcript"
    _, _, ref_text, anchor_speaker = resolve_ref_with_anchor_pool("request text", None, None, None)
    assert anchor_speaker is not None
    assert ref_text == "request text"


def test_own_reference_beats_the_pool(monkeypatch, tmp_path):
    _write_wav(tmp_path / "a.wav")
    monkeypatch.setenv("VLLM_OMNI_SPEECH_ANCHOR_POOL", str(tmp_path))
    ref_audio, ref_sr, ref_text, anchor_speaker = resolve_ref_with_anchor_pool(None, b"own-ref-bytes", 24000, None)
    assert anchor_speaker is None
    assert ref_audio == b"own-ref-bytes"
    assert ref_sr == 24000
    assert ref_text is None


def test_voice_profile_beats_the_pool(monkeypatch, tmp_path):
    _write_wav(tmp_path / "a.wav")
    monkeypatch.setenv("VLLM_OMNI_SPEECH_ANCHOR_POOL", str(tmp_path))
    ref_audio, ref_sr, ref_text, anchor_speaker = resolve_ref_with_anchor_pool(None, None, None, _profile())
    assert anchor_speaker is None
    assert ref_audio is None
    assert ref_sr is None
    assert ref_text is None


def test_named_voice_that_cannot_load_raises_instead_of_pool(monkeypatch, tmp_path):
    _write_wav(tmp_path / "a.wav")
    monkeypatch.setenv("VLLM_OMNI_SPEECH_ANCHOR_POOL", str(tmp_path))
    with pytest.raises(ValueError, match="could not be loaded"):
        resolve_ref_with_anchor_pool(None, None, None, None, request_voice="picked-voice")


def test_named_voice_without_a_pool_is_left_unchanged(monkeypatch):
    monkeypatch.delenv("VLLM_OMNI_SPEECH_ANCHOR_POOL", raising=False)
    assert resolve_ref_with_anchor_pool(None, None, None, None, request_voice="alice") == (None, None, None, None)


def test_named_voice_without_a_readable_pool_is_left_unchanged(monkeypatch, tmp_path):
    monkeypatch.setenv("VLLM_OMNI_SPEECH_ANCHOR_POOL", str(tmp_path / "missing"))
    assert resolve_ref_with_anchor_pool(None, None, None, None, request_voice="alice") == (None, None, None, None)


def test_default_voice_placeholder_is_anchored(monkeypatch, tmp_path):
    _write_wav(tmp_path / "a.wav")
    monkeypatch.setenv("VLLM_OMNI_SPEECH_ANCHOR_POOL", str(tmp_path))
    ref_audio, ref_sr, _ref_text, anchor_speaker = resolve_ref_with_anchor_pool(
        None, None, None, None, request_voice="default"
    )
    assert ref_audio is not None and ref_sr == _SR
    assert anchor_speaker == "default_ref_anchor_0_a.wav"


def test_anchor_cache_key_discriminates_transcripts():
    assert anchor_cache_created_at(None) == 0
    assert anchor_cache_created_at("same text") == anchor_cache_created_at("same text")
    assert anchor_cache_created_at("text a") != anchor_cache_created_at("text b")


@pytest.mark.asyncio
async def test_warmup_primes_untagged_then_prewarms_each_pool_member(monkeypatch, tmp_path):
    for name in ("a.wav", "b.wav", "c.wav"):
        _write_wav(tmp_path / name)
    monkeypatch.setenv("VLLM_OMNI_SPEECH_ANCHOR_POOL", str(tmp_path))
    calls: list[tuple[str | None, bool]] = []

    class _FakeServer:
        model_name = "test-model"

        async def _generate_audio_bytes(self, request, request_id=None):
            calls.append((request_id, getattr(adapter, "_anchor_cache_untagged", False)))
            return b"", "audio/wav"

    adapter = object.__new__(VoxCPM2Adapter)
    adapter.ctx = SimpleNamespace(server=_FakeServer())
    await adapter.warmup()
    assert calls == [
        ("speech-warmup-prime", True),
        ("speech-warmup-0", False),
        ("speech-warmup-1", False),
        ("speech-warmup-2", False),
    ]
    assert adapter._anchor_cache_untagged is False
    # Warmup resets rotation so the first live request starts at the first sorted clip.
    _ref_audio, _ref_sr, _ref_text, anchor_speaker = resolve_ref_with_anchor_pool(None, None, None, None)
    assert anchor_speaker == "default_ref_anchor_0_a.wav"


@pytest.mark.asyncio
async def test_warmup_runs_once_without_a_pool(monkeypatch):
    monkeypatch.delenv("VLLM_OMNI_SPEECH_ANCHOR_POOL", raising=False)
    calls: list[tuple[str | None, bool]] = []

    class _FakeServer:
        model_name = "test-model"

        async def _generate_audio_bytes(self, request, request_id=None):
            calls.append((request_id, getattr(adapter, "_anchor_cache_untagged", False)))
            return b"", "audio/wav"

    adapter = object.__new__(VoxCPM2Adapter)
    adapter.ctx = SimpleNamespace(server=_FakeServer())
    await adapter.warmup()
    assert calls == [("speech-warmup", False)]


@pytest.mark.asyncio
async def test_build_prompt_tags_live_anchor_and_skips_prime_and_own_reference(monkeypatch, tmp_path):
    _write_wav(tmp_path / "a.wav")
    monkeypatch.setenv("VLLM_OMNI_SPEECH_ANCHOR_POOL", str(tmp_path))
    monkeypatch.delenv("VLLM_OMNI_SPEECH_ANCHOR_POOL_TEXT", raising=False)
    captured: list[dict] = []

    def fake_build_voxcpm2_prompt(**kwargs):
        captured.append(kwargs)
        return {"additional_information": {}}

    fake_talker = types.ModuleType("vllm_omni.model_executor.models.voxcpm2.voxcpm2_talker")
    setattr(fake_talker, "build_voxcpm2_prompt", fake_build_voxcpm2_prompt)
    monkeypatch.setitem(sys.modules, "vllm_omni.model_executor.models.voxcpm2.voxcpm2_talker", fake_talker)

    class _Server:
        async def _resolve_ref_audio_array(self, ref_audio):
            return np.zeros(16, dtype=np.float32), _SR, None

    ctx = SimpleNamespace(
        server=_Server(),
        engine_client=SimpleNamespace(model_config=SimpleNamespace(hf_config=object())),
    )
    adapter = VoxCPM2Adapter(ctx)
    adapter._tokenizer = object()
    adapter._split_map = {}
    adapter._encode = lambda text: []

    # Warmup prime: anchored (the clip reaches the prompt builder) but untagged.
    adapter._anchor_cache_untagged = True
    prime_prompt = await adapter._build_prompt(OpenAICreateSpeechRequest(input="你好"))
    assert prime_prompt["additional_information"] == {}
    assert captured[-1]["ref_audio"] is not None

    # Live zero-shot: per-member speaker-cache tag + transcript discriminator.
    adapter._anchor_cache_untagged = False
    live_prompt = await adapter._build_prompt(OpenAICreateSpeechRequest(input="你好", ref_text="转写"))
    live_tags = live_prompt["additional_information"]
    assert live_tags["voice_name"] == "default_ref_anchor_0_a.wav"
    assert live_tags["voice_created_at"] == anchor_cache_created_at("转写")
    assert captured[-1]["ref_text"] == "转写"

    # Own reference audio bypasses the pool and gets no anchor tag.
    own_prompt = await adapter._build_prompt(
        OpenAICreateSpeechRequest(input="你好", ref_audio="data:audio/wav;base64,AAAA")
    )
    assert "voice_name" not in own_prompt["additional_information"]
    assert "voice_created_at" not in own_prompt["additional_information"]

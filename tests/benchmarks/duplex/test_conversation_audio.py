# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import base64
import json
import wave

import numpy as np
import pytest

from vllm_omni.benchmarks.duplex.conversation_audio import ConversationAudio

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.benchmark]


def _read(path, channels, rate):
    with wave.open(str(path), "rb") as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (channels, 2, rate)
        return np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")


def test_conversation_keeps_overlap_and_underruns(tmp_path):
    rate = 1000
    user = np.full(145, 100, dtype="<i2")

    def packet(value, frames):
        pcm = np.full(frames, value, dtype="<i2").tobytes()
        return {"delta": base64.b64encode(pcm).decode()}

    output = tmp_path / "sample.json"
    ConversationAudio(
        user.tobytes(),
        rate,
        rate,
        ((0.05, "first", packet(200, 30)), (0.06, "first", packet(300, 20)), (0.13, "second", packet(400, 20))),
    ).write(output)

    expected_user = np.pad(user, (0, 5))
    expected_assistant = np.zeros(150, dtype="<i2")
    expected_assistant[50:80] = 200
    expected_assistant[80:100] = 300
    expected_assistant[130:150] = 400
    np.testing.assert_array_equal(_read(tmp_path / "sample.user.wav", 1, rate), expected_user)
    np.testing.assert_array_equal(_read(tmp_path / "sample.assistant.wav", 1, rate), expected_assistant)
    stereo = _read(tmp_path / "sample.conversation.wav", 2, rate).reshape(-1, 2)
    np.testing.assert_array_equal(stereo, np.column_stack((expected_user, expected_assistant)))
    timeline = json.loads((tmp_path / "sample.timeline.json").read_text(encoding="utf-8"))
    assert timeline["sample_rate_hz"] == rate
    assert timeline["user_frames"] == 145
    assert timeline["assistant_wav"] == "sample.assistant.wav"
    assert [(chunk["response_id"], chunk["chunk_index"], chunk["arrival_s"]) for chunk in timeline["chunks"]] == [
        ("first", 0, 0.05),
        ("first", 1, 0.06),
        ("second", 0, 0.13),
    ]
    for chunk, expected_range, value in zip(
        timeline["chunks"], [(50, 80), (80, 100), (130, 150)], [200, 300, 400], strict=True
    ):
        start, end = chunk["playback_start_frame"], chunk["playback_end_frame"]
        assert (start, end) == expected_range
        assert chunk["source_frames"] == end - start
        assert chunk["source_sample_rate_hz"] == rate
        assert (stereo[start:end, 1] == value).all()


def test_listen_only_resamples_user_and_preserves_silent_assistant(tmp_path):
    user = np.full(1600, 100, dtype="<i2")
    ConversationAudio(user.tobytes(), 16000, 24000, ()).write(tmp_path / "sample.json")
    stereo = _read(tmp_path / "sample.conversation.wav", 2, 24000).reshape(-1, 2)
    assert stereo.shape == (2400, 2)
    assert stereo[100:2300, 0].min() >= 99
    assert not stereo[:, 1].any()
    timeline = json.loads((tmp_path / "sample.timeline.json").read_text(encoding="utf-8"))
    assert timeline["chunks"] == []


def test_timeline_maps_source_frames_to_resampled_wav(tmp_path):
    pcm = np.full(160, 700, dtype="<i2").tobytes()
    event = {"delta": base64.b64encode(pcm).decode(), "sample_rate_hz": 16000}
    ConversationAudio(b"", 16000, 24000, ((0.025, "response", event),)).write(tmp_path / "sample.json")
    timeline = json.loads((tmp_path / "sample.timeline.json").read_text(encoding="utf-8"))
    (chunk,) = timeline["chunks"]
    assert (chunk["source_frames"], chunk["source_sample_rate_hz"]) == (160, 16000)
    assert (chunk["playback_start_frame"], chunk["playback_end_frame"]) == (600, 840)
    rendered = _read(tmp_path / timeline["assistant_wav"], 1, 24000)
    assert len(rendered) == 840
    assert not rendered[:600].any()
    assert rendered[600:].all()

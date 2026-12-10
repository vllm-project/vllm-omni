# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import base64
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
        ((0.05, packet(200, 30)), (0.06, packet(300, 20)), (0.13, packet(400, 20))),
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


def test_listen_only_resamples_user_and_preserves_silent_assistant(tmp_path):
    user = np.full(1600, 100, dtype="<i2")
    ConversationAudio(user.tobytes(), 16000, 24000, ()).write(tmp_path / "sample.json")
    stereo = _read(tmp_path / "sample.conversation.wav", 2, 24000).reshape(-1, 2)
    assert stereo.shape == (2400, 2)
    assert stereo[100:2300, 0].min() >= 99
    assert not stereo[:, 1].any()

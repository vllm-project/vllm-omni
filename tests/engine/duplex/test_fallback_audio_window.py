# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest

from vllm_omni.engine.duplex.config import DuplexSessionConfig
from vllm_omni.engine.duplex.fallback import FALLBACK_AUDIO_PAYLOAD_KEY
from vllm_omni.engine.duplex.session.engine_session import DuplexEngineSession

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_unbacked_input_stays_available_for_late_transcription():
    session = DuplexEngineSession(session_id="test", config=DuplexSessionConfig())
    committed = session.commit_audio_input()
    session.register_history_item("input", committed.message)
    assert session.fallback_history == ()
    part = session.input_audio_part("input")
    assert part is not None
    assert session.update_input_transcript("input", "hello", audio_part=part)
    assert session.fallback_history[0]["content"] == "hello"


@pytest.mark.parametrize(("size", "expected"), [(16, 4), (3 * 1024 * 1024, 2), (9 * 1024 * 1024, 1)])
def test_fallback_replay_bounds_storage_and_snapshot_without_losing_items(size, expected):
    session = DuplexEngineSession(session_id="test", config=DuplexSessionConfig())
    for i in range(20):
        payload = {"audio": f"{i:02}".ljust(size, "A"), "sample_rate_hz": 16000}
        committed = session.commit_audio_input(transcript=f"question {i}", fallback_audio_payload=payload)
        session.register_history_item(f"user-{i}", committed.message)
        session.append_history_message({"role": "assistant", "content": f"answer {i}"})

    retained = session._conversation.fallback_audio_payloads
    snapshot = session.fallback_history
    replay = [m[FALLBACK_AUDIO_PAYLOAD_KEY] for m in snapshot if FALLBACK_AUDIO_PAYLOAD_KEY in m]
    assert sum(len(p["audio"]) for p in retained.values()) == size * expected
    assert sum(len(p["audio"]) for p in replay) == size * expected
    assert [int(p["audio"][:2]) for p in replay] == list(range(20 - expected, 20))
    assert [m["content"] for m in snapshot[1::2]] == [f"answer {i}" for i in range(20)]
    assert [m["content"] for m in snapshot[::2][:-expected]] == [f"question {i}" for i in range(20 - expected)]
    assert session.input_audio_part("user-0") is not None
    assert session.delete_history_item("user-19")
    assert len(retained) == expected - 1

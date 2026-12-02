# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import base64
from types import SimpleNamespace
from typing import Any

import pytest

from vllm_omni.engine.duplex.commands import Commit, DuplexCommandError
from vllm_omni.engine.duplex.realtime_commands import translate_realtime_command
from vllm_omni.engine.duplex.session import runner as runner_module
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.input import MiniCPMO45PcmAppendBuffer
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.voice_retrieval import VoiceHistory, VoiceMatches
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.window_plan import prepare_stage0_window

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class RecordingRetriever:
    def __init__(self):
        self.queries = []

    def index(self, media, pcm_f32le, frames):
        return len(pcm_f32le), len(frames)

    def query(self, voice, candidates):
        self.queries.append((voice, candidates))
        return VoiceMatches(((1, 1.0, 1.0), (99, 1.0, 1.0)), restore_opening=True)


def media(samples, value=1, *, frames=(), speech=True):
    return {
        "audio": base64.b64encode(bytes([value]) * samples * 4).decode("ascii"),
        "format": "pcm_f32le",
        "sample_rate_hz": 16000,
        "video_frames": list(frames),
        "is_speech": speech,
    }


def test_retrieval_uses_full_voice_and_excludes_shared_audio_and_padding():
    buffer = MiniCPMO45PcmAppendBuffer()
    history = VoiceHistory(f"{__name__}.RecordingRetriever")
    first = buffer.append(media(16000, frames=["frame"]), chunk_period_ms=1000)
    archived: dict[str, Any] = {"append_seq": 1}
    history.observe({"payload": first}, archived)
    assert archived["voice_history"].feature == (64000, 1)
    assert archived["voice_history"].media.end_ms == 1000

    second = buffer.append(media(16000, 2), chunk_period_ms=1000)
    history.observe({"payload": second}, {"append_seq": 2})
    assert buffer.append(media(123, 3, speech=False), chunk_period_ms=1000) is None
    commit = buffer.prepare_commit(operation_id="end", chunk_period_ms=1000)
    query_payload = {"payload": commit.payload}
    result = history.finish(query_payload, {1: archived}, [])
    assert result.scores == ((1, 1.0, 1.0),)
    assert result.restore_opening
    assert len(history.provider.queries) == 1
    query, candidates = history.provider.queries[0]
    assert query.pcm_f32le == bytes([2]) * 64000 + bytes([3]) * 492
    assert candidates == (archived["voice_history"],)
    assert not history.finish(query_payload, {}, []).scores
    assert len(history.provider.queries) == 1


def test_clear_drops_old_query_without_dropping_history():
    history = VoiceHistory(f"{__name__}.RecordingRetriever")
    audio = media(100)
    audio.update(real_audio_samples=100, voice_query_spans=[(0, 100, True)], voice_input_generation=0)
    indexed: dict[str, Any] = {"append_seq": 1}
    history.observe({"payload": audio}, indexed)
    tail = {**audio, "voice_input_generation": 1, "voice_query_spans": []}
    assert not history.finish({"payload": tail}, {1: indexed}, []).scores
    assert not history.provider.queries
    assert indexed["voice_history"].media.has_audio


def test_scheduler_restore_only_after_final_voice_and_uses_host_sources():
    provider = f"{__name__}.RecordingRetriever"
    config = {
        "duplex_voice_retriever": provider,
        "duplex_window_config": {
            "sliding_window_mode": "evidence",
            "evidence_query_retrieval": True,
            "basic_window_high_tokens": 100,
            "basic_window_low_tokens": 80,
            "evidence_history_tokens": 40,
        },
    }
    history = VoiceHistory(provider)
    archived = {}
    for seq in (1, 2):
        unit = {
            "append_seq": seq,
            "length": 20,
            "modality_costs": (8, 8),
            "salience": (1.0, 1.0),
            "evidence_score": 1.0,
        }
        audio = media(16000, frames=["frame"])
        history.observe({"payload": {**audio, "real_audio_samples": 16000}}, unit)
        archived[seq] = unit
    voice = {**media(100), "real_audio_samples": 100, "voice_query_spans": [(0, 100, True)]}
    session = SimpleNamespace(
        _minicpmo45_memory_archive=archived,
        _minicpmo45_voice_history=history,
        _minicpmo45_window_units=[
            {"append_seq": 3, "length": 20, "salience": (0.5, 0.5), "evidence_score": 0.5, "historical": True},
            {"append_seq": 4, "length": 20, "salience": (0.5, 0.5), "evidence_score": 0.5, "historical": True},
        ],
        _minicpmo45_window_open_start=40,
        model_intermediate_buffer={"duplex": {"payload": voice}},
        num_prompt_tokens=58,
        num_computed_tokens=58,
    )
    duplex = {"data_plane": True, "seq": 6, "runtime_config": config, "payload": voice, "final": True}
    update = SimpleNamespace(prompt_token_ids=[0] * 10, model_intermediate_buffer={"duplex": duplex})
    assert prepare_stage0_window(session, update, segment_output_ids=[])
    plan = duplex["stage0_window"]
    assert isinstance(plan, dict)
    assert plan["retrieval_history"] == [(1, "av", 20), (2, "av", 20)]
    assert plan["retrieval_keep"][:2] == [(-1, 0, 0, 20), (-2, 0, 0, 20)]


def test_native_ws_final_commit_builds_standard_payload():
    command = translate_realtime_command({"type": "input_audio_buffer.commit", "final": True, "response_create": True})
    assert isinstance(command, Commit)
    assert command.payload() == {"type": "input_audio_buffer.commit", "final": True, "response_create": True}


@pytest.mark.parametrize("field", ["memory_relevance", "memory_restore_opening"])
def test_native_ws_commit_rejects_client_history_decisions(field):
    with pytest.raises(DuplexCommandError, match="server-owned"):
        translate_realtime_command({"type": "input_audio_buffer.commit", field: None})
    assert isinstance(translate_realtime_command({"type": "input_audio_buffer.commit"}), Commit)


@pytest.mark.asyncio
@pytest.mark.parametrize("retrieval_enabled", [False, True])
async def test_native_vad_releases_listen_hint_on_retrieval_turn_commit(monkeypatch, retrieval_enabled):
    buffer = MiniCPMO45PcmAppendBuffer()
    payload = {**media(100), "force_listen": True}
    assert buffer.append(payload, chunk_period_ms=1000) is None
    committed = []

    async def commit(event):
        reservation = buffer.prepare_commit(operation_id="vad", chunk_period_ms=1000)
        committed.append(reservation.payload)
        assert event == {"response_create": True}

    monkeypatch.setattr(
        runner_module,
        "resolve_commit",
        lambda projector, command: SimpleNamespace(events=[], payload={"response_create": command.create_response}),
    )
    runner = SimpleNamespace(
        _session_auto_responds=lambda: True,
        _server_controls_voice_boundary=lambda: retrieval_enabled,
        _emit_events=lambda events: None,
        _require_projector=lambda: None,
        _on_commit=commit,
        model_state=SimpleNamespace(audio_buffer=buffer),
    )
    result = SimpleNamespace(should_commit=True, create_response=True)
    await runner_module.DuplexSessionRunner._maybe_commit_vad_turn(runner, result)
    if retrieval_enabled:
        assert len(committed) == 1
        assert committed[0]["force_listen"] is False
        assert committed[0]["real_audio_samples"] == 100
    else:
        assert not committed


def test_preview_and_final_confirmation_use_distinct_pcm_snapshots():
    from threading import Event

    complete = Event()

    class AsyncRecorder(RecordingRetriever):
        def prepare(self, voice, candidates):
            complete.set()
            return voice.pcm_f32le

        def confirm(self, voice, candidates, prepared):
            assert prepared == bytes([2]) * 256000
            assert voice.pcm_f32le == prepared + bytes([3]) * 492
            return super().query(voice, candidates)

    history = VoiceHistory(f"{__name__}.RecordingRetriever")
    history.provider = AsyncRecorder()
    previous = {
        **media(16000, frames=["frame"]),
        "real_audio_samples": 16000,
        "voice_query_spans": [],
        "voice_input_generation": 0,
    }
    unit = {"append_seq": 1}
    history.observe({"payload": previous, "seq": 1}, unit)
    archive = {1: unit}
    prefix = {
        **media(64000, 2),
        "real_audio_samples": 64000,
        "voice_query_spans": [(0, 64000, True)],
        "voice_input_generation": 0,
    }
    history.observe({"payload": prefix, "seq": 2}, {"append_seq": 2})
    history.prepare(archive)
    assert complete.wait(5)
    assert history.preview.result(timeout=5) == bytes([2]) * 256000
    assert not history.provider.queries
    tail = {
        **media(123, 3),
        "real_audio_samples": 123,
        "voice_query_spans": [(0, 123, True)],
        "voice_input_generation": 0,
    }
    result = history.finish({"payload": tail, "seq": 3}, archive, [])
    assert result.scores == ((1, 1.0, 1.0),)
    assert history.preview is None


def test_streaming_query_ends_with_the_tail_and_cannot_be_reused():
    class Stream:
        def prepare(self, voice, candidates):
            assert len(candidates) == 1
            self.prefix = voice.pcm_f32le

        def confirm(self, voice, candidates, _prepared):
            assert voice.pcm_f32le == self.prefix + bytes([3]) * 492
            return VoiceMatches(((1, 0.8, None),))

    class Provider(RecordingRetriever):
        def start_query(self):
            return Stream()

    buffer = MiniCPMO45PcmAppendBuffer()
    history = VoiceHistory(f"{__name__}.RecordingRetriever")
    history.provider = Provider()
    archived: dict[str, Any] = {"append_seq": 1}
    camera = buffer.append(media(16000, frames=["frame"]), chunk_period_ms=1000)
    history.observe({"payload": camera}, archived)
    mic = buffer.append(media(16000, 2), chunk_period_ms=1000)
    history.observe({"payload": mic}, {"append_seq": 2})
    archive = {1: archived}
    history.prepare(archive)
    history.preview.result(timeout=5)
    assert history.online_query.prefix == bytes([2]) * 64000

    assert buffer.append(media(123, 3), chunk_period_ms=1000) is None
    tail = buffer.prepare_commit(operation_id="final", chunk_period_ms=1000).payload
    assert history.finish({"payload": tail}, archive, []).scores == ((1, 0.8, None),)
    assert history.online_query is None
    assert history.preview is None


@pytest.mark.parametrize("matching_packet_digest", [True, False])
def test_server_ingress_transcript_is_used_only_for_the_exact_turn(matching_packet_digest):
    from hashlib import sha256

    class Provider(RecordingRetriever):
        projected = None

        def query_transcript(self, text, candidates):
            self.projected = text
            return VoiceMatches(((1, 0.5, None),))

    buffer = MiniCPMO45PcmAppendBuffer()
    history = VoiceHistory(f"{__name__}.RecordingRetriever")
    history.provider = Provider()
    archived: dict[str, Any] = {"append_seq": 1}
    camera = buffer.append(media(16000, frames=["frame"]), chunk_period_ms=1000)
    history.observe({"payload": camera}, archived)
    voice = bytes([2]) * 64000
    mic = buffer.append(media(16000, 2), chunk_period_ms=1000)
    history.observe({"payload": mic}, {"append_seq": 2})
    assert buffer.append(media(123, 3), chunk_period_ms=1000) is None
    tail = buffer.prepare_commit(operation_id="commit", chunk_period_ms=1000).payload
    full_voice = voice + bytes([3]) * 492
    tail["server_voice_query"] = {
        "text": "where was the older object",
        "sample_rate": 16000,
        "pcm_sha256": sha256(full_voice if matching_packet_digest else voice).hexdigest(),
    }
    result = history.finish({"payload": tail}, {1: archived}, [])
    if matching_packet_digest:
        assert history.provider.projected == tail["server_voice_query"]["text"]
        assert history.provider.queries == []
        assert result.scores == ((1, 0.5, None),)
    else:
        assert history.provider.projected is None
        assert history.provider.queries[0][0].pcm_f32le == full_voice
        assert result.scores == ((1, 1.0, 1.0),)


@pytest.mark.asyncio
@pytest.mark.parametrize("has_archive", [False, True])
async def test_ingress_confirmation_requires_archive_readiness(has_archive):
    class Frontend:
        calls = 0

        async def finish(self):
            self.calls += 1
            return {"pcm_sha256": "test"}

    frontend = Frontend()
    runner = SimpleNamespace(
        _voice_query_frontend=frontend,
        model_state=SimpleNamespace(voice_archive_ready=has_archive),
    )
    result = await runner_module.DuplexSessionRunner._finish_voice_packets(runner)
    assert frontend.calls == int(has_archive)
    assert bool(result) is has_archive
    assert runner._voice_query_frontend is None

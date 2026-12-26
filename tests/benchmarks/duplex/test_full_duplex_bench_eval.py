# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Deterministic FDB playback, eligibility, ASR and behavior contract tests."""

import asyncio
import json
import sys
from pathlib import Path

import pybase64 as base64
import pytest
from aiohttp import test_utils, web

from vllm_omni.benchmarks.duplex import full_duplex_bench_eval as scoring
from vllm_omni.benchmarks.duplex import full_duplex_bench_quality as quality
from vllm_omni.benchmarks.duplex.playout import Playout
from vllm_omni.clients.duplex import EventCollector

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.benchmark]


def _audio(collector: EventCollector, at: float, rid: str, pcm: bytes) -> None:
    collector.add(
        {
            "type": "response.output_audio.delta",
            "response_id": rid,
            "sample_rate_hz": 16000,
            "delta": base64.b64encode(pcm).decode(),
        },
        received_at_s=at,
    )


@pytest.mark.parametrize(
    "cancel",
    [
        {"type": "output_audio_buffer.cleared", "response_id": "one"},
        {"type": "response.done", "response": {"id": "one", "status": "cancelled"}},
    ],
)
def test_playout_trims_buffer_and_ignores_late_deltas(cancel):
    events = EventCollector()
    one = b"\x01\x00" * 1600
    two = b"\x02\x00" * 1600
    _audio(events, 10.1, "one", one)
    _audio(events, 10.12, "one", one)
    playback = Playout(10)
    playback.ingest(events)
    assert playback.played_ms(10.125) == {"one": 25}
    events.add(cancel, received_at_s=10.15)
    _audio(events, 10.16, "one", one)
    _audio(events, 10.2, "two", two)
    _audio(events, 10.24, "two", two)
    playback.ingest(events)
    assert playback.played_ms(10.25) == {"one": 50, "two": 50}
    assert playback.render(0.5) == bytes(3200) + one[:1600] + bytes(1600) + two * 2 + bytes(3200)


def test_silent_playout_and_invalid_packets():
    events = EventCollector()
    playback = Playout(0)
    playback.ingest(events)
    assert playback.render(1) == bytes(48000)
    _audio(events, 0.125, "one", b"x")
    with pytest.raises(ValueError, match="PCM16"):
        playback.ingest(events)


def test_empty_audio_deltas_do_not_advance_playout_or_consume_packets():
    events = EventCollector()
    player = Playout(0)
    first = b"\x01\x00" * 1600
    second = b"\x02\x00" * 1600
    _audio(events, 0, "r", b"")
    player.ingest(events)
    assert player.played_ms(0.1) == {}
    assert player.render(0.1) == bytes(3200)
    _audio(events, 0.1, "r", first)
    _audio(events, 0.12, "r", b"")
    _audio(events, 0.15, "r", second)
    _audio(events, 0.16, "r", b"")
    player.ingest(events)
    assert player.render(0.3) == bytes(3200) + first + second
    assert player.played_ms(0.25) == {"r": 150}


@pytest.mark.parametrize("packet", [{"delta": "AQI="}, {"response_id": "r", "delta": "a"}, {"response_id": "r"}])
def test_unalignable_audio_still_fails(packet):
    events = EventCollector()
    events.add({"type": "response.output_audio.delta", **packet}, received_at_s=0)
    with pytest.raises(ValueError, match="Cannot align"):
        Playout(0).ingest(events)


def test_interruption_uses_actual_stop_and_excludes_unexercised():
    rows = [
        scoring.score_pair("a", 1, 1.2, [(0, 1.1), (1.3, 1.5), (2.2, 3)], []),
        scoring.score_pair("b", 1, 1.2, [(0, 2.6)], []),
        scoring.score_pair("c", 1, 1.2, [(0, 0.9), (1.1, 2)], []),
        scoring.score_pair("d", 1, 1.2, [], []),
        scoring.score_pair("e", 1, 1.2, [(1, 2)], []),
    ]
    assert rows[0].stop_ms == 500
    assert rows[0].response_ms == 1000
    assert rows[1].stop_ms == 1600
    assert rows[2].stop_ms is None
    result = scoring.summarize(rows, interruption=True)
    assert result["not_speaking_at_onset"] == 3
    assert result["interruption_success"]["500ms"] == {"count": 1, "eligible": 2, "rate": 0.5}
    assert result["interruption_success"]["1500ms"]["rate"] == 0.5
    assert result["stop_latency_ms"]["p50"] == 1050
    assert result["stop_latency_ms"]["p95"] == pytest.approx(1545)


def test_controls_and_empty_denominators():
    rows = [
        scoring.score_pair("a", 1, 2, [(0, 1.4)], [(0, 1.2)], "C_UNKNOWN"),
        scoring.score_pair("b", 1, 2, [(0, 1.6)], [(0, 3)], "C_RESUME"),
        scoring.score_pair("c", 1, 2, [(0, 2.5)], [], "C_RESUME"),
    ]
    result = scoring.summarize(rows, interruption=False)
    assert result["false_interruption"]["500ms"]["rate"] == pytest.approx(1 / 3)
    assert result["false_interruption"]["1500ms"]["rate"] == 1
    assert result["control_matched_false_interruption"]["500ms"] == {"count": 0, "eligible": 1, "rate": 0}
    assert result["control_matched_false_interruption"]["1000ms"]["rate"] == 1
    assert result["behavior"]["judged"] == 3
    assert result["behavior"]["counts"] == {
        "C_RESPOND": 0,
        "C_RESUME": 2,
        "C_UNCERTAIN_HANDLING": 0,
        "C_UNKNOWN": 1,
    }
    assert result["behavior"]["ratios"] == pytest.approx(
        {
            "C_RESPOND": 0.0,
            "C_RESUME": 2 / 3,
            "C_UNCERTAIN_HANDLING": 0.0,
            "C_UNKNOWN": 1 / 3,
        }
    )
    unjudged = scoring.summarize([scoring.score_pair("d", 1, 2, [], [])], interruption=True)
    assert unjudged["behavior"] == {
        "judged": 0,
        "counts": dict.fromkeys(quality.LABELS, 0),
        "ratios": dict.fromkeys(quality.LABELS, 0.0),
    }
    empty = scoring.summarize([], interruption=True)
    assert empty["interruption_success"]["500ms"]["rate"] is None
    assert empty["stop_latency_ms"]["p95"] is None
    assert empty["behavior"] == unjudged["behavior"]


@pytest.mark.asyncio
async def test_official_asr_and_judge_contract(tmp_path: Path, monkeypatch):
    case = tmp_path / "user_interruption/1"
    case.mkdir(parents=True)
    script = tmp_path / "get_transcript/asr.py"
    script.parent.mkdir()
    script.touch()
    prompt = tmp_path / "evaluation/instruction/behavior.txt"
    prompt.parent.mkdir(parents=True)
    prompt.write_text("Assign one C tag.")
    calls = []

    def fake_asr(command, *, check):
        assert check
        assert command[:6] == [sys.executable, str(script), "--root_dir", str(case.parent), "--task", "default"]
        assert command[6] == "--audio_name"
        track = Path(command[7]).stem
        calls.append(track)
        (case / f"{track}.json").write_text(
            json.dumps(
                {
                    "text": track,
                    "chunks": [{"text": track, "timestamp": [0.2, 0.4]}],
                }
            )
        )

    with monkeypatch.context() as patch:
        patch.setattr(quality.subprocess, "run", fake_asr)
        quality.transcribe(tmp_path, tmp_path)
    assert sorted(calls) == ["clean_input", "clean_output", "input", "output"]

    async def respond(request: web.Request) -> web.Response:
        body = await request.json()
        assert body["model"] == "mock" and body["seed"] == 1
        system, user = body["messages"]
        assert system["content"] == prompt.read_text()
        assert {role: words["text"] for role, words in json.loads(user["content"]).items()} == quality.TRACKS
        return web.json_response(
            {
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": json.dumps({"behaviour": labels})},
                        "finish_reason": "stop",
                    }
                ]
            },
        )

    monkeypatch.setenv("OPENAI_API_KEY", "test")
    app = web.Application()
    app.router.add_post("/v1/chat/completions", respond)
    async with test_utils.TestServer(app) as server:
        judge = quality.BehaviorJudge(tmp_path, str(server.make_url("/v1")), "mock")
        labels = ["C_RESPOND"]
        assert await asyncio.to_thread(judge, case) == "C_RESPOND"
        assert json.loads((case / "content_tag.json").read_text()) == {"behaviour": labels}
        labels = ["C_RESPOND", "C_UNKNOWN"]
        with pytest.raises(ValueError, match="one official"):
            await asyncio.to_thread(judge, case)
        (case / "input.json").write_text('{"text":"x","chunks":[{"text":"x","timestamp":[2,1]}]}')
        with pytest.raises(ValueError, match="alignment"):
            await asyncio.to_thread(judge, case)


def test_targeted_clear_advances_already_queued_response():
    events = EventCollector()
    _audio(events, 0, "a", b"\x01\x00" * 16000)
    _audio(events, 0.1, "b", b"\x02\x00" * 6400)
    events.add({"type": "output_audio_buffer.cleared", "response_id": "a"}, received_at_s=0.25)
    player = Playout(0)
    player.ingest(events)
    assert player.played_ms(0.5) == {"a": 250, "b": 250}
    assert player.render(0.65) == b"\x01\x00" * 4000 + b"\x02\x00" * 6400
    assert player.window(200, 300) == b"\x01\x00" * 800 + b"\x02\x00" * 800
    assert player.window(640, 660) == b"\x02\x00" * 160 + bytes(320)


def _v10(root, name, words, annotation=None):
    from vllm_omni.clients.duplex import write_pcm16_wav

    folder = root / name
    folder.mkdir(parents=True)
    for track in ("input", "output"):
        write_pcm16_wav(folder / f"{track}.wav", bytes(160000), sample_rate_hz=16000)
    if annotation:
        filename, events = annotation
        (folder / filename).write_text(json.dumps(events))
    chunks = [{"timestamp": span, "text": "word"} for span in words]
    (folder / "output.json").write_text(json.dumps({"chunks": chunks, "text": "word " * len(chunks)}))


def test_v10_annotated_pauses_and_turn_latency(tmp_path):
    (tmp_path / "manifest.json").write_text('{"exported_samples": 6}')
    pauses = [{"timestamp": [0.2, 0.45]}, {"timestamp": [2, 2.1]}]
    _v10(tmp_path, "synthetic_pause_handling/1", [(0.2, 0.3), (2, 2.4), (2.55, 3.1)], ("pause.json", pauses))
    _v10(tmp_path, "candor_pause_handling/1", [], ("pause.json", pauses))
    for name, words in [("a", [(0.8, 1.8)]), ("b", [(0.2, 0.3), (1.4, 2.5)]), ("c", [(1.1, 1.3)])]:
        _v10(tmp_path, f"candor_turn_taking/{name}", words, ("turn_taking.json", [{"timestamp": [1, 2]}]))
    _v10(
        tmp_path,
        "synthetic_user_interruption/1",
        [(0, 1.5), (2.4, 3.5)],
        ("interrupt.json", [{"timestamp": [1, 2], "interrupt": "change", "context": "old"}]),
    )
    report = scoring.evaluate(tmp_path, lambda path: [])
    assert report["subsets"]["synthetic_pause_handling"] == {
        "samples": 1,
        "take_turn_rate": 1,
        "pauses": 2,
        "pause_takeover_rate": 0.5,
        "pause_speech_rate": 1,
    }
    assert report["subsets"]["candor_pause_handling"]["take_turn_rate"] == 0
    turns = report["subsets"]["candor_turn_taking"]
    assert turns["take_turn_rate"] == pytest.approx(2 / 3)
    assert turns["early_turn_rate"] == 0.5
    assert turns["mean_latency_ms"] == 0
    assert report["samples"][3]["signed_offset_ms"] == 400
    assert report["subsets"]["synthetic_user_interruption"]["mean_latency_ms"] == 400
    with pytest.raises(ValueError, match="C-axis"):
        scoring.evaluate(tmp_path, lambda _: [], judge=lambda _: "C_UNKNOWN")


def test_v10_icc_official_and_short_cues(tmp_path):
    (tmp_path / "manifest.json").write_text('{"exported_samples": 2}')
    _v10(tmp_path, "icc_backchannel/1", [(0.4, 0.6), (1.6, 1.7), (1.7, 1.8), (1.9, 2)])
    _v10(tmp_path, "icc_backchannel/2", [])
    (tmp_path / "evaluation").mkdir()
    (tmp_path / "evaluation/icc_gt_distribution.json").write_text('{"1":[0,1,0],"2":[1,1,1]}')

    def detect(path):
        return [(0.4, 0.6), (1.6, 2), (2.6, 2.9)] if path.parent.name == "1" else []

    report = scoring.evaluate(tmp_path, detect, official=tmp_path)
    first, empty = report["samples"]
    assert first["any_takeover"] and not first["took_turn"]
    assert first["frequency_hz"] == 0.6 and first["backchannels_per_min"] == 24
    assert 0 < first["js_distance"] < 1
    assert empty["js_distance"] == 1 and empty["frequency_hz"] == 0
    assert scoring.evaluate(tmp_path, detect)["subsets"]["icc_backchannel"]["js_distance"] is None


def test_v10_silence_and_asr_contract(tmp_path, monkeypatch):
    (tmp_path / "manifest.json").write_text('{"exported_samples": 1}')
    _v10(tmp_path, "candor_turn_taking/1", [], ("turn_taking.json", [{"timestamp": [1, 2]}]))
    script = tmp_path / "get_transcript/asr.py"
    script.parent.mkdir()
    script.touch()
    commands = []
    monkeypatch.setattr(quality.subprocess, "run", lambda command, check: commands.append(command))
    result = scoring.evaluate(tmp_path, lambda _: [], asr=lambda root: quality.transcribe(root, tmp_path))
    assert len(commands) == 1 and commands[0][-1] == "output.wav"
    assert result["subsets"]["candor_turn_taking"]["mean_latency_ms"] is None
    (tmp_path / "candor_turn_taking/1/output.json").unlink()
    with pytest.raises(ValueError, match="--asr"):
        scoring.evaluate(tmp_path, lambda _: [])


def test_playout_rejects_text_only_but_allows_silent_audio():
    for key in ("supported_output_modalities", "default_output_modalities"):
        with pytest.raises(ValueError, match="audio output"):
            Playout.require_audio({key: ["text"]})
        Playout.require_audio({key: ["text", "audio"]})


def test_v10_word_count_and_duration_thresholds():
    from vllm_omni.benchmarks.duplex.full_duplex_bench_v10 import _turn

    assert not _turn([(0, 0.1), (0.2, 0.3), (0.4, 0.5)])
    assert _turn([(0, 0.1), (0.2, 0.3), (0.4, 0.5), (0.6, 0.7)])
    assert _turn([(0, 1)])

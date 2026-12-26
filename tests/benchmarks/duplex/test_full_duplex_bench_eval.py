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
    assert result["behavior"]["ratios"]["C_RESUME"] == pytest.approx(2 / 3)
    empty = scoring.summarize([], interruption=True)
    assert empty["interruption_success"]["500ms"]["rate"] is None
    assert empty["stop_latency_ms"]["p95"] is None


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

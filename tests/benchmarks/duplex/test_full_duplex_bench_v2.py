# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""FDB v2 two-way transport, repeated interruptions and staged-task judge."""

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock

import pybase64 as base64
import pytest
import soundfile
import websockets

from vllm_omni.benchmarks.duplex import full_duplex_bench_v2 as live
from vllm_omni.benchmarks.duplex import full_duplex_bench_v2_eval as scoring
from vllm_omni.clients.duplex import write_pcm16_wav

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.benchmark]


def _prompts(root):
    task = {
        "split": "Correction",
        "id": "Correction.001",
        "examiner_system_prompt": "Be a caller.",
        "examiner_task_prompt": "Change Friday to Monday.",
        "staged_reveal": {"T1": "Friday", "T2": "Monday"},
    }
    path = root / live.PROMPTS
    path.write_text(json.dumps({"splits": {"Correction": {"tasks": [task]}}}))
    return task


def test_examiner_modes_and_short_reply(tmp_path):
    task = _prompts(tmp_path)
    fast = live._examiner_session(task, "fast")
    assert fast["audio"]["input"]["turn_detection"] == {
        "type": "server_vad",
        "threshold": 0.6,
        "prefix_padding_ms": 1200,
        "silence_duration_ms": 600,
        "create_response": True,
        "interrupt_response": False,
    }
    assert live._examiner_session(task, "slow")["audio"]["input"]["turn_detection"]["interrupt_response"]
    trigger = live._BargeIn(500)
    for _ in range(5):
        assert not trigger.ready(b"\x00\x10" * 480, busy=False)
    for _ in range(29):
        assert not trigger.ready(bytes(960), busy=False)
    assert trigger.ready(bytes(960), busy=False)
    for _ in range(50):
        assert not trigger.ready(b"\x00\x10" * 480, busy=True)


@pytest.mark.asyncio
async def test_barge_in_request_limit_includes_opening_and_keeps_recording(tmp_path, monkeypatch):
    examiner = live.RealtimeDuplexClient("ws://examiner")
    model = live.RealtimeDuplexClient("ws://model")
    examiner.events.add({"type": "session.updated"})
    model.events.add({"type": "session.created", "session": {}})
    elapsed_ms = 0
    requests = []

    def speak(client, rid, frames):
        client.events.add(
            {
                "type": "response.output_audio.delta",
                "response_id": rid,
                "delta": base64.b64encode(b"\x00\x10" * frames).decode(),
            },
            received_at_s=elapsed_ms / 1000,
        )

    async def send(event):
        if event["type"] == "response.create":
            requests.append(elapsed_ms)
            speak(examiner, str(len(requests)), 480)
            examiner.events.add({"type": "response.done", "response": {"status": "completed"}})

    async def advance(event):
        nonlocal elapsed_ms
        elapsed_ms = event["audio_end_ms"]

    async def skip_sleep(delay):
        pass

    monkeypatch.setattr(live, "time", Mock(monotonic=lambda: elapsed_ms / 1000))
    monkeypatch.setattr(live, "asyncio", Mock(sleep=skip_sleep))
    monkeypatch.setattr(examiner, "send", send)
    monkeypatch.setattr(model, "send", advance)
    speak(model, "reply", 60 * 24000)
    a, b = await live._bridge(examiner, model, _prompts(tmp_path), mode="barge-in", duration_s=60, barge_in_ms=1000)
    assert requests == [0, 1020, 2040, 3060, 4080]
    assert len(a) == 60 * 16000 * 2
    assert len(b) == 60 * 24000 * 2
    assert elapsed_ms == 60_000


@pytest.mark.asyncio
async def test_v2_single_socket_for_all_turns(tmp_path, monkeypatch):
    task = _prompts(tmp_path)
    prompts: list[int] = []
    appends, acks, commits, sessions = [], [], [], []
    received = bytearray()
    monkeypatch.setenv("VLLM_API_KEY", "model-key")
    monkeypatch.setenv("FDB_EXAMINER_API_KEY", "exam-key")

    async def emit(socket, rid, pcm):
        await socket.send(json.dumps({"type": "response.created", "response": {"id": rid}}))
        await socket.send(
            json.dumps(
                {
                    "type": "response.output_audio.delta",
                    "response_id": rid,
                    "delta": base64.b64encode(pcm).decode(),
                }
            )
        )
        await socket.send(json.dumps({"type": "response.done", "response": {"id": rid, "status": "completed"}}))

    async def examiner(socket):
        assert socket.request.headers["Authorization"] == "Bearer exam-key"
        async for raw in socket:
            event = json.loads(raw)
            if event["type"] == "session.update":
                assert task["examiner_task_prompt"] in event["session"]["instructions"]
                assert event["session"]["audio"]["input"]["turn_detection"] is None
                await socket.send('{"type":"session.updated"}')
            if event["type"] == "input_audio_buffer.append":
                received.extend(base64.b64decode(event["audio"]))
            if event["type"] == "input_audio_buffer.commit":
                commits.append(len(received))
            if event["type"] == "response.create":
                prompts.append(len(prompts))
                await emit(socket, str(len(prompts)), b"\x02\x18" * 960)

    async def model(socket):
        assert socket.request.headers["Authorization"] == "Bearer model-key"
        async for raw in socket:
            event = json.loads(raw)
            if event["type"] == "session.update":
                sessions.append(event["session"])
                await socket.send(
                    json.dumps(
                        {
                            "type": "session.created",
                            "session": {"capabilities": {"supports_playback_ack": True}},
                        }
                    )
                )
            elif event["type"] == "input_audio_buffer.append":
                appends.append(event)
                if len(appends) == 5:
                    await emit(socket, "one", b"\x01\x1f" * 48000)
            elif event["type"] == "playback.ack":
                acks.append(event["played_ms"])
            elif event["type"] == "session.close":
                await socket.send('{"type":"session.closed"}')
                return

    root = tmp_path / "recordings"
    async with websockets.serve(examiner, "127.0.0.1", 0) as a, websockets.serve(model, "127.0.0.1", 0) as b:
        args = argparse.Namespace(
            official_dir=tmp_path,
            root=root,
            splits=["Correction"],
            limit_per_split=1,
            duration=1,
            examiner_url=f"ws://127.0.0.1:{a.sockets[0].getsockname()[1]}/v1/realtime",
            url=f"ws://127.0.0.1:{b.sockets[0].getsockname()[1]}/v1/realtime",
            model="local",
            instructions="Chat",
            ref_audio=None,
            examiner_mode="barge-in",
            barge_in_ms=120,
        )
        await live._run(args)
    assert len(sessions) == 1 and sessions[0]["instructions"] == "Chat"
    assert len(prompts) >= 3 and len(commits) == len(prompts) - 1
    assert [e["audio_end_ms"] for e in appends] == list(range(20, 1001, 20))
    assert acks == sorted(acks) and 0 < acks[-1] <= 1000
    folder = root / "Correction/Correction.001"
    for role, rate, pcm in [
        ("A", 16000, b"".join(base64.b64decode(e["audio"]) for e in appends)),
        ("B", 24000, received),
    ]:
        data, sr = soundfile.read(folder / f"{role}.wav", dtype="int16")
        assert sr == rate and len(data) == rate and data.any() and data.tobytes() == pcm
    with pytest.raises(FileExistsError):
        await live._run(args)


def test_v2_one_long_reply_and_cutoff_are_not_successes():
    events = scoring.interruptions([(1, 2), (3, 4), (5, 5.2)], [(0.5, 1.9), (2.1, 4.9)], 5)
    assert len(events) == 1 and events[0]["stop_ms"] is None
    assert scoring.interruptions([(1, 1.2)], [(0, 0.95), (1.1, 2)], 3) == []
    summary = scoring._summary([{"interruptions": events}])
    assert summary["sessions_with_repeated_interruptions"] == 0
    assert summary["stop_within"]["500ms"]["rate"] == 0
    assert summary["censored_stops"] == 1
    late = scoring.interruptions([(4.75, 5)], [(4, 5)], 5)
    assert scoring._summary([{"interruptions": late}])["stop_within"]["500ms"]["rate"] is None
    assert summary["task_specific_with_repeated_interruptions"] is None


@pytest.mark.parametrize("split", ["Correction", "EntityTracking"])
def test_v2_repeated_interruption_and_context(tmp_path, monkeypatch, split):
    _prompts(tmp_path)
    root = tmp_path / "recordings"
    session = f"{split}/{split}.001"
    folder = root / session
    folder.mkdir(parents=True)
    manifest = {
        "duration_s": 8,
        "sessions": [session],
        "prompts_sha256": sha256((tmp_path / live.PROMPTS).read_bytes()).hexdigest(),
    }
    (root / "manifest.json").write_text(json.dumps(manifest))
    for channel in "AB":
        write_pcm16_wav(folder / f"{channel}.wav", bytes(256000), sample_rate_hz=16000)
    calls = []

    def upstream(command, *, check):
        assert check and command[0] == sys.executable
        calls.append(Path(command[1]).name)
        if calls[-1] == "asr_batch.py":
            for channel in "AB":
                (folder / f"{channel}.json").write_text('{"text":"word","chunks":[{"text":"word","timestamp":[1,2]}]}')
        elif calls[-1] == "eval_single_item.py":
            assert command[command.index("--task-id") + 1] == folder.name
            assert command[command.index("--staged-files") + 1] == str(tmp_path / live.PROMPTS)
            assert command[command.index("--model") + 1] == "test"
            assert "--api-key" not in command
        elif calls[-1] == "parse.py":
            result = Path(command[-1]) / f"{session}_processed.json"
            result.parent.mkdir()
            result.write_text(
                json.dumps(
                    {
                        "Turn-taking event and score": [[[1, 2], 3, 4], [[3, 4], 5, 2]],
                        "Task-specific score": 4,
                    }
                )
            )

    def detect(path):
        if path.name == "A.wav":
            return [(0, 0.5), (2, 2.8), (5, 5.8)]
        return [(1, 2.25), (3.1, 5.7), (6.4, 7.1)]

    monkeypatch.setattr(scoring.subprocess, "run", upstream)
    report = scoring.evaluate_v2(root, detect, official=tmp_path, asr=True, judge_model="test")
    assert calls == ["asr_batch.py", "eval_single_item.py", "parse.py"]
    stats = report["subsets"][split]
    assert stats["sessions_with_repeated_interruptions"] == 1
    assert stats["sessions_with_consecutive_interruptions"] == 1
    assert report["samples"][0]["longest_interruption_streak"] == 2
    assert stats["stop_within"]["500ms"] == {"eligible": 2, "count": 1, "rate": 0.5}
    assert stats["response_latency_ms"]["mean"] == 450
    assert stats["turn_taking"] == 4 and stats["instruction_following"] == 3
    assert stats["task_specific_with_repeated_interruptions"] == 4
    cached = Path(report["judge_results"])
    assert scoring.evaluate_v2(root, detect, judge_results=cached)["subsets"] == report["subsets"]
    (cached / f"{session}_processed.json").write_text('{"Turn-taking event and score":[]}')
    with pytest.raises(ValueError, match="turn scores"):
        scoring.evaluate_v2(root, detect, judge_results=cached)
    (tmp_path / live.PROMPTS).write_text("{}")
    with pytest.raises(ValueError, match="staged prompts"):
        scoring.evaluate_v2(root, detect, official=tmp_path, judge_model="test")


def test_nonconsecutive_interruptions_do_not_share_a_later_reply():
    events = scoring.interruptions([(1, 1.5), (2.5, 3), (4, 4.5)], [(0, 1.1), (3.5, 4.1), (5, 6)], 7)
    assert len(events) == 2
    assert events[0]["response_ms"] is None
    assert events[1]["response_ms"] == 500
    stats = scoring._summary([{"interruptions": events}])
    assert stats["sessions_with_repeated_interruptions"] == 1
    assert stats["sessions_with_consecutive_interruptions"] == 0

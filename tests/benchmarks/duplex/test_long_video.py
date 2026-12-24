# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import json
import time

import pytest
import websockets
from PIL import Image

from vllm_omni.benchmarks.data_modules.long_video_dataset import load_video_questions
from vllm_omni.benchmarks.duplex.long_video_runner import PreparedVideo, prepare_video, run_video_question
from vllm_omni.benchmarks.duplex.long_video_serving import (
    LongVideoSampleRequest,
    extract_choice,
    finalize_long_video,
)
from vllm_omni.benchmarks.patch.patch import MixRequestFuncOutput, get_samples
from vllm_omni.entrypoints.cli.benchmark.cli_args import preprocess_serve_args
from vllm_omni.entrypoints.cli.benchmark.serve import OmniBenchmarkServingSubcommand
from vllm_omni.utils.tracking_parser import TrackingArgumentParser

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.benchmark]


def _annotation(tmp_path):
    (tmp_path / "video.mp4").touch()
    row = {
        "id": 37,
        "task": "EPM",
        "video": "video.mp4",
        "realtime": 315,
        "question": "Where is the object?",
        "options": ["box", "table", "carpet", "floor"],
        "gt": 2,
    }
    path = tmp_path / "annotations.json"
    path.write_text(json.dumps([row]))
    return path, row


def test_cli_routes_real_annotations(tmp_path):
    annotation, _ = _annotation(tmp_path)
    parser = TrackingArgumentParser()
    OmniBenchmarkServingSubcommand.add_cli_args(parser)
    args = parser.parse_args(
        [
            "--model",
            "test",
            "--backend",
            "openai-realtime-duplex",
            "--endpoint",
            "/v1/realtime",
            "--dataset-name",
            "ovo-bench",
            "--dataset-path",
            str(annotation),
            "--long-video-media-root",
            str(tmp_path),
            "--long-video-ids",
            "37",
            "--num-prompts",
            "0",
            "--disable-shuffle",
            "--long-video-output-dir",
            str(tmp_path / "outputs"),
        ]
    )
    preprocess_serve_args(args)
    assert args.max_concurrency == 1
    samples = get_samples(args, tokenizer=None)
    assert len(samples) == args.num_prompts == 1
    assert isinstance(samples[0], LongVideoSampleRequest)
    assert samples[0].case.id == "37"
    assert samples[0].case.end_s == 315
    assert samples[0].case.answer == "C"
    assert "gt" not in samples[0].case.prompt
    args.long_video_annotation_sha256 = "wrong-revision"
    with pytest.raises(ValueError, match="pinned dataset revision"):
        get_samples(args, tokenizer=None)


@pytest.mark.parametrize(
    "change",
    [
        {"video": "../outside.mp4"},
        {"realtime": float("nan")},
        {"gt": 9},
        {"gt": -1},
        {"gt": True},
        {"options": []},
        {"options": ["one"]},
        {"options": ["option"] * 27},
        {"options": ["one", "two"], "gt": 2},
        {"options": ["one", "two", "three"], "gt": 3},
        {"options": ["option"] * 5, "gt": 5},
    ],
)
def test_invalid_annotation_fails_before_inference(tmp_path, change):
    annotation, row = _annotation(tmp_path)
    annotation.write_text(json.dumps([{**row, **change}]))
    with pytest.raises(ValueError):
        load_video_questions(annotation, tmp_path, dataset="ovo-bench")


def test_missing_or_forward_task_is_not_silently_dropped(tmp_path):
    annotation, row = _annotation(tmp_path)
    annotation.write_text(json.dumps([{**row, "task": "REC"}]))
    with pytest.raises(ValueError, match="Missing or unsupported"):
        load_video_questions(annotation, tmp_path, dataset="ovo-bench", ids=["37"])


@pytest.mark.parametrize("folder", ["", "nested/short"])
def test_videomme_official_rows(tmp_path, folder):
    directory = tmp_path / folder
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "abc.mp4").touch()
    path = tmp_path / "mme.json"
    path.write_text(
        json.dumps(
            [
                {
                    "videoID": "abc",
                    "question_id": "322-2",
                    "task_type": "Temporal Reasoning",
                    "question": "Which order?",
                    "options": ["A. first", "B. second", "C. third", "D. fourth"],
                    "answer": "A",
                }
            ]
        )
    )
    (case,) = load_video_questions(path, tmp_path, dataset="videomme-streaming")
    assert case.end_s is None
    assert case.prompt.count("A. ") == 1
    assert case.id == "322-2"


@pytest.mark.parametrize("text,expected", [("</response> C", "C"), ("Answer: (B).", "B"), ("A or B", None), ("", None)])
def test_mcq_scoring(text, expected):
    assert extract_choice(text, "ABCD") == expected


@pytest.mark.parametrize("count", [2, 3, 4, 5])
def test_variable_option_counts_load_prompt_and_score(tmp_path, count):
    annotation, row = _annotation(tmp_path)
    row.update(options=[f"choice {i}" for i in range(count)], gt=count - 1)
    annotation.write_text(json.dumps([row]))
    (case,) = load_video_questions(annotation, tmp_path, dataset="ovo-bench")
    answer = chr(64 + count)
    outside = chr(65 + count)
    assert case.answer == answer
    assert f"{answer}. choice {count - 1}" in case.prompt
    assert f"or {answer})." in case.prompt
    assert outside not in case.prompt.rsplit("(", 1)[1]
    if count == 4:
        assert case.prompt.endswith("Answer with only the letter of the correct option (A, B, C, or D).")

    sample = LongVideoSampleRequest(prompt="", prompt_len=0, expected_output_len=0, case=case, output_dir=tmp_path)
    report = finalize_long_video(
        [sample] * 2,
        [
            MixRequestFuncOutput(success=True, generated_text=f"Answer: ({answer.lower()})."),
            MixRequestFuncOutput(success=True, generated_text=outside),
        ],
    )
    assert report["accuracy"] == 0.5
    assert report["valid_answers"] == 1
    assert report["completed"] == 2
    assert json.loads((tmp_path / "ovo-bench/0000-37/result.json").read_text())["prediction"] == answer
    assert json.loads((tmp_path / "ovo-bench/0001-37/result.json").read_text())["prediction"] is None


def test_nonfinite_metrics_preserve_other_questions_and_artifacts(tmp_path):
    annotation, _ = _annotation(tmp_path)
    (case,) = load_video_questions(annotation, tmp_path, dataset="ovo-bench")
    sample = LongVideoSampleRequest(prompt="", prompt_len=0, expected_output_len=0, case=case, output_dir=tmp_path)
    first = MixRequestFuncOutput(success=True, generated_text="C")
    first.long_video_result = {"session_metrics": {"values": [1.5, float("nan"), float("inf"), -float("inf")]}}
    first.long_video_events = [{"type": "response.done", "usage": {"duration": float("nan")}}]
    second = MixRequestFuncOutput(success=True, generated_text="A")

    report = finalize_long_video([sample, sample], [first, second])
    assert report["completed"] == 2 and report["accuracy"] == 0.5
    assert report["items"][0]["session_metrics"]["values"] == [1.5, None, None, None]
    folder = tmp_path / "ovo-bench/0000-37"
    assert json.loads((folder / "result.json").read_text())["session_metrics"] == report["items"][0]["session_metrics"]
    assert json.loads((folder / "events.json").read_text())[0]["usage"] == {"duration": None}
    assert json.loads((tmp_path / "accuracy.json").read_text())["accuracy"] == 0.5
    assert (folder / ".done").is_file() and (tmp_path / "ovo-bench/0001-37/.done").is_file()


def test_failed_and_invalid_answers_remain_in_denominator(tmp_path):
    annotation, _ = _annotation(tmp_path)
    (case,) = load_video_questions(annotation, tmp_path, dataset="ovo-bench")
    sample = LongVideoSampleRequest(prompt="", prompt_len=0, expected_output_len=0, case=case, output_dir=tmp_path)
    outputs = [
        MixRequestFuncOutput(success=True, generated_text="C"),
        MixRequestFuncOutput(success=True, generated_text="unsure"),
        MixRequestFuncOutput(success=False),
    ]
    report = finalize_long_video([sample] * 3, outputs)
    assert report["accuracy"] == 1 / 3
    assert report["completed"] == 2
    assert report["valid_answers"] == 1
    assert (tmp_path / "ovo-bench/0000-37/.done").is_file()
    assert (tmp_path / "ovo-bench/0002-37/.failed.json").is_file()
    assert json.loads((tmp_path / "ovo-bench/0002-37/result.json").read_text())["success"] is False
    assert json.loads((tmp_path / "accuracy.json").read_text())["samples"] == 3


def test_prefix_decoder_never_exposes_future_frames(tmp_path):
    from dataclasses import replace

    import av

    annotation, _ = _annotation(tmp_path)
    (case,) = load_video_questions(annotation, tmp_path, dataset="ovo-bench")
    with av.open(str(case.video), "w") as container:
        stream = container.add_stream("mpeg4", rate=10)
        stream.width = stream.height = 32
        stream.pix_fmt = "yuv420p"
        for index in range(20):
            frame = av.VideoFrame.from_image(Image.new("RGB", (32, 32), "red" if index < 10 else "blue"))
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    directory = tmp_path / "frames"
    directory.mkdir()
    prepared = prepare_video(replace(case, end_s=1.0), directory, fps=4, max_edge=16)
    assert prepared.duration_s == 1
    assert len(prepared.frames) == 4
    assert prepared.timestamps_s == pytest.approx((0, 0.3, 0.5, 0.8))
    for path in prepared.frames:
        with Image.open(path) as image:
            assert image.size == (16, 16)
            red, _, blue = image.getpixel((0, 0))
            assert red > 200 and blue < 20


def test_accuracy_file_failure_preserves_measurements(tmp_path, monkeypatch):
    from pathlib import Path

    annotation, _ = _annotation(tmp_path)
    (case,) = load_video_questions(annotation, tmp_path, dataset="ovo-bench")
    sample = LongVideoSampleRequest(prompt="", prompt_len=0, expected_output_len=0, case=case, output_dir=tmp_path)

    def fail_write(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_text", fail_write)
    report = finalize_long_video([sample], [MixRequestFuncOutput(success=True, generated_text="C")])
    assert report["accuracy"] == 1
    assert report["artifact_error"] == "disk full"


@pytest.mark.parametrize(
    ("fail", "response_delay", "pts_gap"),
    [(False, 0, False), (True, 0, False), (False, 0.6, False), (False, 0, True)],
)
@pytest.mark.parametrize("text_event", ["response.output_text.delta", "response.output_audio_transcript.delta"])
def test_real_websocket_replay_and_cleanup(tmp_path, monkeypatch, fail, response_delay, pts_gap, text_event):
    annotation, _ = _annotation(tmp_path)
    (case,) = load_video_questions(annotation, tmp_path, dataset="ovo-bench")
    frame = tmp_path / "frame.png"
    Image.new("RGB", (16, 16), "red").save(frame)
    if pts_gap:
        from dataclasses import replace
        from fractions import Fraction

        import av

        with av.open(str(case.video), "w") as container:
            stream = container.add_stream("mpeg4", rate=80)
            stream.width = stream.height = 32
            stream.pix_fmt = "yuv420p"
            stream.time_base = Fraction(1, 8000)
            for pts in (0, 4800, 4900, 6800, 7900):
                video_frame = av.VideoFrame.from_image(Image.new("RGB", (32, 32), "red"))
                video_frame.pts = pts
                video_frame.time_base = Fraction(1, 8000)
                for packet in stream.encode(video_frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        case = replace(case, end_s=1)
        directory = tmp_path / "frames"
        directory.mkdir()
        prepared = prepare_video(case, directory, fps=4, max_edge=16)
        assert prepared.timestamps_s == pytest.approx((0, 0.6, 0.6125, 0.85))
    else:
        prepared = PreparedVideo((frame, frame), 0.12, "test-digest", (0, 0.05))
        monkeypatch.setattr(
            "vllm_omni.benchmarks.duplex.long_video_runner.prepare_video", lambda *args, **kwargs: prepared
        )
    commands = []
    events: list[dict] = []

    async def exercise():
        async def handler(socket):
            query = False
            count = 0
            async for raw in socket:
                event = json.loads(raw)
                commands.append((time.perf_counter(), event))
                kind = event["type"]
                if kind == "session.update":
                    await socket.send(
                        json.dumps(
                            {
                                "type": "session.created",
                                "session": {
                                    "id": "session-test",
                                    "capabilities": {"optional_input_modalities": ["video", "text"]},
                                },
                            }
                        )
                    )
                elif kind == "conversation.item.create":
                    query = True
                    assert "carpet" in event["item"]["content"][0]["text"]
                    assert "answer" not in event["item"]
                elif kind == "input_audio_buffer.commit":
                    count += 1
                    rid = f"response-{count}"
                    await asyncio.sleep(response_delay)
                    if fail:
                        await socket.send(json.dumps({"type": "error", "error": {"message": "broken"}}))
                        continue
                    for reply in [
                        {"type": "response.created", "response": {"id": rid}},
                        {"type": text_event, "response_id": rid, "delta": "C" if query else ""},
                        {"type": "response.done", "response": {"id": rid, "status": "completed"}},
                    ]:
                        await socket.send(json.dumps(reply))
                elif kind == "session.close":
                    await socket.send(json.dumps({"type": "session.closed"}))

        async with websockets.serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            return await run_video_question(
                case,
                url=f"http://127.0.0.1:{port}/v1/realtime",
                model="test",
                fps=4 if pts_gap else 20,
                max_edge=16,
                timeout_s=1,
                extra_body={},
                events=events,
            )

    if fail:
        with pytest.raises(RuntimeError, match="broken"):
            asyncio.run(exercise())
    else:
        result = asyncio.run(exercise())
        assert result["text"] == "C"
        assert result["input_frames"] == len(prepared.frames)
        assert result["input_frame_timestamps_s"] == list(prepared.timestamps_s)
        if response_delay:
            assert result["elapsed_s"] > prepared.duration_s + 1
        assert 0 <= result["query_ttft_ms"] <= result["query_completion_ms"]
        appends = [when for when, event in commands if event["type"] == "input_audio_buffer.append"]
        for sent_at, timestamp in zip(appends[:-1], prepared.timestamps_s, strict=True):
            assert sent_at - appends[0] + 0.025 >= timestamp
        question_at = next(when for when, event in commands if event["type"] == "conversation.item.create")
        assert question_at - appends[0] + 0.025 >= prepared.duration_s
    assert commands[-1][1]["type"] == "session.close"
    assert any(event["type"] == ("error" if fail else "response.done") for event in events)


def test_request_timeout_marks_failure_and_joins_cleanup(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from vllm_omni.benchmarks.duplex import long_video_runner
    from vllm_omni.benchmarks.duplex.long_video_serving import request_long_video

    annotation, _ = _annotation(tmp_path)
    (case,) = load_video_questions(annotation, tmp_path, dataset="ovo-bench")
    sample = LongVideoSampleRequest(prompt="", prompt_len=0, expected_output_len=0, case=case)
    request = SimpleNamespace(
        long_video_sample=sample, api_url="http://unused", model="test", model_name=None, extra_body={}
    )
    cleaned = []

    async def blocked(*args, **kwargs):
        try:
            await asyncio.Future()
        finally:
            cleaned.append(True)

    monkeypatch.setattr(long_video_runner, "run_video_question", blocked)
    output = asyncio.run(
        request_long_video(request, MixRequestFuncOutput(), headers={}, pbar=None, total_timeout_s=0.01)
    )
    assert not output.success
    assert output.timed_out
    assert "TimeoutError" in output.error
    assert cleaned == [True]


@pytest.mark.parametrize("cancel_request", [False, True])
def test_preparation_cancellation_releases_request_before_decoder_exits(tmp_path, monkeypatch, cancel_request):
    import threading
    from types import SimpleNamespace

    from vllm_omni.benchmarks.duplex import long_video_runner
    from vllm_omni.benchmarks.duplex.long_video_serving import request_long_video

    annotation, _ = _annotation(tmp_path)
    (case,) = load_video_questions(annotation, tmp_path, dataset="ovo-bench")
    sample = LongVideoSampleRequest(prompt="", prompt_len=0, expected_output_len=0, case=case)
    request = SimpleNamespace(
        long_video_sample=sample, api_url="http://unused", model="test", model_name=None, extra_body={}
    )

    async def exercise():
        loop = asyncio.get_running_loop()
        started = loop.create_future()
        release = threading.Event()
        wrote_frame = threading.Event()

        def blocked_decode(case, directory, **kwargs):
            loop.call_soon_threadsafe(started.set_result, directory)
            assert release.wait(5)
            assert kwargs["stop"].is_set()
            (directory / "last-frame").touch()
            wrote_frame.set()
            raise ValueError("late decoder failure")

        monkeypatch.setattr(long_video_runner, "prepare_video", blocked_decode)
        task = asyncio.create_task(
            request_long_video(
                request, MixRequestFuncOutput(), headers={}, pbar=None, total_timeout_s=5 if cancel_request else 0.25
            )
        )
        try:
            directory = await asyncio.wait_for(started, 2)
            if cancel_request:
                task.cancel()
            done, _ = await asyncio.wait({task}, timeout=1.5)
            assert task in done
            assert directory.is_dir()
            if cancel_request:
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                result = await task
                assert result.timed_out and not result.success
        finally:
            release.set()
            await asyncio.gather(task, return_exceptions=True)
        for _ in range(200):
            if not directory.exists():
                break
            await asyncio.sleep(0.01)
        assert not directory.exists()
        assert wrote_frame.is_set()

    asyncio.run(exercise())


def _long_video_session(
    tmp_path, monkeypatch, *, stats_reply="ok", close_ack=True, final_close=None, step_timeout_s=1, total_timeout_s=5
):
    from functools import partialmethod
    from types import SimpleNamespace

    from vllm_omni.benchmarks.duplex.long_video_serving import request_long_video
    from vllm_omni.clients.duplex import DuplexClient

    annotation, _ = _annotation(tmp_path)
    (case,) = load_video_questions(annotation, tmp_path, dataset="ovo-bench")
    frame = tmp_path / "frame.png"
    Image.new("RGB", (16, 16), "red").save(frame)
    prepared = PreparedVideo((frame,), 0.01, "test-digest", (0,))
    monkeypatch.setattr("vllm_omni.benchmarks.duplex.long_video_runner.prepare_video", lambda *args, **kwargs: prepared)
    monkeypatch.setattr(
        DuplexClient,
        "get_session_stats",
        partialmethod(DuplexClient.get_session_stats, timeout_s=0.05 if stats_reply == "missing" else 2),
    )
    commands = []
    sample = LongVideoSampleRequest(
        prompt="", prompt_len=0, expected_output_len=0, case=case, output_dir=tmp_path, timeout_s=step_timeout_s
    )

    async def exercise():
        stats_requested = asyncio.Event()

        async def handler(socket):
            async for raw in socket:
                event = json.loads(raw)
                commands.append(event["type"])
                if event["type"] == "session.update":
                    await socket.send(
                        json.dumps(
                            {
                                "type": "session.created",
                                "session": {
                                    "id": "stats-test",
                                    "capabilities": {
                                        "optional_input_modalities": ["video", "text"],
                                        "supports_session_stats": stats_reply != "disabled",
                                    },
                                },
                            }
                        )
                    )
                elif event["type"] == "input_audio_buffer.commit":
                    rid = f"response-{len(commands)}"
                    final = "conversation.item.create" in commands
                    await socket.send(json.dumps({"type": "response.created", "response": {"id": rid}}))
                    await socket.send(
                        json.dumps({"type": "response.output_text.delta", "response_id": rid, "delta": "C"})
                    )
                    if final and final_close == "before_done":
                        await socket.send(json.dumps({"type": "session.closed"}))
                        continue
                    await socket.send(
                        json.dumps({"type": "response.done", "response": {"id": rid, "status": "completed"}})
                    )
                    if final and final_close == "after_done":
                        await socket.send(json.dumps({"type": "session.closed"}))
                elif event["type"] == "session.stats.get":
                    stats_requested.set()
                    if stats_reply == "error":
                        await socket.send(
                            json.dumps(
                                {
                                    "type": "error",
                                    "error": {"event_id": event["event_id"], "message": "stats unavailable"},
                                }
                            )
                        )
                    elif stats_reply == "disconnect":
                        await socket.close()
                    elif stats_reply == "ok":
                        await socket.send(
                            json.dumps(
                                {
                                    "type": "session.stats",
                                    "request_event_id": event["event_id"],
                                    "stats": {"turns": []},
                                }
                            )
                        )
                elif event["type"] == "session.close" and close_ack:
                    await socket.send(json.dumps({"type": "session.closed"}))

        async with websockets.serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            request = SimpleNamespace(
                long_video_sample=sample,
                api_url=f"http://127.0.0.1:{port}/v1/realtime",
                model="test",
                model_name=None,
                extra_body={},
            )
            task = asyncio.create_task(
                request_long_video(
                    request,
                    MixRequestFuncOutput(),
                    headers={},
                    pbar=None,
                    total_timeout_s=total_timeout_s,
                )
            )
            if stats_reply == "cancel":
                await asyncio.wait_for(stats_requested.wait(), timeout=2)
                task.cancel()
            return await task

    return exercise, sample, commands


@pytest.mark.parametrize("stats_reply", ["missing", "error", "disconnect", "ok", "deadline", "cancel"])
def test_completed_answer_survives_session_stats_failure(tmp_path, monkeypatch, stats_reply):
    exercise, sample, commands = _long_video_session(
        tmp_path, monkeypatch, stats_reply=stats_reply, total_timeout_s=0.5 if stats_reply == "deadline" else 5
    )
    if stats_reply == "cancel":
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(exercise())
        assert "session.stats.get" in commands
        return
    output = asyncio.run(exercise())
    assert output.success and not output.timed_out
    assert output.generated_text == "C"
    assert "session.stats.get" in commands
    result = output.long_video_result
    assert 0 <= result["query_ttft_ms"] <= result["query_completion_ms"]
    if stats_reply == "ok":
        assert "session_stats_error" not in result
    else:
        assert result["session_stats_error"]
    report = finalize_long_video([sample], [output])
    assert report["completed"] == report["valid_answers"] == report["correct"] == 1
    saved = json.loads((tmp_path / "ovo-bench/0000-37/result.json").read_text())
    assert saved.get("session_stats_error") == result.get("session_stats_error")
    assert bool(saved.get("post_answer_timeout")) == (stats_reply == "deadline")
    assert (tmp_path / "ovo-bench/0000-37/.done").is_file()


@pytest.mark.parametrize("final_close, correct", [("before_done", 0), ("after_done", 1)])
def test_score_when_final_response_and_close_arrive_together(tmp_path, monkeypatch, final_close, correct):
    exercise, sample, _ = _long_video_session(tmp_path, monkeypatch, final_close=final_close)
    output = asyncio.run(exercise())
    assert output.success == bool(correct)
    assert output.generated_text == ("C" if correct else "")
    assert finalize_long_video([sample], [output])["correct"] == correct


@pytest.mark.parametrize("expires_first", ["request", "observation"])
def test_timeout_releases_request_with_blocked_close_send(tmp_path, monkeypatch, expires_first):
    from vllm_omni.clients.duplex import DuplexClient

    original = DuplexClient._send_command
    closing = asyncio.Event()
    release = asyncio.Event()

    async def backpressured(client, event):
        if event["type"] == "session.close":
            closing.set()
            await release.wait()
        elif event["type"] == "input_audio_buffer.append":
            await release.wait()
        await original(client, event)

    monkeypatch.setattr(DuplexClient, "_send_command", backpressured)
    exercise, _, commands = _long_video_session(
        tmp_path,
        monkeypatch,
        step_timeout_s=0.15 if expires_first == "observation" else 5,
        total_timeout_s=0.15 if expires_first == "request" else 5,
    )

    async def check():
        task = asyncio.create_task(exercise())
        try:
            await asyncio.wait_for(closing.wait(), timeout=3)
            done, _ = await asyncio.wait({task}, timeout=0.5)
            assert task in done
            output = await task
            assert output.timed_out and not output.success
            assert "input_audio_buffer.commit" not in commands
        finally:
            release.set()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(check())


@pytest.mark.parametrize("method", ["append_audio", "commit", "send"])
def test_step_timeout_includes_websocket_sends(tmp_path, monkeypatch, method):
    from vllm_omni.clients.duplex import DuplexClient

    send = getattr(DuplexClient, method)

    async def delay(self, *args, **kwargs):
        if method != "send" or args[0]["type"] == "conversation.item.create":
            await asyncio.sleep(0.15)
        return await send(self, *args, **kwargs)

    monkeypatch.setattr(DuplexClient, method, delay)
    exercise, _, commands = _long_video_session(tmp_path, monkeypatch, step_timeout_s=0.05)
    output = asyncio.run(exercise())
    assert output.timed_out and not output.success
    assert commands.count("input_audio_buffer.commit") == (1 if method == "send" else 0)
    assert "session.close" in commands


@pytest.mark.parametrize("stats_reply", ["ok", "disabled", "error"])
def test_close_timeout_preserves_answer_and_stats_outcome(tmp_path, monkeypatch, stats_reply):
    exercise, sample, commands = _long_video_session(
        tmp_path, monkeypatch, stats_reply=stats_reply, close_ack=False, total_timeout_s=0.5
    )
    output = asyncio.run(exercise())
    assert output.success and not output.timed_out
    assert finalize_long_video([sample], [output])["correct"] == 1
    saved = json.loads((tmp_path / "ovo-bench/0000-37/result.json").read_text())
    assert 0 <= saved["query_ttft_ms"] <= saved["query_completion_ms"]
    assert commands[-1] == "session.close"
    assert ("session.stats.get" in commands) == (stats_reply != "disabled")
    assert saved["post_answer_timeout"]
    if stats_reply == "error":
        assert "stats unavailable" in saved["session_stats_error"]
    else:
        assert "session_stats_error" not in saved


@pytest.mark.parametrize("dataset", ["ovo-bench", "videomme-streaming"])
def test_accuracy_artifact_uses_standard_envelope(tmp_path, monkeypatch, dataset):
    from datetime import datetime

    from tests.dfx.perf.scripts.run_benchmark import assert_result
    from tests.e2e.accuracy.long_video_qa.validation import write_accuracy_result

    monkeypatch.setenv("ACC_BENCH_RESULT_DIR", str(tmp_path))
    item = dict(
        id="37",
        input_frames=315,
        input_duration_s=315,
        video_sha256="media",
        annotation_sha256="annotations",
        fps=1,
        max_edge=336,
        correct=True,
    )
    score = dict(
        protocol="continuous-visual-mcq-v1", samples=1, completed=1, valid_answers=1, accuracy=1.0, items=[item]
    )
    result = dict(
        model_id="jdopensource/JoyAI-VL-Interaction-Preview",
        Hardware="H800",
        branch="test",
        completed=1,
        failed=0,
        long_video_qa=score,
    )
    params = {"dataset_name": dataset, "long_video_ids": ["37"]}
    assert_result(result, params, 1)
    path = write_accuracy_result(
        result,
        args=["--dataset-name", dataset, "--dataset-path", "annotations.json", "--max-concurrency", "8"],
        num_prompts=1,
        returncode=0,
        test_name="test_joyai_long_video_qa",
        name=None,
        when=datetime(2026, 11, 14, 12, 0, 0),
    )
    assert path.parent == tmp_path
    assert path.name == f"result_acc_JoyAI-VL-Interaction-Preview_{dataset}_20261114_120000.json"
    saved = json.loads(path.read_text())
    assert saved["Hardware"] == "H800"
    assert saved["max_concurrency"] == 8
    assert saved["accuracy"] == score
    assert saved["generation"] == {"completed": 1, "failed": 0}
    score["valid_answers"] = 0
    with pytest.raises(AssertionError, match="Missing or invalid"):
        assert_result(result, params, 1)
    score["valid_answers"] = 1
    score["artifact_error"] = "result file could not be written"
    with pytest.raises(AssertionError, match="result file could not be written"):
        assert_result(result, params, 1)

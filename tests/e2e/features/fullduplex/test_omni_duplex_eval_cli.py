# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from vllm_omni.benchmarks.duplex import omni_duplex_eval_media as media
from vllm_omni.benchmarks.duplex import omni_duplex_eval_runner as runner
from vllm_omni.benchmarks.duplex.omni_duplex_eval_dataset import DuplexSample
from vllm_omni.benchmarks.duplex.omni_duplex_eval_judge import DuplexJudge
from vllm_omni.benchmarks.duplex.omni_duplex_eval_runner import GenerateSampleResult
from vllm_omni.benchmarks.duplex_session_metrics import (
    DUPLEX_METRICS_FILENAME,
    build_duplex_metrics_report,
    collect_duplex_session_metrics,
    merge_duplex_metrics_report,
    read_duplex_metrics_report,
)
from vllm_omni.clients import duplex as duplex_client
from vllm_omni.clients.duplex import EventCollector
from vllm_omni.clients.realtime import RealtimeEventCollector
from vllm_omni.entrypoints.cli.benchmark import omni_duplex_eval as cli
from vllm_omni.entrypoints.cli.benchmark.omni_duplex_eval import OmniDuplexEvalSubcommand

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.benchmark]


def test_cli_generate_evaluate_summarize_flow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            [
                {
                    "id": "sample-1",
                    "split": "PR_correction",
                    "question_text": "What changed?",
                    "answer1": "The object moved.",
                }
            ]
        ),
        encoding="utf-8",
    )
    response_root = tmp_path / "responses"
    score_root = tmp_path / "scores"

    async def fake_generate(sample, *, output_root, **kwargs):
        output = Path(output_root) / sample.split / f"{sample.id}.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps([{"sentence": "It moved.", "start": 0, "end": 1}]), encoding="utf-8")
        output.with_name(output.stem + ".meta.json").write_text(json.dumps({"clock": "media"}), encoding="utf-8")
        return GenerateSampleResult(
            output=output,
            request_metrics=[
                {
                    "sample_id": sample.id,
                    "split": sample.split,
                    "ttft_ms": 10.0,
                    "ttfp_ms": 20.0,
                    "rtf": 0.5,
                }
            ],
            session_metrics={
                "sample_id": sample.id,
                "split": sample.split,
                "stream_ttft_ms": 10.0,
                "stream_ttfp_ms": 20.0,
                "stream_rtf": 0.5,
            },
        )

    class FakeJudge:
        def __init__(self, *args, **kwargs):
            pass

        def chat(self, *args, **kwargs):
            return '{"success_score": 1, "is_relevant": 1}'

    monkeypatch.setattr(cli, "generate_sample", fake_generate)
    monkeypatch.setattr(cli, "DuplexJudge", FakeJudge)

    parser = argparse.ArgumentParser()
    OmniDuplexEvalSubcommand.add_cli_args(parser)

    common = ["--dataset", str(manifest), "--family", "pr"]
    generate = parser.parse_args(
        [
            "generate",
            *common,
            "--model",
            "mock",
            "--ref-audio",
            str(manifest),
            "--response-root",
            str(response_root),
            "--concurrency",
            "2",
        ]
    )
    OmniDuplexEvalSubcommand.cmd(generate)
    duplex_metrics = json.loads((response_root / DUPLEX_METRICS_FILENAME).read_text(encoding="utf-8"))
    assert duplex_metrics["duplex_request_metrics"] == [
        {
            "sample_id": "sample-1",
            "split": "PR_correction",
            "ttft_ms": 10.0,
            "ttfp_ms": 20.0,
            "rtf": 0.5,
        }
    ]
    assert duplex_metrics["duplex_stream_ttft_ms"]["mean"] == 10.0
    assert duplex_metrics["duplex_stream_ttfp_ms"]["mean"] == 20.0
    assert duplex_metrics["duplex_stream_rtf"]["mean"] == 0.5
    evaluate = parser.parse_args(
        [
            "evaluate",
            *common,
            "--response-root",
            str(response_root),
            "--score-root",
            str(score_root),
            "--judge-model",
            "mock-judge",
            "--eval-workers",
            "2",
        ]
    )
    OmniDuplexEvalSubcommand.cmd(evaluate)
    OmniDuplexEvalSubcommand.cmd(parser.parse_args(["summarize", "--score-root", str(score_root)]))

    summary = json.loads(capsys.readouterr().out)
    assert summary["samples"] == 1
    assert summary["pr"]["mean_all_success"] == 1.0


def _cached_sample(tmp_path: Path, meta: str | None, split: str = "PR_correction") -> DuplexSample:
    sample = DuplexSample.from_row({"id": "sample", "split": split})
    output = tmp_path / sample.split / f"{sample.id}.json"
    output.parent.mkdir(parents=True)
    output.write_text(json.dumps({"sentences": [], "chunks": []}), encoding="utf-8")
    if meta is not None:
        output.with_name(f"{sample.id}.meta.json").write_text(meta, encoding="utf-8")
    return sample


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "meta,mix",
    [
        ('{"mix": "question"}', "question"),
        ('{"mix": "soundtrack"}', "soundtrack"),
        ("{}", "question"),
        (None, "question"),
    ],
)
async def test_generate_reuses_cached_sample_for_the_same_mix(tmp_path, monkeypatch, meta, mix):
    sample = _cached_sample(tmp_path, meta)

    def unexpected_preparation(*args, **kwargs):
        pytest.fail("a cached sample with the same mix must be reused before preparation")

    monkeypatch.setattr(runner, "prepare_sample", unexpected_preparation)
    result = await runner.generate_sample(
        sample,
        url="ws://unused",
        model="mock",
        ref_audio=None,
        output_root=tmp_path,
        mix=mix,
    )
    assert result.output == tmp_path / sample.split / f"{sample.id}.json"
    assert result.metadata == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "meta,mix",
    [
        ('{"mix": "question"}', "soundtrack"),
        ('{"mix": "soundtrack"}', "question"),
        ("{}", "soundtrack"),
        (None, "soundtrack"),
    ],
)
async def test_generate_refuses_cached_sample_recorded_with_another_mix(tmp_path, monkeypatch, meta, mix):
    sample = _cached_sample(tmp_path, meta)

    def unexpected_preparation(*args, **kwargs):
        pytest.fail("a mix mismatch must be rejected before preparation")

    monkeypatch.setattr(runner, "prepare_sample", unexpected_preparation)
    with pytest.raises(ValueError, match="generated with mix="):
        await runner.generate_sample(
            sample,
            url="ws://unused",
            model="mock",
            ref_audio=None,
            output_root=tmp_path,
            mix=mix,
        )


@pytest.mark.asyncio
async def test_generate_rejects_unknown_mix_before_reusing_cache(tmp_path, monkeypatch):
    sample = _cached_sample(tmp_path, '{"mix": "question"}')

    def unexpected_preparation(*args, **kwargs):
        pytest.fail("an unknown mix must be rejected before the cached artifact is reused")

    monkeypatch.setattr(runner, "prepare_sample", unexpected_preparation)
    with pytest.raises(ValueError, match="mix must be one of"):
        await runner.generate_sample(
            sample,
            url="ws://unused",
            model="mock",
            ref_audio=None,
            output_root=tmp_path,
            mix="karaoke",
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("body", ["[]", '{"sentences": [{"sentence": "Old.", "start": 1, "end": 1}]}'])
async def test_generate_reuses_rtd_cached_response_without_chunks(tmp_path, monkeypatch, body):
    sample = _cached_sample(tmp_path, '{"mix": "question"}', split="RTD_OCR")
    output = tmp_path / sample.split / f"{sample.id}.json"
    output.write_text(body, encoding="utf-8")

    def unexpected_preparation(*args, **kwargs):
        pytest.fail("RTD scores sentences, so a cached sentence list must be reused")

    monkeypatch.setattr(runner, "prepare_sample", unexpected_preparation)
    result = await runner.generate_sample(
        sample,
        url="ws://unused",
        model="mock",
        ref_audio=None,
        output_root=tmp_path,
        mix="question",
    )
    assert result.output == output


@pytest.mark.asyncio
@pytest.mark.parametrize("body", ["[]", '{"sentences": [{"sentence": "Old.", "start": 1, "end": 1}]}'])
async def test_generate_refuses_cached_response_without_chunks(tmp_path, monkeypatch, body):
    sample = _cached_sample(tmp_path, '{"mix": "question"}')
    output = tmp_path / sample.split / f"{sample.id}.json"
    output.write_text(body, encoding="utf-8")

    def unexpected_preparation(*args, **kwargs):
        pytest.fail("a response without chunk times must be rejected before preparation")

    monkeypatch.setattr(runner, "prepare_sample", unexpected_preparation)
    with pytest.raises(ValueError, match="no chunk times"):
        await runner.generate_sample(
            sample,
            url="ws://unused",
            model="mock",
            ref_audio=None,
            output_root=tmp_path,
            mix="question",
        )


@pytest.mark.asyncio
async def test_generate_rejects_unreadable_cached_mix(tmp_path, monkeypatch):
    sample = _cached_sample(tmp_path, "{")

    def unexpected_preparation(*args, **kwargs):
        pytest.fail("unreadable metadata must be rejected before preparation")

    monkeypatch.setattr(runner, "prepare_sample", unexpected_preparation)
    with pytest.raises(ValueError, match="cannot read backend"):
        await runner.generate_sample(
            sample,
            url="ws://unused",
            model="mock",
            ref_audio=None,
            output_root=tmp_path,
        )


@pytest.mark.parametrize(
    ("flag", "expected"),
    [
        ([], cli.DEFAULT_JUDGE_FRAME_MAX_SIDE),
        (["--judge-frame-max-side", "768"], 768),
        (["--judge-frame-max-side", "0"], None),
    ],
)
def test_cli_evaluate_forwards_judge_frame_max_side(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flag: list[str], expected: int | None
):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps([{"id": "s", "split": "PR_correction", "question_text": "q"}]), encoding="utf-8")
    seen = []
    monkeypatch.setattr(cli, "DuplexJudge", lambda *args, **kwargs: object())
    monkeypatch.setattr(cli, "evaluate_sample", lambda *args, **kwargs: seen.append(kwargs["judge_frame_max_side"]))

    parser = argparse.ArgumentParser()
    OmniDuplexEvalSubcommand.add_cli_args(parser)
    args = ["evaluate", "--dataset", str(manifest), "--family", "pr", "--response-root", str(tmp_path / "r")]
    args += ["--score-root", str(tmp_path / "s"), "--judge-model", "mock-judge", *flag]
    OmniDuplexEvalSubcommand.cmd(parser.parse_args(args))
    assert seen == [expected]


def test_cli_evaluate_rejects_negative_judge_frame_max_side(tmp_path: Path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps([{"id": "s", "split": "PR_correction", "question_text": "q"}]), encoding="utf-8")
    parser = argparse.ArgumentParser()
    OmniDuplexEvalSubcommand.add_cli_args(parser)
    args = ["evaluate", "--dataset", str(manifest), "--family", "pr", "--response-root", str(tmp_path / "r")]
    args += ["--score-root", str(tmp_path / "s"), "--judge-model", "mock-judge", "--judge-frame-max-side", "-1"]
    with pytest.raises(ValueError, match="--judge-frame-max-side"):
        OmniDuplexEvalSubcommand.cmd(parser.parse_args(args))


@pytest.mark.parametrize(
    ("sample_ids", "cached_score"),
    [(["cached"], {}), (["new", "cached"], {"judge_frame_max_side": 1920})],
    ids=["fully-cached-legacy", "partial-resume"],
)
def test_cli_evaluate_rejects_mismatched_cached_rtd_cap(tmp_path, monkeypatch, sample_ids, cached_score):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps([{"id": sample_id, "split": "RTD_OCR"} for sample_id in sample_ids]))
    score_root = tmp_path / "scores"
    cached_path = score_root / "RTD_OCR" / "cached.json"
    cached_path.parent.mkdir(parents=True)
    cached_path.write_text(json.dumps(cached_score))
    seen = []
    monkeypatch.setattr(cli, "evaluate_sample", lambda sample, *args, **kwargs: seen.append(sample.id))

    parser = argparse.ArgumentParser()
    OmniDuplexEvalSubcommand.add_cli_args(parser)
    args = ["evaluate", "--dataset", str(manifest), "--response-root", str(tmp_path / "responses")]
    args += ["--score-root", str(score_root), "--judge-model", "mock-judge", "--judge-frame-max-side", "768"]
    with pytest.raises(ValueError, match=r"cached\.json.*judge_frame_max_side.*--overwrite.*--score-root"):
        OmniDuplexEvalSubcommand.cmd(parser.parse_args(args))

    assert seen == []
    assert list(cached_path.parent.iterdir()) == [cached_path]
    assert json.loads(cached_path.read_text()) == cached_score

    OmniDuplexEvalSubcommand.cmd(parser.parse_args([*args, "--overwrite"]))
    assert seen == sample_ids


@pytest.mark.parametrize("cached_text", [" \t", "The answer is red."])
def test_cli_evaluate_repairs_only_credited_empty_pr_responses(tmp_path, cached_text):
    split = "PR_correction"
    sample_ids = ["empty", "answered"]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps([{"id": sample_id, "split": split} for sample_id in sample_ids]))
    scores = tmp_path / "scores" / split
    responses = tmp_path / "responses" / split
    scores.mkdir(parents=True)
    responses.mkdir(parents=True)
    for sample_id, segment in zip(sample_ids, [cached_text, "A correction."], strict=True):
        event = {"response_segment": segment, "success_score": 1}
        (scores / f"{sample_id}.json").write_text(
            json.dumps({"task_type": "correction", "pr": {"events": [event], "all_success": True, "total_score": 1}})
        )
    (responses / "empty.json").write_text(json.dumps({"chunks": []}))
    (responses / "answered.json").write_text(json.dumps({"chunks": [{"text": "A correction.", "current_time": 0}]}))
    answered = json.loads((scores / "answered.json").read_text())["pr"]
    parser = argparse.ArgumentParser()
    OmniDuplexEvalSubcommand.add_cli_args(parser)
    with pytest.raises(ValueError, match=r"\.json.*[Rr]erun evaluate"):
        cli.run(parser.parse_args(["summarize", "--score-root", str(scores.parent)]))
    args = ["evaluate", "--dataset", str(manifest), "--response-root", str(responses.parent)]
    args += ["--score-root", str(scores.parent), "--judge-model", "mock"]
    assert cli.run(parser.parse_args(args)) == 0
    assert json.loads((scores / "empty.json").read_text())["pr"]["total_score"] == 0
    assert json.loads((scores / "answered.json").read_text())["pr"] == answered
    assert not list(scores.glob("answered.json.*.previous"))
    assert not (scores / "answered.judge.jsonl").exists()
    assert cli.summarize_scores(scores.parent)["pr"]["mean_all_success"] == 0.5
    (responses / "answered.json").unlink()
    (responses / "empty.json").unlink()
    assert cli.run(parser.parse_args(args)) == 0


def test_cli_checks_each_cached_reminder_against_its_original_window(tmp_path, monkeypatch):
    split = "PR_post_event_reminder"
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps([{"id": "r", "split": split, "reminder1": 1.0, "reminder2": 30.0}]))
    scores = tmp_path / "scores" / split
    scores.mkdir(parents=True)
    path = scores / "r.json"
    events = [
        {"start_time": 1, "response_segment": "First.", "success_score": 1},
        {"start_time": 99, "response_segment": "Second.", "success_score": 1},
    ]
    path.write_text(json.dumps({"pr": {"events": events, "all_success": True, "total_score": 1}}))
    parser = argparse.ArgumentParser()
    OmniDuplexEvalSubcommand.add_cli_args(parser)
    args = ["evaluate", "--dataset", str(manifest), "--response-root", str(tmp_path / "responses")]
    args += ["--score-root", str(scores.parent), "--judge-model", "mock"]
    with pytest.raises(FileNotFoundError, match="r.json"):
        cli.run(parser.parse_args(args))
    assert json.loads(path.read_text())["pr"]["events"] == events

    responses = tmp_path / "responses" / split
    responses.mkdir(parents=True)
    (responses / "r.json").write_text(
        json.dumps(
            {
                "sentences": [
                    {"start": 1, "end": 2, "sentence": "First."},
                    {"start": 30, "end": 31, "sentence": "Second."},
                ]
            }
        )
    )
    monkeypatch.setattr(DuplexJudge, "chat", lambda *args, **kwargs: '{"success_score":1}')
    assert cli.run(parser.parse_args(args)) == 0
    result = json.loads(path.read_text())["pr"]["events"]
    assert [(event["start_time"], event["response_segment"]) for event in result] == [(1, "First."), (30, "Second.")]
    assert len(list(scores.glob("r.json.*.previous"))) == 1
    assert cli.summarize_scores(scores.parent)["pr"]["mean_all_success"] == 1


def test_cli_evaluate_reuses_matching_rtd_and_legacy_pr_scores(tmp_path, monkeypatch):
    samples = [{"id": "rtd", "split": "RTD_OCR"}, {"id": "pr", "split": "PR_correction"}]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(samples))
    score_root = tmp_path / "scores"
    for sample, score in zip(samples, ({"judge_frame_max_side": 768}, {})):
        path = score_root / sample["split"] / f"{sample['id']}.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(score))

    def unexpected_evaluation(*args, **kwargs):
        pytest.fail("compatible cached scores should be reused")

    monkeypatch.setattr(cli, "evaluate_sample", unexpected_evaluation)
    parser = argparse.ArgumentParser()
    OmniDuplexEvalSubcommand.add_cli_args(parser)
    args = ["evaluate", "--dataset", str(manifest), "--response-root", str(tmp_path / "responses")]
    args += ["--score-root", str(score_root), "--judge-model", "mock-judge", "--judge-frame-max-side", "768"]
    assert cli.run(parser.parse_args(args)) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("cached", [False, True])
async def test_generate_rejects_unpaced_server_vad_before_preparation_or_cache(tmp_path, monkeypatch, cached):
    sample = DuplexSample.from_row({"id": "sample", "split": "PR_correction"})
    if cached:
        output = tmp_path / sample.split / f"{sample.id}.json"
        output.parent.mkdir()
        output.write_text("[]")

    def unexpected_preparation(*args, **kwargs):
        pytest.fail("invalid pacing must be rejected before preparing media")

    monkeypatch.setattr(runner, "prepare_sample", unexpected_preparation)
    with pytest.raises(ValueError, match="server_vad requires pace='realtime'"):
        await runner.generate_sample(
            sample,
            url="ws://unused",
            model="mock",
            ref_audio=None,
            output_root=tmp_path,
            turn_detection="server_vad",
            pace="as-fast-as-possible",
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("pace", ["realtime", "as-fast-as-possible"])
@pytest.mark.parametrize("collect_stage_metrics", [False, True])
@pytest.mark.parametrize("advertise_ack", [False, True])
async def test_generate_exercises_realtime_socket_and_media_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pace: str, collect_stage_metrics: bool, advertise_ack: bool
):
    import websockets

    received = []

    async def handler(websocket):
        response_started = False
        async for raw in websocket:
            event = json.loads(raw)
            received.append(event)
            if event["type"] == "session.update":
                session = {"capabilities": {"supports_playback_ack": True}} if advertise_ack else {}
                await websocket.send(json.dumps({"type": "session.created", "session": session}))
            elif event["type"] == "input_audio_buffer.append" and not response_started:
                response_started = True
                await websocket.send(json.dumps({"type": "response.created", "response": {"id": "r1"}}))
                await websocket.send(
                    json.dumps({"type": "response.output_text.delta", "response_id": "r1", "delta": "Done."})
                )
                await websocket.send(
                    json.dumps(
                        {
                            "type": "response.output_audio.delta",
                            "response_id": "r1",
                            "delta": base64.b64encode(b"\0\0" * 240).decode(),
                            "sample_rate_hz": 24_000,
                        }
                    )
                )
            elif event["type"] == "input_audio_buffer.commit":
                # The reply opened during the clip is not the residual decision.
                await websocket.send(json.dumps({"type": "input_audio_buffer.committed"}))
                await websocket.send(
                    json.dumps(
                        {
                            "type": "response.done",
                            "response": {"id": "r1"},
                            "vllm_omni": {
                                "stage_metrics": {
                                    "0": {
                                        "stage_name": "thinker",
                                        "final_output_type": "text",
                                        "num_tokens_out": 4,
                                    }
                                }
                            },
                        }
                    )
                )
                listen = {"type": "response.listen", "response": {"metadata": {"model_listen": True}}}
                await websocket.send(json.dumps(listen))
            elif event["type"] == "session.close":
                await websocket.send(json.dumps({"type": "session.closed"}))
                return

    monkeypatch.setattr(runner, "_COMPLETION_SETTLE_S", 0.05)
    monkeypatch.setattr(runner, "read_audio_pcm16", lambda path: b"\0\0" * (16_000 * 8 // 10))
    monkeypatch.setattr(runner, "video_duration", lambda path: 0.8)
    monkeypatch.setattr(runner, "iter_jpegs", lambda *args, **kwargs: iter([(0.0, b"jpeg")]))
    audio = tmp_path / "question.wav"
    video = tmp_path / "video.mp4"
    ref = tmp_path / "ref.wav"
    for path in (audio, video, ref):
        path.write_bytes(b"data")
    sample = DuplexSample("sample", "PR_correction", "pr", "correction", video, audio)

    extra_body = {"temperature": 0.2, "return_stage_metrics": False}
    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        result = await runner.generate_sample(
            sample,
            url=f"ws://127.0.0.1:{port}/v1/realtime?duplex=1",
            model="mock",
            ref_audio=ref,
            output_root=tmp_path / "responses",
            collect_stage_metrics=collect_stage_metrics,
            extra_body=extra_body,
            pace=pace,
        )

    # The reply's media timestamp is the local media clock when its delta is
    # processed. At the realtime pace the delta lands before the drain
    # padding advances the clock (0.8s, the clip's own duration); as fast as
    # possible the first padded unit is already on the wire when the delta
    # is read, so the reply is stamped one unit later (1.8s).
    sentence_time = 0.8 if pace == "realtime" else 1.8
    assert json.loads(result.output.read_text(encoding="utf-8")) == {
        "sentences": [{"sentence": "Done.", "start": sentence_time, "end": sentence_time}],
        "chunks": [{"text": "Done.", "current_time": sentence_time}],
    }
    meta = json.loads(result.output.with_name("sample.meta.json").read_text(encoding="utf-8"))
    assert meta["response_done"] is True
    assert meta["drain_timeout"] is None
    assert meta["unit_ms"] == 1000
    assert meta["clock"] == ("media" if pace == "realtime" else "invalid")
    # The clip is the wire before the commit; the drain padding that follows
    # it streams zeroed units by design and is not part of the clip.
    commit_at = next(
        (index for index, event in enumerate(received) if event["type"] == "input_audio_buffer.commit"),
        len(received),
    )
    assert len([event for event in received[:commit_at] if event["type"] == "input_audio_buffer.append"]) == 1
    assert "duplex_request_metrics" not in meta
    assert result.request_metrics
    assert result.request_metrics[0]["sample_id"] == "sample"
    assert result.request_metrics[0]["stage_metrics"] == {
        "0": {
            "stage_name": "thinker",
            "final_output_type": "text",
            "num_tokens_out": 4,
        }
    }
    assert result.session_metrics["stream_ttfp_ms"] is not None
    session_update = next(event for event in received if event["type"] == "session.update")
    session_extra = session_update["session"]["extra_body"]
    assert session_extra["temperature"] == 0.2
    assert session_extra["return_stage_metrics"] is collect_stage_metrics
    assert extra_body == {"temperature": 0.2, "return_stage_metrics": False}
    assert any(event["type"] == "playback.ack" for event in received) is advertise_ack


@pytest.mark.asyncio
async def test_generate_marks_existing_output_as_skipped(tmp_path: Path):
    output = tmp_path / "responses" / "PR_correction" / "sample.json"
    output.parent.mkdir(parents=True)
    output.write_text(json.dumps({"sentences": [], "chunks": []}), encoding="utf-8")
    sample = DuplexSample(
        "sample",
        "PR_correction",
        "pr",
        "correction",
        tmp_path / "missing-video.mp4",
        tmp_path / "missing-audio.wav",
    )

    result = await runner.generate_sample(
        sample,
        url="ws://127.0.0.1:1/v1/realtime?duplex=1",
        model="mock",
        ref_audio=tmp_path / "missing-ref.wav",
        output_root=tmp_path / "responses",
        collect_stage_metrics=True,
    )

    assert result.output == output
    assert result.generated is False
    assert result.request_metrics == []
    assert result.session_metrics == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "turn_detection,duration,audio_duration,fps",
    [
        (turn, duration, audio, 2.0)
        for turn in ("none", "server_vad")
        for duration in (1.125, 2.0)
        for audio in (0.25, 2.25)
    ]
    + [
        ("none", 4.0, 0.25, 1.5),  # Fractional FPS must not create an endpoint frame.
        ("none", 4.0, 0.25, 1.50001),  # A real frame in the last sample must survive.
        ("none", 1.00001, 0.25, 1.0),  # A sub-sample video tail still contains a frame.
        ("none", 0.99999, 0.25, 1.00002),
        ("none", 0.00002, 0.0, 1.0),  # Even a sub-sample clip includes its t=0 frame.
    ],
)
async def test_generate_preserves_av_inputs(tmp_path, monkeypatch, turn_detection, duration, audio_duration, fps):
    import websockets

    from tests.benchmarks.duplex.test_omni_duplex_eval_media import _make_synthetic_mp4
    from vllm_omni.protocol.realtime.items import validate_realtime_video_frames

    pcm = b"\x01\x00" * round(audio_duration * 16000)
    # Keep the real timestamp grid. iter_jpegs opens the container (it no longer
    # calls extract_jpeg), so the clip must exist. JPEG bytes stay timestamp-tagged
    # so each sample remains unique on the wire.
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(_make_synthetic_mp4(duration=duration + 1.0))
    frames = tuple(
        (timestamp, b"\xff\xd8" + str(timestamp).encode())
        for timestamp, _ in media.iter_jpegs(clip, fps=fps, duration=duration)
    )
    prepared = runner.PreparedSample(pcm, frames, duration, None, None)
    received = []
    server_turns = turn_detection == "server_vad"
    capabilities = (
        {"required_input_modalities": ["audio"], "optional_input_modalities": [], "supports_image_input": True}
        if server_turns
        else {"chunk_period_ms": 1000}
    )

    async def handler(socket):
        responded = False
        async for raw in socket:
            event = json.loads(raw)
            received.append(event)
            if event["type"] == "session.update":
                await socket.send(json.dumps({"type": "session.created", "session": {"capabilities": capabilities}}))
            elif not responded and event["type"] == (
                "input_audio_buffer.append" if server_turns else "input_audio_buffer.commit"
            ):
                responded = True
                for response in [
                    *([] if server_turns else [{"type": "input_audio_buffer.committed"}]),
                    {"type": "response.created", "response": {"id": "r1"}},
                    {"type": "response.output_audio.delta", "response_id": "r1", "delta": "AAA="},
                    {"type": "response.output_audio.delta", "response_id": "r1", "delta": "AAA="},
                    {"type": "response.done", "response": {"id": "r1"}},
                ]:
                    await socket.send(json.dumps(response))
            elif event["type"] == "session.close":
                await socket.send(json.dumps({"type": "session.closed"}))
                return

    monkeypatch.setattr(runner, "SERVER_VAD_TAIL_S", 0.064)
    monkeypatch.setattr(runner, "_SERVER_TURN_SETTLE_S", 0.01)
    monkeypatch.setattr(runner, "_COMPLETION_SETTLE_S", 0.01)
    sample = DuplexSample.from_row({"id": "sample", "split": "PR_correction"})
    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        result = await runner.generate_sample(
            sample,
            url=f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1/realtime",
            model="mock",
            ref_audio=None,
            output_root=tmp_path,
            prepared=prepared,
            pace="realtime" if server_turns else "as-fast-as-possible",
            turn_detection=turn_detection,
        )

    expected_pcm = pcm + bytes(max(0, math.ceil(duration * 16000) * 2 - len(pcm)))
    if server_turns:
        expected_pcm += bytes(1024 * 2)
    elif len(expected_pcm) % 32000 == 0:
        # Keep a residual unit without excluding a legitimate final frame.
        if frames[-1][0] >= (len(expected_pcm) // 2 - 1) / 16000:
            expected_pcm += b"\0\0"
        else:
            expected_pcm = expected_pcm[:-2]
    # The clip is the wire before the commit (server VAD sends no commit and
    # streams the whole clip): the drain padding after it streams zeroed
    # units by design and is not part of the clip.
    commit_at = next(
        (index for index, event in enumerate(received) if event["type"] == "input_audio_buffer.commit"),
        len(received),
    )
    appends = [event for event in received[:commit_at] if event["type"] == "input_audio_buffer.append"]
    assert b"".join(base64.b64decode(event["audio"]) for event in appends) == expected_pcm
    sent_frames = []
    pending_images = []
    offset = 0
    timestamps = {frame: timestamp for timestamp, frame in frames}
    for event in received:
        if event["type"] == "conversation.item.create":
            url = event["item"]["content"][0]["image_url"]
            pending_images.append(base64.b64decode(url.split(",", 1)[1]))
        elif event["type"] == "input_audio_buffer.append":
            chunk = base64.b64decode(event["audio"])
            end = offset + len(chunk) // 2
            if server_turns:
                assert "video_frames" not in event
                assert len(chunk) <= 1024
                attached = pending_images
                pending_images = []
            else:
                encoded = event.get("video_frames", [])
                assert validate_realtime_video_frames(encoded, None) is None
                attached = [base64.b64decode(frame) for frame in encoded]
            for frame in attached:
                assert offset / 16000 <= timestamps[frame] < end / 16000
            sent_frames.extend(attached)
            offset = end
    assert not pending_images
    assert sent_frames == [frame for _, frame in frames]
    assert [timestamp for timestamp, _ in frames] == pytest.approx(
        [index / fps for index in range(math.ceil(duration * fps)) if index / fps < duration]
    )
    assert any(event["type"] == "input_audio_buffer.commit" for event in received) is not server_turns
    assert not result.error and result.metadata["response_done"]
    assert ("real_time_factor" in result.request_metrics[0]) is server_turns
    assert prepared.pcm == pcm  # Readiness, warmups and measurements reuse this object.


@pytest.mark.asyncio
@pytest.mark.parametrize("pace,receipts", [("as-fast-as-possible", False), ("realtime", False), ("realtime", True)])
async def test_generate_finishes_a_silent_session_on_the_post_commit_listen(
    tmp_path: Path, monkeypatch, pace, receipts
):
    import websockets

    sent: list[tuple[bytes, list[str] | None] | str] = []

    async def handler(websocket):
        async for raw in websocket:
            event = json.loads(raw)
            if event["type"] == "session.update":
                options = event["session"]["extra_body"]
                assert "clock" not in options
                assert options.get("unit_receipts", False) is receipts
                await websocket.send(json.dumps({"type": "session.created"}))
            elif event["type"] == "input_audio_buffer.append":
                sent.append((base64.b64decode(event["audio"]), event.get("video_frames")))
                # A decision for an earlier unit does not end the session.
                listen = {"type": "response.listen", "response": {"metadata": {"model_listen": True}}}
                await websocket.send(json.dumps(listen))
            elif event["type"] == "input_audio_buffer.commit":
                sent.append("commit")
                await websocket.send(json.dumps({"type": "input_audio_buffer.committed"}))
                await websocket.send(json.dumps(listen))
                if receipts:
                    unit = {"type": "input_audio_buffer.unit_done", "audio_end_us": 75_000, "decision": "listen"}
                    await websocket.send(json.dumps(unit))
            elif event["type"] == "session.close":
                await websocket.send(json.dumps({"type": "session.closed"}))
                return

    # Exactly one model unit: the runner keeps a residual for the commit to flush.
    monkeypatch.setattr(runner, "_COMPLETION_SETTLE_S", 0.1)
    monkeypatch.setattr(runner, "read_audio_pcm16", lambda path: b"\1\0" * 16_000)
    monkeypatch.setattr(runner, "video_duration", lambda path: 1.0)
    monkeypatch.setattr(runner, "iter_jpegs", lambda *args, **kwargs: iter([(0.0, b"jpeg")]))
    audio = tmp_path / "question.wav"
    video = tmp_path / "video.mp4"
    for path in (audio, video):
        path.write_bytes(b"data")
    sample = DuplexSample("sample", "PR_post_event_reminder", "pr", "post_event_reminder", video, audio)

    prepared = None
    if pace == "realtime":
        prepared = runner.PreparedSample(b"\1\0" * 1200, ((0.0, b"jpeg"),), 0.075, None, None)
    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        result = await runner.generate_sample(
            sample,
            url=f"ws://127.0.0.1:{port}/v1/realtime?duplex=1",
            model="mock",
            ref_audio=None,
            output_root=tmp_path / "responses",
            pace=pace,
            prepared=prepared,
            extra_body={"unit_receipts": True} if receipts else {},
        )

    assert result.error == ""
    pcm = prepared.pcm if prepared else b"\1\0" * 15_999
    assert sent == [(pcm, [base64.b64encode(b"jpeg").decode()]), "commit", (bytes(32000), None)]
    if receipts:
        assert result.session_metrics["units_completed"] == result.session_metrics["units_expected"] == 1
    else:
        assert "units_expected" not in result.session_metrics
    assert json.loads(result.output.read_text(encoding="utf-8")) == {"sentences": [], "chunks": []}
    meta = json.loads(result.output.with_name("sample.meta.json").read_text(encoding="utf-8"))
    assert meta["response_done"] is True and meta["drain_timeout"] is None


@pytest.mark.asyncio
async def test_generate_waits_for_a_response_created_after_the_post_commit_listen(tmp_path: Path, monkeypatch):
    import websockets

    async def late_response(websocket):
        # Stage1 output of an earlier speak decision trails the listen.
        await asyncio.sleep(0.2)
        await websocket.send(json.dumps({"type": "response.created", "response": {"id": "r1"}}))
        await websocket.send(json.dumps({"type": "response.output_text.delta", "response_id": "r1", "delta": "Late."}))
        await websocket.send(json.dumps({"type": "response.done", "response": {"id": "r1"}}))

    async def handler(websocket):
        tasks = []
        async for raw in websocket:
            event = json.loads(raw)
            if event["type"] == "session.update":
                await websocket.send(json.dumps({"type": "session.created"}))
            elif event["type"] == "input_audio_buffer.commit":
                await websocket.send(json.dumps({"type": "input_audio_buffer.committed"}))
                listen = {"type": "response.listen", "response": {"metadata": {"model_listen": True}}}
                await websocket.send(json.dumps(listen))
                tasks.append(asyncio.create_task(late_response(websocket)))
            elif event["type"] == "session.close":
                for task in tasks:
                    task.cancel()
                await websocket.send(json.dumps({"type": "session.closed"}))
                return

    monkeypatch.setattr(runner, "_COMPLETION_SETTLE_S", 0.5)
    monkeypatch.setattr(runner, "read_audio_pcm16", lambda path: b"\1\0" * 16_000)
    monkeypatch.setattr(runner, "video_duration", lambda path: 1.0)
    monkeypatch.setattr(runner, "iter_jpegs", lambda *args, **kwargs: iter([(0.0, b"jpeg")]))
    audio = tmp_path / "question.wav"
    video = tmp_path / "video.mp4"
    for path in (audio, video):
        path.write_bytes(b"data")
    sample = DuplexSample("sample", "PR_post_event_reminder", "pr", "post_event_reminder", video, audio)

    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        result = await runner.generate_sample(
            sample,
            url=f"ws://127.0.0.1:{port}/v1/realtime?duplex=1",
            model="mock",
            ref_audio=None,
            output_root=tmp_path / "responses",
            pace="as-fast-as-possible",
        )

    assert result.error == ""
    assert [chunk["text"] for chunk in json.loads(result.output.read_text(encoding="utf-8"))["chunks"]] == ["Late."]


@pytest.mark.asyncio
async def test_generate_keeps_a_response_opened_after_an_earlier_response_done(tmp_path: Path, monkeypatch):
    import websockets

    async def late_response(websocket):
        # Stage1 output of a speak decision trails the post-commit listen.
        await asyncio.sleep(0.2)
        await websocket.send(json.dumps({"type": "response.created", "response": {"id": "r2"}}))
        await websocket.send(json.dumps({"type": "response.output_text.delta", "response_id": "r2", "delta": "Late."}))
        await websocket.send(json.dumps({"type": "response.done", "response": {"id": "r2"}}))

    async def handler(websocket):
        tasks = []
        early_sent = False
        async for raw in websocket:
            event = json.loads(raw)
            if event["type"] == "session.update":
                await websocket.send(json.dumps({"type": "session.created"}))
            elif event["type"] == "input_audio_buffer.append" and not early_sent:
                early_sent = True
                await websocket.send(json.dumps({"type": "response.created", "response": {"id": "r1"}}))
                await websocket.send(
                    json.dumps({"type": "response.output_text.delta", "response_id": "r1", "delta": "Early."})
                )
                await websocket.send(json.dumps({"type": "response.done", "response": {"id": "r1"}}))
            elif event["type"] == "input_audio_buffer.commit":
                await websocket.send(json.dumps({"type": "input_audio_buffer.committed"}))
                listen = {"type": "response.listen", "response": {"metadata": {"model_listen": True}}}
                await websocket.send(json.dumps(listen))
                tasks.append(asyncio.create_task(late_response(websocket)))
            elif event["type"] == "session.close":
                for task in tasks:
                    task.cancel()
                await websocket.send(json.dumps({"type": "session.closed"}))
                return

    monkeypatch.setattr(runner, "_COMPLETION_SETTLE_S", 0.5)
    monkeypatch.setattr(runner, "read_audio_pcm16", lambda path: b"\1\0" * 16_000)
    monkeypatch.setattr(runner, "video_duration", lambda path: 1.0)
    monkeypatch.setattr(runner, "iter_jpegs", lambda *args, **kwargs: iter([(0.0, b"jpeg")]))
    audio = tmp_path / "question.wav"
    video = tmp_path / "video.mp4"
    for path in (audio, video):
        path.write_bytes(b"data")
    sample = DuplexSample("sample", "PR_post_event_reminder", "pr", "post_event_reminder", video, audio)

    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        result = await runner.generate_sample(
            sample,
            url=f"ws://127.0.0.1:{port}/v1/realtime?duplex=1",
            model="mock",
            ref_audio=None,
            output_root=tmp_path / "responses",
            pace="as-fast-as-possible",
        )

    assert result.error == ""
    text = "".join(chunk["text"] for chunk in json.loads(result.output.read_text(encoding="utf-8"))["chunks"])
    assert text == "Early.Late."


def test_residual_unit_decision_follows_the_committed_event():
    created = {"type": "response.created", "response": {"id": "r1"}}
    done = {"type": "response.done", "response": {"id": "r1", "status": "completed"}}
    committed = {"type": "input_audio_buffer.committed"}
    listen = {"type": "response.listen", "response": {"metadata": {"model_listen": True}}}
    late_created = {"type": "response.created", "response": {"id": "r2"}}
    late_done = {"type": "response.done", "response": {"id": "r2", "status": "completed"}}

    assert runner._residual_unit_decided([created, done, committed], 0) is False
    assert runner._residual_unit_decided([created, committed, done], 0) is False
    assert runner._residual_unit_decided([created, committed, done], 0, settled_silence_is_terminal=True) is True
    assert runner._residual_unit_decided([created, committed, listen, done], 0) is False
    assert runner._residual_unit_decided([created, committed, done, listen], 0) is True
    assert runner._residual_unit_decided([created, committed, late_created, late_done, done], 0) is True
    assert runner._residual_unit_decided([committed, listen], 0) is True
    assert runner._residual_unit_decided([created, done], 0) is False
    cancelled = {"type": "response.done", "response": {"id": "r1", "status": "cancelled"}}
    failed = {"type": "response.done", "response": {"id": "r1", "status": "failed"}}
    late_cancelled = {"type": "response.done", "response": {"id": "r2", "status": "cancelled"}}
    late_failed = {"type": "response.done", "response": {"id": "r2", "status": "failed"}}
    # Barge-in can cancel the open reply and still open the residual afterwards.
    assert runner._residual_unit_decided([created, committed, cancelled], 0) is False
    assert runner._residual_unit_decided([created, committed, cancelled], 0, settled_silence_is_terminal=True) is True
    assert runner._residual_unit_decided([created, committed, cancelled, late_created, late_done], 0) is True
    assert runner._residual_unit_decided([committed, late_created, late_cancelled], 0) is False
    assert (
        runner._residual_unit_decided([committed, late_created, late_cancelled], 0, settled_silence_is_terminal=True)
        is True
    )
    # A failed reply is terminal: nothing is promoted after it.
    assert runner._residual_unit_decided([created, committed, failed], 0) is True
    assert runner._residual_unit_decided([committed, late_created, late_failed], 0) is True
    collector = RealtimeEventCollector()
    for event in (created, committed, cancelled):
        collector.add(event)
    state = runner._completion_trace(collector, 0, server_turns=False)
    assert state["committed_observed"] is True
    assert state["open_response_ids_at_commit"] == ["r1"]
    assert state["unfinished_response_ids"] == []
    assert state["completion_state_events"][-1] == {
        "type": "response.done",
        "response_id": "r1",
        "response_status": "cancelled",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["completed", "cancelled"])
async def test_generate_accepts_settled_terminal_silence_only_after_the_drain_timeout(
    tmp_path: Path, monkeypatch, status: str
):
    import websockets

    timeout_observed = False

    async def full_timeout(predicate, *, timeout_s: float, label: str):
        nonlocal timeout_observed
        assert timeout_s >= 20.0 and label == "response.done"
        await asyncio.sleep(0.02)
        assert predicate() is False
        await asyncio.sleep(0.1)
        assert predicate() is False
        timeout_observed = True
        raise TimeoutError(f"Timed out waiting for {label}")

    async def handler(websocket):
        opened = False
        async for raw in websocket:
            event = json.loads(raw)
            if event["type"] == "session.update":
                await websocket.send(json.dumps({"type": "session.created"}))
            elif event["type"] == "input_audio_buffer.append" and not opened:
                opened = True
                await websocket.send(json.dumps({"type": "response.created", "response": {"id": "r1"}}))
                await websocket.send(
                    json.dumps({"type": "response.output_text.delta", "response_id": "r1", "delta": "Interrupted."})
                )
            elif event["type"] == "input_audio_buffer.commit":
                await websocket.send(json.dumps({"type": "input_audio_buffer.committed"}))
                await websocket.send(json.dumps({"type": "response.done", "response": {"id": "r1", "status": status}}))
            elif event["type"] == "session.close":
                await websocket.send(json.dumps({"type": "session.closed"}))
                return

    monkeypatch.setattr(duplex_client, "wait_for_condition", full_timeout)
    monkeypatch.setattr(runner, "_COMPLETION_SETTLE_S", 0.05)
    monkeypatch.setattr(runner, "read_audio_pcm16", lambda path: b"\1\0" * 16_000)
    monkeypatch.setattr(runner, "video_duration", lambda path: 1.0)
    monkeypatch.setattr(runner, "iter_jpegs", lambda *args, **kwargs: iter([(0.0, b"jpeg")]))
    audio = tmp_path / "question.wav"
    video = tmp_path / "video.mp4"
    for path in (audio, video):
        path.write_bytes(b"data")
    sample = DuplexSample("sample", "PR_post_event_reminder", "pr", "post_event_reminder", video, audio)

    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        result = await runner.generate_sample(
            sample,
            url=f"ws://127.0.0.1:{port}/v1/realtime?duplex=1",
            model="mock",
            ref_audio=None,
            output_root=tmp_path / "responses",
            pace="as-fast-as-possible",
        )

    assert timeout_observed
    assert result.error == ""
    assert result.metadata["response_done"] is True
    assert result.metadata["drain_timeout"] is None
    assert result.metadata["unfinished_response_ids"] == []
    assert [row["sentence"] for row in result.timed_sentences] == ["Interrupted."]


@pytest.mark.asyncio
async def test_generate_waits_for_a_response_opened_after_an_in_flight_reply(tmp_path: Path, monkeypatch):
    import websockets

    async def late_response(websocket):
        # The residual unit decides only after the in-flight reply finishes.
        await asyncio.sleep(0.5)
        await websocket.send(json.dumps({"type": "response.created", "response": {"id": "r2"}}))
        await websocket.send(json.dumps({"type": "response.output_text.delta", "response_id": "r2", "delta": "Late."}))
        await websocket.send(json.dumps({"type": "response.done", "response": {"id": "r2", "status": "completed"}}))

    async def handler(websocket):
        tasks = []
        opened = False
        async for raw in websocket:
            event = json.loads(raw)
            if event["type"] == "session.update":
                await websocket.send(json.dumps({"type": "session.created"}))
            elif event["type"] == "input_audio_buffer.append" and not opened:
                opened = True
                await websocket.send(json.dumps({"type": "response.created", "response": {"id": "r1"}}))
                await websocket.send(
                    json.dumps({"type": "response.output_text.delta", "response_id": "r1", "delta": "Early."})
                )
            elif event["type"] == "input_audio_buffer.commit":
                await websocket.send(json.dumps({"type": "input_audio_buffer.committed"}))
                await websocket.send(
                    json.dumps({"type": "response.done", "response": {"id": "r1", "status": "completed"}})
                )
                tasks.append(asyncio.create_task(late_response(websocket)))
            elif event["type"] == "session.close":
                for task in tasks:
                    task.cancel()
                await websocket.send(json.dumps({"type": "session.closed"}))
                return

    monkeypatch.setattr(runner, "_COMPLETION_SETTLE_S", 0.2)
    monkeypatch.setattr(runner, "read_audio_pcm16", lambda path: b"\1\0" * 16_000)
    monkeypatch.setattr(runner, "video_duration", lambda path: 1.0)
    monkeypatch.setattr(runner, "iter_jpegs", lambda *args, **kwargs: iter([(0.0, b"jpeg")]))
    audio = tmp_path / "question.wav"
    video = tmp_path / "video.mp4"
    for path in (audio, video):
        path.write_bytes(b"data")
    sample = DuplexSample("sample", "PR_post_event_reminder", "pr", "post_event_reminder", video, audio)

    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        result = await runner.generate_sample(
            sample,
            url=f"ws://127.0.0.1:{port}/v1/realtime?duplex=1",
            model="mock",
            ref_audio=None,
            output_root=tmp_path / "responses",
            pace="as-fast-as-possible",
        )

    assert result.error == ""
    text = "".join(chunk["text"] for chunk in json.loads(result.output.read_text(encoding="utf-8"))["chunks"])
    assert text == "Early.Late."


@pytest.mark.asyncio
@pytest.mark.parametrize("speech_frames,silence_frames", [(35, 19), (36, 16)])
@pytest.mark.parametrize("video_tail_s", [0.0, 2.0])
async def test_generate_server_vad_sends_image_items_and_waits_for_server_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, speech_frames: int, silence_frames: int, video_tail_s: float
):
    import numpy as np
    import websockets

    from vllm_omni.engine.duplex.turn_detection import ServerTurnDetector, TurnDetectionConfig

    received = []
    commits = []
    speech_starts = []
    images_after_speech = []
    caps = {"required_input_modalities": ["audio"], "optional_input_modalities": [], "supports_image_input": True}
    pcm = (
        np.concatenate([np.ones(speech_frames * 512), np.zeros(silence_frames * 512), np.ones(21 * 512)])
        .astype("<i2")
        .tobytes()
    )
    duration = len(pcm) / 32000 + video_tail_s
    frames = [(float(index), f"jpeg-{index}".encode()) for index in range(math.ceil(duration))]

    async def handler(websocket):
        detector = ServerTurnDetector(TurnDetectionConfig())
        # Exercise the real framing/endpoint state machine without ONNX weights.
        monkeypatch.setattr(detector.vad, "_frame_scorer", lambda frame: 0.99 if np.any(frame) else 0.01)
        async for raw in websocket:
            event = json.loads(raw)
            received.append(event)
            if event["type"] == "session.update":
                await websocket.send(json.dumps({"type": "session.created", "session": {"capabilities": caps}}))
            elif event["type"] == "input_audio_buffer.append":
                for segment in detector.process_segments(
                    event["audio"], fmt="pcm16", sample_rate_hz=event["sample_rate_hz"]
                ):
                    detected = segment.result
                    if detected.speech_started:
                        speech_starts.append(event["audio_end_ms"])
                        await websocket.send(json.dumps({"type": "input_audio_buffer.speech_started"}))
                    if detected.speech_stopped:
                        await websocket.send(json.dumps({"type": "input_audio_buffer.speech_stopped"}))
                    if detected.should_commit:
                        commits.append(event["audio_end_ms"])
                        response_id = f"r{len(commits)}"
                        for turn_event in (
                            {"type": "response.created", "response": {"id": response_id}},
                            {"type": "response.output_text.delta", "response_id": response_id, "delta": "Now."},
                            {
                                "type": "response.output_audio.delta",
                                "response_id": response_id,
                                "delta": base64.b64encode(b"\0\0" * 240).decode(),
                                "sample_rate_hz": 24_000,
                            },
                            {"type": "response.done", "response": {"id": response_id}},
                        ):
                            await websocket.send(json.dumps(turn_event))
            elif event["type"] == "conversation.item.create" and len(commits) == 2:
                images_after_speech.append(event["item"]["content"][0]["image_url"])
            elif event["type"] == "session.close":
                await websocket.send(json.dumps({"type": "session.closed"}))
                return

    monkeypatch.setattr(runner, "read_audio_pcm16", lambda path: pcm)
    monkeypatch.setattr(runner, "video_duration", lambda path: duration)
    monkeypatch.setattr(runner, "iter_jpegs", lambda *args, **kwargs: iter(frames))
    monkeypatch.setattr(runner, "_SERVER_TURN_SETTLE_S", 0.05)
    audio = tmp_path / "question.wav"
    video = tmp_path / "video.mp4"
    for path in (audio, video):
        path.write_bytes(b"data")
    sample = DuplexSample("sample", "RTD_counting", "rtd", "counting", video, audio)

    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        result = await runner.generate_sample(
            sample,
            url=f"ws://127.0.0.1:{port}/v1/realtime?duplex=1",
            model="mock",
            ref_audio=None,
            output_root=tmp_path / "responses",
            instructions=None,
            turn_detection="server_vad",
        )

    # A large append can contain both an endpoint and a new onset. The first
    # endpoint must reach ServerTurnDetector before the next speech starts.
    assert result.session_metrics["real_time_factor_coverage"]["one_packet"] == 2
    assert all(row["real_time_factor"] is None for row in result.request_metrics)
    assert len(commits) == 2, commits
    assert len(speech_starts) == 2, speech_starts
    assert commits == [(speech_frames + 16) * 32, (speech_frames + silence_frames + 21 + 16) * 32]
    assert len(result.request_metrics) == 2
    session = next(event["session"] for event in received if event["type"] == "session.update")
    assert session["turn_detection"] == {"type": "server_vad"}
    assert session["extra_body"]["auto_response"] is False
    assert "ref_audio" not in session and "instructions" not in session
    assert not any(event["type"] == "input_audio_buffer.commit" for event in received)
    appends = [event for event in received if event["type"] == "input_audio_buffer.append"]
    chunks = [base64.b64decode(event["audio"]) for event in appends]
    assert max(map(len, chunks)) <= 512 * 2
    assert b"".join(chunks) == pcm.ljust(math.ceil(duration * 16000) * 2, b"\0") + bytes(24_000 * 2)
    assert not any("video_frames" in event for event in appends)
    images = [event for event in received if event["type"] == "conversation.item.create"]
    assert [event["item"]["content"][0]["image_url"] for event in images] == [
        "data:image/jpeg;base64," + base64.b64encode(frame).decode() for _, frame in frames
    ]
    if video_tail_s:
        assert images_after_speech
        assert images_after_speech[-1] == "data:image/jpeg;base64," + base64.b64encode(frames[-1][1]).decode()
    assert [sentence["sentence"] for sentence in result.timed_sentences] == ["Now.", "Now."]
    meta = json.loads(result.output.with_name("sample.meta.json").read_text(encoding="utf-8"))
    assert meta["response_done"] is True and meta["drain_timeout"] is None
    assert meta["turn_detection"] == "server_vad" and meta["frame_transport"] == "image_items"
    assert meta["unit_ms"] == 32
    assert meta["ref_audio_sha256"] is None


def _pr_manifest(tmp_path: Path, sample_ids: tuple[str, ...]) -> Path:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            [
                {
                    "id": sample_id,
                    "split": "PR_correction",
                    "question_text": "What changed?",
                    "answer1": "The object moved.",
                }
                for sample_id in sample_ids
            ]
        ),
        encoding="utf-8",
    )
    return manifest


def _run_generate_cli(manifest: Path, response_root: Path, *extra: str) -> None:
    parser = argparse.ArgumentParser()
    OmniDuplexEvalSubcommand.add_cli_args(parser)
    OmniDuplexEvalSubcommand.cmd(
        parser.parse_args(
            [
                "generate",
                "--dataset",
                str(manifest),
                "--family",
                "pr",
                "--model",
                "mock",
                "--ref-audio",
                str(manifest),
                "--response-root",
                str(response_root),
                *extra,
            ]
        )
    )


def _metrics_for(sample_id: str, *, ttft_ms: float, ttfp_ms: float, rtf: float) -> GenerateSampleResult:
    split = "PR_correction"
    return GenerateSampleResult(
        output=Path(split) / f"{sample_id}.json",
        request_metrics=[{"sample_id": sample_id, "split": split, "ttft_ms": ttft_ms, "ttfp_ms": ttfp_ms, "rtf": rtf}],
        session_metrics={
            "sample_id": sample_id,
            "split": split,
            "stream_ttft_ms": ttft_ms,
            "stream_ttfp_ms": ttfp_ms,
            "stream_rtf": rtf,
        },
    )


def _fake_generate(results: dict[str, GenerateSampleResult | None]):
    async def generate(
        sample: DuplexSample,
        *,
        output_root: str | Path,
        url: str,
        model: str,
        ref_audio: str | Path,
        fps: float = 1.0,
        mix: str = "question",
        pace: str = "realtime",
        clock: str = "media",
        overwrite: bool = False,
        unit_ms: int = 1000,
        collect_stage_metrics: bool = False,
        instructions: str | None = None,
        turn_detection: str = "none",
        backend: str = "openai-realtime-duplex",
        voice: str | None = None,
    ) -> GenerateSampleResult:
        _ = (
            url,
            model,
            ref_audio,
            fps,
            mix,
            pace,
            clock,
            overwrite,
            unit_ms,
            collect_stage_metrics,
            instructions,
            turn_detection,
            backend,
            voice,
        )
        result = results[sample.id]
        if result is None:
            return GenerateSampleResult(
                output=Path(output_root) / sample.split / f"{sample.id}.json",
                generated=False,
            )
        return result

    return generate


def test_cli_print_stage_aggregates_generated_responses_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
):
    manifest = _pr_manifest(tmp_path, ("sample-1",))
    split = "PR_correction"
    snapshot = {
        "stage_name": "thinker",
        "final_output_type": "text",
        "output_unit_type": "text",
    }
    result = GenerateSampleResult(
        output=tmp_path / "responses" / split / "sample-1.json",
        metadata={"response_done": True},
        request_metrics=[
            {
                "sample_id": "sample-1",
                "split": split,
                "response_id": "response-1",
                "stage_metrics": {
                    "0": {
                        **snapshot,
                        "num_tokens_out": 20,
                        "serving_time_to_first_output_ms": 100.0,
                    }
                },
            },
            {
                "sample_id": "sample-1",
                "split": split,
                "response_id": "response-2",
                "stage_metrics": {
                    "0": {
                        **snapshot,
                        "num_tokens_out": 30,
                        "serving_time_to_first_output_ms": 300.0,
                    }
                },
            },
        ],
    )
    monkeypatch.setattr(cli, "generate_sample", _fake_generate({"sample-1": result}))

    _run_generate_cli(manifest, tmp_path / "responses", "--print-stage")

    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out.count("Stage 0 (thinker)") == 1
    assert "Stage generated tokens:" in captured.out
    assert "50" in captured.out
    assert "Mean Serving TTFT (ms):" in captured.out
    assert "200.00" in captured.out


@pytest.mark.parametrize(
    ("metadata", "error"),
    [
        pytest.param({"response_done": False}, "response.done timed out", id="drain-timeout"),
        pytest.param({"response_done": True}, "session.close timed out", id="close-timeout"),
        pytest.param({"response_done": True}, "server error", id="server-error"),
        pytest.param({"response_done": False}, "", id="incomplete"),
        pytest.param({}, "", id="missing-completion"),
    ],
)
@pytest.mark.parametrize("include_success", [False, True], ids=["all-failed", "mixed"])
def test_cli_print_stage_excludes_failed_sessions_with_snapshots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
    metadata: dict[str, object],
    error: str,
    include_success: bool,
):
    split = "PR_correction"

    def make_result(
        sample_id: str, tokens: int, ttft_ms: float, *, metadata: dict[str, object], error: str = ""
    ) -> GenerateSampleResult:
        return GenerateSampleResult(
            output=tmp_path / "responses" / split / f"{sample_id}.json",
            generated=True,
            request_metrics=[
                {
                    "sample_id": sample_id,
                    "split": split,
                    "response_id": f"{sample_id}-response",
                    "stage_metrics": {
                        "0": {
                            "stage_name": "thinker",
                            "final_output_type": "text",
                            "output_unit_type": "text",
                            "num_tokens_out": tokens,
                            "serving_time_to_first_output_ms": ttft_ms,
                        }
                    },
                }
            ],
            metadata=metadata,
            error=error,
        )

    results: dict[str, GenerateSampleResult | None] = {
        "failed": make_result("failed", 999, 9000.0, metadata=metadata, error=error)
    }
    if include_success:
        results["success"] = make_result("success", 20, 100.0, metadata={"response_done": True})
    # Skipped samples must not be counted as failures or contribute snapshots.
    results["skipped"] = GenerateSampleResult(output=tmp_path / "responses" / split / "skipped.json", generated=False)
    manifest = _pr_manifest(tmp_path, tuple(results))
    monkeypatch.setattr(cli, "generate_sample", _fake_generate(results))

    _run_generate_cli(manifest, tmp_path / "responses", "--print-stage")

    captured = capsys.readouterr()
    assert "Excluded 1 failed sample(s) from stage metrics." in captured.err
    assert "1 skipped sample(s)" in captured.err
    assert "No stage metrics were returned" not in captured.err
    if include_success:
        assert captured.out.count("Stage 0 (thinker)") == 1
        for label, expected in (
            ("Stage generated tokens:", "20"),
            ("Mean Serving TTFT (ms):", "100.00"),
            ("Median Serving TTFT (ms):", "100.00"),
            ("P99 Serving TTFT (ms):", "100.00"),
        ):
            line = next(line for line in captured.out.splitlines() if line.startswith(label))
            assert line.removeprefix(label).strip() == expected
    else:
        assert captured.out == ""


def test_cli_print_stage_explains_skipped_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
):
    manifest = _pr_manifest(tmp_path, ("sample-1",))
    skipped = GenerateSampleResult(
        output=tmp_path / "responses" / "PR_correction" / "sample-1.json",
        generated=False,
    )
    monkeypatch.setattr(cli, "generate_sample", _fake_generate({"sample-1": skipped}))

    _run_generate_cli(manifest, tmp_path / "responses", "--print-stage")

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "use --overwrite to regenerate" in captured.err
    assert "No stage metrics were returned" not in captured.err


def test_merge_duplex_metrics_report_replaces_only_incoming_sample_keys():
    existing = build_duplex_metrics_report(
        request_metrics=[
            {"sample_id": "kept", "split": "PR_correction", "ttft_ms": 11.0},
            {"sample_id": "replaced", "split": "PR_correction", "ttft_ms": 12.0},
        ],
        session_metrics=[
            {"sample_id": "kept", "split": "PR_correction", "stream_ttft_ms": 11.0},
            {"sample_id": "replaced", "split": "PR_correction", "stream_ttft_ms": 12.0},
        ],
    )
    merged = merge_duplex_metrics_report(
        existing,
        request_metrics=[{"sample_id": "replaced", "split": "PR_correction", "ttft_ms": 99.0}],
        session_metrics=[{"sample_id": "replaced", "split": "PR_correction", "stream_ttft_ms": 99.0}],
    )
    assert [row["sample_id"] for row in merged["duplex_request_metrics"]] == ["kept", "replaced"]
    assert merged["duplex_request_metrics"][1]["ttft_ms"] == 99.0
    assert merged["duplex_stream_ttft_ms"]["mean"] == 55.0


def test_read_duplex_metrics_report_returns_none_when_missing(tmp_path: Path):
    assert read_duplex_metrics_report(tmp_path / DUPLEX_METRICS_FILENAME) is None


def test_read_duplex_metrics_report_rejects_invalid_json(tmp_path: Path):
    path = tmp_path / DUPLEX_METRICS_FILENAME
    path.write_text("{not-json", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        read_duplex_metrics_report(path)


def test_merge_duplex_metrics_report_without_existing_is_passthrough():
    merged = merge_duplex_metrics_report(
        None,
        request_metrics=[{"sample_id": "a", "split": "PR_correction", "ttft_ms": 1.0}],
        session_metrics=[{"sample_id": "a", "split": "PR_correction", "stream_ttft_ms": 1.0}],
    )
    assert merged["duplex_request_metrics"][0]["ttft_ms"] == 1.0
    assert merged["duplex_stream_ttft_ms"]["mean"] == 1.0


def test_merge_duplex_metrics_report_rejects_non_object_rows():
    with pytest.raises(ValueError, match="duplex_request_metrics entries must be JSON objects"):
        merge_duplex_metrics_report(
            {"duplex_request_metrics": ["bad"]},
            request_metrics=[],
            session_metrics=[],
        )


def test_cli_generate_all_skipped_keeps_existing_metrics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    manifest = _pr_manifest(tmp_path, ("sample-1",))
    response_root = tmp_path / "responses"
    monkeypatch.setattr(
        cli,
        "generate_sample",
        _fake_generate({"sample-1": _metrics_for("sample-1", ttft_ms=10.0, ttfp_ms=20.0, rtf=0.5)}),
    )
    _run_generate_cli(manifest, response_root)
    monkeypatch.setattr(cli, "generate_sample", _fake_generate({"sample-1": None}))
    _run_generate_cli(manifest, response_root)
    duplex_metrics = json.loads((response_root / DUPLEX_METRICS_FILENAME).read_text(encoding="utf-8"))
    assert duplex_metrics["duplex_request_metrics"][0]["ttft_ms"] == 10.0
    assert duplex_metrics["duplex_stream_ttft_ms"]["mean"] == 10.0
    assert duplex_metrics["duplex_stream_ttfp_ms"]["mean"] == 20.0
    assert duplex_metrics["duplex_stream_rtf"]["mean"] == 0.5


def test_cli_generate_partial_resume_merges_metrics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    manifest = _pr_manifest(tmp_path, ("sample-1", "sample-2"))
    response_root = tmp_path / "responses"
    monkeypatch.setattr(
        cli,
        "generate_sample",
        _fake_generate(
            {
                "sample-1": _metrics_for("sample-1", ttft_ms=10.0, ttfp_ms=20.0, rtf=0.5),
                "sample-2": _metrics_for("sample-2", ttft_ms=30.0, ttfp_ms=40.0, rtf=0.25),
            }
        ),
    )
    _run_generate_cli(manifest, response_root)
    monkeypatch.setattr(
        cli,
        "generate_sample",
        _fake_generate(
            {
                "sample-1": None,
                "sample-2": _metrics_for("sample-2", ttft_ms=90.0, ttfp_ms=80.0, rtf=1.5),
            }
        ),
    )
    _run_generate_cli(manifest, response_root)
    duplex_metrics = json.loads((response_root / DUPLEX_METRICS_FILENAME).read_text(encoding="utf-8"))
    by_id = {row["sample_id"]: row for row in duplex_metrics["duplex_request_metrics"]}
    assert by_id["sample-1"]["ttft_ms"] == 10.0
    assert by_id["sample-2"]["ttft_ms"] == 90.0
    assert duplex_metrics["duplex_stream_ttft_ms"]["mean"] == 50.0
    assert duplex_metrics["duplex_stream_ttfp_ms"]["mean"] == 50.0
    assert duplex_metrics["duplex_stream_rtf"]["mean"] == 1.0


def test_overwrite_silent_sample_drops_previous_replies(tmp_path: Path):
    first = {"split": "PR_correction", "sample_id": "first"}
    kept = {"split": "PR_correction", "sample_id": "kept"}
    cli._write_duplex_metrics(
        tmp_path,
        [
            GenerateSampleResult(
                output=tmp_path / f"{sample['sample_id']}.json",
                request_metrics=[{**sample, "real_time_factor": factor}],
                session_metrics={**sample, "real_time_factor_coverage": {"measured": 1}},
            )
            for sample, factor in ((first, 3.0), (kept, 0.5))
        ],
    )
    silent = GenerateSampleResult(
        output=tmp_path / "first.json", session_metrics={**first, "real_time_factor_coverage": {"measured": 0}}
    )
    path = cli._write_duplex_metrics(tmp_path, [silent])
    report = json.loads(path.read_text())
    assert report["real_time_factor_coverage"]["measured"] == report["real_time_factor"]["count"] == 1
    assert report["real_time_factor"]["p90"] == 0.5


def test_collect_duplex_session_metrics_matches_omniinteract_window():
    collector = EventCollector()
    audio = {
        "type": "response.output_audio.delta",
        "response_id": "r1",
        "format": "pcm16",
        "delta": base64.b64encode(bytes((1, 0)) * 2400).decode(),
        "sample_rate_hz": 24_000,
        "metadata": {"audio_duration_ms": 100},
    }
    collector.add({"type": "response.created", "response": {"id": "r1"}}, received_at_s=10.1)
    collector.add(
        {"type": "response.output_text.delta", "response_id": "r1", "delta": "Done."},
        received_at_s=10.2,
    )
    collector.add(audio, received_at_s=10.3)
    collector.add({"type": "response.done", "response": {"id": "r1"}}, received_at_s=10.4)
    collector.note_client_append({"sent_at_s": 10.05, "event_id": "append-1"})
    bundle = collect_duplex_session_metrics(collector, stream_start=10.0, session_id="sample")
    assert bundle.request_metrics[0]["ttft_ms"] == 100.0
    assert bundle.request_metrics[0]["ttfp_ms"] == 200.0
    assert bundle.request_metrics[0]["rtf"] == 2.0
    assert bundle.request_metrics[0]["client_ttfp_ms"] == 250.0
    assert bundle.request_metrics[0]["client_audio_generation_ms"] == 250.0
    assert bundle.request_metrics[0]["client_rtf"] == 2.5
    assert bundle.session_metrics["stream_ttft_ms"] == 200.0
    assert bundle.session_metrics["stream_ttfp_ms"] == 300.0
    report = build_duplex_metrics_report(
        request_metrics=bundle.request_metrics,
        session_metrics=[bundle.session_metrics],
    )
    assert report["duplex_stream_ttft_ms"]["mean"] == 200.0
    assert report["duplex_stream_ttfp_ms"]["mean"] == 300.0


def test_collect_duplex_session_metrics_keeps_all_engine_stages():
    collector = EventCollector()
    audio = {
        "type": "response.output_audio.delta",
        "response_id": "r1",
        "format": "pcm16",
        "delta": base64.b64encode(bytes((1, 0)) * 2400).decode(),
        "sample_rate_hz": 24_000,
        "metadata": {
            "audio_duration_ms": 100,
            "vllm_omni": {
                "stage_metrics": {
                    "0": {
                        "final_output_type": "text",
                        "num_tokens_out": 4,
                        "vllm_ttft_ms": 12.0,
                        "vllm_tpot_ms": 3.0,
                        "vllm_itls_ms": [3.0],
                    },
                    "1": {
                        "output_unit_type": "stream",
                        "output_unit_count": 8,
                        "serving_time_to_first_output_ms": 40.0,
                        "time_per_output_unit_ms": 5.0,
                        "inter_output_latencies_ms": [5.0],
                    },
                    "2": {
                        "final_output_type": "audio",
                        "serving_time_to_first_output_ms": 80.0,
                    },
                }
            },
        },
    }
    collector.add({"type": "response.created", "response": {"id": "r1"}}, received_at_s=10.1)
    collector.add(
        {"type": "response.output_text.delta", "response_id": "r1", "delta": "Done."},
        received_at_s=10.2,
    )
    collector.add(audio, received_at_s=10.3)
    collector.add({"type": "response.done", "response": {"id": "r1"}}, received_at_s=10.4)
    bundle = collect_duplex_session_metrics(collector, stream_start=10.0, session_id="sample")
    stages = bundle.request_metrics[0]["stages"]
    assert list(stages) == ["0", "1", "2"]
    assert stages["0"] == bundle.request_metrics[0]["stage0_tokens"]
    assert stages["1"]["ttfc_ms"] == 40.0
    assert stages["1"]["tpop_ms"] == 5.0
    assert stages["2"]["ttfp_ms"] == 80.0
    assert bundle.session_metrics["stages"]["0"]["tpot_ms"]["mean"] == 3.0
    assert bundle.session_metrics["stages"]["2"]["ttfp_ms"]["mean"] == 80.0
    report = build_duplex_metrics_report(
        request_metrics=bundle.request_metrics,
        session_metrics=[bundle.session_metrics],
    )
    assert "duplex_stream_stages" not in report


def test_judge_exercises_openai_http_schema():
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers["Content-Length"])
            requests.append((self.path, self.headers["Authorization"], json.loads(self.rfile.read(length))))
            payload = json.dumps(
                {"choices": [{"message": {"content": '{"success_score": 1}'}, "finish_reason": "stop"}]}
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        judge = DuplexJudge(f"http://127.0.0.1:{server.server_port}", "judge", api_key="token")
        assert judge.chat("prompt") == '{"success_score": 1}'
    finally:
        server.shutdown()
        thread.join()
        server.server_close()

    path, authorization, payload = requests[0]
    assert path == "/v1/chat/completions"
    assert authorization == "Bearer token"
    assert payload["model"] == "judge"
    assert payload["messages"] == [{"role": "user", "content": "prompt"}]


def test_session_metrics_copy_raw_stage_maps(monkeypatch):
    collector = EventCollector()
    collector.add({"type": "response.created", "response": {"id": "r1"}}, received_at_s=1.0)
    snapshots = {"0": {"num_tokens_out": 7, "stage_gen_time_ms": 10.0}}
    monkeypatch.setattr(collector, "timing_summary", lambda **kwargs: {"stage_metrics": snapshots})
    monkeypatch.setattr(collector, "global_timing_summary", lambda **kwargs: {})

    bundle = collect_duplex_session_metrics(collector, stream_start=1.0, session_id="sample")
    retained = bundle.request_metrics[0]["stage_metrics"]
    assert retained == snapshots
    retained["0"]["num_tokens_out"] = 99
    retained["1"] = {"stage_gen_time_ms": 5.0}
    assert snapshots == {"0": {"num_tokens_out": 7, "stage_gen_time_ms": 10.0}}


@pytest.mark.asyncio
@pytest.mark.parametrize(("acknowledge_image", "consumed_ms"), [(True, 20), (False, 20), (True, 10)])
async def test_sglang_session_requires_all_frames_and_input_drain(acknowledge_image, consumed_ms):
    import websockets

    from vllm_omni.benchmarks.duplex.sglang_session import SGLangEvalClient

    received = []

    async def handler(ws):
        await ws.send(json.dumps({"type": "session.created", "session": {"sglang": {"granted": None}}}))
        async for message in ws:
            event = json.loads(message)
            received.append(event)
            kind = event["type"]
            if kind == "session.update":
                assert event["session"]["output_modalities"] == ["audio"]
                assert event["session"]["sglang"]["sampling"]["force_listen_count"] == 0
                grant = {
                    "native_full_duplex": False,
                    "input_modalities": ["image", "audio"],
                    "output_modalities": ["audio"],
                    "input_audio_format": {"type": "audio/pcm", "rate": 16000},
                    "output_audio_format": {"type": "audio/pcm", "rate": 24000},
                }
                reply = {"type": "session.updated", "session": {"sglang": {"granted": grant}}}
            elif kind == "sglang.input_image.append" and acknowledge_image:
                reply = {"type": "sglang.input_image.accepted"}
            elif kind == "sglang.input_audio.end":
                await ws.send(json.dumps({"type": "response.created", "response": {"id": "r1"}}))
                await ws.send(
                    json.dumps({"type": "response.output_audio.delta", "response_id": "r1", "delta": "AAAAAA=="})
                )
                reply = {
                    "type": "sglang.input_audio.drained",
                    "accepted_end_ms": 20,
                    "consumed_ms": consumed_ms,
                    "discarded_ms": 0,
                }
            elif kind == "session.close":
                reply = {"type": "session.closed"}
            else:
                continue
            await ws.send(json.dumps({**reply, "client_event_id": event["event_id"]}))

    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        url = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1/realtime"
        async with SGLangEvalClient(url, frame_times=[5], additional_headers=None) as client:
            await client.configure(
                "model", instructions=None, ref_audio=None, turn_detection=None, extra_body={"force_listen_count": 0}
            )
            await client.stream_av_units([(bytes(320), b"frame"), (bytes(320), None)], realtime=False)
            if acknowledge_image and consumed_ms == 20:
                await client.finish_input(timeout_s=1)
                assert client.delivery == {"accepted_frames": 1, "input_drained_ms": 20}
            else:
                with pytest.raises(ValueError, match="complete audiovisual clip"):
                    await client.finish_input(timeout_s=1)
            await client.acknowledge_playback()
            await client.close_session(timeout_s=1)

    assert [e["type"] for e in received] == [
        "session.update",
        "sglang.input_image.append",
        "input_audio_buffer.append",
        "input_audio_buffer.append",
        "sglang.input_audio.end",
        "session.close",
    ]
    assert [e["sglang"] for e in received[1:4]] == [
        {"t_ms": 5},
        {"seq": 0, "t_start_ms": 0},
        {"seq": 1, "t_start_ms": 10},
    ]


@pytest.mark.asyncio
async def test_sglang_native_reply_finishes_before_input_ends():
    from vllm_omni.benchmarks.duplex.sglang_session import SGLangEvalClient

    client = SGLangEvalClient("ws://localhost", additional_headers=None, frame_times=[])
    client.native_unit_samples = 320
    client.samples_sent = 480  # The clip stops halfway through unit_1.
    events = client.events.events
    events.append({"type": "response.created", "response": {"id": "r"}})
    sent = []

    async def send(event):
        if event["type"] == "input_audio_buffer.append":
            samples = len(base64.b64decode(event["audio"])) // 2
            sent.append(samples)
            client.samples_sent += samples
            index = client.samples_sent // 320 - 1
            if index == 3:
                events.append({"type": "response.done", "response": {"id": "r"}})
            events.append({"type": "sglang.unit.done", "unit_id": f"unit_{index}"})
        else:
            assert events[-2]["type"] == "response.done"
            events.append(
                {
                    "type": "sglang.input_audio.drained",
                    "client_event_id": event["event_id"],
                    "accepted_end_ms": 80,
                    "consumed_ms": 80,
                    "discarded_ms": 0,
                }
            )

    client.send = send
    await client.finish_input(timeout_s=1)
    assert sent == [160, 320, 320]
    assert client.delivery == {"accepted_frames": 0, "input_drained_ms": 80, "drain_padding_ms": 50}


@pytest.mark.asyncio
@pytest.mark.parametrize("disconnect", [False, True])
async def test_input_clock_replays_whole_units_and_excludes_drain_silence(tmp_path, monkeypatch, disconnect):
    import websockets

    from vllm_omni.benchmarks.duplex.omni_duplex_eval_serving import OmniDuplexEvalSampleRequest
    from vllm_omni.benchmarks.patch import patch

    appends = []

    async def handler(ws):
        async for raw in ws:
            event = json.loads(raw)
            if event["type"] == "session.update":
                assert event["session"]["extra_body"]["clock"] == "input"
                caps = {
                    "required_input_modalities": ["audio"],
                    "optional_input_modalities": ["video"],
                    "chunk_period_ms": 1000,
                }
                await ws.send(json.dumps({"type": "session.created", "session": {"capabilities": caps}}))
            elif event["type"] == "input_audio_buffer.append":
                appends.append(event)
                if disconnect:
                    await ws.close()
                    return
                if len(appends) == 1:
                    await ws.send(json.dumps({"type": "input_audio_buffer.speech_started"}))
                unit = {"end_ms": event["audio_end_ms"], "decision": "listen"}
                await ws.send(json.dumps({"type": "input_audio_buffer.processed", "units": [unit]}))
            elif event["type"] == "session.close":
                await ws.send(json.dumps({"type": "session.closed"}))
                return
            else:
                assert event["type"] != "input_audio_buffer.commit"

    monkeypatch.setattr(runner, "_COMPLETION_SETTLE_S", 0.01)
    sample = DuplexSample("sample", "PR_correction", "pr", "correction", tmp_path / "v", tmp_path / "a")
    pcm = b"\1\0" * 12000
    prepared = runner.PreparedSample(pcm, ((0.0, b"jpeg"),), 0.75, None, None)
    monkeypatch.setattr(patch, "prepare_duplex_eval_sample", lambda _: prepared)
    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        request = patch.MixRequestFuncInput(
            api_url=f"ws://127.0.0.1:{port}/v1/realtime?duplex=1",
            model="mock",
            prompt="",
            prompt_len=1,
            output_len=1,
            request_id="test",
            extra_body={"clock": "input"},
        )
        request.duplex_eval_sample = OmniDuplexEvalSampleRequest(
            prompt="", prompt_len=1, expected_output_len=1, sample=sample, response_root=tmp_path
        )
        result = await patch._async_request_duplex_eval(request, pbar=None)

    assert base64.b64decode(appends[0]["audio"]) == pcm + bytes(8000)
    assert appends[0]["video_frames"] == [base64.b64encode(b"jpeg").decode()]
    metrics = result.duplex_session_metrics
    assert metrics["units_expected"] == 1
    if disconnect:
        assert not result.success and result.error
        assert metrics["units_completed"] == 0
        assert metrics["units_missed"] == 1
    else:
        assert base64.b64decode(appends[1]["audio"]) == bytes(32000)
        assert result.success and not result.error
        assert metrics["units_completed"] == 1

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CPU coverage of the public serving benchmark and shared DuplexEval runner."""

import asyncio
import json
import math
import threading
import time
import weakref
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import aiohttp
import httpx
import pybase64 as base64
import pytest
import websockets
from aiohttp import web
from aiohttp.test_utils import TestServer as AiohttpTestServer
from fastapi import FastAPI

from tests.helpers.assertions import assert_duplex_artifact_publication
from vllm_omni.benchmarks.duplex import omni_duplex_eval_runner as runner
from vllm_omni.benchmarks.duplex import omni_duplex_eval_serving as adapter
from vllm_omni.benchmarks.metrics.metrics import _build_stage_metrics_from_outputs
from vllm_omni.benchmarks.patch import patch
from vllm_omni.benchmarks.patch.patch import MixRequestFuncInput
from vllm_omni.clients import duplex as duplex_client
from vllm_omni.clients import realtime as realtime_client
from vllm_omni.entrypoints.cli.benchmark.cli_args import preprocess_serve_args
from vllm_omni.entrypoints.cli.benchmark.serve import OmniBenchmarkServingSubcommand
from vllm_omni.utils.tracking_parser import TrackingArgumentParser

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.benchmark]


def _args(tmp_path, *extra, ref_audio=True):
    ref = tmp_path / "reference.wav"
    ref.write_bytes(b"reference")
    manifest = tmp_path / "samples.json"
    manifest.write_text(
        json.dumps(
            [
                {"id": str(i), "split": "PR_correction", "video": "video.mp4", "question_audio": "question.wav"}
                for i in range(2)
            ]
        )
    )
    parser = TrackingArgumentParser()
    OmniBenchmarkServingSubcommand.add_cli_args(parser)
    return parser.parse_args(
        [
            "--model",
            "mock",
            "--backend",
            "openai-realtime-duplex",
            "--dataset-name",
            "omni-duplex-eval",
            "--dataset-path",
            str(manifest),
            "--endpoint",
            "/v1/realtime",
            *(["--duplex-eval-ref-audio", str(ref)] if ref_audio else []),
            "--duplex-eval-response-root",
            str(tmp_path / "responses"),
            "--disable-shuffle",
            *extra,
        ]
    )


@pytest.fixture
def prepared(monkeypatch):
    value = runner.PreparedSample(b"\0\0" * 160, ((0.0, b"jpeg"),), 0.01, "data:audio/wav;base64,cmVm", "hash")
    monkeypatch.setattr(adapter, "prepare_sample", lambda *args, **kwargs: value)
    return value


def _samples(tmp_path):
    args = _args(tmp_path)
    preprocess_serve_args(args)
    return patch.get_samples(args, None)


def _request(sample, *, measured=True):
    request = MixRequestFuncInput(
        model="mock",
        model_name="served-model",
        prompt="",
        api_url="http://localhost:8000/v1/realtime",
        prompt_len=0,
        output_len=0,
        request_id=sample.request_id if measured else None,
    )
    adapter.attach_duplex_eval(sample, request)
    return request


def _result(sample):
    return runner.GenerateSampleResult(
        output=sample.response_root / sample.sample.split / f"{sample.sample.id}.json",
        request_metrics=[{"stage0_tokens": {"output_token_count": 3, "itls_ms": [10.0, 30.0]}}],
        session_metrics={"ttft_ms": {"mean": 100.0}, "ttfp_ms": {"mean": 200.0}, "rtf": {"mean": 0.5}},
        timed_sentences=[{"sentence": "Done.", "start": 0.01, "end": 0.01}],
        timed_chunks=[{"text": "Done.", "current_time": 0.01}],
        metadata={"response_done": True, "clock": "media"},
        output_tokens=3,
        audio_bytes=48000,
    )


@pytest.mark.parametrize("count,expected", [(None, 2), ("0", 2), ("1", 1), ("100", 2)])
def test_selection_uses_standard_prompt_count(tmp_path, prepared, count, expected):
    args = _args(tmp_path, *([] if count is None else ["--num-prompts", count]))
    preprocess_serve_args(args)
    requests = patch.get_samples(args, None)
    assert len(requests) == args.num_prompts == expected
    assert args.max_concurrency == 1
    assert all(request.ref_audio is requests[0].ref_audio for request in requests)
    assert len({request.request_id for request in requests}) == expected


@pytest.mark.parametrize("instructions", [None, "", "Reply briefly."])
def test_session_instructions_preserve_native_default_or_explicit_override(tmp_path, prepared, instructions):
    args = _args(
        tmp_path, *([] if instructions is None else ["--duplex-eval-instructions", instructions]), ref_audio=False
    )
    preprocess_serve_args(args)
    requests = patch.get_samples(args, None)
    expected = runner.DEFAULT_INSTRUCTIONS if instructions is None else instructions or None
    assert all(request.instructions == expected and request.ref_audio is None for request in requests)


def test_repeated_sweep_runs_keep_artifacts_isolated(tmp_path, prepared):
    args = _args(tmp_path)
    preprocess_serve_args(args)
    parent = args.duplex_eval_response_root
    roots = []
    for concurrency in (1, 2):
        args.max_concurrency = concurrency
        samples = patch.get_samples(args, None)
        outputs = []
        for sample in samples:
            output = patch.MixRequestFuncOutput(success=True)
            output.duplex_eval_result = replace(_result(sample), timed_sentences=[{"sentence": str(concurrency)}])
            outputs.append(output)
        summary = adapter.finalize_duplex_eval(samples, outputs)
        root = Path(summary["response_root"])
        assert summary["published"] == len(samples) and not summary["artifact_errors"]
        assert all(sample.response_root == root for sample in samples)
        assert args.duplex_eval_response_root == parent
        roots.append(root)
    assert roots[0] != roots[1]
    assert all(root.parent == parent for root in roots)
    for concurrency, root in enumerate(roots, start=1):
        assert json.loads((root / "PR_correction/0.json").read_text())["sentences"] == [{"sentence": str(concurrency)}]


@pytest.mark.parametrize("count,pool_size,expected_count", [(0, 1, 1), (1, 2, 1), (2, 2, 2), (4, 2, 4)])
def test_sample_pool_replays_inputs_with_distinct_metrics_and_artifacts(
    tmp_path, prepared, count, pool_size, expected_count
):
    args = _args(tmp_path, "--num-prompts", str(count), "--duplex-sample-pool-size", str(pool_size))
    preprocess_serve_args(args)
    samples = patch.get_samples(args, None)
    assert len(samples) == args.num_prompts == expected_count
    assert len({sample.request_id for sample in samples}) == expected_count
    assert len({sample.sample.id for sample in samples}) == expected_count
    if count == 4:
        assert [sample.sample.id for sample in samples] == ["0", "1", "0__repeat_1", "1__repeat_1"]
        assert samples[2].sample.video == samples[0].sample.video
        assert samples[2].sample.raw is samples[0].sample.raw
    outputs = []
    for index, sample in enumerate(samples):
        output = patch.MixRequestFuncOutput(success=True)
        output.duplex_eval_result = replace(_result(sample), timed_sentences=[{"sentence": str(index)}])
        outputs.append(output)
    summary = adapter.finalize_duplex_eval(samples, outputs)
    assert summary["published"] == expected_count and not summary["artifact_errors"]
    for index, sample in enumerate(samples):
        path = sample.response_root / sample.sample.split / f"{sample.sample.id}.json"
        assert json.loads(path.read_text())["sentences"] == [{"sentence": str(index)}]


@pytest.mark.parametrize(
    "extra, message",
    [
        (["--duplex-eval-evaluate"], "without answer evaluation"),
        (["--no-oversample"], "conflicts with --no-oversample"),
        (["--duplex-sample-pool-size", "3"], "Requested 3 distinct duplex samples, but selected 2"),
        (["--dataset-name", "random"], "requires OmniInteract or Omni-DuplexEval"),
    ],
)
def test_sample_pool_rejects_incompatible_or_incomplete_workloads(tmp_path, extra, message):
    args = _args(tmp_path, "--num-prompts", "4", "--duplex-sample-pool-size", "2", *extra)
    with pytest.raises(ValueError, match=message):
        patch.get_samples(args, None)


@pytest.mark.parametrize("second_id", ["0__repeat_1", "0__repeat_1.meta"])
def test_sample_pool_rejects_repeated_response_or_metadata_collisions(tmp_path, second_id):
    args = _args(tmp_path, "--num-prompts", "4", "--duplex-sample-pool-size", "2")
    manifest = Path(args.dataset_path)
    rows = json.loads(manifest.read_text())
    rows[1]["id"] = second_id
    manifest.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="Repeated duplex output identity would collide"):
        patch.get_samples(args, None)


@pytest.mark.asyncio
async def test_standalone_preparation_keeps_event_loop_responsive(tmp_path, prepared, monkeypatch):
    sample = _samples(tmp_path)[0]
    loop = asyncio.get_running_loop()
    preparing = asyncio.Event()
    loop_progress = threading.Event()

    def slow_prepare(*args, **kwargs):
        loop.call_soon_threadsafe(preparing.set)
        # Only the event-loop coroutine below can release preparation. On the
        # old synchronous path it cannot run until this bounded wait fails.
        assert loop_progress.wait(5), "media preparation blocked the event loop"
        return prepared

    monkeypatch.setattr(runner, "prepare_sample", slow_prepare)
    monkeypatch.setattr(runner, "_COMPLETION_SETTLE_S", 0.05)

    async def handler(socket):
        async for raw in socket:
            event = json.loads(raw)
            if event["type"] == "session.update":
                await socket.send(json.dumps({"type": "session.created"}))
            elif event["type"] == "input_audio_buffer.commit":
                await socket.send(json.dumps({"type": "input_audio_buffer.committed"}))
                await socket.send(json.dumps({"type": "response.created", "response": {"id": "r1"}}))
                await socket.send(json.dumps({"type": "response.done", "response": {"id": "r1"}}))
            elif event["type"] == "session.close":
                await socket.send(json.dumps({"type": "session.closed"}))
                return

    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        task = asyncio.create_task(
            runner.generate_sample(
                sample.sample,
                url=f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1/realtime",
                model="mock",
                ref_audio=sample.ref_audio,
                output_root=sample.response_root,
            )
        )
        try:
            await asyncio.wait_for(preparing.wait(), timeout=10)
        finally:
            loop_progress.set()
        result = await asyncio.wait_for(task, timeout=10)
    assert not result.error and result.metadata["response_done"]
    assert result.output.exists()


@pytest.mark.parametrize(
    "option,value",
    [
        ("--backend", "openai"),
        ("--endpoint", "/v1/chat/completions"),
        ("--num-prompts", "-1"),
        ("--max-concurrency", "0"),
        ("--probe-request-rate", "1"),
    ],
)
def test_invalid_cli_combinations(tmp_path, option, value):
    with pytest.raises(ValueError):
        preprocess_serve_args(_args(tmp_path, option, value))


def test_evaluation_requires_a_judge_model(tmp_path):
    with pytest.raises(ValueError, match="--duplex-eval-judge-model"):
        preprocess_serve_args(_args(tmp_path, "--duplex-eval-evaluate"))


def test_duplex_eval_accepts_model_server_profiling(tmp_path):
    args = _args(tmp_path, "--profile")
    preprocess_serve_args(args)
    assert args.profile is True


@pytest.mark.parametrize(
    "option,value",
    [
        ("--duplex-eval-judge-timeout-s", "nan"),
        ("--duplex-eval-judge-fps", "0"),
        ("--duplex-eval-judge-frame-max-side", "-1"),
        ("--duplex-eval-window-size", "-1"),
        ("--duplex-eval-eval-workers", "0"),
        ("--duplex-eval-judge-samples", "0"),
    ],
)
def test_evaluation_rejects_invalid_options(tmp_path, option, value):
    with pytest.raises(SystemExit):
        _args(tmp_path, option, value)


@pytest.mark.parametrize("frame_limit,expected_max_side", [(None, 1920), ("768", 768), ("0", None)])
def test_evaluation_reuses_selected_samples_and_existing_scores(
    tmp_path, prepared, monkeypatch, frame_limit, expected_max_side
):
    args = _args(
        tmp_path,
        "--duplex-eval-evaluate",
        "--duplex-eval-judge-model",
        "judge",
        "--duplex-eval-ids",
        "1",
        "--duplex-eval-judge-video-mode",
        "frame-sample",
        "--duplex-eval-judge-fps",
        "3",
        "--duplex-eval-window-size",
        "12",
        "--duplex-eval-judge-timeout-s",
        "0.5",
        "--duplex-eval-eval-workers",
        "2",
        "--duplex-eval-judge-samples",
        "3",
        *([] if frame_limit is None else ["--duplex-eval-judge-frame-max-side", frame_limit]),
    )
    preprocess_serve_args(args)
    samples = patch.get_samples(args, None)
    assert [request.sample.id for request in samples] == ["1"]
    observed = []
    evaluate = adapter.evaluate_sample

    def record(sample, response, score, judge, **kwargs):
        observed.append((sample.id, judge.timeout, kwargs))
        return evaluate(sample, response, score, judge, **kwargs)

    monkeypatch.setattr(adapter, "evaluate_sample", record)
    monkeypatch.setattr(adapter.DuplexJudge, "chat", lambda *args, **kwargs: '{"success_score": 1}')
    output = patch.MixRequestFuncOutput(success=True)
    output.duplex_eval_result = _result(samples[0])
    summary = adapter.finalize_duplex_eval(samples, [output])
    accuracy = summary["accuracy"]
    assert observed == [
        (
            "1",
            0.5,
            {
                "judge_fps": 3,
                "judge_video_mode": "frame-sample",
                "judge_frame_max_side": expected_max_side,
                "window_size": 12.0,
                "judge_samples": 3,
            },
        )
    ]
    assert accuracy["status"] == "completed" and accuracy["evaluated"] == accuracy["total"] == 1
    assert accuracy["judge_samples"] == 3
    score_root = Path(accuracy["score_root"])
    assert not (score_root / "PR_correction/0.json").exists()
    score = json.loads((score_root / "PR_correction/1.json").read_text())
    assert score["judge_samples"] == 3 and len(score["pr"]["events"][0]["judge_votes"]) == 3
    assert adapter.summarize_scores(score_root)["pr"] == accuracy["pr"]
    assert accuracy["pr"]["mean_all_success"] == 1
    assert json.loads((score_root / "evaluation_summary.json").read_text()) == accuracy


@pytest.mark.parametrize("failure", ["generation", "publication", "judge", "invalid_judge", "clock"])
def test_evaluation_reports_incomplete_coverage(tmp_path, prepared, monkeypatch, failure):
    samples = [
        replace(sample, evaluation=adapter.DuplexEvalEvaluation("http://judge", "judge"))
        for sample in _samples(tmp_path)
    ]
    outputs = [patch.MixRequestFuncOutput(success=True) for _ in samples]
    for sample, output in zip(samples, outputs, strict=True):
        output.duplex_eval_result = _result(sample)
    if failure == "generation":
        outputs[0].success = False
    if failure == "clock":
        outputs[0].duplex_eval_result.metadata["clock"] = "invalid"
    publish = adapter.write_sample_result

    def write(result):
        if failure == "publication" and result.output.stem == "0":
            raise OSError("disk full")
        publish(result)

    calls = 0

    def judge_chat(*args, **kwargs):
        nonlocal calls
        calls += 1
        if failure == "judge" and calls == 1:
            raise ConnectionError("judge unavailable")
        if failure == "invalid_judge" and calls <= 2:
            # 1: the original ask, 2: the format-correction retry; both invalid.
            return '{"success_score": "bad"}'
        return '{"success_score": 1}'

    monkeypatch.setattr(adapter, "write_sample_result", write)
    monkeypatch.setattr(adapter.DuplexJudge, "chat", judge_chat)
    accuracy = adapter.finalize_duplex_eval(samples, outputs)["accuracy"]
    assert accuracy["status"] == "partial" and accuracy["total"] == 2
    assert accuracy["evaluated"] == accuracy["samples"] == 1
    assert accuracy["skipped"] == int(failure in {"generation", "publication"})
    assert accuracy["failed"] == len(accuracy["errors"]) == int(failure in {"judge", "invalid_judge", "clock"})
    assert outputs[1].success


@pytest.mark.parametrize("evaluate", [False, True])
@pytest.mark.parametrize("failure", [None, "generation", "publication"])
def test_finalization_reports_published_samples_with_unfinished_responses(
    tmp_path, prepared, monkeypatch, evaluate, failure
):
    samples = _samples(tmp_path)
    if evaluate:
        samples = [
            replace(sample, evaluation=adapter.DuplexEvalEvaluation("http://judge", "judge")) for sample in samples
        ]
    outputs = [patch.MixRequestFuncOutput(success=True) for _ in samples]
    for sample, output in zip(samples, outputs, strict=True):
        output.duplex_eval_result = _result(sample)
    outputs[0].duplex_eval_result.metadata["unfinished_response_ids"] = ["tail1", "tail2"]
    if failure == "generation":
        outputs[0].success = False
    publish = adapter.write_sample_result

    def write(result):
        if failure == "publication" and result.output.stem == "0":
            raise OSError("disk full")
        publish(result)

    calls = 0

    def judge_chat(*args, **kwargs):
        nonlocal calls
        calls += 1
        return '{"success_score": 1}'

    monkeypatch.setattr(adapter, "write_sample_result", write)
    monkeypatch.setattr(adapter.DuplexJudge, "chat", judge_chat)
    summary = adapter.finalize_duplex_eval(samples, outputs)
    assert summary["published"] == (2 if failure is None else 1)
    assert summary["published_with_unfinished_responses"] == int(failure is None)
    assert len(summary["artifact_errors"]) == int(failure == "publication")
    assert calls == (summary["published"] if evaluate else 0)
    if evaluate:
        assert summary["accuracy"]["evaluated"] == summary["published"]
        assert summary["accuracy"]["pr"]["mean_all_success"] == 1


@pytest.mark.parametrize("has_result", [True, False])
def test_failed_input_clock_units_survive_report_export(tmp_path, prepared, has_result):
    from vllm_omni.benchmarks.duplex_session_metrics import failed_unit_metrics

    samples = _samples(tmp_path)
    units = {"units_expected": 4, "units_missed": 0, "unit_lags_s": [0.25] * 4}
    good = patch.MixRequestFuncOutput(success=True, duplex_session_metrics=units)
    good.duplex_eval_result = replace(_result(samples[0]), session_metrics=units)
    failed = patch.MixRequestFuncOutput(success=False, duplex_session_metrics=failed_unit_metrics(4))
    if has_result:
        failed.duplex_eval_result = replace(_result(samples[1]), session_metrics=failed.duplex_session_metrics)

    summary = adapter.finalize_duplex_eval(samples, [good, failed])
    report = json.loads((samples[0].response_root / "duplex_metrics.json").read_text())
    assert summary["published"] == 1
    assert report["sessions_failed"] == 1
    assert report["unit_miss_rate"] == 0.5
    assert report["units_expected"] == 8
    assert report["unit_lag_s"]["count"] == 4
    assert len(report["duplex_request_metrics"]) == 1


def test_admission_diagnostics_survive_without_a_sample_result(tmp_path):
    sample = _samples(tmp_path)[0]
    output = patch.MixRequestFuncOutput(duplex_admission_retries=3, duplex_admission_wait_ms=125.0)
    summary = adapter.finalize_duplex_eval([sample], [output])
    assert summary["published"] == 0
    assert summary["admission_without_result"] == [
        {"split": sample.sample.split, "id": sample.sample.id, "admission_retry_count": 3, "admission_wait_ms": 125.0}
    ]


def test_evaluation_summary_write_failure_preserves_service_results(tmp_path, prepared, monkeypatch):
    sample = replace(_samples(tmp_path)[0], evaluation=adapter.DuplexEvalEvaluation("http://judge", "judge"))
    output = patch.MixRequestFuncOutput(success=True)
    output.duplex_eval_result = _result(sample)
    write = Path.write_text

    def fail_summary(path, *args, **kwargs):
        if path.name == "evaluation_summary.json":
            raise OSError("disk full")
        return write(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_summary)
    monkeypatch.setattr(adapter.DuplexJudge, "chat", lambda *args, **kwargs: '{"success_score": 1}')
    summary = adapter.finalize_duplex_eval([sample], [output])
    assert summary["published"] == 1 and output.success
    assert summary["accuracy"] == {"status": "failed", "error": "disk full"}


@pytest.mark.parametrize("sample_id", ["same", "../escape"])
def test_rejects_colliding_or_unsafe_artifact_paths(tmp_path, prepared, sample_id):
    args = _args(tmp_path)
    manifest = Path(args.dataset_path)
    rows = json.loads(manifest.read_text())
    for row in rows:
        row["id"] = sample_id
    manifest.write_text(json.dumps(rows if sample_id == "same" else rows[:1]))
    preprocess_serve_args(args)
    with pytest.raises(ValueError, match="unique|path components"):
        patch.get_samples(args, None)
    assert not args.duplex_eval_response_root.exists()


@pytest.mark.asyncio
async def test_adapter_preserves_metrics_and_forwards_request(tmp_path, prepared, monkeypatch):
    sample = _samples(tmp_path)[0]
    expected = _result(sample)
    calls = []

    async def generate(case, **kwargs):
        calls.append((case, kwargs))
        return expected

    monkeypatch.setattr(runner, "generate_sample", generate)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    request = _request(sample)
    request.extra_headers = {"X-Custom": "test"}
    request.extra_body = {"temperature": 0.2}
    output = await patch.async_request_openai_realtime_duplex(request, session=None)
    assert output.success and output.generated_text == "Done."
    assert output.ttft == 0.1 and output.audio_ttfp == 0.2 and output.audio_rtf == 0.5
    assert output.audio_duration == 1 and output.output_tokens == 3
    assert output.itl == [0.01, 0.03] and output.tpot_measured
    assert output.text_latency == pytest.approx(0.14)
    assert output.duplex_session_metrics is expected.session_metrics
    case, kwargs = calls[0]
    assert case is sample.sample and kwargs["prepared"] is prepared
    assert kwargs["model"] == "served-model" and kwargs["url"] == request.api_url
    assert kwargs["additional_headers"]["Authorization"] == "Bearer test-key"
    assert kwargs["additional_headers"]["X-Custom"] == "test"
    assert kwargs["extra_body"] == request.extra_body and kwargs["defer_artifacts"]
    assert kwargs["turn_detection"] == "none" and kwargs["instructions"] == runner.DEFAULT_INSTRUCTIONS
    assert kwargs["mix"] == runner.MIX_QUESTION
    assert not expected.output.exists()
    summary = adapter.finalize_duplex_eval([sample], [output])
    assert summary["published"] == 1 and not summary["artifact_errors"]
    assert json.loads(expected.output.read_text()) == {
        "sentences": expected.timed_sentences,
        "chunks": expected.timed_chunks,
    }


@pytest.mark.asyncio
async def test_soundtrack_mix_reaches_preparation_and_session(tmp_path, monkeypatch):
    args = _args(tmp_path, "--duplex-eval-mix", "soundtrack")
    preprocess_serve_args(args)
    sample = patch.get_samples(args, None)[0]
    assert sample.mix == runner.MIX_SOUNDTRACK
    prepared_mix = []
    generated_mix = []

    def prepare(*args, **kwargs):
        prepared_mix.append(kwargs["mix"])
        return runner.PreparedSample(b"\0\0" * 160, (), 0.01, None, None, mix=kwargs["mix"])

    async def generate(case, **kwargs):
        generated_mix.append(kwargs["mix"])
        return _result(sample)

    monkeypatch.setattr(adapter, "prepare_sample", prepare)
    monkeypatch.setattr(runner, "generate_sample", generate)
    output = await patch.async_request_openai_realtime_duplex(_request(sample), session=None)
    assert output.success
    assert prepared_mix == generated_mix == [runner.MIX_SOUNDTRACK]


def test_soundtrack_preparation_overlays_clip_audio(tmp_path, monkeypatch):
    question = (b"\x10\x00" * 4) + (b"\x00\x00" * 4)
    soundtrack = b"\x01\x00" * 6
    monkeypatch.setattr(runner, "read_audio_pcm16", lambda path: question)
    monkeypatch.setattr(runner, "read_soundtrack_pcm16", lambda path: soundtrack)
    monkeypatch.setattr(runner, "iter_jpegs", lambda *args, **kwargs: iter(()))
    sample = runner.DuplexSample(
        id="0",
        split="PR_post_event_reminder",
        family="pr",
        task_type="post_event_reminder",
        video="clip.mp4",
        question_audio="question.wav",
        video_duration=1.0,
    )
    plain = runner.prepare_sample(sample, media_dir=tmp_path, ref_audio=None, fps=1.0)
    mixed = runner.prepare_sample(sample, media_dir=tmp_path, ref_audio=None, fps=1.0, mix=runner.MIX_SOUNDTRACK)
    assert plain.pcm == question and plain.mix == runner.MIX_QUESTION
    assert mixed.pcm == (b"\x11\x00" * 4) + (b"\x01\x00" * 2) + (b"\x00\x00" * 2)
    assert mixed.mix == runner.MIX_SOUNDTRACK
    with pytest.raises(ValueError, match="mix must be one of"):
        runner.prepare_sample(sample, media_dir=tmp_path, ref_audio=None, fps=1.0, mix="karaoke")


@pytest.mark.asyncio
async def test_generate_rejects_input_prepared_with_another_mix(tmp_path, prepared):
    sample = _samples(tmp_path)[0]
    with pytest.raises(ValueError, match="prepared input uses mix='question'"):
        await runner.generate_sample(
            sample.sample,
            url="http://localhost:8000/v1/realtime",
            model="mock",
            ref_audio=None,
            output_root=tmp_path,
            mix=runner.MIX_SOUNDTRACK,
            prepared=prepared,
        )


def test_rejects_response_metadata_collision(tmp_path, prepared):
    args = _args(tmp_path)
    path = Path(args.dataset_path)
    rows = json.loads(path.read_text())
    rows[0]["id"], rows[1]["id"] = "x", "x.meta"
    path.write_text(json.dumps(rows))
    preprocess_serve_args(args)
    with pytest.raises(ValueError, match="must not collide"):
        patch.get_samples(args, None)
    assert not args.duplex_eval_response_root.exists()


@pytest.mark.asyncio
async def test_warmup_does_not_publish_or_skip(tmp_path, prepared, monkeypatch):
    sample = _samples(tmp_path)[0]
    result = _result(sample)
    calls = 0

    async def generate(*args, **kwargs):
        nonlocal calls
        calls += 1
        return result

    monkeypatch.setattr(runner, "generate_sample", generate)
    warmups = await asyncio.gather(
        *[patch.async_request_openai_realtime_duplex(_request(sample, measured=False), session=None) for _ in range(3)]
    )
    assert all(output.success and not hasattr(output, "duplex_eval_result") for output in warmups)
    assert not result.output.exists()
    output = await patch.async_request_openai_realtime_duplex(_request(sample), session=None)
    assert calls == 4 and output.success


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["protocol", "drain", "exception", "timeout"])
async def test_failed_sessions_are_not_judge_inputs(tmp_path, prepared, monkeypatch, failure):
    sample = _samples(tmp_path)[0]

    async def generate(*args, **kwargs):
        if failure == "exception":
            raise ConnectionError("socket closed")
        if failure == "timeout":
            await asyncio.sleep(10)
        return replace(
            _result(sample),
            error="session failed",
            metadata={"response_done": failure != "drain"},
            diagnostics={"drain_timeout_state": {"committed_observed": True}},
        )

    monkeypatch.setattr(runner, "generate_sample", generate)
    monkeypatch.setattr(patch, "_omni_request_timeout_s", lambda: 0.01)
    output = await patch.async_request_openai_realtime_duplex(_request(sample), session=None)
    assert not output.success and output.error
    summary = adapter.finalize_duplex_eval([sample], [output])
    assert summary["published"] == 0
    assert not _result(sample).output.exists()
    diagnostic = sample.response_root / "failed_sessions" / sample.sample.split / f"{sample.sample.id}.json"
    if failure in {"protocol", "drain"}:
        assert summary["failed_diagnostics"] == 1
        assert json.loads(diagnostic.read_text())["diagnostics"] == {
            "drain_timeout_state": {"committed_observed": True}
        }
    else:
        assert summary["failed_diagnostics"] == 0
        assert not diagnostic.exists()


@pytest.mark.asyncio
async def test_missing_token_timing_is_not_invented(tmp_path, prepared, monkeypatch):
    sample = _samples(tmp_path)[0]
    result = replace(_result(sample), request_metrics=[], output_tokens=0, session_metrics={})

    async def generate(*args, **kwargs):
        return result

    monkeypatch.setattr(runner, "generate_sample", generate)
    output = await patch.async_request_openai_realtime_duplex(_request(sample), session=None)
    assert output.success and output.itl == [] and not output.tpot_measured
    assert output.duplex_session_metrics == {}
    metrics, _ = patch.calculate_metrics(
        input_requests=[sample],
        outputs=[output],
        dur_s=1.0,
        tokenizer=None,
        selected_percentiles=[50, 99],
        goodput_config_dict={},
        task_type=patch.TaskType.GENERATION,
        selected_percentile_metrics=["ttft"],
        max_concurrency=1,
        request_rate=float("inf"),
        benchmark_duration=1.0,
    )
    assert (metrics.num_ttft_samples, metrics.num_audio_ttfp_samples, metrics.num_audio_rtf_samples) == (0, 0, 0)
    assert math.isnan(metrics.mean_ttft_ms) and math.isnan(metrics.mean_audio_ttfp_ms)
    assert math.isnan(metrics.mean_audio_rtf)


@pytest.mark.asyncio
async def test_cancelled_request_propagates_and_cleans_up(tmp_path, prepared, monkeypatch):
    sample = _samples(tmp_path)[0]
    entered, cleaned = asyncio.Event(), asyncio.Event()

    async def generate(*args, **kwargs):
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaned.set()

    monkeypatch.setattr(runner, "generate_sample", generate)
    task = asyncio.create_task(patch.async_request_openai_realtime_duplex(_request(sample), session=None))
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cleaned.is_set() and not _result(sample).output.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error_code,success",
    [("playback_ack_too_late", True), ("playback_item_not_found", True), ("invalid_session", False)],
)
async def test_socket_errors_match_omniinteract_policy(tmp_path, prepared, error_code, success, monkeypatch):
    sample = _samples(tmp_path)[0]
    monkeypatch.setattr(runner, "_COMPLETION_SETTLE_S", 0.05)

    async def handler(socket):
        async for raw in socket:
            event = json.loads(raw)
            if event["type"] == "session.update":
                await socket.send(json.dumps({"type": "session.created"}))
            elif event["type"] == "input_audio_buffer.commit":
                for response in [
                    {"type": "input_audio_buffer.committed"},
                    {"type": "response.created", "response": {"id": "r1"}},
                    {"type": "response.done", "response": {"id": "r1", "status": "completed"}},
                    {"type": "error", "error": {"code": error_code}},
                ]:
                    await socket.send(json.dumps(response))
            elif event["type"] == "session.close":
                await socket.send(json.dumps({"type": "session.closed"}))
                return

    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        request = _request(sample)
        request.api_url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1/realtime"
        output = await patch.async_request_openai_realtime_duplex(request, session=None)
    assert output.success is success
    assert adapter.finalize_duplex_eval([sample], [output])["published"] == int(success)


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["completed", "cancelled", "failed", "incomplete", "timeout", "close_tail"])
async def test_multiturn_drain_and_clip_end(tmp_path, prepared, monkeypatch, status):
    sample = _samples(tmp_path)[0]
    tail_done = asyncio.Event()
    closed_before_tail = False
    original_wait = duplex_client.wait_for_condition

    async def bounded_wait(predicate, **kwargs):
        await original_wait(predicate, timeout_s=0.2, label=kwargs["label"])

    monkeypatch.setattr(duplex_client, "wait_for_condition", bounded_wait)
    monkeypatch.setattr(runner, "_COMPLETION_SETTLE_S", 0.05)

    async def handler(socket):
        nonlocal closed_before_tail
        pending = None
        responded = False

        async def finish_tail():
            if status == "failed":
                await socket.send(json.dumps({"type": "error", "error": {"code": "runtime_data_plane_stream_failed"}}))
            await asyncio.sleep(0.05)
            await socket.send(json.dumps({"type": "response.output_text.delta", "response_id": "r2", "delta": "Tail."}))
            await socket.send(json.dumps({"type": "response.done", "response": {"id": "r2", "status": status}}))
            # A cancelled reply can still be followed by the residual decision.
            # A failed reply is itself terminal, so it needs no listen.
            if status != "failed":
                listen = {"type": "response.listen", "response": {"metadata": {"model_listen": True}}}
                await socket.send(json.dumps(listen))
            tail_done.set()

        try:
            async for raw in socket:
                event = json.loads(raw)
                if event["type"] == "session.update":
                    await socket.send(json.dumps({"type": "session.created"}))
                elif event["type"] == "input_audio_buffer.append" and not responded:
                    # The streamed clip's reply fires once; the drain padding
                    # appended after the commit is silence and gets no reply.
                    responded = True
                    for response in [
                        {"type": "response.created", "response": {"id": "r1"}},
                        {"type": "response.output_text.delta", "response_id": "r1", "delta": "Earlier."},
                        {"type": "response.done", "response": {"id": "r1", "status": "completed"}},
                        *([] if status == "close_tail" else [{"type": "response.created", "response": {"id": "r2"}}]),
                    ]:
                        await socket.send(json.dumps(response))
                elif event["type"] == "input_audio_buffer.commit" and status == "close_tail":
                    # The clip's reply is already done. The residual unit listens,
                    # and the extra response is created only while the session closes.
                    await socket.send(json.dumps({"type": "input_audio_buffer.committed"}))
                    listen = {"type": "response.listen", "response": {"metadata": {"model_listen": True}}}
                    await socket.send(json.dumps(listen))
                elif event["type"] == "input_audio_buffer.commit" and status != "timeout":
                    await socket.send(json.dumps({"type": "input_audio_buffer.committed"}))
                    pending = asyncio.create_task(finish_tail())
                elif event["type"] == "session.close":
                    closed_before_tail = not tail_done.is_set()
                    if status == "close_tail":
                        await socket.send(json.dumps({"type": "response.created", "response": {"id": "r2"}}))
                    await socket.send(json.dumps({"type": "session.closed"}))
                    return
        finally:
            if pending is not None:
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)

    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        request = _request(sample)
        request.api_url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1/realtime"
        output = await patch.async_request_openai_realtime_duplex(request, session=None)
    success = status in {"completed", "cancelled", "close_tail"}
    assert output.success is success
    assert closed_before_tail is (status in {"timeout", "close_tail"})
    if status == "timeout":
        assert "Timed out" in output.error
    if status == "failed":
        assert output.duplex_eval_result.metadata["response_done"] is True
        assert "runtime_data_plane_stream_failed" in output.error
    if status == "close_tail":
        assert output.duplex_eval_result.metadata["unfinished_response_ids"] == ["r2"]
    summary = adapter.finalize_duplex_eval([sample], [output])
    assert summary["published"] == int(success)
    assert summary["published_with_unfinished_responses"] == int(status == "close_tail")
    if success:
        response = json.loads(output.duplex_eval_result.output.read_text())
        sentences = response["sentences"]
        assert sentences[0]["sentence"] == "Earlier."
        if status != "close_tail":
            assert sentences[1]["sentence"] == "Tail."
        assert "".join(chunk["text"] for chunk in response["chunks"]) == "".join(
            sentence["sentence"] for sentence in sentences
        )


@pytest.mark.asyncio
async def test_padding_listens_do_not_reset_the_drain_quiet_window(tmp_path, prepared, monkeypatch):
    """The real server answers every padded silence unit with a listen.

    A per-unit `response.listen` used to reset the drain's quiet window on
    each padded step and left every drain to end at its timeout (measured
    against the MiniCPM-o server: 19/19 drains timed out with padding
    enabled, and one drain logged 151 listens). The drain settle test must
    ignore the padding-acknowledging listens and settle on the reply's own
    tail. The fake paces its listens faster than the settle window so each
    one lands before the threshold would, mirroring the 1s padding period
    against the 2s settle.
    """
    sample = _samples(tmp_path)[0]
    monkeypatch.setattr(runner, "_COMPLETION_SETTLE_S", 0.15)
    original_wait = duplex_client.wait_for_condition

    async def bounded_wait(predicate, **kwargs):
        await original_wait(predicate, timeout_s=0.5, label=kwargs["label"])

    monkeypatch.setattr(duplex_client, "wait_for_condition", bounded_wait)

    sent_listens: list[dict] = []

    async def listen_every(socket, interval):
        while True:
            await asyncio.sleep(interval)
            listen = {"type": "response.listen", "response": {"metadata": {"model_listen": True}}}
            sent_listens.append(listen)
            await socket.send(json.dumps(listen))

    async def handler(socket):
        listens = None
        try:
            async for raw in socket:
                event = json.loads(raw)
                if event["type"] == "session.update":
                    await socket.send(json.dumps({"type": "session.created"}))
                elif event["type"] == "input_audio_buffer.commit":
                    await socket.send(json.dumps({"type": "input_audio_buffer.committed"}))
                    for response in [
                        {"type": "response.created", "response": {"id": "r1"}},
                        {"type": "response.output_text.delta", "response_id": "r1", "delta": "Earlier."},
                        {"type": "response.done", "response": {"id": "r1", "status": "completed"}},
                    ]:
                        await socket.send(json.dumps(response))
                    # The real server listens on every padded silence unit;
                    # pace them faster than the settle window.
                    listens = asyncio.create_task(listen_every(socket, 0.1))
                elif event["type"] == "session.close":
                    await socket.send(json.dumps({"type": "session.closed"}))
                    return
        finally:
            if listens is not None:
                listens.cancel()

    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        request = _request(sample)
        request.api_url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1/realtime"
        output = await patch.async_request_openai_realtime_duplex(request, session=None)
    assert output.success is True
    assert output.duplex_eval_result.metadata["drain_timeout"] is None
    # The exclusion is only exercised if padding listens actually landed after
    # the commit; a fake whose listen task never ran would pass vacuously.
    assert sent_listens
    summary = adapter.finalize_duplex_eval([sample], [output])
    assert summary["published"] == 1
    response = json.loads(output.duplex_eval_result.output.read_text())
    assert response["sentences"][0]["sentence"] == "Earlier."


@pytest.mark.asyncio
async def test_drain_timeout_reports_the_error_used_by_the_deadline_decision(tmp_path, prepared, monkeypatch, caplog):
    sample = _samples(tmp_path)[0]
    code = "runtime_data_plane_unterminated_unit"
    retry = False
    monkeypatch.setattr(runner, "_COMPLETION_SETTLE_S", 60.0)
    monkeypatch.setattr(runner, "_drain_timeout_s", lambda duration: 1.0)

    async def handler(socket):
        async for raw in socket:
            kind = json.loads(raw)["type"]
            if kind == "session.update":
                await socket.send(json.dumps({"type": "session.created"}))
            elif kind == "input_audio_buffer.commit":
                await socket.send(
                    json.dumps(
                        {
                            "type": "input_audio_buffer.committed",
                            "item_id": "clip",
                            "event": {"epoch": 0, "processing_required": True},
                        }
                    )
                )
                if retry:
                    await socket.send(
                        json.dumps(
                            {
                                "type": "duplex.input.processed",
                                "event": {"item_id": "clip", "epoch": 0, "model_listen": True},
                            }
                        )
                    )
                    continue
                await socket.send(json.dumps({"type": "error", "error": {"code": code}}))
                await socket.send(json.dumps({"type": "error", "error": {"code": "playback_ack_too_late"}}))
                for _ in range(151):
                    await socket.send(
                        json.dumps({"type": "response.listen", "response": {"metadata": {"buffering": True}}})
                    )
            elif kind == "session.close":
                if not retry:
                    await socket.send(json.dumps({"type": "error", "error": {"code": "close_error"}}))
                await socket.send(json.dumps({"type": "session.closed"}))
                return

    async with websockets.serve(handler, "127.0.0.1", 0) as server:

        async def generate():
            return await runner.generate_sample(
                sample.sample,
                url=f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1/realtime",
                model="mock",
                ref_audio=None,
                output_root=tmp_path,
                prepared=prepared,
                turn_detection="none",
                overwrite=retry,
            )

        result = await generate()
        meta_path = result.output.with_suffix(".meta.json")
        failed_meta = json.loads(meta_path.read_text())
        retry = True
        monkeypatch.setattr(runner, "_COMPLETION_SETTLE_S", 0)
        assert not (await generate()).error
        assert "diagnostics" not in json.loads(meta_path.read_text())
    state = result.diagnostics["drain_timeout_state"]
    assert state["quiet_window_satisfied"] is False
    assert state["normal_terminal_decision"] is False
    assert state["settled_silence_terminal_decision"] is True
    logged = next(message for message in caplog.messages if message.startswith("duplex drain timeout state: "))
    logged_state = json.loads(logged.split(": ", 1)[1])
    assert logged_state["quiet_window_satisfied"] is False
    assert logged_state["normal_terminal_decision"] is False
    assert logged_state["settled_silence_terminal_decision"] is True
    assert logged_state["sample_id"] == sample.sample.id
    assert logged_state["split"] == sample.sample.split
    assert logged_state["last_error_code"] == "playback_ack_too_late"
    assert logged_state["last_unanswered_model_error_code"] == code
    assert logged_state["unfinished_response_ids"] == []
    assert logged_state["recent_event_types"][-1] == "response.listen"
    assert failed_meta["diagnostics"]["drain_timeout_state"] == state
    assert state["completion_event_type_counts"]["response.listen"] == 151
    assert sum(row["type"] == "response.listen" for row in state["completion_state_events"]) == 151
    assert {"type": "error", "error_code": code} in state["completion_state_events"]
    assert state["completion_state_events_after_timeout"] == [{"type": "error", "error_code": "close_error"}]


@pytest.mark.asyncio
async def test_vad_timeout_uses_the_last_turn_activity(tmp_path, prepared, monkeypatch, caplog):
    sample = _samples(tmp_path)[0]
    monkeypatch.setattr(runner, "SERVER_VAD_TAIL_S", 0.0)
    monkeypatch.setattr(runner, "_SERVER_TURN_SETTLE_S", 0.3)
    monkeypatch.setattr(runner, "_drain_timeout_s", lambda duration: 0.6)

    async def handler(socket):
        async def stream_reply():
            while True:
                await socket.send(json.dumps({"type": "response.output_text.delta", "response_id": "r", "delta": "."}))
                await asyncio.sleep(0.02)

        reply = None
        try:
            async for raw in socket:
                kind = json.loads(raw)["type"]
                if kind == "session.update":
                    await socket.send(json.dumps({"type": "session.created"}))
                elif kind == "input_audio_buffer.append" and reply is None:
                    await socket.send(json.dumps({"type": "input_audio_buffer.speech_started", "item_id": "clip"}))
                    await socket.send(json.dumps({"type": "input_audio_buffer.speech_stopped", "item_id": "clip"}))
                    await socket.send(json.dumps({"type": "response.created", "response": {"id": "r"}}))
                    reply = asyncio.create_task(stream_reply())
                elif kind == "session.close":
                    await socket.send(json.dumps({"type": "response.done", "response": {"id": "r"}}))
                    await socket.send(json.dumps({"type": "session.closed"}))
                    return
        finally:
            if reply is not None:
                reply.cancel()
                await asyncio.gather(reply, return_exceptions=True)

    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        result = await runner.generate_sample(
            sample.sample,
            url=f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1/realtime",
            model="mock",
            ref_audio=None,
            prepared=prepared,
            output_root=tmp_path,
            turn_detection="server_vad",
            defer_artifacts=True,
        )
    state = result.diagnostics["drain_timeout_state"]
    assert state["quiet_for_s"] < state["settle_required_s"] == 0.3
    assert state["quiet_window_satisfied"] is False
    assert state["normal_terminal_decision"] is False
    assert state["settled_silence_terminal_decision"] is None
    assert state["unfinished_response_ids"] == ["r"]
    logged = next(message for message in caplog.messages if message.startswith("duplex drain timeout state: "))
    logged_state = json.loads(logged.split(": ", 1)[1])
    assert logged_state["unfinished_response_ids"] == ["r"]
    assert logged_state["quiet_window_satisfied"] is False
    assert logged_state["settled_silence_terminal_decision"] is None
    assert state["completion_event_type_counts"]["input_audio_buffer.speech_stopped"] == 1
    assert state["completion_state_events"][:2] == [
        {"type": "input_audio_buffer.speech_started", "item_id": "clip"},
        {"type": "input_audio_buffer.speech_stopped", "item_id": "clip"},
    ]
    assert state["completion_state_events_after_timeout"] == [{"type": "response.done", "response_id": "r"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("turn_detection", ["none", "server_vad"])
@pytest.mark.parametrize(
    ("queued_reply", "after_drain_check"),
    [("none", False), ("completed", False), ("stalled", False), ("completed", True), ("stalled", True)],
)
async def test_model_failure_drains_queued_responses(
    tmp_path, prepared, monkeypatch, turn_detection, queued_reply, after_drain_check
):
    sample = _samples(tmp_path)[0]
    error = {"code": "runtime_data_plane_unterminated_unit", "message": "Stage0 stopped without a unit terminator"}
    monkeypatch.setattr(runner, "_drain_timeout_s", lambda duration: 0.3 if queued_reply == "stalled" else 5.0)
    monkeypatch.setattr(runner, "SERVER_VAD_TAIL_S", 0.0)
    trigger = "input_audio_buffer.commit" if turn_detection == "none" else "input_audio_buffer.append"
    failed = False
    checked_after_error = asyncio.Event()
    queued_response = json.dumps({"type": "response.created", "response": {"id": "queued"}})
    activity_name = "_completion_activity" if turn_detection == "none" else "turn_activity_count"
    count_activity = getattr(runner, activity_name)

    def observe_drain_check(events, *args, **kwargs):
        if any(event.get("error") == error for event in events):
            checked_after_error.set()
        return count_activity(events, *args, **kwargs)

    monkeypatch.setattr(runner, activity_name, observe_drain_check)

    async def open_after_drain_check(socket):
        await checked_after_error.wait()
        await socket.send(queued_response)

    async def handler(socket):
        nonlocal failed
        queued_acks = 0
        queued_task = None
        async for raw in socket:
            event = json.loads(raw)
            if event["type"] == "session.update":
                session = {"capabilities": {"supports_playback_ack": True}}
                await socket.send(json.dumps({"type": "session.created", "session": session}))
            elif event["type"] == trigger and not failed:
                failed = True
                if turn_detection == "none":
                    await socket.send(
                        json.dumps(
                            {
                                "type": "input_audio_buffer.committed",
                                "item_id": "clip",
                                "event": {"processing_required": True, "epoch": 0},
                            }
                        )
                    )
                await socket.send(json.dumps({"type": "response.created", "response": {"id": "prior"}}))
                await socket.send(json.dumps({"type": "response.done", "response": {"id": "prior"}}))
                await socket.send(json.dumps({"type": "error", "error": error}))
                if after_drain_check:
                    queued_task = asyncio.create_task(open_after_drain_check(socket))
                elif queued_reply != "none":
                    await socket.send(queued_response)
            elif event["type"] == "playback.ack" and event.get("response_id") == "queued":
                queued_acks += 1
                if queued_reply == "completed" and queued_acks == 2:
                    await socket.send(
                        json.dumps({"type": "response.output_text.delta", "response_id": "queued", "delta": "Tail."})
                    )
                    await socket.send(
                        json.dumps({"type": "response.done", "response": {"id": "queued", "status": "completed"}})
                    )
            elif event["type"] == "session.close":
                if queued_task is not None:
                    queued_task.cancel()
                    await asyncio.gather(queued_task, return_exceptions=True)
                await socket.send(json.dumps({"type": "session.closed"}))
                return

    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        result = await runner.generate_sample(
            sample.sample,
            url=f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1/realtime",
            model="mock",
            ref_audio=None,
            output_root=tmp_path,
            prepared=prepared,
            turn_detection=turn_detection,
            defer_artifacts=True,
        )
    assert failed
    assert error["code"] in result.error
    assert result.metadata["server_errors"]
    assert (result.metadata["drain_timeout"] is not None) is (queued_reply == "stalled")
    assert result.metadata["unfinished_response_ids"] == (["queued"] if queued_reply == "stalled" else [])
    assert result.metadata["response_done"] is (queued_reply == "completed")
    if queued_reply == "completed":
        assert [row["sentence"] for row in result.timed_sentences] == ["Tail."]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "delayed",
    [
        "processing_ack",
        "speaking_reply",
        "vad_speech_stop",
        "error_before_ack",
        "error_after_ack",
        "failed_response_before_ack",
    ],
)
async def test_prior_model_error_cannot_finish_new_input(tmp_path, prepared, monkeypatch, delayed):
    sample = _samples(tmp_path)[0]
    error = {"code": "runtime_data_plane_unterminated_unit", "message": "Earlier unit failed"}
    server_vad = delayed == "vad_speech_stop"
    monkeypatch.setattr(runner, "_COMPLETION_SETTLE_S", 0.05)
    monkeypatch.setattr(runner, "_SERVER_TURN_SETTLE_S", 0.05)
    monkeypatch.setattr(runner, "_drain_timeout_s", lambda duration: 0.4 if server_vad else 3.0)
    monkeypatch.setattr(runner, "SERVER_VAD_TAIL_S", 0.0)

    async def handler(socket):
        async def emit(kind, **fields):
            await socket.send(json.dumps({"type": kind, **fields}))

        async def finish_clip():
            if delayed == "failed_response_before_ack":
                await emit("response.created", response={"id": "old-failure"})
                await emit("error", error=error)
                await emit("response.done", response={"id": "old-failure", "status": "failed"})
            elif delayed == "error_before_ack":
                await emit("error", error=error)
            if delayed in ("processing_ack", "error_before_ack", "failed_response_before_ack"):
                await asyncio.sleep(0.4)
            await emit(
                "duplex.input.processed",
                event={"item_id": "clip", "epoch": 0, "model_turn_id": 2, "model_listen": False},
            )
            if delayed == "error_after_ack":
                await emit("error", error=error)
            if delayed in ("speaking_reply", "error_after_ack"):
                await asyncio.sleep(0.4)
            await emit(
                "response.created",
                response={"id": "clip-reply", "metadata": {"duplex_event": {"epoch": 0, "model_turn_id": 2}}},
            )
            await emit("response.output_text.delta", response_id="clip-reply", delta="Final reply.")
            await emit("response.done", response={"id": "clip-reply", "status": "completed"})

        final_reply = None
        try:
            async for raw in socket:
                kind = json.loads(raw)["type"]
                if kind == "session.update":
                    if delayed in ("processing_ack", "speaking_reply", "vad_speech_stop"):
                        await emit("error", error=error)
                    await emit("response.created", response={"id": "earlier"})
                    await emit("response.done", response={"id": "earlier", "status": "completed"})
                    await emit("session.created")
                elif kind == "input_audio_buffer.append" and server_vad:
                    await emit("input_audio_buffer.speech_started", item_id="later-speech")
                elif kind == "input_audio_buffer.commit":
                    await emit(
                        "input_audio_buffer.committed", item_id="clip", event={"epoch": 0, "processing_required": True}
                    )
                    final_reply = asyncio.create_task(finish_clip())
                elif kind == "session.close":
                    await emit("session.closed")
                    return
        finally:
            if final_reply is not None:
                final_reply.cancel()
                await asyncio.gather(final_reply, return_exceptions=True)

    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        result = await runner.generate_sample(
            sample.sample,
            url=f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1/realtime",
            model="mock",
            ref_audio=None,
            output_root=tmp_path,
            prepared=prepared,
            turn_detection="server_vad" if server_vad else "none",
            defer_artifacts=True,
        )
    assert error["code"] in result.error
    if server_vad:
        assert result.metadata["drain_timeout"]
        assert not result.metadata["response_done"]
        state = result.diagnostics["drain_timeout_state"]
        assert state["unfinished_response_ids"] == []
        assert state["normal_terminal_decision"] is False
        assert state["completion_state_events"][-1] == {
            "type": "input_audio_buffer.speech_started",
            "item_id": "later-speech",
        }
    else:
        assert result.metadata["drain_timeout"] is None
        assert result.metadata["response_done"]
        assert [row["sentence"] for row in result.timed_sentences] == ["Final reply."]


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["reply", "listen", "stalled", "absent"])
async def test_deferred_commit_drains_past_an_unattributed_error(tmp_path, prepared, monkeypatch, outcome):
    sample = _samples(tmp_path)[0]
    monkeypatch.setattr(runner, "_COMPLETION_SETTLE_S", 0.05)
    monkeypatch.setattr(runner, "_drain_timeout_s", lambda duration: 1.0)
    error = {"code": "runtime_data_plane_unterminated_unit", "message": "Earlier queued unit failed"}
    tail_reached = False

    async def handler(socket):
        nonlocal tail_reached

        async def emit(kind, **fields):
            await socket.send(json.dumps({"type": kind, **fields}))

        tail_due_at = math.inf
        async for raw in socket:
            kind = json.loads(raw)["type"]
            if kind == "session.update":
                await emit("response.created", response={"id": "earlier"})
                await emit("session.created", session={"capabilities": {"chunk_period_ms": 40}})
            elif kind == "input_audio_buffer.commit":
                await emit(
                    "input_audio_buffer.committed",
                    item_id="clip",
                    event={"epoch": 0, "overlap_deferred": True, "response_create_deferred": True},
                )
                await emit("response.done", response={"id": "earlier", "status": "completed"})
                await emit("error", error=error)
                tail_due_at = time.monotonic() + 0.25
            elif kind == "input_audio_buffer.append" and not tail_reached and time.monotonic() >= tail_due_at:
                # Only a client still draining beyond the ordinary quiet window sends this padding.
                tail_reached = True
                if outcome in ("reply", "stalled"):
                    await emit("response.created", response={"id": "clip-reply"})
                    if outcome == "reply":
                        await emit("response.output_text.delta", response_id="clip-reply", delta="Final reply.")
                        await emit("response.done", response={"id": "clip-reply", "status": "completed"})
                elif outcome == "listen":
                    await emit("response.listen", response={"metadata": {"model_listen": True}})
            elif kind == "session.close":
                await emit("session.closed")
                return

    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        result = await runner.generate_sample(
            sample.sample,
            url=f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1/realtime",
            model="mock",
            ref_audio=None,
            output_root=tmp_path,
            prepared=prepared,
            turn_detection="none",
            defer_artifacts=True,
        )

    assert tail_reached
    assert error["code"] in result.error
    assert result.metadata["response_done"] is (outcome in ("reply", "listen"))
    assert (result.metadata["drain_timeout"] is not None) is (outcome == "stalled")
    assert result.metadata["unfinished_response_ids"] == (["clip-reply"] if outcome == "stalled" else [])
    assert [row["sentence"] for row in result.timed_sentences] == (["Final reply."] if outcome == "reply" else [])


@pytest.mark.asyncio
async def test_drain_settles_when_the_committed_clip_gets_only_a_listen(tmp_path, prepared, monkeypatch):
    """A model that answers the committed clip by listening still settles.

    The only post-commit event is the server's model-listen acknowledgement, so
    the quiet window never sees activity; the residual decision must come from
    that listen and settle the drain instead of holding it to ``drain_timeout``.
    """
    sample = _samples(tmp_path)[0]
    monkeypatch.setattr(runner, "_COMPLETION_SETTLE_S", 0.15)
    original_wait = duplex_client.wait_for_condition

    async def bounded_wait(predicate, **kwargs):
        await original_wait(predicate, timeout_s=0.8, label=kwargs["label"])

    monkeypatch.setattr(duplex_client, "wait_for_condition", bounded_wait)

    async def handler(socket):
        async for raw in socket:
            event = json.loads(raw)
            if event["type"] == "session.update":
                await socket.send(json.dumps({"type": "session.created"}))
            elif event["type"] == "input_audio_buffer.commit":
                await socket.send(json.dumps({"type": "input_audio_buffer.committed"}))
                await socket.send(json.dumps({"type": "error", "error": {"code": "playback_ack_too_late"}}))
                # No response is created for the clip: the model listens.
                listen = {"type": "response.listen", "response": {"metadata": {"model_listen": True}}}
                await socket.send(json.dumps(listen))
            elif event["type"] == "session.close":
                await socket.send(json.dumps({"type": "session.closed"}))
                return

    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        request = _request(sample)
        request.api_url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1/realtime"
        output = await patch.async_request_openai_realtime_duplex(request, session=None)
    assert output.success is True
    assert output.duplex_eval_result.metadata["drain_timeout"] is None


@pytest.mark.asyncio
async def test_a_padding_coding_error_surfaces_through_the_sample(tmp_path, prepared, monkeypatch):
    """An unexpected padding failure must not masquerade as a drain timeout.

    ``_pad_silence_until_stopped`` only stops quietly for a dead transport; a
    coding error in the padding path (here an ``AttributeError`` from
    ``append_silence``) has to leave the sample visibly failed through
    ``generate_sample`` instead of being swallowed while the drain settles on
    the reply that the fake already finished.
    """

    async def broken_append_silence(self, duration_ms):
        raise AttributeError("append_silence is broken")

    monkeypatch.setattr(realtime_client.RealtimeDuplexClient, "append_silence", broken_append_silence)

    async def handler(socket):
        async for raw in socket:
            event = json.loads(raw)
            if event["type"] == "session.update":
                await socket.send(json.dumps({"type": "session.created"}))
            elif event["type"] == "input_audio_buffer.commit":
                await socket.send(json.dumps({"type": "input_audio_buffer.committed"}))
                for response in [
                    {"type": "response.created", "response": {"id": "r1"}},
                    {"type": "response.done", "response": {"id": "r1", "status": "completed"}},
                ]:
                    await socket.send(json.dumps(response))
            elif event["type"] == "session.close":
                await socket.send(json.dumps({"type": "session.closed"}))
                return

    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        sample = _samples(tmp_path)[0]
        request = _request(sample)
        request.api_url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1/realtime"
        output = await patch.async_request_openai_realtime_duplex(request, session=None)
    assert output.success is False
    assert "AttributeError" in output.error


@pytest.mark.asyncio
async def test_lazy_preparation_keeps_loop_responsive_and_excludes_decode_latency(tmp_path, prepared, monkeypatch):
    sample = _samples(tmp_path)[0]
    entered = asyncio.Event()
    loop_progress = threading.Event()
    loop = asyncio.get_running_loop()
    clock = 0.0

    def prepare(*args, **kwargs):
        nonlocal clock
        loop.call_soon_threadsafe(entered.set)
        assert loop_progress.wait(5), "media preparation blocked the event loop"
        clock += 100.0
        return prepared

    async def generate(*args, **kwargs):
        nonlocal clock
        assert kwargs["request_deadline"] == 100.0 + patch._omni_request_timeout_s()
        clock += 2.0
        return _result(sample)

    class Clock:
        @staticmethod
        def perf_counter():
            return clock

        monotonic = perf_counter

    monkeypatch.setattr(adapter, "prepare_sample", prepare)
    monkeypatch.setattr(runner, "generate_sample", generate)
    monkeypatch.setattr(patch, "time", Clock)
    task = asyncio.create_task(patch.async_request_openai_realtime_duplex(_request(sample), session=None))
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
    finally:
        loop_progress.set()
    output = await task
    assert output.success and output.start_time == 100.0 and output.latency == 2.0


@pytest.mark.asyncio
@pytest.mark.parametrize("concurrency", [1, 2])
async def test_benchmark_bounds_decoded_media_and_shares_reference(tmp_path, prepared, monkeypatch, concurrency):
    refs = []
    references = []
    reference_reads = 0
    original_read = Path.read_bytes

    def read_bytes(path):
        nonlocal reference_reads
        if path.name == "reference.wav":
            reference_reads += 1
        return original_read(path)

    def prepare(*args, **kwargs):
        value = replace(prepared)
        refs.append(weakref.ref(value))
        references.append(kwargs["ref_audio"])
        assert sum(ref() is not None for ref in refs) <= concurrency
        return value

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    monkeypatch.setattr(adapter, "prepare_sample", prepare)
    args = _args(tmp_path, "--num-prompts", "0")
    manifest = Path(args.dataset_path)
    row = json.loads(manifest.read_text())[0]
    manifest.write_text(json.dumps([{**row, "id": str(i)} for i in range(6)]))
    preprocess_serve_args(args)
    samples = patch.get_samples(args, None)
    assert not refs and reference_reads == 1

    async def generate(sample, **kwargs):
        await asyncio.sleep(0.01)
        if sample.id == "2":
            raise RuntimeError("synthetic session failure")
        return _result(next(request for request in samples if request.sample.id == sample.id))

    monkeypatch.setattr(runner, "generate_sample", generate)
    result = await patch.benchmark(
        task_type=patch.TaskType.GENERATION,
        endpoint_type="openai-realtime-duplex",
        api_url="http://localhost:8000/v1/realtime",
        base_url="http://localhost:8000",
        model_id="mock",
        model_name="mock",
        tokenizer=None,
        input_requests=samples,
        logprobs=None,
        request_rate=float("inf"),
        burstiness=1.0,
        disable_tqdm=True,
        num_warmups=0,
        profile=False,
        selected_percentile_metrics=["ttft"],
        selected_percentiles=[50, 99],
        ignore_eos=False,
        goodput_config_dict={},
        max_concurrency=concurrency,
        lora_modules=None,
        extra_headers=None,
        extra_body=None,
        ready_check_timeout_sec=0,
    )
    assert result["completed"] == 5 and result["omni_duplex_eval"]["published"] == 5
    assert len(refs) == 6 and all(ref() is None for ref in refs)
    assert reference_reads == 1 and all(reference is samples[0].ref_audio for reference in references)


@pytest.mark.asyncio
async def test_cancel_during_dispatch_joins_requests_and_probe_before_profile_stop(tmp_path, monkeypatch):
    samples = _samples(tmp_path)
    tasks = {}
    both_running = asyncio.Event()
    stopped_with = []

    async def dispatch(*args):
        yield samples[0], float("inf")
        await asyncio.Event().wait()

    async def request(request_func_input, session, pbar=None):
        kind = "probe" if request_func_input.prompt == "Hi" else "measured"
        task = asyncio.current_task()
        assert task is not None
        tasks[kind] = task
        if len(tasks) == 2:
            both_running.set()
        await asyncio.Event().wait()

    async def profile(url, session, extra_headers):
        if url.endswith("/stop_profile"):
            stopped_with.append({kind: task.done() for kind, task in tasks.items()})

    monkeypatch.setattr(patch, "get_request", dispatch)
    monkeypatch.setitem(patch.ASYNC_REQUEST_FUNCS, "openai-realtime-duplex", request)
    monkeypatch.setattr(patch, "_request_profile", profile)
    benchmark = asyncio.create_task(
        patch.benchmark(
            task_type=patch.TaskType.GENERATION,
            endpoint_type="openai-realtime-duplex",
            api_url="http://localhost/v1/realtime",
            base_url="http://localhost",
            model_id="mock",
            model_name="mock",
            tokenizer=None,
            input_requests=samples,
            logprobs=None,
            request_rate=1.0,
            burstiness=1.0,
            disable_tqdm=True,
            num_warmups=0,
            profile=True,
            selected_percentile_metrics=["ttft"],
            selected_percentiles=[50],
            ignore_eos=False,
            goodput_config_dict={},
            max_concurrency=1,
            lora_modules=None,
            extra_headers=None,
            extra_body=None,
            ready_check_timeout_sec=0,
            probe_request_rate=1.0,
        )
    )
    try:
        await asyncio.wait_for(both_running.wait(), 5)
        benchmark.cancel()
        with pytest.raises(asyncio.CancelledError):
            await benchmark
        assert stopped_with == [{"probe": True, "measured": True}]
    finally:
        for task in [benchmark, *tasks.values()]:
            task.cancel()
        await asyncio.gather(benchmark, *tasks.values(), return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("stop_success", [True, False])
async def test_cancelled_replay_stops_server_profiler(monkeypatch, stop_success):
    errors = []
    monkeypatch.setattr(patch.logger, "error", lambda fmt, msg: errors.append(fmt % msg))
    calls = []
    replaying = asyncio.Event()

    async def request(url, session, extra_headers):
        calls.append(url)
        return None if len(calls) == 1 or stop_success else "stop failed"

    async def replay():
        async with patch._profile_replay(True, "http://localhost", None, {}):
            replaying.set()
            await asyncio.Event().wait()

    monkeypatch.setattr(patch, "_request_profile", request)
    task = asyncio.create_task(replay())
    await replaying.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    if not stop_success:
        assert len(errors) == 1 and "Failed to stop profiler: stop failed" in errors[0]
    assert calls == ["http://localhost/start_profile", "http://localhost/stop_profile"]


@pytest.mark.asyncio
@pytest.mark.parametrize("ack", ["accepted", "rejected", "disconnected", "timeout", "gateway_timeout"])
async def test_cancelled_before_profile_start_acknowledgement(monkeypatch, ack):
    received, acknowledge = asyncio.Event(), asyncio.Event()
    calls = []

    async def profile(request):
        assert request.headers["X-Replay"] == "test"
        endpoint = request.match_info["endpoint"]
        calls.append(endpoint)
        if endpoint == "start_profile":
            received.set()
            await acknowledge.wait()
            if ack == "disconnected":
                request.transport.close()
            return web.Response(status={"rejected": 409, "gateway_timeout": 504}.get(ack, 200))
        return web.Response()

    async def replay(url, session):
        async with patch._profile_replay(True, url, session, {"X-Replay": "test"}):
            pytest.fail("cancelled replay started")

    monkeypatch.setattr(patch, "_PROFILE_CLEANUP_TIMEOUT_S", 0.1)
    app = web.Application()
    app.router.add_post("/{endpoint}", profile)
    async with AiohttpTestServer(app) as server, aiohttp.ClientSession() as session:
        task = asyncio.create_task(replay(str(server.make_url("/")).rstrip("/"), session))
        await received.wait()
        task.cancel()
        if ack != "timeout":
            acknowledge.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        acknowledge.set()
    assert calls == (["start_profile"] if ack == "rejected" else ["start_profile", "stop_profile"])


@pytest.mark.asyncio
async def test_cancellation_during_profile_export_waits_for_stop(monkeypatch):
    stopping, exported = asyncio.Event(), asyncio.Event()
    calls = []

    async def request(url, session, extra_headers):
        calls.append(url)
        if url.endswith("/stop_profile"):
            stopping.set()
            await exported.wait()
            calls.append("exported")

    async def replay():
        async with patch._profile_replay(True, "http://localhost", None, {}):
            pass

    monkeypatch.setattr(patch, "_request_profile", request)
    task = asyncio.create_task(replay())
    await stopping.wait()
    task.cancel()
    exported.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert calls == ["http://localhost/start_profile", "http://localhost/stop_profile", "exported"]


@pytest.mark.asyncio
async def test_rejected_profile_start_fails_before_replay(monkeypatch):
    calls = []

    async def request(url, session, extra_headers):
        endpoint = url.rsplit("/", 1)[1]
        calls.append(endpoint)
        return "Not Found"

    monkeypatch.setattr(patch, "_request_profile", request)
    with pytest.raises(RuntimeError, match="Not Found"):
        async with patch._profile_replay(True, "http://localhost", None, {}):
            pytest.fail("replay started after profiling was rejected")
    assert calls == ["start_profile"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stop_status", [200, 404, 500, 503])
async def test_profile_stop_preserves_completed_benchmark(tmp_path, monkeypatch, stop_status):
    from vllm_omni.benchmarks.serve import main_async
    from vllm_omni.entrypoints.openai.api_server import profiler_router

    events = []
    profiling_api = FastAPI()
    profiling_api.include_router(profiler_router)
    profiling_api.state.engine_client = SimpleNamespace(
        stage_configs=[{"stage_id": 0, "profiler_config": {"profiler": "torch"}}],
        start_profile=AsyncMock(return_value=[[None]]),
        stop_profile=AsyncMock(return_value=[{"supported": False, "error": "injected replica failure"}]),
    )

    async def profile(request):
        events.append(request.path)
        if stop_status == 500:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=profiling_api), base_url="http://profiling-server"
            ) as client:
                response = await client.post(request.path)
            return web.Response(status=response.status_code)
        return web.Response(status=stop_status if request.path == "/stop_profile" else 200)

    async def measured(request_func_input, session, pbar=None):
        sample = request_func_input.duplex_eval_sample
        events.append(sample.sample.id)
        output = patch.MixRequestFuncOutput(success=True, latency=0.1)
        output.duplex_eval_result = _result(sample)
        return output

    monkeypatch.setattr(patch.serve, "get_tokenizer", lambda *args, **kwargs: None)
    monkeypatch.setitem(patch.ASYNC_REQUEST_FUNCS, "openai-realtime-duplex", measured)
    app = web.Application()
    app.router.add_post("/{action}", profile)
    async with AiohttpTestServer(app) as server:
        args = _args(
            tmp_path,
            "--profile",
            "--base-url",
            str(server.make_url("/")).rstrip("/"),
            "--ready-check-timeout-sec",
            "0",
            "--save-result",
            "--result-dir",
            str(tmp_path),
            "--result-filename",
            "benchmark.json",
        )
        preprocess_serve_args(args)
        if stop_status != 200:
            with pytest.raises(RuntimeError, match=f"Failed to stop profiler.*{stop_status}"):
                await main_async(args)
        else:
            await main_async(args)

    assert events == ["/start_profile", "0", "1", "/stop_profile"]
    saved = json.loads((tmp_path / "benchmark.json").read_text())
    assert saved["completed"] == 2
    assert_duplex_artifact_publication(saved, {"dataset_name": "omni-duplex-eval"}, 2)
    root = Path(saved["omni_duplex_eval"]["response_root"])
    assert (root / "duplex_metrics.json").is_file()
    for sample_id in ("0", "1"):
        assert json.loads((root / "PR_correction" / f"{sample_id}.json").read_text())["sentences"]
        assert (root / "PR_correction" / f"{sample_id}.meta.json").is_file()
    if stop_status != 200:
        assert str(stop_status) in saved["profile_stop_error"]


def test_artifact_io_failure_preserves_service_results(tmp_path, prepared, monkeypatch):
    samples = _samples(tmp_path)
    outputs = [patch.MixRequestFuncOutput(success=True) for _ in samples]
    for sample, output in zip(samples, outputs, strict=True):
        output.duplex_eval_result = _result(sample)

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(adapter, "write_sample_result", fail)
    monkeypatch.setattr(Path, "write_text", fail)
    summary = adapter.finalize_duplex_eval(samples, outputs)
    assert summary["published"] == 0 and len(summary["artifact_errors"]) == 3
    assert all(output.success for output in outputs)

    with pytest.raises(AssertionError, match="Omni-DuplexEval artifacts are incomplete"):
        assert_duplex_artifact_publication(
            {"omni_duplex_eval": summary}, {"dataset_name": "omni-duplex-eval"}, len(outputs)
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "judge_status,pool_size,count", [(None, None, 2), (200, None, 2), (503, None, 2), (None, 2, 4)]
)
@pytest.mark.parametrize("turn_detection", ["none", "server_vad"])
async def test_benchmark_socket_lifecycle_excludes_warmups(
    tmp_path, prepared, monkeypatch, capsys, judge_status, pool_size, count, turn_detection
):
    args = _args(
        tmp_path,
        "--duplex-eval-turn-detection",
        turn_detection,
        "--duplex-eval-instructions",
        "Reply briefly.",
        "--num-prompts",
        str(count),
        *(["--duplex-sample-pool-size", str(pool_size)] if pool_size else []),
        ref_audio=turn_detection == "none",
    )
    preprocess_serve_args(args)
    samples = patch.get_samples(args, None)
    if turn_detection == "server_vad":
        assert all(sample.ref_audio is None for sample in samples)
        monkeypatch.setattr(adapter, "prepare_sample", lambda *args, **kwargs: replace(prepared, ref_audio=None))
        monkeypatch.setattr(runner, "SERVER_VAD_TAIL_S", 0.02)
        monkeypatch.setattr(runner, "_SERVER_TURN_SETTLE_S", 0.05)
    configured: list[dict] = []
    judge_calls = []
    received_types: list[str] = []

    class BenchmarkTime:
        offset = 0.0
        monotonic = staticmethod(time.monotonic)

        @staticmethod
        def perf_counter():
            return time.perf_counter() + BenchmarkTime.offset

    monkeypatch.setattr(patch, "time", BenchmarkTime)

    async def judge_handler(request):
        # Every readiness, warmup and measured session has finished before judging.
        assert len(configured) == count + 3
        assert request.headers["Authorization"] == "Bearer judge-key"
        body = await request.json()
        assert body["model"] == "judge"
        judge_calls.append(body)
        # Model an hour of judge work without a real wait. It must not change
        # the previously captured benchmark duration or throughput denominator.
        BenchmarkTime.offset = 3600.0
        return web.json_response(
            {
                "choices": [
                    {
                        "message": {"content": json.dumps({"success_score": len(judge_calls) % 2})},
                        "finish_reason": "stop",
                    }
                ]
            },
            status=judge_status,
        )

    app = web.Application()
    app.router.add_post("/v1/chat/completions", judge_handler)
    judge_server = web.AppRunner(app)
    await judge_server.setup()
    await web.TCPSite(judge_server, "127.0.0.1", 0).start()
    if judge_status is not None:
        options = adapter.DuplexEvalEvaluation(
            f"http://127.0.0.1:{judge_server.addresses[0][1]}/v1", "judge", api_key="judge-key", timeout_s=2
        )
        samples = [replace(sample, evaluation=options) for sample in samples]

    monkeypatch.setattr(runner, "_COMPLETION_SETTLE_S", 0.05)

    async def handler(socket):
        responded = False
        committed = False
        async for raw in socket:
            event = json.loads(raw)
            received_types.append(event["type"])
            if event["type"] == "session.update":
                configured.append(event["session"])
                capabilities = (
                    {
                        "required_input_modalities": ["audio"],
                        "optional_input_modalities": [],
                        "supports_image_input": True,
                    }
                    if turn_detection == "server_vad"
                    else {}
                )
                await socket.send(json.dumps({"type": "session.created", "session": {"capabilities": capabilities}}))
            elif not responded and event["type"] == "input_audio_buffer.append" and turn_detection == "server_vad":
                responded = True
                for response in [
                    {"type": "response.created", "response": {"id": "r1"}},
                    {"type": "response.output_text.delta", "response_id": "r1", "delta": "Done."},
                    {
                        "type": "response.output_audio.delta",
                        "response_id": "r1",
                        "sample_rate_hz": 24000,
                        "delta": base64.b64encode(b"\0\0" * 240).decode(),
                    },
                    {"type": "response.done", "response": {"id": "r1", "status": "completed"}},
                ]:
                    await socket.send(json.dumps(response))
            elif not responded and committed and event["type"] == "input_audio_buffer.append":
                # turn_detection == "none": the committed clip's reply drains
                # on the padding the client appends next, so its transcript
                # lands after the first padding unit.
                responded = True
                for response in [
                    {"type": "input_audio_buffer.committed"},
                    {"type": "response.created", "response": {"id": "r1"}},
                    {"type": "response.output_text.delta", "response_id": "r1", "delta": "Done."},
                    {
                        "type": "response.output_audio.delta",
                        "response_id": "r1",
                        "sample_rate_hz": 24000,
                        "delta": base64.b64encode(b"\0\0" * 240).decode(),
                    },
                    {"type": "response.done", "response": {"id": "r1", "status": "completed"}},
                ]:
                    await socket.send(json.dumps(response))
            elif event["type"] == "input_audio_buffer.commit" and turn_detection != "server_vad":
                committed = True
            elif event["type"] == "session.close":
                await socket.send(json.dumps({"type": "session.closed"}))
                return

    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        try:
            result = await patch.benchmark(
                task_type=patch.TaskType.GENERATION,
                endpoint_type="openai-realtime-duplex",
                api_url=f"{url}/v1/realtime",
                base_url=url,
                model_id="mock",
                model_name="mock",
                tokenizer=None,
                input_requests=samples,
                logprobs=None,
                request_rate=float("inf"),
                burstiness=1.0,
                disable_tqdm=True,
                num_warmups=2,
                profile=False,
                selected_percentile_metrics=["ttft", "e2el"],
                selected_percentiles=[50, 99],
                ignore_eos=False,
                goodput_config_dict={},
                max_concurrency=2,
                lora_modules=None,
                extra_headers=None,
                extra_body={"custom": "test"},
                ready_check_timeout_sec=10,
            )
        finally:
            await judge_server.cleanup()
    assert len(configured) == count + 3  # one readiness, two warmups, measured sessions
    assert all(session["extra_body"]["custom"] == "test" for session in configured)
    assert all(session["instructions"] == "Reply briefly." for session in configured)
    if turn_detection == "server_vad":
        assert all(session["turn_detection"] == {"type": "server_vad"} for session in configured)
        assert all(
            "ref_audio" not in session and session["extra_body"]["auto_response"] is False for session in configured
        )
        assert "input_audio_buffer.commit" not in received_types
        assert received_types.count("conversation.item.create") == count + 3
    assert result["completed"] == count
    assert len(result["duplex_session_metrics"]) == count
    assert len(result["duplex_request_metrics"]) == count
    assert result["omni_duplex_eval"]["published"] == count
    root = samples[0].response_root
    assert len(list(root.glob("*/*.meta.json"))) == count
    assert all((root / sample.sample.split / f"{sample.sample.id}.json").exists() for sample in samples)
    response = json.loads((root / "PR_correction/0.json").read_text())
    sentence = response["sentences"][0]
    assert sentence["sentence"] == "Done."
    # server_vad: clip end (0.01) plus the streamed tail silence (0.02).
    # none: clip end (0.01) plus the first padding unit (1.0s) the committed
    # clip's reply drains on — the padding advances the media clock.
    expected_start = 0.03 if turn_detection == "server_vad" else 0.01 + 1.0
    assert sentence["start"] == sentence["end"] == pytest.approx(expected_start)
    assert response["chunks"] == [{"text": "Done.", "current_time": sentence["start"]}]
    report = json.loads((root / "duplex_metrics.json").read_text())
    assert len(report["duplex_session_metrics"]) == count
    assert 0 <= result["duration"] < 3600
    if judge_status is None:
        assert not judge_calls and "accuracy" not in result["omni_duplex_eval"]
        assert "Omni-DuplexEval accuracy:" not in capsys.readouterr().out
    else:
        assert len(judge_calls) == 2  # no scoring for readiness or warmups
        accuracy = result["omni_duplex_eval"]["accuracy"]
        assert accuracy["status"] == ("completed" if judge_status == 200 else "failed")
        assert accuracy["total"] == 2 and accuracy["skipped"] == 0
        assert accuracy["evaluated"] == (2 if judge_status == 200 else 0)
        if judge_status == 200:
            assert accuracy["pr"]["mean_all_success"] == 0.5
        else:
            assert accuracy["failed"] == 2 and "pr" not in accuracy
        assert "Omni-DuplexEval accuracy:" in capsys.readouterr().out


@pytest.mark.asyncio
@pytest.mark.parametrize("success", [False, True])
async def test_adapter_retains_each_response_for_stage_aggregation(tmp_path, prepared, monkeypatch, success):
    sample = _samples(tmp_path)[0]
    rows = [
        {
            "response_id": f"r{index}",
            "stage_metrics": {
                "0": {
                    "final_output_type": "text",
                    "num_tokens_out": tokens,
                    "stage_gen_time_ms": 10.0 * tokens,
                },
                "1": {"output_unit_type": "stream", "stage_gen_time_ms": 5.0 * tokens},
            },
        }
        for index, tokens in enumerate((2, 3))
    ]
    result = replace(
        _result(sample),
        request_metrics=rows,
        output_tokens=5,
        metadata={"response_done": success},
        error="" if success else "session failed",
    )

    async def generate(*args, **kwargs):
        return result

    monkeypatch.setattr(runner, "generate_sample", generate)
    output = await patch.async_request_openai_realtime_duplex(_request(sample), session=None)
    assert output.success is success
    assert output.stage_metrics_by_response == {row["response_id"]: row["stage_metrics"] for row in rows}
    stages = _build_stage_metrics_from_outputs([output])
    if success:
        assert [stage.stage_id for stage in stages] == [0, 1]
        assert stages[0].total_output == 5
        assert stages[0].stage_gen_times_ms == [20.0, 30.0]
        assert stages[1].stage_gen_times_ms == [10.0, 15.0]
    else:
        assert stages == []

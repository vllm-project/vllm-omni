# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Verify metric sample counts survive benchmark JSON serialization."""

import asyncio
import base64
import datetime as dt
import io
import json
import subprocess
import sys
import time
import wave
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from vllm.benchmarks.datasets import SampleRequest
from vllm.benchmarks.serve import TaskType

from tests.benchmarks.patch.test_patch import MockResponse, create_sse_chunk
from vllm_omni.benchmarks.data_modules.sovbench_o_dataset import SOVBenchOSampleRequest, _parse_session
from vllm_omni.benchmarks.patch import patch

pytestmark = [pytest.mark.core_model, pytest.mark.benchmark, pytest.mark.cpu]


@pytest.mark.parametrize("backend", ["chat", "speech"])
@pytest.mark.parametrize("include_failed", [False, True])
def test_last_audio_survives_benchmark_export(monkeypatch, tmp_path, backend, include_failed):
    class Clock:
        current = 100.0

        @classmethod
        def perf_counter(cls):
            return cls.current

    pcm = b"\0\0" * 48000  # Two seconds at 24 kHz, mono.
    if backend == "chat":
        wav = io.BytesIO()
        with wave.open(wav, "wb") as writer:
            writer.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
            writer.writeframes(pcm[: len(pcm) // 2])
        audio_event = create_sse_chunk(
            {"modality": "audio", "choices": [{"delta": {"content": base64.b64encode(wav.getvalue()).decode()}}]}
        )
        events = [
            (100.5, audio_event),
            (101.0, audio_event),
            (102.0, create_sse_chunk({"modality": "audio", "choices": [{"delta": {}}]})),
            (103.0, create_sse_chunk({"choices": [], "usage": {"completion_tokens": 1}})),
            (103.0, b"data: [DONE]\n\n"),
        ]
        request = patch.async_request_openai_chat_omni_completions
        endpoint = "chat/completions"
    else:
        events = [(100.5, pcm[: len(pcm) // 2]), (101.0, pcm[len(pcm) // 2 :])]
        request = patch.async_request_openai_audio_speech
        endpoint = "audio/speech"

    async def stream():
        for stamp, chunk in events:
            Clock.current = stamp
            yield chunk
        Clock.current = 103.0  # Delayed usage/EOF must stay out of audio RTF.

    response = MockResponse(200, [])
    response.headers = {"X-Audio-Sample-Rate": "24000", "X-Audio-Channels": "1"}
    monkeypatch.setattr(response.content, "iter_any", stream)
    session = Mock()
    session.post.return_value = response

    async def request_func(request_func_input, **kwargs):
        if request_func_input.prompt == "fail":
            # A partial audio response that failed must not enter the ledger.
            return patch.MixRequestFuncOutput(
                success=False,
                error="stream failed",
                audio_duration=2.0,
                audio_latency=1.0,
                audio_rtf=0.5,
                audio_chunk_intervals_s=[0.1],
            )
        return await request(request_func_input, session)

    monkeypatch.setattr(patch, "time", Clock)
    monkeypatch.setitem(patch.ASYNC_REQUEST_FUNCS, "test-audio-completion", request_func)
    result = asyncio.run(
        patch.benchmark(
            task_type=TaskType.GENERATION,
            endpoint_type="test-audio-completion",
            api_url=f"http://unused/v1/{endpoint}",
            base_url="http://unused",
            model_id="test-model",
            model_name="test-model",
            tokenizer=None,
            input_requests=[
                SampleRequest(prompt=prompt, prompt_len=2, expected_output_len=1)
                for prompt in (["hi", "fail"] if include_failed else ["hi"])
            ],
            logprobs=None,
            request_rate=float("inf"),
            burstiness=1.0,
            disable_tqdm=True,
            num_warmups=0,
            profile=False,
            selected_percentile_metrics=["e2el", "audio_rtf", "audio_duration", "audio_icl"],
            selected_percentiles=[50.0],
            ignore_eos=False,
            goodput_config_dict={},
            max_concurrency=1,
            lora_modules=None,
            extra_headers=None,
            extra_body=None,
            ready_check_timeout_sec=0,
        )
    )
    saved = json.loads(json.dumps(result, allow_nan=False))
    assert saved["completed"] == 1
    assert saved["mean_e2el_ms"] == 3000
    assert saved["mean_audio_rtf"] == 0.5
    assert saved["num_audio_icl_samples"] == 1
    assert saved["mean_audio_icl_ms"] == 500.0
    assert saved["p50_audio_icl_ms"] == 500.0
    expected_audio: list[dict[str, float] | None] = [{"audio_duration_s": 2.0, "audio_latency_s": 1.0}]
    if include_failed:
        expected_audio.append(None)
    assert saved["request_audio_metrics"] == expected_audio
    assert "request_stage_metrics" not in saved

    # Feed the real producer result through the report CLI (serve adds C/failed).
    saved.update(max_concurrency=1, failed=int(include_failed))
    result_path, ledger_path = tmp_path / "result.json", tmp_path / "ledger.json"
    result_path.write_text(json.dumps(saved))
    report = Path(__file__).resolve().parents[3] / ".claude/skills/omni-perf-ceiling/scripts/ceiling_report.py"
    proc = subprocess.run(
        [sys.executable, str(report), "--cell", f"audio={result_path}", "--json", str(ledger_path)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    cell = json.loads(ledger_path.read_text())[0]
    assert cell["aggregate_rtf"] == 0.5
    assert cell["request_e2el_rtf"] == 1.5
    assert cell["little_residual"] == pytest.approx(0)


@pytest.mark.parametrize("timeout_only,turn_detection", [(False, "server_vad"), (True, "server_vad"), (True, "none")])
def test_qwen_rtf_coverage_survives_benchmark_export(monkeypatch, tmp_path, timeout_only, turn_detection):
    from vllm_omni.benchmarks.duplex.omni_duplex_eval_runner import GenerateSampleResult
    from vllm_omni.benchmarks.duplex_session_metrics import collect_duplex_session_metrics
    from vllm_omni.clients.duplex import EventCollector

    async def request_func(request_func_input, **kwargs):
        scenario = request_func_input.prompt
        if scenario == "timeout":
            return patch.MixRequestFuncOutput(success=False, error="timeout")
        collector = EventCollector()
        collector.add({"type": "response.created", "response": {"id": scenario}}, received_at_s=10.0)
        packets = 0 if scenario == "silent" else 1 if scenario == "single" else 2
        for i in range(packets):
            collector.add(
                {
                    "type": "response.output_audio.delta",
                    "response_id": scenario,
                    "delta": base64.b64encode(bytes(24_000)).decode(),
                },
                received_at_s=11.0 + i * 0.25,
            )
        if scenario != "failed":
            collector.add(
                {"type": "response.done", "response": {"id": scenario, "status": "completed"}},
                received_at_s=12.0,
            )
        bundle = collect_duplex_session_metrics(
            collector,
            stream_start=10.0,
            session_id=scenario,
            measure_real_time_factor=True,
            real_time_factor_success=scenario != "failed",
        )
        output = patch.MixRequestFuncOutput(
            success=scenario != "failed",
            error="disconnected" if scenario == "failed" else "",
            latency=2.0,
            audio_duration=packets * 0.5,
            duplex_request_metrics=bundle.request_metrics,
            duplex_session_metrics=bundle.session_metrics,
        )
        output.duplex_eval_result = GenerateSampleResult(
            output=tmp_path / "split" / f"{scenario}.json",
            request_metrics=bundle.request_metrics,
            session_metrics=bundle.session_metrics,
        )
        return output

    monkeypatch.setitem(patch.ASYNC_REQUEST_FUNCS, "test-qwen-rtf", request_func)
    result = asyncio.run(
        patch.benchmark(
            task_type=TaskType.GENERATION,
            endpoint_type="test-qwen-rtf",
            api_url="http://unused/v1/realtime",
            base_url="http://unused",
            model_id="test-model",
            model_name="test-model",
            tokenizer=None,
            input_requests=[
                patch.OmniDuplexEvalSampleRequest(
                    prompt=p, prompt_len=1, expected_output_len=1, response_root=tmp_path, turn_detection=turn_detection
                )
                for p in (("timeout",) if timeout_only else ("normal", "single", "silent", "failed", "timeout"))
            ],
            logprobs=None,
            request_rate=float("inf"),
            burstiness=1.0,
            disable_tqdm=True,
            num_warmups=0,
            profile=False,
            selected_percentile_metrics=["e2el"],
            selected_percentiles=[50.0],
            ignore_eos=False,
            goodput_config_dict={},
            max_concurrency=1,
            lora_modules=None,
            extra_headers=None,
            extra_body=None,
            ready_check_timeout_sec=0,
        )
    )
    saved = json.loads(json.dumps(result, allow_nan=False))
    report = json.loads((tmp_path / "duplex_metrics.json").read_text())
    if timeout_only:
        for export in (saved, report):
            if turn_detection == "none":
                assert "real_time_factor" not in export and "real_time_factor_coverage" not in export
                continue
            coverage = export["real_time_factor_coverage"]
            assert coverage["sessions_attempted"] == 1
            assert coverage["sessions_successful"] == coverage["measured"] == 0
            assert export["real_time_factor"] == {"count": 0, "p50": None, "p90": None, "p99": None, "max": None}
        return
    assert saved["completed"] == 3
    assert saved["real_time_factor"] == {"count": 1, "p50": 0.5, "p90": 0.5, "p99": 0.5, "max": 0.5}
    assert saved["real_time_factor_coverage"] == {
        "sessions_attempted": 5,
        "sessions_successful": 3,
        "replies": 4,
        "zero_pcm": 1,
        "one_packet": 1,
        "measured": 1,
        "excluded_failed_session": 1,
        "interrupted": 0,
        "unfinished": 1,
    }
    assert report["real_time_factor_coverage"] == saved["real_time_factor_coverage"]
    assert report["real_time_factor"] == saved["real_time_factor"]
    assert not (tmp_path / "split" / "failed.json").exists()


def test_benchmark_end_time_precedes_postprocessing(monkeypatch):
    measured_end = dt.datetime(2026, 11, 12, 12, 0, 10)

    class Clock(dt.datetime):
        current = measured_end

        @classmethod
        def now(cls, tz=None):
            return cls.current

    async def evaluate(*args):
        Clock.current = measured_end + dt.timedelta(seconds=60)
        return None

    async def request_func(**kwargs):
        return patch.MixRequestFuncOutput(
            success=True,
            prompt_len=2,
            output_tokens=1,
            generated_text="hi",
            start_time=time.perf_counter(),
            ttft=0.01,
            latency=0.02,
        )

    monkeypatch.setattr(patch, "datetime", Clock)
    monkeypatch.setattr(patch, "_evaluate_omniinteract_batch", evaluate)
    saved = _run_text_benchmark(
        monkeypatch, request_func, [SampleRequest(prompt="hi", prompt_len=2, expected_output_len=1)]
    )
    assert saved["benchmark_end_time"] == measured_end.isoformat()
    assert Clock.current > measured_end


@pytest.mark.parametrize(
    ("outputs", "expected"),
    [
        ([(True, 100, 0), (True, 1000, None), (True, 900, 720)], 0.72),
        ([(True, 100, 0)], 0.0),
        ([(True, 100, None)], None),
        ([(True, 100, 0), (False, 1000, 1000), (True, 900, 720)], 0.72),
        ([(True, 100, 50), (True, 0, 7)], 0.5),
        ([(False, 100, 80), (True, -1, 7)], None),
    ],
)
def test_prefix_cache_hit_rate_in_benchmark_result(monkeypatch, outputs, expected):
    async def request_func(request_func_input, session, pbar=None):
        success, prompt_len, cached_tokens = outputs[int(request_func_input.request_id)]
        return patch.MixRequestFuncOutput(
            success=success,
            prompt_len=prompt_len,
            cached_tokens=cached_tokens,
            output_tokens=1,
            start_time=time.perf_counter(),
            ttft=0.01,
            latency=0.02,
        )

    requests = [
        SampleRequest(prompt="hi", prompt_len=2, expected_output_len=1, request_id=str(i)) for i in range(len(outputs))
    ]
    saved = _run_text_benchmark(monkeypatch, request_func, requests)
    assert saved["request_cached_tokens"] == [cached for _, _, cached in outputs]
    assert saved["prefix_cache_hit_rate"] == expected


@pytest.mark.parametrize(
    ("prompt_usage", "later_usage", "input_len", "expected"),
    [
        ({"prompt_tokens": 0}, {}, 2, 0.5),
        ({}, {}, 2, 0.5),
        ({"prompt_tokens": 0}, {"prompt_tokens": 20}, 20, 57 / 120),
    ],
)
def test_streamed_prefix_cache_hit_rate_excludes_client_estimates(
    monkeypatch, prompt_usage, later_usage, input_len, expected
):
    def response(*updates):
        chunks = [create_sse_chunk({"modality": "text", "choices": [{"delta": {"content": "ok"}}]})]
        chunks.extend(create_sse_chunk({"choices": [], "usage": usage}) for usage in updates if usage)
        return MockResponse(200, [*chunks, b"data: [DONE]\n\n"])

    session = Mock()
    session.post.side_effect = [
        response({"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 50}}),
        response({**prompt_usage, "prompt_tokens_details": {"cached_tokens": 7}}, later_usage),
    ]

    async def request_func(request_func_input, **kwargs):
        return await patch.async_request_openai_chat_omni_completions(request_func_input, session)

    requests = [SampleRequest(prompt="hi", prompt_len=2, expected_output_len=1) for _ in range(2)]
    saved = _run_text_benchmark(monkeypatch, request_func, requests)
    assert saved["completed"] == 2
    assert saved["input_lens"] == [100, input_len]
    assert saved["total_input_tokens"] == 100 + input_len
    assert saved["request_cached_tokens"] == [50, 7]
    assert saved["prefix_cache_hit_rate"] == expected


@pytest.mark.parametrize(
    ("first_cached", "second_cached", "second_success", "expected"),
    [
        (0, 150, True, 0.5),
        (None, 150, True, 0.75),
        (0, None, True, 0.0),
        (None, None, True, None),
        (0, 150, False, None),
    ],
)
def test_sovbench_o_prefix_cache_hit_rate(monkeypatch, first_cached, second_cached, second_success, expected):
    turns = [
        patch.MixRequestFuncOutput(success=True, prompt_len=100, cached_tokens=first_cached, generated_text="A"),
        patch.MixRequestFuncOutput(
            success=second_success, prompt_len=200, cached_tokens=second_cached, generated_text="A"
        ),
    ]
    monkeypatch.setattr(patch, "async_request_openai_chat_omni_completions", AsyncMock(side_effect=turns))
    messages = [
        {"role": "user", "content": "<video>Choose.\n\nChoices:\n(A). one\n(B). two"},
        {"role": "assistant", "content": "A"},
    ]
    session = _parse_session({"messages": messages * 2, "entry_metadata": [{"correct_indices": [0, 0]}]}, session_id=0)
    assert session is not None
    sample = SOVBenchOSampleRequest(prompt="session", prompt_len=7, expected_output_len=2, sovbench_session=session)
    saved = _run_text_benchmark(monkeypatch, patch.async_request_sovbench_o_completions, [sample])
    assert saved["input_lens"] == [300]
    assert saved["total_input_tokens"] == (300 if second_success else 0)
    assert saved["request_cached_tokens"] == [None]
    assert saved["prefix_cache_hit_rate"] == expected


def _run_text_benchmark(monkeypatch, request_func, input_requests):
    monkeypatch.setitem(patch.ASYNC_REQUEST_FUNCS, "test-text", request_func)
    result = asyncio.run(
        patch.benchmark(
            task_type=TaskType.GENERATION,
            endpoint_type="test-text",
            api_url="http://unused/v1/chat/completions",
            base_url="http://unused",
            model_id="test-model",
            model_name="test-model",
            tokenizer=None,
            input_requests=input_requests,
            logprobs=None,
            request_rate=float("inf"),
            burstiness=1.0,
            disable_tqdm=True,
            num_warmups=0,
            profile=False,
            selected_percentile_metrics=[],
            selected_percentiles=[50.0],
            ignore_eos=False,
            goodput_config_dict={},
            max_concurrency=1,
            lora_modules=None,
            extra_headers=None,
            extra_body=None,
            ready_check_timeout_sec=0,
        )
    )
    return json.loads(json.dumps(result, allow_nan=False))


@pytest.mark.parametrize("selected_metrics", [["ttft", "tpot", "itl", "audio_icl"], []])
@pytest.mark.parametrize("measured", [True, False])
def test_benchmark_result_preserves_latency_sample_counts(monkeypatch, measured, selected_metrics):
    async def request_func(**kwargs):
        return patch.MixRequestFuncOutput(
            success=True,
            prompt_len=2,
            output_tokens=3,
            generated_text="hello world!",
            start_time=time.perf_counter(),
            ttft=0.01,
            latency=0.03,
            text_latency=0.03,
            itl=[0.01, 0.01] if measured else [0.0, 0.0],
            audio_chunk_intervals_s=[0.06, 0.15] if measured else None,
        )

    monkeypatch.setitem(patch.ASYNC_REQUEST_FUNCS, "test-result", request_func)
    result = asyncio.run(
        patch.benchmark(
            task_type=TaskType.GENERATION,
            endpoint_type="test-result",
            api_url="http://unused/v1/chat/completions",
            base_url="http://unused",
            model_id="test-model",
            model_name="test-model",
            tokenizer=None,
            input_requests=[SampleRequest(prompt="hi", prompt_len=2, expected_output_len=3)],
            logprobs=None,
            request_rate=float("inf"),
            burstiness=1.0,
            disable_tqdm=True,
            num_warmups=0,
            profile=False,
            selected_percentile_metrics=selected_metrics,
            selected_percentiles=[50.0],
            ignore_eos=False,
            goodput_config_dict={},
            max_concurrency=1,
            lora_modules=None,
            extra_headers=None,
            extra_body=None,
            ready_check_timeout_sec=0,
        )
    )
    # DFX reads this dictionary from the benchmark's JSON result file.
    saved_result = json.loads(json.dumps(result, allow_nan=False))
    assert saved_result["completed"] == 1
    assert saved_result["request_audio_metrics"] == [None]
    assert saved_result["max_output_tokens_per_s"] > 0
    assert saved_result.get("num_tpot_samples") == int(measured)
    assert saved_result["num_ttft_samples"] == 1
    assert saved_result["num_itl_samples"] == 2
    assert "num_audio_ttfp_samples" in saved_result
    assert "num_audio_rtf_samples" in saved_result
    if "audio_icl" in selected_metrics:
        assert saved_result["num_audio_icl_samples"] == (2 if measured else 0)
    else:
        assert "num_audio_icl_samples" not in saved_result
    if measured and "audio_icl" in selected_metrics:
        assert saved_result["mean_audio_icl_ms"] == pytest.approx(105.0)
        assert saved_result["median_audio_icl_ms"] == pytest.approx(105.0)
        assert saved_result["p50_audio_icl_ms"] == pytest.approx(105.0)
    else:
        assert "mean_audio_icl_ms" not in saved_result
    if measured and "tpot" in selected_metrics:
        assert saved_result["mean_tpot_ms"] == pytest.approx(10.0)
    else:
        assert "mean_tpot_ms" not in saved_result


def test_benchmark_result_flattens_duplex_per_response_latency(monkeypatch):
    request_metrics = [
        {
            "response_id": "r1",
            "ttft_ms": 50.0,
            "ttfp_ms": 150.0,
            "client_ttfp_ms": 500.0,
            "client_rtf": 0.5,
            "busy_rtf": 0.2,
            "stall_ratio": 0.1,
        },
        {
            "response_id": "r2",
            "ttft_ms": 70.0,
            "ttfp_ms": 170.0,
            "client_ttfp_ms": 700.0,
            "client_rtf": 0.7,
            "busy_rtf": 0.4,
            "stall_ratio": 0.3,
        },
    ]

    async def request_func(**kwargs):
        return patch.MixRequestFuncOutput(
            success=True,
            prompt_len=0,
            output_tokens=2,
            generated_text="hi",
            start_time=time.perf_counter(),
            ttft=0.06,
            latency=1.0,
            duplex_request_metrics=request_metrics,
            duplex_session_metrics={
                "ttft_ms": {"count": 2, "mean": 60.0, "p50": 50.0, "p99": 70.0},
                "units_expected": 3,
                "units_missed": 2,
                "unit_lags_s": [0.25, 1.25],
            },
        )

    monkeypatch.setitem(patch.ASYNC_REQUEST_FUNCS, "test-duplex-result", request_func)
    result = asyncio.run(
        patch.benchmark(
            task_type=TaskType.GENERATION,
            endpoint_type="test-duplex-result",
            api_url="http://unused/v1/realtime",
            base_url="http://unused",
            model_id="test-model",
            model_name="test-model",
            tokenizer=None,
            input_requests=[SampleRequest(prompt="", prompt_len=0, expected_output_len=0)],
            logprobs=None,
            request_rate=float("inf"),
            burstiness=1.0,
            disable_tqdm=True,
            num_warmups=0,
            profile=False,
            selected_percentile_metrics=[],
            selected_percentiles=[50.0],
            ignore_eos=False,
            goodput_config_dict={},
            max_concurrency=1,
            lora_modules=None,
            extra_headers=None,
            extra_body=None,
            ready_check_timeout_sec=0,
        )
    )
    saved_result = json.loads(json.dumps(result, allow_nan=False))
    assert saved_result["max_output_tokens_per_s"] is None
    assert saved_result["request_audio_metrics"] == [None]
    assert saved_result["unit_lag_s"]["p90"] == pytest.approx(1.15)
    assert saved_result["units_completed"] == 2
    assert saved_result["units_on_time"] == 1
    assert saved_result["sessions_failed"] == 0
    assert saved_result["unit_miss_rate"] == pytest.approx(2 / 3)
    assert saved_result["num_duplex_client_ttfp_ms_samples"] == 2
    assert saved_result["mean_duplex_client_ttfp_ms"] == pytest.approx(600.0)
    assert saved_result["num_duplex_client_rtf_samples"] == 2
    assert saved_result["mean_duplex_client_rtf"] == pytest.approx(0.6)
    assert saved_result["num_duplex_busy_rtf_samples"] == 2
    assert saved_result["mean_duplex_busy_rtf"] == pytest.approx(0.3)
    assert saved_result["num_duplex_stall_ratio_samples"] == 2
    assert saved_result["mean_duplex_stall_ratio"] == pytest.approx(0.2)
    assert saved_result["mean_duplex_response_ttft_ms"] == pytest.approx(60.0)

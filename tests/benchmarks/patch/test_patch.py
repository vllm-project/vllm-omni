# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""
Unit tests for patch.py
"""

import asyncio
import base64
import contextlib
import io
import json
import time
import wave
from argparse import Namespace
from contextlib import asynccontextmanager
from itertools import count
from pathlib import Path
from types import SimpleNamespace

import pytest
from pytest_mock import MockerFixture
from vllm.benchmarks.lib.endpoint_request_func import RequestFuncInput

from vllm_omni.benchmarks.data_modules.seed_tts_dataset import (
    SeedTTSSampleRequest,
    SeedTTSTextSampleRequest,
    SeedTTSTurn,
)
from vllm_omni.benchmarks.metrics.metrics import _build_stage_metrics_from_outputs
from vllm_omni.benchmarks.patch import patch
from vllm_omni.benchmarks.patch.patch import (
    MixRequestFuncInput,
    MixRequestFuncOutput,
    _add_combined_video_form_references,
    _add_video_extra_body_to_form,
    _add_video_reference_to_form,
    _apply_image_metrics_from_payload,
    _apply_stage0_token_timings,
    _apply_video_metrics_from_payload,
    _attach_seed_tts_to_request_func_input,
    _build_benchmark_session,
    _extract_stage_durations_from_payload,
    _gather_request_outputs,
    _iter_image_reference_inputs,
    _iter_video_reference_inputs,
    _omni_request_timeout_s,
    async_request_openai_audio_speech,
    async_request_openai_chat_omni_completions,
    async_request_openai_image_edits_omni,
    async_request_openai_image_generations_omni,
    async_request_openai_realtime_duplex,
    async_request_openai_videos_omni,
    should_request_stage_metrics,
)
from vllm_omni.clients.duplex import DuplexProtocolError, DuplexSessionClosedError, EventCollector

pytestmark = [pytest.mark.core_model, pytest.mark.benchmark, pytest.mark.cpu]


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit_modality", [False, True])
@pytest.mark.parametrize("capture", [False, True])
async def test_chat_wav_packets_and_cache_usage(mocker: MockerFixture, explicit_modality, capture):
    with io.BytesIO() as buffer:
        with wave.open(buffer, "wb") as writer:
            writer.setnchannels(1)
            writer.setsampwidth(2)
            writer.setframerate(24_000)
            writer.writeframes(b"\x00\x00" * 4)
        encoded = base64.b64encode(buffer.getvalue()).decode()
    text: dict[str, object] = {"choices": [{"delta": {"content": "hello"}}]}
    audio: dict[str, object] = {"choices": [{"delta": {"content": "", "audio": {"data": encoded}}}]}
    if explicit_modality:
        text["modality"] = "text"
        audio["modality"] = "audio"
    final = {
        "choices": [{"delta": {}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 8}},
    }
    audio_event = create_sse_chunk(audio)
    response = MockResponse(
        200,
        [create_sse_chunk(text), audio_event + audio_event, create_sse_chunk(final), b"data: [DONE]\n\n"],
    )
    session = mocker.Mock()
    session.post.return_value = response
    token = patch.CAPTURE_AUDIO_STREAM_DETAILS.set(capture)
    try:
        output = await async_request_openai_chat_omni_completions(_seed_tts_request_func_input(), session)
    finally:
        patch.CAPTURE_AUDIO_STREAM_DETAILS.reset(token)
    assert output.success, output.error
    assert output.generated_text == "hello"
    assert output.cached_tokens == 8
    assert output.audio_duration == pytest.approx(8 / 24_000)
    if not capture:
        assert output.audio_stream_details is None
    else:
        details = output.audio_stream_details
        assert details["chunk_sizes_bytes"] == [8, 8]
        assert details["chunk_arrival_times_s"] == [output.audio_ttfp] * 2
        assert details["response_end_s"] >= details["chunk_arrival_times_s"][-1]


@pytest.mark.asyncio
async def test_untagged_text_token_with_empty_delta_still_contributes_to_itl(mocker: MockerFixture):
    items = [
        {"choices": [{"delta": {"content": "hello"}}]},
        {"choices": [{"delta": {"content": ""}, "token_ids": [123]}]},
        {"choices": [{"delta": {"content": " world"}}]},
    ]
    response = MockResponse(200, [*(create_sse_chunk(item) for item in items), b"data: [DONE]\n\n"])
    session = mocker.Mock()
    session.post.return_value = response

    output = await async_request_openai_chat_omni_completions(_seed_tts_request_func_input(), session)

    assert output.success, output.error
    assert output.generated_text == "hello world"
    assert len(output.itl) == 2


def _seed_tts_request_func_input() -> MixRequestFuncInput:
    return MixRequestFuncInput(
        model="test-model",
        model_name="test-model",
        prompt="target text",
        api_url="http://test.com/v1/chat/completions",
        prompt_len=2,
        output_len=20,
        extra_body={"modalities": ["text", "audio"]},
    )


@pytest.mark.parametrize("field", ["ref_audio", "audio.ref_audio"])
def test_seed_tts_chat_request_carries_reference_audio_once(field: str) -> None:
    reference_audio_url = "data:audio/wav;base64,AAAA"
    sample = SeedTTSSampleRequest(
        prompt="target text",
        prompt_len=2,
        expected_output_len=20,
        multi_modal_data=None,
        seed_tts_system_prompt="Clone the supplied voice.",
        seed_tts_chat_ref_audio_field=field,
        seed_tts_speech_extra={
            "ref_audio": reference_audio_url,
            "ref_text": "reference text",
            "task_type": "Base",
        },
    )
    request_func_input = _seed_tts_request_func_input()

    _attach_seed_tts_to_request_func_input(sample, request_func_input)

    assert request_func_input.omni_chat_messages == [
        {
            "role": "system",
            "content": [{"type": "text", "text": "Clone the supplied voice."}],
        },
        {"role": "user", "content": [{"type": "text", "text": "target text"}]},
    ]
    reference_config = request_func_input.extra_body if field == "ref_audio" else request_func_input.extra_body["audio"]
    assert reference_config["ref_audio"] == reference_audio_url
    serialized_request = json.dumps(
        {"messages": request_func_input.omni_chat_messages, **request_func_input.extra_body},
    )
    assert serialized_request.count(reference_audio_url) == 1


def test_seed_tts_text_chat_messages_do_not_add_reference_audio() -> None:
    sample = SeedTTSTextSampleRequest(
        prompt="target text",
        prompt_len=2,
        expected_output_len=20,
        multi_modal_data=None,
        seed_tts_system_prompt="Use the configured voice.",
        seed_tts_speech_extra=None,
    )
    request_func_input = _seed_tts_request_func_input()

    _attach_seed_tts_to_request_func_input(sample, request_func_input)

    assert getattr(request_func_input, "seed_tts_row", False) is True
    assert request_func_input.omni_chat_messages == [
        {
            "role": "system",
            "content": [{"type": "text", "text": "Use the configured voice."}],
        },
        {"role": "user", "content": [{"type": "text", "text": "target text"}]},
    ]
    assert "ref_audio" not in request_func_input.extra_body


class MockResponse:
    """Mock aiohttp response for testing"""

    headers: dict[str, str]

    def __init__(self, status, chunks, delay_between_chunks=0, headers=None, delays=None):
        self.status = status
        self.reason = "OK" if status == 200 else "Error"
        self.headers = headers or {}
        self.content = self
        self._chunks = chunks
        self._delay = delay_between_chunks
        self._delays = delays

    async def iter_any(self):
        for i, chunk in enumerate(self._chunks):
            delay = self._delays[i] if self._delays else self._delay
            if delay > 0:
                await asyncio.sleep(delay)
            yield chunk

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        pass


@pytest.mark.asyncio
@pytest.mark.parametrize("save_details", [False, True])
@pytest.mark.parametrize("missing_metrics_turn", [None, 2])
async def test_seed_tts_realtime_duplex_exports_per_request_metrics(monkeypatch, save_details, missing_metrics_turn):
    class FakeRealtimeClient:
        last_instance = None
        instances: list = []

        def __init__(self, url):
            assert url == "ws://localhost:8000/v1/realtime?duplex=1"
            self.events = EventCollector()
            self.configure_kwargs = None
            self.sent = []
            self.response_count = 0
            self.turn_number = len(type(self).instances) + 1
            self.ack_count = 0
            self.silence_seconds = []
            self.closed = 0
            type(self).instances.append(self)
            type(self).last_instance = self

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def configure(self, model, **kwargs):
            assert model == "openbmb/MiniCPM-o-4_5"
            self.configure_kwargs = kwargs

        async def stream_silence(self, *, seconds, chunk_ms=200, until=None):
            # A model-native session speaks off its seeded context once audio
            # units arrive; the silence itself carries no content. The probe
            # stops the silence as soon as the turn settles.
            self.silence_seconds.append(seconds)
            self._emit_response()
            assert until is not None and until()
            return 1.0

        async def send(self, event):
            self.sent.append(event)
            if event["type"] != "response.create":
                return
            self._emit_response()

        async def turn_session_stats(self, response_id):
            # A server without duplex_session.collect_stats adds no server-side fields.
            del response_id
            return {}

        def _emit_response(self):
            self.response_count += 1
            response_id = f"resp-{self.response_count}"
            now = time.monotonic()
            self.events.add(
                {"type": "response.created", "response": {"id": response_id}},
                received_at_s=now + 0.01,
            )
            self.events.add(
                {
                    "type": "response.output_audio_transcript.delta",
                    "response_id": response_id,
                    "delta": f"turn {self.response_count}",
                },
                received_at_s=now + 0.02,
            )
            self.events.add(
                {
                    "type": "response.output_audio.delta",
                    "response_id": response_id,
                    "delta": base64.b64encode(b"\x00\x00" * 2400).decode(),
                    "sample_rate_hz": 24_000,
                    "metadata": {"audio_duration_ms": 100},
                },
                received_at_s=now + 0.03,
            )
            self.events.add(
                {
                    "type": "response.done",
                    "response": {
                        "id": response_id,
                        "metadata": {
                            "vllm_omni": {
                                "stage_metrics": {
                                    "0": {
                                        "stage_name": "thinker",
                                        "final_output_type": "text",
                                        "output_unit_type": "token",
                                        "num_tokens_out": 3,
                                        "vllm_ttft_ms": 20.0 * self.turn_number,
                                        "vllm_tpot_ms": 10.0,
                                        "vllm_itls_ms": [10.0, 10.0],
                                    }
                                }
                                if self.turn_number != missing_metrics_turn
                                else {}
                            }
                        },
                    },
                },
                received_at_s=now + 0.04,
            )

        async def acknowledge_playback(self):
            self.ack_count += 1

        async def close_session(self, **_kwargs):
            self.closed += 1

    monkeypatch.setattr(
        "vllm_omni.benchmarks.patch.patch._RealtimeTTSProbe",
        FakeRealtimeClient,
    )
    request_input = MixRequestFuncInput(
        model="openbmb/MiniCPM-o-4_5",
        model_name="openbmb/MiniCPM-o-4_5",
        prompt="hello",
        api_url="http://localhost:8000/v1/realtime",
        prompt_len=1,
        output_len=20,
        logprobs=None,
        multi_modal_content=None,
        ignore_eos=False,
        extra_body={"save_duplex_request_metrics": save_details},
    )
    request_input.seed_tts_speech_extra = {"ref_audio": "data:audio/wav;base64,AAAA"}
    request_input.seed_tts_system_prompt = "Speak exactly."
    request_input.seed_tts_turns = tuple(
        SimpleNamespace(utterance_id=f"utt-{index}", target_text=f"text {index}") for index in range(4)
    )

    output = await async_request_openai_realtime_duplex(
        request_input,
        session=None,
    )

    # One session per utterance: a model-native duplex session takes its text
    # once, in the session context, so it cannot be re-seeded for a second one.
    sessions = FakeRealtimeClient.instances
    assert len(sessions) == 4
    for index, client in enumerate(sessions):
        assert "native_duplex" not in client.configure_kwargs
        assert client.configure_kwargs["extra_body"] == {
            "ref_audio": "data:audio/wav;base64,AAAA",
            "return_stage_metrics": True,
            "duplex_initial_user_text": f"text {index}",
            "force_listen_count": 0,
        }
        # The target text rides the session context, never a conversation item:
        # a text-only response.create is rejected by a model-native session.
        assert client.sent == []
        assert client.silence_seconds and all(seconds > 0 for seconds in client.silence_seconds)
        assert client.ack_count == 1
        assert client.closed == 1

    assert output.success is True
    assert output.generated_text == "turn 1 turn 1 turn 1 turn 1"
    assert output.audio_duration == pytest.approx(0.4)
    assert output.ttft > 0
    assert output.audio_ttfp > output.ttft
    assert output.audio_rtf > 0
    assert output.latency > 0
    measured_turns = [index for index in range(1, 5) if index != missing_metrics_turn]
    assert output.output_tokens == 3 * len(measured_turns)
    expected_itls = [0.01, 0.01] * 4 if missing_metrics_turn is None else []
    assert output.itl == expected_itls
    assert output.text_latency == pytest.approx(output.ttft + sum(expected_itls))
    assert output.tpot_measured is (missing_metrics_turn is None)
    assert output.tts_turn_pcm_bytes == [b"\x00\x00" * 2400] * 4
    assert output.tts_output_pcm_bytes == b"\x00\x00" * 9600
    assert set(output.stage_metrics_by_response) == {f"{index - 1}:resp-1" for index in measured_turns}
    stages = _build_stage_metrics_from_outputs([output])
    assert len(stages) == 1
    assert stages[0].total_output == 3 * len(measured_turns)
    assert stages[0].vllm_ttfts == pytest.approx([0.02 * index for index in measured_turns])
    assert stages[0].vllm_itls == [0.01, 0.01] * len(measured_turns)
    if not save_details:
        assert output.duplex_request_metrics is None
        assert output.duplex_session_metrics is None
        return
    session_id = output.duplex_request_metrics[0]["session_id"]
    assert len(output.duplex_request_metrics) == 4
    for index, metrics in enumerate(output.duplex_request_metrics):
        has_tpot = index + 1 != missing_metrics_turn
        measurement_origin = {
            "ttft": "first silence append client send to first non-empty text delta",
            "ttfp": "first silence append client send to first audio packet",
            "rtf": "request-start-to-last-audio receive time divided by emitted audio duration",
        }
        expected_metrics = {
            "session_id": session_id,
            "request_index": index,
            "utterance_id": f"utt-{index}",
            # Response ids are per session, and each utterance now gets its own.
            "response_id": "resp-1",
            "source": "client_monotonic_receive",
            "measurement_origin": measurement_origin,
            "ttft_ms": pytest.approx(20.0, abs=2.0),
            "ttfp_ms": pytest.approx(30.0, abs=2.0),
            "rtf": pytest.approx(0.3, abs=0.03),
            "audio_generation_ms": pytest.approx(30.0, abs=2.0),
            "audio_duration_ms": 100.0,
        }
        if has_tpot:
            measurement_origin["tpot"] = "Stage-0 engine mean time per output token"
            expected_metrics["tpot_ms"] = 10.0

        assert metrics == expected_metrics
    session = output.duplex_session_metrics
    assert session["session_id"] == session_id
    assert session["audio_turn_count"] == 4
    assert session["ttft_ms"]["count"] == 4
    assert session["ttft_ms"]["mean"] == pytest.approx(20.0, abs=2.0)
    assert session["tpot_ms"] == {"count": len(measured_turns), "mean": 10.0, "p50": 10.0, "p99": 10.0}
    assert session["ttfp_ms"]["count"] == 4
    assert session["ttfp_ms"]["mean"] == pytest.approx(30.0, abs=2.0)
    assert session["rtf"]["count"] == 4
    assert session["rtf"]["mean"] == pytest.approx(0.3, abs=0.03)


def test_stage0_token_timings_use_weighted_tpot_when_itls_are_incomplete():
    output = MixRequestFuncOutput(ttft=0.1)

    measured = _apply_stage0_token_timings(
        output,
        [
            {"output_token_count": 3, "itls_ms": [], "tpot_ms": 10.0},
            {"output_token_count": 2, "itls_ms": [], "tpot_ms": 40.0},
        ],
        expected_output_tokens=5,
    )

    assert measured is True
    assert output.itl == []
    assert output.tpot_measured is True
    assert (output.text_latency - output.ttft) / 4 == pytest.approx(0.02)


@pytest.mark.asyncio
@pytest.mark.parametrize("aggregation", ["session", "response"])
@pytest.mark.parametrize("save_metrics", [False, True])
async def test_grouped_seed_tts_response_percentiles_without_save_flag(monkeypatch, mocker, aggregation, save_metrics):
    from vllm.benchmarks.serve import TaskType

    from vllm_omni.benchmarks.metrics.metrics import calculate_metrics

    monkeypatch.setattr(patch, "_DUPLEX_METRIC_AGGREGATION", aggregation)
    latencies = iter([100.0, 300.0, 800.0])
    probe_type = patch._RealtimeTTSProbe

    @asynccontextmanager
    async def fake_probe(_url):
        events = EventCollector()
        latency = next(latencies)

        async def stream_silence(**_kwargs):
            now = time.monotonic()
            events.add({"type": "response.created", "response": {"id": "r"}}, received_at_s=now)
            events.add(
                {"type": "response.output_audio_transcript.delta", "response_id": "r", "delta": "hello"},
                received_at_s=now + latency / 1000,
            )
            events.add(
                {
                    "type": "response.output_audio.delta",
                    "response_id": "r",
                    "delta": base64.b64encode(b"\x00\x00" * 2400).decode(),
                    "sample_rate_hz": 24_000,
                    "metadata": {"audio_duration_ms": 100},
                },
                received_at_s=now + (latency + 100) / 1000,
            )
            events.add(
                {
                    "type": "response.done",
                    "response": {"id": "r"},
                    "response_request_metrics": {"ttft_ms": latency, "ttfp_ms": latency + 100},
                },
                received_at_s=now + 1,
            )
            return 1.0

        probe = probe_type(_url)
        probe.events = events
        monkeypatch.setattr(probe, "configure", mocker.AsyncMock())
        monkeypatch.setattr(probe, "stream_silence", stream_silence)
        monkeypatch.setattr(probe, "acknowledge_playback", mocker.AsyncMock())
        monkeypatch.setattr(probe, "turn_session_stats", mocker.AsyncMock(return_value={}))
        monkeypatch.setattr(probe, "close_session", mocker.AsyncMock())
        yield probe

    monkeypatch.setattr(patch, "_RealtimeTTSProbe", fake_probe)
    outputs = []
    for size in (2, 1):
        request = _seed_tts_request_func_input()
        request.extra_body = {"save_duplex_request_metrics": True} if save_metrics else {}
        request.seed_tts_turns = tuple(
            SeedTTSTurn(utterance_id=str(index), target_text="hello") for index in range(size)
        )
        output = await async_request_openai_realtime_duplex(request, session=None)
        assert output.success, output.error
        assert bool(getattr(output, "duplex_request_metrics", None)) == (save_metrics or aggregation == "response")
        outputs.append(output)

    metrics, _ = calculate_metrics(
        input_requests=[],
        outputs=outputs,
        dur_s=1.0,
        tokenizer=None,
        selected_percentiles=[50.0, 95.0],
        duplex_metric_aggregation=aggregation,
        goodput_config_dict={},
        task_type=TaskType.GENERATION,
        selected_percentile_metrics=[],
        max_concurrency=None,
        request_rate=float("inf"),
        benchmark_duration=1.0,
    )
    count, p50, p95 = (3, 300.0, 750.0) if aggregation == "response" else (2, 500.0, 770.0)
    assert (metrics.num_ttft_samples, metrics.num_audio_ttfp_samples, metrics.num_audio_rtf_samples) == (count,) * 3
    assert dict(metrics.percentiles_ttft_ms) == pytest.approx({50: p50, 95: p95})
    assert dict(metrics.percentiles_audio_ttfp_ms) == pytest.approx({50: p50 + 100, 95: p95 + 100})


def test_stage0_zero_itls_fall_back_to_positive_tpot():
    output = MixRequestFuncOutput(ttft=0.1)

    measured = _apply_stage0_token_timings(
        output,
        [{"output_token_count": 3, "itls_ms": [0.0, 0.0], "tpot_ms": 25.0}],
        expected_output_tokens=3,
    )

    assert measured is True
    assert output.itl == []
    assert output.tpot_measured is True
    assert (output.text_latency - output.ttft) / 2 == pytest.approx(0.025)


def test_stage0_token_count_without_timing_is_not_measured():
    output = MixRequestFuncOutput(ttft=0.1)

    measured = _apply_stage0_token_timings(
        output,
        [{"output_token_count": 3, "itls_ms": [], "tpot_ms": None}],
        expected_output_tokens=3,
    )

    assert measured is False
    assert output.itl == []
    assert output.text_latency == output.ttft
    assert output.tpot_measured is False


def create_sse_chunk(data_dict):
    """Helper to create SSE formatted chunk"""
    return f"data: {json.dumps(data_dict)}\n\n".encode()


@pytest.mark.parametrize("percentile_metrics", ["ttft,tpot,itl,e2el", "icl"])
def test_chat_stage_timing_metrics_request_stage_metrics(percentile_metrics):
    args = Namespace(
        backend="openai-chat-omni",
        percentile_metrics=percentile_metrics,
        print_stage=False,
        extra_body={},
    )

    assert should_request_stage_metrics(args) is True


@pytest.mark.asyncio
async def test_bundled_first_text_chunk_uses_stage0_token_timings(mocker: MockerFixture):
    """Engine timings recover TPOT when every text token arrives together."""
    request_input = RequestFuncInput(
        model="test-model",
        model_name="test-model",
        prompt="test prompt",
        api_url="http://test.com/v1/chat/completions",
        prompt_len=10,
        output_len=20,
    )
    chunks = [
        create_sse_chunk(
            {
                "choices": [{"delta": {"content": "ABCD"}}],
                "modality": "text",
                "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
                "metrics": {
                    "stage_metrics": {
                        "0": {
                            "num_tokens_out": 4,
                            "vllm_itls_ms": [10.0, 11.0, 12.0],
                            "vllm_tpot_ms": 11.0,
                        }
                    }
                },
            }
        ),
        b"data: [DONE]\n\n",
    ]
    mock_response = MockResponse(200, chunks)
    mock_session = mocker.AsyncMock()
    mock_session.post = mocker.MagicMock(return_value=mock_response)

    output = await async_request_openai_chat_omni_completions(request_input, mock_session)

    assert output.success is True
    assert output.output_tokens == 4
    assert output.itl == pytest.approx([0.010, 0.011, 0.012])
    assert output.text_latency - output.ttft == pytest.approx(0.033)
    assert output.tpot_measured is True


@pytest.mark.asyncio
@pytest.mark.parametrize("wire_format", ["tagged_content", "tagged_audio", "openai"])
async def test_chat_audio_stream_protocols(mocker: MockerFixture, wire_format: str) -> None:
    wav_buffer = io.BytesIO()
    with wave.open(wav_buffer, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(24000)
        writer.writeframes(b"\x01\x00" * 480)
    encoded_audio = base64.b64encode(wav_buffer.getvalue()).decode()
    text_chunk: dict[str, object] = {"choices": [{"delta": {"content": "Hello"}}]}
    audio_chunk: dict[str, object] = {"choices": [{"delta": {"audio": {"id": "audio-test", "data": encoded_audio}}}]}
    if wire_format != "openai":
        text_chunk["modality"] = "text"
        audio_chunk["modality"] = "audio"
    if wire_format == "tagged_content":
        audio_chunk["choices"] = [{"delta": {"content": encoded_audio}}]
    chunks = [
        create_sse_chunk({"choices": [{"delta": {"role": "assistant"}}]}),
        create_sse_chunk(text_chunk),
        create_sse_chunk(audio_chunk),
        create_sse_chunk(
            {
                "choices": [{"delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
            }
        ),
        b"data: [DONE]\n\n",
    ]
    session = mocker.AsyncMock()
    session.post = mocker.MagicMock(return_value=MockResponse(200, chunks))

    output = await async_request_openai_chat_omni_completions(_seed_tts_request_func_input(), session)

    assert output.success is True
    assert output.generated_text == "Hello"
    assert output.ttft > 0
    assert output.audio_frames == 480
    assert output.audio_duration == pytest.approx(0.02)
    assert output.audio_ttfp > 0
    assert output.audio_latency == pytest.approx(output.audio_ttfp)
    assert output.audio_rtf == pytest.approx(output.audio_latency / output.audio_duration)


@pytest.mark.asyncio
async def test_chat_requested_audio_requires_decodable_frames(mocker: MockerFixture) -> None:
    chunks = [
        create_sse_chunk({"choices": [{"delta": {"content": "Hello"}}]}),
        create_sse_chunk({"choices": [{"delta": {"audio": {"id": "audio-test", "data": ""}}}]}),
        b"data: [DONE]\n\n",
    ]
    session = mocker.AsyncMock()
    session.post = mocker.MagicMock(return_value=MockResponse(200, chunks))

    output = await async_request_openai_chat_omni_completions(_seed_tts_request_func_input(), session)

    assert output.success is False
    assert output.error == "Audio was requested but no decodable audio frames were received"
    assert output.audio_ttfp == 0


@pytest.mark.asyncio
async def test_seed_tts_chat_audio_icl_uses_only_nonempty_audio_chunks(mocker: MockerFixture) -> None:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as pcm:
        pcm.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        pcm.writeframes(b"\x00\x00" * 240)
    audio = base64.b64encode(buffer.getvalue()).decode()
    stream = [
        create_sse_chunk({"modality": modality, "choices": [{"delta": {"content": content}}]})
        for modality, content in [
            ("audio", audio),
            ("audio", ""),
            ("text", "hello"),
            ("audio", audio),
            ("audio", audio),
        ]
    ]
    stream.append(b"data: [DONE]\n\n")
    session = mocker.Mock()
    session.post.return_value = MockResponse(200, stream)
    now = 10.0

    async def timed_reads():
        nonlocal now
        for now, chunk in zip([10.2, 10.23, 10.25, 10.26, 10.41, 10.5], stream, strict=True):
            yield chunk

    mocker.patch.object(session.post.return_value, "iter_any", timed_reads)
    mocker.patch.object(patch, "time", SimpleNamespace(perf_counter=lambda: now))

    output = await async_request_openai_chat_omni_completions(_seed_tts_request_func_input(), session)

    assert output.success
    assert output.audio_ttfp == pytest.approx(0.2)
    assert output.audio_chunk_intervals_s == pytest.approx([0.06, 0.15])


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [200, 503], ids=["sse", "http"])
async def test_retryable_cache_error_retries_before_output(mocker: MockerFixture, status):
    request_input = RequestFuncInput(
        model="test-model", prompt="test", api_url="http://test.com/v1/chat/completions", prompt_len=1, output_len=4
    )
    error = {"error": {"message": "Multi-modal processor cache miss.", "type": "ServiceUnavailableError", "code": 503}}
    failed = MockResponse(
        status,
        [
            create_sse_chunk({"modality": "text", "choices": [{"delta": {"role": "assistant", "content": ""}}]}),
            create_sse_chunk({"choices": [], "usage": {"prompt_tokens_details": {"cached_tokens": 7}}}),
            create_sse_chunk(error),
            b"data: [DONE]\n\n",
        ],
    )
    mocker.patch.object(failed, "json", new=mocker.AsyncMock(return_value=error), create=True)
    success = MockResponse(
        200,
        [
            create_sse_chunk({"modality": "text", "choices": [{"delta": {"content": "recovered"}}]}),
            b"data: [DONE]\n\n",
        ],
    )
    session = mocker.Mock()
    session.post.side_effect = [failed, success]
    sleep = mocker.patch.object(patch.asyncio, "sleep", new_callable=mocker.AsyncMock)
    mocker.patch.object(patch.time, "perf_counter", side_effect=count(1.0))

    output = await async_request_openai_chat_omni_completions(request_input, session)

    assert output.success is True
    assert output.generated_text == "recovered"
    assert output.cached_tokens is None
    assert session.post.call_count == 2
    assert session.post.call_args_list[0] == session.post.call_args_list[1]
    sleep.assert_awaited_once_with(0.1)
    assert output.start_time == 1.0
    assert output.ttft >= 2.0  # Includes the failed attempt rather than resetting its clock.


@pytest.mark.asyncio
async def test_retryable_cache_errors_exhaust_bounded_retry_budget(mocker: MockerFixture):
    request_input = RequestFuncInput(
        model="test-model", prompt="test", api_url="http://test.com/v1/chat/completions", prompt_len=1, output_len=4
    )
    error = {"error": {"message": "cache miss", "type": "ServiceUnavailableError", "code": 503}}
    response = MockResponse(200, [create_sse_chunk(error), b"data: [DONE]\n\n"])
    session = mocker.Mock()
    session.post.return_value = response
    sleep = mocker.patch.object(patch.asyncio, "sleep", new_callable=mocker.AsyncMock)

    output = await async_request_openai_chat_omni_completions(request_input, session)

    assert output.success is False
    assert output.error == "cache miss"
    assert session.post.call_count == 4
    assert sleep.await_count == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("choice_index", [0, 1])
@pytest.mark.parametrize(
    "delta, modality",
    [
        ({"content": "partial"}, "text"),
        ({"reasoning_content": "reasoning"}, "text"),
        ({"tool_calls": [{"index": 0, "function": {"arguments": "{"}}]}, "text"),
        ({"audio": {"data": "AAAA"}}, "audio"),
        ({"content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}, "image"),
    ],
)
async def test_retryable_cache_error_never_replays_partial_output(mocker: MockerFixture, delta, modality, choice_index):
    request_input = RequestFuncInput(
        model="test-model", prompt="test", api_url="http://test.com/v1/chat/completions", prompt_len=1, output_len=4
    )
    response = MockResponse(
        200,
        [
            create_sse_chunk({"modality": modality, "choices": [{"delta": {}}] * choice_index + [{"delta": delta}]}),
            create_sse_chunk({"error": {"message": "cache miss", "type": "ServiceUnavailableError", "code": 503}}),
            b"data: [DONE]\n\n",
        ],
    )
    session = mocker.Mock()
    session.post.return_value = response

    output = await async_request_openai_chat_omni_completions(request_input, session)

    assert output.success is False
    assert session.post.call_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("partial_output", [False, True])
async def test_chat_transport_retry_never_replays_partial_output(mocker: MockerFixture, partial_output):
    request_input = RequestFuncInput(
        model="test-model", prompt="test", api_url="http://test.com/v1/chat/completions", prompt_len=1, output_len=4
    )

    async def interrupted_stream():
        if partial_output:
            yield create_sse_chunk({"modality": "text", "choices": [{"delta": {"content": "partial"}}]})
        raise patch.aiohttp.ClientPayloadError("connection dropped")

    failed = MockResponse(200, [])
    mocker.patch.object(failed, "iter_any", new=interrupted_stream)
    recovered = MockResponse(
        200,
        [create_sse_chunk({"modality": "text", "choices": [{"delta": {"content": "complete"}}]})],
    )
    session = mocker.Mock()
    session.post.side_effect = [failed, recovered]
    mocker.patch.object(patch.asyncio, "sleep", new_callable=mocker.AsyncMock)

    output = await async_request_openai_chat_omni_completions(request_input, session)

    assert output.success is not partial_output
    assert session.post.call_count == (1 if partial_output else 2)
    assert output.latency > 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        {"type": "InternalServerError", "code": 503},
        {"type": "ServiceUnavailableError", "code": 500},
        {"type": "ServiceUnavailableError", "code": "503"},
        "Unknown failure",
    ],
)
async def test_chat_unknown_error_is_not_retryable(mocker: MockerFixture, error):
    request_input = RequestFuncInput(
        model="test-model", prompt="test", api_url="http://test.com/v1/chat/completions", prompt_len=1, output_len=4
    )
    session = mocker.Mock()
    session.post.return_value = MockResponse(200, [create_sse_chunk({"error": error})])

    output = await async_request_openai_chat_omni_completions(request_input, session)

    assert output.success is False
    assert session.post.call_count == 1


@pytest.mark.asyncio
async def test_streaming_error_chunk_marks_request_failed(mocker: MockerFixture):
    """HTTP 200 streams can still terminate with an OpenAI error event."""
    request_input = RequestFuncInput(
        model="test-model",
        model_name="test-model",
        prompt="test prompt",
        api_url="http://test.com/v1/chat/completions",
        prompt_len=10,
        output_len=20,
    )
    chunks = [
        create_sse_chunk(
            {
                "choices": [{"delta": {"content": "partial response"}}],
                "modality": "text",
            }
        ),
        create_sse_chunk(
            {
                "error": {
                    "message": "EngineCore encountered an issue",
                    "type": "BadRequestError",
                    "code": 400,
                }
            }
        ),
        b"data: [DONE]\n\n",
    ]
    mock_response = MockResponse(200, chunks)
    mock_session = mocker.AsyncMock()
    mock_session.post = mocker.MagicMock(return_value=mock_response)

    output = await async_request_openai_chat_omni_completions(request_input, mock_session)

    assert output.success is False
    assert output.error == "EngineCore encountered an issue"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("headers", "env", "expected_duration_s"),
    [
        # Server-stated format wins over the env fallback.
        ({"X-Audio-Sample-Rate": "48000", "X-Audio-Channels": "2"}, {}, 1.0),
        ({"X-Audio-Sample-Rate": "48000", "X-Audio-Channels": "2"}, {"rate": "24000", "channels": "1"}, 1.0),
        # Older servers send no headers: the env (default 24 kHz mono) applies.
        ({}, {}, 4.0),
        ({}, {"rate": "48000", "channels": "2"}, 1.0),
    ],
)
async def test_audio_speech_stream_uses_server_pcm_format(
    mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch, headers, env, expected_duration_s
):
    from vllm_omni.metrics import definitions as defs

    for key, var in (("rate", defs.AUDIO_SAMPLE_RATE_ENV), ("channels", defs.AUDIO_CHANNELS_ENV)):
        if key in env:
            monkeypatch.setenv(var, env[key])
        else:
            monkeypatch.delenv(var, raising=False)
    request_input = RequestFuncInput(
        model="test-model",
        model_name="test-model",
        prompt="test prompt",
        api_url="http://test.com/v1/audio/speech",
        prompt_len=10,
        output_len=20,
    )
    # 1 s of 48 kHz stereo s16le = 192000 bytes.
    mock_response = MockResponse(200, [b"\x00" * 96000, b"\x00" * 96000])
    mocker.patch.object(mock_response, "headers", new=headers, create=True)
    mock_session = mocker.AsyncMock()
    mock_session.post = mocker.MagicMock(return_value=mock_response)

    output = await async_request_openai_audio_speech(request_input, mock_session)

    assert output.success is True
    assert output.audio_duration == pytest.approx(expected_duration_s)


def _pcm_s16le_sine(amplitude: float, seconds: float, sample_rate: int = 48000) -> bytes:
    import numpy as np

    t = np.arange(int(sample_rate * seconds)) / sample_rate
    return (amplitude * np.sin(2 * np.pi * 440.0 * t) * 32767.0).astype(np.int16).tobytes()


def _wav_rms(path) -> float:
    import numpy as np

    with wave.open(str(path), "rb") as wav_file:
        frames = wav_file.readframes(wav_file.getnframes())
    samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    return float(np.sqrt(np.mean(samples * samples))) if samples.size else 0.0


@pytest.mark.asyncio
async def test_audio_speech_stream_saves_wav_and_manifest(
    mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch, tmp_path
):
    import itertools

    from vllm_omni.benchmarks.patch import patch

    monkeypatch.setenv("VLLM_OMNI_BENCH_SAVE_AUDIO_DIR", str(tmp_path))
    patch._BENCH_AUDIO_SAVE_INDEX = itertools.count(1)
    request_input = RequestFuncInput(
        model="test-model",
        model_name="test-model",
        prompt="小美播报下午三点的会议",
        api_url="http://test.com/v1/audio/speech",
        prompt_len=10,
        output_len=20,
    )
    mock_response = MockResponse(
        200,
        [_pcm_s16le_sine(0.01, 0.5)],
        headers={"X-Audio-Sample-Rate": "48000", "X-Audio-Channels": "1"},
    )
    mock_session = mocker.AsyncMock()
    mock_session.post = mocker.MagicMock(return_value=mock_response)

    output = await async_request_openai_audio_speech(request_input, mock_session)

    assert output.success is True
    run_dir = Path(patch._BENCH_AUDIO_RUN_DIRS[str(tmp_path)])
    assert not list(run_dir.glob("bench_*.wav"))
    await patch._await_pending_audio_saves()
    wavs = list(run_dir.glob("bench_*.wav"))
    assert len(wavs) == 1
    with wave.open(str(wavs[0]), "rb") as wav_file:
        assert wav_file.getframerate() == 48000
        assert wav_file.getnchannels() == 1
        assert wav_file.getsampwidth() == 2
    manifest_lines = (run_dir / "manifest.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(manifest_lines) == 1
    entry = json.loads(manifest_lines[0])
    assert entry["file"] == wavs[0].name
    assert entry["prompt"] == "小美播报下午三点的会议"
    assert "小美播报下午三点的会议" in manifest_lines[0]
    assert entry["sample_rate"] == 48000
    assert entry["channels"] == 1
    assert entry["frames"] == 24000
    assert entry["duration_s"] == pytest.approx(0.5)
    assert entry["ttfp_ms"] >= 0.0
    assert entry["rtf"] >= 0.0
    assert _wav_rms(wavs[0]) == pytest.approx(0.09, abs=0.01)


@pytest.mark.asyncio
async def test_audio_speech_stream_without_save_dir_writes_nothing(
    mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch
):
    from vllm_omni.benchmarks.patch import patch

    monkeypatch.delenv("VLLM_OMNI_BENCH_SAVE_AUDIO_DIR", raising=False)
    save_spy = mocker.patch.object(patch, "_save_streamed_pcm_as_wav", wraps=patch._save_streamed_pcm_as_wav)
    request_input = RequestFuncInput(
        model="test-model",
        model_name="test-model",
        prompt="no dump without the env",
        api_url="http://test.com/v1/audio/speech",
        prompt_len=10,
        output_len=20,
    )
    mock_response = MockResponse(200, [b"\x00" * 96000])
    mock_session = mocker.AsyncMock()
    mock_session.post = mocker.MagicMock(return_value=mock_response)

    output = await async_request_openai_audio_speech(request_input, mock_session)

    assert output.success is True
    await patch._await_pending_audio_saves()
    assert save_spy.call_count == 0


@pytest.mark.asyncio
async def test_audio_speech_stream_saves_off_the_request_slot(
    mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch, tmp_path
):
    import itertools

    from vllm_omni.benchmarks.patch import patch

    monkeypatch.setenv("VLLM_OMNI_BENCH_SAVE_AUDIO_DIR", str(tmp_path))
    patch._BENCH_AUDIO_SAVE_INDEX = itertools.count(1)
    real_save = patch._save_streamed_pcm_as_wav

    def slow_save(*args, **kwargs):
        time.sleep(0.3)
        return real_save(*args, **kwargs)

    mocker.patch.object(patch, "_save_streamed_pcm_as_wav", side_effect=slow_save)
    request_input = RequestFuncInput(
        model="test-model",
        model_name="test-model",
        prompt="slot check",
        api_url="http://test.com/v1/audio/speech",
        prompt_len=10,
        output_len=20,
    )
    mock_response = MockResponse(
        200,
        [_pcm_s16le_sine(0.01, 0.5)],
        headers={"X-Audio-Sample-Rate": "48000", "X-Audio-Channels": "1"},
    )
    mock_session = mocker.AsyncMock()
    mock_session.post = mocker.MagicMock(return_value=mock_response)

    output = await async_request_openai_audio_speech(request_input, mock_session)

    assert output.success is True
    run_dir = Path(patch._BENCH_AUDIO_RUN_DIRS[str(tmp_path)])
    assert not list(run_dir.glob("bench_*.wav"))
    await patch._await_pending_audio_saves()
    assert len(list(run_dir.glob("bench_*.wav"))) == 1


def test_save_streamed_pcm_loud_clip_passes_through(tmp_path):
    from vllm_omni.benchmarks.patch import patch

    pcm = _pcm_s16le_sine(0.5, 0.1)
    path = patch._save_streamed_pcm_as_wav(
        str(tmp_path), pcm, sample_rate=48000, channels=1, sample_width=2, request_tag="req-1", prompt="loud"
    )
    assert _wav_rms(path) == pytest.approx(0.5 / (2**0.5), abs=0.01)


def test_save_streamed_pcm_quiet_clip_with_burst_peak_passes_through(tmp_path):
    import numpy as np

    from vllm_omni.benchmarks.patch import patch

    n = int(0.5 * 48000)
    samples = (np.sin(2.0 * np.pi * 220.0 * np.arange(n) / 48000) * 0.05).astype(np.float64)
    samples[12345] = 0.99
    input_rms = float(np.sqrt(np.mean(samples**2)))
    assert input_rms < 0.09
    pcm = (samples * 32767.0).astype(np.int16).tobytes()
    path = patch._save_streamed_pcm_as_wav(
        str(tmp_path), pcm, sample_rate=48000, channels=1, sample_width=2, request_tag="req-burst", prompt="burst"
    )
    assert _wav_rms(path) == pytest.approx(input_rms, abs=0.005)


def test_save_streamed_pcm_manifest_describes_exactly_one_run(tmp_path):
    from vllm_omni.benchmarks.patch import patch

    kwargs = dict(sample_rate=48000, channels=1, sample_width=2)
    patch._save_streamed_pcm_as_wav(str(tmp_path), b"\x00\x00", request_tag="a", prompt="first", **kwargs)
    patch._save_streamed_pcm_as_wav(str(tmp_path), b"\x00\x00", request_tag="b", prompt="second", **kwargs)
    manifest_path = tmp_path / "manifest.jsonl"
    lines = manifest_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2

    patch._BENCH_AUDIO_MANIFEST_OPENED.discard(str(tmp_path))
    patch._save_streamed_pcm_as_wav(str(tmp_path), b"\x00\x00", request_tag="c", prompt="new-run", **kwargs)
    lines = manifest_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["prompt"] == "new-run"


@pytest.mark.asyncio
async def test_audio_speech_stream_gets_one_folder_per_run(
    mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch, tmp_path
):
    """Two runs of different lengths sharing one save dir: each manifest describes exactly its own wav set."""
    import itertools

    monkeypatch.setenv("VLLM_OMNI_BENCH_SAVE_AUDIO_DIR", str(tmp_path))
    headers = {"X-Audio-Sample-Rate": "48000", "X-Audio-Channels": "1"}
    request_input = RequestFuncInput(
        model="test-model",
        model_name="test-model",
        prompt="run folder check",
        api_url="http://test.com/v1/audio/speech",
        prompt_len=10,
        output_len=20,
    )
    holder: dict[str, list[bytes] | None] = {"chunks": None}

    def post(**kwargs):
        return MockResponse(200, holder["chunks"], headers=headers)

    mock_session = mocker.AsyncMock()
    mock_session.post = post

    async def one_run(seconds: float) -> Path:
        patch._BENCH_AUDIO_SAVE_INDEX = itertools.count(1)
        patch._BENCH_AUDIO_MANIFEST_OPENED.clear()
        patch._BENCH_AUDIO_RUN_DIRS.clear()
        holder["chunks"] = [_pcm_s16le_sine(0.5, seconds)]
        output = await async_request_openai_audio_speech(request_input, mock_session)
        assert output.success is True
        await patch._await_pending_audio_saves()
        return Path(patch._BENCH_AUDIO_RUN_DIRS[str(tmp_path)])

    run_dir_1 = await one_run(0.5)
    run_dir_2 = await one_run(0.2)

    assert run_dir_1 != run_dir_2
    manifest_1 = json.loads((run_dir_1 / "manifest.jsonl").read_text(encoding="utf-8").strip())
    manifest_2 = json.loads((run_dir_2 / "manifest.jsonl").read_text(encoding="utf-8").strip())
    assert manifest_1["frames"] == 24000
    assert manifest_2["frames"] == 9600
    assert [p.name for p in sorted(run_dir_2.glob("bench_*.wav"))] == [manifest_2["file"]]


@pytest.mark.asyncio
@pytest.mark.parametrize("save_audio", [False, True])
@pytest.mark.parametrize("split_at", [None, 8])
async def test_audio_speech_stream_server_wav_is_handled_explicitly(
    mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch, tmp_path, split_at, save_audio
):
    """response_format=wav via --extra-body: the RIFF header must not be misread as PCM samples.

    The RIFF/"WAVE" magic spans 12 bytes, so the format probe must survive a
    transport split anywhere inside that prefix — a split right after the
    8-byte RIFF size field leaves "WAVE" in the second chunk, and probing the
    first chunk alone misses WAV detection (the 44-byte header would count as
    22 PCM frames: 12022 instead of 12000). Both chunkings and both export
    settings must agree on frames, duration, and RTF for identical arrival
    timing.
    """
    import itertools

    if save_audio:
        monkeypatch.setenv("VLLM_OMNI_BENCH_SAVE_AUDIO_DIR", str(tmp_path))
        patch._BENCH_AUDIO_SAVE_INDEX = itertools.count(1)
    else:
        monkeypatch.delenv("VLLM_OMNI_BENCH_SAVE_AUDIO_DIR", raising=False)
    request_input = RequestFuncInput(
        model="test-model",
        model_name="test-model",
        prompt="server wav check",
        api_url="http://test.com/v1/audio/speech",
        prompt_len=10,
        output_len=20,
    )
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(48000)
        wav_file.writeframes(_pcm_s16le_sine(0.5, 0.25))
    wav_bytes = buf.getvalue()
    if split_at is None:
        chunks = [wav_bytes[:64], wav_bytes[64:]]
    else:
        chunks = [wav_bytes[:split_at], wav_bytes[split_at:]]
    mock_response = MockResponse(200, chunks)
    mock_session = mocker.AsyncMock()
    mock_session.post = mocker.MagicMock(return_value=mock_response)

    output = await async_request_openai_audio_speech(request_input, mock_session)

    assert output.success is True
    assert output.audio_frames == 12000
    assert output.audio_duration == pytest.approx(0.25)
    assert output.audio_rtf == pytest.approx((output.audio_latency or 0.0) / 0.25)
    if not save_audio:
        return
    await patch._await_pending_audio_saves()
    run_dir = Path(patch._BENCH_AUDIO_RUN_DIRS[str(tmp_path)])
    wavs = list(run_dir.glob("bench_*.wav"))
    assert len(wavs) == 1
    assert wavs[0].read_bytes() == wav_bytes
    with wave.open(str(wavs[0]), "rb") as wav_file:
        assert wav_file.getnframes() == 12000
        assert wav_file.getframerate() == 48000
        assert wav_file.readframes(12000) == wav_bytes[44:]
        assert wav_file.readframes(1) == b""
    entry = json.loads((run_dir / "manifest.jsonl").read_text(encoding="utf-8").strip())
    assert entry["frames"] == 12000
    assert entry["duration_s"] == pytest.approx(0.25)


@pytest.mark.asyncio
@pytest.mark.parametrize("save_audio", [False, True])
async def test_audio_speech_stream_streaming_wav_header_uses_received_payload(
    mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch, tmp_path, save_audio
):
    """Streaming WAV: the header's 0xFFFFFFFF placeholders must not become metrics.

    The speech server streams response_format=wav with a 44-byte header that
    declares unknown lengths (0xFFFFFFFF, matching OpenAI's streaming WAV).
    getnframes() trusts the placeholder and reports 2147483647 frames —
    44739.24 s for 48 kHz mono, a near-zero RTF, and the same bogus counts in
    the export manifest, with export enabled and disabled. The frame count
    must come from the received data payload instead.
    """
    import itertools

    from vllm_omni.entrypoints.openai.audio_utils_mixin import create_wav_header

    if save_audio:
        monkeypatch.setenv("VLLM_OMNI_BENCH_SAVE_AUDIO_DIR", str(tmp_path))
        patch._BENCH_AUDIO_SAVE_INDEX = itertools.count(1)
    else:
        monkeypatch.delenv("VLLM_OMNI_BENCH_SAVE_AUDIO_DIR", raising=False)
    request_input = RequestFuncInput(
        model="test-model",
        model_name="test-model",
        prompt="streaming wav check",
        api_url="http://test.com/v1/audio/speech",
        prompt_len=10,
        output_len=20,
    )
    header = create_wav_header(48000, 1, 16)
    assert len(header) == 44
    wav_bytes = header + _pcm_s16le_sine(0.5, 0.25)
    mock_response = MockResponse(200, [wav_bytes[:8], wav_bytes[8:64], wav_bytes[64:]])
    mock_session = mocker.AsyncMock()
    mock_session.post = mocker.MagicMock(return_value=mock_response)

    output = await async_request_openai_audio_speech(request_input, mock_session)

    assert output.success is True
    assert output.audio_frames == 12000
    assert output.audio_duration == pytest.approx(0.25)
    assert output.audio_rtf == pytest.approx((output.audio_latency or 0.0) / 0.25)
    if not save_audio:
        return
    await patch._await_pending_audio_saves()
    run_dir = Path(patch._BENCH_AUDIO_RUN_DIRS[str(tmp_path)])
    wavs = list(run_dir.glob("bench_*.wav"))
    assert len(wavs) == 1
    saved = wavs[0].read_bytes()
    assert saved[44:] == wav_bytes[44:]
    assert saved[:4] == wav_bytes[:4]
    assert saved[8:12] == wav_bytes[8:12]
    assert saved[12:40] == wav_bytes[12:40]
    data_offset, _ = patch._wav_data_chunk_extent(saved)
    assert int.from_bytes(saved[4:8], "little") == len(saved) - 8
    assert int.from_bytes(saved[data_offset - 4 : data_offset], "little") == len(saved) - data_offset
    with wave.open(str(wavs[0]), "rb") as wav_file:
        assert wav_file.getnframes() == 12000
        assert wav_file.getframerate() == 48000
        assert wav_file.readframes(12000) == wav_bytes[44:]
        assert wav_file.readframes(1) == b""
    entry = json.loads((run_dir / "manifest.jsonl").read_text(encoding="utf-8").strip())
    assert entry["frames"] == 12000
    assert entry["duration_s"] == pytest.approx(0.25)


@pytest.mark.asyncio
async def test_wer_capture_on_wav_stream_passes_data_chunk_only(mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch):
    """Seed-TTS WER capture on a WAV response must not feed the header to scoring.

    The optional WER capture grabs the wire buffer, which for a server WAV
    includes the RIFF header (12,022 s16 samples instead of 12,000 on the
    44-byte fixture). Detected WAV: the normalizer receives only the data
    chunk, so the audio scored is the audio the server synthesized.
    """
    from vllm_omni.entrypoints.openai.audio_utils_mixin import create_wav_header

    monkeypatch.setenv("SEED_TTS_WER_EVAL", "1")
    request_input = MixRequestFuncInput(
        model="test-model",
        model_name="test-model",
        prompt="wer capture check",
        api_url="http://test.com/v1/audio/speech",
        prompt_len=10,
        output_len=20,
        seed_tts_row=True,
    )
    payload = _pcm_s16le_sine(0.5, 0.25)  # 12000 s16 frames
    wav_bytes = create_wav_header(48000, 1, 16) + payload
    mock_response = MockResponse(200, [wav_bytes[:8], wav_bytes[8:64], wav_bytes[64:]])
    mock_session = mocker.AsyncMock()
    mock_session.post = mocker.MagicMock(return_value=mock_response)

    seen: list[bytes] = []
    real_norm = patch._pcm_s16le_to_seed_tts_wer_bytes

    def spy(pcm_bytes, **kwargs):
        seen.append(pcm_bytes)
        return real_norm(pcm_bytes, **kwargs)

    mocker.patch.object(patch, "_pcm_s16le_to_seed_tts_wer_bytes", spy)

    output = await async_request_openai_audio_speech(request_input, mock_session)

    assert output.success is True
    assert len(seen) == 1
    assert seen[0] == payload
    assert output.tts_output_pcm_bytes  # normalized 24 kHz bytes came back


@pytest.mark.asyncio
@pytest.mark.parametrize("save_audio", [False, True])
async def test_continuity_starts_at_the_first_pcm_chunk_for_wav_streams(
    mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch, tmp_path, save_audio
):
    """Continuity measures playable PCM: the header cannot start the clock.

    A header-only chunk that arrives before any PCM must not open the
    playback window — the player has nothing to play until the first data
    byte. With the header delivered immediately and the first PCM chunk
    delayed, the fix keeps continuity clean; counting the header bytes as
    playable audio (the pre-fix behavior) books a 0.3 s underrun instead.
    """
    import itertools

    from vllm_omni.entrypoints.openai.audio_utils_mixin import create_wav_header

    if save_audio:
        monkeypatch.setenv("VLLM_OMNI_BENCH_SAVE_AUDIO_DIR", str(tmp_path))
        patch._BENCH_AUDIO_SAVE_INDEX = itertools.count(1)
    else:
        monkeypatch.delenv("VLLM_OMNI_BENCH_SAVE_AUDIO_DIR", raising=False)
    request_input = RequestFuncInput(
        model="test-model",
        model_name="test-model",
        prompt="continuity check",
        api_url="http://test.com/v1/audio/speech",
        prompt_len=10,
        output_len=20,
    )
    header = create_wav_header(48000, 1, 16)
    assert len(header) == 44
    wav_bytes = header + _pcm_s16le_sine(0.5, 0.25)
    chunks = [wav_bytes[:44], wav_bytes[44:24044], wav_bytes[24044:]]
    mock_response = MockResponse(200, chunks, delays=[0.0, 0.3, 0.0])
    mock_session = mocker.AsyncMock()
    mock_session.post = mocker.MagicMock(return_value=mock_response)

    output = await async_request_openai_audio_speech(request_input, mock_session)

    assert output.success is True
    assert output.audio_frames == 12000
    assert output.audio_duration == pytest.approx(0.25)
    assert output.audio_underrun_event_count == 0
    assert output.audio_underrun_s == pytest.approx(0.0)
    assert output.audio_continuity_ok is True
    assert 0.25 <= output.audio_ttfp <= 0.45
    if not save_audio:
        return
    await patch._await_pending_audio_saves()
    run_dir = Path(patch._BENCH_AUDIO_RUN_DIRS[str(tmp_path)])
    wavs = list(run_dir.glob("bench_*.wav"))
    assert len(wavs) == 1
    saved = wavs[0].read_bytes()
    assert saved[44:] == wav_bytes[44:]
    assert int.from_bytes(saved[4:8], "little") == len(saved) - 8


@pytest.mark.asyncio
async def test_continuity_and_ttfp_start_at_the_first_complete_frame(
    mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch
):
    """A partial PCM frame must not start the playback clock or TTFP."""
    from vllm_omni.entrypoints.openai.audio_utils_mixin import create_wav_header

    request_input = RequestFuncInput(
        model="test-model",
        model_name="test-model",
        prompt="split frame check",
        api_url="http://test.com/v1/audio/speech",
        prompt_len=10,
        output_len=20,
    )
    header = create_wav_header(48000, 1, 16)
    assert len(header) == 44
    wav_bytes = header + _pcm_s16le_sine(0.5, 0.25)
    chunks = [wav_bytes[:45], wav_bytes[45:24046], wav_bytes[24046:]]
    mock_session = mocker.AsyncMock()
    mock_session.post = mocker.MagicMock(return_value=MockResponse(200, chunks, delays=[0.0, 0.3, 0.0]))

    output = await async_request_openai_audio_speech(request_input, mock_session)

    assert output.success is True
    assert output.audio_frames == 12000
    assert output.audio_duration == pytest.approx(0.25)
    assert output.audio_underrun_event_count == 0
    assert output.audio_underrun_s == pytest.approx(0.0)
    assert output.audio_continuity_ok is True
    assert 0.25 <= output.audio_ttfp <= 0.45


@pytest.mark.asyncio
@pytest.mark.parametrize("stream_len", [44, 45])
async def test_zero_complete_frame_wav_streams_are_rejected(mocker: MockerFixture, monkeypatch, stream_len):
    """A WAV stream that ends with zero complete frames must fail."""
    from vllm_omni.entrypoints.openai.audio_utils_mixin import create_wav_header

    request_input = RequestFuncInput(
        model="test-model",
        model_name="test-model",
        prompt="zero frame check",
        api_url="http://test.com/v1/audio/speech",
        prompt_len=10,
        output_len=20,
    )
    stream = create_wav_header(48000, 1, 16) + _pcm_s16le_sine(0.5, 0.25)
    mock_session = mocker.AsyncMock()
    mock_session.post = mocker.MagicMock(return_value=MockResponse(200, [stream[:stream_len]]))

    output = await async_request_openai_audio_speech(request_input, mock_session)

    assert output.success is False
    assert "no complete PCM frame" in output.error
    assert output.audio_frames == 0


@pytest.mark.asyncio
async def test_probe_render_is_marked_in_the_export(mocker, monkeypatch, tmp_path):
    """Probe renders are saved but distinguishable from measured requests.

    With probe_request_rate enabled, the probe loop drives the same request
    handler as the measured run, so its WAV saves would land in the run
    manifest indistinguishably. Probe renders carry a "probe-health"
    request tag: the saved WAV gets a probe_ filename prefix and the
    manifest row is marked, so QA can tell measured rows from probes.
    """
    import itertools

    monkeypatch.setenv("VLLM_OMNI_BENCH_SAVE_AUDIO_DIR", str(tmp_path))
    patch._BENCH_AUDIO_SAVE_INDEX = itertools.count(1)
    request_input = RequestFuncInput(
        model="test-model",
        model_name="test-model",
        prompt="probe render",
        api_url="http://test.com/v1/audio/speech",
        prompt_len=10,
        output_len=20,
        request_id="probe-health",
    )
    request_input_mixed = RequestFuncInput(
        model="test-model",
        model_name="test-model",
        prompt="measured render",
        api_url="http://test.com/v1/audio/speech",
        prompt_len=10,
        output_len=20,
        request_id="measured-1",
    )
    for rid, req_input in (("probe-health", request_input), ("measured-1", request_input_mixed)):
        mock_session = mocker.AsyncMock()
        mock_session.post = mocker.MagicMock(
            return_value=MockResponse(
                200, [_pcm_s16le_sine(0.5, 0.25)], headers={"X-Audio-Sample-Rate": "48000", "X-Audio-Channels": "1"}
            )
        )
        req_input.request_id = rid
        out = await patch.async_request_openai_audio_speech(req_input, mock_session)
        assert out.success is True

    await patch._await_pending_audio_saves()
    run_dir = Path(patch._BENCH_AUDIO_RUN_DIRS[str(tmp_path)])
    rows = [json.loads(line) for line in (run_dir / "manifest.jsonl").read_text().splitlines() if line]
    probe_rows = [r for r in rows if r["probe"]]
    measured_rows = [r for r in rows if not r["probe"]]
    assert len(rows) == 2 and len(probe_rows) == 1 and len(measured_rows) == 1
    assert probe_rows[0]["file"].startswith("probe_")
    assert measured_rows[0]["file"].startswith("bench_")
    wavs = sorted(p.name for p in run_dir.glob("**/*.wav"))
    assert any(n.startswith("probe_") for n in wavs)
    assert any(n.startswith("bench_") for n in wavs)


@pytest.mark.asyncio
async def test_trailing_riff_metadata_chunk_is_not_playable_audio(
    mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch, tmp_path
):
    """A finalized WAV with a trailing LIST chunk must match the clean WAV."""
    import itertools

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(48000)
        wav_file.writeframes(_pcm_s16le_sine(0.5, 0.25))
    clean = buf.getvalue()
    info_payload = b"INFOIART" + b"vLLM-Omni replay"
    assert len(info_payload) % 2 == 0
    with_metadata = clean + b"LIST" + len(info_payload).to_bytes(4, "little") + info_payload
    with_metadata = with_metadata[:4] + (len(with_metadata) - 8).to_bytes(4, "little") + with_metadata[8:]

    monkeypatch.setenv("VLLM_OMNI_BENCH_SAVE_AUDIO_DIR", str(tmp_path))
    patch._BENCH_AUDIO_SAVE_INDEX = itertools.count(1)
    request_input = RequestFuncInput(
        model="test-model",
        model_name="test-model",
        prompt="trailing metadata check",
        api_url="http://test.com/v1/audio/speech",
        prompt_len=10,
        output_len=20,
    )
    results = {}
    for label, wav_bytes in (("clean", clean), ("metadata", with_metadata)):
        mock_session = mocker.AsyncMock()
        mock_session.post = mocker.MagicMock(return_value=MockResponse(200, [wav_bytes[:64], wav_bytes[64:]]))
        out = await async_request_openai_audio_speech(request_input, mock_session)
        assert out.success is True
        await patch._await_pending_audio_saves()
        run_dir = Path(patch._BENCH_AUDIO_RUN_DIRS[str(tmp_path)])
        manifest = json.loads((run_dir / "manifest.jsonl").read_text(encoding="utf-8").strip().splitlines()[-1])
        results[label] = {
            "frames": out.audio_frames,
            "duration": out.audio_duration,
            "underrun": out.audio_underrun_s,
            "continuity_ok": out.audio_continuity_ok,
            "underrun_events": out.audio_underrun_event_count,
            "manifest_frames": manifest["frames"],
        }
        patch._BENCH_AUDIO_RUN_DIRS.clear()

    assert results["clean"]["frames"] == 12000
    for key in ("frames", "duration", "underrun", "continuity_ok", "underrun_events", "manifest_frames"):
        assert results["metadata"][key] == results["clean"][key], (key, results)
    assert results["metadata"]["frames"] == 12000
    assert results["metadata"]["manifest_frames"] == 12000


@pytest.mark.asyncio
async def test_wav_with_a_trailing_partial_frame_is_rejected(mocker: MockerFixture):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(48000)
        wav_file.writeframes(_pcm_s16le_sine(0.5, 0.25))
    header = bytearray(buf.getvalue()[:44])
    header[40:44] = (5).to_bytes(4, "little")
    wav_bytes = bytes(header) + b"\x00\x01\x00\x02\x00"

    mock_session = mocker.AsyncMock()
    mock_session.post = mocker.MagicMock(return_value=MockResponse(200, [wav_bytes[:64], wav_bytes[64:]]))
    request_input = RequestFuncInput(
        model="test-model",
        model_name="test-model",
        prompt="stray byte check",
        api_url="http://test.com/v1/audio/speech",
        prompt_len=10,
        output_len=20,
    )
    output = await async_request_openai_audio_speech(request_input, mock_session)

    assert output.success is False
    assert "incomplete final PCM frame" in output.error


@pytest.mark.asyncio
async def test_export_off_wav_accounting_matches_export_on(mocker: MockerFixture, monkeypatch, tmp_path):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(48000)
        wav_file.writeframes(_pcm_s16le_sine(0.5, 0.25))
    clean = buf.getvalue()
    info_payload = b"INFOIART" + b"vLLM-Omni replay"
    assert len(info_payload) % 2 == 0
    with_metadata = clean + b"LIST" + len(info_payload).to_bytes(4, "little") + info_payload
    with_metadata = with_metadata[:4] + (len(with_metadata) - 8).to_bytes(4, "little") + with_metadata[8:]

    request_input = RequestFuncInput(
        model="test-model",
        model_name="test-model",
        prompt="export parity check",
        api_url="http://test.com/v1/audio/speech",
        prompt_len=10,
        output_len=20,
    )
    results = {}
    for label, wav_bytes in (("clean", clean), ("metadata", with_metadata)):
        for export in (False, True):
            if export:
                monkeypatch.setenv("VLLM_OMNI_BENCH_SAVE_AUDIO_DIR", str(tmp_path))
                patch._BENCH_AUDIO_SAVE_INDEX = count(1)
                patch._BENCH_AUDIO_RUN_DIRS.clear()
            else:
                monkeypatch.delenv("VLLM_OMNI_BENCH_SAVE_AUDIO_DIR", raising=False)
            mock_session = mocker.AsyncMock()
            mock_session.post = mocker.MagicMock(return_value=MockResponse(200, [wav_bytes[:64], wav_bytes[64:]]))
            out = await async_request_openai_audio_speech(request_input, mock_session)
            assert out.success is True
            if export:
                await patch._await_pending_audio_saves()
                run_dir = Path(patch._BENCH_AUDIO_RUN_DIRS[str(tmp_path)])
                manifest = json.loads((run_dir / "manifest.jsonl").read_text(encoding="utf-8").strip().splitlines()[-1])
                assert manifest["frames"] == 12000
                patch._BENCH_AUDIO_RUN_DIRS.clear()
            results[(label, export)] = (
                out.audio_frames,
                out.audio_duration,
                out.audio_underrun_s,
                out.audio_continuity_ok,
                out.audio_underrun_event_count,
                out.success,
            )
    assert results[("clean", False)] == results[("clean", True)] == (12000, 0.25, 0.0, True, 0, True)
    assert results[("metadata", False)] == results[("metadata", True)] == (12000, 0.25, 0.0, True, 0, True)


@pytest.mark.asyncio
async def test_export_off_rejects_header_only_and_partial_frame_streams(mocker: MockerFixture, monkeypatch):
    from vllm_omni.entrypoints.openai.audio_utils_mixin import create_wav_header

    monkeypatch.delenv("VLLM_OMNI_BENCH_SAVE_AUDIO_DIR", raising=False)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(48000)
        wav_file.writeframes(_pcm_s16le_sine(0.5, 0.25))
    final_wav = buf.getvalue()

    request_input = RequestFuncInput(
        model="test-model",
        model_name="test-model",
        prompt="export-off reject check",
        api_url="http://test.com/v1/audio/speech",
        prompt_len=10,
        output_len=20,
    )
    odd_declared = bytearray(final_wav[:44])
    odd_declared[40:44] = (5).to_bytes(4, "little")
    partial_frame_wav = bytes(odd_declared) + b"\x00\x01\x00\x02\x00"
    for name, wav_bytes, match in (
        ("finalized-header-only", final_wav[:44], "ended before delivering the declared data size"),
        ("finalized-one-byte", final_wav[:45], "ended before delivering the declared data size"),
        ("finalized-truncated", final_wav[:49], "ended before delivering the declared data size"),
        ("partial-frame", partial_frame_wav, "incomplete final PCM frame"),
        (
            "placeholder-header-only",
            create_wav_header(48000, 1, 16)[:44],
            "no complete PCM frame",
        ),
    ):
        mock_session = mocker.AsyncMock()
        mock_session.post = mocker.MagicMock(return_value=MockResponse(200, [wav_bytes]))
        out = await async_request_openai_audio_speech(request_input, mock_session)
        assert out.success is False, name
        assert match in out.error, name


@pytest.mark.asyncio
async def test_stream_crossing_the_capture_cap_keeps_metrics_and_skips_export(
    mocker: MockerFixture, monkeypatch, tmp_path, caplog
):
    from vllm_omni.entrypoints.openai.audio_utils_mixin import create_wav_header

    monkeypatch.setenv("VLLM_OMNI_BENCH_SAVE_AUDIO_DIR", str(tmp_path))
    patch._BENCH_AUDIO_SAVE_INDEX = count(1)
    patch._BENCH_AUDIO_RUN_DIRS.clear()
    monkeypatch.setattr(patch, "_BENCH_AUDIO_PENDING_BYTE_CAP", 1024)
    header = bytearray(create_wav_header(48000, 1, 16))
    header[40:44] = (0xFFFFFFFF).to_bytes(4, "little")
    stream = bytes(header) + _pcm_s16le_sine(0.5, 0.25)
    request_input = RequestFuncInput(
        model="test-model",
        model_name="test-model",
        prompt="capture cap check",
        api_url="http://test.com/v1/audio/speech",
        prompt_len=10,
        output_len=20,
        request_id="req-over-cap",
    )
    mock_session = mocker.AsyncMock()
    mock_session.post = mocker.MagicMock(
        return_value=MockResponse(200, [stream[:100], stream[100:24060], stream[24060:]])
    )
    with caplog.at_level("WARNING"):
        out = await async_request_openai_audio_speech(request_input, mock_session)
    assert out.success is True
    assert out.audio_frames == 12000
    assert out.audio_duration == pytest.approx(0.25)
    await patch._await_pending_audio_saves()
    assert patch._BENCH_AUDIO_PENDING_BYTES == 0
    assert list(Path(tmp_path).glob("**/*.wav")) == []
    assert "req-over-cap" in caplog.text
    assert "not exported" in caplog.text


@pytest.mark.asyncio
async def test_capture_and_pending_save_share_one_budget(mocker: MockerFixture, monkeypatch, tmp_path, caplog):
    from vllm_omni.entrypoints.openai.audio_utils_mixin import create_wav_header

    monkeypatch.setenv("VLLM_OMNI_BENCH_SAVE_AUDIO_DIR", str(tmp_path))
    patch._BENCH_AUDIO_SAVE_INDEX = count(1)
    patch._BENCH_AUDIO_RUN_DIRS.clear()
    monkeypatch.setattr(patch, "_BENCH_AUDIO_PENDING_BYTE_CAP", 1024)
    real_save = patch._save_streamed_pcm_as_wav

    def slow_save(*args, **kwargs):
        time.sleep(0.3)
        return real_save(*args, **kwargs)

    monkeypatch.setattr(patch, "_save_streamed_pcm_as_wav", slow_save)
    held = _pcm_s16le_sine(0.5, 0.008)
    patch._schedule_streamed_pcm_save(
        str(tmp_path), held, request_tag="req-held", sample_rate=48000, channels=1, sample_width=2, prompt="held"
    )
    assert patch._BENCH_AUDIO_PENDING_BYTES == len(held)
    header = bytearray(create_wav_header(48000, 1, 16))
    header[40:44] = (0xFFFFFFFF).to_bytes(4, "little")
    stream = bytes(header) + _pcm_s16le_sine(0.5, 0.25)
    request_input = RequestFuncInput(
        model="test-model",
        model_name="test-model",
        prompt="shared budget check",
        api_url="http://test.com/v1/audio/speech",
        prompt_len=10,
        output_len=20,
        request_id="req-stream",
    )
    mock_session = mocker.AsyncMock()
    mock_session.post = mocker.MagicMock(
        return_value=MockResponse(200, [stream[:520], stream[520:24060], stream[24060:]])
    )
    with caplog.at_level("WARNING"):
        out = await async_request_openai_audio_speech(request_input, mock_session)
    assert out.success is True
    assert out.audio_frames == 12000
    assert patch._BENCH_AUDIO_PENDING_BYTES == len(held)
    await patch._await_pending_audio_saves()
    assert patch._BENCH_AUDIO_PENDING_BYTES == 0
    assert "dropped" in caplog.text and "req-stream" in caplog.text
    wavs = list(Path(tmp_path).glob("**/*.wav"))
    assert len(wavs) == 1
    with wave.open(str(wavs[0]), "rb") as wav_file:
        assert wav_file.getnframes() == len(held) // 2
        assert wav_file.readframes(len(held) // 2) == held


@pytest.mark.asyncio
async def test_failed_stream_releases_its_reservation_for_the_next_export(
    mocker: MockerFixture, monkeypatch, tmp_path, caplog
):
    from vllm_omni.entrypoints.openai.audio_utils_mixin import create_wav_header

    monkeypatch.setenv("VLLM_OMNI_BENCH_SAVE_AUDIO_DIR", str(tmp_path))
    patch._BENCH_AUDIO_SAVE_INDEX = count(1)
    patch._BENCH_AUDIO_RUN_DIRS.clear()
    monkeypatch.setattr(patch, "_BENCH_AUDIO_PENDING_BYTE_CAP", 32768)
    header = bytearray(create_wav_header(48000, 1, 16))
    header[40:44] = (0xFFFFFFFF).to_bytes(4, "little")
    stream = bytes(header) + _pcm_s16le_sine(0.5, 0.25)

    class TransportResetResponse:
        def __init__(self, chunks):
            self.status, self.reason, self.headers = 200, "OK", {}
            self.content, self._chunks = self, chunks

        async def iter_any(self):
            yield self._chunks[0]
            raise RuntimeError("transport reset")

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return None

    class TransportResetSession:
        def __init__(self, chunks):
            self._chunks = chunks

        def post(self, **kw):
            return TransportResetResponse(self._chunks)

    request_input = RequestFuncInput(
        model="test-model",
        model_name="test-model",
        prompt="reservation release check",
        api_url="http://test.com/v1/audio/speech",
        prompt_len=10,
        output_len=20,
        request_id="req-reset",
    )
    out = await async_request_openai_audio_speech(request_input, TransportResetSession([stream[:520], stream[520:]]))
    assert out.success is False
    assert patch._BENCH_AUDIO_PENDING_BYTES == 0
    healthy = mocker.AsyncMock()
    healthy.post = mocker.MagicMock(return_value=MockResponse(200, [stream[:100], stream[100:24060], stream[24060:]]))
    out = await async_request_openai_audio_speech(request_input, healthy)
    assert out.success is True
    assert out.audio_frames == 12000
    await patch._await_pending_audio_saves()
    assert len(list(Path(tmp_path).glob("**/*.wav"))) == 1


@pytest.mark.asyncio
async def test_cancelling_a_stream_releases_the_budget_for_the_next_export(
    mocker: MockerFixture, monkeypatch, tmp_path
):
    from vllm_omni.entrypoints.openai.audio_utils_mixin import create_wav_header

    monkeypatch.setenv("VLLM_OMNI_BENCH_SAVE_AUDIO_DIR", str(tmp_path))
    patch._BENCH_AUDIO_SAVE_INDEX = count(1)
    patch._BENCH_AUDIO_RUN_DIRS.clear()
    monkeypatch.setattr(patch, "_BENCH_AUDIO_PENDING_BYTE_CAP", 32768)
    header = bytearray(create_wav_header(48000, 1, 16))
    header[40:44] = (0xFFFFFFFF).to_bytes(4, "little")
    stream = bytes(header) + _pcm_s16le_sine(0.5, 0.25)
    request_input = RequestFuncInput(
        model="test-model",
        model_name="test-model",
        prompt="cancellation release check",
        api_url="http://test.com/v1/audio/speech",
        prompt_len=10,
        output_len=20,
        request_id="req-cancel",
    )

    first_chunk_consumed = asyncio.Event()

    class HangingResponse:
        def __init__(self, chunks):
            self.status, self.reason, self.headers = 200, "OK", {}
            self.content, self._chunks = self, chunks

        async def iter_any(self):
            yield self._chunks[0]
            first_chunk_consumed.set()
            await asyncio.sleep(3600)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return None

    class HangingSession:
        def __init__(self, chunks):
            self._chunks = chunks

        def post(self, **kw):
            return HangingResponse(self._chunks)

    task = asyncio.create_task(
        async_request_openai_audio_speech(request_input, HangingSession([stream[:520], stream[520:]]))
    )
    try:
        await asyncio.wait_for(first_chunk_consumed.wait(), timeout=10)
        assert patch._BENCH_AUDIO_PENDING_BYTES == 520
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        assert patch._BENCH_AUDIO_PENDING_BYTES == 0
        mock_session = mocker.AsyncMock()
        mock_session.post = mocker.MagicMock(
            return_value=MockResponse(200, [stream[:100], stream[100:24060], stream[24060:]])
        )
        out = await async_request_openai_audio_speech(request_input, mock_session)
        assert out.success is True
        assert out.audio_frames == 12000
        await patch._await_pending_audio_saves()
        assert patch._BENCH_AUDIO_PENDING_BYTES == 0
        assert len(list(Path(tmp_path).glob("**/*.wav"))) == 1
    finally:
        if not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task


def test_streaming_riff_walk_matches_the_buffered_walk():
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(48000)
        wav_file.writeframes(_pcm_s16le_sine(0.5, 0.25))
    clean = buf.getvalue()
    info_payload = b"INFOIART" + b"vLLM-Omni replay"
    assert len(info_payload) % 2 == 0
    metadata = clean + b"LIST" + len(info_payload).to_bytes(4, "little") + info_payload
    metadata = metadata[:4] + (len(metadata) - 8).to_bytes(4, "little") + metadata[8:]
    placeholder = bytearray(clean[:44])
    placeholder[40:44] = (0xFFFFFFFF).to_bytes(4, "little")
    placeholder_wav = bytes(placeholder) + clean[44:] + metadata[44:]
    fixtures = (
        ("finalized", clean),
        ("finalized-with-metadata", metadata),
        ("streaming-placeholder-with-metadata", placeholder_wav),
        ("truncated-finalized", clean[:49]),
    )
    for name, stream in fixtures:
        accountant = patch._StreamingRiffAccountant()
        accountant.feed(stream)
        payload = patch._wav_data_payload(stream)
        assert accountant.data_bytes == (len(payload) if payload is not None else 0), name


@pytest.mark.asyncio
async def test_pending_save_queue_is_bounded_with_explicit_overflow(monkeypatch, tmp_path, caplog):
    monkeypatch.setenv("VLLM_OMNI_BENCH_SAVE_AUDIO_DIR", str(tmp_path))
    patch._BENCH_AUDIO_SAVE_INDEX = count(1)
    patch._BENCH_AUDIO_RUN_DIRS.clear()
    monkeypatch.setattr(patch, "_BENCH_AUDIO_PENDING_BYTE_CAP", 1024)
    real_save = patch._save_streamed_pcm_as_wav

    def slow_save(*args, **kwargs):
        time.sleep(0.3)
        return real_save(*args, **kwargs)

    monkeypatch.setattr(patch, "_save_streamed_pcm_as_wav", slow_save)
    oversized = _pcm_s16le_sine(0.5, 0.05)
    small = _pcm_s16le_sine(0.5, 0.005)
    save_kwargs = dict(sample_rate=48000, channels=1, sample_width=2, prompt="bounded")

    with caplog.at_level("WARNING"):
        patch._schedule_streamed_pcm_save(str(tmp_path), oversized, request_tag="req-1", **save_kwargs)
    assert patch._BENCH_AUDIO_PENDING_BYTES == 0
    assert len(patch._BENCH_AUDIO_SAVE_TASKS) == 0
    assert "dropped" in caplog.text and "req-1" in caplog.text
    patch._schedule_streamed_pcm_save(str(tmp_path), small, request_tag="req-2", **save_kwargs)
    assert patch._BENCH_AUDIO_PENDING_BYTES == len(small)
    assert len(patch._BENCH_AUDIO_SAVE_TASKS) == 1
    await patch._await_pending_audio_saves()
    assert patch._BENCH_AUDIO_PENDING_BYTES == 0
    assert len(list(Path(tmp_path).glob("**/*.wav"))) == 1


@pytest.mark.asyncio
async def test_unparsable_wav_header_fails_the_request(mocker: MockerFixture, monkeypatch):
    monkeypatch.delenv("VLLM_OMNI_BENCH_SAVE_AUDIO_DIR", raising=False)
    header = bytearray(64)
    header[0:4] = b"RIFF"
    header[8:12] = b"WAVE"
    header[12:16] = b"fmt "
    header[16:20] = (4).to_bytes(4, "little")

    mock_session = mocker.AsyncMock()
    mock_session.post = mocker.MagicMock(return_value=MockResponse(200, [bytes(header)]))
    request_input = RequestFuncInput(
        model="test-model",
        model_name="test-model",
        prompt="corrupt header check",
        api_url="http://test.com/v1/audio/speech",
        prompt_len=10,
        output_len=20,
    )
    out = await async_request_openai_audio_speech(request_input, mock_session)

    assert out.success is False
    assert "unparsable WAV header" in out.error


@pytest.mark.asyncio
async def test_benchmark_duration_excludes_queued_wav_saves(monkeypatch, tmp_path):
    """A slow WAV save after the last response must not count as benchmark time.

    Timing contract: benchmark_duration is recorded after the probe join and
    the pbar close — the pre-existing boundary — and before the final save
    flush, so queued export I/O never extends the measured window.
    """
    import itertools

    monkeypatch.setenv("VLLM_OMNI_BENCH_SAVE_AUDIO_DIR", str(tmp_path))
    patch._BENCH_AUDIO_SAVE_INDEX = itertools.count(1)
    patch._BENCH_AUDIO_RUN_DIRS.clear()
    real_save = patch._save_streamed_pcm_as_wav

    def slow_save(*args, **kwargs):
        time.sleep(0.4)
        return real_save(*args, **kwargs)

    monkeypatch.setattr(patch, "_save_streamed_pcm_as_wav", slow_save)

    async def request_func(request_func_input, session, pbar=None):
        run_dir = patch._resolve_audio_save_run_dir(str(tmp_path))
        patch._schedule_streamed_pcm_save(
            run_dir,
            _pcm_s16le_sine(0.01, 0.05),
            sample_rate=48000,
            channels=1,
            sample_width=2,
            request_tag=request_func_input.request_id,
            prompt="slow save",
        )
        await asyncio.sleep(0.02)
        return MixRequestFuncOutput(
            success=True, prompt_len=1, output_tokens=1, ttft=0.01, text_latency=0.02, latency=0.02
        )

    monkeypatch.setitem(patch.ASYNC_REQUEST_FUNCS, "test-slow-save", request_func)
    result = await patch.benchmark(
        task_type=patch.TaskType.GENERATION,
        endpoint_type="test-slow-save",
        api_url="http://unused/v1/audio/speech",
        base_url="http://unused",
        model_id="test-model",
        model_name="test-model",
        tokenizer=None,
        input_requests=[
            patch.SampleRequest(prompt="hello", prompt_len=1, expected_output_len=1, request_id=str(i))
            for i in range(2)
        ],
        logprobs=None,
        request_rate=float("inf"),
        burstiness=1.0,
        disable_tqdm=True,
        num_warmups=0,
        profile=False,
        selected_percentile_metrics=[],
        selected_percentiles=[],
        ignore_eos=True,
        goodput_config_dict={},
        max_concurrency=2,
        lora_modules=None,
        extra_headers=None,
        extra_body=None,
        ready_check_timeout_sec=0,
    )
    assert result["duration"] < 0.3
    run_dir = Path(patch._BENCH_AUDIO_RUN_DIRS[str(tmp_path)])
    assert len(list(run_dir.glob("bench_*.wav"))) == 2


@pytest.mark.asyncio
async def test_positive_client_text_timings_take_precedence_over_stage0(mocker: MockerFixture):
    request_input = RequestFuncInput(
        model="test-model",
        model_name="test-model",
        prompt="test prompt",
        api_url="http://test.com/v1/chat/completions",
        prompt_len=10,
        output_len=20,
    )
    chunks = [
        create_sse_chunk(
            {
                "choices": [{"delta": {"content": "A"}}],
                "modality": "text",
                "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
            }
        ),
        create_sse_chunk(
            {
                "choices": [{"delta": {"content": "B"}}],
                "modality": "text",
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
                "metrics": {
                    "stage_metrics": {
                        "0": {
                            "num_tokens_out": 2,
                            "vllm_itls_ms": [1000.0],
                            "vllm_tpot_ms": 1000.0,
                        }
                    }
                },
            }
        ),
        b"data: [DONE]\n\n",
    ]
    mock_response = MockResponse(200, chunks, delay_between_chunks=0.01)
    mock_session = mocker.AsyncMock()
    mock_session.post = mocker.MagicMock(return_value=mock_response)

    output = await async_request_openai_chat_omni_completions(request_input, mock_session)

    assert output.success is True
    assert len(output.itl) == 1
    assert 0.0 < output.itl[0] < 0.1


# ============================================================================
# output_tokens Tests
# ============================================================================


def _text(content, **extra):
    return {"choices": [{"delta": {"content": content}}], "modality": "text", **extra}


async def _run_chat(mocker: MockerFixture, payloads):
    request_input = RequestFuncInput(
        model="test-model",
        model_name="test-model",
        prompt="test prompt",
        api_url="http://test.com/v1/chat/completions",
        prompt_len=10,
        output_len=20,
    )
    session = mocker.Mock()
    session.post.return_value = MockResponse(200, [*(create_sse_chunk(p) for p in payloads), b"data: [DONE]\n\n"])
    return await async_request_openai_chat_omni_completions(request_input, session)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("payloads", "expected_tokens", "expected_text"),
    [
        ([_text("Hello"), _text(" world", metrics={"num_tokens_out": 42, "num_tokens_in": 10})], 42, "Hello world"),
        ([_text("Hello"), _text(" world")], 0, "Hello world"),
        (
            [
                _text("Hello", metrics={"num_tokens_out": 5}),
                _text(" world", metrics={"num_tokens_out": 10}),
                _text("!", metrics={"num_tokens_out": 15}),
            ],
            15,
            "Hello world!",
        ),
        (
            [
                _text("Text response"),
                {"choices": [{"delta": {"content": ""}}], "modality": "audio"},
                {"modality": "text", "metrics": {"num_tokens_out": 25, "num_tokens_in": 10}},
            ],
            25,
            None,
        ),
        ([_text("Hello"), _text(" world", metrics={"num_tokens_in": 10})], 0, None),
        (
            [
                _text(
                    "Hello",
                    metrics={"num_tokens_out": 5},
                    usage={"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18},
                )
            ],
            8,
            None,
        ),
        (
            [_text("Text response"), {"modality": "text", "metrics": {"num_tokens_out": 25, "num_tokens_in": 10}}],
            25,
            None,
        ),
    ],
    ids=[
        "assigned_with_metrics",
        "not_assigned_without_metrics",
        "assigned_multiple_metrics",
        "with_audio_and_text",
        "with_missing_num_tokens_out",
        "prefers_usage_over_metrics",
        "metrics_only_chunk_updates_output_tokens",
    ],
)
async def test_chat_output_tokens(mocker: MockerFixture, payloads, expected_tokens, expected_text):
    output = await _run_chat(mocker, payloads)

    assert output.success is True
    assert output.output_tokens == expected_tokens
    if expected_text is not None:
        assert output.generated_text == expected_text


@pytest.mark.asyncio
async def test_output_tokens_initialization():
    """Test that MixRequestFuncOutput initializes output_tokens correctly"""
    # Arrange & Act
    output = MixRequestFuncOutput()

    # Assert
    assert hasattr(output, "output_tokens"), "MixRequestFuncOutput should have output_tokens attribute"
    assert output.output_tokens == 0, "output_tokens should be initialized to 0"


# ============================================================================
# text_latency Tests
# ============================================================================


class TestTextLatencyAttribute:
    """Tests for text_latency attribute existence and assignment"""

    def test_mix_request_func_output_has_text_latency(self):
        """Test that MixRequestFuncOutput has text_latency attribute"""
        output = MixRequestFuncOutput()
        assert hasattr(output, "text_latency"), "MixRequestFuncOutput should have text_latency attribute"

    @pytest.mark.asyncio
    async def test_text_latency_updated_with_multiple_text_chunks(self, mocker: MockerFixture):
        """Test that text_latency is updated as more text chunks arrive"""
        output = await _run_chat(mocker, [_text("First"), _text(" second"), _text(" third")])

        assert output.success is True
        assert hasattr(output, "text_latency"), "Output should have text_latency attribute"
        assert output.text_latency > 0, "text_latency should accumulate"
        assert output.generated_text == "First second third"

    @pytest.mark.asyncio
    async def test_text_latency_with_only_audio_response(self, mocker: MockerFixture):
        """Test text_latency behavior when only audio is received"""
        output = await _run_chat(mocker, [{"choices": [{"delta": {"content": ""}}], "modality": "audio"}])

        assert output.success is True
        assert hasattr(output, "text_latency"), "Output should have text_latency attribute even with audio-only"
        # text_latency should either be 0 or the initial value since no text was processed
        assert output.text_latency >= 0, "text_latency should be non-negative"

    @pytest.mark.asyncio
    async def test_text_latency_not_affected_by_metrics(self, mocker: MockerFixture):
        """Test that text_latency is independent of metrics data"""
        output = await _run_chat(
            mocker, [_text("Response text"), _text("", metrics={"num_tokens_out": 100, "num_tokens_in": 20})]
        )

        assert output.success is True
        assert hasattr(output, "text_latency"), "text_latency should exist"
        assert output.text_latency > 0, "text_latency should be set for text response"
        # Verify metrics are also present
        assert output.output_tokens == 100, "metrics should not affect text_latency"

    @pytest.mark.asyncio
    async def test_text_latency_mixed_modalities(self, mocker: MockerFixture):
        """Test text_latency with mixed text and audio modalities"""
        output = await _run_chat(
            mocker,
            [_text("Text"), {"choices": [{"delta": {"content": ""}}], "modality": "audio"}, _text(" more text")],
        )

        assert output.success is True
        assert hasattr(output, "text_latency"), "text_latency should exist with mixed modalities"
        assert output.text_latency > 0, "text_latency should be set when text is present"
        assert output.generated_text == "Text more text"

    @pytest.mark.asyncio
    async def test_text_latency_value_consistency(self, mocker: MockerFixture):
        """Text latency is positive and lies between TTFT and total latency"""
        output = await _run_chat(mocker, [_text("Hello"), _text(" world")])

        assert output.success is True
        assert hasattr(output, "text_latency"), "text_latency should exist"
        assert hasattr(output, "ttft"), "ttft should exist"
        assert hasattr(output, "latency"), "latency should exist"
        # text_latency should be between ttft and total latency
        assert output.ttft <= output.text_latency <= output.latency, (
            "text_latency should be between ttft and total latency"
        )

        assert output.text_latency > 0, "text_latency should be greater than 0 for text response"


# ============================================================================
# prompt_len Tests
# ============================================================================


@pytest.mark.asyncio
async def test_skips_empty_role_chunk_for_ttft_and_itl(mocker: MockerFixture):
    """Role/empty text chunks must not count toward TTFT or ITL."""
    request_input = RequestFuncInput(
        model="test-model",
        model_name="test-model",
        prompt="test prompt",
        api_url="http://test.com/v1/chat/completions",
        prompt_len=10,
        output_len=20,
    )

    chunks = [
        create_sse_chunk(
            {
                "choices": [{"delta": {"role": "assistant", "content": ""}}],
                "modality": "text",
            }
        ),
        create_sse_chunk(
            {
                "choices": [{"delta": {"content": "Hello"}}],
                "modality": "text",
                "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
            }
        ),
        create_sse_chunk(
            {
                "choices": [{"delta": {"content": " world"}}],
                "modality": "text",
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            }
        ),
        b"data: [DONE]\n\n",
    ]

    mock_response = MockResponse(200, chunks, delay_between_chunks=0.01)
    mock_session = mocker.AsyncMock()
    mock_session.post = mocker.MagicMock(return_value=mock_response)

    output = await async_request_openai_chat_omni_completions(request_input, mock_session)

    assert output.success is True
    assert output.output_tokens == 2
    assert len(output.itl) == 1
    assert output.ttft > 0
    assert output.text_latency - output.ttft == pytest.approx(sum(output.itl), rel=1e-6, abs=1e-6)


@pytest.mark.asyncio
async def test_bundled_tokens_split_itl_from_usage(mocker: MockerFixture):
    """Multiple tokens in one SSE chunk should expand ITL via usage deltas."""
    request_input = RequestFuncInput(
        model="test-model",
        model_name="test-model",
        prompt="test prompt",
        api_url="http://test.com/v1/chat/completions",
        prompt_len=10,
        output_len=20,
    )

    chunks = [
        create_sse_chunk(
            {
                "choices": [{"delta": {"content": "A"}}],
                "modality": "text",
                "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
            }
        ),
        create_sse_chunk(
            {
                "choices": [{"delta": {"content": "BCD"}}],
                "modality": "text",
                "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
            }
        ),
        b"data: [DONE]\n\n",
    ]

    mock_response = MockResponse(200, chunks, delay_between_chunks=0.02)
    mock_session = mocker.AsyncMock()
    mock_session.post = mocker.MagicMock(return_value=mock_response)

    output = await async_request_openai_chat_omni_completions(request_input, mock_session)

    assert output.success is True
    assert output.output_tokens == 4
    assert len(output.itl) == 3
    assert output.text_latency - output.ttft == pytest.approx(sum(output.itl), rel=1e-6, abs=1e-6)


@pytest.mark.asyncio
async def test_prompt_len_assigned_from_usage(mocker: MockerFixture):
    # Arrange: request claims prompt_len=100, but server reports 4992 (multimodal).
    request_input = RequestFuncInput(
        model="test-model",
        model_name="test-model",
        prompt="test prompt",
        api_url="http://test.com/v1/chat/completions",
        prompt_len=100,
        output_len=20,
    )

    chunks = [
        create_sse_chunk(
            {
                "choices": [{"delta": {"content": "Hello"}}],
                "modality": "text",
            }
        ),
        create_sse_chunk(
            {
                "choices": [{"delta": {"content": " world"}}],
                "modality": "text",
            }
        ),
        # Final usage chunk emitted because stream_options.include_usage=True.
        create_sse_chunk(
            {
                "choices": [],
                "usage": {"prompt_tokens": 4992, "completion_tokens": 2, "total_tokens": 4994},
            }
        ),
        b"data: [DONE]\n\n",
    ]

    mock_response = MockResponse(200, chunks)
    mock_session = mocker.AsyncMock()
    mock_session.post = mocker.MagicMock(return_value=mock_response)

    # Act
    output = await async_request_openai_chat_omni_completions(request_input, mock_session)

    # Assert
    assert output.success is True
    assert output.prompt_len == 4992, (
        "prompt_len should be overridden by usage.prompt_tokens to reflect the true multimodal input token count"
    )


class TestOmniRequestTimeout:
    """``--omni-request-timeout-s`` precedence: explicit value > 900 s default."""

    _OVERRIDE = "vllm_omni.benchmarks.patch.patch._REQUEST_TIMEOUT_OVERRIDE_S"

    def test_default_timeout_is_900s_when_not_set(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(self._OVERRIDE, None)
        assert _omni_request_timeout_s() == 900.0

    def test_explicit_value_wins_over_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(self._OVERRIDE, 123.5)
        assert _omni_request_timeout_s() == 123.5

    def test_non_positive_restores_legacy_6h_cap(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(self._OVERRIDE, 0)
        assert _omni_request_timeout_s() == 6 * 60 * 60.0

    async def test_benchmark_session_uses_configured_timeout(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(self._OVERRIDE, 42.0)
        session = _build_benchmark_session(max_concurrency=8, ssl_setting=False)
        try:
            assert session.timeout.total == 42.0
            assert session.connector.limit == 8
            assert session.connector.limit_per_host == 8
        finally:
            await session.close()

    async def test_hung_server_request_times_out_as_failed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A server that accepts the request but never responds must surface as ``failed``."""

        async def handler(reader, writer):
            # Drain the request but never respond — the original hang failure mode.
            try:
                while await reader.read(4096):
                    pass
            except ConnectionResetError:
                pass
            finally:
                # Close our side of the socket: the client aborts after the
                # timeout and only sends FIN, so without writer.close() the
                # half-closed connection keeps Server.wait_closed() (which on
                # Python 3.12+ waits for every accepted connection to drop)
                # blocked forever.
                writer.close()
                try:
                    await writer.wait_closed()
                except (ConnectionResetError, BrokenPipeError):
                    pass

        monkeypatch.setattr(self._OVERRIDE, 1.0)
        server = await asyncio.start_server(handler, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        session = _build_benchmark_session(max_concurrency=1, ssl_setting=False)
        try:
            request_input = _seed_tts_request_func_input()
            request_input.api_url = f"http://127.0.0.1:{port}/v1/chat/completions"
            output = await async_request_openai_chat_omni_completions(request_input, session)
            assert output.success is False
            assert output.timed_out is True
            assert output.error
        finally:
            await session.close()
            server.close()
            await server.wait_closed()


@pytest.mark.asyncio
async def test_seed_tts_chat_streaming_wav_metrics_and_wer(
    mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm_omni.entrypoints.openai.audio_utils_mixin import create_wav_header

    monkeypatch.setenv("SEED_TTS_WER_EVAL", "1")
    request = _seed_tts_request_func_input()
    request.seed_tts_row = True
    request.capture_output_audio = True
    first = b"\x01\x00" * 240
    second = b"RIFF" + b"\x02\x00" * 358
    third = b"\x03\x00" * 120
    stream = [
        create_sse_chunk({"modality": modality, "choices": [{"delta": {"content": content}}]})
        for modality, content in [
            ("audio", base64.b64encode(create_wav_header(24000) + first).decode()),
            ("audio", ""),
            ("text", "hello"),
            ("audio", base64.b64encode(second).decode()),
            ("audio", base64.b64encode(third).decode()),
        ]
    ]
    stream.append(b"data: [DONE]\n\n")
    session = mocker.Mock()
    session.post.return_value = MockResponse(200, stream)
    now = 10.0

    async def timed_reads():
        nonlocal now
        for now, chunk in zip([10.2, 10.23, 10.25, 10.26, 10.41, 10.5], stream, strict=True):
            yield chunk

    mocker.patch.object(session.post.return_value, "iter_any", timed_reads)
    mocker.patch.object(patch, "time", SimpleNamespace(perf_counter=lambda: now))

    token = patch.CAPTURE_AUDIO_STREAM_DETAILS.set(True)
    try:
        output = await async_request_openai_chat_omni_completions(request, session)
    finally:
        patch.CAPTURE_AUDIO_STREAM_DETAILS.reset(token)

    assert output.success, output.error
    assert output.audio_ttfp == pytest.approx(0.2)
    assert output.audio_chunk_intervals_s == pytest.approx([0.06, 0.15])
    assert output.audio_frames == 720
    assert output.audio_duration == pytest.approx(0.03)
    assert output.audio_rtf == pytest.approx(0.41 / 0.03)
    assert output.audio_stream_details is not None
    assert output.audio_stream_details["chunk_sizes_bytes"] == [480, 720, 240]
    assert output.tts_output_pcm_bytes == first + second + third
    assert output.output_audio_bytes is not None
    with wave.open(io.BytesIO(output.output_audio_bytes), "rb") as wav:
        assert wav.getnframes() == 720
        assert wav.readframes(720) == first + second + third


@pytest.mark.asyncio
async def test_chat_timeout_is_structurally_marked(mocker: MockerFixture) -> None:
    session = mocker.Mock()
    session.post.side_effect = TimeoutError("request deadline expired")

    output = await async_request_openai_chat_omni_completions(_seed_tts_request_func_input(), session)

    assert output.success is False
    assert output.timed_out is True
    assert output.cancelled_after_timeout is False
    assert "TimeoutError" in output.error


@pytest.mark.asyncio
async def test_chat_aiohttp_server_timeout_is_structurally_marked(mocker: MockerFixture) -> None:
    session = mocker.Mock()
    session.post.side_effect = patch.aiohttp.ServerTimeoutError("request deadline expired")

    output = await async_request_openai_chat_omni_completions(_seed_tts_request_func_input(), session)

    assert output.success is False
    assert output.timed_out is True
    assert output.cancelled_after_timeout is False
    assert "ServerTimeoutError" in output.error


@pytest.mark.asyncio
async def test_timeout_gather_cancels_pending_tasks_and_retains_order(mocker: MockerFixture) -> None:
    pending_started = [asyncio.Event(), asyncio.Event()]
    cancellation_finished = [asyncio.Event(), asyncio.Event()]
    completed_output = MixRequestFuncOutput(success=True, prompt_len=22)
    timeout_output = MixRequestFuncOutput(success=False, prompt_len=33, timed_out=True, error="timed out")

    async def pending(index: int) -> MixRequestFuncOutput:
        pending_started[index].set()
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            cancellation_finished[index].set()

    async def completed() -> MixRequestFuncOutput:
        return completed_output

    async def timed_out() -> MixRequestFuncOutput:
        await pending_started[0].wait()
        await pending_started[1].wait()
        await asyncio.sleep(0)
        return timeout_output

    request_inputs = []
    for prompt_len in (11, 22, 33, 44):
        request = _seed_tts_request_func_input()
        request.prompt_len = prompt_len
        request_inputs.append(request)
    tasks = [
        asyncio.create_task(pending(0)),
        asyncio.create_task(completed()),
        asyncio.create_task(timed_out()),
        asyncio.create_task(pending(1)),
    ]
    pbar = mocker.Mock()

    outputs = await _gather_request_outputs(tasks, request_inputs, pbar=pbar)

    assert outputs[0].cancelled_after_timeout is True
    assert outputs[0].prompt_len == 11
    assert outputs[1] is completed_output
    assert outputs[2] is timeout_output
    assert outputs[3].cancelled_after_timeout is True
    assert outputs[3].prompt_len == 44
    assert all(event.is_set() for event in cancellation_finished)
    assert all(task.done() for task in tasks)
    assert pbar.update.call_count == 2


def test_video_rtf_prefers_generation_time_over_poll_latency():
    """RTF must not grow with client poll_interval overshoot in output.latency."""
    payload = {
        "duration_s": 2.0,
        "num_frames": 48,
        "fps": 24.0,
        "stage_durations": {"stage_0_gen_ms": 4000.0},
    }
    request_body: dict[str, object] = {}

    short_poll = MixRequestFuncOutput()
    short_poll.latency = 4.2  # ~generation + small poll overshoot
    _apply_video_metrics_from_payload(short_poll, payload, request_body)

    long_poll = MixRequestFuncOutput()
    long_poll.latency = 8.0  # same job, larger poll_interval_s overshoot
    _apply_video_metrics_from_payload(long_poll, payload, request_body)

    assert short_poll.video_generation_time_ms == pytest.approx(4000.0)
    assert long_poll.video_generation_time_ms == pytest.approx(4000.0)
    assert short_poll.video_rtf == pytest.approx(2.0)
    assert long_poll.video_rtf == pytest.approx(2.0)
    assert short_poll.video_rtf == long_poll.video_rtf


def test_video_rtf_falls_back_to_e2e_latency_without_generation_time():
    output = MixRequestFuncOutput()
    output.latency = 6.0
    _apply_video_metrics_from_payload(
        output,
        {"duration_s": 2.0, "num_frames": 48, "fps": 24.0},
        {},
    )
    assert output.video_generation_time_ms == 0.0
    assert output.video_rtf == pytest.approx(3.0)


# 1x1 PNG used as a valid b64_json image payload in edit-client tests.
_MIN_PNG_B64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [64, 1024 * 1024 + 1])
@pytest.mark.parametrize("encoding", ["base64", "BASE64"])
async def test_image_edit_data_url_is_a_file_part(size: int, encoding: str) -> None:
    """Inline images must survive the server's 1 MiB multipart text limit."""
    import aiohttp
    from starlette.datastructures import Headers, UploadFile
    from starlette.formparsers import MultiPartParser

    image_bytes = b"x" * size
    form = aiohttp.FormData()
    patch._add_image_edit_input_to_form(form, f"data:image/png;{encoding}," + base64.b64encode(image_bytes).decode())
    payload = form()
    buffer = io.BytesIO()

    class Writer:
        async def write(self, chunk: bytes) -> None:
            buffer.write(chunk)

    await payload.write(Writer())

    async def stream():
        yield buffer.getvalue()

    parsed = await MultiPartParser(Headers({"content-type": payload.content_type}), stream()).parse()
    try:
        assert "url" not in parsed
        image = parsed["image"]
        assert isinstance(image, UploadFile)
        assert image.content_type == "image/png"
        assert await image.read() == image_bytes
    finally:
        await parsed.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "references",
    [
        [f"data:image/png;base64,{_MIN_PNG_B64}"],
        ["https://example.com/a.png", f"data:image/png;base64,{_MIN_PNG_B64}"],
        [f"data:image/png;base64,{_MIN_PNG_B64}", "https://example.com/a.png"],
    ],
)
async def test_image_edits_defaults_to_non_streaming_json(mocker: MockerFixture, references: list[str]) -> None:
    """Single-stage servers reject stream=true; default path must send stream=false + JSON."""

    class MockJsonResponse:
        status = 200

        def __init__(self):
            self._payload = {
                "created": 1,
                "data": [
                    {
                        "b64_json": _MIN_PNG_B64,
                        "stage_durations": {"stage_0_gen_ms": 12.5},
                    }
                ],
            }

        async def json(self):
            return self._payload

        async def text(self):
            return json.dumps(self._payload)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

    captured_stream: list[str] = []
    captured_images: list[tuple[str, object]] = []
    import aiohttp

    real_add_field = aiohttp.FormData.add_field

    def tracking_add_field(self, name, value=None, **kwargs):
        if name == "stream":
            captured_stream.append(str(value))
        if name in {"image", "url"}:
            captured_images.append((name, value))
        return real_add_field(self, name, value, **kwargs)

    mocker.patch.object(aiohttp.FormData, "add_field", tracking_add_field)

    mock_session = mocker.AsyncMock()
    mock_session.post = mocker.MagicMock(return_value=MockJsonResponse())

    request = RequestFuncInput(
        model="single-stage-edit",
        model_name="single-stage-edit",
        prompt="make it sunny",
        api_url="http://test.com/v1/images/edits",
        prompt_len=4,
        output_len=1,
        multi_modal_content=[{"type": "image_url", "image_url": {"url": reference}} for reference in references],
        extra_body={"num_inference_steps": 4},
    )
    output = await async_request_openai_image_edits_omni(request, mock_session, pbar=None)

    assert captured_stream == ["false"]
    if any(reference.startswith("https://") for reference in references):
        assert captured_images == [("url", reference) for reference in references]
    else:
        assert captured_images == [("image", base64.b64decode(_MIN_PNG_B64))]
    assert output.success is True
    assert not output.error
    assert output.image_count == 1
    assert output.image_generation_time_ms == pytest.approx(12.5)


@pytest.mark.asyncio
async def test_image_edits_stream_true_uses_sse_path(mocker: MockerFixture) -> None:
    """Explicit stream=true keeps the multi-stage SSE client path."""
    sse_chunk = (
        b'data: {"type":"image","data":[{"b64_json":"' + _MIN_PNG_B64.encode() + b'"}]}\n\n' + b"data: [DONE]\n\n"
    )
    mock_response = MockResponse(200, [sse_chunk])
    captured_stream: list[str] = []

    import aiohttp

    real_add_field = aiohttp.FormData.add_field

    def tracking_add_field(self, name, value=None, **kwargs):
        if name == "stream":
            captured_stream.append(str(value))
        return real_add_field(self, name, value, **kwargs)

    mocker.patch.object(aiohttp.FormData, "add_field", tracking_add_field)

    mock_session = mocker.AsyncMock()
    mock_session.post = mocker.MagicMock(return_value=mock_response)

    request = RequestFuncInput(
        model="multi-stage-edit",
        model_name="multi-stage-edit",
        prompt="edit",
        api_url="http://test.com/v1/images/edits",
        prompt_len=2,
        output_len=1,
        multi_modal_content=[{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_MIN_PNG_B64}"}}],
        extra_body={"stream": True},
    )
    output = await async_request_openai_image_edits_omni(request, mock_session, pbar=None)

    assert captured_stream == ["true"]
    assert output.success is True
    assert output.image_count == 1


@pytest.mark.asyncio
async def test_image_edits_stream_error_marks_request_failed(mocker: MockerFixture) -> None:
    """HTTP 200 image-edit streams can terminate with an error event."""
    sse_chunk = (
        b'data: {"object":"image.edit.chunk","type":"ar_delta","delta":"partial"}\n\n'
        b'data: {"object":"error","error":{"message":"image generation failed",'
        b'"type":"server_error","code":500}}\n\n'
        b"data: [DONE]\n\n"
    )
    mock_response = MockResponse(200, [sse_chunk])
    mock_session = mocker.AsyncMock()
    mock_session.post = mocker.MagicMock(return_value=mock_response)

    request = RequestFuncInput(
        model="multi-stage-edit",
        model_name="multi-stage-edit",
        prompt="edit",
        api_url="http://test.com/v1/images/edits",
        prompt_len=2,
        output_len=1,
        multi_modal_content=[
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{_MIN_PNG_B64}"},
            }
        ],
        extra_body={"stream": True},
    )

    output = await async_request_openai_image_edits_omni(request, mock_session, pbar=None)

    assert output.success is False
    assert output.error == "image generation failed"
    assert output.generated_text == "partial"


@pytest.mark.asyncio
async def test_image_generations_e2el_includes_json_body_consume(mocker: MockerFixture) -> None:
    """E2EL must include body transfer/decode, not stop at HTTP headers."""

    class SlowJsonResponse:
        status = 200

        def __init__(self):
            self._payload = {
                "created": 1,
                "data": [{"b64_json": _MIN_PNG_B64, "stage_durations": {"stage_0_gen_ms": 1.0}}],
            }

        async def json(self):
            await asyncio.sleep(0.05)
            return self._payload

        async def text(self):
            return json.dumps(self._payload)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

    mock_session = mocker.AsyncMock()
    mock_session.post = mocker.MagicMock(return_value=SlowJsonResponse())
    request = RequestFuncInput(
        model="img-gen",
        model_name="img-gen",
        prompt="a cat",
        api_url="http://test.com/v1/images/generations",
        prompt_len=2,
        output_len=1,
        extra_body={},
    )
    output = await async_request_openai_image_generations_omni(request, mock_session, pbar=None)
    assert output.success is True
    assert output.latency >= 0.05


@pytest.mark.asyncio
async def test_text_only_video_request_is_sent_as_multipart_with_prompt() -> None:
    """Text-only /v1/videos posts must be multipart and carry the dataset prompt.

    MiniMax-H3 T2VA sends width, height, steps, and seed from extra_body and
    the prompt from the JSONL row. No file part is attached. SGLang create_video
    parses that form only when Content-Type contains multipart/form-data.
    """
    import aiohttp
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    prompt = "a red paper boat crossing a quiet harbor at dawn"
    extra_params = '{"task":"t2va","duration":5.0,"aspect_ratio":"16:9","audio_flow_shift":3.0}'
    captured: dict[str, object] = {}

    async def handler(request: web.Request) -> web.Response:
        captured["content_type"] = request.headers.get("Content-Type", "")
        form = await request.post()
        captured["prompt"] = form.get("prompt")
        captured["model"] = form.get("model")
        captured["size"] = form.get("size")
        captured["num_inference_steps"] = form.get("num_inference_steps")
        captured["seed"] = form.get("seed")
        captured["flow_shift"] = form.get("flow_shift")
        captured["extra_params"] = form.get("extra_params")
        return web.json_response({"id": "vid_test", "status": "completed"})

    app = web.Application()
    app.router.add_post("/v1/videos", handler)
    server = TestServer(app)
    await server.start_server()
    try:
        request = RequestFuncInput(
            model="MiniMaxAI/MiniMax-H3",
            model_name="MiniMaxAI/MiniMax-H3",
            prompt=prompt,
            api_url=str(server.make_url("/v1/videos")),
            prompt_len=10,
            output_len=1,
            extra_body={
                "width": 1344,
                "height": 768,
                "num_inference_steps": 50,
                "seed": 1101,
                "flow_shift": 12.0,
                "extra_params": extra_params,
            },
        )
        async with aiohttp.ClientSession() as session:
            output = await async_request_openai_videos_omni(request, session)
    finally:
        await server.close()

    assert output.success, output.error
    content_type = str(captured["content_type"])
    assert content_type.startswith("multipart/form-data"), content_type
    assert "boundary=" in content_type
    assert "application/x-www-form-urlencoded" not in content_type
    assert captured["prompt"] == prompt
    assert captured["model"] == "MiniMaxAI/MiniMax-H3"
    assert captured["size"] == "1344x768"
    assert captured["num_inference_steps"] == "50"
    assert captured["seed"] == "1101"
    assert captured["flow_shift"] == "12.0"
    assert captured["extra_params"] == extra_params


@pytest.mark.asyncio
async def test_sglang_minimax_h3_t2va_target_is_a_multipart_object() -> None:
    """A top-level target dict must survive multipart encoding as a JSON object.

    SGLang 1.0.0 MiniMax-H3 accepts declared extra fields on the form, including
    target, and json-decodes them. Width and height stay off the form; size is
    the only geometry transport field, and it does not replace target.
    """
    import aiohttp
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    source_extra_params = '{"task":"t2va","duration":5.0,"aspect_ratio":"16:9","audio_flow_shift":3.0}'
    target = {"short_edge": 768, "aspect_ratio": "16:9", "duration_seconds": 5.0}
    captured: dict[str, object] = {}

    async def handler(request: web.Request) -> web.Response:
        captured["content_type"] = request.headers.get("Content-Type", "")
        form = await request.post()
        captured["fields"] = {key: form.getall(key) for key in form.keys()}
        return web.json_response({"id": "vid_test", "status": "completed"})

    app = web.Application()
    app.router.add_post("/v1/videos", handler)
    server = TestServer(app)
    await server.start_server()
    try:
        request = RequestFuncInput(
            model="MiniMaxAI/MiniMax-H3",
            model_name="MiniMaxAI/MiniMax-H3",
            prompt="three cats march in playing tiny brass instruments",
            api_url=str(server.make_url("/v1/videos")),
            prompt_len=10,
            output_len=1,
            extra_body={
                "width": 1344,
                "height": 768,
                "num_inference_steps": 50,
                "seed": 1101,
                "flow_shift": 12.0,
                "extra_params": source_extra_params,
                "target": target,
                "conditions": [],
                "seconds": 5,
            },
        )
        async with aiohttp.ClientSession() as session:
            output = await async_request_openai_videos_omni(request, session)
    finally:
        await server.close()

    assert output.success, output.error
    content_type = str(captured["content_type"])
    assert content_type.startswith("multipart/form-data"), content_type
    fields = captured["fields"]
    assert isinstance(fields, dict)

    def one(name: str) -> str:
        values = fields[name]
        assert isinstance(values, list) and len(values) == 1
        value = values[0]
        assert isinstance(value, str)
        return value

    assert "width" not in fields
    assert "height" not in fields
    assert one("size") == "1344x768"
    assert one("seconds") == "5"
    assert one("num_inference_steps") == "50"
    assert one("seed") == "1101"
    assert one("flow_shift") == "12.0"
    assert one("extra_params") == source_extra_params
    assert json.loads(one("conditions")) == []
    assert json.loads(one("target")) == target
    assert "num_frames" not in fields
    assert "fps" not in fields


def test_video_local_image_reference_not_forwarded_as_raw_extra_field(tmp_path, mocker: MockerFixture) -> None:
    """Local image_reference must only be uploaded via dedicated serializer."""
    import aiohttp

    ref_path = tmp_path / "ref.png"
    ref_path.write_bytes(base64.b64decode(_MIN_PNG_B64))

    captured: list[tuple[str, object]] = []
    real_add_field = aiohttp.FormData.add_field

    def tracking_add_field(self, name, value=None, **kwargs):
        captured.append((str(name), value))
        return real_add_field(self, name, value, **kwargs)

    mocker.patch.object(aiohttp.FormData, "add_field", tracking_add_field)

    form = aiohttp.FormData()
    extra_body = {
        "num_inference_steps": 2,
        "image_reference": str(ref_path),
    }
    request_body = {"model": "vid", "prompt": "p", **extra_body}
    _add_video_extra_body_to_form(form, extra_body, request_body)
    assert _add_video_reference_to_form(form, extra_body["image_reference"]) is True

    field_names = [name for name, _ in captured]
    assert "image_reference" not in field_names
    assert field_names.count("input_reference") == 1
    # Dedicated uploader sends file bytes, not the raw local path string.
    uploaded = next(value for name, value in captured if name == "input_reference")
    assert uploaded == base64.b64decode(_MIN_PNG_B64)


@pytest.mark.parametrize(
    "reference",
    [
        {"image_url": "https://example.com/ref.png"},
        [{"image_url": "https://example.com/a.png"}, {"image_url": "https://example.com/b.png"}],
    ],
)
def test_video_structured_image_reference_serialized_to_form(reference: object, mocker: MockerFixture) -> None:
    """Object-form image_reference must be JSON-serialized, not silently dropped."""
    import aiohttp

    captured: list[tuple[str, object]] = []
    real_add_field = aiohttp.FormData.add_field

    def tracking_add_field(self, name, value=None, **kwargs):
        captured.append((str(name), value))
        return real_add_field(self, name, value, **kwargs)

    mocker.patch.object(aiohttp.FormData, "add_field", tracking_add_field)

    form = aiohttp.FormData()
    extra_body = {"image_reference": reference}
    request_body = {"model": "vid", "prompt": "p", **extra_body}
    _add_video_extra_body_to_form(form, extra_body, request_body)
    assert _add_video_reference_to_form(form, reference) is True

    field_names = [name for name, _ in captured]
    # Reserved key must not be double-forwarded as a generic extra field;
    # exactly one dedicated image_reference field.
    assert field_names.count("image_reference") == 1
    assert "input_reference" not in field_names
    payload = next(value for name, value in captured if name == "image_reference")
    assert isinstance(payload, (str, bytes, bytearray))
    assert json.loads(payload) == reference


def test_video_file_id_reference_is_rejected() -> None:
    """file_id is unsupported on the server and must not be sent as image_reference."""
    import aiohttp

    form = aiohttp.FormData()
    with pytest.raises(ValueError, match="file_id is not supported yet"):
        _add_video_reference_to_form(form, {"file_id": "file-abc"})
    with pytest.raises(ValueError, match="file_id is not supported yet"):
        _add_video_reference_to_form(form, [{"image_url": "https://example.com/a.png"}, {"file_id": "file-xyz"}])
    with pytest.raises(ValueError, match="file_id is not supported yet"):
        _add_combined_video_form_references(form, None, {"video_reference": {"file_id": "file-vid"}})


def test_image_reference_urls_from_random_mm_content(mocker: MockerFixture) -> None:
    """random-mm image_url parts keep an explicit image_reference type."""
    import aiohttp

    content = [
        {
            "type": "image_url",
            "image_url": {"url": "https://example.com/ref.png"},
        },
        {
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{_MIN_PNG_B64}"},
        },
    ]
    refs = list(_iter_image_reference_inputs(content))
    assert refs == [
        {"image_url": "https://example.com/ref.png"},
        {"image_url": f"data:image/png;base64,{_MIN_PNG_B64}"},
    ]

    captured: list[tuple[str, object]] = []
    real_add_field = aiohttp.FormData.add_field

    def tracking_add_field(self, name, value=None, **kwargs):
        captured.append((str(name), value))
        return real_add_field(self, name, value, **kwargs)

    mocker.patch.object(aiohttp.FormData, "add_field", tracking_add_field)
    form = aiohttp.FormData()
    assert _add_video_reference_to_form(form, refs[0]) is True
    assert _add_video_reference_to_form(form, refs[1]) is True

    field_names = [name for name, _ in captured]
    assert field_names.count("image_reference") == 2
    assert "video_reference" not in field_names
    payloads = []
    for name, value in captured:
        if name != "image_reference":
            continue
        assert isinstance(value, (str, bytes, bytearray))
        payloads.append(json.loads(value))
    assert payloads == refs


def test_video_reference_urls_from_random_mm_content(mocker: MockerFixture) -> None:
    """random-mm data:video_url parts stay on video_reference."""
    import aiohttp

    content = [
        {
            "type": "video_url",
            "video_url": {"url": "data:video/mp4;base64,AAAA"},
        }
    ]
    refs = list(_iter_video_reference_inputs(content))
    assert refs == [{"video_url": "data:video/mp4;base64,AAAA"}]

    captured: list[tuple[str, object]] = []
    real_add_field = aiohttp.FormData.add_field

    def tracking_add_field(self, name, value=None, **kwargs):
        captured.append((str(name), value))
        return real_add_field(self, name, value, **kwargs)

    mocker.patch.object(aiohttp.FormData, "add_field", tracking_add_field)
    form = aiohttp.FormData()
    assert _add_video_reference_to_form(form, refs[0]) is True

    field_names = [name for name, _ in captured]
    assert field_names.count("video_reference") == 1
    assert "input_references" not in field_names
    assert "input_reference" not in field_names
    assert "image_reference" not in field_names
    payload = next(value for name, value in captured if name == "video_reference")
    assert isinstance(payload, (str, bytes, bytearray))
    assert json.loads(payload) == {"video_url": "data:video/mp4;base64,AAAA"}


def test_video_reference_https_url_from_random_mm_content(mocker: MockerFixture) -> None:
    """HTTP(S) video_url parts must stay on video_reference, not image_reference."""
    import aiohttp

    content = [
        {
            "type": "video_url",
            "video_url": {"url": "https://example.com/ref.mp4"},
        }
    ]
    refs = list(_iter_video_reference_inputs(content))
    assert refs == [{"video_url": "https://example.com/ref.mp4"}]

    captured: list[tuple[str, object]] = []
    real_add_field = aiohttp.FormData.add_field

    def tracking_add_field(self, name, value=None, **kwargs):
        captured.append((str(name), value))
        return real_add_field(self, name, value, **kwargs)

    mocker.patch.object(aiohttp.FormData, "add_field", tracking_add_field)
    form = aiohttp.FormData()
    assert _add_video_reference_to_form(form, refs[0]) is True

    field_names = [name for name, _ in captured]
    assert field_names.count("video_reference") == 1
    assert "image_reference" not in field_names
    assert "input_references" not in field_names
    payload = next(value for name, value in captured if name == "video_reference")
    assert isinstance(payload, (str, bytes, bytearray))
    assert json.loads(payload) == {"video_url": "https://example.com/ref.mp4"}


@pytest.mark.parametrize(
    ("reference", "field_name", "expected"),
    [
        ("data:image/png;base64,AAAA", "image_reference", {"image_url": "data:image/png;base64,AAAA"}),
        ("data:video/mp4;base64,AAAA", "video_reference", {"video_url": "data:video/mp4;base64,AAAA"}),
        ("https://example.com/ref.png", "image_reference", {"image_url": "https://example.com/ref.png"}),
        ("https://example.com/ref.mp4", "video_reference", {"video_url": "https://example.com/ref.mp4"}),
    ],
)
def test_bare_reference_string_uses_matching_json_field(
    reference: str,
    field_name: str,
    expected: dict[str, str],
    mocker: MockerFixture,
) -> None:
    """Image and video URLs use matching JSON fields; neither is a file upload."""
    import aiohttp

    captured: list[tuple[str, object]] = []
    real_add_field = aiohttp.FormData.add_field

    def tracking_add_field(self, name, value=None, **kwargs):
        captured.append((str(name), value))
        return real_add_field(self, name, value, **kwargs)

    mocker.patch.object(aiohttp.FormData, "add_field", tracking_add_field)
    assert _add_video_reference_to_form(aiohttp.FormData(), reference) is True
    assert [name for name, _ in captured] == [field_name]
    payload = captured[0][1]
    assert isinstance(payload, (str, bytes, bytearray))
    assert json.loads(payload) == expected


def test_bare_video_string_is_not_collected_as_image() -> None:
    content = ["https://example.com/ref.mp4", "data:video/mp4;base64,AAAA"]
    assert list(_iter_image_reference_inputs(content)) == []
    assert list(_iter_video_reference_inputs(content)) == [
        {"video_url": "https://example.com/ref.mp4"},
        {"video_url": "data:video/mp4;base64,AAAA"},
    ]


def test_bare_http_without_media_extension_is_rejected() -> None:
    import aiohttp

    with pytest.raises(ValueError, match="image or video extension"):
        _add_video_reference_to_form(aiohttp.FormData(), "https://example.com/ref")


def test_image_and_inline_video_use_combined_reference_fields(mocker: MockerFixture) -> None:
    """Image plus data:video must be image_reference + video_reference, not input_references."""
    import aiohttp

    content = [
        {"type": "image_url", "image_url": {"url": "https://example.com/ref.png"}},
        {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}},
    ]
    captured: list[tuple[str, object]] = []
    real_add_field = aiohttp.FormData.add_field

    def tracking_add_field(self, name, value=None, **kwargs):
        captured.append((str(name), value))
        return real_add_field(self, name, value, **kwargs)

    mocker.patch.object(aiohttp.FormData, "add_field", tracking_add_field)
    form = aiohttp.FormData()
    _add_combined_video_form_references(form, content)

    field_names = [name for name, _ in captured]
    assert field_names.count("image_reference") == 1
    assert field_names.count("video_reference") == 1
    assert "input_references" not in field_names
    assert "input_reference" not in field_names
    image_payload = next(value for name, value in captured if name == "image_reference")
    video_payload = next(value for name, value in captured if name == "video_reference")
    assert isinstance(image_payload, (str, bytes, bytearray))
    assert isinstance(video_payload, (str, bytes, bytearray))
    assert json.loads(image_payload) == {"image_url": "https://example.com/ref.png"}
    assert json.loads(video_payload) == {"video_url": "data:video/mp4;base64,AAAA"}


def test_single_inline_image_can_use_native_video_file_upload(mocker: MockerFixture) -> None:
    import aiohttp

    form = aiohttp.FormData()
    add_field = mocker.spy(form, "add_field")
    content = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAEC"}}]
    extra_body = {"upload_inline_image": True}
    _add_video_extra_body_to_form(form, extra_body, extra_body)
    _add_combined_video_form_references(form, content, extra_body)

    add_field.assert_called_once_with(
        "input_reference", b"\x00\x01\x02", filename="benchmark-reference.png", content_type="image/png"
    )


def test_image_url_and_bare_data_video_string_use_json_fields(mocker: MockerFixture) -> None:
    """Image URL plus a bare data:video string must not upload input_references."""
    import aiohttp

    content = [{"type": "image_url", "image_url": {"url": "https://example.com/ref.png"}}]
    extra_body = {"video_reference": "data:video/mp4;base64,AAAA"}
    captured: list[tuple[str, object]] = []
    real_add_field = aiohttp.FormData.add_field

    def tracking_add_field(self, name, value=None, **kwargs):
        captured.append((str(name), value))
        return real_add_field(self, name, value, **kwargs)

    mocker.patch.object(aiohttp.FormData, "add_field", tracking_add_field)
    form = aiohttp.FormData()
    _add_combined_video_form_references(form, content, extra_body)

    field_names = [name for name, _ in captured]
    assert field_names.count("image_reference") == 1
    assert field_names.count("video_reference") == 1
    assert "input_references" not in field_names
    assert "input_reference" not in field_names
    image_payload = next(value for name, value in captured if name == "image_reference")
    video_payload = next(value for name, value in captured if name == "video_reference")
    assert isinstance(image_payload, (str, bytes, bytearray))
    assert isinstance(video_payload, (str, bytes, bytearray))
    assert json.loads(image_payload) == {"image_url": "https://example.com/ref.png"}
    assert json.loads(video_payload) == {"video_url": "data:video/mp4;base64,AAAA"}

    captured.clear()
    assert _add_video_reference_to_form(form, "data:video/mp4;base64,AAAA") is True
    assert [name for name, _ in captured] == ["video_reference"]


def _oversized_data_video_url() -> str:
    """data:video whose JSON text part is larger than 1MB."""
    return "data:video/mp4;base64," + ("A" * (1024 * 1024))


def test_oversized_data_video_uploads_as_input_references(mocker: MockerFixture) -> None:
    """A lone data:video over the 1MB text limit is uploaded, not sent as JSON."""
    import aiohttp

    video_url = _oversized_data_video_url()
    captured: list[tuple[str, object]] = []
    real_add_field = aiohttp.FormData.add_field

    def tracking_add_field(self, name, value=None, **kwargs):
        captured.append((str(name), value))
        return real_add_field(self, name, value, **kwargs)

    mocker.patch.object(aiohttp.FormData, "add_field", tracking_add_field)
    assert _add_video_reference_to_form(aiohttp.FormData(), {"video_url": video_url}) is True
    uploaded = next(value for name, value in captured if name == "input_references")
    assert uploaded == base64.b64decode("A" * (1024 * 1024))
    field_names = [name for name, _ in captured]
    assert "video_reference" not in field_names
    assert "image_reference" not in field_names


def test_oversized_data_video_with_image_stays_json(mocker: MockerFixture) -> None:
    """input_references cannot be combined with image_reference, even for a large video."""
    import aiohttp

    content = [{"type": "image_url", "image_url": {"url": "https://example.com/ref.png"}}]
    extra_body = {"video_reference": _oversized_data_video_url()}
    captured: list[tuple[str, object]] = []
    real_add_field = aiohttp.FormData.add_field

    def tracking_add_field(self, name, value=None, **kwargs):
        captured.append((str(name), value))
        return real_add_field(self, name, value, **kwargs)

    mocker.patch.object(aiohttp.FormData, "add_field", tracking_add_field)
    _add_combined_video_form_references(aiohttp.FormData(), content, extra_body)
    field_names = [name for name, _ in captured]
    assert "image_reference" in field_names
    assert "video_reference" in field_names
    assert "input_references" not in field_names


def test_image_upload_bytes_and_structured_video_use_json_fields(mocker: MockerFixture) -> None:
    """Image upload bytes plus a video URL must not use singular input_reference."""
    import aiohttp

    image_bytes = base64.b64decode(_MIN_PNG_B64)
    extra_body = {
        "image_reference": {"bytes": image_bytes, "content_type": "image/png"},
        "video_reference": {"video_url": "https://example.com/ref.mp4"},
    }
    captured: list[tuple[str, object]] = []
    real_add_field = aiohttp.FormData.add_field

    def tracking_add_field(self, name, value=None, **kwargs):
        captured.append((str(name), value))
        return real_add_field(self, name, value, **kwargs)

    mocker.patch.object(aiohttp.FormData, "add_field", tracking_add_field)
    form = aiohttp.FormData()
    _add_combined_video_form_references(form, None, extra_body)

    field_names = [name for name, _ in captured]
    assert field_names.count("image_reference") == 1
    assert field_names.count("video_reference") == 1
    assert "input_reference" not in field_names
    assert "input_references" not in field_names
    image_payload = next(value for name, value in captured if name == "image_reference")
    video_payload = next(value for name, value in captured if name == "video_reference")
    assert isinstance(image_payload, (str, bytes, bytearray))
    assert isinstance(video_payload, (str, bytes, bytearray))
    assert json.loads(image_payload) == {"image_url": f"data:image/png;base64,{_MIN_PNG_B64}"}
    assert json.loads(video_payload) == {"video_url": "https://example.com/ref.mp4"}


def test_video_unsupported_image_reference_raises() -> None:
    import aiohttp

    form = aiohttp.FormData()
    with pytest.raises(ValueError, match="Unsupported reference"):
        _add_video_reference_to_form(form, {"not_a_supported_key": "x"})
    with pytest.raises(ValueError, match="Unsupported reference"):
        _add_video_reference_to_form(form, "/tmp/does-not-exist-ref.png")


def test_extract_stage_durations_from_video_and_image_shapes() -> None:
    video_payload = {
        "stage_durations": {
            "diffuse": 1.5,
            "text_encoder.forward": 0.2,
            "vae.decode": 0.1,
            "stage_0_gen_ms": 4000.0,
        }
    }
    assert _extract_stage_durations_from_payload(video_payload) == video_payload["stage_durations"]

    image_stage_durations = {
        "diffuse": 2.0,
        "vae.decode": 0.3,
    }
    image_payload = {
        "metrics": {"stage_durations": image_stage_durations},
        "data": [{"b64_json": "x"}],
    }
    assert _extract_stage_durations_from_payload(image_payload) == image_stage_durations


def test_video_metrics_persist_full_stage_durations() -> None:
    output = MixRequestFuncOutput()
    output.latency = 4.2
    stage_durations = {
        "diffuse": 1.5,
        "vae.decode": 0.25,
        "stage_0_gen_ms": 4000.0,
    }
    payload = {
        "duration_s": 2.0,
        "num_frames": 48,
        "fps": 24.0,
        "stage_durations": stage_durations,
    }
    _apply_video_metrics_from_payload(output, payload, {})
    assert output.stage_durations == stage_durations
    assert output.video_generation_time_ms == pytest.approx(4000.0)


def test_image_metrics_persist_stage_durations_from_metrics() -> None:
    output = MixRequestFuncOutput()
    stage_durations = {
        "diffuse": 1.1,
        "text_encoder.forward": 0.4,
        "vae.decode": 0.2,
    }
    payload = {
        "created": 1,
        "data": [{"b64_json": _MIN_PNG_B64}],
        "metrics": {"stage_durations": stage_durations},
    }
    assert _apply_image_metrics_from_payload(output, payload) == 1
    assert output.stage_durations == stage_durations


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])


def test_get_samples_forwards_upstream_multimodal_backends_kwarg(mocker: MockerFixture) -> None:
    """The patched ``datasets.get_samples`` must stay call-compatible upstream.

    Upstream ``vllm.benchmarks.datasets.get_samples`` takes a keyword-only
    ``multimodal_backends`` (``vllm/benchmarks/throughput.py`` passes it) and
    ``patch.py`` rebinds that symbol module-wide, so a non-omni request must
    forward the keyword to the original implementation instead of raising
    ``TypeError`` or silently dropping it.
    """
    calls: list[tuple[Namespace, object, dict]] = []

    def fake_get_samples_old(args, tokenizer, **kwargs):
        calls.append((args, tokenizer, kwargs))
        return ["delegated"]

    mocker.patch.object(patch, "get_samples_old", fake_get_samples_old)

    args = Namespace(
        dataset_name="random",
        backend="vllm-chat",
        dataset_path=None,
        hf_name=None,
    )
    sentinel = object()
    mm_backends = ("openai-chat", "openai-audio")

    assert patch.get_samples(args, sentinel, multimodal_backends=mm_backends) == ["delegated"]
    assert calls == [(args, sentinel, {"multimodal_backends": mm_backends})]
    # No upstream kwargs: unchanged legacy delegate call.
    assert patch.get_samples(args, sentinel) == ["delegated"]
    assert calls[-1] == (args, sentinel, {})


@pytest.mark.asyncio
async def test_benchmark_preserves_stage_metrics_request_order_and_missing_snapshots(monkeypatch):
    """Persist ordered compact snapshots and summarize measured internal chunk intervals."""
    second_finished = asyncio.Event()
    completion_order = []
    # Request 1 carries the empty dict that openai-chat-omni initializes before any SSE merge.
    snapshots = [
        {
            "0": {"output_unit_type": "text", "inter_output_latencies_ms": [999.0]},
            "1": {
                "num_tokens_out": 1536,
                "finish_reason": "length",
                "vllm_itls_ms": [8.0, 9.0],
                "output_unit_type": "stream",
                "inter_output_latencies_ms": [10.0, 20.0],
            },
        },
        {},
        {
            "1": {
                "num_tokens_out": 486,
                "finish_reason": "stop",
                "output_unit_type": "stream",
                "inter_output_latencies_ms": [30.0, float("inf")],
            },
            "2": {"audio_frames": 24000, "audio_duration_s": 1.0},
        },
    ]
    expected = [
        {"1": {"num_tokens_out": 1536, "finish_reason": "length"}},
        None,
        {"1": {"num_tokens_out": 486, "finish_reason": "stop"}, "2": {"audio_frames": 24000, "audio_duration_s": 1.0}},
    ]

    async def request_func(request_func_input, session, pbar=None):
        request_id = request_func_input.request_id
        if not request_id:
            return MixRequestFuncOutput(success=True, stage_metrics={"1": {"num_tokens_out": 999}})
        index = int(request_id)
        if index == 0:
            await second_finished.wait()
        elif index == 1:
            second_finished.set()
        completion_order.append(index)
        return MixRequestFuncOutput(
            success=index != 1,
            audio_ttfp=(0.0, 0.1, 0.4)[index],
            stage_metrics=snapshots[index],
            prompt_len=1,
            output_tokens=900,
            ttft=0.01,
            text_latency=0.1,
            latency=0.1,
        )

    monkeypatch.setitem(patch.ASYNC_REQUEST_FUNCS, "test-stage-metrics", request_func)
    result = await patch.benchmark(
        task_type=patch.TaskType.GENERATION,
        endpoint_type="test-stage-metrics",
        api_url="http://unused/v1/chat/completions",
        base_url="http://unused",
        model_id="test-model",
        model_name="test-model",
        tokenizer=None,
        input_requests=[
            patch.SampleRequest(prompt="hello", prompt_len=1, expected_output_len=900, request_id=str(i))
            for i in range(3)
        ],
        logprobs=None,
        request_rate=float("inf"),
        burstiness=1.0,
        disable_tqdm=True,
        num_warmups=2,
        profile=False,
        selected_percentile_metrics=["icl"],
        selected_percentiles=[95.0],
        ignore_eos=True,
        goodput_config_dict={},
        max_concurrency=3,
        lora_modules=None,
        extra_headers=None,
        extra_body={"return_stage_metrics": True},
        ready_check_timeout_sec=0,
    )
    assert completion_order.index(1) < completion_order.index(0)
    assert result["request_audio_ttfp_s"] == [None, None, 0.4]
    assert result["request_stage_metrics"] == expected
    assert result["stage_icl_ms"] == {"1": {"count": 3, "mean": 20.0, "median": 20.0, "p95": 29.0}}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("endpoint_type", "speech_extra"),
    [("openai-chat-omni", None), ("openai-chat-omni", {"ref_audio": "x"}), ("openai-audio-speech", {"ref_audio": "x"})],
)
@pytest.mark.parametrize("isolate", [False, True])
async def test_benchmark_warmups_do_not_seed_prefix_cache(monkeypatch, endpoint_type, speech_extra, isolate):
    """The ready check and each warmup carry a private cache_salt; measured requests and dataset fields are unchanged."""
    sent = []
    if isolate and endpoint_type not in patch.CACHE_SALT_BACKENDS:
        pytest.skip("This backend does not accept cache_salt")
    monkeypatch.setattr(patch, "_ISOLATE_PREFIX_CACHE", isolate)

    async def request_func(request_func_input, session, pbar=None):
        sent.append((request_func_input.request_id, request_func_input.extra_body or {}))
        return MixRequestFuncOutput(
            success=True, prompt_len=1, output_tokens=1, ttft=0.01, text_latency=0.1, latency=0.1
        )

    monkeypatch.setitem(patch.ASYNC_REQUEST_FUNCS, endpoint_type, request_func)
    extra_body = {"return_stage_metrics": True}
    await patch.benchmark(
        task_type=patch.TaskType.GENERATION,
        endpoint_type=endpoint_type,
        api_url="http://unused/v1/unused",
        base_url="http://unused",
        model_id="test-model",
        model_name="test-model",
        tokenizer=None,
        input_requests=[
            SeedTTSSampleRequest(
                prompt="hello",
                prompt_len=1,
                expected_output_len=1,
                request_id=str(i),
                seed_tts_speech_extra=speech_extra,
            )
            for i in range(2)
        ],
        logprobs=None,
        request_rate=float("inf"),
        burstiness=1.0,
        disable_tqdm=True,
        num_warmups=3,
        profile=False,
        selected_percentile_metrics=[],
        selected_percentiles=[],
        ignore_eos=True,
        goodput_config_dict={},
        max_concurrency=2,
        lora_modules=None,
        extra_headers=None,
        extra_body=extra_body,
        ready_check_timeout_sec=5,
    )
    assert extra_body == {"return_stage_metrics": True}
    warmup_salts = [body.get("cache_salt") for request_id, body in sent if not request_id]
    measured = [body for request_id, body in sent if request_id]
    assert len(warmup_salts) == 4 and len(measured) == 2
    if isolate:
        salts = {body["cache_salt"] for body in measured}
        assert len(salts) == 1
        assert salts.isdisjoint(warmup_salts)
    else:
        assert all("cache_salt" not in body for body in measured)
    if speech_extra:
        assert all(body["ref_audio"] == "x" for _, body in sent)
    if endpoint_type in patch.CACHE_SALT_BACKENDS:
        assert all(warmup_salts) and len(set(warmup_salts)) == 4
    else:
        assert warmup_salts == [None] * 4


@pytest.mark.parametrize("snapshot", [None, {}, "not-a-dict", {"0": {"vllm_itls_ms": [1.0, 2.0]}}])
def test_compact_request_stage_metrics_drops_empty_snapshots(snapshot):
    """Empty chat-omni snapshots must not make every result persist request_stage_metrics."""
    assert patch._compact_request_stage_metrics(snapshot) is None


def test_compact_request_stage_metrics_keeps_bounded_latency_diagnostics():
    snapshot = {
        "2": {
            "num_tokens_out": 512,
            "stage_gen_time_ms": 9000.0,
            "rx_transfer_bytes": 2048,
            "rx_decode_time_ms": 3.0,
            "rx_in_flight_time_ms": 4.0,
            "scheduler_queue_wait_ms": 5.0,
            "vllm_queued_ms": 6.0,
            "vllm_prefill_ms": 7.0,
            "vllm_decode_ms": 8000.0,
            "vllm_num_preemptions": 1,
            "orchestrator_dispatch_wait_ms": 8.0,
            "orchestrator_dispatch_wait_max_ms": 3.0,
            "orchestrator_dispatch_batches": 4,
            "pipeline_timings": {"queue_wait_ms": 9.0},
            "orchestrator_snapshot": {"dispatch_queue_high_water": 2},
            "vllm_itls_ms": [1.0, 2.0],
        }
    }

    compacted = patch._compact_request_stage_metrics(snapshot)

    assert compacted == {
        "2": {
            "num_tokens_out": 512,
            "stage_gen_time_ms": 9000.0,
            "rx_transfer_bytes": 2048,
            "rx_decode_time_ms": 3.0,
            "rx_in_flight_time_ms": 4.0,
            "scheduler_queue_wait_ms": 5.0,
            "vllm_queued_ms": 6.0,
            "vllm_prefill_ms": 7.0,
            "vllm_decode_ms": 8000.0,
            "vllm_num_preemptions": 1,
            "orchestrator_dispatch_wait_ms": 8.0,
            "orchestrator_dispatch_wait_max_ms": 3.0,
            "orchestrator_dispatch_batches": 4,
            "pipeline_timings": {"queue_wait_ms": 9.0},
            "orchestrator_snapshot": {"dispatch_queue_high_water": 2},
        }
    }


# --------------------------------------------------------------------------- #
# Server-side session stats in the Seed-TTS probe (RFC #8325)                 #
# --------------------------------------------------------------------------- #


def _stats_turn(response_id: str, *, final: bool = True) -> dict:
    return {
        "response_ids": [response_id],
        "final": final,
        "status": "done",
        "chunks": [
            {"submitted_ns": 0, "done_ns": 20_000_000, "stage_work": [{"stage_id": 0, "spans": [[0, 10_000_000]]}]}
        ],
        "audio": [{"duration_ms": 100.0}],
    }


class _StatsClient:
    """Answers ``get_session_stats`` from a script of replies, exceptions or delays."""

    def __init__(self, replies):
        self.session_info = {"capabilities": {"supports_session_stats": True}}
        self.replies = list(replies)
        self.timeouts: list[float] = []

    async def get_session_stats(self, *, timeout_s: float):
        self.timeouts.append(timeout_s)
        reply = self.replies.pop(0) if self.replies else {"turns": [_stats_turn("r1", final=False)]}
        if isinstance(reply, BaseException):
            raise reply
        if isinstance(reply, float):
            # Like the real client: a reply slower than the timeout is a timeout.
            await asyncio.sleep(min(reply, timeout_s))
            if reply > timeout_s:
                raise asyncio.TimeoutError("timed out waiting for session.stats")
            return {"turns": [_stats_turn("r1", final=False)]}
        return reply


def _probe(client) -> patch._RealtimeTTSProbe:
    probe = patch._RealtimeTTSProbe("ws://unused")
    probe._client = client
    return probe


@pytest.mark.asyncio
async def test_turn_session_stats_polls_until_final_and_reports_the_stages() -> None:
    client = _StatsClient([{"turns": [_stats_turn("r1", final=False)]}, {"turns": [_stats_turn("r1")]}])
    stats = await _probe(client).turn_session_stats("r1", timeout_s=2.0)
    assert stats["server_stats_final"] is True
    assert stats["busy_rtf"] == 0.1
    assert stats["server_stage_ids"] == [0]


@pytest.mark.asyncio
async def test_turn_session_stats_stops_without_numbers_when_a_stage_reported_no_work() -> None:
    reply = {"stages": [{"stage_id": stage_id} for stage_id in (0, 1, 2)], "turns": [_stats_turn("r1")]}
    client = _StatsClient([reply])
    stats = await _probe(client).turn_session_stats("r1", timeout_s=2.0)
    assert (stats["server_stats_final"], stats["busy_rtf"]) == (False, None)
    assert stats["server_missing_stage_ids"] == [1, 2]
    # The turn is already final, so polling stops at once.
    assert len(client.timeouts) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        asyncio.TimeoutError("no reply"),
        DuplexSessionClosedError("closed"),
        DuplexProtocolError("stats disabled", code="session_stats_disabled"),
    ],
)
async def test_a_failed_stats_query_leaves_the_turn_without_server_numbers(failure: Exception) -> None:
    stats = await _probe(_StatsClient([failure])).turn_session_stats("r1", timeout_s=2.0)
    assert stats["server_stats_final"] is False
    assert stats["busy_rtf"] is None


@pytest.mark.asyncio
async def test_a_late_non_final_reply_stops_at_the_overall_deadline() -> None:
    client = _StatsClient([0.15, 0.15, 0.15])
    started = time.monotonic()
    stats = await _probe(client).turn_session_stats("r1", timeout_s=0.3)
    elapsed = time.monotonic() - started
    assert stats["server_stats_final"] is False
    assert elapsed < 0.45
    # Each query gets only the time left, never a fresh full timeout.
    assert client.timeouts[0] == pytest.approx(0.3, abs=0.02)
    assert all(later < client.timeouts[0] for later in client.timeouts[1:])

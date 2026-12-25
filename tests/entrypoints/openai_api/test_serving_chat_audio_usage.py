# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regression tests for audio-only chat completion usage and finish_reason (#13012).

When ``modalities=["audio"]`` is requested on a multi-stage omni model, the
Thinker (text) stage is not a final-output stage, so its ``OmniRequestOutput``
is not yielded to ``OmniOpenAIServingChat``. Instead, its completion metrics
are carried inside ``output.metrics["stage_metrics"]`` on subsequent audio
outputs. Both non-streaming and streaming chat completion paths must recover
``usage`` and ``finish_reason`` from the Thinker stage metrics snapshot.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
import torch
from vllm.entrypoints.generate.base.protocol import RequestResponseMetadata
from vllm.outputs import CompletionOutput, RequestOutput

from tests.helpers.serving_chat import (
    build_serving_chat,
    collect_stream,
    make_request,
    make_text_omni_output,
    parse_sse_chunks,
)
from vllm_omni.entrypoints.openai.protocol.chat_completion import OmniChatCompletionResponse
from vllm_omni.metrics.stats import OrchestratorAggregator, StageRequestStats, StageStats
from vllm_omni.outputs import OmniRequestOutput

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _make_audio_omni_output(
    *,
    request_id: str = "test-req",
    finish_reason: str | None = "stop",
    finished: bool = True,
    index: int = 0,
    metrics: dict[str, object] | None = None,
) -> OmniRequestOutput:
    completion = CompletionOutput(
        index=index,
        text="",
        token_ids=[],
        cumulative_logprob=0.0,
        logprobs=None,
        finish_reason=finish_reason,
        stop_reason=None,
    )
    completion.multimodal_output = {"audio": torch.ones(240)}
    req_out = RequestOutput(
        request_id=request_id,
        prompt="",
        prompt_token_ids=[],
        prompt_logprobs=None,
        outputs=[completion],
        finished=finished,
    )
    out = OmniRequestOutput.from_stage_output(
        req_out,
        request_id=request_id,
        final_output_type="audio",
        finished=finished,
    )
    out.metrics = metrics
    return out


def _make_stage_stats(
    *,
    stage_id: int,
    num_tokens_in: int,
    num_tokens_out: int,
    finish_reason: str | None,
    final_output_type: str | None,
) -> StageRequestStats:
    return StageRequestStats(
        num_tokens_in=num_tokens_in,
        num_tokens_out=num_tokens_out,
        finish_reason=finish_reason,
        stage_gen_time_ms=10.0,
        batch_id=1,
        batch_size=1,
        rx_decode_time_ms=0.0,
        rx_transfer_bytes=0,
        rx_in_flight_time_ms=0.0,
        stage_stats=StageStats(total_token=num_tokens_out, total_gen_time_ms=10.0),
        stage_id=stage_id,
        final_output_type=final_output_type,
    )


def _build_stage_metrics_snapshot(
    *,
    prompt_tokens: int,
    thinker_tokens: int,
    thinker_finish_reason: str,
    collect_stage_metrics: bool,
) -> dict[str, object]:
    stage_events = [
        _make_stage_stats(
            stage_id=0,
            num_tokens_in=prompt_tokens,
            num_tokens_out=thinker_tokens,
            finish_reason=thinker_finish_reason,
            final_output_type="text",
        ),
        _make_stage_stats(
            stage_id=1,
            num_tokens_in=0,
            num_tokens_out=353,
            finish_reason="stop",
            final_output_type="audio",
        ),
        _make_stage_stats(
            stage_id=2,
            num_tokens_in=0,
            num_tokens_out=1,
            finish_reason="stop",
            final_output_type="audio",
        ),
    ]
    snapshot = {
        str(evt.stage_id): OrchestratorAggregator._merge_stage_metric_event(
            None, evt, collect_stage_metrics=collect_stage_metrics
        )
        for evt in stage_events
    }
    return {"stage_metrics": snapshot}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("thinker_finish_reason", "thinker_tokens"),
    [("length", 16), ("stop", 57)],
)
@pytest.mark.parametrize("return_stage_metrics", [False, True])
async def test_non_stream_audio_only_reports_thinker_usage_and_finish_reason(
    thinker_finish_reason: str,
    thinker_tokens: int,
    return_stage_metrics: bool,
):
    """Non-streaming modalities=['audio'] recovers Thinker usage & finish_reason via OrchestratorAggregator."""
    engine_client = MagicMock()
    engine_client.errored = False
    engine_client.stage_configs = [
        {"is_comprehension": True},
        {"is_comprehension": False},
        {"is_comprehension": False},
    ]
    serving = build_serving_chat(engine_client=engine_client)
    del serving._create_audio_choice

    request = make_request(modalities=["audio"], stream=False)
    if return_stage_metrics:
        request.extra_body = {"return_stage_metrics": True}  # type: ignore[attr-defined]

    audio_out = _make_audio_omni_output(request_id="req-audio-full", finish_reason="stop", finished=True)
    agg = OrchestratorAggregator(num_stages=3, log_stats=False, wall_start_ts=0.0, final_stage_id_for_e2e=2)
    agg.on_stage_metrics(
        0,
        "req-audio-full",
        _make_stage_stats(
            stage_id=0,
            num_tokens_in=30,
            num_tokens_out=thinker_tokens,
            finish_reason=thinker_finish_reason,
            final_output_type="text",
        ),
        "text",
    )
    agg.on_stage_metrics(
        1,
        "req-audio-full",
        _make_stage_stats(
            stage_id=1,
            num_tokens_in=0,
            num_tokens_out=353,
            finish_reason="stop",
            final_output_type="audio",
        ),
        "audio",
    )
    agg.process_stage_metrics(
        result={
            "metrics": _make_stage_stats(
                stage_id=2,
                num_tokens_in=0,
                num_tokens_out=1,
                finish_reason="stop",
                final_output_type="audio",
            )
        },
        stage_type="llm",
        stage_id=2,
        req_id="req-audio-full",
        engine_outputs=audio_out,
        finished=True,
        final_output_type="audio",
        output_to_yield=audio_out,
    )

    async def results():
        yield audio_out

    response = await serving.chat_completion_full_generator(
        request,
        results(),
        "req-audio-full",
        "test-model",
        [],
        MagicMock(),
        RequestResponseMetadata(request_id="req-audio-full"),
    )

    assert isinstance(response, OmniChatCompletionResponse)
    assert len(response.choices) == 1
    assert response.choices[0].finish_reason == thinker_finish_reason
    assert response.choices[0].message.audio is not None
    assert response.usage.prompt_tokens == 30
    assert response.usage.completion_tokens == thinker_tokens
    assert response.usage.total_tokens == 30 + thinker_tokens
    if return_stage_metrics:
        assert response.metrics is not None
        assert "stage_metrics" in response.metrics
    else:
        assert response.metrics is None


@pytest.mark.asyncio
@pytest.mark.parametrize("thinker_finish_reason", ["length", "stop"])
@pytest.mark.parametrize("collect_stage_metrics", [True, False])
async def test_stream_audio_only_reports_thinker_usage_and_finish_reason(
    thinker_finish_reason: str,
    collect_stage_metrics: bool,
):
    """Streaming modalities=['audio'] recovers Thinker usage & finish_reason with collect_stage_metrics on or off."""
    serving = build_serving_chat()
    del serving._create_audio_choice

    request = make_request(modalities=["audio"], stream=True, include_usage=True)
    request_metadata = RequestResponseMetadata(request_id="req-audio-stream")
    final_metrics = _build_stage_metrics_snapshot(
        prompt_tokens=30,
        thinker_tokens=16,
        thinker_finish_reason=thinker_finish_reason,
        collect_stage_metrics=collect_stage_metrics,
    )

    async def results():
        yield _make_audio_omni_output(
            request_id="req-audio-stream",
            finish_reason=None,
            finished=False,
            metrics={},
        )
        yield _make_audio_omni_output(
            request_id="req-audio-stream",
            finish_reason="stop",
            finished=True,
            metrics=final_metrics,
        )

    lines = await collect_stream(
        serving.chat_completion_stream_generator(
            request=request,
            result_generator=results(),
            request_id="req-audio-stream",
            model_name="test-model",
            conversation=[],
            tokenizer=MagicMock(),
            request_metadata=request_metadata,
        )
    )
    chunks = parse_sse_chunks(lines)
    assert lines[-1] == "data: [DONE]\n\n"
    assert len(chunks) == 3

    first_audio_chunk, final_audio_chunk, usage_chunk = chunks
    assert first_audio_chunk["choices"][0]["finish_reason"] is None
    assert final_audio_chunk["choices"][0]["finish_reason"] == thinker_finish_reason
    assert final_audio_chunk["usage"]["prompt_tokens"] == 30
    assert final_audio_chunk.get("metrics") is None

    assert usage_chunk["choices"] == []
    assert usage_chunk["usage"]["prompt_tokens"] == 30
    assert usage_chunk["usage"]["completion_tokens"] == 16
    assert usage_chunk["usage"]["total_tokens"] == 46

    assert request_metadata.final_usage_info is not None
    assert request_metadata.final_usage_info.prompt_tokens == 30
    assert request_metadata.final_usage_info.completion_tokens == 16
    assert request_metadata.final_usage_info.total_tokens == 46


@pytest.mark.asyncio
async def test_non_stream_text_and_audio_keeps_text_stage_usage_and_finish_reason():
    """When text output is present, text stage usage and finish_reason take precedence over stage_metrics."""
    serving = build_serving_chat()
    del serving._create_audio_choice

    request = make_request(modalities=["text", "audio"], stream=False)
    text_out = make_text_omni_output(
        request_id="req-both-full",
        text="hello world",
        token_ids=[1, 2, 3, 4],
        finish_reason="stop",
        num_prompt_tokens=12,
    )
    audio_out = _make_audio_omni_output(
        request_id="req-both-full",
        finish_reason="stop",
        finished=True,
        metrics=_build_stage_metrics_snapshot(
            prompt_tokens=999,
            thinker_tokens=888,
            thinker_finish_reason="length",
            collect_stage_metrics=False,
        ),
    )

    async def results():
        yield text_out
        yield audio_out

    response = await serving.chat_completion_full_generator(
        request,
        results(),
        "req-both-full",
        "test-model",
        [],
        MagicMock(),
        RequestResponseMetadata(request_id="req-both-full"),
    )

    assert isinstance(response, OmniChatCompletionResponse)
    assert response.choices[0].finish_reason == "stop"
    assert response.usage.prompt_tokens == 12
    assert response.usage.completion_tokens == 4
    assert response.usage.total_tokens == 16


@pytest.mark.asyncio
async def test_stream_text_and_audio_keeps_text_stage_usage_and_finish_reason():
    """Streaming modalities=['text', 'audio'] continues using text stage token counts and finish_reason."""
    serving = build_serving_chat()
    del serving._create_audio_choice

    request = make_request(modalities=["text", "audio"], stream=True, include_usage=True)
    request_metadata = RequestResponseMetadata(request_id="req-both-stream")

    text_out = make_text_omni_output(
        request_id="req-both-stream",
        text="hello",
        token_ids=[1, 2, 3, 4],
        finish_reason="stop",
        num_prompt_tokens=12,
    )
    audio_out = _make_audio_omni_output(
        request_id="req-both-stream",
        finish_reason="stop",
        finished=True,
        metrics=_build_stage_metrics_snapshot(
            prompt_tokens=999,
            thinker_tokens=888,
            thinker_finish_reason="length",
            collect_stage_metrics=False,
        ),
    )

    async def results():
        yield text_out
        yield audio_out

    lines = await collect_stream(
        serving.chat_completion_stream_generator(
            request=request,
            result_generator=results(),
            request_id="req-both-stream",
            model_name="test-model",
            conversation=[],
            tokenizer=MagicMock(),
            request_metadata=request_metadata,
        )
    )
    chunks = parse_sse_chunks(lines)
    reasons = [
        choice["finish_reason"]
        for chunk in chunks
        for choice in chunk.get("choices", [])
        if choice.get("finish_reason") is not None
    ]
    assert reasons == ["stop"]

    usage_chunk = next(chunk for chunk in chunks if chunk.get("choices") == [] and chunk.get("usage"))
    assert usage_chunk["usage"]["prompt_tokens"] == 12
    assert usage_chunk["usage"]["completion_tokens"] == 4
    assert usage_chunk["usage"]["total_tokens"] == 16
    assert request_metadata.final_usage_info is not None
    assert request_metadata.final_usage_info.prompt_tokens == 12
    assert request_metadata.final_usage_info.completion_tokens == 4


@pytest.mark.asyncio
async def test_audio_only_selects_configured_comprehension_stage_index():
    """When stage_configs marks a non-zero stage as is_comprehension, select that stage's metrics."""
    engine_client = MagicMock()
    engine_client.errored = False
    engine_client.stage_configs = [
        {"is_comprehension": False},
        {"is_comprehension": True},
        {"is_comprehension": False},
    ]
    serving = build_serving_chat(engine_client=engine_client)
    del serving._create_audio_choice

    request = make_request(modalities=["audio"], stream=False)
    audio_out = _make_audio_omni_output(
        request_id="req-comp-idx",
        finish_reason="stop",
        finished=True,
        metrics={
            "stage_metrics": {
                "0": {
                    "stage_id": 0,
                    "final_output_type": "text",
                    "finish_reason": "stop",
                    "num_tokens_in": 5,
                    "num_tokens_out": 2,
                },
                "1": {
                    "stage_id": 1,
                    "final_output_type": "text",
                    "finish_reason": "length",
                    "num_tokens_in": 42,
                    "num_tokens_out": 19,
                },
                "2": {
                    "stage_id": 2,
                    "final_output_type": "audio",
                    "finish_reason": "stop",
                    "num_tokens_in": 0,
                    "num_tokens_out": 200,
                },
            }
        },
    )

    async def results():
        yield audio_out

    response = await serving.chat_completion_full_generator(
        request,
        results(),
        "req-comp-idx",
        "test-model",
        [],
        MagicMock(),
        RequestResponseMetadata(request_id="req-comp-idx"),
    )

    assert isinstance(response, OmniChatCompletionResponse)
    assert response.choices[0].finish_reason == "length"
    assert response.usage.prompt_tokens == 42
    assert response.usage.completion_tokens == 19
    assert response.usage.total_tokens == 61


@pytest.mark.asyncio
async def test_audio_only_prompt_tokens_details_includes_multimodal_tokens():
    """Audio-only requests preserve multimodal prompt_tokens_details when enabled."""
    serving = build_serving_chat(enable_prompt_tokens_details=True)
    del serving._create_audio_choice

    metrics = _build_stage_metrics_snapshot(
        prompt_tokens=30,
        thinker_tokens=16,
        thinker_finish_reason="stop",
        collect_stage_metrics=False,
    )

    full_req = make_request(modalities=["audio"], stream=False)

    async def full_results():
        yield _make_audio_omni_output(request_id="req-mm-full", metrics=metrics)

    full_resp = await serving.chat_completion_full_generator(
        full_req,
        full_results(),
        "req-mm-full",
        "test-model",
        [],
        MagicMock(),
        RequestResponseMetadata(request_id="req-mm-full"),
        mm_token_counts={"audio": 5},
    )
    assert isinstance(full_resp, OmniChatCompletionResponse)
    assert full_resp.usage.prompt_tokens_details is not None
    assert full_resp.usage.prompt_tokens_details.multimodal_tokens == {"audio": 5}

    stream_req = make_request(modalities=["audio"], stream=True, include_usage=True)

    async def stream_results():
        yield _make_audio_omni_output(request_id="req-mm-stream", metrics=metrics)

    lines = await collect_stream(
        serving.chat_completion_stream_generator(
            request=stream_req,
            result_generator=stream_results(),
            request_id="req-mm-stream",
            model_name="test-model",
            conversation=[],
            tokenizer=MagicMock(),
            request_metadata=RequestResponseMetadata(request_id="req-mm-stream"),
            mm_token_counts={"audio": 5},
        )
    )
    chunks = parse_sse_chunks(lines)
    usage_chunk = next(chunk for chunk in chunks if chunk.get("choices") == [] and chunk.get("usage"))
    assert usage_chunk["usage"]["prompt_tokens_details"] == {"multimodal_tokens": {"audio": 5}}


@pytest.mark.asyncio
async def test_audio_only_without_metrics_falls_back_gracefully():
    """When audio outputs carry no stage_metrics, keep zero usage and stop finish_reason."""
    serving = build_serving_chat()
    del serving._create_audio_choice

    full_req = make_request(modalities=["audio"], stream=False)

    async def full_results():
        yield _make_audio_omni_output(request_id="req-no-metrics-full", metrics=None)

    full_resp = await serving.chat_completion_full_generator(
        full_req,
        full_results(),
        "req-no-metrics-full",
        "test-model",
        [],
        MagicMock(),
        RequestResponseMetadata(request_id="req-no-metrics-full"),
    )
    assert isinstance(full_resp, OmniChatCompletionResponse)
    assert full_resp.choices[0].finish_reason == "stop"
    assert full_resp.usage.prompt_tokens == 0
    assert full_resp.usage.completion_tokens == 0
    assert full_resp.usage.total_tokens == 0

    stream_req = make_request(modalities=["audio"], stream=True, include_usage=True)
    metadata = RequestResponseMetadata(request_id="req-no-metrics-stream")

    async def stream_results():
        yield _make_audio_omni_output(request_id="req-no-metrics-stream", metrics=None)

    lines = await collect_stream(
        serving.chat_completion_stream_generator(
            request=stream_req,
            result_generator=stream_results(),
            request_id="req-no-metrics-stream",
            model_name="test-model",
            conversation=[],
            tokenizer=MagicMock(),
            request_metadata=metadata,
        )
    )
    chunks = parse_sse_chunks(lines)
    assert chunks[0]["choices"][0]["finish_reason"] == "stop"
    assert chunks[1]["usage"]["prompt_tokens"] == 0
    assert chunks[1]["usage"]["completion_tokens"] == 0
    assert metadata.final_usage_info is not None
    assert metadata.final_usage_info.total_tokens == 0


@pytest.mark.asyncio
async def test_stream_audio_only_fallback_stop_chunk_preserves_thinker_finish_reason():
    """If the stream ends before all requested modalities arrive, fallback stop chunk uses Thinker finish_reason."""
    serving = build_serving_chat()
    del serving._create_audio_choice

    request = make_request(modalities=["text", "audio"], stream=True, include_usage=True)
    metrics = _build_stage_metrics_snapshot(
        prompt_tokens=30,
        thinker_tokens=16,
        thinker_finish_reason="length",
        collect_stage_metrics=False,
    )

    async def results():
        yield _make_audio_omni_output(
            request_id="req-fallback-stop", finish_reason="stop", finished=True, metrics=metrics
        )

    lines = await collect_stream(
        serving.chat_completion_stream_generator(
            request=request,
            result_generator=results(),
            request_id="req-fallback-stop",
            model_name="test-model",
            conversation=[],
            tokenizer=MagicMock(),
            request_metadata=RequestResponseMetadata(request_id="req-fallback-stop"),
        )
    )
    chunks = parse_sse_chunks(lines)
    reasons = [
        choice["finish_reason"]
        for chunk in chunks
        for choice in chunk.get("choices", [])
        if choice.get("finish_reason") is not None
    ]
    assert reasons == ["length"]
    usage_chunk = next(chunk for chunk in chunks if chunk.get("choices") == [] and chunk.get("usage"))
    assert usage_chunk["usage"]["prompt_tokens"] == 30
    assert usage_chunk["usage"]["completion_tokens"] == 16
    assert usage_chunk["usage"]["total_tokens"] == 46


@pytest.mark.asyncio
async def test_audio_only_filtered_text_output_does_not_suppress_fallback():
    """Unrequested text outputs filtered out under modalities=['audio'] must not disable stage_metrics fallback."""
    serving = build_serving_chat()
    del serving._create_audio_choice

    metrics = _build_stage_metrics_snapshot(
        prompt_tokens=30,
        thinker_tokens=16,
        thinker_finish_reason="length",
        collect_stage_metrics=False,
    )
    unrequested_text = make_text_omni_output(
        request_id="req-filtered-text",
        text="filtered out",
        token_ids=[1, 2],
        finish_reason="stop",
        num_prompt_tokens=10,
    )
    audio_out = _make_audio_omni_output(
        request_id="req-filtered-text",
        finish_reason="stop",
        finished=True,
        metrics=metrics,
    )

    full_req = make_request(modalities=["audio"], stream=False)

    async def full_results():
        yield unrequested_text
        yield audio_out

    full_resp = await serving.chat_completion_full_generator(
        full_req,
        full_results(),
        "req-filtered-text",
        "test-model",
        [],
        MagicMock(),
        RequestResponseMetadata(request_id="req-filtered-text"),
    )
    assert isinstance(full_resp, OmniChatCompletionResponse)
    assert full_resp.choices[0].finish_reason == "length"
    assert full_resp.usage.prompt_tokens == 30
    assert full_resp.usage.completion_tokens == 16
    assert full_resp.usage.total_tokens == 46

    stream_req = make_request(modalities=["audio"], stream=True, include_usage=True)
    stream_meta = RequestResponseMetadata(request_id="req-filtered-text-stream")

    async def stream_results():
        yield unrequested_text
        yield audio_out

    lines = await collect_stream(
        serving.chat_completion_stream_generator(
            request=stream_req,
            result_generator=stream_results(),
            request_id="req-filtered-text-stream",
            model_name="test-model",
            conversation=[],
            tokenizer=MagicMock(),
            request_metadata=stream_meta,
        )
    )
    chunks = parse_sse_chunks(lines)
    reasons = [
        choice["finish_reason"]
        for chunk in chunks
        for choice in chunk.get("choices", [])
        if choice.get("finish_reason") is not None
    ]
    assert reasons == ["length"]
    usage_chunk = next(chunk for chunk in chunks if chunk.get("choices") == [] and chunk.get("usage"))
    assert usage_chunk["usage"]["prompt_tokens"] == 30
    assert usage_chunk["usage"]["completion_tokens"] == 16
    assert usage_chunk["usage"]["total_tokens"] == 46
    assert stream_meta.final_usage_info is not None
    assert stream_meta.final_usage_info.total_tokens == 46


@pytest.mark.asyncio
async def test_audio_only_multi_choice_propagates_finish_reason_and_usage():
    """Audio-only requests with n > 1 apply Thinker finish_reason to all choices and report usage."""
    serving = build_serving_chat()
    del serving._create_audio_choice

    metrics = _build_stage_metrics_snapshot(
        prompt_tokens=30,
        thinker_tokens=32,
        thinker_finish_reason="length",
        collect_stage_metrics=False,
    )

    full_req = make_request(modalities=["audio"], n=2, stream=False)

    async def full_results():
        out = _make_audio_omni_output(request_id="req-n2-full", finish_reason="stop", finished=True, index=0)
        second = CompletionOutput(
            index=1,
            text="",
            token_ids=[],
            cumulative_logprob=0.0,
            logprobs=None,
            finish_reason="stop",
            stop_reason=None,
        )
        second.multimodal_output = {"audio": torch.ones(240)}
        out.outputs.append(second)
        out.metrics = metrics
        yield out

    full_resp = await serving.chat_completion_full_generator(
        full_req,
        full_results(),
        "req-n2-full",
        "test-model",
        [],
        MagicMock(),
        RequestResponseMetadata(request_id="req-n2-full"),
    )
    assert isinstance(full_resp, OmniChatCompletionResponse)
    assert [(choice.index, choice.finish_reason) for choice in full_resp.choices] == [(0, "length"), (1, "length")]
    assert full_resp.usage.prompt_tokens == 30
    assert full_resp.usage.completion_tokens == 32
    assert full_resp.usage.total_tokens == 62

    stream_req = make_request(modalities=["audio"], n=2, stream=True, include_usage=True)

    async def stream_results():
        for index in (0, 1):
            yield _make_audio_omni_output(
                request_id="req-n2-stream",
                finish_reason="stop",
                finished=True,
                index=index,
                metrics=metrics,
            )

    lines = await collect_stream(
        serving.chat_completion_stream_generator(
            request=stream_req,
            result_generator=stream_results(),
            request_id="req-n2-stream",
            model_name="test-model",
            conversation=[],
            tokenizer=MagicMock(),
            request_metadata=RequestResponseMetadata(request_id="req-n2-stream"),
        )
    )
    chunks = parse_sse_chunks(lines)
    reasons = [
        (choice["index"], choice["finish_reason"])
        for chunk in chunks
        for choice in chunk.get("choices", [])
        if choice.get("finish_reason") is not None
    ]
    assert reasons == [(0, "length"), (1, "length")]
    usage_chunk = next(chunk for chunk in chunks if chunk.get("choices") == [] and chunk.get("usage"))
    assert usage_chunk["usage"]["prompt_tokens"] == 30
    assert usage_chunk["usage"]["completion_tokens"] == 32
    assert usage_chunk["usage"]["total_tokens"] == 62


def test_resolve_audio_fallback_finish_reason_preserves_non_stop_current_reason():
    """Existing non-stop audio finish_reason is preserved unless the Thinker hit length."""
    from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

    assert OmniOpenAIServingChat._resolve_audio_fallback_finish_reason("stop", "length") == "length"
    assert OmniOpenAIServingChat._resolve_audio_fallback_finish_reason(None, "tool_calls") == "tool_calls"
    assert OmniOpenAIServingChat._resolve_audio_fallback_finish_reason("length", "stop") == "length"
    assert OmniOpenAIServingChat._resolve_audio_fallback_finish_reason("tool_calls", "stop") == "tool_calls"
    assert OmniOpenAIServingChat._resolve_audio_fallback_finish_reason("tool_calls", "length") == "length"
    assert OmniOpenAIServingChat._resolve_audio_fallback_finish_reason("stop", None) == "stop"

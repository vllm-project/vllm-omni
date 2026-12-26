# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import runpy
import socket
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import anyio
import httpx
import janus
import msgspec
import pybase64 as base64
import pytest
import uvicorn
from fastapi import FastAPI, Request
from opentelemetry import trace
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
from vllm.outputs import RequestError
from vllm.v1.engine import EngineCoreOutputs, FinishReason
from vllm.v1.engine.exceptions import EngineDeadError

from tests.engine.test_orchestrator import (
    FakeOutputProcessor,
    FakePromptRequest,
    FakeStageClient,
    _build_request_output,
    _build_stage_pools,
    _sampling_params,
)
from tests.helpers.stage_metadata import make_stage_metadata, stage_metadata_for_client
from vllm_omni.distributed.omni_connectors.utils.serialization import OmniMsgpackDecoder
from vllm_omni.engine import OmniEngineCoreOutput
from vllm_omni.engine.async_omni_engine import AsyncOmniEngine
from vllm_omni.engine.messages import (
    EngineQueueMessage,
    ErrorMessage,
    NextStageInputMessage,
    OutputMessage,
    StageSubmissionMessage,
)
from vllm_omni.engine.orchestrator import (
    Orchestrator,
    OrchestratorRequestState,
    build_engine_core_request_from_tokens,
)
from vllm_omni.engine.stage_pool import StagePool
from vllm_omni.engine.stage_runtime import StageRuntimeInfo
from vllm_omni.entrypoints.openai import api_server
from vllm_omni.entrypoints.openai.serving_run import ServingRun, encode_payload
from vllm_omni.errors import DEFAULT_CLIENT_ERROR_TYPE
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.outputs import OmniRequestOutput
from vllm_omni.tracing import RequestTrace, TraceContextMiddleware, capture_trace_headers, create_tracer_provider

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
HEADERS = {
    "traceparent": "00-12345678901234567890123456789012-1234567890123456-01",
    "tracestate": "vendor=state",
    "baggage": "tenant=gold",
}


@pytest.fixture
def recording():
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    yield provider.get_tracer("test"), exporter
    provider.shutdown()


def test_tracing_disabled_does_not_require_sdk(monkeypatch):
    monkeypatch.setitem(sys.modules, "opentelemetry.sdk", None)
    tracing = runpy.run_path(str(Path(__file__).parents[2] / "vllm_omni" / "tracing.py"))
    assert tracing["create_tracer_provider"](None) is None
    assert tracing["capture_trace_headers"](HEADERS) == HEADERS


@pytest.mark.parametrize(
    ("protocol", "missing_module"),
    [
        ("grpc", "opentelemetry.sdk"),
        ("grpc", "opentelemetry.exporter.otlp.proto.grpc.trace_exporter"),
        ("http/protobuf", "opentelemetry.exporter.otlp.proto.http.trace_exporter"),
    ],
)
def test_tracing_missing_dependency_has_install_hint(monkeypatch, protocol, missing_module):
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_PROTOCOL", protocol)
    monkeypatch.setitem(sys.modules, missing_module, None)
    with pytest.raises(ImportError, match=r"pip install 'vllm-omni\[tracing\]'") as exc_info:
        create_tracer_provider("http://localhost:4317")
    assert isinstance(exc_info.value.__cause__, ModuleNotFoundError)
    assert exc_info.value.__cause__.name == missing_module


def test_context_preserves_unsampled_and_vendor_state(recording):
    tracer, exporter = recording
    headers = dict(HEADERS, traceparent=HEADERS["traceparent"][:-2] + "00")
    request = RequestTrace(tracer, "unsampled", headers)
    request.start_stage(0, 0, "llm")
    propagated = request.headers()
    request.end()
    assert propagated["traceparent"].endswith("-00")
    assert propagated["tracestate"] == headers["tracestate"]
    assert propagated["baggage"] == headers["baggage"]
    assert not exporter.get_finished_spans()
    assert create_tracer_provider(None) is None


def test_inbound_headers_do_not_skip_active_http_span(recording):
    tracer, exporter = recording
    context = TraceContextTextMapPropagator().extract(HEADERS)
    with tracer.start_as_current_span("HTTP", context=context) as http:
        carrier = capture_trace_headers(HEADERS)
        assert carrier["baggage"] == HEADERS["baggage"]
        request = RequestTrace(tracer, "req", carrier)
        assert request.headers()["baggage"] == HEADERS["baggage"]
        request.end()
    pipeline = next(s for s in exporter.get_finished_spans() if s.name == "omni.pipeline")
    assert pipeline.parent.span_id == http.get_span_context().span_id


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["success", "cancelled", "error", "dead_replica"])
async def test_orchestrator_closes_diffusion_request_and_stage(recording, outcome):
    tracer, exporter = recording
    client = FakeStageClient(stage_type="diffusion", final_output=True, final_output_type="image")
    orch = Orchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=asyncio.Queue(),
        rpc_async_queue=asyncio.Queue(),
        stage_pools=_build_stage_pools([[client]]),
        stage_metadata=[stage_metadata_for_client(0, client)],
        tracer=tracer,
    )
    for index in range(2):
        await orch._handle_add_request(
            StageSubmissionMessage(
                type="add_request",
                request_id=f"req-{index}",
                prompt={"prompt": "private"},
                original_prompt={"prompt": "private"},
                output_prompt_text=None,
                sampling_params_list=[OmniDiffusionSamplingParams()],
                final_stage_id=0,
                preprocess_ms=0,
                request_timestamp=time.time(),
                enqueue_ts=time.perf_counter(),
                trace_headers=HEADERS,
            )
        )
    if outcome == "success":
        for index in range(2):
            await orch._handle_processed_outputs(
                0,
                0,
                [
                    OmniRequestOutput.from_diffusion(
                        request_id=f"req-{index}",
                        images=[],
                        final_output_type="image",
                    )
                ],
            )
    elif outcome == "error":
        for index in range(2):
            await orch._fail_request_dead_stage(f"req-{index}", 0)
    elif outcome == "dead_replica":
        await orch._handle_dead_replica(0, 0, EngineDeadError())
    else:
        await orch._cleanup_request_ids(["req-0", "req-1"], abort=True)
    spans = exporter.get_finished_spans()
    assert len(spans) == 4
    pipelines = [s for s in spans if s.name == "omni.pipeline"]
    stages = [s for s in spans if s.name == "omni.stage"]
    expected_outcome = "error" if outcome == "dead_replica" else outcome
    for pipeline in pipelines:
        assert pipeline.context.trace_id == int("12345678901234567890123456789012", 16)
        assert pipeline.attributes["omni.request.outcome"] == expected_outcome
        assert pipeline.status.is_ok == (expected_outcome != "error")
        assert len([s for s in stages if s.parent.span_id == pipeline.context.span_id]) == 1
    if expected_outcome == "error":
        assert all(s.attributes["error.type"] == "engine_dead" for s in spans)
    assert not orch.request_states
    assert all("private" not in str(s.attributes) for s in spans)


@pytest.mark.asyncio
@pytest.mark.parametrize("cache_miss", [False, True], ids=["engine-paused", "mm-cache-miss"])
async def test_raw_stage_error_trace_matches_frontend_classification(recording, mocker, cache_miss):
    tracer, exporter = recording
    pools = _build_stage_pools([[FakeStageClient(final_output=True)]])
    mocker.patch.object(pools[0], "process_llm_raw_outputs", new_callable=mocker.AsyncMock, return_value=[])
    output_queue: asyncio.Queue[ErrorMessage] = asyncio.Queue()
    orch = Orchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=output_queue,
        rpc_async_queue=asyncio.Queue(),
        stage_pools=pools,
        stage_metadata=[stage_metadata_for_client(stage_id, pool.stage_client) for stage_id, pool in enumerate(pools)],
        tracer=tracer,
    )
    request_trace = RequestTrace(tracer, "failed", HEADERS)
    request_trace.start_stage(0, 0, "llm")
    orch.request_states["failed"] = OrchestratorRequestState(
        request_id="failed", final_stage_id=0, sampling_params_list=[_sampling_params()], trace=request_trace
    )
    mocker.patch.object(orch, "_handle_kv_ready_raw_outputs", new_callable=mocker.AsyncMock)
    raw = EngineCoreOutputs(
        outputs=[
            OmniEngineCoreOutput(
                request_id="failed",
                new_token_ids=[],
                finish_reason=FinishReason.ERROR,
                error=RequestError(code="engine_paused", message="Generation is paused.", retryable=True),
                mm_cache_miss_hashes=["missing"] if cache_miss else None,
            )
        ]
    )

    await orch._process_llm_stage_outputs(0, 0, raw, set())

    error = output_queue.get_nowait()
    expected_type = "ServiceUnavailableError" if cache_miss else "engine_paused"
    assert error.error_type == expected_type
    assert error.status_code == (503 if cache_miss else None)
    assert error.mm_cache_miss_hashes == (["missing"] if cache_miss else None)
    assert output_queue.empty()
    assert not orch.request_states
    spans = exporter.get_finished_spans()
    assert {span.name for span in spans} == {"omni.pipeline", "omni.stage"}
    assert len(spans) == 2
    assert all(span.attributes["error.type"] == expected_type for span in spans)
    assert all(span.status.status_code == trace.StatusCode.ERROR for span in spans)


@pytest.mark.asyncio
@pytest.mark.parametrize("error_type", ["invalid_request_error", None])
async def test_stage_error_preserves_trace_error_type(recording, error_type):
    tracer, exporter = recording
    orch = Orchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=asyncio.Queue(),
        rpc_async_queue=asyncio.Queue(),
        stage_pools=_build_stage_pools([[FakeStageClient(final_output=True)]]),
        stage_metadata=[make_stage_metadata(final_output=True)],
        tracer=tracer,
    )
    request_trace = RequestTrace(tracer, "failed", HEADERS)
    request_trace.start_stage(0, 0, "llm")
    orch.request_states["failed"] = OrchestratorRequestState(
        request_id="failed", final_stage_id=0, sampling_params_list=[_sampling_params()], trace=request_trace
    )
    await orch._handle_stage_error(0, OmniRequestOutput.from_error("failed", "private error", error_type=error_type))
    spans = exporter.get_finished_spans()
    assert len(spans) == 2
    assert all(span.attributes["error.type"] == (error_type or "stage_error") for span in spans)
    assert all(span.status.status_code == trace.StatusCode.ERROR for span in spans)
    assert not orch.request_states


@pytest.mark.asyncio
@pytest.mark.parametrize("error_type", ["validation_error", None, ""])
@pytest.mark.parametrize("release_owners", [False, True])
async def test_client_error_trace_uses_default_for_missing_type(recording, error_type, release_owners):
    tracer, exporter = recording
    orch = Orchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=asyncio.Queue(),
        rpc_async_queue=asyncio.Queue(),
        stage_pools=_build_stage_pools([[FakeStageClient(final_output=True)]]),
        stage_metadata=[make_stage_metadata(final_output=True)],
        tracer=tracer,
    )
    request_trace = RequestTrace(tracer, "failed", HEADERS)
    request_trace.start_stage(0, 0, "llm")
    orch.request_states["failed"] = OrchestratorRequestState(
        request_id="failed", final_stage_id=0, sampling_params_list=[_sampling_params()], trace=request_trace
    )
    await orch._fail_request_client_error(
        "failed", 0, "invalid input", error_type=error_type, release_owners=release_owners
    )
    spans = exporter.get_finished_spans()
    assert len(spans) == 2
    assert all(span.attributes["error.type"] == (error_type or DEFAULT_CLIENT_ERROR_TYPE) for span in spans)
    assert all(span.attributes["omni.request.outcome"] == "error" for span in spans)
    assert all(span.status.status_code == trace.StatusCode.ERROR for span in spans)
    assert not orch.request_states


@pytest.mark.asyncio
async def test_first_output_check_stops_after_nonempty_output(recording, mocker):
    tracer, exporter = recording
    pool = _build_stage_pools([[FakeStageClient(final_output=True, final_output_type="text")]])[0]
    check_output = mocker.spy(pool, "has_non_empty_output")
    orch = Orchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=asyncio.Queue(),
        rpc_async_queue=asyncio.Queue(),
        stage_pools=[pool],
        stage_metadata=[stage_metadata_for_client(0, pool.stage_client)],
        tracer=tracer,
    )
    request_trace = RequestTrace(tracer, "stream", HEADERS)
    request_trace.start_stage(0, 0, "llm")
    req_state = OrchestratorRequestState(
        request_id="stream", final_stage_id=0, sampling_params_list=[_sampling_params()], trace=request_trace
    )
    for text in ("", "first", "second"):
        await orch._route_output(0, 0, _build_request_output("stream", text=text, finished=False), req_state, None)
    request_trace.end()
    stage = next(span for span in exporter.get_finished_spans() if span.name == "omni.stage")
    assert [event.name for event in stage.events] == ["omni.stage.first_output"]
    assert check_output.call_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("stage_type", ["llm", "diffusion"])
@pytest.mark.parametrize("pinned_replica_id", [None, 1])
async def test_stage_trace_matches_submitted_replica(recording, stage_type, pinned_replica_id):
    tracer, exporter = recording
    clients = [FakeStageClient(stage_type=stage_type), FakeStageClient(stage_type=stage_type)]
    pool = StagePool(0, clients, output_processor=FakeOutputProcessor())
    params = OmniDiffusionSamplingParams() if stage_type == "diffusion" else _sampling_params()
    request_trace = RequestTrace(tracer, "request", HEADERS)
    state = OrchestratorRequestState(
        request_id="request", sampling_params_list=[params], final_stage_id=0, trace=request_trace
    )
    request = FakePromptRequest(request_id="request", prompt_token_ids=[1])
    replica_id = await pool.submit_initial("request", state, request, pinned_replica_id=pinned_replica_id)
    await pool.submit_update("request", state, request, pinned_replica_id=pinned_replica_id)
    request_trace.end()

    expected_replica_id = pinned_replica_id if pinned_replica_id is not None else 0
    assert replica_id == expected_replica_id
    assert len(clients[expected_replica_id].add_request_calls) == 2
    assert not clients[1 - expected_replica_id].add_request_calls
    stages = [span for span in exporter.get_finished_spans() if span.name == "omni.stage"]
    assert len(stages) == 1
    assert stages[0].attributes["omni.replica.id"] == expected_replica_id
    assert stages[0].attributes["omni.stage.type"] == stage_type
    assert stages[0].parent.span_id == request_trace.span.get_span_context().span_id


@pytest.mark.asyncio
async def test_generate_forwards_trace_headers_through_tracked_submit(mocker):
    from tests.entrypoints.test_async_omni import get_async_omni_instance

    submit = mocker.AsyncMock()
    omni = get_async_omni_instance(fake_add_request=submit)
    async for _ in omni.generate(
        prompt={"prompt": "test"},
        request_id="traced",
        sampling_params_list=[_sampling_params()],
        output_modalities=["text"],
        trace_headers=HEADERS,
    ):
        pass
    submit.assert_awaited_once()
    assert submit.await_args.kwargs["trace_headers"] == HEADERS
    assert not omni.request_states


@pytest.mark.asyncio
async def test_cancelled_duplex_open_releases_replica_and_ends_trace(recording):
    from tests.engine.duplex.test_session_manager import Harness, PlacementStagePort, _BlockingResultSink

    tracer, exporter = recording
    port = PlacementStagePort()
    async with Harness.create(stage_port=port) as harness:
        harness.manager.tracer = tracer
        sink = _BlockingResultSink()
        harness.manager._result_sink = sink
        opening = asyncio.create_task(harness.open("cancelled"))
        try:
            await asyncio.wait_for(sink.entered.wait(), timeout=1)
            assert port.placement.route("cancelled", 0) == 0
        finally:
            opening.cancel()
            with pytest.raises(asyncio.CancelledError):
                await opening
        assert port.release_calls == ["cancelled"]
        assert port.placement.snapshot()["sessions"] == {}
        assert not harness.manager.session_traces
        spans = exporter.get_finished_spans()
        assert len(spans) == 1
        assert spans[0].name == "omni.session"
        assert spans[0].attributes["omni.session.outcome"] == "cancelled"


@pytest.mark.asyncio
@pytest.mark.parametrize("resumable", [True, False])
async def test_streaming_update_carries_explicit_parent(resumable):
    engine = object.__new__(AsyncOmniEngine)
    engine.request_queue = janus.Queue()
    engine.default_sampling_params_list = [OmniDiffusionSamplingParams()]
    engine.stage_metadata = [StageRuntimeInfo(stage_type="diffusion", final_output=True, final_output_type="image")]
    try:
        await engine.add_streaming_update_async(
            request_id="stream",
            prompt={"prompt": "hello"},
            trace_headers=HEADERS,
            resumable=resumable,
        )
        message = engine.request_queue.sync_q.get_nowait()
        assert message.type == "streaming_update"
        assert message.trace_headers == HEADERS
    finally:
        engine.request_queue.close()
        await engine.request_queue.wait_closed()


def _next_stage_input(receiver_stage_id: int, num_stages: int) -> NextStageInputMessage:
    return NextStageInputMessage(
        request_id="run",
        source_stage_id=receiver_stage_id - 1,
        receiver_stage_id=receiver_stage_id,
        requests=[build_engine_core_request_from_tokens("earlier-call", {"prompt_token_ids": [7]}, _sampling_params())],
        submit_kwargs=None,
        stage_output=None,
        prompt={"prompt": "private"},
        sampling_params_list=[_sampling_params() for _ in range(num_stages)],
    )


def test_stage_input_omits_unset_trace_headers():
    """Ensure a stage server that predates trace_headers can still decode an untraced stage input."""
    payload = OmniMsgpackDecoder().decode(base64.b64decode(encode_payload(_next_stage_input(1, num_stages=2))))
    assert "trace_headers" not in payload


@pytest.mark.asyncio
async def test_downstream_run_call_uses_its_http_trace(recording):
    from tests.entrypoints.test_async_omni import get_async_omni_instance

    _, exporter = recording
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    omni = get_async_omni_instance()
    omni._idle_timeout_s = None
    omni.engine = object.__new__(AsyncOmniEngine)
    omni.engine.request_queue = janus.Queue()
    omni.engine.stage_configs = [SimpleNamespace(stage_type="llm")] * 2
    app = FastAPI()
    app.include_router(api_server.router)
    app.state.run_serving = ServingRun(omni)
    FastAPIInstrumentor.instrument_app(app, tracer_provider=provider, exclude_spans=["send", "receive"])
    stale_headers = {"traceparent": f"00-{'ab' * 16}-{'cd' * 8}-01"}
    stage_input = msgspec.structs.replace(_next_stage_input(1, num_stages=2), trace_headers=stale_headers)

    async def answer_call() -> NextStageInputMessage:
        message = await omni.engine.request_queue.async_q.get()
        output = _build_request_output(message.request_id, finished=True)
        omni.request_states[message.request_id].queue.put_nowait(
            OutputMessage(request_id=message.request_id, stage_id=1, engine_outputs=output, finished=True)
        )
        return message

    try:
        transport = httpx.ASGITransport(TraceContextMiddleware(app))
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            with anyio.fail_after(10):
                response, message = await asyncio.gather(
                    client.post(
                        "/v1/run", json={"stage_id": 1, "stage_input": encode_payload(stage_input)}, headers=HEADERS
                    ),
                    answer_call(),
                )
    finally:
        await omni.engine.request_queue.aclose()
        provider.shutdown()
    assert response.status_code == 200
    (server_span,) = exporter.get_finished_spans()
    _, trace_id, span_id, _ = message.trace_headers["traceparent"].split("-")
    assert trace_id == HEADERS["traceparent"].split("-")[1]
    assert span_id == f"{server_span.context.span_id:016x}"
    assert message.trace_headers["tracestate"] == HEADERS["tracestate"]


@pytest.mark.asyncio
@pytest.mark.parametrize("receiver_stage_id", [1, 2], ids=["yields", "final"])
async def test_downstream_run_stage_is_traced(recording, receiver_stage_id):
    tracer, exporter = recording
    clients = [
        FakeStageClient(final_output=stage_id == 2, next_inputs=[{"prompt_token_ids": [7]}]) for stage_id in range(3)
    ]
    output_queue: asyncio.Queue[EngineQueueMessage] = asyncio.Queue()
    orch = Orchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=output_queue,
        rpc_async_queue=asyncio.Queue(),
        stage_pools=_build_stage_pools([[client] for client in clients]),
        stage_metadata=[stage_metadata_for_client(stage_id, client) for stage_id, client in enumerate(clients)],
        tracer=tracer,
    )
    stage_input = _next_stage_input(receiver_stage_id, num_stages=3)
    await orch._handle_next_stage_input(msgspec.structs.replace(stage_input, trace_headers=HEADERS))
    await orch._handle_processed_outputs(receiver_stage_id, 0, [_build_request_output("run", finished=True)])

    response = [output_queue.get_nowait() for _ in range(output_queue.qsize())][-1]
    assert isinstance(response, OutputMessage if receiver_stage_id == 2 else NextStageInputMessage)
    assert not orch.request_states
    spans = {span.name: span for span in exporter.get_finished_spans()}
    assert set(spans) == {"omni.pipeline", "omni.stage"}
    pipeline, stage = spans["omni.pipeline"], spans["omni.stage"]
    assert pipeline.context.trace_id == int(HEADERS["traceparent"].split("-")[1], 16)
    assert pipeline.parent.span_id == int(HEADERS["traceparent"].split("-")[2], 16)
    assert pipeline.attributes["omni.request.outcome"] == "success"
    assert stage.parent.span_id == pipeline.context.span_id
    assert stage.attributes["omni.stage.id"] == receiver_stage_id


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal", ["close", "shutdown"])
async def test_duplex_session_and_overlapping_turns_end(recording, terminal):
    from tests.engine.duplex.test_session_manager import Harness
    from vllm_omni.engine.duplex.config import DuplexSessionConfig
    from vllm_omni.engine.duplex.delivery import DuplexOutputBuffer
    from vllm_omni.engine.duplex.events import ResponseCreated, ResponseDone
    from vllm_omni.engine.duplex.messages import OpenDuplexSessionMessage

    tracer, exporter = recording
    async with Harness.create() as harness:
        harness.manager.tracer = tracer
        await harness.manager.open(
            OpenDuplexSessionMessage(
                control_id="open",
                session_id="session",
                session_config=DuplexSessionConfig(model="fake-model"),
                output_buffer=DuplexOutputBuffer(max_bytes=2 * 1024 * 1024, max_events=512),
                trace_headers=HEADERS,
            )
        )
        assert (await harness.result()).ok
        session = harness.session("session")
        for response_id in ("first", "second"):
            harness.manager.emit(session, [ResponseCreated(response_id=response_id)])
        harness.manager.emit(session, [ResponseDone(response_id="first", response={"status": "completed"})])
        # A duplicate admission must leave the existing session and its spans alive.
        assert not (await harness.open("session")).ok
        assert "session" in harness.manager.session_traces
        if terminal == "close":
            await harness.close("session")
        else:
            await harness.manager.shutdown()
        assert not harness.manager.session_traces
    spans = exporter.get_finished_spans()
    session_span = next(span for span in spans if span.name == "omni.session")
    assert session_span.parent.span_id == int("1234567890123456", 16)
    assert session_span.context.trace_state.to_header() == "vendor=state"
    turns = [span for span in spans if span.name == "omni.turn"]
    assert len(turns) == 2
    assert {span.attributes["omni.turn.outcome"] for span in turns} == {"completed", "cancelled"}
    assert all(span.parent.span_id == session_span.context.span_id for span in turns)


@pytest.mark.asyncio
async def test_duplex_open_propagates_context_across_executor(recording):
    from tests.engine.test_duplex_omni_engine import _engine
    from vllm_omni.engine.duplex.config import DuplexSessionConfig
    from vllm_omni.engine.duplex.delivery import DuplexOutputBuffer
    from vllm_omni.engine.duplex.messages import DuplexControlResultMessage

    tracer, _ = recording
    engine = _engine(DuplexControlResultMessage(control_id="open", operation="open", session_id="session", ok=True))
    with tracer.start_as_current_span("upstream", context=TraceContextTextMapPropagator().extract(HEADERS)) as parent:
        await engine.open_session_async(
            "session",
            DuplexSessionConfig(model="fake"),
            output_buffer=DuplexOutputBuffer(max_bytes=2 * 1024 * 1024, max_events=512),
        )
    message = engine._correlated_rpc_client.calls[0][1]
    carrier = message.trace_headers
    assert carrier["tracestate"] == "vendor=state"
    assert carrier["traceparent"].split("-")[2] == f"{parent.get_span_context().span_id:016x}"


@pytest.mark.asyncio
async def test_keepalive_uploads_keep_independent_trace_parents() -> None:
    app = FastAPI()

    @app.post("/upload")
    async def upload(request: Request) -> dict[str, str | int]:
        await request.body()
        parent = trace.get_current_span().get_span_context()
        assert request.client is not None
        return {"trace_id": f"{parent.trace_id:032x}", "port": request.client.port}

    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    FastAPIInstrumentor.instrument_app(app, tracer_provider=provider, exclude_spans=["send", "receive"])
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(TraceContextMiddleware(app), log_level="error", http="h11"))
        serving = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            with anyio.fail_after(10):
                while not server.started:
                    await asyncio.sleep(0.01)
                async with httpx.AsyncClient(trust_env=False) as client:
                    ports: set[int] = set()
                    for index, sampled in enumerate(["01", "00", "01"], start=1):
                        trace_id = f"{index:032x}"
                        response = await client.post(
                            f"http://127.0.0.1:{listener.getsockname()[1]}/upload",
                            headers={
                                "traceparent": f"00-{trace_id}-1234567890123456-{sampled}",
                                "tracestate": "vendor=state",
                            },
                            content=b"x" * (1024 * 1024),
                        )
                        assert response.status_code == 200
                        assert response.json()["trace_id"] == trace_id
                        ports.add(response.json()["port"])
                    assert len(ports) == 1
        finally:
            server.should_exit = True
            await serving
            provider.shutdown()
    spans = exporter.get_finished_spans()
    assert [span.context.trace_id for span in spans] == [1, 3]
    assert all(span.parent.span_id == int("1234567890123456", 16) for span in spans)
    assert all(span.context.trace_state.get("vendor") == "state" for span in spans)


@pytest.mark.asyncio
@pytest.mark.parametrize("segment_finished", [False, True])
@pytest.mark.parametrize("has_processed_output", [False, True])
async def test_raw_terminal_stage_trace_survives_downstream_failure(recording, segment_finished, has_processed_output):
    tracer, exporter = recording
    request_id = "raw-terminal"
    processed = [_build_request_output(request_id)] if has_processed_output else []
    stage_pools = _build_stage_pools(
        [[FakeStageClient()], [FakeStageClient(final_output=True)]],
        output_processors=[FakeOutputProcessor(request_outputs=processed), FakeOutputProcessor()],
    )
    orch = Orchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=asyncio.Queue(),
        rpc_async_queue=asyncio.Queue(),
        stage_pools=stage_pools,
        stage_metadata=[
            stage_metadata_for_client(stage_id, pool.stage_client) for stage_id, pool in enumerate(stage_pools)
        ],
        tracer=tracer,
    )
    request_trace = RequestTrace(tracer, request_id, HEADERS)
    for stage_id in (0, 1):
        request_trace.start_stage(stage_id, 0, "llm")
    req_state = OrchestratorRequestState(
        request_id=request_id,
        final_stage_id=1,
        sampling_params_list=[_sampling_params(), _sampling_params()],
        stage_submit_ts={0: time.time(), 1: time.time()},
        skip_legacy_stage_forward=True,
        trace=request_trace,
    )
    req_state.streaming.enabled = True
    orch.request_states[request_id] = req_state
    raw = EngineCoreOutputs(
        outputs=[
            OmniEngineCoreOutput(
                request_id=request_id,
                new_token_ids=[],
                finish_reason=FinishReason.STOP,
                is_segment_finished=segment_finished,
            )
        ]
    )
    terminal_ids: set[str] = set()

    outputs = await orch._process_llm_stage_outputs(0, 0, raw, terminal_ids)
    await orch._handle_processed_outputs(0, 0, outputs)
    await orch._finish_raw_terminal_requests(0, 0, terminal_ids)
    await orch._finish_raw_terminal_requests(0, 0, terminal_ids)

    assert terminal_ids == (set() if segment_finished else {request_id})
    assert len(exporter.get_finished_spans()) == (0 if segment_finished else 1)
    assert request_id in orch.request_states

    await orch._process_llm_stage_outputs(
        1,
        0,
        EngineCoreOutputs(
            outputs=[
                OmniEngineCoreOutput(
                    request_id=request_id,
                    new_token_ids=[],
                    finish_reason=FinishReason.ERROR,
                    stop_reason="downstream failed",
                )
            ]
        ),
        set(),
    )

    spans = exporter.get_finished_spans()
    assert len(spans) == 3
    stages = {span.attributes["omni.stage.id"]: span for span in spans if span.name == "omni.stage"}
    pipeline = next(span for span in spans if span.name == "omni.pipeline")
    upstream = stages[0]
    assert upstream.status.status_code == (trace.StatusCode.ERROR if segment_finished else trace.StatusCode.UNSET)
    assert ("error.type" in upstream.attributes) == segment_finished
    assert [event.name for event in upstream.events] == (["omni.stage.first_output"] if has_processed_output else [])
    assert stages[1].status.status_code == trace.StatusCode.ERROR
    assert pipeline.status.status_code == trace.StatusCode.ERROR
    assert not orch.request_states

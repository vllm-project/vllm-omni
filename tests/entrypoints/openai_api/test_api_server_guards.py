# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""API-server surface guards for the OpenAI Omni entrypoint.

Purpose
-------
Freeze the *observable* server contract so helper moves (P0.2), route
extraction (P0.3), and later endpoint-family PRs cannot silently change:

* which routes exist,
* how upstream routes are overridden at assembly time,
* unavailable / missing-handler envelopes,
* shared engine-error JSON fields,
* app-state keys wired by ``omni_init_app_state``.

CPU-only (fakes / TestClient). No checked-in OpenAPI golden JSON.

Common wrong changes these tests are meant to catch
----------------------------------------------------
* Route accidentally removed, renamed, method-changed, or double-registered
  after a move (census / assembled-app checks).
* OpenAPI drops an Omni HTTP path while the router still has it (or the reverse).
* Assembly forgets to strip overridden upstream chat / models / profiler
  routes, or also deletes unrelated upstream routes.
* Profiler / Omni router not mounted; storage not started; Omni engine
  exception handlers not registered.
* Timestamp middleware stops stamping HTTP, or starts mutating WebSocket scopes.
* Missing-handler WS/HTTP responses change status, JSON shape, or wording
  (clients treat these as capability probes).
* Engine error payloads lose ``request_id`` / ``error_stage_id``.
* Pure-diffusion vs multi-stage init drops an ``app.state`` key, or leaves a
  handler as ``None`` while the route is still registered.

Not covered here (add elsewhere if needed)
------------------------------------------
* Deep per-endpoint success behavior (family UTs).
* Byte-identical helper bodies after a move (P0.2 AST integrity).
* Live GPU / speech byte-identity checks.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import signal
from argparse import Namespace
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any, NoReturn

import janus
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.routing import APIRoute, APIWebSocketRoute
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient
from starlette.datastructures import State
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.types import ASGIApp
from starlette.websockets import WebSocketDisconnect
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3Config
from vllm.config import ModelConfig, StructuredOutputsConfig, VllmConfig
from vllm.config.speech_to_text import SpeechToTextConfig
from vllm.engine.protocol import EngineClient
from vllm.entrypoints.anthropic import api_router as anthropic_api_router
from vllm.entrypoints.anthropic.serving import AnthropicServingMessages
from vllm.entrypoints.generate.base.protocol import DeltaMessage, RequestResponseMetadata
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.completion.serving import OpenAIServingCompletion
from vllm.entrypoints.openai.models.protocol import BaseModelPath
from vllm.entrypoints.openai.models.serving import OpenAIServingModels
from vllm.entrypoints.openai.responses.serving import OpenAIServingResponses
from vllm.entrypoints.serve.engine.protocol import ErrorResponse
from vllm.entrypoints.serve.exception_handling.register import init_exception_handler
from vllm.entrypoints.serve.instrumentator import metrics as metrics_api_router
from vllm.entrypoints.serve.tokenize import api_router as tokenization_api_router
from vllm.entrypoints.serve.tokenize.protocol import DetokenizeResponse, TokenizeResponse, TokenizerInfoResponse
from vllm.entrypoints.speech_to_text.transcription.serving import OpenAIServingTranscription
from vllm.exceptions import RetryableRequestError
from vllm.model_executor import model_loader
from vllm.reasoning import ReasoningParser
from vllm.renderers.hf import HfRenderer
from vllm.sampling_params import SamplingParams
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.engine.exceptions import EngineDeadError, EngineGenerateError
from vllm.v1.engine.input_processor import InputProcessor
from vllm.v1.structured_output import StructuredOutputManager

from tests.engine.test_orchestrator import FakeStageClient, _build_stage_pools
from tests.entrypoints.test_async_omni import get_async_omni_instance
from tests.helpers.serving_chat import make_text_omni_output
from vllm_omni.config.config_factory import StageConfigFactory
from vllm_omni.config.omni_config import VllmOmniConfig
from vllm_omni.config.pipeline_registry import resolve_pipeline_config
from vllm_omni.engine import OmniEngineCoreRequest
from vllm_omni.engine.async_omni_engine import AsyncOmniEngine, StageRuntimeInfo
from vllm_omni.engine.omni_engine_base import OmniEngineBase, _derive_supported_tasks
from vllm_omni.engine.orchestrator import Orchestrator
from vllm_omni.engine.stage_init_utils import extract_stage_metadata_from_omni_stage_config
from vllm_omni.entrypoints.openai import api_server, stores
from vllm_omni.entrypoints.serve.utils import errors as serve_errors
from vllm_omni.request import OmniRequest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@dataclass
class _FakeParallelConfig:
    _api_process_rank: int


@dataclass
class _FakeVllmConfig:
    parallel_config: _FakeParallelConfig


class _FakeModels:
    def __init__(self, *args, **kwargs):
        self.base_model_paths = kwargs.get("base_model_paths") or []

    async def init_static_loras(self):
        return None

    def is_base_model(self, name: str) -> bool:
        return any(model.name == name for model in self.base_model_paths)


@pytest.fixture
def multistage_handler(monkeypatch):
    speech_kwargs = {}

    class _FakeCtor:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs
            self.warmup_calls = 0

        def warmup(self):
            self.warmup_calls += 1

        def _has_ming3_talker_stage(self):
            return False

    class _FakeSpeech(_FakeCtor):
        def __init__(self, *args, **kwargs):
            speech_kwargs.update(kwargs)

        _tts_model_type = None

        async def warmup(self):
            return None

    monkeypatch.setattr(api_server, "load_chat_template", lambda *_a, **_k: None)
    monkeypatch.setattr(api_server, "process_lora_modules", lambda modules, _defaults: modules or [])
    monkeypatch.setattr(api_server, "OpenAIServingModels", _FakeModels)
    monkeypatch.setattr(api_server, "OnlineRenderer", _FakeCtor)
    monkeypatch.setattr(api_server, "OnlineDerenderer", _FakeCtor)
    monkeypatch.setattr(api_server, "OpenAIServingResponses", _FakeCtor)
    monkeypatch.setattr(api_server, "OmniOpenAIServingChat", _FakeCtor)
    monkeypatch.setattr(api_server, "OmniOpenAIServingChatBatch", _FakeCtor)
    monkeypatch.setattr(api_server, "OpenAIServingCompletion", _FakeCtor)
    monkeypatch.setattr(api_server, "ServingPooling", _FakeCtor)
    monkeypatch.setattr(api_server, "OpenAIServingEmbedding", _FakeCtor)
    monkeypatch.setattr(api_server, "ServingClassification", _FakeCtor)
    monkeypatch.setattr(api_server, "ServingScores", _FakeCtor)
    monkeypatch.setattr(api_server, "ServingTokenization", _FakeCtor)
    monkeypatch.setattr(api_server, "OpenAIServingTranscription", _FakeCtor)
    monkeypatch.setattr(api_server, "OpenAIServingTranslation", _FakeCtor)
    monkeypatch.setattr(api_server, "AnthropicServingMessages", _FakeCtor)
    monkeypatch.setattr(api_server, "ServingTokens", _FakeCtor)
    monkeypatch.setattr(api_server, "OmniOpenAIServingSpeech", _FakeSpeech)
    monkeypatch.setattr(api_server, "OmniOpenAIServingAudioGenerate", _FakeCtor)
    monkeypatch.setattr(api_server, "OmniStreamingSpeechHandler", _FakeCtor)
    monkeypatch.setattr(api_server, "create_streaming_video_handler", lambda **_k: _marker("streaming_video"))
    monkeypatch.setattr(api_server, "OmniOpenAIServingVideo", _FakeCtor)

    return {"speech_kwargs": speech_kwargs}


@pytest.fixture
def diffusion_handler(monkeypatch):
    speech_kwargs = {}

    def _for_diffusion_factory(label: str):
        def _factory(cls, *args, **kwargs):
            return _marker(label)

        return classmethod(_factory)

    def _speech_factory(cls, *args, **kwargs):
        speech_kwargs.update(kwargs)
        return _marker("speech")

    monkeypatch.setattr(api_server.OmniOpenAIServingChat, "for_diffusion", _for_diffusion_factory("chat"))
    monkeypatch.setattr(api_server.OmniOpenAIServingChatBatch, "for_diffusion", _for_diffusion_factory("chat_batch"))
    monkeypatch.setattr(
        api_server.OmniOpenAIServingAudioGenerate,
        "for_diffusion",
        _for_diffusion_factory("audio_generate"),
    )
    monkeypatch.setattr(api_server.OmniOpenAIServingVideo, "for_diffusion", _for_diffusion_factory("video"))
    monkeypatch.setattr(api_server.OmniStreamingVideoOutputHandler, "__init__", lambda self, *a, **k: None)
    monkeypatch.setattr(api_server.OmniOpenAIServingSpeech, "for_diffusion", classmethod(_speech_factory))
    monkeypatch.setattr(
        api_server.ServingRealtimeRobotOpenPI,
        "create_policy_server",
        classmethod(lambda cls, *a, **k: _marker("openpi")),
    )

    return {"speech_kwargs": speech_kwargs}


def test_omni_api_worker_sets_parent_death_signal_before_validation(mocker):
    args = _minimal_args(_omni_stage_client_configs=[{"stage_addresses": {}}])
    death_signal = mocker.patch.object(api_server, "set_death_signal")

    with pytest.raises(RuntimeError, match="client configuration"):
        api_server.run_omni_api_server_worker_proc(
            "127.0.0.1:8000",
            mocker.Mock(),
            args,
            {"client_count": 2, "client_index": -1},
        )

    death_signal.assert_called_once_with(signal.SIGTERM)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("disable_compression", "uvicorn_kwargs", "expected_kwargs"),
    [
        (False, {}, {}),
        (False, {"ws_per_message_deflate": True}, {"ws_per_message_deflate": True}),
        (False, {"ws_per_message_deflate": False}, {"ws_per_message_deflate": False}),
        (True, {"ws_per_message_deflate": True}, {"ws_per_message_deflate": False}),
    ],
)
@pytest.mark.parametrize("tracing_mode", ["enabled", "disabled", "no-engine", "no-provider"])
@pytest.mark.parametrize(
    "robot_enabled,configured_size,expected_size",
    [(False, None, None), (True, None, 64 * 1024 * 1024), (True, 4096, 4096)],
)
async def test_omni_run_server_worker_forwards_client_config(
    monkeypatch,
    tracing_mode,
    disable_compression,
    uvicorn_kwargs,
    expected_kwargs,
    robot_enabled,
    configured_size,
    expected_size,
):
    import httpx
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from vllm_omni.tracing import capture_trace_headers

    tracing_enabled = tracing_mode == "enabled"
    if tracing_enabled:
        pytest.importorskip("opentelemetry.instrumentation.fastapi")
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    app = FastAPI()
    app.state.openai_serving_realtime_robot = object() if robot_enabled else None
    app.add_middleware(CORSMiddleware, allow_origins=["http://client"])

    @app.get("/trace")
    async def trace_context():
        return capture_trace_headers()

    app.middleware_stack = app.build_middleware_stack()
    captured: dict[str, object] = {}

    @asynccontextmanager
    async def fake_build_async_omni(*_args, **kwargs):
        captured.update(kwargs)
        engine = _FakeEngineClient(vllm_config=_FakeVllmConfig(_FakeParallelConfig(_api_process_rank=1)))
        if tracing_mode == "no-engine":
            del engine.engine
        elif tracing_mode == "no-provider":
            del engine.engine.tracer_provider
        else:
            engine.engine.tracer_provider = provider if tracing_enabled else None
        yield engine

    monkeypatch.setattr(api_server, "build_async_omni", fake_build_async_omni)
    monkeypatch.setattr(api_server, "build_openai_app", lambda *_args: app)
    monkeypatch.setattr(api_server, "omni_init_app_state", lambda *_args: asyncio.sleep(0))
    monkeypatch.setattr(api_server, "shutdown_unsupported_routes", lambda *_args: None)

    async def fake_storage_start(*, on_expire) -> None:
        assert on_expire == stores.JOB_STORE.remove_many
        return None

    monkeypatch.setattr(api_server.STORAGE_MANAGER, "start", fake_storage_start)

    async def fake_serve_http(app, **kwargs):
        assert app.state.api_server_count == 2
        assert kwargs.get("ws_max_size") == expected_size
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as client:
            for sampled in ("01", "00"):
                parent = f"00-12345678901234567890123456789012-1234567890123456-{sampled}"
                response = await client.get(
                    "/trace",
                    headers={"traceparent": parent, "tracestate": "vendor=state", "origin": "http://client"},
                )
                assert response.status_code == 200
                assert response.headers["access-control-allow-origin"] == "http://client"
                carrier = response.json()
                if tracing_enabled:
                    assert carrier["traceparent"].split("-")[1] == parent.split("-")[1]
                    assert int(carrier["traceparent"].split("-")[3], 16) & 1 == int(sampled, 16)
                    assert carrier["tracestate"] == "vendor=state"
                else:
                    assert carrier == {}
        actual = {key: value for key, value in kwargs.items() if key == "ws_per_message_deflate"}
        assert actual == expected_kwargs
        task = asyncio.create_task(asyncio.sleep(0))
        await asyncio.sleep(0)
        return task

    monkeypatch.setattr(api_server, "serve_http", fake_serve_http)

    args = _minimal_args(model="dummy", disable_websocket_compression=disable_compression)
    config = {"client_count": 2, "client_index": 1, "stage_addresses": {}}

    options = dict(uvicorn_kwargs) if configured_size is None else {**uvicorn_kwargs, "ws_max_size": configured_size}
    await api_server.omni_run_server_worker("127.0.0.1:8000", _FakeSocket(), args, config, **options)
    assert captured["client_config"] is config
    spans = exporter.get_finished_spans()
    assert len(spans) == int(tracing_enabled)
    if tracing_enabled:
        assert spans[0].parent.span_id == int("1234567890123456", 16)
    provider.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("disable_compression", "uvicorn_kwargs", "expected_deflate"),
    [
        (False, {}, False),
        (False, {"ws_per_message_deflate": True}, True),
        (True, {"ws_per_message_deflate": True}, False),
    ],
)
async def test_omni_run_server_worker_disables_ws_deflate_by_default_for_duplex(
    monkeypatch,
    disable_compression,
    uvicorn_kwargs,
    expected_deflate,
):
    app = FastAPI()

    class _FakeDuplexEngineClient(api_server.DuplexOmni):
        weight_transfer_enabled = False

        def __init__(self) -> None:
            self.engine = SimpleNamespace(
                tracer_provider=None,
                duplex_frontend_group_count=0,
            )
            self._vllm_config = _FakeVllmConfig(_FakeParallelConfig(_api_process_rank=0))

        @property
        def stage_configs(self):
            return []

        @property
        def endpoint_restrictions(self):
            return {}

        def get_diffusion_od_config(self):
            return None

        async def get_vllm_config(self):
            return self._vllm_config

        async def get_supported_tasks(self) -> tuple[str, ...]:
            return ("generate",)

    @asynccontextmanager
    async def fake_build_async_omni(*_args, **_kwargs):
        yield _FakeDuplexEngineClient()

    captured_kwargs: dict[str, object] = {}

    async def fake_serve_http(_app, **kwargs):
        captured_kwargs.update(kwargs)
        task = asyncio.create_task(asyncio.sleep(0))
        await asyncio.sleep(0)
        return task

    monkeypatch.setattr(api_server, "build_async_omni", fake_build_async_omni)
    monkeypatch.setattr(api_server, "build_openai_app", lambda *_args: app)
    monkeypatch.setattr(api_server, "omni_init_app_state", lambda *_args: asyncio.sleep(0))
    monkeypatch.setattr(api_server, "shutdown_unsupported_routes", lambda *_args: None)
    monkeypatch.setattr(api_server.STORAGE_MANAGER, "start", lambda *, on_expire: asyncio.sleep(0))
    monkeypatch.setattr(api_server, "serve_http", fake_serve_http)

    args = _minimal_args(model="dummy", disable_websocket_compression=disable_compression)
    await api_server.omni_run_server_worker("127.0.0.1:8000", _FakeSocket(), args, None, **uvicorn_kwargs)

    assert captured_kwargs["ws_per_message_deflate"] is expected_deflate


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cli_options, request_headers, expected_status, expected_origin",
    [
        pytest.param([], {}, 400, None, id="default"),
        pytest.param(
            ["--allowed-origins", '["http://localhost:8000"]'],
            {},
            200,
            "http://localhost:8000",
            id="allowed-origin",
        ),
        pytest.param(
            ["--allowed-origins", '["http://localhost:8000"]'],
            {"Origin": "http://localhost:8001"},
            400,
            None,
            id="unlisted-origin",
        ),
        pytest.param(
            ["--allowed-origins", '["http://localhost:8000"]', "--allowed-methods", '["GET"]'],
            {"Access-Control-Request-Method": "DELETE"},
            400,
            "http://localhost:8000",
            id="disallowed-method",
        ),
        pytest.param(
            ["--allowed-origins", '["http://localhost:8000"]', "--allowed-headers", '["Content-Type"]'],
            {"Access-Control-Request-Headers": "x-unlisted-header"},
            400,
            "http://localhost:8000",
            id="disallowed-header",
        ),
        pytest.param(
            ["--allowed-origins", '["http://localhost:8000"]', "--allow-credentials"],
            {},
            200,
            "http://localhost:8000",
            id="credentials",
        ),
    ],
)
async def test_omni_worker_preserves_cli_cors_policy(
    mocker, cli_options, request_headers, expected_status, expected_origin
):
    """Exercise real CLI -> upstream app -> Omni routes, without a model.

    Catch dropped CORS options, permissive defaults, and middleware lost when
    Omni replaces upstream routes. CORS controls browser access, not whether
    an ordinary HTTP request executes.
    """
    import httpx

    from vllm_omni.entrypoints.cli.serve import OmniServeCommand
    from vllm_omni.utils.tracking_parser import TrackingArgumentParser

    parser = TrackingArgumentParser()
    OmniServeCommand().subparser_init(parser.add_subparsers(dest="command"))
    args = parser.parse_args(["serve", "dummy", "--omni", *cli_options])

    @asynccontextmanager
    async def fake_engine(*_args, **_kwargs):
        yield _FakeEngineClient(vllm_config=_FakeVllmConfig(_FakeParallelConfig(_api_process_rank=0)))

    mocker.patch.object(api_server, "build_async_omni", fake_engine)
    mocker.patch.object(api_server, "omni_init_app_state", new_callable=mocker.AsyncMock)
    mocker.patch.object(api_server.STORAGE_MANAGER, "start", new_callable=mocker.AsyncMock)

    async def exercise_http(app, **_kwargs):
        headers = {
            "Origin": "http://localhost:8000",
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "authorization",
            **request_headers,
        }
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://server") as client:
            # CORS controls browser access; it does not reject ordinary HTTP requests.
            response = await client.get("/v1/models", headers={"Origin": headers["Origin"]})
            assert response.status_code == 200
            assert response.json() == {"object": "list", "data": []}
            assert response.headers.get("access-control-allow-origin") == expected_origin
            assert response.headers.get("access-control-allow-credentials") == (
                "true" if "--allow-credentials" in cli_options else None
            )

            preflight = await client.options("/v1/models", headers=headers)
            assert preflight.status_code == expected_status
            assert preflight.headers.get("access-control-allow-origin") == expected_origin
        return asyncio.create_task(asyncio.sleep(0))

    listener = mocker.patch.object(api_server, "serve_http", side_effect=exercise_http)
    sock = _FakeSocket()
    root_logger = logging.getLogger()
    original_level = root_logger.level
    try:
        await api_server.omni_run_server_worker("127.0.0.1:8091", sock, args)
    finally:
        # Building the real app imports SageMaker standards, which changes root logging.
        root_logger.setLevel(original_level)
    listener.assert_awaited_once()
    assert sock.closed


# FastAPI/Starlette auto-adds HEAD on every GET route. Including HEAD here
# would invent ("HEAD", path) entries for every GET and fail the current census.
# TODO: extend this set and the expected census if @router.head / @router.options appear.
_HTTP_METHODS = {"GET", "POST", "DELETE", "PUT", "PATCH"}


def test_profiler_endpoints_detect_typed_stage_config():
    stage = SimpleNamespace(profiler_config=SimpleNamespace(profiler="torch"))

    assert api_server._should_enable_profiler_endpoints([stage])


# Exact Omni router census on main. Update intentionally when routes change.
_EXPECTED_ROUTER_ROUTES = {
    ("GET", "/api/v1/models"),
    ("WEBSOCKET", "/api/v1/session"),
    ("WEBSOCKET", "/api/v1/session/{model_id:path}"),
    ("POST", "/v1/chat/completions"),
    ("POST", "/v1/chat/completions/batch"),
    ("POST", "/v1/audio/speech"),
    ("POST", "/v1/audio/speech/batch"),
    ("POST", "/v1/audio/generate"),
    ("GET", "/v1/audio/voices"),
    ("POST", "/v1/audio/voices"),
    ("DELETE", "/v1/audio/voices/{name}"),
    ("WEBSOCKET", "/v1/audio/speech/stream"),
    ("WEBSOCKET", "/v1/video/chat/stream"),
    ("WEBSOCKET", "/v1/realtime/video"),
    ("WEBSOCKET", "/v1/realtime"),
    ("WEBSOCKET", "/v1/realtime/robot/openpi"),
    ("POST", "/v1/run"),
    ("WEBSOCKET", "/v1/live/sessions"),
    ("POST", "/v1/realtime/sessions"),
    ("POST", "/v1/realtime/sessions/{session_id}/step"),
    ("POST", "/v1/realtime/sessions/{session_id}/reset"),
    ("POST", "/v1/realtime/sessions/{session_id}/close"),
    ("GET", "/v1/realtime/sessions/{session_id}/status"),
    ("GET", "/health"),
    ("GET", "/v1/models"),
    ("POST", "/v1/images"),
    ("GET", "/v1/images"),
    ("GET", "/v1/images/{job_id}"),
    ("GET", "/v1/images/{job_id}/content"),
    ("DELETE", "/v1/images/{job_id}"),
    ("POST", "/v1/images/generations"),
    ("POST", "/v1/images/edits"),
    ("POST", "/v1/images/segmentations"),
    ("POST", "/v1/videos/segmentations"),
    ("POST", "/v1/videos/depth"),
    ("POST", "/v1/videos/bodies"),
    ("POST", "/v1/videos"),
    ("POST", "/v1/videos/sync"),
    ("GET", "/v1/videos"),
    ("GET", "/v1/videos/{video_id}"),
    ("DELETE", "/v1/videos/{video_id}"),
    ("GET", "/v1/videos/{video_id}/content"),
    ("POST", "/v1/omni/sleep"),
    ("POST", "/v1/omni/wakeup"),
}
_EXPECTED_PROFILER_ROUTES = {
    ("POST", "/start_profile"),
    ("POST", "/stop_profile"),
}

# App-state keys that must remain available across refactor phases.
# Presence is not enough: "not wired" is written as ``state.X = None``.
_CAN_BE_NONE = {
    "openai_serving_audio_generate",
    "openai_serving_speech",
    "openai_serving_video",
    "openai_serving_realtime_robot",
    "rl_rollout_serving",
    "openai_serving_chat",
    "openai_serving_chat_batch",
}
_DIFFUSION_APP_STATE_KEYS = {
    "engine_client",
    "log_stats",
    "args",
    "sleeping_stages",
    "supported_tasks",
    "stage_configs",
    "vllm_config",
    "diffusion_engine",
    "openai_serving_models",
    "serving_tokenization",
    "openai_serving_chat",
    "openai_serving_chat_batch",
    "openai_serving_speech",
    "openai_serving_audio_generate",
    "openai_serving_video",
    "openai_streaming_video_output",
    "openai_serving_duplex",
    "openai_streaming_speech",
    "openai_streaming_video",
    "openai_serving_realtime_robot",
    "anthropic_serving_messages",
    "rl_rollout_serving",
    "run_serving",
    "enable_server_load_tracking",
    "server_load_metrics",
}
_DIFFUSION_MUST_BE_NONE = {
    "vllm_config",
    "serving_tokenization",
    "openai_serving_duplex",
    "openai_streaming_video",
    "openai_streaming_speech",
}
_DIFFUSION_CAN_BE_NONE = _CAN_BE_NONE.copy()
_DIFFUSION_CAN_BE_NONE.add("openai_streaming_video_output")
_DIFFUSION_MUST_BE_WIRED = _DIFFUSION_APP_STATE_KEYS - _DIFFUSION_MUST_BE_NONE - _DIFFUSION_CAN_BE_NONE

_MULTISTAGE_APP_STATE_KEYS = {
    "engine_client",
    "log_stats",
    "args",
    "sleeping_stages",
    "supported_tasks",
    "stage_configs",
    "vllm_config",
    "openai_serving_models",
    "serving_tokenization",
    "online_renderer",
    "openai_serving_chat",
    "openai_serving_chat_batch",
    "openai_serving_speech",
    "openai_serving_audio_generate",
    "openai_streaming_speech",
    "openai_streaming_video",
    "openai_serving_duplex",
    "openai_serving_video",
    "openai_serving_realtime_robot",
    "rl_rollout_serving",
    "run_serving",
    "enable_server_load_tracking",
    "server_load_metrics",
}
# The OpenPI robot server is None unless the policy declares policy_server_config.
_MULTISTAGE_MUST_BE_NONE = {
    "openai_serving_duplex",
}
_MULTISTAGE_CAN_BE_NONE = _CAN_BE_NONE.copy()
_MULTISTAGE_CAN_BE_NONE.add("openai_streaming_speech")
_MULTISTAGE_CAN_BE_NONE.add("openai_streaming_video")
_MULTISTAGE_MUST_BE_WIRED = _MULTISTAGE_APP_STATE_KEYS - _MULTISTAGE_MUST_BE_NONE - _MULTISTAGE_CAN_BE_NONE


def _route_entries(routes) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    for route in routes:
        if isinstance(route, APIRoute):
            for method in sorted((route.methods or set()) & _HTTP_METHODS):
                entries.append((method, route.path))
        elif isinstance(route, APIWebSocketRoute):
            entries.append(("WEBSOCKET", route.path))
    return entries


def _route_manifest(routes) -> set[tuple[str, str]]:
    return set(_route_entries(routes))


def _assert_unique_route_entries(routes) -> None:
    entries = _route_entries(routes)
    duplicates = sorted({item for item in entries if entries.count(item) > 1})
    assert not duplicates, f"duplicate route registrations: {duplicates}"


def _matching_http_routes(routes, method: str, path: str) -> list[APIRoute]:
    return [
        route
        for route in routes
        if isinstance(route, APIRoute) and route.path == path and method in (route.methods or set())
    ]


def _single_http_route(routes, method: str, path: str) -> APIRoute:
    matches = _matching_http_routes(routes, method, path)
    assert len(matches) == 1, f"expected exactly one {method} {path}, got {len(matches)}"
    return matches[0]


def _assert_app_state_snapshot(
    state,
    *,
    expected_keys: set[str],
    must_be_wired: set[str],
    must_be_none: set[str],
) -> None:
    assert must_be_wired.isdisjoint(must_be_none)
    assert must_be_wired | must_be_none <= expected_keys
    present = {key for key in expected_keys if hasattr(state, key)}
    assert present == expected_keys
    not_wired = sorted(key for key in must_be_wired if getattr(state, key) is None)
    assert not not_wired, f"app.state keys registered but not wired: {not_wired}"
    unexpectedly_set = sorted(key for key in must_be_none if getattr(state, key) is not None)
    assert not unexpectedly_set, f"app.state keys expected to stay None: {unexpectedly_set}"


def _minimal_args(**overrides) -> SimpleNamespace:
    args = SimpleNamespace(
        tool_parser_plugin=None,
        reasoning_parser_plugin=None,
        reasoning_parser=None,
        structured_outputs_config=SimpleNamespace(reasoning_parser=None),
        enable_ssl_refresh=False,
        host="127.0.0.1",
        port=8000,
        uvicorn_log_level="info",
        disable_uvicorn_access_log=True,
        ssl_keyfile=None,
        ssl_certfile=None,
        ssl_ca_certs=None,
        ssl_cert_reqs=0,
        ssl_ciphers=None,
        h11_max_incomplete_event_size=None,
        h11_max_header_count=None,
        log_config_file=None,
        disable_access_log_for_endpoints=None,
        disable_log_stats=True,
        enable_log_requests=False,
        max_log_len=None,
        served_model_name=None,
        model="demo-model",
        enable_server_load_tracking=False,
        log_error_stack=False,
        chat_template=None,
        chat_template_content_format="auto",
        trust_request_chat_template=False,
        tool_server=None,
        lora_modules=None,
        response_role="assistant",
        default_chat_template_kwargs=None,
        return_tokens_as_token_ids=False,
        enable_auto_tool_choice=False,
        exclude_tools_when_tool_choice_none=False,
        tool_call_parser=None,
        enable_prompt_tokens_details=False,
        enable_force_include_usage=False,
        enable_log_outputs=False,
        enable_log_deltas=False,
        tokens_only=False,
        shutdown_timeout=0,
        stage_configs_path=None,
        deploy_config=None,
        stage_id=None,
        omni_master_address=None,
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def _request_for(app: FastAPI, *, method: str = "GET", path: str = "/") -> Request:
    return Request(
        {
            "type": "http",
            "method": method,
            "path": path,
            "headers": [],
            "app": app,
            "state": {},
        }
    )


class _FakeSocket:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


@pytest.mark.asyncio
@pytest.mark.parametrize("warmup", ["disabled", "success", "failure", "unsupported"])
async def test_video_output_warmup_gates_http_startup(monkeypatch, warmup):
    events = []
    app = FastAPI()

    @asynccontextmanager
    async def build_engine(*_args, **_kwargs):
        try:
            yield _FakeEngineClient()
        finally:
            events.append("engine_closed")

    async def run_warmup(path, *, timeout):
        assert path == "warmup.json"
        assert timeout == 90
        events.append("warmup_started")
        await asyncio.sleep(0)
        if warmup == "failure":
            raise RuntimeError("warmup failed")
        events.append("warmup_done")

    async def init_state(engine, state, args):
        state.engine_client = engine
        state.openai_streaming_video_output = None if warmup == "unsupported" else SimpleNamespace(warmup=run_warmup)

    async def serve(app, **kwargs):
        events.append("http_started")
        return asyncio.create_task(asyncio.sleep(0))

    monkeypatch.setattr(api_server, "build_async_omni", build_engine)
    monkeypatch.setattr(api_server, "build_openai_app", lambda *_: app)
    monkeypatch.setattr(api_server, "omni_init_app_state", init_state)
    monkeypatch.setattr(api_server, "shutdown_unsupported_routes", lambda *_: None)
    monkeypatch.setattr(api_server.STORAGE_MANAGER, "start", lambda *, on_expire: asyncio.sleep(0))
    monkeypatch.setattr(api_server, "serve_http", serve)
    args = _minimal_args(
        video_output_warmup=None if warmup == "disabled" else "warmup.json",
        video_output_warmup_timeout=90,
    )
    if warmup in {"failure", "unsupported"}:
        with pytest.raises((RuntimeError, ValueError)):
            await api_server.omni_run_server_worker("127.0.0.1:8000", _FakeSocket(), args)
        assert "http_started" not in events
    else:
        await api_server.omni_run_server_worker("127.0.0.1:8000", _FakeSocket(), args)
        assert events == (
            ["http_started", "engine_closed"]
            if warmup == "disabled"
            else ["warmup_started", "warmup_done", "http_started", "engine_closed"]
        )
    assert events[-1] == "engine_closed"


class _FakeEngineClient:
    config_path: str | None = None

    def __init__(
        self,
        *,
        stage_configs=None,
        endpoint_restrictions=None,
        vllm_config=None,
        supported_tasks=None,
        session_only=False,
    ) -> None:
        self.engine = object.__new__(OmniEngineBase)
        self.engine.tracer_provider = None
        self.stage_configs = stage_configs if stage_configs is not None else []
        self.endpoint_restrictions = endpoint_restrictions if endpoint_restrictions is not None else {}
        self.session_only = session_only
        self.model_config = None if session_only else SimpleNamespace()
        self.input_processor = object()
        self.renderer = object()
        self.errored = False
        self.vllm_config = vllm_config
        self.supported_tasks = supported_tasks if supported_tasks is not None else ("generate",)

    async def get_vllm_config(self):
        return self.vllm_config

    async def get_supported_tasks(self) -> tuple[str, ...]:
        return self.supported_tasks

    async def get_tokenizer(self):
        return SimpleNamespace(chat_template="dummy")

    async def check_health(self) -> None:
        return None


async def _serve_assembled_app(
    monkeypatch, engine_client: _FakeEngineClient, args: SimpleNamespace | None = None
) -> ASGIApp:
    """Run the real API server assembly on fakes and return the ASGI app it would serve."""
    served: list[ASGIApp] = []

    def fake_build_openai_app(args, supported_tasks):
        # The upstream app carries vLLM's real /metrics routes.
        app = FastAPI()
        metrics_api_router.attach_router(app)
        return app

    @asynccontextmanager
    async def fake_build_async_omni(*_args, **_kwargs):
        yield engine_client

    async def fake_omni_init_app_state(engine_client, state, args):
        state.engine_client = engine_client

    async def fake_serve_http(app, **_kwargs):
        served.append(app)
        task = asyncio.create_task(asyncio.sleep(0))
        await asyncio.sleep(0)
        return task

    monkeypatch.setattr(api_server, "shutdown_unsupported_routes", lambda app, restrictions: None)
    monkeypatch.setattr(api_server, "build_openai_app", fake_build_openai_app)
    monkeypatch.setattr(api_server, "build_async_omni", fake_build_async_omni)
    monkeypatch.setattr(api_server, "omni_init_app_state", fake_omni_init_app_state)
    monkeypatch.setattr(
        api_server,
        "STORAGE_MANAGER",
        SimpleNamespace(start=lambda *, on_expire: asyncio.sleep(0), stop=lambda: asyncio.sleep(0)),
    )
    monkeypatch.setattr(api_server, "serve_http", fake_serve_http)
    await api_server.omni_run_server_worker("127.0.0.1:8000", _FakeSocket(), args or _minimal_args())
    (app,) = served
    return app


_WORKER_EXIT_TIMEOUT_S = 10.0
_TASK_CLEANUP_TIMEOUT_S = 2.0


@asynccontextmanager
async def _worker_watchdog(
    worker: asyncio.Task[None],
    *,
    extra_tasks: Callable[[], Sequence[asyncio.Task[None] | None]] | None = None,
    timeout: float = _WORKER_EXIT_TIMEOUT_S,
    cleanup_timeout: float = _TASK_CLEANUP_TIMEOUT_S,
) -> AsyncIterator[Callable[[], Awaitable[None]]]:
    async def await_worker() -> None:
        done, pending = await asyncio.wait({worker}, timeout=timeout)
        assert worker in done, f"worker task still pending after {timeout:.2f}s: {pending}"
        await worker

    try:
        yield await_worker
    finally:
        tasks = [
            task
            for task in dict.fromkeys((worker, *(extra_tasks() if extra_tasks is not None else ())))
            if task is not None
        ]
        pending = [task for task in tasks if not task.done()]
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.wait(pending, timeout=cleanup_timeout)
        for task in tasks:
            if task.done() and not task.cancelled():
                task.exception()


@pytest.mark.asyncio
@pytest.mark.parametrize("exit_path", ["normal", "app_init", "config", "http_start", "http_run", "cancelled"])
async def test_server_worker_closes_storage_and_socket_on_exit(monkeypatch, mocker, exit_path):
    events = []
    http_running = asyncio.Event()
    sock = _FakeSocket()
    close_socket = mocker.spy(sock, "close")
    worker: asyncio.Task[None] | None = None
    http_task: asyncio.Task[None] | None = None

    @asynccontextmanager
    async def build_engine(*_args, **_kwargs):
        try:
            yield _FakeEngineClient()
        finally:
            events.append("engine_closed")

    async def init_state(engine, state, _args):
        if exit_path == "app_init":
            raise RuntimeError("app_init failed")
        state.engine_client = engine

    async def get_config(_engine):
        if exit_path == "config":
            raise RuntimeError("config failed")
        return None

    async def start_storage(*, on_expire):
        assert on_expire == stores.JOB_STORE.remove_many
        events.append("storage_started")

    async def stop_storage():
        events.append("storage_stopped")

    async def serve_http(_app, **_kwargs):
        nonlocal http_task
        if exit_path == "http_start":
            raise RuntimeError("http_start failed")

        async def run_http():
            http_running.set()
            if exit_path == "http_run":
                raise RuntimeError("http_run failed")
            if exit_path == "cancelled":
                assert worker is not None
                asyncio.get_running_loop().call_soon(worker.cancel)
                await asyncio.Future()
            events.append("http_finished")

        http_task = asyncio.create_task(run_http())
        return http_task

    storage_start = mocker.AsyncMock(side_effect=start_storage)
    storage_stop = mocker.AsyncMock(side_effect=stop_storage)
    monkeypatch.setattr(api_server, "build_async_omni", build_engine)
    monkeypatch.setattr(api_server, "build_openai_app", lambda *_args: FastAPI())
    monkeypatch.setattr(api_server, "omni_init_app_state", init_state)
    monkeypatch.setattr(api_server.openai_app_state, "_get_vllm_config", get_config)
    monkeypatch.setattr(api_server, "shutdown_unsupported_routes", lambda *_args: None)
    monkeypatch.setattr(api_server, "STORAGE_MANAGER", SimpleNamespace(start=storage_start, stop=storage_stop))
    monkeypatch.setattr(api_server, "serve_http", serve_http)

    worker = asyncio.create_task(api_server.omni_run_server_worker("127.0.0.1:8000", sock, _minimal_args()))
    async with _worker_watchdog(worker, extra_tasks=lambda: (http_task,)) as await_worker:
        if exit_path == "normal":
            await await_worker()
        elif exit_path == "cancelled":
            with pytest.raises(asyncio.CancelledError):
                await await_worker()
            assert http_running.is_set()
            assert http_task is not None and http_task.cancelled()
        else:
            with pytest.raises(RuntimeError, match=f"{exit_path} failed"):
                await await_worker()

    close_socket.assert_called_once_with()
    assert sock.closed
    assert events[-1] == "engine_closed"
    if exit_path == "app_init":
        storage_start.assert_not_awaited()
        storage_stop.assert_not_awaited()
    else:
        storage_start.assert_awaited_once_with(on_expire=stores.JOB_STORE.remove_many)
        storage_stop.assert_awaited_once_with()
        assert events.index("storage_started") < events.index("storage_stopped") < events.index("engine_closed")
    if exit_path == "normal":
        assert events.index("http_finished") < events.index("storage_stopped")


@pytest.mark.asyncio
async def test_server_worker_watchdog_reports_pending_worker_within_deadline():
    worker_started = asyncio.Event()
    http_started = asyncio.Event()
    cancel_started = asyncio.Event()
    release_cancel = asyncio.Event()

    async def hung_worker() -> None:
        worker_started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            cancel_started.set()
            await release_cancel.wait()
            raise

    async def independent_http() -> None:
        http_started.set()
        await asyncio.Future()

    worker = asyncio.create_task(hung_worker())
    http_task = asyncio.create_task(independent_http())
    watchdog_timeout = 0.05
    cleanup_timeout = 0.05
    loop = asyncio.get_running_loop()

    try:
        await asyncio.gather(worker_started.wait(), http_started.wait())
        start = loop.time()
        with pytest.raises(AssertionError, match="worker task still pending"):
            async with _worker_watchdog(
                worker,
                extra_tasks=lambda: (http_task,),
                timeout=watchdog_timeout,
                cleanup_timeout=cleanup_timeout,
            ) as await_worker:
                await await_worker()

        elapsed = loop.time() - start
        assert elapsed < _TASK_CLEANUP_TIMEOUT_S
        assert cancel_started.is_set()
        assert not worker.done()
        assert http_task.cancelled()
    finally:
        release_cancel.set()
        if not cancel_started.is_set() and not worker.done():
            worker.cancel()
        if not http_task.done():
            http_task.cancel()
        await asyncio.gather(worker, http_task, return_exceptions=True)

    assert worker.cancelled()


def _marker(name: str):
    return SimpleNamespace(name=name)


def test_router_route_manifest_is_explicit_and_complete() -> None:
    """Lock the Omni + profiler router census.

    Fails if a route is added/removed/renamed, a method changes, or a
    WebSocket path disappears during helper/router moves. Also fails if the
    same public route is registered more than once, which a set manifest alone
    would collapse.
    """
    # TODO(P0.3): retarget this object-level census when routes move onto family
    # routers. The assembled-app census is the client-facing lock that must survive.
    _assert_unique_route_entries(api_server.router.routes)
    _assert_unique_route_entries(api_server.profiler_router.routes)
    assert _route_manifest(api_server.router.routes) == _EXPECTED_ROUTER_ROUTES
    assert _route_manifest(api_server.profiler_router.routes) == _EXPECTED_PROFILER_ROUTES


def test_router_openapi_paths_cover_http_manifest() -> None:
    """Lock that OpenAPI advertises every HTTP census route/method.

    Fails if a decorator still registers a route but OpenAPI loses the path
    (or method), e.g. after moving route bodies / response models.
    """
    app = FastAPI()
    app.include_router(api_server.router)
    app.include_router(api_server.profiler_router)
    paths = app.openapi().get("paths", {})

    http_routes = {
        (method, path) for method, path in _EXPECTED_ROUTER_ROUTES | _EXPECTED_PROFILER_ROUTES if method != "WEBSOCKET"
    }
    for method, path in sorted(http_routes):
        assert path in paths, f"missing OpenAPI path {path}"
        assert method.lower() in paths[path], f"missing OpenAPI method {method} {path}"


@pytest.mark.parametrize(
    ("stage_configs", "expected"),
    [
        (None, False),
        ([], False),
        ([{}], False),
        ([{"engine_args": None}], False),
        ([{"engine_args": {}}], False),
        ([{"engine_args": {"profiler_config": None}}], False),
        ([{"engine_args": {"profiler_config": {}}}], False),
        ([{"engine_args": {"profiler_config": {"profiler": None}}}], False),
        ([{"engine_args": {"profiler_config": {"profiler": "torch"}}}], True),
        ([{"engine_args": {"profiler_config": {"profiler": "cuda"}}}], True),
        # Attribute-style stage/engine_args/profiler_config, not just dicts.
        (
            [SimpleNamespace(engine_args=SimpleNamespace(profiler_config=SimpleNamespace(profiler="torch")))],
            True,
        ),
        (
            [SimpleNamespace(engine_args=SimpleNamespace(profiler_config=None))],
            False,
        ),
        # Any stage enabling the profiler is enough.
        (
            [{"engine_args": {}}, {"engine_args": {"profiler_config": {"profiler": "torch"}}}],
            True,
        ),
    ],
)
def test_should_enable_profiler_endpoints_matches_stage_config(stage_configs, expected: bool) -> None:
    """Lock the gate that decides whether /start_profile is registered.

    vLLM-Omni enables the profiler endpoints from the stage config, matching
    upstream vLLM v0.16.0+. Fails if the gate starts accepting a stage that
    only half-declares ``profiler_config`` (present but with no ``profiler``),
    stops supporting attribute-style configs, or stops scanning every stage.
    """
    assert api_server._should_enable_profiler_endpoints(stage_configs) is expected


@pytest.mark.asyncio
async def test_api_server_assembly_replaces_upstream_routes_and_mounts_omni_router(monkeypatch) -> None:
    """Lock worker assembly: override, mount, storage, handlers, full census.

    Fails if assembly stops replacing upstream chat/batch/models/health/profiler,
    deletes unrelated upstream routes, forgets Omni/profiler mounts, skips
    storage start, or drops Omni ``EngineDeadError`` / ``EngineGenerateError``
    handlers.
    """
    captured: dict[str, object] = {}

    def fake_build_openai_app(args, supported_tasks):
        app = FastAPI()

        @app.post("/v1/chat/completions")
        async def upstream_chat():
            return {"owner": "upstream"}

        @app.post("/v1/chat/completions/batch")
        async def upstream_batch():
            return {"owner": "upstream"}

        @app.get("/v1/models")
        async def upstream_models():
            return {"owner": "upstream"}

        @app.get("/health")
        async def upstream_health():
            return {"owner": "upstream"}

        @app.post("/start_profile")
        async def upstream_start_profile():
            return {"owner": "upstream"}

        @app.post("/stop_profile")
        async def upstream_stop_profile():
            return {"owner": "upstream"}

        @app.get("/v1/upstream-only")
        async def upstream_only():
            return {"owner": "upstream"}

        captured["supported_tasks"] = supported_tasks
        return app

    @asynccontextmanager
    async def fake_build_async_omni(*_args, **_kwargs):
        yield _FakeEngineClient(
            stage_configs=[{"engine_args": {"profiler_config": {"profiler": "torch"}}}],
            vllm_config=SimpleNamespace(parallel_config=SimpleNamespace(_api_process_rank=0)),
        )

    async def fake_omni_init_app_state(engine_client, state, args):
        state.engine_client = engine_client
        state.initialized_by_omni = True
        state.openai_serving_video = SimpleNamespace(
            shutdown=lambda: captured.__setitem__("video_shutdown", True),
        )
        state.openai_serving_speech = SimpleNamespace(
            shutdown=lambda: captured.__setitem__("speech_shutdown", True),
        )

    async def fake_storage_start(*, on_expire):
        assert on_expire == stores.JOB_STORE.remove_many
        captured["storage_started"] = True

    async def fake_storage_stop():
        captured["storage_stopped"] = True

    async def fake_serve_http(app, **_kwargs):
        captured["served_app"] = app
        task = asyncio.create_task(asyncio.sleep(0))
        await asyncio.sleep(0)
        return task

    monkeypatch.setattr(api_server, "build_openai_app", fake_build_openai_app)
    monkeypatch.setattr(api_server, "build_async_omni", fake_build_async_omni)
    monkeypatch.setattr(api_server, "omni_init_app_state", fake_omni_init_app_state)
    monkeypatch.setattr(
        api_server,
        "shutdown_unsupported_routes",
        lambda app, restrictions: captured.setdefault("restrictions", restrictions),
    )
    monkeypatch.setattr(
        api_server, "STORAGE_MANAGER", SimpleNamespace(start=fake_storage_start, stop=fake_storage_stop)
    )
    monkeypatch.setattr(api_server, "serve_http", fake_serve_http)

    sock = _FakeSocket()
    await api_server.omni_run_server_worker("127.0.0.1:8000", sock, _minimal_args())

    served_wrapper = captured["served_app"]
    # Timestamp middleware wraps the FastAPI app.
    assert hasattr(served_wrapper, "_inner")
    served_app = served_wrapper._inner
    routes = served_app.routes
    _assert_unique_route_entries(routes)
    manifest = _route_manifest(routes)

    assert captured["supported_tasks"] == ("generate",)
    assert captured["storage_started"] is True
    assert captured["storage_stopped"] is True
    assert captured["restrictions"] == {}
    assert captured["video_shutdown"] is True
    assert captured["speech_shutdown"] is True
    assert sock.closed is True
    assert served_app.state.initialized_by_omni is True

    # Upstream override: unrelated route kept; Omni owns overridden pairs once.
    # Endpoint identity ensures the surviving route is the Omni handler, not
    # the fake upstream handler with the same method/path.
    assert ("GET", "/v1/upstream-only") in manifest
    assert _single_http_route(routes, "POST", "/v1/chat/completions").endpoint is api_server.create_chat_completion
    assert (
        _single_http_route(routes, "POST", "/v1/chat/completions/batch").endpoint
        is api_server.create_batch_chat_completion
    )
    assert _single_http_route(routes, "GET", "/v1/models").endpoint is api_server.show_available_models
    assert _single_http_route(routes, "GET", "/health").endpoint is api_server.health
    assert _single_http_route(routes, "POST", "/start_profile").endpoint is api_server.start_profile
    assert _single_http_route(routes, "POST", "/stop_profile").endpoint is api_server.stop_profile

    # Assembled app includes Omni router HTTP/WS surface + profiler.
    for item in _EXPECTED_ROUTER_ROUTES:
        assert item in manifest, f"assembled app missing {item}"
    assert ("POST", "/start_profile") in manifest
    assert ("POST", "/stop_profile") in manifest

    assert served_app.exception_handlers[EngineGenerateError]
    assert served_app.exception_handlers[EngineDeadError]

    # Light OpenAPI check on the assembled FastAPI app (not the ASGI wrapper).
    openapi_paths = served_app.openapi().get("paths", {})
    assert "/v1/chat/completions" in openapi_paths
    assert "/v1/models" in openapi_paths
    assert "/health" in openapi_paths


@pytest.mark.asyncio
async def test_session_only_frontend_starts_without_prefill_generation(monkeypatch) -> None:
    @asynccontextmanager
    async def build_engine(*_args, **_kwargs):
        yield _FakeEngineClient(session_only=True)

    async def serve_http(_app, **_kwargs):
        return asyncio.create_task(asyncio.sleep(0))

    monkeypatch.setattr(api_server, "build_openai_app", lambda *_args: FastAPI())
    monkeypatch.setattr(api_server, "build_async_omni", build_engine)
    monkeypatch.setattr(api_server, "omni_init_app_state", lambda *_args: asyncio.sleep(0))
    monkeypatch.setattr(api_server, "serve_http", serve_http)
    monkeypatch.setattr(api_server.STORAGE_MANAGER, "start", lambda **_kwargs: asyncio.sleep(0))

    args = _minimal_args()
    await api_server.omni_run_server_worker("127.0.0.1:8000", _FakeSocket(), args)


@pytest.mark.asyncio
async def test_profiler_env_var_without_stage_config_warns_and_skips_routes(monkeypatch, caplog) -> None:
    """Lock the not-silent behavior when only ``VLLM_TORCH_PROFILER_DIR`` is set.

    That variable was removed in vLLM v0.16.0 when profiling moved to
    ``ProfilerConfig``. Omni reads it only as a migration diagnostic: a stale
    value left in an environment or script is inert. Without this warning it
    looks identical to a working setup: server starts, nothing logged,
    /start_profile 404s. Fails if the routes get mounted from the env var
    alone, or if the migration warning stops being emitted.
    """

    monkeypatch.setenv("VLLM_TORCH_PROFILER_DIR", "/tmp/omni-profiler-traces")
    # No stage declares profiler_config, so the gate must stay closed.
    engine_client = _FakeEngineClient(
        stage_configs=[{"engine_args": {}}],
        vllm_config=_FakeVllmConfig(_FakeParallelConfig(_api_process_rank=0)),
    )
    with caplog.at_level(logging.WARNING):
        served = await _serve_assembled_app(monkeypatch, engine_client)

    served_app = served._inner  # type: ignore[attr-defined]
    manifest = _route_manifest(served_app.routes)
    assert ("POST", "/start_profile") not in manifest
    assert ("POST", "/stop_profile") not in manifest
    assert "VLLM_TORCH_PROFILER_DIR" in caplog.text
    assert "profiler_config" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("has_tokenization", [False, True], ids=["diffusion", "autoregressive"])
@pytest.mark.parametrize("tokenizer_info_enabled", [False, True], ids=["no-info", "info"])
async def test_api_server_assembly_exposes_only_supported_tokenization_routes(
    monkeypatch, mocker, has_tokenization: bool, tokenizer_info_enabled: bool
) -> None:
    """Use the inherited HTTP routes: diffusion returns 404; AR still delegates."""
    captured: dict[str, FastAPI] = {}
    handler = mocker.create_autospec(api_server.ServingTokenization, instance=True)
    handler.create_tokenize.return_value = TokenizeResponse(count=1, max_model_len=1024, tokens=[42])
    handler.create_detokenize.return_value = DetokenizeResponse(prompt="hello")
    handler.get_tokenizer_info.return_value = TokenizerInfoResponse(tokenizer_class="TestTokenizer")

    # attach_router conditionally adds /tokenizer_info to its module-level router.
    # Isolate that registration so the opt-in cannot leak between test cases.
    monkeypatch.setattr(
        tokenization_api_router.router,
        "routes",
        [route for route in tokenization_api_router.router.routes if getattr(route, "path", None) != "/tokenizer_info"],
    )

    def build_app_with_native_tokenization(args, _supported_tasks):
        app = FastAPI()
        app.state.args = args
        tokenization_api_router.attach_router(app)
        captured["app"] = app
        return app

    @asynccontextmanager
    async def build_engine(*_args, **_kwargs):
        yield _FakeEngineClient()

    async def init_app_state(engine_client, state, _args):
        state.engine_client = engine_client
        state.serving_tokenization = handler if has_tokenization else None

    async def serve_http(_app, **_kwargs):
        return asyncio.create_task(asyncio.sleep(0))

    monkeypatch.setattr(api_server, "build_openai_app", build_app_with_native_tokenization)
    monkeypatch.setattr(api_server, "build_async_omni", build_engine)
    monkeypatch.setattr(api_server, "omni_init_app_state", init_app_state)
    monkeypatch.setattr(api_server, "serve_http", serve_http)
    monkeypatch.setattr(api_server.STORAGE_MANAGER, "start", lambda *, on_expire: asyncio.sleep(0))

    await api_server.omni_run_server_worker(
        "127.0.0.1:8000", _FakeSocket(), _minimal_args(enable_tokenizer_info_endpoint=tokenizer_info_enabled)
    )

    app = captured["app"]
    with TestClient(app, raise_server_exceptions=False) as client:
        tokenize_response = client.post("/tokenize", json={"model": "demo-model", "prompt": "hello"})
        detokenize_response = client.post("/detokenize", json={"model": "demo-model", "tokens": [42]})
        info_response = client.get("/tokenizer_info")

    expected_status = 200 if has_tokenization else 404
    assert tokenize_response.status_code == detokenize_response.status_code == expected_status
    assert info_response.status_code == (200 if has_tokenization and tokenizer_info_enabled else 404)
    openapi_paths = app.openapi()["paths"]
    assert ("/tokenize" in openapi_paths) == has_tokenization
    assert ("/detokenize" in openapi_paths) == has_tokenization
    assert ("/tokenizer_info" in openapi_paths) == (has_tokenization and tokenizer_info_enabled)
    if has_tokenization:
        assert tokenize_response.json()["tokens"] == [42]
        assert detokenize_response.json() == {"prompt": "hello"}
        handler.create_tokenize.assert_awaited_once()
        handler.create_detokenize.assert_awaited_once()
        assert handler.create_tokenize.await_args.args[0].prompt == "hello"
        assert handler.create_detokenize.await_args.args[0].tokens == [42]
        assert handler.get_tokenizer_info.await_count == int(tokenizer_info_enabled)
        if tokenizer_info_enabled:
            assert info_response.json() == {"tokenizer_class": "TestTokenizer"}
    else:
        assert tokenize_response.json() == detokenize_response.json() == {"detail": "Not Found"}
        handler.create_tokenize.assert_not_awaited()
        handler.create_detokenize.assert_not_awaited()
        handler.get_tokenizer_info.assert_not_awaited()


@pytest.mark.asyncio
async def test_timestamp_middleware_stamps_http_and_passes_websocket(monkeypatch) -> None:
    """Lock outermost timestamp middleware behavior.

    Fails if HTTP requests lose ``request_timestamp``, or WebSocket scopes
    start getting stamped / mutated incorrectly.
    """
    middleware = await _serve_assembled_app(monkeypatch, _FakeEngineClient())

    http_scope: dict[str, Any] = {"type": "http", "state": {}}
    ws_scope: dict[str, Any] = {"type": "websocket"}

    async def _receive():
        return {"type": "http.disconnect"}

    async def _send(_message):
        return None

    called = {"http": False, "websocket": False}

    async def inner(scope, receive, send):
        called[scope["type"]] = True

    middleware._asgi = inner
    await middleware(http_scope, _receive, _send)
    await middleware(ws_scope, _receive, _send)

    assert called["http"] is True
    assert called["websocket"] is True
    assert "request_timestamp" in http_scope["state"]
    assert isinstance(http_scope["state"]["request_timestamp"], float)
    assert "request_timestamp" not in ws_scope.get("state", {})


@pytest.mark.asyncio
async def test_single_stage_server_rejects_routes_other_than_run(monkeypatch) -> None:
    """Ensure a server that runs one stage rejects other routes before they reach a handler."""
    served = await _serve_assembled_app(monkeypatch, _FakeEngineClient(), _minimal_args(stage_id=0))
    client = TestClient(served)

    # The fake app state has no speech handler, so a 400 rather than a 500 means it was never reached.
    speech = client.post("/v1/audio/speech", json={"input": "hello"})
    assert speech.status_code == 400
    assert "/v1/run" in speech.json()["error"]["message"]
    assert client.get("/health").status_code == 200
    assert client.get("/metrics").status_code == 200
    with pytest.raises(WebSocketDisconnect), client.websocket_connect("/v1/realtime"):
        pass


@pytest.mark.parametrize(
    ("path", "payload"),
    [
        ("/v1/audio/speech/stream", {"type": "error", "message": "Streaming speech is not available"}),
        ("/v1/video/chat/stream", {"type": "error", "message": "Streaming video chat is not available"}),
        ("/v1/realtime/video", {"type": "error", "message": "Streaming video generation is not available"}),
        ("/v1/realtime", {"type": "error", "error": "Realtime API is not available", "code": "unsupported"}),
        (
            "/v1/realtime/robot/openpi",
            {"type": "error", "error": "Robot policy not available", "code": "unsupported"},
        ),
    ],
)
def test_websocket_routes_emit_stable_unavailable_frames_and_close(path: str, payload: dict[str, str]) -> None:
    """Lock missing-handler WebSocket capability probes.

    Fails if unavailable JSON changes (keys/wording/code) or the socket stays
    open after the error frame — common when WS wrappers move between modules.
    """
    app = FastAPI()
    app.include_router(api_server.router)

    with TestClient(app) as client:
        with client.websocket_connect(path) as websocket:
            assert websocket.receive_json() == payload
            with pytest.raises(WebSocketDisconnect):
                websocket.receive_text()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("duplex_query", "expected_handler"),
    [
        (None, "duplex"),
        ("1", "duplex"),
        ("true", "duplex"),
        ("on", "duplex"),
        ("0", "turn_based"),
        ("false", "turn_based"),
    ],
)
async def test_realtime_route_defaults_to_configured_duplex_handler(
    duplex_query: str | None, expected_handler: str
) -> None:
    calls: list[str] = []

    class _DuplexHandler:
        async def handle_realtime_session(self, _websocket) -> None:
            calls.append("duplex")

    class _TurnBasedHandler:
        async def handle_websocket(self, _websocket) -> None:
            calls.append("turn_based")

    query_params = {} if duplex_query is None else {"duplex": duplex_query}
    websocket = SimpleNamespace(
        app=SimpleNamespace(
            state=SimpleNamespace(
                openai_serving_duplex=_DuplexHandler(),
                openai_realtime_handler=_TurnBasedHandler(),
            )
        ),
        query_params=query_params,
    )

    await api_server.realtime_websocket(websocket)

    assert calls == [expected_handler]


@pytest.mark.parametrize("path", ["/v1/realtime", "/v1/realtime?duplex=1"])
@pytest.mark.parametrize(
    ("replica_policy", "resume_supported", "reason"),
    [
        ("legacy", False, "replica_policy=least_sessions"),
        ("legacy", True, "replica_policy=least_sessions"),
        ("least_sessions", True, "resume routing"),
        ("least_sessions", None, "resume routing"),
    ],
)
def test_multi_api_duplex_reconnect_rejected_on_each_worker(
    path: str, replica_policy: str, resume_supported: bool | None, reason: str
) -> None:
    class SessionHandler:
        async def handle_realtime_session(self, _websocket) -> None:
            pytest.fail("Multi-API requests must not access process-local sessions")

    class PendingWarmup:
        def is_set(self) -> bool:
            raise AssertionError("Multi-API rejection must not wait for duplex warmup")

    # Separate apps represent workers with independent frontend registries.
    # Opening on A then reconnecting to B must reject at the same boundary.
    for worker_index in (0, 1):
        app = FastAPI()
        app.state.api_server_count = 2
        app.state.api_server_index = worker_index
        app.state.engine_client = SimpleNamespace(
            duplex_session_config=SimpleNamespace(replica_policy=replica_policy),
            duplex_capabilities=SimpleNamespace(supports_session_resume=resume_supported),
        )
        app.state.openai_serving_duplex = SessionHandler()
        app.state.duplex_warmup_done = PendingWarmup()
        app.include_router(api_server.router)
        with TestClient(app) as client, client.websocket_connect(path) as websocket:
            error = websocket.receive_json()
            assert error["code"] == "multi_api_duplex_unsupported"
            assert reason in error["error"]
            with pytest.raises(WebSocketDisconnect) as exc:
                websocket.receive_text()
            assert exc.value.code == 1008


@pytest.mark.parametrize("path", ["/v1/realtime", "/v1/realtime?duplex=1"])
def test_multi_api_duplex_nonresumable_least_sessions_reaches_each_worker(path: str) -> None:
    class SessionHandler:
        async def handle_realtime_session(self, websocket) -> None:
            await websocket.accept()
            await websocket.send_json({"type": "session.created"})
            await websocket.close()

    for worker_index in (0, 1):
        app = FastAPI()
        app.state.api_server_count = 2
        app.state.api_server_index = worker_index
        app.state.engine_client = SimpleNamespace(
            duplex_session_config=SimpleNamespace(replica_policy="least_sessions"),
            duplex_capabilities=SimpleNamespace(supports_session_resume=False),
        )
        app.state.openai_serving_duplex = SessionHandler()
        app.include_router(api_server.router)
        with TestClient(app) as client, client.websocket_connect(path) as websocket:
            assert websocket.receive_json() == {"type": "session.created"}


@pytest.mark.parametrize("count", [0, -1, True, "2"])
def test_multi_api_duplex_invalid_topology_rejected(count: object, mocker) -> None:
    app = FastAPI()
    app.state.openai_serving_duplex = mocker.Mock()
    app.state.api_server_count = count
    app.state.engine_client = SimpleNamespace(
        duplex_session_config=SimpleNamespace(replica_policy="least_sessions"),
        duplex_capabilities=SimpleNamespace(supports_session_resume=False),
    )
    app.include_router(api_server.router)
    with TestClient(app) as client, client.websocket_connect("/v1/realtime?duplex=1") as websocket:
        error = websocket.receive_json()
        assert error["code"] == "multi_api_duplex_unsupported"
        assert "initialized API worker topology" in error["error"]
        with pytest.raises(WebSocketDisconnect) as exc:
            websocket.receive_text()
        assert exc.value.code == 1008


@pytest.mark.asyncio
@pytest.mark.parametrize("duplex_query", ["0", "false"])
async def test_multi_api_nonduplex_realtime_bypasses_duplex_guard(monkeypatch, duplex_query: str) -> None:
    calls: list[str] = []

    class _TurnBasedHandler:
        async def handle_websocket(self, _websocket) -> None:
            calls.append("turn_based")

    async def unexpected_guard(_websocket) -> NoReturn:
        fail: Callable[[str], NoReturn] = pytest.fail
        fail("Non-duplex requests must not use the duplex topology guard")

    monkeypatch.setattr(api_server, "_reject_multi_api_duplex", unexpected_guard)
    websocket = SimpleNamespace(
        app=SimpleNamespace(
            state=SimpleNamespace(
                api_server_count=2,
                openai_serving_duplex=object(),
                openai_realtime_handler=_TurnBasedHandler(),
            )
        ),
        query_params={"duplex": duplex_query},
    )
    await api_server.realtime_websocket(websocket)
    assert calls == ["turn_based"]


@pytest.mark.parametrize("path", ["/v1/realtime", "/v1/realtime?duplex=1"])
@pytest.mark.parametrize("replica_policy", ["legacy", "least_sessions"])
@pytest.mark.parametrize("resume_supported", [False, True])
def test_single_api_duplex_session_still_reaches_handler(
    path: str, replica_policy: str, resume_supported: bool
) -> None:
    class SessionHandler:
        async def handle_realtime_session(self, websocket) -> None:
            await websocket.accept()
            await websocket.send_json({"type": "session.created"})
            await websocket.close()

    app = FastAPI()
    app.state.api_server_count = 1
    app.state.engine_client = SimpleNamespace(
        duplex_session_config=SimpleNamespace(replica_policy=replica_policy),
        duplex_capabilities=SimpleNamespace(supports_session_resume=resume_supported),
    )
    app.state.openai_serving_duplex = SessionHandler()
    app.include_router(api_server.router)
    with TestClient(app) as client, client.websocket_connect(path) as websocket:
        assert websocket.receive_json() == {"type": "session.created"}


def test_health_without_engine_returns_stable_unhealthy_response() -> None:
    """Lock ``/health`` with no engine initialized.

    Fails if status drifts from 503 or the unhealthy payload shape/reason
    string changes during health-route extraction.
    """
    app = FastAPI()
    response = asyncio.run(api_server.health(_request_for(app, path="/health")))

    assert response.status_code == 503
    assert json.loads(response.body) == {
        "status": "unhealthy",
        "reason": "No engine initialized",
    }


def test_models_without_handler_returns_empty_openai_list() -> None:
    """Lock ``/v1/models`` when ``openai_serving_models`` is unset.

    Fails if the empty listing becomes an error, or the OpenAI list envelope
    changes (``object`` / ``data``).
    """
    app = FastAPI()
    response = asyncio.run(api_server.show_available_models(_request_for(app, path="/v1/models")))

    assert response.status_code == 200
    assert json.loads(response.body) == {"object": "list", "data": []}


def test_images_generation_without_engine_preserves_service_unavailable_error() -> None:
    """Lock images generation when the multi-stage engine is missing.

    Fails if the 503 detail string changes — clients/tests use it as a
    capability signal when bootstrap failed.
    """
    app = FastAPI()
    app.state.supported_tasks = ("x2i",)
    raw_request = _request_for(app, method="POST", path="/v1/images/generations")
    request = api_server.ImageGenerationRequest(prompt="a cat", model="demo-model")

    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(api_server.generate_images(request, raw_request))

    assert exc_info.value.status_code == 503
    assert exc_info.value.detail == "Multi-stage engine not initialized. Start server with a multi-stage omni model."


def test_images_generation_without_multistage_chat_handler_preserves_unavailable_error() -> None:
    """Lock images generation when chat serving was not wired.

    Fails if multi-stage images stop requiring ``openai_serving_chat``, or the
    503 detail changes after images/chat ownership splits.
    """
    app = FastAPI()
    # Prefer real stage_type input over monkeypatching ``get_stage_type``:
    # ``_get_engine_and_model`` lives in ``app_state`` and binds utils directly.
    app.state.engine_client = SimpleNamespace(stage_configs=[{"stage_type": "llm"}, {"stage_type": "diffusion"}])
    app.state.stage_configs = app.state.engine_client.stage_configs
    app.state.openai_serving_models = SimpleNamespace(base_model_paths=[SimpleNamespace(name="demo-model")])
    app.state.openai_serving_chat = None
    app.state.args = SimpleNamespace(max_generated_image_size=None)
    app.state.supported_tasks = ("x2i",)

    raw_request = _request_for(app, method="POST", path="/v1/images/generations")
    request = api_server.ImageGenerationRequest(prompt="a cat", model="demo-model")

    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(api_server.generate_images(request, raw_request))

    assert exc_info.value.status_code == 503
    assert exc_info.value.detail == "openai_serving_chat is not initialized for multi-stage image generation."


def test_speech_without_handler_preserves_not_found_http_error() -> None:
    """Lock speech HTTP when ``openai_serving_speech`` is unset.

    Fails if missing speech becomes a different status/detail after TTS route
    wrappers move out of ``api_server``.
    """
    app = FastAPI()
    app.state.openai_serving_speech = None
    raw_request = _request_for(app, method="POST", path="/v1/audio/speech")
    request = api_server.OpenAICreateSpeechRequest(input="hello", model="demo-model", voice="alloy")

    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(api_server.create_speech(request, raw_request))

    assert exc_info.value.status_code == 404
    assert exc_info.value.detail == "The model does not support Speech API"


def test_video_without_handler_preserves_unavailable_error() -> None:
    app = FastAPI()
    app.include_router(api_server.router)
    app.state.api_server_count = 1
    app.state.openai_serving_video = None
    client = TestClient(app)

    payload = {
        "model": "demo-model",
        "prompt": "A cinematic view of a futuristic city at sunset",
    }

    response = client.post("/v1/videos", data=payload)

    assert response.status_code == 503
    assert "Video generation handler not initialized." in response.json()["detail"]


@pytest.mark.parametrize(
    ("field", "value", "detail"),
    [
        ("modalities", [123], "modalities must be a list of strings"),
        ("logprobs", "yes", "logprobs must be a boolean"),
    ],
)
def test_chat_completion_raw_body_guards_reject_lax_types(field, value, detail) -> None:
    """The HTTP boundary rejects values that upstream Pydantic would coerce."""
    app = FastAPI()
    app.state.openai_serving_chat = None
    app.state.serving_tokenization = None
    app.add_api_route("/v1/chat/completions", api_server.create_chat_completion, methods=["POST"])
    client = TestClient(app)

    payload = {
        "model": "demo-model",
        "messages": [{"role": "user", "content": "hello"}],
        "stream": False,
        field: value,
    }
    response = client.post("/v1/chat/completions", json=payload)

    assert response.status_code == 400
    assert detail in response.json()["detail"]


@pytest.mark.parametrize(
    "raw_body",
    [
        {"modalities": None},
        {"logprobs": None},
        {"modalities": None, "logprobs": None},
    ],
)
def test_chat_completion_raw_body_guards_allow_null_defaults(raw_body) -> None:
    """Explicit JSON null keeps the upstream request model's default behavior."""
    api_server._validate_chat_completion_raw_body(raw_body)


@pytest.mark.parametrize("mode", ["http", "sse", "batch"])
@pytest.mark.parametrize(
    ("max_tokens", "input_tokens", "parameter"),
    [(9, 1, "max_tokens"), (1, 9, "input_tokens")],
    ids=["output-limit", "input-limit"],
)
async def test_chat_completion_preprocessing_validation_returns_bad_request(
    mocker, request: pytest.FixtureRequest, mode: str, max_tokens: int, input_tokens: int, parameter: str
) -> None:
    engine_client = mocker.MagicMock(errored=False, stage_configs=[])
    engine_client.resolve_entry_stage_id.return_value = 0
    model_config = engine_client.model_config
    model_config.max_model_len = 8
    model_config.multimodal_config = None
    model_config.renderer_num_workers = 1
    model_config.supports_multimodal_inputs = False
    engine_client.vllm_config.model_config = model_config
    engine_client.vllm_config.kv_transfer_config = None

    renderer = HfRenderer(engine_client.vllm_config, tokenizer=None)
    request.addfinalizer(renderer.shutdown)
    mocker.patch.object(renderer, "get_tokenizer", return_value=mocker.Mock())
    mocker.patch.object(renderer, "render_messages_async", return_value=([], {"prompt_token_ids": [1] * input_tokens}))
    engine_client.renderer = renderer
    models = OpenAIServingModels(engine_client, [BaseModelPath(name="demo-model", model_path="unused")])
    online_renderer = mocker.Mock()
    online_renderer.validate_chat_template.return_value = None

    path = "/v1/chat/completions"
    messages = [{"role": "user", "content": "hello"}]
    body = {"model": "demo-model", "messages": messages, "max_tokens": max_tokens, "stream": mode == "sse"}
    serving_class = api_server.OmniOpenAIServingChat
    state_key = "openai_serving_chat"
    if mode == "batch":
        path += "/batch"
        body["messages"] = [messages]
        serving_class = api_server.OmniOpenAIServingChatBatch
        state_key = "openai_serving_chat_batch"

    app = FastAPI()
    app.state.args = Namespace(log_error_stack=False)
    handler = serving_class(
        engine_client,
        models,
        response_role="assistant",
        online_renderer=online_renderer,
        request_logger=None,
    )
    setattr(app.state, state_key, handler)
    init_exception_handler(app)
    app.include_router(api_server.router)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
        response = await client.post(path, json=body)

    assert response.status_code == 400, response.text
    error = response.json()["error"]
    assert error["type"] == "BadRequestError"
    assert error["param"] == parameter
    assert error["code"] == 400
    engine_client.generate.assert_not_called()


@pytest.mark.parametrize("stream", [False, True], ids=["http", "sse"])
def test_chat_cache_miss_preserves_native_retryable_error_at_http_boundary(mocker, stream):
    from tests.helpers.serving_chat import build_serving_chat

    serving_chat = build_serving_chat()

    async def failed_generation():
        raise RetryableRequestError("Multi-modal processor cache miss.")
        yield  # pragma: no cover - async generator boundary

    async def create_completion(request, _raw_request):
        generator = (
            serving_chat.chat_completion_stream_generator
            if request.stream
            else serving_chat.chat_completion_full_generator
        )
        result = generator(
            request=request,
            result_generator=failed_generation(),
            request_id="cache-miss-request",
            model_name="demo-model",
            conversation=[],
            tokenizer=mocker.Mock(),
            request_metadata=mocker.Mock(),
        )
        return result if request.stream else await result

    mocker.patch.object(serving_chat, "create_chat_completion", side_effect=create_completion)
    app = FastAPI()
    app.state.openai_serving_chat = serving_chat
    app.add_api_route("/v1/chat/completions", api_server.create_chat_completion, methods=["POST"])
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "demo-model",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": stream,
                "modalities": ["text"],
            },
        )

    assert response.status_code == (200 if stream else 503)
    if stream:
        events = [json.loads(line.removeprefix("data: ")) for line in response.text.splitlines() if '"error"' in line]
        error = events[0]["error"]
        assert response.text.endswith("data: [DONE]\n\n")
    else:
        error = response.json()["error"]
    assert error["type"] == "ServiceUnavailableError"
    assert error["code"] == 503


@pytest.mark.asyncio
async def test_multi_api_allows_runtime_voice_upload_and_deletion() -> None:
    # The speaker directory is shared by every API process, so these routes
    # are not process-local; without a speech handler they report 404.
    app = FastAPI()
    app.state.api_server_count = 2
    app.state.openai_serving_speech = None

    upload = await api_server.upload_voice(
        _request_for(app, method="POST", path="/v1/audio/voices"),
        audio_sample=None,
        speaker_embedding=None,
        consent="consent-id",
        name="probe",
    )
    deletion = await api_server.delete_voice("probe", _request_for(app, method="DELETE", path="/v1/audio/voices/probe"))

    assert upload.status_code == deletion.status_code == 404


@pytest.mark.asyncio
async def test_multi_api_rejects_sleep_route() -> None:
    app = FastAPI()
    app.state.api_server_count = 2
    raw_request = _request_for(app, method="POST", path="/v1/omni/sleep")

    with pytest.raises(HTTPException) as exc_info:
        await api_server.omni_sleep(api_server.OmniSleepRequest(stage_ids=[0]), raw_request)

    assert exc_info.value.status_code == 409
    assert "process-local frontend state" in exc_info.value.detail


def test_engine_error_json_response_includes_request_and_stage_fields(monkeypatch) -> None:
    """Lock shared ``EngineGenerateError`` JSON fields used by Omni handlers.

    Fails if ``request_id`` / ``error_stage_id`` are dropped when error helpers
    move (P0.2) or exception-handler wiring changes.

    Exercises the envelope through the registered handler, not the private
    ``_create_engine_error_json_response`` helper, so relocating that helper
    in P0.2 is not a false red.
    """
    app = FastAPI()
    serve_errors._register_omni_exception_handlers(app)
    app.state.engine_client = SimpleNamespace(errored=True, engine=SimpleNamespace(is_alive=lambda: False))
    app.state.server = object()
    app.state.args = SimpleNamespace(log_error_stack=False)

    req = _request_for(app, method="POST", path="/v1/chat/completions")
    req.state.request_metadata = SimpleNamespace(request_id="req-123")

    monkeypatch.setattr(serve_errors, "terminate_if_errored", lambda **_kwargs: None)

    exc = EngineGenerateError("boom")
    exc.error_stage_id = 2  # type: ignore[attr-defined]
    handler = app.exception_handlers[EngineGenerateError]
    response = asyncio.run(handler(req, exc))
    payload = json.loads(response.body)

    assert "error" in payload
    assert payload["error"]["request_id"] == "req-123"
    assert payload["error"]["error_stage_id"] == 2
    assert response.status_code >= 400


def test_engine_dead_error_handler_registered_returns_json(monkeypatch) -> None:
    """Lock Omni ``EngineDeadError`` handler registration + JSON envelope.

    Fails if registration is skipped or the handler stops returning OpenAI-style
    JSON with ``request_id``.
    """
    app = FastAPI()
    serve_errors._register_omni_exception_handlers(app)
    app.state.engine_client = SimpleNamespace(errored=True, engine=SimpleNamespace(is_alive=lambda: False))
    app.state.server = object()
    app.state.args = SimpleNamespace(log_error_stack=False)

    monkeypatch.setattr(serve_errors, "terminate_if_errored", lambda **_kwargs: None)

    handler = app.exception_handlers[EngineDeadError]
    req = _request_for(app)
    req.state.request_metadata = SimpleNamespace(request_id="dead-1")
    response = asyncio.run(handler(req, EngineDeadError()))
    payload = json.loads(response.body)
    assert payload["error"]["request_id"] == "dead-1"
    assert response.status_code >= 400


@pytest.mark.asyncio
async def test_pure_diffusion_app_state_key_snapshot(diffusion_handler) -> None:
    """Lock pure-diffusion ``app.state`` keys after init, including live vs None.

    Fails if bootstrap drops keys route owners still read (e.g. video/speech/
    models), wires a handler that must stay None, or leaves a required
    handler as None.
    """
    stage = SimpleNamespace(stage_type="diffusion", engine_args={})
    engine = _FakeEngineClient(stage_configs=[stage])

    state = State()
    await api_server.omni_init_app_state(
        engine,
        state,
        _minimal_args(),
    )

    _assert_app_state_snapshot(
        state,
        expected_keys=_DIFFUSION_APP_STATE_KEYS,
        must_be_wired=_DIFFUSION_MUST_BE_WIRED,
        must_be_none=_DIFFUSION_MUST_BE_NONE,
    )
    assert state.diffusion_engine is engine
    assert isinstance(state.anthropic_serving_messages, api_server._UnsupportedAnthropicMessages)


def test_pure_diffusion_anthropic_routes_reject_with_501(caplog) -> None:
    """Both Anthropic routes must answer 501 instead of raising AttributeError."""
    app = FastAPI()
    app.state.anthropic_serving_messages = api_server._UnsupportedAnthropicMessages()
    # Pure-diffusion init leaves these None; the routes must not depend on them.
    app.state.serving_tokenization = None
    anthropic_api_router.attach_router(app)

    messages_payload = {
        "model": "demo-diffusion",
        "max_tokens": 16,
        "messages": [{"role": "user", "content": "hello"}],
    }
    count_tokens_payload = {"model": "demo-diffusion", "messages": messages_payload["messages"]}

    with caplog.at_level(logging.ERROR), TestClient(app, raise_server_exceptions=False) as client:
        messages_response = client.post("/v1/messages", json=messages_payload)
        count_tokens_response = client.post("/v1/messages/count_tokens", json=count_tokens_payload)

    for response in (messages_response, count_tokens_response):
        assert response.status_code == 501
        payload = response.json()
        assert payload["type"] == "error"
        assert payload["error"]["type"] == "api_error"
        assert "not supported" in payload["error"]["message"]

    # Returning the error keeps the router's exception logging quiet.
    assert "Error in create_messages" not in caplog.text
    assert "Error in count_tokens" not in caplog.text


@pytest.mark.asyncio
async def test_diffusion_speech_extra_args(diffusion_handler, tmp_path) -> None:
    stage = SimpleNamespace(stage_type="diffusion", engine_args={})
    engine = _FakeEngineClient(stage_configs=[stage], supported_tasks=("speech",))
    base = tmp_path / "base.yaml"
    base.write_text("speech_cache:\n  resolve_max_bytes: 1234\n  speaker_max_bytes: 0\n")
    deploy = tmp_path / "deploy.yaml"
    deploy.write_text("base_config: base.yaml\nspeech_cache:\n  resolve_max_entries: 17\n")
    engine.config_path = str(deploy)

    state = State()
    await api_server.omni_init_app_state(
        engine,
        state,
        _minimal_args(
            allowed_local_media_path="/allowed/media",
            allowed_media_domains=["media.example.com"],
        ),
    )

    assert diffusion_handler["speech_kwargs"]["allowed_local_media_path"] == "/allowed/media"
    assert diffusion_handler["speech_kwargs"]["allowed_media_domains"] == ["media.example.com"]
    config = diffusion_handler["speech_kwargs"]["speech_cache_config"]
    assert config.resolve_max_bytes == 1234
    assert config.resolve_max_entries == 17
    assert config.speaker_max_bytes == 0


@pytest.mark.asyncio
async def test_multistage_speech_extra_args(multistage_handler, tmp_path) -> None:
    engine = _FakeEngineClient(
        stage_configs=[object(), object()],
        vllm_config=SimpleNamespace(
            lora_config=None,
            model_config=SimpleNamespace(),
            parallel_config=SimpleNamespace(_api_process_rank=0),
        ),
        supported_tasks=("speech",),
    )

    base = tmp_path / "base.yaml"
    base.write_text("speech_cache:\n  resolve_max_bytes: 1234\n  speaker_max_bytes: 0\n")
    deploy = tmp_path / "deploy.yaml"
    deploy.write_text("base_config: base.yaml\nspeech_cache:\n  resolve_max_entries: 17\n")
    engine.config_path = str(deploy)

    state = State()
    await api_server.omni_init_app_state(
        engine,
        state,
        _minimal_args(),
    )

    config = multistage_handler["speech_kwargs"]["speech_cache_config"]
    assert config.resolve_max_bytes == 1234
    assert config.resolve_max_entries == 17
    assert config.speaker_max_bytes == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("ming3", [False, True, "tts"])
@pytest.mark.parametrize("supported_tasks", [("generate",), ("embed",)])
@pytest.mark.parametrize("policy_server", [False, True])
async def test_multistage_app_state_key_snapshot(
    multistage_handler, monkeypatch, mocker, supported_tasks, ming3, policy_server
) -> None:
    """Lock multi-stage ``app.state`` keys after init, including live vs None.

    Fails if chat/speech/video/realtime/tokenization keys disappear or are
    left as None after init refactors — classic “route still registered,
    handler never wired” failure mode. A multi-stage robot policy (one that
    declares ``policy_server_config``) also gets the OpenPI server.
    """
    if ming3 or ming3 == "tts":
        extra_supported_task = ("speech",)
        supported_tasks += extra_supported_task
    mocked_value = ming3 is True
    mocker.patch.object(api_server.OmniOpenAIServingChat, "_has_ming3_talker_stage", return_value=mocked_value)
    if ming3 == "tts":
        mocker.patch.object(api_server.OmniOpenAIServingSpeech, "_tts_model_type", new="ming3_audio_tts")

    engine = _FakeEngineClient(
        stage_configs=[object(), object()],
        vllm_config=SimpleNamespace(
            lora_config=None,
            model_config=SimpleNamespace(),
            parallel_config=SimpleNamespace(_api_process_rank=0),
        ),
        supported_tasks=supported_tasks,
    )

    from unittest.mock import AsyncMock

    register = AsyncMock()
    monkeypatch.setattr("vllm_omni.entrypoints.openai.ming3_voices.register_model_voice_presets", register)
    if policy_server:
        monkeypatch.setattr(
            api_server.ServingRealtimeRobotOpenPI,
            "create_policy_server",
            classmethod(lambda cls, *a, **k: _marker("openpi")),
        )

    state = State()
    await api_server.omni_init_app_state(engine, state, _minimal_args(log_error_stack=True))

    if (ming3 is True and "generate" in supported_tasks) or ming3 == "tts":
        register.assert_awaited_once()
        assert register.call_args.args[0] is state.openai_serving_speech
        assert register.call_args.args[1] == _minimal_args().model
        if ming3 is True:
            assert state.openai_serving_chat._ming3_speech_service is state.openai_serving_speech
        else:
            assert not hasattr(state.openai_serving_chat, "_ming3_speech_service")
    else:
        register.assert_not_awaited()

    robot = {"openai_serving_realtime_robot"} if policy_server else set()
    _assert_app_state_snapshot(
        state,
        expected_keys=_MULTISTAGE_APP_STATE_KEYS,
        must_be_wired=(_MULTISTAGE_MUST_BE_WIRED | robot),
        must_be_none=(_MULTISTAGE_MUST_BE_NONE - robot),
    )
    assert state.online_renderer.kwargs["log_error_stack"] is True
    assert state.online_renderer.warmup_calls == 1
    for service in (state.openai_serving_chat, state.openai_serving_chat_batch):
        if "generate" in supported_tasks:
            assert service.kwargs["online_renderer"] is state.online_renderer
        else:
            assert service is None
    if "generate" in supported_tasks:
        assert state.openai_serving_responses.args[2] is state.online_renderer
    else:
        assert state.openai_serving_responses is None


def test_hy_simulmt_realtime_activates_from_app_startup(multistage_handler, monkeypatch):
    engine = _FakeEngineClient(stage_configs=[object()], supported_tasks=("generate",))
    engine.model_config = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=["HYV3SpeechForCausalLM"]),
        get_diff_sampling_param=dict,
    )
    model = SimpleNamespace(
        supports_segment_timestamp=False,
        get_speech_to_text_config=lambda config, task: SpeechToTextConfig(),
        get_streaming_post_processor_cls=lambda: None,
    )
    monkeypatch.setattr(model_loader, "get_model_cls", lambda config: model)
    monkeypatch.setattr(api_server, "OpenAIServingTranscription", OpenAIServingTranscription)
    app = FastAPI()
    args = _minimal_args()
    asyncio.run(api_server.omni_init_app_state(engine, app.state, args))
    assert isinstance(app.state.openai_serving_transcription, OpenAIServingTranscription)
    assert app.state.openai_serving_translation is None
    app.add_api_websocket_route("/v1/realtime", api_server.realtime_websocket)
    try:
        with TestClient(app) as client, client.websocket_connect(f"/v1/realtime?model={args.model}") as ws:
            assert ws.receive_json()["type"] == "session.created"
            ws.send_json({"type": "session.update", "session": {"translation": {"language": "en"}}})
            assert ws.receive_json()["type"] == "session.updated"
    finally:
        app.state.openai_serving_transcription.shutdown()


_CHAT_HANDLERS = {"openai_serving_chat", "openai_serving_chat_batch"}
_MODALITY_HANDLERS = _CHAT_HANDLERS | {
    "openai_serving_speech",
    "openai_serving_audio_generate",
    "openai_serving_video",
    "openai_streaming_speech",
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tasks", "wired"),
    [
        (("generate",), _CHAT_HANDLERS),
        (("x2i",), _CHAT_HANDLERS),
        (("speech",), {"openai_serving_speech"}),
        (("audio_generate",), {"openai_serving_audio_generate"}),
        (("x2v",), {"openai_serving_video", "openai_streaming_video_output"}),
    ],
)
async def test_diffusion_supported_tasks_set_handlers(diffusion_handler, tasks, wired):
    engine = _FakeEngineClient(stage_configs=[SimpleNamespace(stage_type="diffusion")], supported_tasks=tasks)
    state = State()
    await api_server.omni_init_app_state(engine, state, _minimal_args())

    _assert_app_state_snapshot(
        state,
        expected_keys=_DIFFUSION_APP_STATE_KEYS,
        must_be_wired=_DIFFUSION_MUST_BE_WIRED | wired,
        must_be_none=_DIFFUSION_MUST_BE_NONE | ((_MODALITY_HANDLERS | {"openai_streaming_video_output"}) - wired),
    )
    assert state.supported_tasks == frozenset(tasks)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tasks", "wired"),
    [
        (("generate",), _CHAT_HANDLERS),
        (("x2i",), _CHAT_HANDLERS),
        (("speech",), {"openai_serving_speech", "openai_streaming_speech"}),
        (("audio_generate",), {"openai_serving_audio_generate"}),
        (("x2v",), {"openai_serving_video"}),
    ],
)
async def test_supported_tasks_set_handlers(multistage_handler, tasks, wired):
    engine = _FakeEngineClient(
        stage_configs=[object(), object()],
        vllm_config=SimpleNamespace(
            lora_config=None,
            model_config=SimpleNamespace(),
            parallel_config=SimpleNamespace(_api_process_rank=0),
        ),
        supported_tasks=tasks,
    )
    state = State()
    await api_server.omni_init_app_state(engine, state, _minimal_args())

    _assert_app_state_snapshot(
        state,
        expected_keys=_MULTISTAGE_APP_STATE_KEYS,
        must_be_wired=_MULTISTAGE_MUST_BE_WIRED | wired,
        must_be_none=_MULTISTAGE_MUST_BE_NONE | (_MODALITY_HANDLERS - wired),
    )


@pytest.mark.parametrize(
    ("model_class", "expected_task"),
    [
        ("StableAudioPipeline", "audio_generate"),
        ("StableAudio3Pipeline", "audio_generate"),
        ("LTX2TextToAudioPipeline", "audio_generate"),
        ("OmniVoicePipeline", "speech"),
    ],
)
def test_diffusion_audio_tasks_distinguish_speech_and_sound(model_class, expected_task):
    config = StageConfigFactory.create_typed_default_diffusion("test-model", {"model_class_name": model_class})
    assert config.stage_configs[0].final_output_type == "audio"
    assert _derive_supported_tasks(config.stage_configs) == (expected_task,)


def test_flux_does_not_initialize_speech_handler(diffusion_handler):
    model = "black-forest-labs/FLUX.2-klein-4B"
    config = StageConfigFactory.create_typed_default_diffusion(model, {"model_class_name": "Flux2KleinPipeline"})
    tasks = _derive_supported_tasks(config.stage_configs)
    assert tasks == ("x2i",)
    engine = _FakeEngineClient(stage_configs=config.stage_configs, supported_tasks=tasks)
    app = FastAPI()
    app.include_router(api_server.router)
    asyncio.run(api_server.omni_init_app_state(engine, app.state, _minimal_args(model=model)))

    assert app.state.openai_serving_speech is None
    assert app.state.openai_serving_audio_generate is None
    assert app.state.openai_serving_chat is not None
    with TestClient(app) as client:
        response = client.post("/v1/audio/speech", json={"model": model, "input": "Hello", "voice": "default"})
    assert response.status_code == 404
    assert "The model does not support Speech API" in response.text


@pytest.mark.parametrize("count", [None, 0, -1, "2", True])
def test_process_local_guard_rejects_unknown_topology(count):
    app = FastAPI()
    if count is not None:
        app.state.api_server_count = count
    # CLI args cannot substitute for missing/invalid actual runtime state.
    app.state.args = Namespace(api_server_count=1)
    with pytest.raises(HTTPException) as exc:
        api_server._reject_process_local_state_with_multiple_api_workers(_request_for(app), "Sleep")
    assert exc.value.status_code == 503


@pytest.mark.parametrize(
    "requested,config,expected",
    [(None, None, 1), (1, None, 1), (2, {"client_count": 2}, 2), (None, {"client_count": 2}, 2)],
)
def test_api_topology_resolved_from_launch(requested, config, expected):
    assert api_server._resolve_api_server_count(Namespace(api_server_count=requested), config) == expected


@pytest.mark.parametrize(
    "current,limit,expected", [(16, None, 4), (2, None, 2), (16, "8", 8), (2, "8", 2), (16, "0", 16)]
)
def test_api_server_torch_threads_are_capped(monkeypatch, current, limit, expected):
    import torch

    monkeypatch.delenv("VLLM_OMNI_API_SERVER_TORCH_THREADS", raising=False)
    if limit is not None:
        monkeypatch.setenv("VLLM_OMNI_API_SERVER_TORCH_THREADS", limit)
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(current)
        api_server._limit_api_server_torch_threads()
        assert torch.get_num_threads() == expected
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize("limit", ["-1", "invalid"])
def test_api_server_rejects_invalid_torch_thread_limit(monkeypatch, limit):
    monkeypatch.setenv("VLLM_OMNI_API_SERVER_TORCH_THREADS", limit)
    with pytest.raises(ValueError, match="VLLM_OMNI_API_SERVER_TORCH_THREADS must be a non-negative integer"):
        api_server._limit_api_server_torch_threads()


@pytest.mark.parametrize("requested,config", [(2, None), (2, {}), (2, {"client_count": 1}), (2, {"client_count": "2"})])
def test_api_topology_rejects_inconsistent_launch(requested, config):
    with pytest.raises(ValueError):
        api_server._resolve_api_server_count(Namespace(api_server_count=requested), config)


@pytest.mark.parametrize("count,status", [(2, 409), (None, 503)])
@pytest.mark.parametrize(
    "method,path",
    [
        ("POST", "/v1/videos"),
        ("GET", "/v1/videos"),
        ("GET", "/v1/videos/job"),
        ("GET", "/v1/videos/job/content"),
        ("GET", "/v1/videos/job/content?variant=lidar"),
        ("DELETE", "/v1/videos/job"),
    ],
)
def test_video_lifecycle_guard_precedes_processing(monkeypatch, count, status, method, path):
    from fastapi.testclient import TestClient

    app = FastAPI()
    if count is not None:
        app.state.api_server_count = count
    app.include_router(api_server.router)

    async def forbidden_form():
        pytest.fail("video form processing must not run before topology rejection")

    app.dependency_overrides[api_server._parse_video_form] = forbidden_form
    with TestClient(app) as client:
        response = client.request(method, path)
    assert response.status_code == status


_CITY_SCHEMA = dict(
    type="object", properties={"city": {"type": "string"}}, required=["city"], additionalProperties=False
)
_SCHEMA = {"name": "answer", "schema": _CITY_SCHEMA}
_FORMAT = {"type": "json_schema", "json_schema": _SCHEMA}
_MESSAGES = [{"role": "user", "content": "hello"}]
_DISABLED = {"enable_thinking": False}
_CHAT = dict(model="m", messages=_MESSAGES, response_format=_FORMAT, chat_template_kwargs=_DISABLED)
_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }} {{ m['content'] }} <|im_end|>{% endfor %}"
    "<|im_start|>assistant \n{% if enable_thinking is undefined or enable_thinking %}<think>\n{% endif %}"
)
_STOCK = _TEMPLATE.replace("{% endif %}", "{% else %}<think>\n\n</think>\n\n{% endif %}")
_SPECIAL = "<|im_start|> <|im_end|> <think> </think>".split()
_TOKENS = ["<unk>", *_SPECIAL, "assistant", "user", "Paris", "{", "}", '"', "city", ":", " ", "\n", "hello"]
_VOCAB = {token: i for i, token in enumerate(_TOKENS)}
_ENFORCE = (0, False, True, False)
_DEFER = (1, True, True, True)


def _mask(state, core):
    mgr = StructuredOutputManager(state.vllm_config)
    try:
        req = OmniRequest.from_engine_core_request(core, block_hasher=None)
        mgr.grammar_init(req)
        output = req.structured_output_request
        assert output is not None and output._grammar is not None
        output.grammar = output._grammar.result(timeout=10)
        _, start = mgr._get_constraint_bounds(req, [])
        bits = mgr.grammar_bitmask({req.request_id: req}, [req.request_id], {})

        def allowed(token):
            i = _VOCAB[token]
            return bool(bits[0, i // 32] & (1 << (i % 32)))

        return start, allowed("Paris"), allowed("{"), mgr.accept_tokens(req, [_VOCAB["Paris"]])
    finally:
        mgr.clear_backend()


async def _results(request_id="req", *args, **kwargs):
    output = make_text_omni_output(request_id, '{"city": "Paris"}', [8, 10, 11, 10, 12, 13, 10, 7, 10, 9], "stop")
    output.metrics = None
    yield output


@pytest.fixture
def reasoning_app(tmp_path, request, mocker):
    tokenizer = Tokenizer(models.WordLevel(_VOCAB, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    Qwen3Config(vocab_size=len(_VOCAB)).save_pretrained(tmp_path)
    tok = PreTrainedTokenizerFast(tokenizer_object=tokenizer, additional_special_tokens=_SPECIAL)
    tok.save_pretrained(tmp_path)

    async def build(frontend="qwen3", stage="qwen3", *, model="qwen3_omni_moe_thinker_only", dual=False, **overrides):
        cfg = VllmConfig(
            model_config=ModelConfig(model=str(tmp_path), max_model_len=512, enforce_eager=True),
            structured_outputs_config=StructuredOutputsConfig(backend="xgrammar", reasoning_parser=stage),
        )
        cli = {"reasoning_parser": stage}
        plan = VllmOmniConfig.from_pipeline_config(resolve_pipeline_config(model), cli_overrides=cli)
        omni = get_async_omni_instance()
        engine = omni.engine = object.__new__(AsyncOmniEngine)
        engine.stage_configs = list(plan.stage_configs)
        if dual:
            (first,) = engine.stage_configs
            pipeline = replace(first.stage_pipeline_config, stage_id=1, input_sources=(0,))
            engine.stage_configs.append(replace(first, stage_pipeline_config=pipeline))
        engine.num_stages = len(engine.stage_configs)
        engine.default_sampling_params_list = [SamplingParams(max_tokens=16) for _ in engine.stage_configs]
        omni.default_sampling_params_list = list(engine.default_sampling_params_list)
        engine.stage_metadata = [extract_stage_metadata_from_omni_stage_config(s) for s in engine.stage_configs]
        engine.stage_vllm_configs = [cfg] * engine.num_stages
        engine.stage_pools = [mocker.Mock(takes_full_payload_input=False) for _ in engine.stage_configs]
        engine.supported_tasks = ("generate",)
        engine.input_processor = omni.input_processor = InputProcessor(cfg)
        engine.request_queue = janus.Queue()
        request.addfinalizer(engine.request_queue.close)
        engine.stage_clients = []
        engine.prompt_expand_func = omni.io_processor = None
        engine.is_alive = lambda: True
        omni.output_modalities = ["text"]
        omni._process_orchestrator_results = _results
        args = _minimal_args(model=str(tmp_path), served_model_name=["m"], reasoning_parser=frontend, **overrides)
        args.chat_template = args.chat_template or _TEMPLATE
        state = State()
        await api_server.omni_init_app_state(omni, state, args)
        return state

    return build


async def _submit(state, response, stream=False):
    result = await response
    assert not isinstance(result, ErrorResponse), result
    if stream:
        chunks = [chunk async for chunk in result]
        assert chunks and not any('"error": {' in str(chunk) for chunk in chunks)
    return state.engine_client.engine.request_queue.sync_q.get_nowait()


def test_chat_preserves_merged_template_kwargs():
    create = api_server.OmniOpenAIServingChat._create_chat_completion
    assert "merged_template_kwargs" in create.__code__.co_varnames


@pytest.mark.parametrize(
    "frontend,stage,thinking,ended,mask",
    [
        ("qwen3", "qwen3", False, True, _ENFORCE),
        ("", "qwen3", False, None, _ENFORCE),
        ("", "qwen3", True, None, _DEFER),
        ("deepseek_r1", "qwen3", False, None, _ENFORCE),
        ("qwen3", "deepseek_r1", False, None, _DEFER),
        ("qwen3", "qwen3", True, False, _DEFER),
    ],
)
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("template", ["chat", "stock"])
async def test_stage_parser_first_token_mask(reasoning_app, frontend, stage, thinking, ended, mask, stream, template):
    app = await reasoning_app(frontend, stage, chat_template=_STOCK if template == "stock" else _TEMPLATE)
    options = dict(model="m", stream=stream, chat_template_kwargs={"enable_thinking": thinking})
    req = ChatCompletionRequest(messages=_MESSAGES, response_format=_FORMAT, **options)
    response = app.openai_serving_chat.create_chat_completion(req)
    core = (await _submit(app, response, stream)).prompt
    assert core.reasoning_ended is ended
    assert core.reasoning_parser_kwargs["chat_template_kwargs"]["enable_thinking"] is thinking
    assert _mask(app, core) == (_ENFORCE if template == "stock" and not thinking else mask)


@pytest.mark.parametrize(
    "stage,grammar,reads", [("", False, 0), ("deepseek_r1", False, 0), ("qwen3", True, 0), ("qwen3", False, 1)]
)
def test_reasoning_parser_avoids_prompt_copy(mocker, stage, grammar, reads):
    from vllm.reasoning import ReasoningParserManager

    from vllm_omni.entrypoints.openai.serving_reasoning import resolve_engine_reasoning_kwargs

    tokens = mocker.MagicMock(spec=Sequence)
    tokens.__len__.return_value = 131072
    tokens.__iter__.side_effect = tokens.__getitem__.side_effect = AssertionError("unexpected token copy")
    getter = mocker.Mock(return_value=tokens)
    cls = ReasoningParserManager.get_reasoning_parser("qwen3")
    parser = mocker.Mock(is_reasoning_end=mocker.Mock(return_value=True))
    stages = [{"structured_outputs_config": {"reasoning_parser": stage}}]
    out = resolve_engine_reasoning_kwargs(stages, 0, cls, parser, grammar, {}, get_prompt_token_ids=getter)
    assert getter.call_count == reads
    assert out.get("reasoning_ended") is (True if grammar or reads else None)
    if reads:
        assert parser.is_reasoning_end.call_args.args[0] is tokens


def test_prompt_token_ids_preserve_sequences_but_reject_strings():
    from vllm_omni.entrypoints.openai.serving_reasoning import extract_prompt_token_ids

    tokens = range(131072)
    assert extract_prompt_token_ids({"prompt_token_ids": tokens}) is tokens
    for value in ("123", b"123", 123, None):
        assert extract_prompt_token_ids({"prompt_token_ids": value}) is None


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("mode", ["plain", "metadata", "entry_only", "omni"])
async def test_chat_stage_reasoning_generate_signature(reasoning_app, mocker, mode, stream):
    plain = mode in ("plain", "metadata")
    app = await reasoning_app(dual=not plain)
    chat = app.openai_serving_chat
    req = ChatCompletionRequest(stream=stream, **_CHAT)
    if plain:
        client = chat.engine_client = mocker.create_autospec(EngineClient, instance=True)
        client.errored = False
        if mode == "metadata":
            client.resolve_entry_stage_id = app.engine_client.resolve_entry_stage_id
            client.stage_configs = app.engine_client.stage_configs
        client.generate.return_value = _results()
    else:
        client = chat.engine_client
        client.default_sampling_params_list[1] = req.to_sampling_params(16, {})
        client.generate = mocker.create_autospec(client.generate, side_effect=client.generate)
        if mode == "entry_only":
            sig = inspect.signature(client.generate)
            params = [p for p in sig.parameters.values() if p.name != "stage_reasoning_parser_kwargs"]
            client.generate.__signature__ = sig.replace(parameters=params)
    result = await chat.create_chat_completion(req)
    if stream:
        chunks = [chunk async for chunk in result]
        assert "Paris" in "".join(chunks) and chunks[-1].strip() == "data: [DONE]"
    else:
        assert result.choices[0].message.content == '{"city": "Paris"}'
    client.generate.assert_called_once()
    args, kwargs = client.generate.call_args
    inspect.signature(client.generate).bind(*args, **kwargs)
    assert (args[1] if plain else kwargs["sampling_params_list"][1]).structured_outputs
    expected = {"chat_template_kwargs": chat._effective_chat_template_kwargs(req)}
    assert kwargs["reasoning_ended"] is True and kwargs["reasoning_parser_kwargs"] == expected
    if mode == "omni":
        assert kwargs["stage_reasoning_parser_kwargs"] == {1: expected}
    else:
        assert "stage_reasoning_parser_kwargs" not in kwargs


async def test_chat_validation_without_generate(reasoning_app, mocker):
    chat = (await reasoning_app(dual=True)).openai_serving_chat
    chat.engine_client.generate = None
    assert chat._omni_chat_engine() is chat.engine_client
    req = ChatCompletionRequest(**_CHAT)
    parser = mocker.Mock(spec=ReasoningParser, is_reasoning_end=lambda ids: True)
    params = [req.to_sampling_params(16, {})] * 2
    kwargs = chat._resolve_engine_reasoning_kwargs(req, parser, _DISABLED, {"prompt_token_ids": [4]}, 0, params)
    assert kwargs == {"reasoning_ended": True, "reasoning_parser_kwargs": {"chat_template_kwargs": _DISABLED}}


@pytest.mark.parametrize("mode", ["full", "stream", "raw_request"])
async def test_plain_client_direct_generator_keywords(reasoning_app, mocker, mode):
    app = await reasoning_app(frontend="", chat_template=_STOCK)
    chat = app.openai_serving_chat
    client = chat.engine_client = mocker.Mock(spec=EngineClient, model_config=app.vllm_config.model_config)
    req = ChatCompletionRequest(messages=_MESSAGES, modalities=["text"], stream=mode != "full")
    tok = app.engine_client.renderer.get_tokenizer()
    args: tuple = ("req", "m", [], tok, RequestResponseMetadata(request_id="req"))
    parser = mocker.Mock(spec=ReasoningParser)
    if mode == "full":
        parser.extract_reasoning.return_value = ("parsed", "Paris")
        result = await chat.chat_completion_full_generator(req, _results(), *args, reasoning_parser=parser)
        assert result.choices[0].message.reasoning == "parsed"
        return
    if mode == "stream":
        parser.is_reasoning_end.return_value = False
        parser.extract_reasoning_streaming.return_value = DeltaMessage(reasoning="parsed")
        stream = chat.chat_completion_stream_generator(req, _results(), *args, reasoning_parser=parser)
    else:
        terminate = mocker.patch("vllm_omni.entrypoints.openai.serving_chat.terminate_if_errored")
        failed, raw = mocker.MagicMock(), mocker.Mock()
        failed.__aiter__.side_effect = EngineDeadError()
        stream = chat.chat_completion_stream_generator(req, failed, *args, raw_request=raw)
    chunks = [chunk async for chunk in stream]
    assert chunks[-1].strip() == "data: [DONE]"
    if mode == "stream":
        assert any(json.loads(c[6:])["choices"][0]["delta"].get("reasoning") == "parsed" for c in chunks[:-1])
    else:
        terminate.assert_called_once_with(server=raw.app.state.server, engine=client)


@pytest.mark.parametrize("nested", ["", "deepseek_r1"])
async def test_api_server_parser_isolation(monkeypatch, nested):
    config = StructuredOutputsConfig(backend="xgrammar", reasoning_parser=nested)
    args = _minimal_args(reasoning_parser="qwen3", structured_outputs_config=config)
    await _serve_assembled_app(monkeypatch, _FakeEngineClient(), args)
    assert api_server.OpenAIServingCompletion is OpenAIServingCompletion
    assert api_server.OpenAIServingResponses is OpenAIServingResponses
    assert api_server.AnthropicServingMessages is AnthropicServingMessages
    assert config.reasoning_parser == nested
    assert api_server._resolve_frontend_reasoning_parser(args) == (nested or "qwen3")
    cli = {"reasoning_parser": args.reasoning_parser, "structured_outputs_config": args.structured_outputs_config}
    plan = VllmOmniConfig.from_pipeline_config(resolve_pipeline_config("qwen3_tts_fused"), cli_overrides=cli)
    assert plan.stage_by_id(0).structured_outputs_config == config


@pytest.mark.parametrize("kind", ["raw", "prebuilt", "diffusion"])
async def test_stage_zero_reasoning_metadata(reasoning_app, kind):
    engine = (await reasoning_app()).engine_client.engine
    if kind == "diffusion":
        engine.stage_metadata[0] = StageRuntimeInfo(True, "image", "diffusion")
    engine.stage_pools[0].takes_full_payload_input = kind == "raw"
    params = engine.default_sampling_params_list[0]
    prompt = EngineCoreRequest("req", [1], None, params, None, 0.0, None, None, None) if kind == "prebuilt" else "hi"
    kwargs = _DISABLED.copy()
    msg = engine._build_add_request_message("req", prompt, reasoning_ended=True, reasoning_parser_kwargs=kwargs)
    assert msg.reasoning_ended is msg.reasoning_parser_kwargs is None
    kwargs.clear()
    if kind != "diffusion":
        assert msg.prompt.reasoning_ended is True and msg.prompt.reasoning_parser_kwargs == _DISABLED
    if kind == "prebuilt":
        assert msg.prompt is prompt


@pytest.mark.parametrize("entry", [0, 1])
async def test_joyai_stage1_reasoning_handoff(reasoning_app, entry):
    app = await reasoning_app(model="joyai_vl_interaction_asr")
    omni = app.engine_client
    omni._compute_final_stage_id = lambda _: 1
    omni._compute_final_output_stage_ids = lambda _: [1]
    omni.resolve_entry_stage_id = lambda _: entry
    omni.get_stage_renderer = lambda _: omni.renderer
    req = ChatCompletionRequest(**_CHAT)
    msg = await _submit(app, app.openai_serving_chat.create_chat_completion(req))
    assert msg.entry_stage_id == entry and msg.final_stage_id == 1
    text = FakeStageClient(final_output=True, is_comprehension=True)
    pools = _build_stage_pools([[FakeStageClient()], [text]], stage_vllm_configs=omni.engine.stage_vllm_configs)
    metadata = omni.engine.stage_metadata
    orch = Orchestrator(asyncio.Queue(), asyncio.Queue(), asyncio.Queue(), pools, stage_metadata=metadata)
    orch._stage_input_processors[1] = omni.input_processor
    orch._upgrade_processed_stage_request = lambda req, _: OmniEngineCoreRequest.from_request(req)
    await orch._handle_add_request(msg)
    if not entry:
        assert msg.prompt.reasoning_ended is msg.prompt.reasoning_parser_kwargs is None
        state = orch.request_states[msg.request_id]
        output = make_text_omni_output(msg.request_id, "hello", [15], "stop")
        await orch._forward_to_next_stage(msg.request_id, 0, output, state, target_stage_id=1)
    core = text.add_request_calls[0][0]
    assert core.reasoning_ended is (True if entry else None)
    assert core.reasoning_parser_kwargs["chat_template_kwargs"]["enable_thinking"] is False
    assert _mask(app, core) == _ENFORCE

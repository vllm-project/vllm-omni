# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU tests for serving-mode selection, duplex API wiring and warmup."""

from __future__ import annotations

import asyncio
from argparse import Namespace
from dataclasses import replace
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.datastructures import State
from starlette.websockets import WebSocketDisconnect
from vllm.entrypoints.openai.models.protocol import BaseModelPath

import vllm_omni.entrypoints.duplex.openai as duplex_openai
from vllm_omni.config import stage_config
from vllm_omni.config.config_factory import StageConfigFactory
from vllm_omni.config.stage_config import DuplexSessionRuntimeConfig, PipelineConfig, StagePipelineConfig
from vllm_omni.engine.duplex.config import DuplexCapabilities
from vllm_omni.entrypoints.duplex.openai import OpenAIRealtimeHandler
from vllm_omni.entrypoints.duplex.serving import OmniDuplexSessionHandler
from vllm_omni.entrypoints.duplex.warmup import wait_for_duplex_warmup
from vllm_omni.entrypoints.duplex_omni import DuplexOmni
from vllm_omni.entrypoints.openai import api_server
from vllm_omni.entrypoints.openai.realtime import connection as realtime_connection
from vllm_omni.utils.tracking_parser import TrackingNamespace

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

# ``app.state`` of a duplex-only server. Presence is not enough: a route whose
# handler is missing answers "not available", so "not wired" is written as None.
_DUPLEX_APP_STATE_KEYS = {
    "engine_client",
    "log_stats",
    "args",
    "sleeping_stages",
    "stage_configs",
    "vllm_config",
    "diffusion_engine",
    "openai_serving_models",
    "serving_tokenization",
    "serving_tokens",
    "online_renderer",
    "openai_serving_chat",
    "openai_serving_chat_batch",
    "openai_serving_completion",
    "openai_serving_responses",
    "openai_serving_embedding",
    "openai_serving_pooling",
    "openai_serving_classification",
    "openai_serving_scores",
    "openai_serving_transcription",
    "openai_serving_translation",
    "openai_serving_speech",
    "openai_serving_audio_generate",
    "openai_serving_video",
    "openai_streaming_speech",
    "openai_streaming_video",
    "openai_streaming_video_output",
    "openai_serving_realtime_robot",
    "anthropic_serving_messages",
    "openai_serving_duplex",
    "run_serving",
    "enable_server_load_tracking",
    "server_load_metrics",
}
#: ``openai_serving_chat`` is absent: a duplex engine also serves chat, through
#: the ordinary turn-based service, because DuplexOmni extends AsyncOmni.
#: ``online_renderer`` is absent for the same reason -- the chat service needs it.
_DUPLEX_MUST_BE_NONE = _DUPLEX_APP_STATE_KEYS - {
    "engine_client",
    "log_stats",
    "args",
    "sleeping_stages",
    "stage_configs",
    "vllm_config",
    "openai_serving_models",
    "openai_serving_duplex",
    "openai_serving_chat",
    "online_renderer",
    "enable_server_load_tracking",
    "server_load_metrics",
}
_DUPLEX_MUST_BE_WIRED = {
    "engine_client",
    "args",
    "stage_configs",
    "vllm_config",
    "openai_serving_models",
    "openai_serving_duplex",
    "openai_serving_chat",
}


class _FakeDuplexOmni(DuplexOmni):
    """A ``DuplexOmni`` without an engine: only what the app-state wiring reads."""

    def __init__(self) -> None:
        self.model = "demo-duplex-model"
        self.engine = SimpleNamespace(duplex_frontend_group_count=1)
        self._stage_configs = [object(), object(), object()]
        self._vllm_config = SimpleNamespace(
            lora_config=None,
            model_config=SimpleNamespace(),
            parallel_config=SimpleNamespace(_api_process_rank=0),
        )
        self._duplex_session_config = DuplexSessionRuntimeConfig()
        self._capabilities = DuplexCapabilities(supports_chat_completions=True)

    async def get_vllm_config(self):
        return self._vllm_config

    async def get_supported_tasks(self) -> tuple[str, ...]:
        return ("generate",)

    async def get_tokenizer(self):
        return SimpleNamespace(chat_template="{{ messages }}")

    @property
    def stage_configs(self) -> list[object]:
        return self._stage_configs

    @property
    def duplex_session_config(self) -> DuplexSessionRuntimeConfig:
        return self._duplex_session_config

    @property
    def duplex_capabilities(self) -> DuplexCapabilities:
        return self._capabilities

    # Properties on AsyncOmni, so the fake overrides rather than assigns them.
    @property
    def model_config(self) -> SimpleNamespace:
        return SimpleNamespace()

    @property
    def renderer(self) -> SimpleNamespace:
        return SimpleNamespace()


class _FakeModels:
    def __init__(self, *args, **kwargs) -> None:
        self.base_model_paths = kwargs.get("base_model_paths") or []


def test_realtime_handler_reads_both_vad_model_paths() -> None:
    config = DuplexSessionRuntimeConfig(
        server_vad_model_path="/silero.onnx",
        semantic_vad_model_path="/smart-turn.onnx",
    )
    engine = SimpleNamespace(engine=SimpleNamespace(duplex_session_config=config))

    handler = OpenAIRealtimeHandler.from_engine_client(engine)

    assert handler._vad_backend_provider.model_path == "/silero.onnx"
    assert handler._semantic_vad_backend_provider.model_path == "/smart-turn.onnx"


@pytest.mark.asyncio
async def test_realtime_handler_passes_both_vad_providers(monkeypatch) -> None:
    created = []

    class _RecordingConnection:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs
            created.append(self)

        async def handle_connection(self) -> None:
            return None

    async def _no_warmup(_websocket) -> None:
        return None

    monkeypatch.setattr(realtime_connection, "OpenAIFullDuplexConnection", _RecordingConnection)
    monkeypatch.setattr(duplex_openai, "wait_for_duplex_warmup", _no_warmup)
    config = DuplexSessionRuntimeConfig(
        server_vad_model_path="/silero.onnx",
        semantic_vad_model_path="/smart-turn.onnx",
    )
    handler = OpenAIRealtimeHandler.from_engine_client(
        SimpleNamespace(engine=SimpleNamespace(duplex_session_config=config))
    )
    state = SimpleNamespace(
        diffusion_engine=None,
        engine_client=object(),
        openai_serving_chat=object(),
        openai_serving_models=_FakeModels(base_model_paths=[BaseModelPath(name="demo-model", model_path="demo-model")]),
        args=Namespace(tool_call_parser=None, enable_auto_tool_choice=False),
    )
    websocket = SimpleNamespace(app=SimpleNamespace(state=state), query_params={})

    await handler.handle_websocket(websocket)

    assert created[0].kwargs["vad_backend_provider"] is handler._vad_backend_provider
    assert created[0].kwargs["semantic_vad_backend_provider"] is handler._semantic_vad_backend_provider


def _minimal_args(**overrides) -> SimpleNamespace:
    args = SimpleNamespace(
        model="demo-duplex-model",
        served_model_name=None,
        disable_log_stats=True,
        enable_log_requests=False,
        max_log_len=None,
        enable_server_load_tracking=False,
        trust_remote_code=True,
        deploy_config=None,
        # What the chat service reads when a duplex model also serves chat.
        chat_template=None,
        chat_template_content_format="auto",
        trust_request_chat_template=False,
        default_chat_template_kwargs=None,
        response_role="assistant",
        return_tokens_as_token_ids=False,
        enable_auto_tool_choice=False,
        exclude_tools_when_tool_choice_none=False,
        tool_call_parser=None,
        structured_outputs_config=SimpleNamespace(reasoning_parser=None),
        enable_prompt_tokens_details=False,
        enable_force_include_usage=False,
        enable_log_outputs=False,
        enable_log_deltas=False,
        log_error_stack=False,
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


# --------------------------------------------------------------------------- #
# Startup: which entrypoint class serves the model                            #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("pipeline_config", "expected"),
    [
        (SimpleNamespace(duplex_plugin="pkg.mod.Plugin", default_deploy_config_name=None), False),
        (SimpleNamespace(duplex_plugin=None), False),
        (SimpleNamespace(duplex_plugin=""), False),
        (SimpleNamespace(), False),
        (None, False),
    ],
)
def test_duplex_model_probe_follows_the_pipeline_plugin(monkeypatch, pipeline_config, expected: bool) -> None:
    """A plugin is necessary but the effective deploy mode also selects duplex."""
    seen: dict[str, object] = {}

    def fake_get_pipeline_config(*, model, trust_remote_code, deploy_config_path=None, **_kwargs):
        seen.update(model=model, trust_remote_code=trust_remote_code, deploy_config_path=deploy_config_path)
        return pipeline_config

    monkeypatch.setattr(StageConfigFactory, "get_pipeline_config", fake_get_pipeline_config)

    kwargs = {"trust_remote_code": True, "deploy_config": None}
    assert api_server._should_serve_duplex("demo-duplex-model", kwargs) is expected
    assert seen == {
        "model": "demo-duplex-model",
        "trust_remote_code": True,
        "deploy_config_path": None,
    }


def test_duplex_model_probe_propagates_resolution_errors(monkeypatch) -> None:
    """A pipeline that cannot be resolved must fail startup, not fall back to turn-based."""

    def fake_get_pipeline_config(**_kwargs):
        raise ValueError("needs trust_remote_code=True")

    monkeypatch.setattr(StageConfigFactory, "get_pipeline_config", fake_get_pipeline_config)

    with pytest.raises(ValueError, match="trust_remote_code"):
        api_server._should_serve_duplex("demo-duplex-model", {})


@pytest.fixture
def duplex_pipeline():
    return PipelineConfig(
        model_type="demo",
        stages=(StagePipelineConfig(stage_id=0, model_stage="demo", final_output=True),),
        duplex_plugin="pkg.mod.Plugin",
    )


@pytest.mark.parametrize("session_mode", ["turn", "duplex"])
@pytest.mark.parametrize("config_source", ["explicit", "default", "basename", "inherited"])
@pytest.mark.asyncio
async def test_serving_mode_selects_engine_and_preserves_stage_config(
    monkeypatch, tmp_path, duplex_pipeline, session_mode, config_source
):
    base_path = tmp_path / "base.yaml"
    base_path.write_text("session_mode: duplex\nstages:\n  - stage_id: 0\n    max_num_seqs: 4\n")
    deploy_path = tmp_path / "deploy.yaml"
    deploy_path.write_text(f"base_config: base.yaml\nsession_mode: {session_mode}\n")
    if config_source == "inherited":
        deploy_path = tmp_path / "overlay.yaml"
        deploy_path.write_text("base_config: deploy.yaml\n")
    pipeline = replace(duplex_pipeline, default_deploy_config_name=deploy_path.name)
    monkeypatch.setattr(StageConfigFactory, "get_pipeline_config", lambda **_: pipeline)
    monkeypatch.setattr(stage_config, "_DEPLOY_DIR", tmp_path)
    kwargs = {}
    if config_source != "default":
        kwargs["deploy_config"] = deploy_path.name if config_source == "basename" else str(deploy_path)

    created = []

    class TurnEngine:
        def __init__(self, model, **engine_kwargs):
            self.model = model
            self.kwargs = engine_kwargs
            self.closed = False
            created.append(self)

        def shutdown(self):
            self.closed = True

    class DuplexEngine(TurnEngine):
        pass

    monkeypatch.setattr(api_server, "AsyncOmni", TurnEngine)
    monkeypatch.setattr(api_server, "DuplexOmni", DuplexEngine)
    args = TrackingNamespace(
        Namespace(model="demo-model", disable_log_stats=True, **kwargs), frozenset({"model", *kwargs})
    )
    async with api_server.build_async_omni_from_stage_config(args) as engine:
        assert type(engine) is (DuplexEngine if session_mode == "duplex" else TurnEngine)
        assert engine.model == "demo-model"
        assert engine.kwargs == {**kwargs, "log_stats": False}
        assert not engine.closed
    assert len(created) == 1
    assert engine.closed
    deploy = stage_config.load_deploy_config(deploy_path)
    assert deploy.session_mode == session_mode
    assert deploy.stages[0].max_num_seqs == 4


@pytest.mark.parametrize("contents", ["session_mode: null\n", "session_mode: typo\n"])
def test_duplex_serving_rejects_invalid_mode(monkeypatch, tmp_path, duplex_pipeline, contents):
    deploy_path = tmp_path / "deploy.yaml"
    deploy_path.write_text(contents)
    monkeypatch.setattr(StageConfigFactory, "get_pipeline_config", lambda **_: duplex_pipeline)
    with pytest.raises(ValueError, match="session_mode: turn or duplex"):
        api_server._should_serve_duplex("demo-model", {"deploy_config": str(deploy_path)})


def test_duplex_serving_defaults_to_turn_without_a_deploy_config(monkeypatch, duplex_pipeline):
    monkeypatch.setattr(StageConfigFactory, "get_pipeline_config", lambda **_: duplex_pipeline)
    assert api_server._should_serve_duplex("demo-model", {}) is False


def test_duplex_serving_propagates_deploy_load_errors(monkeypatch, tmp_path, duplex_pipeline):
    monkeypatch.setattr(StageConfigFactory, "get_pipeline_config", lambda **_: duplex_pipeline)
    with pytest.raises(FileNotFoundError):
        api_server._should_serve_duplex("demo-model", {"deploy_config": str(tmp_path / "missing.yaml")})


@pytest.mark.parametrize("deploy_name,expected", [("minicpmo_4_5.yaml", True), ("minicpmo_4_5_turn.yaml", False)])
def test_minicpmo_serving_profiles(monkeypatch, deploy_name, expected):
    from vllm_omni.model_executor.models.minicpmo_4_5.pipeline import MINICPMO_4_5_PIPELINE

    monkeypatch.setattr(StageConfigFactory, "get_pipeline_config", lambda **_: MINICPMO_4_5_PIPELINE)
    assert api_server._should_serve_duplex("openbmb/MiniCPM-o-4_5", {"deploy_config": deploy_name}) is expected
    assert api_server._should_serve_duplex("openbmb/MiniCPM-o-4_5", {}) is True


def test_process_worker_rejects_chat_fallback_before_starting_stages(monkeypatch) -> None:
    from vllm_omni.engine.async_omni_engine import AsyncOmniEngine
    from vllm_omni.entrypoints.duplex_omni import _ProcessWorkerRuntime
    from vllm_omni.model_executor.models.qwen3_omni.pipeline import QWEN3_OMNI_CHAT_FALLBACK_PIPELINE

    def bootstrap(engine, model, **kwargs):
        engine.model = model
        engine.pipeline_config = QWEN3_OMNI_CHAT_FALLBACK_PIPELINE
        engine.deploy_config = SimpleNamespace(session_mode="duplex", duplex_session=DuplexSessionRuntimeConfig())
        engine._validate_deployment()
        pytest.fail("The fallback worker reached stage startup")

    monkeypatch.setattr(AsyncOmniEngine, "__init__", bootstrap)
    monkeypatch.setattr("vllm_omni.entrypoints.omni_base.omni_snapshot_download", lambda model, **kwargs: model)
    monkeypatch.setattr("vllm.plugins.load_general_plugins", lambda: None)
    with pytest.raises(ValueError, match="chat fallback requires the in-process duplex backend"):
        _ProcessWorkerRuntime("demo-qwen-model", {})


def test_duplex_model_probe_uses_the_effective_deploy_session_mode(monkeypatch) -> None:
    """Qwen's ordinary default stays turn-based; its duplex overlay selects the engine."""

    pipeline = SimpleNamespace(
        duplex_plugin="pkg.mod.Plugin",
        default_deploy_config_name="qwen3_omni_moe.yaml",
    )

    def fake_get_pipeline_config(**_kwargs):
        return pipeline

    monkeypatch.setattr(StageConfigFactory, "get_pipeline_config", fake_get_pipeline_config)

    assert api_server._should_serve_duplex("demo-qwen-model", {}) is False
    assert api_server._should_serve_duplex("demo-qwen-model", {"deploy_config": "qwen3_omni_duplex.yaml"}) is True
    assert (
        api_server._should_serve_duplex("demo-qwen-model", {"deploy_config": "qwen3_omni_chat_fallback.yaml"}) is True
    )
    assert api_server._should_serve_duplex("demo-qwen-model", {"deploy_config": "qwen3_omni_moe.yaml"}) is False


@pytest.mark.parametrize(
    "deploy_name,expected",
    [
        (None, True),
        ("realtime_venus_omni.yaml", True),
        ("realtime_venus_omni_turn.yaml", False),
    ],
)
def test_realtime_venus_serving_profiles(monkeypatch, deploy_name, expected):
    from vllm_omni.model_executor.models.realtime_venus.pipeline import REALTIME_VENUS_OMNI_PIPELINE

    monkeypatch.setattr(StageConfigFactory, "get_pipeline_config", lambda **_: REALTIME_VENUS_OMNI_PIPELINE)
    kwargs = {} if deploy_name is None else {"deploy_config": deploy_name}
    assert api_server._should_serve_duplex("Realtime-Venus-Omni", kwargs) is expected


@pytest.mark.parametrize("asr", [False, True])
@pytest.mark.parametrize("duplex", [False, True])
def test_joyai_serving_profiles(monkeypatch, asr, duplex):
    from vllm_omni.model_executor.models.joyai_vl_interaction.pipeline import (
        JOYAI_VL_INTERACTION_ASR_PIPELINE,
        JOYAI_VL_INTERACTION_PIPELINE,
    )

    pipeline = JOYAI_VL_INTERACTION_ASR_PIPELINE if asr else JOYAI_VL_INTERACTION_PIPELINE
    monkeypatch.setattr(StageConfigFactory, "get_pipeline_config", lambda **_: pipeline)
    name = "joyai_vl_interaction" + ("_asr" if asr else "") + ("_duplex" if duplex else "") + ".yaml"
    assert (
        api_server._should_serve_duplex("jdopensource/JoyAI-VL-Interaction-Preview", {"deploy_config": name}) is duplex
    )
    assert not api_server._should_serve_duplex("jdopensource/JoyAI-VL-Interaction-Preview", {})


# --------------------------------------------------------------------------- #
# app.state of a duplex-only server                                           #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("log_error_stack", "group_count"),
    [(False, 1), (True, 1), (False, 0)],
    ids=["healthy", "log-error-stack", "no-live-group"],
)
async def test_duplex_app_state_wires_only_the_session_surfaces(
    monkeypatch, mocker, log_error_stack, group_count
) -> None:
    """Lock the duplex ``app.state``: the two session-backed surfaces are live, every turn-based service is None.

    Fails if a turn-based service is wired into a duplex server (its route
    would answer instead of reporting "not available"), or if a key the routes
    read disappears. ``openai_serving_chat`` is the one shared name: the route
    is served, but by the adapter that runs it on a duplex session, never by
    the turn-based chat service.
    """
    monkeypatch.setattr(api_server, "OpenAIServingModels", _FakeModels)
    renderer_ctor = mocker.patch.object(api_server, "OnlineRenderer")
    derenderer_ctor = mocker.patch.object(api_server, "OnlineDerenderer")
    monkeypatch.setattr(api_server, "OmniOpenAIServingChat", lambda **kwargs: SimpleNamespace(**kwargs))
    engine = _FakeDuplexOmni()
    engine.engine.duplex_frontend_group_count = group_count
    warning = mocker.spy(api_server.logger, "warning")
    state = State()

    await api_server.omni_init_app_state(engine, state, _minimal_args(log_error_stack=log_error_stack))

    present = {key for key in _DUPLEX_APP_STATE_KEYS if hasattr(state, key)}
    assert present == _DUPLEX_APP_STATE_KEYS
    not_wired = sorted(key for key in _DUPLEX_MUST_BE_WIRED if getattr(state, key) is None)
    assert not not_wired, f"duplex app.state keys registered but not wired: {not_wired}"
    unexpectedly_set = sorted(key for key in _DUPLEX_MUST_BE_NONE if getattr(state, key) is not None)
    assert not unexpectedly_set, f"turn-based services wired into a duplex server: {unexpectedly_set}"
    assert isinstance(state.openai_serving_duplex, OmniDuplexSessionHandler)
    assert state.openai_serving_chat is not None
    renderer_ctor.assert_called_once()
    derenderer_ctor.assert_called_once()
    assert renderer_ctor.call_args.kwargs["log_error_stack"] is log_error_stack
    assert derenderer_ctor.call_args.kwargs["log_error_stack"] is log_error_stack
    assert state.openai_serving_chat.online_renderer is state.online_renderer is renderer_ctor.return_value
    state.online_renderer.warmup.assert_called_once_with()
    assert state.engine_client is engine
    assert state.vllm_config is engine._vllm_config
    assert any("no complete replica group" in call.args[0] for call in warning.call_args_list) == (group_count == 0)


@pytest.mark.asyncio
async def test_api_shutdown_closes_the_duplex_handler() -> None:
    calls: list[str] = []

    class Handler:
        async def close(self) -> None:
            calls.append("closed")

    await api_server._close_duplex_handler(SimpleNamespace(openai_serving_duplex=Handler()))

    assert calls == ["closed"]


# --------------------------------------------------------------------------- #
# Routes                                                                      #
# --------------------------------------------------------------------------- #


class _RecordingHandler:
    """Stands in for ``OmniDuplexSessionHandler`` on the app state."""

    def __init__(self) -> None:
        self.queries: list[dict[str, str]] = []

    async def handle_realtime_session(self, websocket) -> None:
        await websocket.accept()
        self.queries.append(dict(websocket.query_params))
        await websocket.send_json({"type": "session.created", "session": {"id": "duplex-test"}})
        await websocket.close()


def _duplex_app(handler: object) -> FastAPI:
    app = FastAPI()
    app.include_router(api_server.router)
    app.state.openai_serving_duplex = handler
    return app


def _turn_based_realtime_app(handler: object | None, mocker) -> FastAPI:
    app = _duplex_app(handler)
    app.state.args = Namespace()
    app.state.openai_serving_models = _FakeModels(
        base_model_paths=[BaseModelPath(name="omni-model", model_path="omni-model")]
    )
    app.state.engine_client = mocker.Mock()
    app.state.openai_serving_chat = mocker.Mock()
    app.state.openai_realtime_handler = OpenAIRealtimeHandler()
    return app


def _assert_openai_realtime_connection(client: TestClient, path: str) -> None:
    with client.websocket_connect(path) as websocket:
        assert websocket.receive_json()["type"] == "session.created"
        websocket.send_json({"type": "unknown_event"})
        error = websocket.receive_json()
        assert error["type"] == "error"
        assert error["error"]["type"] == "invalid_request_error"
        assert error["error"]["code"] == "invalid_event"


@pytest.mark.parametrize("path", ["/v1/duplex", "/v1/realtime?duplex=1"])
def test_both_duplex_routes_reach_the_session_handler(path: str) -> None:
    """``/v1/duplex`` is an alias of ``/v1/realtime?duplex=1``: same handler, same protocol."""
    handler = _RecordingHandler()

    with TestClient(_duplex_app(handler)) as client:
        with client.websocket_connect(path) as websocket:
            assert websocket.receive_json()["type"] == "session.created"
            with pytest.raises(WebSocketDisconnect):
                websocket.receive_text()

    assert len(handler.queries) == 1


@pytest.mark.parametrize("flag", ["1", "true", "on"])
def test_realtime_route_switches_to_duplex_only_for_the_documented_flag_values(flag: str) -> None:
    handler = _RecordingHandler()

    with TestClient(_duplex_app(handler)) as client:
        with client.websocket_connect(f"/v1/realtime?duplex={flag}") as websocket:
            assert websocket.receive_json()["type"] == "session.created"
            with pytest.raises(WebSocketDisconnect):
                websocket.receive_text()

    assert handler.queries == [{"duplex": flag}]


@pytest.mark.parametrize("query", ["", "?model=openbmb%2FMiniCPM-o-4_5"])
def test_realtime_without_a_duplex_flag_reaches_the_session_handler(query: str) -> None:
    """A bare connection to a duplex deployment is a duplex session.

    ``?duplex=1`` is the spelling the server advertises, but it is not a
    requirement: a deployment that declares a duplex plugin answers plain
    ``/v1/realtime`` too, so a stock Realtime client needs no vendor query
    parameter.
    """
    handler = _RecordingHandler()

    with TestClient(_duplex_app(handler)) as client:
        with client.websocket_connect(f"/v1/realtime{query}") as websocket:
            assert websocket.receive_json()["type"] == "session.created"
            with pytest.raises(WebSocketDisconnect):
                websocket.receive_text()

    assert len(handler.queries) == 1


@pytest.mark.parametrize("query", ["?duplex=0", "?duplex=false", "?duplex=off"])
def test_realtime_opted_out_of_duplex_falls_through_to_the_turn_based_route(query: str, mocker) -> None:
    handler = _RecordingHandler()
    app = _turn_based_realtime_app(handler, mocker)

    with TestClient(app) as client:
        _assert_openai_realtime_connection(client, f"/v1/realtime{query}")

    assert handler.queries == []


def test_turn_based_deployment_uses_openai_realtime(mocker) -> None:
    app = _turn_based_realtime_app(None, mocker)

    with TestClient(app) as client:
        _assert_openai_realtime_connection(client, "/v1/realtime?model=omni-model")


def test_turn_based_realtime_answers_session_update_with_session_updated(mocker) -> None:
    """Clients send session.update right after session.created and expect session.updated next."""
    app = _turn_based_realtime_app(None, mocker)

    with TestClient(app) as client:
        with client.websocket_connect("/v1/realtime?model=omni-model") as websocket:
            assert websocket.receive_json()["type"] == "session.created"
            websocket.send_json(
                {"type": "session.update", "session": {"type": "realtime", "instructions": "Be brief."}}
            )
            assert websocket.receive_json()["type"] == "session.updated"


# --------------------------------------------------------------------------- #
# Startup warmup gate                                                         #
# --------------------------------------------------------------------------- #


def _warmup_websocket(warmup_done: asyncio.Event | None, query: dict[str, str]) -> SimpleNamespace:
    return SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(duplex_warmup_done=warmup_done)),
        query_params=query,
    )


@pytest.mark.asyncio
async def test_warmup_gate_holds_clients_until_the_warmup_session_finishes() -> None:
    warmup_done = asyncio.Event()
    websocket = _warmup_websocket(warmup_done, {})

    waiting = asyncio.create_task(wait_for_duplex_warmup(websocket))
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(asyncio.shield(waiting), timeout=0.05)

    warmup_done.set()
    await asyncio.wait_for(waiting, timeout=1.0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("warmup_done", "query"),
    [
        (None, {}),
        (asyncio.Event(), {"vllm_omni_warmup": "1"}),
    ],
    ids=["no-warmup-configured", "the-warmup-connection-itself"],
)
async def test_warmup_gate_lets_the_warmup_connection_and_plain_servers_through(warmup_done, query) -> None:
    websocket = _warmup_websocket(warmup_done, query)

    await asyncio.wait_for(wait_for_duplex_warmup(websocket), timeout=1.0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "supports_chat, supported_tasks", [(False, ("generate",)), (True, ())], ids=["no-capability", "no-generation"]
)
async def test_duplex_chat_initialization_respects_model_gates(
    monkeypatch, mocker, supports_chat, supported_tasks
) -> None:
    """Neither gate may construct or warm up a chat renderer."""
    monkeypatch.setattr(api_server, "OpenAIServingModels", _FakeModels)
    renderer_ctor = mocker.patch.object(api_server, "OnlineRenderer")
    derenderer_ctor = mocker.patch.object(api_server, "OnlineDerenderer")
    chat_ctor = mocker.patch.object(api_server, "OmniOpenAIServingChat")
    engine = _FakeDuplexOmni()
    engine._capabilities = DuplexCapabilities(supports_chat_completions=supports_chat)
    mocker.patch.object(engine, "get_supported_tasks", return_value=supported_tasks)
    state = State()

    await api_server.omni_init_app_state(engine, state, _minimal_args())

    assert state.openai_serving_chat is None
    assert state.openai_serving_chat_batch is None
    renderer_ctor.assert_not_called()
    derenderer_ctor.assert_not_called()
    chat_ctor.assert_not_called()
    assert isinstance(state.openai_serving_duplex, OmniDuplexSessionHandler)


def test_qwen_plugin_preserves_custom_turn_deployment_default(monkeypatch, tmp_path):
    from vllm_omni.model_executor.models.qwen3_omni.pipeline import QWEN3_OMNI_PIPELINE

    monkeypatch.setattr(StageConfigFactory, "get_pipeline_config", lambda **kwargs: QWEN3_OMNI_PIPELINE)
    deploy = tmp_path / "qwen.yaml"
    deploy.write_text("stages: []\n")
    assert not api_server._should_serve_duplex("qwen", {"deploy_config": str(deploy)})
    deploy.write_text("session_mode: duplex\nstages: []\n")
    assert api_server._should_serve_duplex("qwen", {"deploy_config": str(deploy)})


@pytest.mark.parametrize("flag", ["1", "true", "on"])
def test_turn_deployment_rejects_explicit_duplex_without_falling_back_to_stt(flag: str) -> None:
    app = _duplex_app(None)
    with TestClient(app) as client:
        with client.websocket_connect(f"/v1/realtime?duplex={flag}") as websocket:
            assert websocket.receive_json() == {
                "type": "error",
                "code": "unsupported",
                "error": "VAD realtime is not enabled",
            }
            with pytest.raises(WebSocketDisconnect) as exc:
                websocket.receive_text()
            assert exc.value.code == 1008


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "explicit_template, pipeline_template, tokenizer_template, tokenizer_error, expected",
    [
        ("explicit", "pipeline", None, False, "explicit"),
        (None, "pipeline", "tokenizer", False, "pipeline"),
        (None, None, "tokenizer", False, None),
        (None, None, None, False, "model-json"),
        (None, None, None, True, "model-json"),
    ],
)
async def test_shared_chat_template_resolution(
    mocker, explicit_template, pipeline_template, tokenizer_template, tokenizer_error, expected
):
    engine = _FakeDuplexOmni()
    engine.engine = SimpleNamespace(pipeline_config=SimpleNamespace(chat_template=pipeline_template))
    tokenizer = mocker.patch.object(
        engine,
        "get_tokenizer",
        return_value=SimpleNamespace(chat_template=tokenizer_template),
        side_effect=RuntimeError("tokenizer unavailable") if tokenizer_error else None,
    )
    mocker.patch.object(api_server, "load_chat_template", return_value=explicit_template)
    model_template = mocker.patch.object(api_server, "_load_model_chat_template_json", return_value="model-json")

    assert await api_server._resolve_chat_template(engine, _minimal_args()) == expected
    assert tokenizer.call_count == (0 if explicit_template is not None or pipeline_template is not None else 1)
    assert model_template.call_count == (1 if expected == "model-json" else 0)

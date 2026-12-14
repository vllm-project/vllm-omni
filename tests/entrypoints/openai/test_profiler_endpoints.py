# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from vllm_omni.entrypoints.openai import api_server

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    ("path", "engine_method"),
    [
        ("/start_profile", "start_profile"),
        ("/stop_profile", "stop_profile"),
    ],
)
def test_profiler_endpoint_forwards_selected_stages(path: str, engine_method: str) -> None:
    engine_client = SimpleNamespace(
        start_profile=AsyncMock(),
        stop_profile=AsyncMock(),
    )

    app = FastAPI()
    app.include_router(api_server.profiler_router)
    app.state.engine_client = engine_client

    response = TestClient(app).post(path, json={"stages": [1]})

    assert response.status_code == 200
    assert response.json() == {"status": "SUCCESS"}
    getattr(engine_client, engine_method).assert_awaited_once_with(stages=[1])


@pytest.mark.asyncio
async def test_profiler_endpoints_mount_for_single_stage_diffusion_with_profiler_config(monkeypatch, tmp_path) -> None:
    """Single-stage diffusion with stage 0 profiler_config must mount /start_profile and /stop_profile."""
    import asyncio
    from contextlib import asynccontextmanager

    from vllm_omni.entrypoints.serve.profile.utils import _should_enable_profiler_endpoints

    stage_configs = [
        SimpleNamespace(
            stage_id=0,
            stage_type="diffusion",
            engine_args=SimpleNamespace(
                profiler_config={
                    "profiler": "torch",
                    "torch_profiler_dir": str(tmp_path / "traces"),
                }
            ),
        )
    ]
    assert _should_enable_profiler_endpoints(stage_configs) is True

    captured: dict[str, object] = {}

    class _FakeDiffusionEngineClient:
        def __init__(self) -> None:
            self.stage_configs = stage_configs
            self.endpoint_restrictions: dict[str, object] = {}
            self.start_profile = AsyncMock()
            self.stop_profile = AsyncMock()

        async def get_vllm_config(self):
            return None

        async def get_supported_tasks(self):
            return ("generate",)

        async def get_model_config(self):
            return None

    class _FakeSocket:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    fake_engine = _FakeDiffusionEngineClient()

    @asynccontextmanager
    async def fake_build_async_omni(*_args, **_kwargs):
        yield fake_engine

    def fake_build_openai_app(_args, supported_tasks=None, model_config=None):
        del supported_tasks, model_config
        return FastAPI()

    async def fake_omni_init_app_state(engine_client, state, _args):
        state.engine_client = engine_client

    async def fake_storage_start(*, on_expire):
        del on_expire

    async def fake_storage_stop():
        return None

    async def fake_serve_http(app, **_kwargs):
        captured["app"] = app

        async def _done():
            return None

        task = asyncio.create_task(_done())
        await asyncio.sleep(0)
        return task

    monkeypatch.setattr(api_server, "build_async_omni", fake_build_async_omni)
    monkeypatch.setattr(api_server, "build_openai_app", fake_build_openai_app)
    monkeypatch.setattr(api_server, "omni_init_app_state", fake_omni_init_app_state)
    monkeypatch.setattr(api_server, "shutdown_unsupported_routes", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        api_server,
        "STORAGE_MANAGER",
        SimpleNamespace(start=fake_storage_start, stop=fake_storage_stop),
    )
    monkeypatch.setattr(api_server, "serve_http", fake_serve_http)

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
        model="demo-diffusion-model",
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
    )

    sock = _FakeSocket()
    await api_server.omni_run_server_worker("127.0.0.1:8000", sock, args)

    served_wrapper = captured["app"]
    app = getattr(served_wrapper, "_inner", served_wrapper)
    assert isinstance(app, FastAPI)
    client = TestClient(app)
    resp_start = client.post("/start_profile", json={"stages": [0]})
    resp_stop = client.post("/stop_profile", json={"stages": [0]})
    assert resp_start.status_code == 200
    assert resp_start.json() == {"status": "SUCCESS"}
    assert resp_stop.status_code == 200
    assert resp_stop.json() == {"status": "SUCCESS"}
    fake_engine.start_profile.assert_awaited_once_with(stages=[0])
    fake_engine.stop_profile.assert_awaited_once_with(stages=[0])


@pytest.mark.parametrize("endpoint", ["start_profile", "stop_profile"])
@pytest.mark.parametrize("fail", [False, True])
def test_profiler_endpoint_reports_replica_failure_for_configured_stages(endpoint, fail):
    """Only configured stages receive default requests, and replica failures reach HTTP."""
    worker_results = [None, {"supported": False, "error": "injected replica failure"}] if fail else [None]
    rpc = AsyncMock(return_value=[worker_results])
    app = FastAPI()
    app.include_router(api_server.profiler_router)
    app.state.engine_client = SimpleNamespace(
        stage_configs=[
            {"stage_id": 0},
            SimpleNamespace(stage_id=1, profiler_config=SimpleNamespace(profiler="torch")),
            {"stage_id": 2, "engine_args": {"profiler_config": {"profiler": None}}},
        ],
        **{endpoint: rpc},
    )

    response = TestClient(app).post(f"/{endpoint}")

    assert response.status_code == (500 if fail else 200)
    if fail:
        assert "injected replica failure" in response.json()["detail"]
    rpc.assert_awaited_once_with(stages=[1])

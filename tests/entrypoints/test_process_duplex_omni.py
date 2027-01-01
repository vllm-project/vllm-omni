# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Session-only backend through public handles and the standard HTTP server."""

from __future__ import annotations

import asyncio
import os
import signal

import httpx
import pytest
from fastapi import FastAPI
from vllm.v1.engine.exceptions import EngineDeadError

from tests.engine.duplex.test_process_engine import fake_factory
from vllm_omni.config.endpoint_policy import shutdown_unsupported_routes
from vllm_omni.engine.duplex.events import AudioDelta, SessionClosed, SessionCreated
from vllm_omni.entrypoints.duplex.warmup import lookup_duplex_plugin, warmup_silence_unit
from vllm_omni.entrypoints.duplex_omni import DuplexOmni
from vllm_omni.entrypoints.openai import api_server

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def process_omni(monkeypatch):
    monkeypatch.setattr("vllm_omni.entrypoints.duplex_omni._ProcessWorkerRuntime", fake_factory)
    omni = DuplexOmni("fake", duplex_engine_backend_as_process=True, init_timeout=30)
    yield omni
    omni.shutdown()


def test_launcher_shutdown_from_executor_then_aclose(process_omni):
    """Exercise the launcher's abort path with a live uvloop transport."""
    import uvloop

    async def run():
        handle = await process_omni.open_session()
        engine = process_omni.engine
        await asyncio.get_running_loop().run_in_executor(None, process_omni.shutdown, 0.0)
        await process_omni.aclose()
        assert handle.closed and not process_omni.sessions
        assert engine._process.exitcode == 0
        assert engine._socket.fileno() == -1
        assert engine._channel.writer.is_closing()
        assert all(task.done() for task in engine._tasks)
        assert not process_omni._weak_finalizer.alive

    uvloop.run(run(), debug=True)


@pytest.mark.asyncio
async def test_spawned_worker_sigterm_runs_runtime_shutdown(monkeypatch, tmp_path):
    monkeypatch.setattr("vllm_omni.entrypoints.duplex_omni._ProcessWorkerRuntime", fake_factory)
    marker = tmp_path / "shutdown"
    omni = DuplexOmni("fake", duplex_engine_backend_as_process=True, shutdown_path=str(marker))
    try:
        await omni.check_health()
        worker = omni.engine._process
        assert os.getsid(worker.pid) == worker.pid
        os.kill(worker.pid, signal.SIGTERM)
        await asyncio.to_thread(worker.join, 15)
        assert worker.exitcode == 0
        assert marker.read_text() == "closed"
    finally:
        await omni.aclose()


@pytest.mark.asyncio
async def test_public_handles_and_session_only_guard(process_omni):
    omni = process_omni
    assert omni.session_only
    assert omni.duplex_capabilities.supports_chat_completions
    assert await omni.get_supported_tasks() == ()
    assert await omni.get_vllm_config() is None
    assert omni.vllm_config is None
    assert omni.model_config is None
    assert omni.get_diffusion_od_config() is None
    with pytest.raises(NotImplementedError, match="sessions only"):
        await anext(omni.generate("hello"))
    handles = await asyncio.gather(*(omni.open_session() for _ in range(4)))

    async def exercise(handle):
        stream = handle.events()
        assert isinstance(await anext(stream), SessionCreated)
        for i in range(20):
            await handle.append_audio(bytes([i]) * 1920)
        for i in range(20):
            event = await asyncio.wait_for(anext(stream), 5)
            assert isinstance(event, AudioDelta)
            assert event.audio == bytes([i]) * 1920
        await omni.resume_session(handle.session_id, expected_lease_generation=0)
        assert handle.lease_generation == 1
        await omni.detach_session(handle.session_id, expected_lease_generation=1)
        await handle.close()
        assert isinstance(await anext(stream), SessionClosed)
        await stream.aclose()

    await asyncio.gather(*(exercise(handle) for handle in handles))
    assert not omni.sessions
    await omni.aclose()
    assert not omni.engine.is_alive()
    with pytest.raises(EngineDeadError, match="shutting down"):
        await omni.open_session()
    assert omni.final_output_task is None


@pytest.mark.asyncio
async def test_server_models_health_and_chat_restriction(process_omni):
    from tests.entrypoints.openai_api.test_duplex_api_server import _minimal_args

    app = FastAPI()
    app.include_router(api_server.router)
    await api_server.omni_init_app_state(process_omni, app.state, _minimal_args(model="fake"))
    shutdown_unsupported_routes(app, process_omni.endpoint_restrictions)
    assert app.state.openai_serving_chat is None
    assert app.state.openai_serving_duplex is not None
    assert app.state.online_renderer is None
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.get("/health")).status_code == 200
        models = await client.get("/v1/models")
        assert models.status_code == 200
        assert models.json()["data"][0]["id"] == "fake"
        chat = await client.post("/v1/chat/completions", json={"model": "fake", "messages": []})
        assert chat.status_code == 400
        assert "sessions only" in chat.text
    plugin = lookup_duplex_plugin(process_omni)
    assert warmup_silence_unit(plugin)["sample_rate_hz"] == 24000
    assert plugin.capabilities(max_sessions=1).supports_chat_completions
    await process_omni.aclose()


@pytest.mark.asyncio
async def test_slow_frontend_session_does_not_kill_healthy_session(monkeypatch):
    monkeypatch.setattr("vllm_omni.entrypoints.duplex_omni._ProcessWorkerRuntime", fake_factory)
    omni = DuplexOmni("fake", duplex_engine_backend_as_process=True, init_timeout=30, small_buffers=True)
    try:
        slow = await omni.open_session()
        for _ in range(10):
            if slow.closed:
                break
            await slow.append_audio(b"audio")
            await asyncio.sleep(0.05)
        assert await asyncio.wait_for(slow.wait_closed(), 5) == "frontend_output_overflow"
        assert omni.engine.is_alive()
        healthy = await omni.open_session()
        await healthy.close()
    finally:
        await omni.aclose()


@pytest.mark.asyncio
async def test_worker_death_closes_handles(process_omni):
    handle = await process_omni.open_session()
    stream = handle.events()
    await anext(stream)
    await handle.append_text("crash")
    assert "engine_dead" in await asyncio.wait_for(handle.wait_closed(), 5)
    assert not process_omni.sessions
    await stream.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["--duplex-engine-backend-as-process", "--duplex-collect-stats"])
async def test_cli_duplex_flags_and_turn_rejection(monkeypatch, flag):
    from tests.entrypoints.test_serve import _parse_serve_args

    name = flag.removeprefix("--").replace("-", "_")
    default_args = _parse_serve_args(["serve", "fake", "--omni"])
    assert getattr(default_args, name) is False
    assert name not in default_args.get_explicit_kwargs_dict()
    args = _parse_serve_args(["serve", "fake", "--omni", flag])
    assert args.get_explicit_kwargs_dict()[name] is True
    monkeypatch.setattr(api_server, "_should_serve_duplex", lambda *_: False)
    with pytest.raises(ValueError, match="session_mode: duplex"):
        async with api_server.build_async_omni_from_stage_config(args):
            pytest.fail("A turn-based deployment must not create a process duplex client")


@pytest.mark.asyncio
async def test_serving_context_selects_process_and_closes_it(monkeypatch):
    from argparse import Namespace

    from vllm_omni.utils.tracking_parser import TrackingNamespace

    monkeypatch.setattr("vllm_omni.entrypoints.duplex_omni._ProcessWorkerRuntime", fake_factory)
    monkeypatch.setattr(api_server, "_should_serve_duplex", lambda *_: True)
    args = TrackingNamespace(
        Namespace(model="fake", disable_log_stats=True, duplex_engine_backend_as_process=True),
        frozenset({"model", "duplex_engine_backend_as_process"}),
    )
    async with api_server.build_async_omni_from_stage_config(args) as omni:
        assert omni.session_only
        assert omni.engine.is_alive()
        assert len(omni.stage_configs) == omni.num_stages == 4
        assert omni.stage_configs[1].engine_args["max_model_len"] == 2048
        await omni.open_session()
    assert not omni.engine.is_alive()
    assert not omni.sessions


@pytest.mark.asyncio
@pytest.mark.parametrize("event_id", [None, "rejected-update"])
async def test_rejected_update_does_not_block_audio_append(process_omni, event_id):
    """A child-side rejection must settle the handler's pending session update."""
    from tests.entrypoints.duplex.test_duplex_serving import FakeWebSocket
    from vllm_omni.entrypoints.duplex.serving import OmniDuplexSessionHandler

    handler = OmniDuplexSessionHandler(duplex_omni=process_omni)
    websocket = FakeWebSocket(query={"model": "fake"})
    task = asyncio.create_task(handler.handle_realtime_session(websocket))
    try:
        await websocket.wait_for("session.created", timeout_s=5)
        update = {"type": "session.update", "session": {"instructions": "reject"}}
        if event_id is not None:
            update["event_id"] = event_id
        websocket.feed(update)
        error = (await websocket.wait_for("error", timeout_s=5))["error"]
        assert error["code"] == "engine_backpressure"
        if event_id is None:
            assert error.get("event_id")  # Serving assigns an ID when the client omits it.
        else:
            assert error.get("event_id") == event_id
        websocket.feed({"type": "input_audio_buffer.append", "audio": "AAAA"})
        audio = await websocket.wait_for("response.output_audio.delta", timeout_s=5)
        assert audio["delta"] == "AAAA"
        assert not task.done()
    finally:
        websocket.disconnect()
        await asyncio.wait_for(task, 5)
        await process_omni.aclose()


def test_websocket_audio_uses_spawned_runtime(monkeypatch):
    from contextlib import asynccontextmanager

    from fastapi.testclient import TestClient

    from tests.entrypoints.openai_api.test_duplex_api_server import _minimal_args

    monkeypatch.setattr("vllm_omni.entrypoints.duplex_omni._ProcessWorkerRuntime", fake_factory)

    @asynccontextmanager
    async def lifespan(app):
        omni = DuplexOmni("fake", duplex_engine_backend_as_process=True, init_timeout=30)
        try:
            await api_server.omni_init_app_state(omni, app.state, _minimal_args(model="fake"))
            app.state.api_server_count = 1
            yield
        finally:
            await omni.aclose()

    app = FastAPI(lifespan=lifespan)
    app.include_router(api_server.router)
    with TestClient(app) as client, client.websocket_connect("/v1/realtime?duplex=1&model=fake") as websocket:
        assert websocket.receive_json()["type"] == "session.created"
        websocket.send_json({"type": "input_audio_buffer.append", "audio": "AAAA"})
        event = websocket.receive_json()
        assert event["type"] == "response.output_audio.delta"
        assert event["delta"] == "AAAA"


@pytest.mark.asyncio
async def test_shared_frontend_checks_worker_health_not_just_process_liveness(monkeypatch):
    monkeypatch.setattr("vllm_omni.entrypoints.duplex_omni._ProcessWorkerRuntime", fake_factory)
    omni = DuplexOmni("fake", duplex_engine_backend_as_process=True, init_timeout=30, health_error=True)
    try:
        assert omni.engine.is_alive()
        with pytest.raises(EngineDeadError, match="Stage-2"):
            await omni.check_health()
        assert omni.engine.is_alive()
    finally:
        await omni.aclose()

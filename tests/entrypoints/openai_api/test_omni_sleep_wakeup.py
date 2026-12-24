# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import dataclasses

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@dataclasses.dataclass
class FakeAck:
    stage_id: int
    result: str = "ok"


def _make_app(engine_client):
    from vllm_omni.entrypoints.openai.api_server import router

    app = FastAPI()
    app.state.api_server_count = 1
    app.include_router(router)
    app.state.engine_client = engine_client
    return app


@pytest.fixture
def sleep_capable_engine(mocker):
    engine = mocker.MagicMock()
    engine.sleep = mocker.AsyncMock(return_value=[FakeAck(stage_id=0), FakeAck(stage_id=1)])
    engine.wake_up = mocker.AsyncMock(return_value=[FakeAck(stage_id=0), FakeAck(stage_id=1)])
    engine.is_sleeping = mocker.AsyncMock(return_value=True)
    return engine


@pytest.fixture
def sleep_incapable_engine(mocker):
    return mocker.MagicMock(spec=[])  # no 'sleep' or 'wake_up' attributes


# ---------------------------------------------------------------------------
# /v1/omni/sleep
# ---------------------------------------------------------------------------


def test_sleep_success(sleep_capable_engine):
    app = _make_app(sleep_capable_engine)
    client = TestClient(app)

    response = client.post("/v1/omni/sleep", json={"stage_ids": [0, 1], "level": 2})

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "SUCCESS"
    assert [ack["stage_id"] for ack in data["acks"]] == [0, 1]
    sleep_capable_engine.sleep.assert_awaited_once_with(stage_ids=[0, 1], level=2)


def test_sleep_default_level(sleep_capable_engine):
    app = _make_app(sleep_capable_engine)
    client = TestClient(app)

    response = client.post("/v1/omni/sleep", json={"stage_ids": [0]})

    assert response.status_code == 200
    sleep_capable_engine.sleep.assert_awaited_once_with(stage_ids=[0], level=2)


def test_sleep_empty_stage_ids(sleep_capable_engine):
    """Empty stage_ids is rejected by min_length=1 validation."""
    app = _make_app(sleep_capable_engine)
    client = TestClient(app)

    response = client.post("/v1/omni/sleep", json={"stage_ids": [], "level": 2})

    assert response.status_code == 422
    sleep_capable_engine.sleep.assert_not_awaited()


@pytest.mark.asyncio
async def test_sleep_failure_keeps_stages_for_wakeup(monkeypatch):
    from httpx import ASGITransport, AsyncClient

    from tests.entrypoints.test_async_omni_pause_sleep_routing import _make_omni
    from vllm_omni.diffusion.data import OmniACK

    engine = _make_omni(stage_types=["diffusion"])

    async def fail_sleep(stage_ids, level):
        raise RuntimeError("handle_sleep_task failed: out of memory")

    async def ack_wake(stage_ids, tags):
        return [OmniACK(task_id="test", status="SUCCESS", stage_id=sid, rank=0) for sid in stage_ids]

    monkeypatch.setattr(engine, "_sleep_diffusion", fail_sleep)
    monkeypatch.setattr(engine, "_wake_diffusion", ack_wake)
    app = _make_app(engine)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/v1/omni/sleep", json={"stage_ids": [0], "level": 1})
        assert response.status_code == 500
        assert "handle_sleep_task failed: out of memory" in response.json()["detail"]
        # The stage may be partly asleep, so /v1/omni/wakeup must still reach it.
        wake = await client.post("/v1/omni/wakeup", json={"stage_ids": [0]})
        assert wake.status_code == 200
        assert wake.json()["status"] == "SUCCESS"
        assert not await engine.is_sleeping(stage_ids=[0])


@pytest.mark.asyncio
async def test_sleep_failure_marks_only_stages_the_engine_recorded(monkeypatch):
    from httpx import ASGITransport, AsyncClient

    from tests.entrypoints.test_async_omni_pause_sleep_routing import _make_omni
    from vllm_omni.diffusion.data import OmniACK

    engine = _make_omni(stage_types=["llm", "diffusion"])

    async def fail_sleep(stage_ids, level):
        raise RuntimeError("sleep failed: out of memory")

    async def ack_wake(stage_ids, tags):
        return [OmniACK(task_id="test", status="SUCCESS", stage_id=sid, rank=0) for sid in stage_ids]

    monkeypatch.setattr(engine, "_sleep_diffusion", fail_sleep)
    monkeypatch.setattr(engine, "_wake_diffusion", ack_wake)
    app = _make_app(engine)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/v1/omni/sleep", json={"stage_ids": [1], "level": 1})
        assert response.status_code == 500
        skipped = await client.post("/v1/omni/wakeup", json={"stage_ids": [0]})
        assert skipped.status_code == 200
        assert skipped.json()["status"] == "SKIPPED"
        woken = await client.post("/v1/omni/wakeup", json={"stage_ids": [1]})
        assert woken.status_code == 200
        assert woken.json()["status"] == "SUCCESS"
        assert not await engine.is_sleeping(stage_ids=[1])


@pytest.mark.asyncio
async def test_sleep_client_error_does_not_mark_stages():
    from httpx import ASGITransport, AsyncClient

    from tests.entrypoints.test_async_omni_pause_sleep_routing import _make_omni

    engine = _make_omni(stage_types=["diffusion"])
    app = _make_app(engine)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/v1/omni/sleep", json={"stage_ids": [9], "level": 1})
        assert response.status_code == 400
        assert "Invalid stage_ids [9]" in response.json()["detail"]
        valid_wake = await client.post("/v1/omni/wakeup", json={"stage_ids": [0]})
        assert valid_wake.status_code == 200
        assert valid_wake.json()["status"] == "SKIPPED"
        invalid_wake = await client.post("/v1/omni/wakeup", json={"stage_ids": [9]})
        assert invalid_wake.status_code == 400
        assert "Invalid stage_ids [9]" in invalid_wake.json()["detail"]


def test_sleep_engine_not_support(sleep_incapable_engine):
    app = _make_app(sleep_incapable_engine)
    client = TestClient(app)

    response = client.post("/v1/omni/sleep", json={"stage_ids": [0], "level": 1})

    assert response.status_code == 501
    assert "sleep" in response.json()["detail"]


# ---------------------------------------------------------------------------
# /v1/omni/wakeup
# ---------------------------------------------------------------------------


def test_wakeup_success(sleep_capable_engine):
    app = _make_app(sleep_capable_engine)
    client = TestClient(app)

    response = client.post("/v1/omni/wakeup", json={"stage_ids": [0, 1]})

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "SUCCESS"
    assert [ack["stage_id"] for ack in data["acks"]] == [0, 1]
    sleep_capable_engine.wake_up.assert_awaited_once_with(stage_ids=[0, 1])


def test_wakeup_skipped_when_not_sleeping(sleep_capable_engine):
    app = _make_app(sleep_capable_engine)
    sleep_capable_engine.is_sleeping.return_value = False
    client = TestClient(app)

    response = client.post("/v1/omni/wakeup", json={"stage_ids": [0, 1]})

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "SKIPPED"
    sleep_capable_engine.wake_up.assert_not_awaited()


def test_wakeup_partial_sleeping(sleep_capable_engine):
    sleep_capable_engine.is_sleeping.side_effect = lambda stage_ids: 0 in stage_ids
    app = _make_app(sleep_capable_engine)
    client = TestClient(app)

    response = client.post("/v1/omni/wakeup", json={"stage_ids": [0, 1]})

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "SUCCESS"
    sleep_capable_engine.is_sleeping.assert_awaited_once_with(stage_ids=[0, 1])
    sleep_capable_engine.wake_up.assert_awaited_once_with(stage_ids=[0, 1])


def test_wakeup_empty_stage_ids(sleep_capable_engine):
    """Empty stage_ids is rejected by min_length=1 validation."""
    app = _make_app(sleep_capable_engine)
    client = TestClient(app)

    response = client.post("/v1/omni/wakeup", json={"stage_ids": []})

    assert response.status_code == 422
    sleep_capable_engine.wake_up.assert_not_awaited()


def test_wakeup_failure_allows_retry(sleep_capable_engine, mocker):
    sleep_capable_engine.wake_up = mocker.AsyncMock(side_effect=RuntimeError("handle_wake_task failed: out of memory"))
    app = _make_app(sleep_capable_engine)
    client = TestClient(app)

    response = client.post("/v1/omni/wakeup", json={"stage_ids": [0]})

    assert response.status_code == 500
    assert "handle_wake_task failed: out of memory" in response.json()["detail"]
    sleep_capable_engine.wake_up.side_effect = None
    sleep_capable_engine.wake_up.return_value = [FakeAck(stage_id=0)]
    assert client.post("/v1/omni/wakeup", json={"stage_ids": [0]}).json()["status"] == "SUCCESS"


def test_wakeup_client_error_returns_400(sleep_capable_engine, mocker):
    sleep_capable_engine.wake_up = mocker.AsyncMock(side_effect=ValueError("unknown stage id 9"))
    app = _make_app(sleep_capable_engine)
    client = TestClient(app)

    response = client.post("/v1/omni/wakeup", json={"stage_ids": [9]})

    assert response.status_code == 400
    assert "unknown stage id 9" in response.json()["detail"]
    sleep_capable_engine.wake_up.assert_awaited_once_with(stage_ids=[9])


def test_wakeup_engine_not_support(sleep_incapable_engine):
    app = _make_app(sleep_incapable_engine)
    client = TestClient(app)

    response = client.post("/v1/omni/wakeup", json={"stage_ids": [0]})

    assert response.status_code == 501
    assert "wake_up" in response.json()["detail"]


def test_wakeup_route_propagates_not_implemented_error(sleep_capable_engine, mocker):
    """``/v1/omni/wakeup`` must not swallow ``NotImplementedError`` from the engine.

    Route exception-propagation only: the mock authors the exception on purpose.
    The real level-2 discarded-weight path and live HTTP 501 mapping are covered by
    ``test_wakeup_after_level2_sleep_fails``.
    """
    sleep_capable_engine.wake_up = mocker.AsyncMock(side_effect=NotImplementedError("engine wake_up refused"))
    app = _make_app(sleep_capable_engine)
    # Re-raise in-process; default TestClient would wrap this as a 500 response.
    client = TestClient(app, raise_server_exceptions=True)

    with pytest.raises(NotImplementedError, match="engine wake_up refused"):
        client.post("/v1/omni/wakeup", json={"stage_ids": [0]})


@pytest.mark.parametrize("operation", ["sleep", "wakeup"])
def test_manual_lifecycle_conflicts_with_auto_before_skipping(operation, sleep_capable_engine):
    app = _make_app(sleep_capable_engine)
    sleep_capable_engine._idle_timeout_s = 300
    response = TestClient(app).post(f"/v1/omni/{operation}", json={"stage_ids": [0], "level": 1})
    assert response.status_code == 409
    sleep_capable_engine.sleep.assert_not_awaited()
    sleep_capable_engine.wake_up.assert_not_awaited()


@pytest.mark.parametrize("operation", ["sleep", "wakeup"])
def test_incapable_engine_returns_501_even_with_idle_timeout(operation):
    from types import SimpleNamespace

    app = _make_app(SimpleNamespace(_idle_timeout_s=300))
    response = TestClient(app).post(f"/v1/omni/{operation}", json={"stage_ids": [0], "level": 1})
    assert response.status_code == 501


@pytest.mark.asyncio
async def test_wakeup_blocked_while_level2_sleep_pending(monkeypatch):
    from httpx import ASGITransport, AsyncClient

    from tests.entrypoints.test_async_omni_pause_sleep_routing import _make_omni
    from vllm_omni.diffusion.data import OmniACK

    engine = _make_omni(stage_types=["diffusion"])
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_sleep(stage_ids, level):
        started.set()
        await release.wait()
        return [OmniACK(task_id="test", status="SUCCESS", stage_id=0, rank=0)]

    monkeypatch.setattr(engine, "_sleep_diffusion", slow_sleep)
    app = _make_app(engine)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        sleep_task = asyncio.create_task(client.post("/v1/omni/sleep", json={"stage_ids": [0], "level": 2}))
        try:
            await asyncio.wait_for(started.wait(), timeout=5)
            wake_resp = await client.post("/v1/omni/wakeup", json={"stage_ids": [0]})
            assert wake_resp.status_code == 500
            assert "pending" in wake_resp.json()["detail"]
        finally:
            release.set()
            sleep_resp = await sleep_task
        assert sleep_resp.status_code == 200


@pytest.mark.asyncio
async def test_finishing_wakeup_does_not_hide_a_new_sleep(monkeypatch):
    from httpx import ASGITransport, AsyncClient

    from tests.entrypoints.test_async_omni_pause_sleep_routing import _make_omni
    from vllm_omni.diffusion.data import OmniACK

    engine = _make_omni(stage_types=["diffusion"])

    async def ack(stage_ids, value):
        return [OmniACK(task_id="test", status="SUCCESS", stage_id=0, rank=0)]

    monkeypatch.setattr(engine, "_sleep_diffusion", ack)
    monkeypatch.setattr(engine, "_wake_diffusion", ack)
    app = _make_app(engine)
    body = {"stage_ids": [0], "level": 1}
    wake_finished = asyncio.Event()
    release = asyncio.Event()
    wake_up = engine.wake_up

    async def delay_first_reply(stage_ids):
        result = await wake_up(stage_ids=stage_ids)
        wake_finished.set()
        await release.wait()
        return result

    monkeypatch.setattr(engine, "wake_up", delay_first_reply)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.post("/v1/omni/sleep", json=body)).status_code == 200
        first = asyncio.create_task(client.post("/v1/omni/wakeup", json=body))
        try:
            await asyncio.wait_for(wake_finished.wait(), timeout=5)
            assert (await client.post("/v1/omni/sleep", json=body)).status_code == 200
        finally:
            release.set()
            first_reply = await first
        assert first_reply.json()["status"] == "SUCCESS"
        assert await engine.is_sleeping(stage_ids=[0])
        assert (await client.post("/v1/omni/wakeup", json=body)).json()["status"] == "SUCCESS"
        assert not await engine.is_sleeping(stage_ids=[0])


def test_sleep_then_wakeup_roundtrip(sleep_capable_engine):
    app = _make_app(sleep_capable_engine)
    client = TestClient(app)

    sleep_resp = client.post("/v1/omni/sleep", json={"stage_ids": [0, 1], "level": 2})
    assert sleep_resp.status_code == 200

    wakeup_resp = client.post("/v1/omni/wakeup", json={"stage_ids": [0, 1]})
    assert wakeup_resp.status_code == 200
    sleep_capable_engine.wake_up.assert_awaited_once_with(stage_ids=[0, 1])


@pytest.fixture
def pure_diffusion_engine(mocker):
    engine = mocker.MagicMock()
    engine.config_path = None
    engine.stage_configs = [{"stage_type": "diffusion"}]
    engine.sleep = mocker.AsyncMock(return_value=[FakeAck(stage_id=0)])
    engine.wake_up = mocker.AsyncMock(return_value=[FakeAck(stage_id=0)])
    engine.is_sleeping = mocker.AsyncMock(return_value=True)
    engine.get_supported_tasks = mocker.AsyncMock(return_value=("generate",))
    # Remove attributes that would make _get_vllm_config return a config
    del engine.get_vllm_config
    del engine.vllm_config
    return engine


@pytest.fixture
def pure_diffusion_app(pure_diffusion_engine, mocker):
    """App whose state was initialised via omni_init_app_state (pure diffusion path)."""
    from argparse import Namespace

    from vllm_omni.entrypoints.openai.api_server import omni_init_app_state, router

    args = Namespace(
        served_model_name=None,
        model="fake-diffusion-model",
        enable_log_requests=False,
        disable_log_stats=True,
        max_log_len=0,
        enable_server_load_tracking=False,
        enable_force_include_usage=False,
    )

    app = FastAPI()
    app.state.api_server_count = 1
    app.include_router(router)

    mocker.patch(
        "vllm_omni.entrypoints.openai.api_server.OmniOpenAIServingChat"
    ).for_diffusion.return_value = mocker.MagicMock()
    mocker.patch(
        "vllm_omni.entrypoints.openai.api_server.OmniOpenAIServingVideo"
    ).for_diffusion.return_value = mocker.MagicMock()
    mocker.patch(
        "vllm_omni.entrypoints.openai.api_server.OmniOpenAIServingSpeech"
    ).for_diffusion.return_value = mocker.MagicMock()
    mocker.patch("vllm_omni.entrypoints.openai.models.serving._DiffusionServingModels")

    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(omni_init_app_state(pure_diffusion_engine, app.state, args))
    finally:
        loop.close()

    return app


def test_pure_diffusion_sleep_success(pure_diffusion_app, pure_diffusion_engine):
    client = TestClient(pure_diffusion_app)

    response = client.post("/v1/omni/sleep", json={"stage_ids": [0], "level": 2})

    assert response.status_code == 200
    assert response.json()["status"] == "SUCCESS"
    pure_diffusion_engine.sleep.assert_awaited_once_with(stage_ids=[0], level=2)


def test_pure_diffusion_wakeup_skipped(pure_diffusion_app, pure_diffusion_engine):
    pure_diffusion_engine.is_sleeping.return_value = False
    client = TestClient(pure_diffusion_app)

    response = client.post("/v1/omni/wakeup", json={"stage_ids": [0]})

    assert response.status_code == 200
    assert response.json()["status"] == "SKIPPED"
    pure_diffusion_engine.wake_up.assert_not_awaited()


def test_pure_diffusion_sleep_then_wakeup(pure_diffusion_app, pure_diffusion_engine):
    client = TestClient(pure_diffusion_app)

    sleep_resp = client.post("/v1/omni/sleep", json={"stage_ids": [0], "level": 2})
    assert sleep_resp.status_code == 200

    wakeup_resp = client.post("/v1/omni/wakeup", json={"stage_ids": [0]})
    assert wakeup_resp.status_code == 200
    pure_diffusion_engine.wake_up.assert_awaited_once_with(stage_ids=[0])

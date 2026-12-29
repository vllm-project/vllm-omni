# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""``DuplexOmniEngine``: the session message surface over the generic engine base."""

from __future__ import annotations

import asyncio
import queue
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from vllm_omni.config.stage_config import DuplexSessionRuntimeConfig
from vllm_omni.engine.duplex.commands import Heartbeat
from vllm_omni.engine.duplex.config import DuplexCapabilities, DuplexSessionConfig
from vllm_omni.engine.duplex.delivery import DuplexOutputBuffer
from vllm_omni.engine.duplex.messages import (
    CloseDuplexSessionMessage,
    DuplexControlResultMessage,
    DuplexSessionCommandMessage,
    DuplexSessionError,
    OpenDuplexSessionMessage,
    ResumeDuplexSessionMessage,
    TouchDuplexSessionMessage,
)
from vllm_omni.engine.duplex.plugin import DuplexModelPlugin, validate_duplex_replica_policy
from vllm_omni.engine.duplex.session.weight_sync_fence import DuplexWeightSyncFence
from vllm_omni.engine.duplex_omni_engine import DuplexOmniEngine, _free_cuda_memory

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _OrchestratorPlugin:
    """Record the startup calls made before the orchestrator takes ownership."""

    def __init__(self) -> None:
        self.warmed: list[object] = []

    def warm_startup(self, model_config: object) -> None:
        self.warmed.append(model_config)

    def configure_async_chunk(self, *, enabled: bool) -> None:
        del enabled


class _FakeRpcClient:
    def __init__(self, result: Any) -> None:
        self.result = result
        self.calls: list[tuple[tuple[str, str], Any, float | None]] = []
        #: Control RPCs must block rather than raise a raw queue.Full.
        self.block_on_submit_flags: list[bool] = []

    def execute(self, key, message, *, timeout=None, timeout_message=None, block_on_submit=False):
        self.calls.append((key, message, timeout))
        self.block_on_submit_flags.append(block_on_submit)
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result


class _FakeSyncQueue:
    def __init__(self, *, full: bool = False) -> None:
        self.items: list[Any] = []
        self.full = full

    def put(self, item: Any, block: bool = True, timeout: float | None = None) -> None:
        if self.full:
            raise queue.Full
        self.items.append(item)


def _engine(result: Any, *, alive: bool = True, full: bool = False) -> DuplexOmniEngine:
    engine = object.__new__(DuplexOmniEngine)
    engine._correlated_rpc_client = _FakeRpcClient(result)
    engine.request_queue = SimpleNamespace(sync_q=_FakeSyncQueue(full=full))
    engine.is_alive = lambda: alive
    engine.plugin = None
    return engine


def _ok(operation: str, **fields: Any) -> DuplexControlResultMessage:
    return DuplexControlResultMessage(control_id="c", operation=operation, session_id="sid", ok=True, **fields)


@pytest.mark.asyncio
async def test_open_session_runs_the_correlated_rpc_with_the_typed_config() -> None:
    result = _ok("open", capabilities=DuplexCapabilities(), public_session={"id": "sid"}, lease_generation=0)
    engine = _engine(result)
    config = DuplexSessionConfig(model="m")
    output_buffer = DuplexOutputBuffer(max_bytes=2 * 1024 * 1024, max_events=512)

    returned = await engine.open_session_async("sid", config, output_buffer=output_buffer, timeout=3.0)

    assert returned is result
    ((key, message, timeout),) = engine.rpc_client.calls
    assert key == ("duplex", message.control_id)
    assert isinstance(message, OpenDuplexSessionMessage)
    assert message.session_id == "sid" and message.session_config is config
    assert message.output_buffer is output_buffer
    assert timeout == 3.0
    # A momentarily full request queue is backpressure, not a failed open: the
    # control RPC blocks rather than raising an untyped queue.Full at the caller.
    assert engine.rpc_client.block_on_submit_flags == [True]


@pytest.mark.asyncio
async def test_open_uses_the_cold_start_budget_and_controls_keep_the_short_one() -> None:
    # #9072: the first open on a cold engine also initializes per-session runner
    # state, which can exceed the 10 s control budget. Only open gets the longer
    # budget; control ops on a live session keep the short one.
    from vllm_omni.engine.duplex_omni_engine import _DEFAULT_CONTROL_TIMEOUT_S, _DEFAULT_OPEN_TIMEOUT_S

    assert _DEFAULT_OPEN_TIMEOUT_S > _DEFAULT_CONTROL_TIMEOUT_S
    output_buffer = DuplexOutputBuffer(max_bytes=2 * 1024 * 1024, max_events=512)

    open_engine = _engine(
        _ok("open", capabilities=DuplexCapabilities(), public_session={"id": "sid"}, lease_generation=0)
    )
    await open_engine.open_session_async("sid", DuplexSessionConfig(), output_buffer=output_buffer)
    assert open_engine.rpc_client.calls[-1][2] == _DEFAULT_OPEN_TIMEOUT_S

    control_engine = _engine(_ok("close"))
    await control_engine.close_session_async("sid")
    assert control_engine.rpc_client.calls[-1][2] == _DEFAULT_CONTROL_TIMEOUT_S


@pytest.mark.asyncio
async def test_close_resume_and_touch_build_their_messages_without_incarnation() -> None:
    engine = _engine(_ok("close"))
    await engine.close_session_async("sid", reason="bye")
    await engine.resume_session_async("sid", expected_lease_generation=4)
    await engine.touch_session_async("sid", activity="detach")

    close, resume, touch = (call[1] for call in engine.rpc_client.calls)
    assert isinstance(close, CloseDuplexSessionMessage) and close.reason == "bye"
    assert isinstance(resume, ResumeDuplexSessionMessage) and resume.expected_lease_generation == 4
    assert isinstance(touch, TouchDuplexSessionMessage) and touch.activity == "detach"
    for message in (close, resume, touch):
        assert message.session_id == "sid"
        assert not hasattr(message, "incarnation")


@pytest.mark.asyncio
async def test_failed_control_result_maps_to_a_typed_session_error() -> None:
    engine = _engine(
        DuplexControlResultMessage(
            control_id="c",
            operation="open",
            session_id="sid",
            ok=False,
            error_code="resource_exhausted",
            error_message="duplex_session_capacity_exhausted: limit=1",
            error_retryable=True,
        )
    )
    with pytest.raises(DuplexSessionError) as excinfo:
        await engine.open_session_async(
            "sid", DuplexSessionConfig(), output_buffer=DuplexOutputBuffer(max_bytes=2 * 1024 * 1024, max_events=512)
        )
    assert excinfo.value.code == "resource_exhausted"
    assert excinfo.value.retryable is True
    assert excinfo.value.session_id == "sid"


@pytest.mark.asyncio
async def test_engine_error_and_timeout_map_to_session_errors() -> None:
    # The correlated RPC client raises RuntimeError for a closed router or a
    # terminal orchestrator error; both become a typed engine_error.
    engine = _engine(RuntimeError("orchestrator exploded"))
    with pytest.raises(DuplexSessionError, match="orchestrator exploded") as excinfo:
        await engine.close_session_async("sid")
    assert excinfo.value.code == "engine_error"

    engine = _engine(TimeoutError("duplex open timed out for session sid"))
    with pytest.raises(DuplexSessionError) as excinfo:
        await engine.open_session_async(
            "sid", DuplexSessionConfig(), output_buffer=DuplexOutputBuffer(max_bytes=2 * 1024 * 1024, max_events=512)
        )
    assert excinfo.value.code == "timeout" and excinfo.value.retryable is True


@pytest.mark.asyncio
async def test_submit_command_is_one_way_on_the_request_queue(monkeypatch) -> None:
    engine = _engine(None)
    command = Heartbeat(event_id="evt-1")
    executor = Mock(side_effect=AssertionError("uncontended enqueue must not use the executor"))
    monkeypatch.setattr(asyncio.get_running_loop(), "run_in_executor", executor)

    await engine.submit_command_async("sid", command)

    (message,) = engine.request_queue.sync_q.items
    assert isinstance(message, DuplexSessionCommandMessage)
    assert message.session_id == "sid" and message.command is command
    assert engine.rpc_client.calls == []
    executor.assert_not_called()


@pytest.mark.asyncio
async def test_full_command_queue_offloads_wait_and_preserves_sequential_order(monkeypatch) -> None:
    engine = _engine(None)
    sync_q: queue.Queue[object] = queue.Queue(maxsize=1)
    occupied = object()
    sync_q.put_nowait(occupied)
    engine.request_queue.sync_q = sync_q
    loop = asyncio.get_running_loop()
    waiting = asyncio.Event()
    original_submit = engine._submit_command
    attempts: list[tuple[DuplexSessionCommandMessage, bool]] = []

    def submit_after_full(message: DuplexSessionCommandMessage, *, block: bool = True) -> None:
        attempts.append((message, block))
        if block:
            loop.call_soon_threadsafe(waiting.set)
        original_submit(message, block=block)

    monkeypatch.setattr(engine, "_submit_command", submit_after_full)
    first, second = Heartbeat(event_id="first"), Heartbeat(event_id="second")

    async def publish():
        await engine.submit_command_async("sid", first)
        await engine.submit_command_async("sid", second)

    async def receive():
        while True:
            try:
                return sync_q.get_nowait()
            except queue.Empty:
                await asyncio.sleep(0.001)

    task = asyncio.create_task(publish())
    received = []
    try:
        await asyncio.wait_for(waiting.wait(), timeout=2)
        assert not task.done()
        assert len(attempts) == 2
        assert attempts[0][1] is False and attempts[1][1] is True
        assert attempts[0][0] is attempts[1][0]
        assert sync_q.get_nowait() is occupied
        for _ in range(2):
            message = await asyncio.wait_for(receive(), timeout=2)
            received.append(message.command)
        await asyncio.wait_for(task, timeout=2)
        assert received == [first, second]
    finally:
        # Release any blocked publisher if an assertion above fails.
        while not sync_q.empty():
            sync_q.get_nowait()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_submit_command_rejects_dead_engine_and_full_queue() -> None:
    with pytest.raises(DuplexSessionError) as excinfo:
        await _engine(None, alive=False).submit_command_async("sid", Heartbeat())
    assert excinfo.value.code == "engine_dead"

    with pytest.raises(DuplexSessionError) as excinfo:
        await _engine(None, full=True).submit_command_async("sid", Heartbeat())
    assert excinfo.value.code == "engine_backpressure" and excinfo.value.retryable is True


def test_duplex_capabilities_come_from_the_loaded_plugin() -> None:
    engine = object.__new__(DuplexOmniEngine)
    engine.plugin = None
    with pytest.raises(RuntimeError, match="not loaded"):
        engine.duplex_capabilities
    capabilities = DuplexCapabilities(supports_barge_in=False)
    engine.plugin = SimpleNamespace(deployment_capabilities=lambda *, max_sessions: capabilities)
    engine.duplex_session_config = SimpleNamespace(max_sessions=3)
    assert engine.duplex_capabilities is capabilities


@pytest.mark.parametrize(("count", "index"), [(1, 0), (4, 0), (4, 3)])
def test_orchestrator_receives_real_frontend_identity_and_exposes_warmup_budget(monkeypatch, count, index) -> None:
    engine = object.__new__(DuplexOmniEngine)
    engine.plugin = _OrchestratorPlugin()
    engine.async_chunk = False
    engine.duplex_session_config = DuplexSessionRuntimeConfig(max_sessions=64)
    engine.pipeline_config = SimpleNamespace(stages=[SimpleNamespace(stage_id=0, owns_tokenizer=True)])
    engine.stage_pools = []
    engine._client_config = {"client_count": count, "client_index": index, "stage_addresses": {}}
    received = {}
    orchestrator = SimpleNamespace(
        replica_placement=SimpleNamespace(live_group_count=2),
        session_manager=SimpleNamespace(admission_limit=16, weight_sync_fence=DuplexWeightSyncFence()),
    )

    def create(**kwargs):
        assert engine.plugin.warmed == [kwargs["model_config"]]
        received.update(kwargs)
        return orchestrator

    monkeypatch.setattr("vllm_omni.engine.duplex_orchestrator.DuplexOrchestrator", create)
    assert engine._create_orchestrator() is orchestrator
    assert received["frontend_count"] == count
    assert received["frontend_index"] == index
    assert received["duplex_session_config"].max_sessions == 64
    assert engine._client_config["client_count"] == count and engine._client_config["client_index"] == index
    assert engine.duplex_frontend_group_count == 2
    assert engine.duplex_frontend_max_sessions == 16


def test_cuda_memory_probe_uses_visible_device_and_falls_back_on_error(monkeypatch) -> None:
    from vllm_omni.platforms import current_omni_platform

    nvml = Mock(NVMLError=RuntimeError)
    nvml.nvmlDeviceGetMemoryInfo.return_value.free = 81 * 1024**3
    monkeypatch.setattr("vllm.utils.import_utils.import_pynvml", lambda: nvml)
    monkeypatch.setattr(current_omni_platform, "device_name", "cuda")
    monkeypatch.setattr(current_omni_platform, "device_control_env_var", "CUDA_VISIBLE_DEVICES")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,0")
    assert _free_cuda_memory() == 81 * 1024**3
    nvml.nvmlDeviceGetHandleByIndex.assert_called_once_with(3)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-abc")
    nvml.nvmlDeviceGetMemoryInfo.side_effect = RuntimeError("not available")
    assert _free_cuda_memory() == 0
    nvml.nvmlDeviceGetHandleByUUID.assert_called_once_with("GPU-abc")
    assert nvml.nvmlShutdown.call_count == 2
    monkeypatch.setattr(current_omni_platform, "device_name", "npu")
    assert _free_cuda_memory() == 0
    assert nvml.nvmlInit.call_count == 2


def test_validate_deployment_requires_a_plugin_and_duplex_session_mode() -> None:
    engine = object.__new__(DuplexOmniEngine)
    engine.model = "plain-model"
    engine.pipeline_config = SimpleNamespace(duplex_plugin=None)
    engine.deploy_config = SimpleNamespace(session_mode="duplex")
    with pytest.raises(ValueError, match="not a duplex model"):
        engine._validate_deployment()

    engine.pipeline_config = SimpleNamespace(duplex_plugin="pkg.mod.Plugin")
    engine.deploy_config = SimpleNamespace(session_mode="turn")
    with pytest.raises(ValueError, match="session_mode: duplex"):
        engine._validate_deployment()

    engine.deploy_config = None
    with pytest.raises(ValueError, match="none resolved"):
        engine._validate_deployment()


def test_duplex_runtime_uses_tokenizer_owner_model_config(monkeypatch):
    from vllm_omni.model_executor.models.joyai_vl_interaction.pipeline import JOYAI_VL_INTERACTION_ASR_PIPELINE

    engine = object.__new__(DuplexOmniEngine)
    engine.plugin = _OrchestratorPlugin()
    engine.async_chunk = False
    engine.pipeline_config = JOYAI_VL_INTERACTION_ASR_PIPELINE
    engine.duplex_session_config = object()
    engine._client_config = None
    configs = [object(), object(), object(), object()]
    engine.stage_pools = [SimpleNamespace(stage_vllm_config=SimpleNamespace(model_config=config)) for config in configs]
    received = {}
    orchestrator = SimpleNamespace(
        replica_placement=None,
        session_manager=SimpleNamespace(admission_limit=1, weight_sync_fence=DuplexWeightSyncFence()),
    )

    def create(**kwargs):
        assert engine.plugin.warmed == [configs[1]]
        received.update(kwargs)
        return orchestrator

    monkeypatch.setattr("vllm_omni.engine.duplex_orchestrator.DuplexOrchestrator", create)
    assert engine._create_orchestrator() is orchestrator
    assert received["model_config"] is configs[1]
    assert received["frontend_count"] == 1
    assert received["frontend_index"] == 0


@pytest.mark.parametrize(
    ("replica_policy", "replica_cap", "single_stage_mode", "supports_sharing", "error"),
    [
        # Plugin sharing capability is checked in local and distributed mode;
        # placement validates topology once the stage pools exist.
        ("least_sessions", 1, True, False, None),
        ("least_sessions", 2, True, True, None),
        ("least_sessions", 2, True, False, "set max_sessions_per_replica to 1"),
        ("least_sessions", 2, False, False, "set max_sessions_per_replica to 1"),
        ("least_sessions", 1, False, False, None),
        ("least_sessions", 2, False, True, None),
        ("legacy", None, True, False, None),
        ("legacy", 2, False, False, None),
    ],
)
def test_validate_deployment_checks_replica_policy_before_starting_workers(
    monkeypatch,
    mocker,
    replica_policy: str,
    replica_cap: int | None,
    single_stage_mode: bool,
    supports_sharing: bool,
    error: str | None,
) -> None:
    engine = object.__new__(DuplexOmniEngine)
    engine.model = "fake-duplex-model"
    engine.pipeline_config = SimpleNamespace(duplex_plugin="fake.Plugin")
    runtime_config = DuplexSessionRuntimeConfig(
        max_sessions=11,
        replica_policy=replica_policy,
        max_sessions_per_replica=replica_cap,
    )
    engine.deploy_config = SimpleNamespace(session_mode="duplex", duplex_session=runtime_config)
    engine.single_stage_mode = single_stage_mode
    engine._audio_encoder = object()
    capability_calls: list[int] = []
    configure_pipeline_calls: list[object] = []

    def configure_pipeline(pipeline_config) -> None:
        configure_pipeline_calls.append(pipeline_config)

    def capabilities(*, max_sessions: int) -> DuplexCapabilities:
        capability_calls.append(max_sessions)
        return DuplexCapabilities(supports_multi_session_same_replica=supports_sharing)

    plugin = mocker.Mock(spec=DuplexModelPlugin, capabilities=capabilities, configure_pipeline=configure_pipeline)

    def load_plugin(path: str, audio_encoder):
        assert path == "fake.Plugin"
        assert audio_encoder is engine._audio_encoder
        return plugin

    monkeypatch.setattr("vllm_omni.engine.duplex_omni_engine.load_duplex_plugin", load_plugin)
    validation_calls: list[bool] = []

    def validate_policy(candidate_plugin, candidate_config) -> None:
        assert candidate_plugin is plugin
        assert candidate_config is runtime_config
        assert len(configure_pipeline_calls) == 1
        assert configure_pipeline_calls[0] is engine.pipeline_config
        plugin.configure_server.assert_called_once_with(runtime_config)
        validation_calls.append(engine.single_stage_mode)
        validate_duplex_replica_policy(candidate_plugin, candidate_config)

    monkeypatch.setattr("vllm_omni.engine.duplex_omni_engine.validate_duplex_replica_policy", validate_policy)

    if error is not None:
        with pytest.raises(ValueError, match=error):
            engine._validate_deployment()
    else:
        engine._validate_deployment()
        assert engine.plugin is plugin
        assert engine.duplex_session_config is runtime_config

    # Validation uses per-replica capacity whenever least_sessions may share a
    # replica, including single-stage mode; only legacy or cap<=1 skips it.
    expected_calls = (
        [replica_cap] if replica_policy == "least_sessions" and replica_cap is not None and replica_cap > 1 else []
    )
    assert capability_calls == expected_calls
    assert validation_calls == [single_stage_mode]
    assert len(configure_pipeline_calls) == 1
    assert configure_pipeline_calls[0] is engine.pipeline_config


@pytest.mark.asyncio
async def test_async_wrappers_run_the_blocking_calls_off_the_event_loop() -> None:
    loop = asyncio.get_running_loop()
    engine = _engine(_ok("touch"))
    seen: list[bool] = []
    original = engine.rpc_client.execute

    def execute(*args, **kwargs):
        # Called from the default executor thread, never on the event loop thread.
        try:
            seen.append(asyncio.get_running_loop() is loop)
        except RuntimeError:
            seen.append(False)
        return original(*args, **kwargs)

    engine.rpc_client.execute = execute
    await engine.touch_session_async("sid", activity="heartbeat")
    assert seen == [False]


@pytest.mark.asyncio
async def test_uninitialized_async_control_is_a_typed_engine_error() -> None:
    engine = _engine(None)
    engine._correlated_rpc_client = None
    with pytest.raises(DuplexSessionError, match="not initialized") as excinfo:
        await engine.resume_session_async("sid", expected_lease_generation=1)
    assert excinfo.value.code == "engine_error"
    assert excinfo.value.session_id == "sid"


@pytest.mark.asyncio
async def test_closed_janus_request_queue_raises_typed_async_engine_error() -> None:
    import janus

    from vllm_omni.engine.rpc_result_router import CorrelatedRpcClient

    engine = _engine(None)
    requests = janus.Queue()
    client = CorrelatedRpcClient(requests.sync_q, queue.Queue())
    engine._correlated_rpc_client = client
    requests.close()
    try:
        with pytest.raises(DuplexSessionError) as excinfo:
            await engine.close_session_async("sid", timeout=1)
        assert excinfo.value.code == "engine_error"
        assert excinfo.value.session_id == "sid"
    finally:
        client.close()
        await requests.wait_closed()


def test_orchestrator_event_loop_scopes_uvloop_to_duplex_engine(monkeypatch) -> None:
    import builtins
    import sys
    from types import SimpleNamespace

    from vllm_omni.engine.async_omni_engine import AsyncOmniEngine

    base_loop = object()
    uv_loop = object()
    monkeypatch.setattr(asyncio, "new_event_loop", lambda: base_loop)
    monkeypatch.setitem(sys.modules, "uvloop", SimpleNamespace(new_event_loop=lambda: uv_loop))

    # Non-duplex AsyncOmniEngine keeps the unchanged asyncio default even when uvloop is installed.
    async_engine = AsyncOmniEngine.__new__(AsyncOmniEngine)
    assert async_engine._create_orchestrator_event_loop() is base_loop

    # DuplexOmniEngine opts into uvloop when available...
    duplex_engine = DuplexOmniEngine.__new__(DuplexOmniEngine)
    assert duplex_engine._create_orchestrator_event_loop() is uv_loop

    # ...and falls back to asyncio when uvloop is unavailable.
    monkeypatch.delitem(sys.modules, "uvloop", raising=False)
    real_import = builtins.__import__

    def _no_uvloop(name, *args, **kwargs):
        if name == "uvloop":
            raise ImportError("uvloop not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_uvloop)
    assert duplex_engine._create_orchestrator_event_loop() is base_loop

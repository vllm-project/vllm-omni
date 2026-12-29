# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""``DuplexSessionManager``: admission, control RPC, command backpressure, reaper and request cleanup."""

from __future__ import annotations

import asyncio
import base64
import logging
from dataclasses import FrozenInstanceError, dataclass, field
from typing import Any

import pytest
from vllm.sampling_params import SamplingParams

from vllm_omni.config.stage_config import DuplexSessionRuntimeConfig
from vllm_omni.engine.duplex import messages as duplex_messages_module
from vllm_omni.engine.duplex.commands import AppendAudio, CloseSession, Commit, DuplexCommand, Heartbeat, UpdateSession
from vllm_omni.engine.duplex.config import DuplexCapabilities, DuplexSessionConfig, DuplexSessionState
from vllm_omni.engine.duplex.contracts import (
    DuplexAppendPlan,
    DuplexFence,
    DuplexStagePort,
    DuplexStageRequestContext,
    DuplexStageSubmission,
    DuplexStageSubmissionResult,
    duplex_resource_request_belongs_to_session,
    parse_duplex_resource_request_id,
)
from vllm_omni.engine.duplex.delivery import DuplexOutputBuffer
from vllm_omni.engine.duplex.events import (
    AudioDelta,
    DuplexEvent,
    ErrorEvent,
    ResponseDone,
    SessionClosed,
    SessionCreated,
    SessionExpired,
    SessionHeartbeatAck,
    SessionResumed,
    SessionUpdated,
    TranscriptDelta,
)
from vllm_omni.engine.duplex.messages import (
    CloseDuplexSessionMessage,
    CollectActionRecordsMessage,
    DuplexControlResultMessage,
    DuplexSessionCommandMessage,
    DuplexSessionEventMessage,
    OpenDuplexSessionMessage,
    ResumeDuplexSessionMessage,
    TouchDuplexSessionMessage,
)
from vllm_omni.engine.duplex.plugin import (
    DuplexDataPlane,
    DuplexModelPlugin,
    DuplexModelSessionState,
    DuplexRuntimeConfigError,
    PcmAppendBuffer,
    PcmAppendReservation,
)
from vllm_omni.engine.duplex.replica_placement import DuplexReplicaPlacement
from vllm_omni.engine.duplex.session import manager as session_manager_module
from vllm_omni.engine.duplex.session.context import DuplexSessionTasks
from vllm_omni.engine.duplex.session.engine_session import DuplexEngineSession
from vllm_omni.engine.duplex.session.lease import DuplexLeaseActivity
from vllm_omni.engine.duplex.session.manager import DuplexSessionManager
from vllm_omni.engine.duplex.session.runner import _Internal
from vllm_omni.engine.messages import EngineQueueMessage

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def short_admission_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("vllm_omni.engine.duplex.session.manager._CLOSING_ADMISSION_WAIT_S", 0.01)


# --------------------------------------------------------------------------- #
# Fakes                                                                       #
# --------------------------------------------------------------------------- #


class FakeClock:
    def __init__(self, value: float = 0.0) -> None:
        self.value = value

    def __call__(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds


class FakePcmAppendBuffer(PcmAppendBuffer):
    @property
    def pending_byte_count(self) -> int:
        return 0

    def clear(self) -> None:
        pass

    def clear_force_listen(self) -> None:
        pass

    def has_pending(self) -> bool:
        return False

    def has_reserved(self) -> bool:
        return False

    def prepare_append(self, payload, *, operation_id, chunk_period_ms, allow_emit) -> PcmAppendReservation | None:
        del payload, operation_id, chunk_period_ms, allow_emit
        return None

    def prepare_commit(self, *, operation_id, chunk_period_ms) -> PcmAppendReservation:
        del operation_id, chunk_period_ms
        raise NotImplementedError("fake buffer never commits")

    def flush(self, *, chunk_period_ms) -> dict[str, object] | None:
        del chunk_period_ms
        return None


class FakeModelSessionState(DuplexModelSessionState):
    def __init__(self) -> None:
        self.audio_buffer = FakePcmAppendBuffer()
        self.input_since_commit = False
        self.speech_since_commit = False
        self.context_locked = False
        self.committed_audio_payload = None
        self.committed_audio_operation_id = None
        self.committed_audio_reserved_bytes = 0
        self.committed_audio_consume_started = False
        self.deferred_response_create = False
        self.deferred_precreate_response = False
        self.continuation_owner_id = None
        self.continuation_units = 0
        self.pending_silence_task = None
        self.pending_silence_owner_id = None
        self.last_native_submit_monotonic = None
        self.silence_deadline_monotonic = None

    def retain_committed_audio(self, payload, *, operation_id, reserved_bytes=0) -> None:
        self.committed_audio_payload = payload
        self.committed_audio_operation_id = operation_id
        self.committed_audio_reserved_bytes = reserved_bytes
        self.committed_audio_consume_started = False

    def clear_committed_audio(self) -> int:
        reserved = self.committed_audio_reserved_bytes
        self.committed_audio_payload = None
        self.committed_audio_operation_id = None
        self.committed_audio_reserved_bytes = 0
        self.committed_audio_consume_started = False
        return reserved

    def clear_continuation(self) -> None:
        self.continuation_owner_id = None
        self.continuation_units = 0
        self.last_native_submit_monotonic = None
        self.silence_deadline_monotonic = None


class FakeDataPlane(DuplexDataPlane):
    def __init__(self) -> None:
        self.closed_sessions: list[str] = []

    def begin_request(self, request_id: str) -> None:
        pass

    def is_terminal(self, request_id: str | None) -> bool:
        return False

    def mark_terminal(self, request_id: str) -> None:
        pass

    def close_stream(self, request_id: str) -> None:
        pass

    def close_session(self, session_id: str, *, active_request_id: str | None = None) -> None:
        self.closed_sessions.append(session_id)

    def project(self, result, *, context=None):
        del result, context
        return []


class FakePlugin(DuplexModelPlugin):
    plugin_id = "fake-duplex"

    def __init__(self, encode_audio=None) -> None:
        super().__init__(encode_audio or (lambda *args: None))
        self.data_plane = FakeDataPlane()
        self.runtime_config: dict[str, object] = {"runtime": "test"}
        self.runtime_config_error: Exception | None = None
        #: Session ids whose ``prepare_runtime_config`` waits for ``runtime_config_gate``.
        self.blocked_session_ids: set[str] = set()
        self.runtime_config_gate = asyncio.Event()
        self.runtime_config_started = asyncio.Event()

    def configure_sampling_params(self, *, runtime_config, defaults):
        del runtime_config
        return tuple(f"configured-{stage_id}" for stage_id, _ in enumerate(defaults))

    def plan_append(self, **kwargs) -> DuplexAppendPlan:
        del kwargs
        return DuplexAppendPlan(prompt={"prompt_token_ids": [1, 2, 3]})

    def decide_output(self, **kwargs):
        del kwargs
        return None

    def create_session_state(self) -> DuplexModelSessionState:
        return FakeModelSessionState()

    def capabilities(self, *, max_sessions: int) -> DuplexCapabilities:
        del max_sessions
        # Resident Stage0 ids (MiniCPM-shaped); AURA opts out via supports_core_resumable_request=False.
        return DuplexCapabilities(
            supports_input_append=True,
            supports_core_resumable_request=True,
        )

    def validate_client_extra_body(self, extra_body: object) -> None:
        pass

    async def prepare_runtime_config(self, config: DuplexSessionConfig, *, model_config: Any) -> dict[str, object]:
        del model_config
        if self.runtime_config_error is not None:
            raise self.runtime_config_error
        if config.instructions in self.blocked_session_ids:
            self.runtime_config_started.set()
            await self.runtime_config_gate.wait()
        return dict(self.runtime_config)

    def runtime_config_for_update(self, config, current):
        del config
        return dict(current)

    def data_plane_context(self, **kwargs) -> object:
        return dict(kwargs)


class FakeStagePort(DuplexStagePort):
    def __init__(self, stage_count: int = 2) -> None:
        self._stage_count = stage_count
        self.ensure_calls: list[DuplexStageRequestContext] = []
        self.submit_calls: list[DuplexStageSubmission] = []
        #: Every cleanup attempt, including the ones that were made to fail.
        self.cleanup_calls: list[tuple[list[str], bool]] = []
        self.abort_calls: list[list[str]] = []
        self.cleanup_failures_remaining = 0
        self.cleanup_gate: asyncio.Event | None = None
        self.cleanup_started = asyncio.Event()

    @property
    def stage_count(self) -> int:
        return self._stage_count

    def sampling_defaults(self) -> tuple[object, ...]:
        return tuple(f"default-{stage_id}" for stage_id in range(self._stage_count))

    def ensure_request(self, context: DuplexStageRequestContext) -> None:
        self.ensure_calls.append(context)

    async def submit(self, submission: DuplexStageSubmission) -> DuplexStageSubmissionResult:
        self.submit_calls.append(submission)
        return DuplexStageSubmissionResult(
            request_id=submission.context.request_id,
            stage_id=submission.context.stage_id,
            replica_id=3,
        )

    async def cleanup(self, request_ids: list[str], *, abort: bool = False) -> None:
        self.cleanup_calls.append((list(request_ids), abort))
        self.cleanup_started.set()
        if self.cleanup_gate is not None:
            await self.cleanup_gate.wait()
        if self.cleanup_failures_remaining:
            self.cleanup_failures_remaining -= 1
            raise RuntimeError("transient cleanup failure")

    async def abort_requests(self, request_ids: list[str]) -> None:
        self.abort_calls.append(list(request_ids))


class PlacementStagePort(FakeStagePort):
    def __init__(self, *, replicas: int = 1, capacity: int = 1) -> None:
        super().__init__()
        self.capacity = capacity
        self.placement = DuplexReplicaPlacement(
            stage_replica_counts=[replicas] * self.stage_count,
            max_sessions_per_replica=capacity,
        )
        self.reserve_calls: list[str] = []
        self.release_calls: list[str] = []
        self.rejections: list[str] = []

    def check_session_availability(self, session_id: str) -> None:
        self.placement.check_session_availability(session_id)

    def reserve_session(self, session_id: str) -> None:
        self.reserve_calls.append(session_id)
        self.placement.reserve(session_id)

    def release_session(self, session_id: str) -> None:
        self.release_calls.append(session_id)
        self.placement.release(session_id)

    def reject_session(self, reason: str) -> None:
        self.rejections.append(reason)

    def ensure_request(self, context: DuplexStageRequestContext) -> None:
        self.placement.route(context.session_id, context.stage_id)
        super().ensure_request(context)


# --------------------------------------------------------------------------- #
# Harness                                                                     #
# --------------------------------------------------------------------------- #


def _runtime_config(**overrides: Any) -> DuplexSessionRuntimeConfig:
    values: dict[str, Any] = {
        "idle_ttl_s": 300.0,
        "disconnect_grace_s": 30.0,
        "max_sessions": 4,
        "max_pending_input_bytes_per_session": 1024,
        "max_pending_turns_per_session": 2,
    }
    values.update(overrides)
    return DuplexSessionRuntimeConfig(**values)


def stage0_request_id(session_id: str, *, epoch: int = 0) -> str:
    encoded = base64.urlsafe_b64encode(session_id.encode("utf-8")).decode("ascii").rstrip("=")
    return f"duplex-s.{encoded}.e.{epoch}.r.stage0"


@dataclass
class Harness:
    manager: DuplexSessionManager
    plugin: FakePlugin
    stage_port: FakeStagePort
    clock: FakeClock
    output_sink: asyncio.Queue = field(default_factory=asyncio.Queue)
    result_sink: asyncio.Queue = field(default_factory=asyncio.Queue)
    _control_seq: int = 0
    outputs: dict[str, DuplexOutputBuffer] = field(default_factory=dict)

    @classmethod
    def create(
        cls,
        *,
        plugin: FakePlugin | None = None,
        stage_port: FakeStagePort | None = None,
        clock: FakeClock | None = None,
        admission_limit: int | None = None,
        **runtime_overrides: Any,
    ) -> Harness:
        plugin = plugin or FakePlugin()
        stage_port = stage_port or FakeStagePort()
        if isinstance(stage_port, PlacementStagePort):
            runtime_overrides.setdefault("replica_policy", "least_sessions")
            runtime_overrides.setdefault("max_sessions_per_replica", stage_port.capacity)
        clock = clock or FakeClock()
        output_sink: asyncio.Queue = asyncio.Queue()
        result_sink: asyncio.Queue = asyncio.Queue()
        manager = DuplexSessionManager(
            plugin=plugin,
            stage_port=stage_port,
            output_sink=output_sink,
            result_sink=result_sink,
            runtime_config=_runtime_config(**runtime_overrides),
            model_config=None,
            admission_limit=admission_limit,
            clock=clock,
        )
        return cls(manager, plugin, stage_port, clock, output_sink, result_sink)

    async def __aenter__(self) -> Harness:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.manager.shutdown()

    async def open(self, session_id: str, config: DuplexSessionConfig | None = None) -> DuplexControlResultMessage:
        limits = self.manager.runtime_config
        output_buffer = self.outputs.setdefault(
            session_id,
            DuplexOutputBuffer(
                max_bytes=limits.max_pending_output_bytes_per_session,
                max_events=limits.max_pending_output_events_per_session,
            ),
        )
        await self.manager.handle(
            OpenDuplexSessionMessage(
                control_id=f"open-{session_id}",
                session_id=session_id,
                session_config=config or DuplexSessionConfig(model="fake-model"),
                output_buffer=output_buffer,
            )
        )
        return await self.result()

    async def close(self, session_id: str, *, reason: str = "client_close") -> DuplexControlResultMessage:
        await self.manager.handle(
            CloseDuplexSessionMessage(control_id=f"close-{session_id}", session_id=session_id, reason=reason)
        )
        return await self.result()

    async def resume(
        self, session_id: str, *, expected_lease_generation: int, control_id: str | None = None
    ) -> DuplexControlResultMessage:
        # Distinct by default: the engine answers a repeated control id as a
        # replay of the same resume, which only the replay test wants.
        self._control_seq += 1
        await self.manager.handle(
            ResumeDuplexSessionMessage(
                control_id=control_id or f"resume-{session_id}-{expected_lease_generation}-{self._control_seq}",
                session_id=session_id,
                expected_lease_generation=expected_lease_generation,
            )
        )
        return await self.result()

    async def touch(
        self, session_id: str, activity: str, *, expected_lease_generation: int | None = None
    ) -> DuplexControlResultMessage:
        await self.manager.handle(
            TouchDuplexSessionMessage(
                control_id=f"touch-{session_id}-{activity}-{expected_lease_generation}",
                session_id=session_id,
                activity=activity,
                expected_lease_generation=expected_lease_generation,
            )
        )
        return await self.result()

    def command(self, session_id: str, command: DuplexCommand) -> None:
        self.manager.dispatch(DuplexSessionCommandMessage(session_id=session_id, command=command))

    async def result(self) -> DuplexControlResultMessage:
        result = await asyncio.wait_for(self.result_sink.get(), timeout=2.0)
        assert isinstance(result, DuplexControlResultMessage)
        return result

    async def events(self, session_id: str | None = None) -> list[DuplexEvent]:
        events: list[DuplexEvent] = []
        for identity, output in self.outputs.items():
            while output.pending_events:
                event = await output.get()
                assert event is not None and event.session_id == identity
                if output.is_valid(event) and (session_id is None or identity == session_id):
                    events.append(event)
        while not self.output_sink.empty():
            message = self.output_sink.get_nowait()
            assert isinstance(message, DuplexSessionEventMessage)
            assert message.event.session_id == message.session_id
            if session_id is None or message.session_id == session_id:
                events.append(message.event)
        return events

    def session(self, session_id: str) -> DuplexEngineSession:
        session = self.manager.get(session_id)
        assert session is not None
        return session

    async def begin_output_response(self, session_id: str) -> str:
        """Initialize real response, text and audio projection before filling output."""
        runner = self.manager.runners[session_id]
        response_id = runner.session.begin_response()
        runner.session.append_assistant_text("abcdefghij")
        payloads: list[dict[str, object]] = [
            {"type": "response.created", "modalities": ["audio", "text"]},
            {"type": "response.text.delta", "delta": "abcdefghij"},
            {"type": "response.output_audio.delta", "audio": "AAAAAA==", "format": "pcm16"},
        ]
        for payload in payloads:
            runner.emit({**payload, "response_id": response_id, "epoch": runner.session.epoch})
            await self.events(session_id)
        assert not runner.run.closing
        return response_id

    def capture_submissions(self, session_id: str) -> list[DuplexCommand]:
        """Replace the runner mailbox with a list so admitted commands can be inspected."""
        runner = self.manager.runners[session_id]
        submitted: list[DuplexCommand] = []
        runner.submit = submitted.append  # type: ignore[method-assign]
        return submitted


async def _settle() -> None:
    for _ in range(10):
        await asyncio.sleep(0)


# --------------------------------------------------------------------------- #
# Open                                                                        #
# --------------------------------------------------------------------------- #


async def test_open_answers_with_capabilities_and_emits_session_created() -> None:
    async with Harness.create() as harness:
        config = DuplexSessionConfig(model="fake-model", voice="test")
        result = await harness.open("sid-open", config)

        assert result.ok is True
        assert result.operation == "open"
        assert result.control_id == "open-sid-open"
        assert result.session_id == "sid-open"
        assert result.lease_generation == 0
        assert result.capabilities == DuplexCapabilities(
            supports_input_append=True,
            supports_core_resumable_request=True,
        )
        assert result.public_session is not None
        assert result.public_session["id"] == "sid-open"
        assert result.public_session["voice"] == "test"
        assert result.error_code is None

        events = await harness.events("sid-open")
        assert isinstance(events[0], SessionCreated)
        assert events[0].epoch == 0
        assert events[0].session["id"] == "sid-open"
        wire = events[0].to_realtime()
        assert wire["type"] == "session.created"
        assert "incarnation" not in wire and "incarnation" not in wire["session"]

        session = harness.session("sid-open")
        assert session.state == DuplexSessionState.OPEN
        assert session.runtime_config == {"runtime": "test"}
        assert isinstance(session.model_state, FakeModelSessionState)
        assert harness.manager.active_count() == 1
        assert harness.manager.sessions() == {"sid-open": session}


async def test_reference_audio_stays_private_through_update_and_resume() -> None:
    sid = "private-ref"
    uri = "data:audio/wav;base64," + "A" * 2048
    metadata = {"ref_audio": "name", "tts_ref_audio": "tag"}
    config = DuplexSessionConfig.from_realtime({"ref_audio": uri, "tts_ref_audio": uri, "metadata": metadata})
    async with Harness.create() as harness:
        opened = await harness.open(sid, config)
        assert opened.ok and opened.public_session is not None
        events = await harness.events(sid)
        assert [event.type for event in events] == ["session.created", "session.updated"]
        sessions = [opened.public_session, *(event.to_realtime()["session"] for event in events)]
        for key in ("ref_audio", "tts_ref_audio"):
            for patch in ({key: uri}, {"extra_body": {key: uri}}):
                harness.command(sid, UpdateSession(patch=patch))
                error = await asyncio.wait_for(harness.outputs[sid].get(), 2)
                assert isinstance(error, ErrorEvent) and error.code == "ref_audio_update_unsupported"
        harness.command(sid, UpdateSession(patch={"instructions": "updated"}))
        updated = await asyncio.wait_for(harness.outputs[sid].get(), 2)
        assert isinstance(updated, SessionUpdated)
        sessions.append(updated.to_realtime()["session"])
        assert (await harness.touch(sid, DuplexLeaseActivity.DETACH.value)).ok
        result = await harness.resume(sid, expected_lease_generation=0)
        assert result.ok and result.public_session is not None
        sessions.append(SessionResumed(session_id=sid, session=result.public_session).to_realtime()["session"])
        for payload in sessions:
            assert payload["metadata"] == metadata
            assert not {"ref_audio", "tts_ref_audio"} & payload.keys()
        assert harness.session(sid).config.ref_audio == uri


async def test_open_reserves_the_fenced_stage0_request_with_a_frozen_context() -> None:
    async with Harness.create() as harness:
        await harness.open("sid-context", DuplexSessionConfig(model="fake-model", voice="test"))

        request_id = stage0_request_id("sid-context")
        context = harness.stage_port.ensure_calls[-1]
        assert isinstance(context, DuplexStageRequestContext)
        assert context.request_id == request_id
        assert context.session_id == "sid-context"
        assert context.fence == DuplexFence("sid-context")
        assert context.stage_id == 0
        assert context.final_stage_id == 1
        assert context.config_generation == 0
        assert context.sampling_params == ("configured-0", "configured-1")
        assert context.stage_sampling_params == "configured-0"
        assert context.session_config["voice"] == "test"
        assert context.runtime_config == {"runtime": "test"}
        with pytest.raises(FrozenInstanceError):
            context.stage_id = 1  # type: ignore[misc]

        session = harness.session("sid-context")
        assert session.resource_request_ids() == [request_id]
        assert session.stage_request_submitted(0, request_id) is False
        assert harness.manager.runner_for_request_id(request_id) is harness.manager.runners["sid-context"]
        assert harness.stage_port.submit_calls == []


def test_stage_request_id_is_derived_from_the_fence() -> None:
    fence = DuplexFence("sid/with+special", epoch=2, turn_id=5)

    request_id = DuplexSessionManager.stage_request_id(fence, stage_id=0)

    assert request_id == stage0_request_id("sid/with+special", epoch=2)
    assert duplex_resource_request_belongs_to_session(request_id, "sid/with+special")
    assert not duplex_resource_request_belongs_to_session(request_id, "sid/other")
    parsed = parse_duplex_resource_request_id(request_id)
    assert parsed is not None
    assert (parsed.session_id, parsed.epoch, parsed.role) == ("sid/with+special", fence.epoch, "stage0")
    assert parse_duplex_resource_request_id(request_id.replace(".e.", ".e.invalid")) is None


async def test_ensure_stage_request_ignores_stages_beyond_the_pipeline() -> None:
    async with Harness.create() as harness:
        await harness.open("sid-stages")
        session = harness.session("sid-stages")

        assert harness.manager.ensure_stage_request(session, stage_id=2) is None
        context = harness.manager.ensure_stage_request(session, stage_id=1)

        assert context is not None
        assert context.request_id.endswith(".r.stage1")
        assert harness.manager.runner_for_request_id(context.request_id) is harness.manager.runners["sid-stages"]
        assert session.resource_request_ids() == [stage0_request_id("sid-stages"), context.request_id]


async def test_sampling_params_for_validates_the_plugin_policy() -> None:
    class ShortSamplingPlugin(FakePlugin):
        def configure_sampling_params(self, *, runtime_config, defaults):
            if runtime_config:
                return defaults[:1]
            return tuple(defaults)

    class ListSamplingPlugin(FakePlugin):
        def configure_sampling_params(self, *, runtime_config, defaults):
            if runtime_config:
                return list(defaults)
            return tuple(defaults)

    async with Harness.create(plugin=ShortSamplingPlugin()) as harness:
        result = await harness.open("sid-short")
        assert result.ok is False
        assert result.error_code == "invalid_argument"
        assert "one sampling parameter per stage" in str(result.error_message)
        assert harness.manager.get("sid-short") is None
        assert harness.manager.active_count() == 0

    async with Harness.create(plugin=ListSamplingPlugin()) as harness:
        result = await harness.open("sid-list")
        assert result.ok is False
        assert result.error_code == "invalid_argument"
        assert "as a tuple" in str(result.error_message)


@pytest.mark.parametrize("watermarking", [True, False])
async def test_sampling_params_for_applies_session_watermarking(watermarking: bool) -> None:
    class SamplingParamsStagePort(FakeStagePort):
        def sampling_defaults(self) -> tuple[SamplingParams, ...]:
            return tuple(SamplingParams() for _ in range(self.stage_count))

    class PassthroughSamplingPlugin(FakePlugin):
        def configure_sampling_params(self, *, runtime_config, defaults):
            return tuple(defaults)

    async with Harness.create(plugin=PassthroughSamplingPlugin(), stage_port=SamplingParamsStagePort()) as harness:
        await harness.open("sid-wm", DuplexSessionConfig(model="fake-model", watermarking=watermarking))

        sampling_params = harness.manager.sampling_params_for(harness.session("sid-wm"))

        assert [params.watermarking is not False for params in sampling_params] == [watermarking] * len(sampling_params)

        original_temperature = sampling_params[0].temperature
        sampling_params[0].temperature = 0.123
        fresh = harness.manager.sampling_params_for(harness.session("sid-wm"))
        assert fresh[0].temperature == original_temperature


@pytest.mark.parametrize("skip_clone", [False, True])
async def test_open_keeps_nested_sampling_state_private_to_each_stage_and_session(skip_clone: bool) -> None:
    default = SamplingParams(stop_token_ids=[7], skip_clone=skip_clone)

    class SharedDefaults(FakeStagePort):
        def sampling_defaults(self):
            return default, default

    class Passthrough(FakePlugin):
        def configure_sampling_params(self, *, runtime_config, defaults):
            return defaults

    async with Harness.create(plugin=Passthrough(), stage_port=SharedDefaults()) as harness:
        assert (await harness.open("one")).ok
        first, other_stage = harness.stage_port.ensure_calls[-1].sampling_params
        first.stop_token_ids.append(9)
        first._all_stop_token_ids.add(9)
        assert (await harness.open("two")).ok
        second = harness.stage_port.ensure_calls[-1].sampling_params[0]
        fresh = harness.manager.sampling_params_for(harness.session("one"))[0]
        for params in (default, other_stage, second, fresh):
            assert params.stop_token_ids == [7]
            assert 9 not in params._all_stop_token_ids


async def test_defaults_cache_replans_after_in_place_changes_and_normalizes_overrides() -> None:
    default = SamplingParams(stop_token_ids=[7], extra_args={"nested": [1]})

    class SharedDefaults(FakeStagePort):
        def sampling_defaults(self):
            return (default,)

    class Overrides(FakePlugin):
        def configure_sampling_params(self, *, runtime_config, defaults):
            if runtime_config:
                defaults[0].stop_token_ids = [11]
                defaults[0].temperature = 0.0
                defaults[0].top_k = 42
            return defaults

    async with Harness.create(plugin=Overrides(), stage_port=SharedDefaults()) as harness:
        assert (await harness.open("first")).ok
        manager = harness.manager
        session = harness.session("first")
        first = manager.sampling_params_for(session)[0]
        assert first.stop_token_ids_set == {11} and first._all_stop_token_ids == {7, 11}
        assert first.top_k == 0
        default.allowed_token_ids = [1]
        default.extra_args["nested"].append(2)
        assert (await harness.open("second")).ok
        second = manager.sampling_params_for(harness.session("second"))[0]
        assert second.extra_args == {"nested": [1, 2]}
        second.allowed_token_ids.append(4)
        second.extra_args["nested"].clear()
        assert default.allowed_token_ids == [1] and default.extra_args == {"nested": [1, 2]}
        for skip in (True, False):
            default.skip_clone = skip
            value = manager.sampling_params_for(session)[0]
            assert value.skip_clone is skip and value.allowed_token_ids == [1]
            value.allowed_token_ids.clear()
            assert default.allowed_token_ids == [1]


@pytest.mark.parametrize(
    ("field", "before", "after"),
    [
        ("seed", 1, True),
        ("allowed_token_ids", [1], [True]),
        ("_all_stop_token_ids", {1}, frozenset({1})),
        ("_stop_token_ids_set", frozenset(), set()),
        ("extra_args", {"nested": [1]}, {"nested": [True]}),
    ],
)
def test_sampling_cache_tracks_exact_field_types(field, before, after) -> None:
    default = SamplingParams()
    setattr(default, field, before)
    snapshot = (session_manager_module._sampling_default_snapshot(default),)
    assert session_manager_module._sampling_defaults_match(snapshot, (default,))
    setattr(default, field, after)
    assert not session_manager_module._sampling_defaults_match(snapshot, (default,))


async def test_sampling_params_for_caches_per_session_and_invalidates_on_config_change() -> None:
    calls = 0

    class CountingSamplingPlugin(FakePlugin):
        def configure_sampling_params(self, *, runtime_config, defaults):
            nonlocal calls
            calls += 1
            return tuple(defaults)

    async with Harness.create(plugin=CountingSamplingPlugin()) as harness:
        calls = 0
        await harness.open("sid-cache")
        session = harness.session("sid-cache")
        # open() validates sampling_params_for once; ensure_stage_request reuses the cache.
        assert calls == 1
        first = harness.manager.sampling_params_for(session)
        second = harness.manager.sampling_params_for(session)
        assert first == second == ("default-0", "default-1")
        assert calls == 1

        nested = {"values": [1]}
        session.replace_runtime_config({"nested": nested})
        nested["values"].append(2)
        assert session.runtime_config["nested"] == {"values": [1]}

        session.replace_runtime_config({**dict(session.runtime_config), "marker": 1})
        harness.manager.sampling_params_for(session)
        assert calls == 2

        previous = session.config
        session.replace_config(DuplexSessionConfig(model="fake-model", watermarking=False))
        harness.manager.sampling_params_for(session)
        assert calls == 3

        session.restore_config(previous)
        harness.manager.sampling_params_for(session)
        assert calls == 4


def test_fast_sampling_params_clone_isolates_mutations_and_detects_default_changes() -> None:
    from vllm import SamplingParams

    from vllm_omni.engine.duplex.session.manager import (
        _clone_sampling_param,
        _clone_sampling_params,
        _mutable_sampling_fields,
        _sampling_defaults_match,
    )

    sp = SamplingParams(
        temperature=0.7,
        top_p=0.8,
        max_tokens=20,
        stop=["<|end|>"],
        stop_token_ids=[9303, 9308],
        extra_args={"nested": [1, 2]},
    )
    mf = _mutable_sampling_fields(sp)
    assert mf is not None
    cloned = _clone_sampling_param(sp, mf)
    assert cloned == sp.clone()
    cloned.stop.append("x")
    cloned.stop_token_ids.append(999)
    cloned.extra_args["nested"].append(3)
    assert sp.stop == ["<|end|>"]
    assert sp.stop_token_ids == [9303, 9308]
    assert sp.extra_args == {"nested": [1, 2]}
    snap = _clone_sampling_params((sp,))
    assert _sampling_defaults_match(snap, (sp,)) is True
    assert _sampling_defaults_match(snap, (cloned,)) is False


async def test_duplicate_open_is_rejected_with_session_exists() -> None:
    async with Harness.create() as harness:
        assert (await harness.open("sid-dup")).ok is True
        first_session = harness.session("sid-dup")

        result = await harness.open("sid-dup")

        assert result.ok is False
        assert result.error_code == "session_exists"
        assert result.error_retryable is False
        assert harness.session("sid-dup") is first_session
        assert harness.manager.active_count() == 1
        assert len(harness.stage_port.ensure_calls) == 1


async def test_capacity_rejection_is_retryable_and_logged_at_info(caplog: pytest.LogCaptureFixture) -> None:
    manager_logger = session_manager_module.logger
    manager_logger.addHandler(caplog.handler)
    try:
        async with Harness.create(max_sessions=1) as harness:
            assert (await harness.open("sid-first")).ok is True
            caplog.clear()

            with caplog.at_level(logging.INFO, logger=manager_logger.name):
                result = await harness.open("sid-rejected")

            assert result.ok is False
            assert result.error_code == "resource_exhausted"
            assert result.error_retryable is True
            assert harness.manager.get("sid-rejected") is None
            assert harness.manager.active_count() == 1
            rejections = [record for record in caplog.records if "rejected" in record.getMessage()]
            assert rejections and all(record.levelno == logging.INFO for record in rejections)
            assert not [record for record in caplog.records if record.levelno >= logging.ERROR]
    finally:
        manager_logger.removeHandler(caplog.handler)


@pytest.mark.parametrize("limit", [0, 1], ids=["zero-budget", "free-slot"])
async def test_unavailable_group_rejection_is_counted_once_and_logged_at_info(limit, mocker) -> None:
    port = PlacementStagePort()
    port.placement.mark_unavailable(0, 0)
    info = mocker.spy(session_manager_module.logger, "info")
    exception = mocker.spy(session_manager_module.logger, "exception")
    async with Harness.create(stage_port=port, admission_limit=limit) as harness:
        result = await harness.open("new")
        assert result.error_code == "replica_unavailable" and not result.error_retryable
        assert port.rejections == ["replica_unavailable"]
        assert not port.placement.snapshot()["sessions"]
        info.assert_any_call("open_duplex_session rejected: %s", mocker.ANY)
        exception.assert_not_called()


@pytest.mark.parametrize(
    ("error", "expected_code"),
    [
        (ValueError("reference audio not found"), "invalid_duplex_runtime_config"),
        (DuplexRuntimeConfigError("bad ref", code="unsupported_ref_audio_path"), "unsupported_ref_audio_path"),
        (DuplexRuntimeConfigError("bad voice", code="invalid_voice"), "invalid_voice"),
    ],
)
async def test_plugin_runtime_config_rejection_rolls_back_the_open(error: Exception, expected_code: str) -> None:
    plugin = FakePlugin()
    plugin.runtime_config_error = error
    async with Harness.create(plugin=plugin) as harness:
        result = await harness.open("sid-runtime")

        assert result.ok is False
        assert result.error_code == expected_code
        assert result.error_message == str(error)
        assert result.capabilities is None
        assert harness.manager.get("sid-runtime") is None
        assert harness.manager.active_count() == 0
        assert harness.stage_port.ensure_calls == []
        assert await harness.events() == []

        # Nothing was registered under the rejected id and the slot is free again.
        plugin.runtime_config_error = None
        assert (await harness.open("sid-runtime")).ok is True


# --------------------------------------------------------------------------- #
# Command dispatch                                                            #
# --------------------------------------------------------------------------- #


async def test_command_for_unknown_session_emits_unknown_session_error() -> None:
    async with Harness.create() as harness:
        harness.command("sid-missing", Heartbeat(event_id="evt-hb"))

        events = await harness.events("sid-missing")
        assert len(events) == 1
        error = events[0]
        assert isinstance(error, ErrorEvent)
        assert error.code == "unknown_session"
        assert error.related_event_id == "evt-hb"
        assert error.session_id == "sid-missing"
        assert error.epoch is None
        assert error.to_realtime()["error"]["code"] == "unknown_session"


async def test_command_for_closed_session_emits_unknown_session_error() -> None:
    async with Harness.create() as harness:
        await harness.open("sid-closed")
        assert (await harness.close("sid-closed")).ok is True
        await harness.events()

        harness.command("sid-closed", Heartbeat(event_id="evt-late"))

        events = await harness.events("sid-closed")
        assert [type(event) for event in events] == [ErrorEvent]
        assert events[0].code == "unknown_session"
        assert events[0].related_event_id == "evt-late"


async def test_admitted_command_reaches_the_session_runner_in_order() -> None:
    async with Harness.create() as harness:
        await harness.open("sid-runner")
        await harness.events()
        harness.clock.advance(5.0)

        harness.command("sid-runner", Heartbeat(event_id="evt-1"))
        harness.command("sid-runner", Heartbeat(event_id="evt-2"))
        await _settle()

        events = await harness.events("sid-runner")
        assert [type(event) for event in events] == [SessionHeartbeatAck, SessionHeartbeatAck]
        assert all(event.epoch == 0 for event in events)
        assert harness.session("sid-runner").lease.last_activity == 5.0


async def test_append_audio_is_backpressured_by_pending_input_bytes() -> None:
    async with Harness.create(max_pending_input_bytes_per_session=8) as harness:
        await harness.open("sid-bytes")
        await harness.events()
        session = harness.session("sid-bytes")
        submitted = harness.capture_submissions("sid-bytes")
        assert session.reserve_input_bytes(6, limit=8)

        harness.command("sid-bytes", AppendAudio(audio=b"pcm", event_id="evt-over"))
        harness.command("sid-bytes", AppendAudio(audio=b"pc", event_id="evt-fits"))

        events = await harness.events("sid-bytes")
        assert len(events) == 1
        assert isinstance(events[0], ErrorEvent)
        assert events[0].code == "input_backpressure"
        assert events[0].related_event_id == "evt-over"
        assert events[0].epoch == 0
        assert [command.event_id for command in submitted] == ["evt-fits"]
        # Admission charged the admitted append's wire size as queued bytes;
        # this harness never runs the runner, so pending is the pre-reserved 6
        # plus that 2-byte charge.
        assert session.pending_input_bytes == 8


async def test_commit_holds_a_pending_turn_reservation_until_the_runner_dequeues_it() -> None:
    async with Harness.create(max_pending_turns_per_session=1) as harness:
        await harness.open("sid-turns")
        await harness.events()
        session = harness.session("sid-turns")
        submitted = harness.capture_submissions("sid-turns")

        harness.command("sid-turns", Commit(event_id="evt-commit-1"))
        harness.command("sid-turns", Commit(event_id="evt-commit-2"))

        assert [command.event_id for command in submitted] == ["evt-commit-1"]
        assert session.pending_input_turns == 1
        events = await harness.events("sid-turns")
        assert len(events) == 1
        assert isinstance(events[0], ErrorEvent)
        assert events[0].code == "input_backpressure"
        assert events[0].related_event_id == "evt-commit-2"

        # The runner releases the reservation when it dequeues the commit.
        session.release_pending_turn()
        harness.command("sid-turns", Commit(event_id="evt-commit-3"))
        assert [command.event_id for command in submitted] == ["evt-commit-1", "evt-commit-3"]
        assert await harness.events("sid-turns") == []


def test_accepts_only_duplex_message_types() -> None:
    manager = DuplexSessionManager(
        plugin=FakePlugin(),
        stage_port=FakeStagePort(),
        output_sink=asyncio.Queue(),
        result_sink=asyncio.Queue(),
        runtime_config=_runtime_config(),
        model_config=None,
        clock=FakeClock(),
    )
    try:
        config = DuplexSessionConfig()
        assert manager.accepts(
            OpenDuplexSessionMessage(
                control_id="c",
                session_id="s",
                session_config=config,
                output_buffer=DuplexOutputBuffer(max_bytes=2 * 1024 * 1024, max_events=512),
            )
        )
        assert manager.accepts(CloseDuplexSessionMessage(control_id="c", session_id="s"))
        assert manager.accepts(ResumeDuplexSessionMessage(control_id="c", session_id="s", expected_lease_generation=0))
        assert manager.accepts(TouchDuplexSessionMessage(control_id="c", session_id="s", activity="heartbeat"))
        assert manager.accepts(CollectActionRecordsMessage(control_id="c", session_id="s"))
        assert manager.accepts(DuplexSessionCommandMessage(session_id="s", command=Heartbeat()))
        assert manager.accepts(type("Lookalike", (), {"type": "open_duplex_session", "session_id": "s"})()) is False
        assert (
            manager.accepts(DuplexControlResultMessage(control_id="c", operation="open", session_id="s", ok=True))
            is False
        )
        assert manager.accepts(Heartbeat()) is False
        with pytest.raises(TypeError, match="Unsupported duplex control message"):
            manager.dispatch(object())
    finally:
        manager.executor.shutdown(wait=False)


def _inbound_control_message_types() -> list[type[EngineQueueMessage]]:
    """Every correlated control RPC the wire module defines, read independently of the manager."""
    return [
        member
        for member in vars(duplex_messages_module).values()
        if isinstance(member, type)
        and issubclass(member, EngineQueueMessage)
        and member is not DuplexControlResultMessage  # results flow the other way
        and "control_id" in getattr(member, "__annotations__", {})
    ]


def _control_message(message_type: type[EngineQueueMessage], *, session_id: str) -> EngineQueueMessage:
    """A minimal valid instance of one inbound control message type."""
    factories: dict[type[EngineQueueMessage], Any] = {
        OpenDuplexSessionMessage: lambda: OpenDuplexSessionMessage(
            control_id="c",
            session_id=session_id,
            session_config=DuplexSessionConfig(model="fake-model"),
            output_buffer=DuplexOutputBuffer(max_bytes=2 * 1024 * 1024, max_events=512),
        ),
        CloseDuplexSessionMessage: lambda: CloseDuplexSessionMessage(control_id="c", session_id=session_id),
        ResumeDuplexSessionMessage: lambda: ResumeDuplexSessionMessage(
            control_id="c", session_id=session_id, expected_lease_generation=0
        ),
        TouchDuplexSessionMessage: lambda: TouchDuplexSessionMessage(
            control_id="c", session_id=session_id, activity="heartbeat"
        ),
        CollectActionRecordsMessage: lambda: CollectActionRecordsMessage(control_id="c", session_id=session_id),
    }
    factory = factories.get(message_type)
    assert factory is not None, f"no control-message factory for {message_type.__name__}; add one"
    return factory()


@pytest.mark.asyncio
async def test_every_control_message_type_is_routable_and_answered() -> None:
    """Route/accept parity over the wire module's whole control vocabulary.

    The base orchestrator drops whatever ``accepts`` rejects, so a control message
    ``handle`` knows but ``accepts`` does not is an RPC that only ever times out
    (as ``collect_action_records`` did).
    """
    message_types = _inbound_control_message_types()
    assert CollectActionRecordsMessage in message_types
    results: asyncio.Queue[DuplexControlResultMessage] = asyncio.Queue()
    manager = DuplexSessionManager(
        plugin=FakePlugin(),
        stage_port=FakeStagePort(),
        output_sink=asyncio.Queue(),
        result_sink=results,
        runtime_config=_runtime_config(),
        model_config=None,
        clock=FakeClock(),
    )
    try:
        for message_type in message_types:
            message = _control_message(message_type, session_id="sid-parity")
            assert manager.accepts(message), message_type
            # The same gate the orchestrator's request handler applies.
            manager.dispatch(message)
        operations = set()
        for _ in message_types:
            result = await asyncio.wait_for(results.get(), timeout=2.0)
            assert isinstance(result, DuplexControlResultMessage)
            assert result.session_id == "sid-parity"
            operations.add(result.operation)
        assert operations == {"open", "close", "resume", "touch", "collect_action_records"}
    finally:
        await manager.shutdown()


# --------------------------------------------------------------------------- #
# Close / resume / touch                                                      #
# --------------------------------------------------------------------------- #


async def test_close_releases_stage_resources_and_is_idempotent() -> None:
    async with Harness.create() as harness:
        await harness.open("sid-close")
        await harness.events()
        session = harness.session("sid-close")
        request_id = stage0_request_id("sid-close")
        session.bind_stage_request(0, request_id, fence=session.fence)
        reserved_context = harness.manager.ensure_stage_request(session, stage_id=1)
        assert reserved_context is not None

        result = await harness.close("sid-close", reason="client_close")

        assert result.ok is True
        assert result.operation == "close"
        assert result.lease_generation == 1
        assert result.public_session is not None and result.public_session["state"] == "closed"
        assert session.state == DuplexSessionState.CLOSED
        assert session.lease.terminal_reason == "client_close"
        assert session.resource_request_ids() == []
        assert harness.manager.get("sid-close") is None
        assert harness.manager.active_count() == 0
        assert harness.manager.runner_for_request_id(request_id) is None
        assert harness.stage_port.cleanup_calls == [([request_id], True), ([reserved_context.request_id], False)]
        assert harness.plugin.data_plane.closed_sessions == ["sid-close"]
        closed = [event for event in await harness.events("sid-close") if isinstance(event, SessionClosed)]
        assert len(closed) == 1
        assert closed[0].reason == "client_close"
        assert closed[0].is_terminal is True

        again = await harness.close("sid-close")
        assert again.ok is True
        assert again.lease_generation is None
        assert again.public_session is None
        assert harness.stage_port.cleanup_calls[2:] == []
        assert await harness.events() == []


async def test_close_retains_the_admission_slot_until_stage_cleanup_succeeds(short_admission_wait) -> None:
    async with Harness.create(max_sessions=1) as harness:
        await harness.open("sid-close-retry")
        session = harness.session("sid-close-retry")
        session.bind_stage_request(0, stage0_request_id("sid-close-retry"), fence=session.fence)
        harness.stage_port.cleanup_failures_remaining = 1

        result = await harness.close("sid-close-retry")

        # The session is closed from the client's point of view; only the
        # stage cleanup is outstanding and the reaper retries it.
        assert result.ok is True
        assert harness.manager.get("sid-close-retry") is None
        assert session.state == DuplexSessionState.CLOSED
        assert (await harness.open("sid-replacement")).error_code == "resource_exhausted"

        assert await harness.manager.reap_expired() == 1
        assert harness.stage_port.cleanup_calls == [([stage0_request_id("sid-close-retry")], True)] * 2
        assert (await harness.open("sid-replacement")).ok is True


async def test_undeliverable_handshake_close_releases_admission_after_detach() -> None:
    """``session.created`` never delivered: detach still holds the slot; close frees it.

    Serving calls this close for both a raised send and a detach-before-send.
    The two triggers share this manager cleanup.
    """
    async with Harness.create(max_sessions=1) as harness:
        assert (await harness.open("sid-handshake")).ok is True
        assert (await harness.touch("sid-handshake", DuplexLeaseActivity.DETACH.value)).ok is True
        blocked = await harness.open("sid-blocked")
        assert blocked.error_code == "resource_exhausted"

        closed = await harness.close("sid-handshake", reason="session_created_undelivered")
        assert closed.ok is True
        assert (await harness.open("sid-next")).ok is True


async def test_resume_requires_the_expected_lease_generation() -> None:
    async with Harness.create() as harness:
        await harness.open("sid-resume")
        session = harness.session("sid-resume")
        harness.clock.advance(3.0)
        assert (await harness.touch("sid-resume", DuplexLeaseActivity.DETACH.value)).ok is True
        assert session.lease.detached_at == 3.0

        harness.clock.advance(1.0)
        result = await harness.resume("sid-resume", expected_lease_generation=0)

        assert result.ok is True
        assert result.operation == "resume"
        assert result.lease_generation == 1
        assert result.public_session is not None and result.public_session["id"] == "sid-resume"
        assert session.lease_generation == 1
        assert session.lease.detached_at is None
        assert session.lease.last_activity == 4.0

        stale = await harness.resume("sid-resume", expected_lease_generation=0)
        assert stale.ok is False
        assert stale.error_code == "session_resume_conflict"
        assert stale.lease_generation == 1
        assert session.lease_generation == 1

        unknown = await harness.resume("sid-unknown", expected_lease_generation=0)
        assert unknown.ok is False
        assert unknown.error_code == "unknown_session"
        assert unknown.lease_generation is None


async def test_resume_reports_the_effective_pcm16_output_rate() -> None:
    async with Harness.create() as harness:
        sid = "sid-resume-rate"
        assert (await harness.open(sid)).ok
        await harness.events(sid)
        output = {"format": {"type": "audio/pcm", "rate": 16_000}, "sample_rate_hz": 24_000}
        harness.command(sid, UpdateSession(patch={"output_audio_format": "pcm16", "audio": {"output": output}}))
        updated = await asyncio.wait_for(harness.outputs[sid].get(), timeout=2.0)
        assert isinstance(updated, SessionUpdated)
        accepted = updated.to_realtime()["session"]["audio"]["output"]
        assert accepted["format"]["rate"] == accepted["sample_rate_hz"] == 16_000

        assert (await harness.touch(sid, DuplexLeaseActivity.DETACH.value)).ok
        result = await harness.resume(sid, expected_lease_generation=0)
        assert result.ok and result.public_session is not None
        resumed = SessionResumed(session_id=sid, session=result.public_session).to_realtime()
        assert resumed["session"]["audio"]["output"] == accepted


async def test_touch_records_activity_and_detach_marks_the_lease_detached() -> None:
    async with Harness.create() as harness:
        await harness.open("sid-touch")
        session = harness.session("sid-touch")
        assert session.lease.last_activity == 0.0

        harness.clock.advance(2.0)
        result = await harness.touch("sid-touch", DuplexLeaseActivity.HEARTBEAT.value)
        assert result.ok is True
        assert result.operation == "touch"
        assert session.lease.last_activity == 2.0
        assert session.lease.detached_at is None

        harness.clock.advance(1.0)
        assert (await harness.touch("sid-touch", DuplexLeaseActivity.DETACH.value)).ok is True
        assert session.lease.last_activity == 3.0
        assert session.lease.detached_at == 3.0

        harness.clock.advance(1.0)
        assert (await harness.touch("sid-touch", DuplexLeaseActivity.ATTACH.value)).ok is True
        assert session.lease.last_activity == 4.0
        # Only resume clears a detach.
        assert session.lease.detached_at == 3.0

        invalid = await harness.touch("sid-touch", "bogus")
        assert invalid.ok is False
        assert invalid.error_code == "invalid_argument"

        unknown = await harness.touch("sid-unknown", DuplexLeaseActivity.HEARTBEAT.value)
        assert unknown.ok is False
        assert unknown.error_code == "unknown_session"
        assert harness.stage_port.submit_calls == []


# --------------------------------------------------------------------------- #
# Reaper                                                                      #
# --------------------------------------------------------------------------- #


async def test_reaper_expires_idle_sessions_and_emits_session_expired() -> None:
    async with Harness.create(idle_ttl_s=2.0, disconnect_grace_s=1.0) as harness:
        await harness.open("sid-idle")
        await harness.open("sid-active")
        await harness.events()
        harness.clock.advance(1.0)
        assert (await harness.touch("sid-active", DuplexLeaseActivity.HEARTBEAT.value)).ok is True
        harness.clock.advance(1.1)

        assert await harness.manager.reap_expired() == 1

        assert harness.manager.get("sid-idle") is None
        assert harness.manager.get("sid-active") is not None
        assert harness.manager.active_count() == 1
        expired = await harness.events("sid-idle")
        assert len(expired) == 1
        assert isinstance(expired[0], SessionExpired)
        assert expired[0].reason == "idle_ttl_expired"
        assert expired[0].to_realtime() == {
            "type": "session.expired",
            "event_id": expired[0].event_id,
            "session_id": "sid-idle",
            "reason": "idle_ttl_expired",
        }
        assert await harness.events("sid-active") == []
        assert harness.stage_port.cleanup_calls == [([stage0_request_id("sid-idle")], False)]
        assert harness.result_sink.empty()

        assert await harness.manager.reap_expired() == 0


async def test_reaper_expires_detached_sessions_after_the_disconnect_grace() -> None:
    async with Harness.create(idle_ttl_s=300.0, disconnect_grace_s=1.0) as harness:
        await harness.open("sid-detached")
        await harness.events()
        assert (await harness.touch("sid-detached", DuplexLeaseActivity.DETACH.value)).ok is True
        harness.clock.advance(0.5)
        assert await harness.manager.reap_expired() == 0
        harness.clock.advance(0.5)

        assert await harness.manager.reap_expired() == 1

        assert harness.manager.get("sid-detached") is None
        expired = await harness.events("sid-detached")
        assert [type(event) for event in expired] == [SessionExpired]
        assert expired[0].reason == "disconnect_grace_expired"
        assert (await harness.resume("sid-detached", expected_lease_generation=0)).error_code == "unknown_session"


async def test_session_closed_is_emitted_only_after_stage_cleanup_so_a_reopen_is_admitted() -> None:
    async with Harness.create(max_sessions=1) as harness:
        await harness.open("sid-closing")
        await harness.events()
        session = harness.session("sid-closing")
        session.bind_stage_request(0, stage0_request_id("sid-closing"), fence=session.fence)
        harness.stage_port.cleanup_gate = asyncio.Event()

        close_task = asyncio.create_task(harness.close("sid-closing"))
        await asyncio.wait_for(harness.stage_port.cleanup_started.wait(), timeout=1.0)
        # The runner is gone but the stage request is still being aborted:
        # no session.closed yet, so a client cannot race the admission slot.
        assert await harness.events("sid-closing") == []

        harness.stage_port.cleanup_gate.set()
        assert (await close_task).ok is True
        events = await harness.events("sid-closing")
        assert [type(event) for event in events] == [SessionClosed]
        assert events[0].reason == "client_close"
        assert (await harness.open("sid-replacement")).ok is True


async def test_wire_close_command_frees_the_slot_before_session_closed() -> None:
    async with Harness.create(max_sessions=1) as harness:
        await harness.open("sid-wire-close")
        await harness.events()
        session = harness.session("sid-wire-close")
        request_id = stage0_request_id("sid-wire-close")
        session.bind_stage_request(0, request_id, fence=session.fence)
        harness.stage_port.cleanup_gate = asyncio.Event()

        harness.command("sid-wire-close", CloseSession(reason="client_close"))
        await asyncio.wait_for(harness.stage_port.cleanup_started.wait(), timeout=1.0)
        assert harness.manager.get("sid-wire-close") is None
        assert await harness.events("sid-wire-close") == []

        harness.stage_port.cleanup_gate.set()
        for _ in range(50):
            if harness.manager._admission_count() == 0:
                break
            await asyncio.sleep(0.01)
        assert harness.stage_port.cleanup_calls == [([request_id], True)]
        events = await harness.events("sid-wire-close")
        assert [type(event) for event in events] == [SessionClosed]
        assert events[0].reason == "client_close"
        assert (await harness.open("sid-replacement")).ok is True


async def test_replacement_open_waits_for_pending_window_release(monkeypatch) -> None:
    port = PlacementStagePort()
    release_attempts = 0

    async def release_window(session_id: str) -> None:
        nonlocal release_attempts
        if session_id == "sid-closing":
            release_attempts += 1
            if release_attempts == 1:
                raise TimeoutError("Stage 0 window release still pending")

    monkeypatch.setattr(port, "release_session_window", release_window)
    async with Harness.create(stage_port=port, max_sessions=1) as harness:
        assert (await harness.open("sid-closing")).ok
        await harness.events()
        assert (await harness.close("sid-closing")).ok
        assert [type(event) for event in await harness.events("sid-closing")] == [SessionClosed]
        assert port.release_calls == []

        replacement = asyncio.create_task(harness.open("sid-replacement"))
        try:
            await asyncio.sleep(0)
            assert not replacement.done()
            assert port.rejections == []
            assert (await harness.open("sid-overflow")).error_code == "resource_exhausted"
            assert port.reserve_calls == ["sid-closing"]
            assert await harness.manager.reap_expired() == 1
            assert (await asyncio.wait_for(replacement, timeout=1)).ok
            assert port.release_calls == ["sid-closing"]
            assert port.reserve_calls == ["sid-closing", "sid-replacement"]
        finally:
            if not replacement.done():
                replacement.cancel()
                await asyncio.gather(replacement, return_exceptions=True)


@pytest.mark.parametrize("outcome", ["timeout", "close_waiting", "close_queued", "close_queued_and_release"])
async def test_pending_admission_releases_its_wait_position(request: pytest.FixtureRequest, outcome: str) -> None:
    if outcome == "timeout":
        request.getfixturevalue("short_admission_wait")
    port = PlacementStagePort()
    async with Harness.create(stage_port=port, max_sessions=1) as harness:
        assert (await harness.open("sid-closing")).ok
        port.cleanup_failures_remaining = 1
        assert (await harness.close("sid-closing")).ok

        harness.manager.dispatch(
            OpenDuplexSessionMessage(
                control_id="waiting-open",
                session_id="sid-waiting",
                session_config=DuplexSessionConfig(model="fake-model"),
                output_buffer=DuplexOutputBuffer(max_bytes=2 * 1024 * 1024, max_events=512),
            )
        )
        if outcome in {"timeout", "close_waiting"}:
            await asyncio.sleep(0)
        if outcome != "timeout":
            harness.manager.dispatch(
                CloseDuplexSessionMessage(control_id="waiting-close", session_id="sid-waiting", reason="open_abandoned")
            )
        released = outcome == "close_queued_and_release"
        if released:
            await asyncio.sleep(0)
            assert await harness.manager.reap_expired() == 1
        result = await harness.result()
        assert result.control_id == "waiting-open"
        assert result.error_code == ("resource_exhausted" if outcome == "timeout" else "session_closed")
        if outcome != "timeout":
            closed = await harness.result()
            assert closed.control_id == "waiting-close"
            assert closed.ok
            assert port.rejections == []
        assert port.reserve_calls == ["sid-closing"]
        assert port.release_calls == (["sid-closing"] if released else [])
        assert not harness.manager._queued_opens
        assert not harness.manager._waiting_admissions
        if not released:
            assert await harness.manager.reap_expired() == 1
        assert (await harness.open("sid-replacement")).ok


async def test_wire_close_stops_the_worker_and_refuses_later_control_ops() -> None:
    async with Harness.create(max_sessions=1) as harness:
        await harness.open("sid-wire")
        await harness.events()
        runner = harness.manager.runners["sid-wire"]
        worker = runner._worker
        assert worker is not None
        harness.stage_port.cleanup_gate = asyncio.Event()

        harness.command("sid-wire", CloseSession(reason="client_close"))
        await asyncio.wait_for(harness.stage_port.cleanup_started.wait(), timeout=1.0)
        # Control operations issued while the close is in flight are refused,
        # not silently accepted on a half-torn session.
        resumed = await harness.resume("sid-wire", expected_lease_generation=0)
        assert resumed.ok is False
        assert resumed.error_code in {"session_closed", "unknown_session"}
        harness.command("sid-wire", Heartbeat())

        harness.stage_port.cleanup_gate.set()
        for _ in range(50):
            if worker.done() and harness.manager._admission_count() == 0:
                break
            await asyncio.sleep(0.01)
        assert worker.done(), "the mailbox worker must exit after a wire close"
        events = await harness.events("sid-wire")
        assert [type(event) for event in events] == [ErrorEvent, SessionClosed] or [
            type(event) for event in events
        ] == [SessionClosed, ErrorEvent]
        assert (await harness.open("sid-after")).ok is True


async def test_concurrent_opens_cannot_exceed_max_sessions() -> None:
    async with Harness.create(max_sessions=1) as harness:
        harness.plugin.blocked_session_ids.add("first")
        first = asyncio.create_task(
            harness.open("first", DuplexSessionConfig(model="fake-model", instructions="first"))
        )
        await asyncio.wait_for(harness.plugin.runtime_config_started.wait(), timeout=1.0)

        # The first open holds the only slot while it awaits the plugin.
        second = await harness.open("second", DuplexSessionConfig(model="fake-model", instructions="second"))
        assert second.ok is False
        assert second.error_code == "resource_exhausted"

        harness.plugin.runtime_config_gate.set()
        assert (await first).ok is True
        assert harness.manager.active_count() == 1


async def test_runtime_close_without_stage_requests_frees_the_slot() -> None:
    async with Harness.create(max_sessions=1) as harness:
        await harness.open("sid-runtime")
        await harness.events()
        runner = harness.manager.runners["sid-runtime"]
        runner.session.release_all_requests()

        await runner._close_from_runtime("model_failed")
        for _ in range(50):
            if harness.manager._admission_count() == 0:
                break
            await asyncio.sleep(0.01)

        assert harness.manager.get("sid-runtime") is None
        assert [type(event) for event in await harness.events("sid-runtime")] == [SessionClosed]
        assert (await harness.open("sid-next")).ok is True


async def test_close_of_a_forgotten_session_is_idempotent() -> None:
    async with Harness.create(max_sessions=1) as harness:
        result = await harness.close("never-opened")

        assert result.ok is True


async def test_append_bytes_are_reserved_at_admission_until_the_pcm_handoff() -> None:
    async with Harness.create(max_sessions=1, max_pending_input_bytes_per_session=8) as harness:
        await harness.open("sid-bytes")
        await harness.events()
        session = harness.session("sid-bytes")
        runner = harness.manager.runners["sid-bytes"]
        # Park the worker so admitted commands stay in the mailbox.
        gate = asyncio.Event()
        runner._mailbox.put_nowait(_Internal("wait", {"gate": gate}))
        runner._on_internal = lambda item: gate.wait()  # type: ignore[method-assign]
        await asyncio.sleep(0)

        harness.command("sid-bytes", AppendAudio(audio=b"12345"))
        assert session.pending_input_bytes == 5
        harness.command("sid-bytes", AppendAudio(audio=b"12345"))
        errors = [event for event in await harness.events("sid-bytes") if isinstance(event, ErrorEvent)]
        assert [error.code for error in errors] == ["input_backpressure"]
        gate.set()


async def test_append_admission_counts_audio_and_video_frame_bytes() -> None:
    """Manager reserves len(audio)+Σlen(frame); video bytes count toward the same limit."""
    async with Harness.create(max_sessions=1, max_pending_input_bytes_per_session=20) as harness:
        await harness.open("sid-av")
        await harness.events()
        session = harness.session("sid-av")
        runner = harness.manager.runners["sid-av"]
        gate = asyncio.Event()
        runner._mailbox.put_nowait(_Internal("wait", {"gate": gate}))
        runner._on_internal = lambda item: gate.wait()  # type: ignore[method-assign]
        await asyncio.sleep(0)

        # Default caps require audio; attach video to a non-empty audio unit.
        frame_a = "aaaa"
        frame_b = "bbbbbb"
        audio = b"1234"
        expected = len(audio) + len(frame_a) + len(frame_b)
        harness.command(
            "sid-av",
            AppendAudio(audio=audio, video_frames=(frame_a, frame_b), event_id="evt-av"),
        )
        assert session.pending_input_bytes == expected
        # Second append that would exceed the limit is backpressured.
        harness.command(
            "sid-av",
            AppendAudio(audio=b"x" * 10, video_frames=("yyyyyyyyyy",), event_id="evt-over"),
        )
        errors = [event for event in await harness.events("sid-av") if isinstance(event, ErrorEvent)]
        assert [error.code for error in errors] == ["input_backpressure"]
        assert errors[0].related_event_id == "evt-over"
        assert session.pending_input_bytes == expected
        gate.set()


async def test_expired_session_retains_the_admission_slot_until_cleanup_succeeds(short_admission_wait) -> None:
    async with Harness.create(max_sessions=1, idle_ttl_s=1.0) as harness:
        await harness.open("sid-expired")
        await harness.events()
        session = harness.session("sid-expired")
        request_id = stage0_request_id("sid-expired")
        session.bind_stage_request(0, request_id, fence=session.fence)
        harness.stage_port.cleanup_failures_remaining = 1
        harness.clock.advance(2.0)

        assert await harness.manager.reap_expired() == 0

        assert harness.manager.get("sid-expired") is None
        assert session.state == DuplexSessionState.CLOSED
        assert [type(event) for event in await harness.events("sid-expired")] == [SessionExpired]
        assert (await harness.open("sid-replacement")).error_code == "resource_exhausted"

        assert await harness.manager.reap_expired() == 1

        assert harness.stage_port.cleanup_calls == [([request_id], True)] * 2
        assert session.resource_request_ids() == []
        assert await harness.events("sid-expired") == []
        assert (await harness.open("sid-replacement")).ok is True


async def test_expired_session_holds_the_admission_slot_while_cleanup_is_blocked(short_admission_wait) -> None:
    async with Harness.create(max_sessions=1, idle_ttl_s=1.0) as harness:
        await harness.open("sid-blocked")
        session = harness.session("sid-blocked")
        session.bind_stage_request(0, stage0_request_id("sid-blocked"), fence=session.fence)
        harness.stage_port.cleanup_gate = asyncio.Event()
        harness.clock.advance(2.0)

        reap_task = asyncio.create_task(harness.manager.reap_expired())
        await asyncio.wait_for(harness.stage_port.cleanup_started.wait(), timeout=1.0)
        assert (await harness.open("sid-replacement")).error_code == "resource_exhausted"

        harness.stage_port.cleanup_gate.set()
        assert await reap_task == 1
        assert (await harness.open("sid-replacement")).ok is True


async def test_expired_cleanup_failure_does_not_block_other_sessions() -> None:
    class OneStuckStagePort(FakeStagePort):
        async def cleanup(self, request_ids: list[str], *, abort: bool = False) -> None:
            await super().cleanup(request_ids, abort=abort)
            if request_ids == [stage0_request_id("sid-stuck")]:
                raise RuntimeError("stuck expiry cleanup")

    async with Harness.create(stage_port=OneStuckStagePort(), idle_ttl_s=1.0) as harness:
        await harness.open("sid-stuck")
        await harness.open("sid-fine")
        await harness.events()
        harness.clock.advance(2.0)

        assert await harness.manager.reap_expired() == 1

        assert harness.manager.active_count() == 0
        assert {type(event) for event in await harness.events()} == {SessionExpired}
        assert (await harness.open("sid-fine")).ok is True
        assert (await harness.open("sid-stuck")).error_code == "session_exists"


# --------------------------------------------------------------------------- #
# Request-triggered cleanup (orchestrator error paths)                        #
# --------------------------------------------------------------------------- #


async def test_close_sessions_for_request_ids_expires_the_owner_and_retries_cleanup(short_admission_wait) -> None:
    async with Harness.create(max_sessions=1) as harness:
        await harness.open("sid-request")
        await harness.events()
        session = harness.session("sid-request")
        request_id = stage0_request_id("sid-request")
        session.bind_stage_request(0, request_id, fence=session.fence)
        harness.stage_port.cleanup_failures_remaining = 1

        closed = harness.manager.close_sessions_for_request_ids([request_id, "req-unrelated"], abort=True)

        assert closed == {"sid-request": [request_id]}
        assert harness.manager.get("sid-request") is None
        assert session.lease.terminal_reason == "request_cleanup"
        await _settle()
        expired = await harness.events("sid-request")
        assert [type(event) for event in expired] == [SessionExpired]
        assert expired[0].reason == "request_cleanup"
        assert session.state == DuplexSessionState.CLOSED
        # The stage resources are still owned by the pending cleanup.
        assert session.resource_request_ids() == [request_id]
        assert (await harness.open("sid-replacement")).error_code == "resource_exhausted"

        assert await harness.manager.reap_expired() == 0
        assert harness.stage_port.cleanup_calls == [([request_id], True)]
        assert (await harness.open("sid-replacement")).error_code == "resource_exhausted"

        assert await harness.manager.reap_expired() == 1
        assert harness.stage_port.cleanup_calls == [([request_id], True)] * 2
        assert session.resource_request_ids() == []
        assert harness.manager.runner_for_request_id(request_id) is None
        assert (await harness.open("sid-replacement")).ok is True
        assert harness.manager.close_sessions_for_request_ids([request_id], abort=True) == {}


async def test_in_progress_request_cleanup_is_finalized_by_the_orchestrator_not_the_reaper(
    short_admission_wait,
) -> None:
    async with Harness.create(max_sessions=1) as harness:
        await harness.open("sid-in-progress")
        session = harness.session("sid-in-progress")
        request_id = stage0_request_id("sid-in-progress")
        session.bind_stage_request(0, request_id, fence=session.fence)

        closed = harness.manager.close_sessions_for_request_ids([request_id], abort=True, cleanup_in_progress=True)
        assert closed == {"sid-in-progress": [request_id]}

        # The orchestrator owns this cleanup: the reaper neither retries nor releases it.
        assert await harness.manager.reap_expired() == 0
        assert harness.stage_port.cleanup_calls == []
        assert (await harness.open("sid-replacement")).error_code == "resource_exhausted"

        await harness.manager.finalize_closed_sessions(["sid-in-progress"])

        assert session.resource_request_ids() == []
        assert session.state == DuplexSessionState.CLOSED
        assert harness.manager.runner_for_request_id(request_id) is None
        assert await harness.manager.reap_expired() == 0
        assert harness.stage_port.cleanup_calls == []
        assert (await harness.open("sid-replacement")).ok is True


async def test_deferred_request_cleanup_is_retried_by_the_reaper() -> None:
    async with Harness.create(max_sessions=1) as harness:
        await harness.open("sid-deferred")
        session = harness.session("sid-deferred")
        request_id = stage0_request_id("sid-deferred")
        session.bind_stage_request(0, request_id, fence=session.fence)
        harness.manager.close_sessions_for_request_ids([request_id], abort=True, cleanup_in_progress=True)
        assert await harness.manager.reap_expired() == 0
        assert harness.stage_port.cleanup_calls == []

        # The orchestrator's own cleanup failed: hand the retry to the reaper.
        harness.manager.defer_request_cleanups(["sid-deferred"])

        assert await harness.manager.reap_expired() == 1
        assert harness.stage_port.cleanup_calls == [([request_id], True)]
        assert session.resource_request_ids() == []
        assert (await harness.open("sid-replacement")).ok is True


async def test_request_cleanup_closes_the_owner_of_any_of_its_stage_requests() -> None:
    async with Harness.create() as harness:
        await harness.open("sid-merge")
        session = harness.session("sid-merge")
        stage0 = stage0_request_id("sid-merge")
        session.bind_stage_request(0, stage0, fence=session.fence)
        stage1 = harness.manager.ensure_stage_request(session, stage_id=1)
        assert stage1 is not None

        closed = harness.manager.close_sessions_for_request_ids([stage1.request_id])

        assert closed == {"sid-merge": [stage0, stage1.request_id]}
        assert harness.manager.close_sessions_for_request_ids([stage0]) == {}
        assert await harness.manager.reap_expired() == 1
        assert harness.stage_port.cleanup_calls == [([stage0, stage1.request_id], False)]


# --------------------------------------------------------------------------- #
# Dispatch ordering / shutdown                                                #
# --------------------------------------------------------------------------- #


async def test_control_dispatch_is_ordered_per_session_without_blocking_other_sessions() -> None:
    plugin = FakePlugin()
    plugin.blocked_session_ids.add("sid-blocked")
    async with Harness.create(plugin=plugin) as harness:
        manager = harness.manager
        blocked_config = DuplexSessionConfig(model="fake-model", instructions="sid-blocked")

        manager.dispatch(
            OpenDuplexSessionMessage(
                control_id="blocked-open",
                session_id="sid-blocked",
                session_config=blocked_config,
                output_buffer=DuplexOutputBuffer(max_bytes=2 * 1024 * 1024, max_events=512),
            )
        )
        await asyncio.wait_for(plugin.runtime_config_started.wait(), timeout=1.0)
        manager.dispatch(
            TouchDuplexSessionMessage(
                control_id="blocked-touch",
                session_id="sid-blocked",
                activity=DuplexLeaseActivity.HEARTBEAT.value,
            )
        )
        manager.dispatch(
            OpenDuplexSessionMessage(
                control_id="independent-open",
                session_id="sid-independent",
                session_config=DuplexSessionConfig(model="fake-model"),
                output_buffer=DuplexOutputBuffer(max_bytes=2 * 1024 * 1024, max_events=512),
            )
        )
        manager.dispatch(
            TouchDuplexSessionMessage(
                control_id="independent-touch",
                session_id="sid-independent",
                activity=DuplexLeaseActivity.HEARTBEAT.value,
            )
        )

        assert [(await harness.result()).control_id for _ in range(2)] == ["independent-open", "independent-touch"]
        assert harness.result_sink.empty()
        assert manager.get("sid-blocked") is None

        plugin.runtime_config_gate.set()
        results = [await harness.result() for _ in range(2)]
        assert [result.control_id for result in results] == ["blocked-open", "blocked-touch"]
        assert all(result.ok for result in results)
        assert manager.active_count() == 2


@pytest.mark.parametrize("stop", ["shutdown", "predecessor", "tail", "failure"])
async def test_control_queue_preserves_cancellation(stop: str) -> None:
    async with Harness.create() as harness:
        started = asyncio.Event()
        release = asyncio.Event()
        ran: list[str] = []

        async def first() -> None:
            started.set()
            await release.wait()
            raise ValueError("control failed")

        async def next_operation() -> None:
            ran.append("next")

        manager = harness.manager
        predecessor = manager._run_control("sid", "first", first)
        await started.wait()
        tail = manager._run_control("sid", "next", next_operation)
        # Let the tail enter its await of the predecessor before cancelling.
        await asyncio.sleep(0)
        if stop == "shutdown":
            await asyncio.wait_for(manager.shutdown(), timeout=1.0)
        elif stop == "predecessor":
            predecessor.cancel()
        elif stop == "tail":
            tail.cancel()
        else:
            release.set()
        await asyncio.wait_for(asyncio.gather(predecessor, tail, return_exceptions=True), timeout=1.0)
        if stop in {"failure", "predecessor"}:
            assert ran == ["next"]
            assert not tail.cancelled()
            if stop == "predecessor":
                assert predecessor.cancelled()
        else:
            assert predecessor.cancelled()
            assert tail.cancelled()
            assert ran == []


async def test_shutdown_closes_every_runner_and_stops_dispatch_tasks() -> None:
    harness = Harness.create()
    await harness.open("sid-a")
    await harness.open("sid-b")
    sessions = [harness.session("sid-a"), harness.session("sid-b")]
    await harness.events()

    await harness.manager.shutdown()

    assert harness.manager.active_count() == 0
    assert harness.manager.runners == {}
    assert harness.manager._outputs == {}
    assert harness.manager._output_failed == set()
    assert all(session.state == DuplexSessionState.CLOSED for session in sessions)
    assert harness.manager.runner_for_request_id(stage0_request_id("sid-b")) is None
    # Shutdown is silent: no session.closed / session.expired is emitted.
    assert await harness.events() == []
    assert harness.stage_port.cleanup_calls == []


def test_manager_rejects_a_plugin_whose_sampling_policy_mismatches_the_stages() -> None:
    class WrongStageCountPlugin(FakePlugin):
        def configure_sampling_params(self, *, runtime_config, defaults):
            del runtime_config
            return defaults[:1]

    with pytest.raises(ValueError, match="one sampling parameter per stage"):
        DuplexSessionManager(
            plugin=WrongStageCountPlugin(),
            stage_port=FakeStagePort(),
            output_sink=asyncio.Queue(),
            result_sink=asyncio.Queue(),
            runtime_config=_runtime_config(),
            model_config=None,
        )


# --------------------------------------------------------------------------- #
# Admission bookkeeping                                                       #
# --------------------------------------------------------------------------- #


async def test_duplicate_open_in_flight_does_not_release_the_first_opens_slot() -> None:
    """A duplicate id arriving mid-flight must not free the slot the first open holds.

    The rejection runs the same ``finally`` as a successful open, so without a
    guard it discards an ``_admitting`` entry it never added, and the next open
    of a *different* id sails past ``max_sessions``. Server-allocated ids make
    this a guard rather than a live path, which is exactly why a sequential
    duplicate cannot exercise it.
    """
    async with Harness.create(max_sessions=1) as harness:
        harness.plugin.blocked_session_ids.add("dup")
        first = asyncio.create_task(harness.open("dup", DuplexSessionConfig(model="fake-model", instructions="dup")))
        await asyncio.wait_for(harness.plugin.runtime_config_started.wait(), timeout=1.0)

        duplicate = await harness.open("dup", DuplexSessionConfig(model="fake-model", instructions="dup"))
        assert duplicate.ok is False
        assert duplicate.error_code == "session_exists"

        # The in-flight open still holds the only slot.
        overflow = await harness.open("other", DuplexSessionConfig(model="fake-model", instructions="other"))
        assert overflow.ok is False
        assert overflow.error_code == "resource_exhausted"

        harness.plugin.runtime_config_gate.set()
        assert (await first).ok is True
        assert harness.manager.active_count() == 1


async def test_expiry_emits_a_terminal_event_even_when_a_close_deferred_it() -> None:
    """Every session ends with exactly one terminal event, whoever tears it down.

    A wire ``session.close`` defers its ``session.closed`` to the manager. If a
    stage failure then takes the runner away from the manager (the orchestrator
    cleanup path), nobody would emit the deferred event unless ``expire``
    upgrades it.
    """
    async with Harness.create() as harness:
        await harness.open("sid-deferred")
        runner = harness.manager.runners["sid-deferred"]
        # What the runner does for a wire close: tear down, defer the terminal.
        await runner.close("client_close", emit_closed=False)
        await harness.events("sid-deferred")

        await runner.expire("request_cleanup", emit_expired=True)

        terminal = [
            event for event in await harness.events("sid-deferred") if isinstance(event, SessionClosed | SessionExpired)
        ]
        assert len(terminal) == 1, terminal
        assert isinstance(terminal[0], SessionExpired)
        assert terminal[0].reason == "request_cleanup"


@pytest.mark.parametrize("use_placement", [False, True])
async def test_an_open_abandoned_by_its_caller_does_not_hold_the_admission_slot(use_placement) -> None:
    """A control-RPC timeout must not leave the engine holding a session.

    The caller's timeout unregisters its RPC waiter but cannot cancel the
    manager's open, which is already past the capacity check. Without the
    compensating close, that session lands, keeps its slot and its Stage0
    reservation, and with ``max_sessions=1`` the next open is refused until
    idle expiry.
    """
    port = PlacementStagePort() if use_placement else FakeStagePort()
    async with Harness.create(max_sessions=1, stage_port=port) as harness:
        harness.plugin.blocked_session_ids.add("blocked")
        config = DuplexSessionConfig(model="fake-model", instructions="blocked")

        open_task = asyncio.create_task(harness.open("sid-abandoned", config))
        await asyncio.wait_for(harness.plugin.runtime_config_started.wait(), timeout=1.0)

        # The caller gave up: DuplexOmni sends the compensating close while the
        # open is still awaiting the plugin.
        await harness.close("sid-abandoned", reason="open_abandoned")

        harness.plugin.runtime_config_gate.set()
        await open_task

        assert "sid-abandoned" not in harness.manager.runners
        if isinstance(port, PlacementStagePort):
            assert port.release_calls == ["sid-abandoned"]
            assert port.placement.snapshot()["sessions"] == {}
        # The slot came back, so a replacement is admitted.
        assert (await harness.open("sid-replacement")).ok is True


async def test_a_runtime_close_racing_a_manager_close_still_emits_one_terminal() -> None:
    """Two teardown drivers, one terminal event.

    The window is inside ``runner.close()``: ``cancel_append_tasks()`` is awaited
    *before* the terminal is deferred, so an append task that dies there finds
    the session merely CLOSING with neither ``closed_emitted`` nor
    ``closed_deferred`` set, and emits ``session.closed`` itself. The manager
    decided to emit before any of this and must re-check, or the session ends
    with two terminal events.
    """
    async with Harness.create(max_sessions=1) as harness:
        await harness.open("sid-race")
        await harness.events()
        session = harness.session("sid-race")
        session.bind_stage_request(0, stage0_request_id("sid-race"), fence=session.fence)
        runner = harness.manager.runners["sid-race"]

        async def dying_append() -> bool:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                # What AppendAttempt does when its submit fails mid-teardown.
                await runner._close_from_runtime("runtime_append_task_failed")
                raise
            return True

        task = asyncio.ensure_future(dying_append())
        await asyncio.sleep(0)
        runner.tasks.track_append_task(task, epoch=session.epoch, final=True, response_bound=True)

        await harness.close("sid-race")

        terminal = [
            event for event in await harness.events("sid-race") if isinstance(event, SessionClosed | SessionExpired)
        ]
        assert len(terminal) == 1, terminal


async def test_a_terminal_event_is_emitted_once_even_if_expiry_runs_twice() -> None:
    async with Harness.create() as harness:
        await harness.open("sid-once")
        runner = harness.manager.runners["sid-once"]

        await runner.expire("idle_ttl_expired", emit_expired=True)
        await runner.expire("idle_ttl_expired", emit_expired=True)

        terminal = [
            event for event in await harness.events("sid-once") if isinstance(event, SessionClosed | SessionExpired)
        ]
        assert len(terminal) == 1, terminal


# --------------------------------------------------------------------------- #
# Resume and takeover lifecycle                                               #
# --------------------------------------------------------------------------- #


async def test_resume_inside_the_grace_window_stops_the_reaper_expiring_the_session() -> None:
    """Resuming clears the disconnect deadline, not just the lease generation.

    The reaper decides expiry from ``lease.detached_at``. A resume that bumped
    the generation without clearing it would let the reaper kill a session a
    client had already come back to.
    """
    async with Harness.create(disconnect_grace_s=30.0) as harness:
        await harness.open("sid-grace")
        session = harness.session("sid-grace")
        assert (await harness.touch("sid-grace", DuplexLeaseActivity.DETACH.value)).ok is True
        harness.clock.advance(10.0)

        assert (await harness.resume("sid-grace", expected_lease_generation=0)).ok is True
        assert session.lease.detached_at is None

        # Past the original deadline: the session survives because it is attached.
        harness.clock.advance(25.0)
        assert await harness.manager.reap_expired() == 0
        assert harness.manager.get("sid-grace") is not None


async def test_resume_after_the_grace_window_reports_unknown_session() -> None:
    """Once the reaper has expired a detached session, resume has nothing to attach to."""
    async with Harness.create(disconnect_grace_s=5.0) as harness:
        await harness.open("sid-late")
        assert (await harness.touch("sid-late", DuplexLeaseActivity.DETACH.value)).ok is True
        harness.clock.advance(6.0)
        assert await harness.manager.reap_expired() == 1

        late = await harness.resume("sid-late", expected_lease_generation=0)

        assert late.ok is False
        assert late.error_code == "unknown_session"


async def test_takeover_invalidates_the_generation_the_replaced_client_held() -> None:
    """Two clients cannot both hold the session: the first one's generation goes stale.

    This is the engine half of a websocket takeover — the transport picks the
    winning socket, and the lease generation is what stops the loser from
    resuming behind it.
    """
    async with Harness.create() as harness:
        await harness.open("sid-takeover")
        session = harness.session("sid-takeover")
        assert (await harness.touch("sid-takeover", DuplexLeaseActivity.DETACH.value)).ok is True

        winner = await harness.resume("sid-takeover", expected_lease_generation=0)
        assert winner.ok is True
        assert winner.lease_generation == 1

        # The replaced client still believes it holds generation 0.
        loser = await harness.resume("sid-takeover", expected_lease_generation=0)
        assert loser.ok is False
        assert loser.error_code == "session_resume_conflict"
        assert session.lease_generation == 1

        # The winner can still act on the session it took over.
        assert (await harness.touch("sid-takeover", DuplexLeaseActivity.HEARTBEAT.value)).ok is True


async def test_resume_is_refused_once_a_close_has_begun() -> None:
    async with Harness.create() as harness:
        await harness.open("sid-closing")
        await harness.close("sid-closing")

        resumed = await harness.resume("sid-closing", expected_lease_generation=0)

        assert resumed.ok is False
        assert resumed.error_code == "unknown_session"


async def test_wire_close_of_an_idle_session_still_emits_session_closed() -> None:
    """The protocol smoke shape: open, send nothing, close.

    A session that never bound a stage request has nothing for the reaper to
    clean up, so the terminal event is the only thing the client ever gets
    back for its ``session.close``. Regression guard for a close path that
    only emitted after a cleanup it never performed.
    """
    async with Harness.create(max_sessions=1) as harness:
        await harness.open("sid-idle-close")
        await harness.events()

        harness.command("sid-idle-close", CloseSession(reason="client_close"))
        events: list[DuplexEvent] = []
        for _ in range(200):
            events.extend(await harness.events("sid-idle-close"))
            if events:
                break
            await asyncio.sleep(0.01)

        assert [type(event) for event in events] == [SessionClosed]
        assert events[0].reason == "client_close"
        assert harness.manager.get("sid-idle-close") is None
        assert (await harness.open("sid-idle-replacement")).ok is True


# --------------------------------------------------------------------------- #
# Reaper loop                                                                 #
# --------------------------------------------------------------------------- #


async def test_reaper_loop_waits_between_ticks() -> None:
    """The loop paces itself; it does not spin on the expiry check.

    Ported from the pre-framework ``Orchestrator._duplex_reaper_loop`` tests:
    the loop moved to the session manager with the sessions it reaps.
    """
    manager = object.__new__(DuplexSessionManager)
    calls = 0

    async def reap_expired(now: float | None = None) -> int:
        nonlocal calls
        calls += 1
        return 0

    manager.reap_expired = reap_expired  # type: ignore[method-assign]
    manager.runtime_config = DuplexSessionRuntimeConfig(reaper_interval_s=0.01)
    shutdown = asyncio.Event()

    task = asyncio.create_task(manager.reaper_loop(shutdown))
    await asyncio.sleep(0.035)
    shutdown.set()
    await asyncio.wait_for(task, timeout=5.0)

    assert 2 <= calls <= 5


@pytest.mark.parametrize("first_cleanup_delay", [0.0, 0.05], ids=["immediate", "delayed"])
async def test_reaper_loop_survives_one_cleanup_failure(first_cleanup_delay: float) -> None:
    """A failed expiry sweep is retried on the next tick, not fatal to the loop."""
    recovered = asyncio.Event()
    calls = 0

    manager = object.__new__(DuplexSessionManager)

    async def reap_expired(now: float | None = None) -> int:
        nonlocal calls
        calls += 1
        if calls == 1:
            await asyncio.sleep(first_cleanup_delay)
            raise RuntimeError("transient cleanup failure")
        recovered.set()
        return 0

    manager.reap_expired = reap_expired  # type: ignore[method-assign]
    manager.runtime_config = DuplexSessionRuntimeConfig(reaper_interval_s=0.01)
    shutdown = asyncio.Event()

    task = asyncio.create_task(manager.reaper_loop(shutdown))
    try:
        await asyncio.wait_for(recovered.wait(), timeout=5.0)
        assert calls >= 2
    finally:
        shutdown.set()
        await asyncio.wait_for(task, timeout=5.0)


# --------------------------------------------------------------------------- #
# Cancelled open (#7636 Issue 1)                                              #
# --------------------------------------------------------------------------- #


class _BlockingResultSink(asyncio.Queue):
    """A result sink whose ``put`` parks, so an open can be cancelled after it admitted the session."""

    def __init__(self) -> None:
        super().__init__()
        self.entered = asyncio.Event()
        self.gate = asyncio.Event()

    async def put(self, item: object) -> None:
        self.entered.set()
        await self.gate.wait()
        await super().put(item)


async def test_an_open_cancelled_while_awaiting_the_plugin_frees_the_admission_slot() -> None:
    """``CancelledError`` is not an ``Exception``: the rollback used to be skipped.

    Admission counts ``runners | closing | admitting``, so every open cancelled
    mid-flight (engine teardown, task cancellation) burned one slot for good;
    after ``max_sessions`` of them every new session was refused.
    """
    async with Harness.create(max_sessions=1) as harness:
        harness.plugin.blocked_session_ids.add("blocked")
        config = DuplexSessionConfig(model="fake-model", instructions="blocked")
        open_task = asyncio.create_task(harness.open("sid-cancelled", config))
        await asyncio.wait_for(harness.plugin.runtime_config_started.wait(), timeout=1.0)

        open_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await open_task

        assert harness.manager.get("sid-cancelled") is None
        assert harness.manager.active_count() == 0
        assert harness.result_sink.empty(), "a cancelled open answers nobody"
        assert (await harness.open("sid-replacement")).ok is True


async def test_an_open_cancelled_after_admission_releases_the_runner_and_its_stage_reservation() -> None:
    """The worst landing spot for the cancel: the runner is registered and Stage0 is reserved.

    Both have to be undone, or the runner stays in ``runners`` (one slot gone)
    and the Stage0 request stays reserved in the orchestrator.
    """
    async with Harness.create(max_sessions=1) as harness:
        sink = _BlockingResultSink()
        original_sink = harness.manager._result_sink
        harness.manager._result_sink = sink
        open_task = asyncio.create_task(
            harness.manager.handle(
                OpenDuplexSessionMessage(
                    control_id="open-cancelled",
                    session_id="sid-cancelled",
                    session_config=DuplexSessionConfig(model="fake-model"),
                    output_buffer=DuplexOutputBuffer(max_bytes=2 * 1024 * 1024, max_events=512),
                )
            )
        )
        await asyncio.wait_for(sink.entered.wait(), timeout=1.0)
        assert "sid-cancelled" in harness.manager.runners
        assert "sid-cancelled" in harness.manager._outputs
        assert [context.request_id for context in harness.stage_port.ensure_calls] == [
            stage0_request_id("sid-cancelled")
        ]

        open_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await open_task
        harness.manager._result_sink = original_sink

        assert "sid-cancelled" not in harness.manager.runners
        assert "sid-cancelled" not in harness.manager._outputs
        assert harness.manager.active_count() == 0
        assert harness.stage_port.cleanup_calls == [([stage0_request_id("sid-cancelled")], False)]
        assert stage0_request_id("sid-cancelled") not in harness.manager._request_index
        assert (await harness.open("sid-replacement")).ok is True


@pytest.mark.parametrize("use_placement", [False, True])
async def test_an_open_cancelled_again_during_its_rollback_leaves_the_stage_cleanup_to_the_reaper(
    use_placement,
) -> None:
    """A second cancellation landing in the rollback's awaits must not orphan the Stage0 request.

    The runner, the reservations and the request index are already gone by
    then, so nothing would ever clean the orchestrator's request state up.
    The rollback records the ids as a pending request cleanup before it
    awaits anything, and the reaper's retry finishes the job.
    """
    port = PlacementStagePort() if use_placement else FakeStagePort()
    async with Harness.create(max_sessions=1, stage_port=port) as harness:
        sink = _BlockingResultSink()
        original_sink = harness.manager._result_sink
        harness.manager._result_sink = sink
        open_task = asyncio.create_task(
            harness.manager.handle(
                OpenDuplexSessionMessage(
                    control_id="open-cancelled-twice",
                    session_id="sid-cancelled",
                    session_config=DuplexSessionConfig(model="fake-model"),
                    output_buffer=DuplexOutputBuffer(max_bytes=2 * 1024 * 1024, max_events=512),
                )
            )
        )
        await asyncio.wait_for(sink.entered.wait(), timeout=1.0)
        runner = harness.manager.runners["sid-cancelled"]
        shutdown_started = asyncio.Event()

        async def parked_shutdown() -> None:
            shutdown_started.set()
            await asyncio.Event().wait()

        runner.shutdown = parked_shutdown  # type: ignore[method-assign]

        open_task.cancel()
        await asyncio.wait_for(shutdown_started.wait(), timeout=1.0)
        assert "sid-cancelled" not in harness.manager._outputs
        open_task.cancel()  # lands inside the rollback, before the stage cleanup
        with pytest.raises(asyncio.CancelledError):
            await open_task
        harness.manager._result_sink = original_sink

        assert "sid-cancelled" not in harness.manager.runners
        assert harness.manager.active_count() == 0
        assert harness.stage_port.cleanup_calls == [], "the cleanup await was never reached"
        key = ("sid-cancelled", 0)
        assert key in harness.manager._pending_request_cleanups
        if isinstance(port, PlacementStagePort):
            assert port.release_calls == ["sid-cancelled"]
            assert port.placement.snapshot()["sessions"] == {}

        await harness.manager.reap_expired()
        assert harness.stage_port.cleanup_calls == [([stage0_request_id("sid-cancelled")], False)]
        assert key not in harness.manager._pending_request_cleanups
        if isinstance(port, PlacementStagePort):
            assert port.release_calls == ["sid-cancelled"], "late request cleanup must not release twice"
        assert (await harness.open("sid-replacement")).ok is True


# --------------------------------------------------------------------------- #
# Session replica reservations                                               #
# --------------------------------------------------------------------------- #


async def test_replica_reservation_is_held_before_plugin_await_without_exceeding_capacity() -> None:
    port = PlacementStagePort(replicas=2)
    async with Harness.create(stage_port=port, max_sessions=3) as harness:
        harness.plugin.blocked_session_ids.update({"a", "b"})
        opens = [
            asyncio.create_task(harness.open(sid, DuplexSessionConfig(model="fake-model", instructions=sid)))
            for sid in ("a", "b")
        ]
        # Both opens execute their synchronous admission before parking on the gate.
        await asyncio.sleep(0)
        try:
            assert port.placement.snapshot()["sessions"] == {"a": 0, "b": 3}
            assert harness.manager._admission_count() == 2
            rejected = await harness.open("c")
            assert rejected.error_code == "resource_exhausted"
            assert "replica_capacity_exhausted" in rejected.error_message
            assert port.release_calls == [], "a failed reserve must not release another owner"
        finally:
            harness.plugin.runtime_config_gate.set()
        assert all(result.ok for result in await asyncio.gather(*opens))


async def test_global_cap_is_not_multiplied_by_replica_count() -> None:
    port = PlacementStagePort(replicas=2)
    async with Harness.create(stage_port=port, max_sessions=1) as harness:
        assert (await harness.open("a")).ok
        assert (await harness.open("b")).error_code == "resource_exhausted"
        assert port.reserve_calls == ["a"]
        assert port.rejections == ["global_capacity_exhausted"]
        assert port.placement.snapshot()["sessions"] == {"a": 0}


@pytest.mark.parametrize("limit", [0, 1, 2])
async def test_frontend_budget_is_atomic_without_changing_worker_config(limit) -> None:
    port = PlacementStagePort(replicas=4, capacity=2)
    async with Harness.create(stage_port=port, max_sessions=8, admission_limit=limit) as harness:
        ids = [f"s{index}" for index in range(limit)]
        harness.plugin.blocked_session_ids.update(ids)
        opens = [
            asyncio.create_task(harness.open(sid, DuplexSessionConfig(model="fake-model", instructions=sid)))
            for sid in ids
        ]
        await asyncio.sleep(0)
        try:
            assert harness.manager._admission_count() == limit
            result = await harness.open("overflow")
            assert result.error_code == "resource_exhausted" and result.error_retryable
            assert f"limit={limit}" in result.error_message
            assert port.reserve_calls == ids
            assert harness.manager.runtime_config.max_sessions == 8
            assert harness.manager.runtime_config.worker_max_sessions == 2
        finally:
            harness.plugin.runtime_config_gate.set()
        assert all(result.ok for result in await asyncio.gather(*opens))


async def test_frontend_budget_remains_occupied_until_cleanup_finishes(short_admission_wait) -> None:
    port = PlacementStagePort(replicas=2, capacity=2)
    async with Harness.create(stage_port=port, max_sessions=8, admission_limit=1) as harness:
        assert (await harness.open("a")).ok
        port.cleanup_gate = asyncio.Event()
        closing = asyncio.create_task(harness.close("a"))
        await asyncio.wait_for(port.cleanup_started.wait(), timeout=1)
        try:
            result = await harness.open("b")
            assert result.error_code == "resource_exhausted" and result.error_retryable
            assert port.reserve_calls == ["a"]
        finally:
            port.cleanup_gate.set()
        assert (await closing).ok
        assert (await harness.open("b")).ok


async def test_no_live_group_takes_precedence_while_last_session_is_closing() -> None:
    port = PlacementStagePort()
    async with Harness.create(stage_port=port, max_sessions=1) as harness:
        assert (await harness.open("old")).ok
        port.cleanup_gate = asyncio.Event()
        closing = asyncio.create_task(harness.close("old"))
        await asyncio.wait_for(port.cleanup_started.wait(), timeout=1)
        try:
            port.placement.mark_unavailable(0, 0)
            before = port.placement.snapshot()
            result = await harness.open("new")
            assert result.error_code == "replica_unavailable" and not result.error_retryable
            assert port.rejections == ["replica_unavailable"]
            assert port.reserve_calls == ["old"]
            assert port.placement.snapshot() == before
        finally:
            port.cleanup_gate.set()
            await closing


async def test_duplicate_open_does_not_release_an_inflight_replica_reservation() -> None:
    port = PlacementStagePort()
    async with Harness.create(stage_port=port) as harness:
        harness.plugin.blocked_session_ids.add("blocked")
        first = asyncio.create_task(harness.open("a", DuplexSessionConfig(model="fake-model", instructions="blocked")))
        await asyncio.wait_for(harness.plugin.runtime_config_started.wait(), timeout=1)
        assert (await harness.open("a")).error_code == "session_exists"
        assert port.release_calls == []
        assert port.placement.route("a", 0) == 0
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert port.release_calls == ["a"]
        assert port.placement.snapshot()["sessions"] == {}
        assert (await harness.open("b")).ok


@pytest.mark.parametrize(
    "failure_point",
    ["validation", "runtime", "capabilities", "sampling", "model_state", "stage_request", "start", "result"],
)
async def test_each_open_failure_releases_its_replica_reservation(failure_point, monkeypatch) -> None:
    port = PlacementStagePort()
    async with Harness.create(stage_port=port) as harness:

        def fail(*args, **kwargs):
            raise ValueError("planned open failure")

        async def fail_async(*args, **kwargs):
            fail()

        with monkeypatch.context() as patch:
            if failure_point == "validation":
                patch.setattr(harness.plugin, "validate_client_extra_body", fail)
            elif failure_point == "runtime":
                patch.setattr(harness.plugin, "prepare_runtime_config", fail_async)
            elif failure_point == "capabilities":
                patch.setattr(harness.plugin, "capabilities", fail)
            elif failure_point == "sampling":
                patch.setattr(harness.plugin, "configure_sampling_params", fail)
            elif failure_point == "model_state":
                patch.setattr(harness.plugin, "create_session_state", fail)
            elif failure_point == "stage_request":
                patch.setattr(port, "ensure_request", fail)
            elif failure_point == "start":
                from vllm_omni.engine.duplex.session.runner import DuplexSessionRunner

                patch.setattr(DuplexSessionRunner, "start", fail)
            else:
                put_result = harness.manager._put_result

                async def fail_success_result(message, **kwargs):
                    if kwargs["ok"]:
                        fail()
                    await put_result(message, **kwargs)

                patch.setattr(harness.manager, "_put_result", fail_success_result)
            assert not (await harness.open("failed")).ok
        # Capability validation now precedes reservation entirely.
        assert port.release_calls == ([] if failure_point == "capabilities" else ["failed"])
        assert port.placement.snapshot()["sessions"] == {}
        assert harness.manager.get("failed") is None
        assert (await harness.open("replacement")).ok


async def test_open_cancelled_after_stage0_reservation_releases_replica_capacity() -> None:
    port = PlacementStagePort()
    async with Harness.create(stage_port=port) as harness:
        original_sink = harness.manager._result_sink
        sink = _BlockingResultSink()
        harness.manager._result_sink = sink
        opening = asyncio.create_task(harness.open("cancelled"))
        await asyncio.wait_for(sink.entered.wait(), timeout=1)
        assert port.placement.route("cancelled", 0) == 0
        opening.cancel()
        with pytest.raises(asyncio.CancelledError):
            await opening
        harness.manager._result_sink = original_sink
        assert port.release_calls == ["cancelled"]
        assert port.placement.snapshot()["sessions"] == {}
        assert (await harness.open("replacement")).ok


async def test_replica_capacity_stays_reserved_while_close_cleanup_is_blocked(short_admission_wait) -> None:
    port = PlacementStagePort()
    async with Harness.create(stage_port=port) as harness:
        assert (await harness.open("a")).ok
        port.cleanup_gate = asyncio.Event()
        closing = asyncio.create_task(harness.close("a"))
        await asyncio.wait_for(port.cleanup_started.wait(), timeout=1)
        try:
            assert port.placement.snapshot()["sessions"] == {"a": 0}
            assert (await harness.open("b")).error_code == "resource_exhausted"
            assert port.release_calls == []
        finally:
            port.cleanup_gate.set()
        assert (await closing).ok
        assert (await harness.close("a")).ok
        assert port.release_calls == ["a"]
        assert (await harness.open("b")).ok


async def test_late_rollback_cleanup_cannot_release_a_reopened_sessions_reservation() -> None:
    class GatedCleanupPort(PlacementStagePort):
        def __init__(self) -> None:
            super().__init__()
            self.old_started = asyncio.Event()
            self.old_gate = asyncio.Event()
            self.new_started = asyncio.Event()
            self.new_gate = asyncio.Event()

        async def cleanup(self, request_ids: list[str], *, abort: bool = False) -> None:
            await super().cleanup(request_ids, abort=abort)
            if len(self.cleanup_calls) == 1:
                self.old_started.set()
                await self.old_gate.wait()
            else:
                self.new_started.set()
                await self.new_gate.wait()

    port = GatedCleanupPort()
    async with Harness.create(stage_port=port, max_sessions=1) as harness:
        original_sink = harness.manager._result_sink
        sink = _BlockingResultSink()
        harness.manager._result_sink = sink
        opening = asyncio.create_task(harness.open("reused"))
        await asyncio.wait_for(sink.entered.wait(), timeout=1)
        opening.cancel()
        await asyncio.wait_for(port.old_started.wait(), timeout=1)
        old_cleanup = harness.manager._request_cleanup_tasks[("reused", 0)]
        opening.cancel()  # Leave the shielded cleanup running after rollback returns.
        with pytest.raises(asyncio.CancelledError):
            await opening
        harness.manager._result_sink = original_sink
        assert port.release_calls == ["reused"]

        # Both incarnations use lease generation 0 and identical request IDs.
        assert (await harness.open("reused")).ok
        closing = asyncio.create_task(harness.close("reused"))
        await asyncio.wait_for(port.new_started.wait(), timeout=1)
        new_closing = harness.manager._closing["reused"]
        try:
            port.old_gate.set()
            await asyncio.wait_for(old_cleanup, timeout=1)
            assert harness.manager._closing["reused"] is new_closing
            assert harness.manager._request_index[stage0_request_id("reused")] == "reused"
            assert port.placement.snapshot()["sessions"] == {"reused": 0}
            assert port.release_calls == ["reused"], "old cleanup must not release the new reservation"
        finally:
            port.old_gate.set()
            port.new_gate.set()
        assert (await closing).ok
        assert port.release_calls == ["reused", "reused"]
        assert port.placement.snapshot()["sessions"] == {}


@pytest.mark.parametrize("cleanup_kind", ["close", "expiry", "request_failure"])
async def test_failed_cleanup_holds_replica_capacity_until_reaper_succeeds(cleanup_kind, short_admission_wait) -> None:
    port = PlacementStagePort()
    async with Harness.create(stage_port=port, idle_ttl_s=1) as harness:
        assert (await harness.open("a")).ok
        port.cleanup_failures_remaining = 1
        if cleanup_kind == "close":
            assert (await harness.close("a")).ok
        elif cleanup_kind == "expiry":
            harness.clock.advance(2)
            await harness.manager.reap_expired()
        else:
            harness.manager.close_sessions_for_request_ids([stage0_request_id("a")])
            await _settle()
            await harness.manager.reap_expired()
        assert port.placement.snapshot()["sessions"] == {"a": 0}
        assert port.release_calls == []
        assert (await harness.open("b")).error_code == "resource_exhausted"
        await harness.manager.reap_expired()
        assert port.release_calls == ["a"]
        assert port.placement.snapshot()["sessions"] == {}
        assert (await harness.open("b")).ok


async def test_replica_failure_expires_idle_owner_and_preserves_other_group() -> None:
    port = PlacementStagePort(replicas=2)
    async with Harness.create(stage_port=port) as harness:
        assert (await harness.open("a")).ok
        assert (await harness.open("b")).ok
        await harness.events()
        # No request intersection can find this owner, but its placement remains.
        harness.session("a").release_all_requests()
        affected = port.placement.mark_unavailable(1, 0)
        await harness.manager.fail_sessions(affected, reason="Stage-1 replica-0 died")
        await asyncio.gather(*tuple(harness.manager._dispatched_control_tasks))
        events = await harness.events("a")
        assert [type(event) for event in events] == [ErrorEvent, SessionExpired]
        assert events[0].code == "replica_unavailable"
        assert harness.manager.get("a") is None
        assert harness.manager.get("b") is not None
        assert port.placement.snapshot()["sessions"] == {"b": 3}
        assert port.placement.route("b", 1) == 1
        assert port.release_calls == ["a"]


async def test_failure_inside_append_does_not_await_its_own_cancellation() -> None:
    port = PlacementStagePort()
    async with Harness.create(stage_port=port) as harness:
        assert (await harness.open("a")).ok
        runner = harness.manager.runners["a"]
        returned_from_failure = asyncio.Event()

        async def append_discovering_failure() -> bool:
            affected = port.placement.mark_unavailable(1, 0)
            await harness.manager.fail_sessions(affected, reason="prewarm found a dead replica")
            returned_from_failure.set()
            await asyncio.Event().wait()
            return True

        append = asyncio.create_task(append_discovering_failure())
        runner.tasks.track_append_task(append, epoch=0, final=False, response_bound=False)
        # Keep the deadlock checks bounded while allowing scheduler latency on
        # loaded CI workers.
        await asyncio.wait_for(returned_from_failure.wait(), timeout=5.0)
        await asyncio.wait_for(asyncio.gather(*tuple(harness.manager._dispatched_control_tasks)), timeout=5.0)
        assert append.cancelled()
        assert harness.manager.get("a") is None
        assert port.placement.snapshot()["sessions"] == {}
        assert port.release_calls == ["a"]


async def test_downstream_failure_during_open_rolls_back_before_session_created() -> None:
    port = PlacementStagePort()
    async with Harness.create(stage_port=port) as harness:
        harness.plugin.blocked_session_ids.add("blocked")
        opening = asyncio.create_task(
            harness.open("a", DuplexSessionConfig(model="fake-model", instructions="blocked"))
        )
        await asyncio.wait_for(harness.plugin.runtime_config_started.wait(), timeout=1)
        affected = port.placement.mark_unavailable(1, 0)
        await harness.manager.fail_sessions(affected, reason="downstream failed")
        harness.plugin.runtime_config_gate.set()
        result = await opening
        assert result.error_code == "replica_unavailable"
        assert port.release_calls == ["a"]
        assert port.placement.snapshot()["sessions"] == {}
        assert not any(isinstance(event, SessionCreated) for event in await harness.events("a"))


async def test_resume_and_detach_keep_replica_reservation_until_expiry() -> None:
    port = PlacementStagePort()
    async with Harness.create(stage_port=port, disconnect_grace_s=1) as harness:
        assert (await harness.open("a")).ok
        assert (await harness.touch("a", DuplexLeaseActivity.DETACH.value)).ok
        assert (await harness.resume("a", expected_lease_generation=0)).ok
        assert port.reserve_calls == ["a"]
        assert port.release_calls == []
        assert port.placement.route("a", 0) == 0
        assert (await harness.touch("a", DuplexLeaseActivity.DETACH.value)).ok
        harness.clock.advance(2)
        await harness.manager.reap_expired()
        assert port.release_calls == ["a"]


async def test_shutdown_releases_active_replica_reservations() -> None:
    port = PlacementStagePort(replicas=2)
    harness = Harness.create(stage_port=port)
    assert (await harness.open("a")).ok
    assert (await harness.open("b")).ok
    await harness.manager.shutdown()
    assert port.placement.snapshot()["sessions"] == {}
    assert set(port.release_calls) == {"a", "b"}


# --------------------------------------------------------------------------- #
# Detach fenced on the lease generation                                       #
# --------------------------------------------------------------------------- #


async def test_detach_is_refused_for_a_lease_the_caller_no_longer_holds() -> None:
    """A connection giving up its lease must not start the grace for the lease a later resume owns.

    Resume is a CAS on the lease generation; detach is now fenced the same
    way, so a stale caller (its resume was superseded by another connection's)
    is refused instead of detaching the winner.
    """
    async with Harness.create() as harness:
        await harness.open("sid-fence")
        session = harness.session("sid-fence")
        assert (await harness.resume("sid-fence", expected_lease_generation=0)).ok is True
        assert session.lease_generation == 1

        stale = await harness.touch("sid-fence", "detach", expected_lease_generation=0)
        assert stale.ok is False
        assert stale.error_code == "session_resume_conflict"
        assert session.lease.detached_at is None, "the current lease is untouched"

        current = await harness.touch("sid-fence", "detach", expected_lease_generation=1)
        assert current.ok is True
        assert session.lease.detached_at is not None

        # An unfenced detach keeps its meaning: whatever generation is current.
        assert (await harness.resume("sid-fence", expected_lease_generation=1)).ok is True
        assert (await harness.touch("sid-fence", "detach")).ok is True
        assert session.lease.detached_at is not None


# --------------------------------------------------------------------------- #
# Cancellation waits                                                          #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("response_bound", [False, True])
async def test_completed_append_does_not_hold_response_gate(response_bound: bool) -> None:
    tasks = DuplexSessionTasks()

    async def append() -> bool:
        return True

    task = asyncio.create_task(append())
    tasks.track_append_task(task, epoch=0, final=True, response_bound=response_bound)
    tasks.append_tail = task
    try:
        assert tasks.has_response_bound_append_tasks() is response_bound
        # The append runs before this coroutine resumes, but its done callback
        # is queued for the following loop iteration. Barge-in can see this
        # same window when prompt preparation finishes alongside VAD scoring.
        await asyncio.sleep(0)
        assert task.done()
        assert task in tasks.append_tasks
        assert not tasks.has_response_bound_append_tasks()
        await tasks.cancel_append_tasks()
        assert not tasks.has_response_bound_append_tasks()
    finally:
        await asyncio.gather(task, return_exceptions=True)


async def test_cancel_append_tasks_absorbs_a_task_that_outlives_the_wait() -> None:
    """The wait after cancelling is allowed to time out; that is not an error.

    On Python 3.10 the timeout arrives as ``asyncio.TimeoutError``, which is a
    different class from the builtin ``TimeoutError`` until 3.11.
    """

    async def outlives_the_first_cancel() -> bool:
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            await asyncio.sleep(1)
            raise
        return True

    tasks = DuplexSessionTasks()
    task = asyncio.create_task(outlives_the_first_cancel())
    await asyncio.sleep(0)
    tasks.track_append_task(task, epoch=0, final=False, response_bound=False)
    tasks.append_tail = task

    assert await tasks.cancel_append_tasks(timeout_s=0.05) is True
    assert tasks.append_tail is None
    await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=5.0)


async def test_a_resume_replayed_under_its_control_id_reports_the_generation_it_produced() -> None:
    """The client side of an abandoned resume: it lost the answer and asks again with the same id."""
    async with Harness.create() as harness:
        await harness.open("sid-replay")
        session = harness.session("sid-replay")
        first = await harness.resume("sid-replay", expected_lease_generation=0, control_id="rpc-a")
        assert first.ok is True and first.lease_generation == 1

        replay = await harness.resume("sid-replay", expected_lease_generation=0, control_id="rpc-a")
        assert replay.ok is True
        assert replay.lease_generation == 1
        assert session.lease_generation == 1, "a replay does not resume again"

        other = await harness.resume("sid-replay", expected_lease_generation=0, control_id="rpc-b")
        assert other.ok is False and other.error_code == "session_resume_conflict"


async def test_output_overflow_closes_only_its_session_and_releases_capacity(mocker) -> None:
    async with Harness.create(max_sessions=2, max_pending_output_events_per_session=8) as harness:
        assert (await harness.open("slow")).ok
        assert (await harness.open("normal")).ok
        await harness.events()
        assert not harness.manager.runners["slow"].run.closing
        assert not harness.manager.runners["normal"].run.closing
        slow = harness.session("slow")
        normal = harness.session("normal")
        slow_response = await harness.begin_output_response("slow")
        normal_response = normal.begin_response()
        request_id = stage0_request_id("slow")
        slow.bind_request(request_id)
        slow.mark_audio_sent(1000)
        slow.acknowledge_playback(500, 500)
        close_stream = mocker.spy(harness.plugin.data_plane, "close_stream")

        for _ in range(5):
            harness.manager.runners["slow"].emit(
                {
                    "type": "response.output_audio.delta",
                    "response_id": slow_response,
                    "audio": "AAAAAA==",
                    "format": "pcm16",
                }
            )
        harness.manager.emit(normal, [AudioDelta(response_id=normal_response, delta="CCCC")])
        await asyncio.wait_for(asyncio.gather(*tuple(harness.manager._dispatched_control_tasks)), timeout=2.0)

        events = await harness.events()
        failed = [event for event in events if event.session_id == "slow"]
        # Queued transcript deltas remain ordered; stale audio and the failed
        # response's undelivered completion markers are discarded.
        assert [type(event) for event in failed] == [TranscriptDelta] * 4 + [ErrorEvent, ResponseDone, SessionClosed]
        assert failed[-3].code == "output_backpressure"
        done = failed[-2]
        assert isinstance(done, ResponseDone)
        assert done.response_id == slow_response and done.status == "failed"
        metadata = done.response["metadata"]
        assert isinstance(metadata, dict) and metadata["committed"] is False
        assert failed[-1].reason == "output_backpressure"
        assert slow.history == ()
        assert slow.active_response_id is None
        assert harness.stage_port.abort_calls == [[request_id]]
        close_stream.assert_called_once_with(request_id)
        delivered = [event for event in events if event.session_id == "normal"]
        assert len(delivered) == 1 and isinstance(delivered[0], AudioDelta)
        assert delivered[0].response_id == normal_response and delivered[0].delta == "CCCC"
        assert harness.manager.get("slow") is None
        assert harness.manager.get("normal") is normal
        assert harness.manager.active_count() == 1
        assert (await harness.open("replacement")).ok


@pytest.mark.parametrize(
    "capacity,end_before_emit,expected_status,closed",
    [
        (8, True, "failed", True),
        (8, False, "failed", True),
        (14, True, "completed", True),
        (64, True, "completed", False),
    ],
    ids=["already-ended-overflow", "active-overflow", "overflow-after-ending", "sufficient-capacity"],
)
async def test_completion_projection_retains_exactly_one_response_done(
    capacity: int, end_before_emit: bool, expected_status: str, closed: bool
) -> None:
    async with Harness.create(max_pending_output_events_per_session=capacity) as harness:
        assert (await harness.open("completion")).ok
        await harness.events()
        response_id = await harness.begin_output_response("completion")
        runner = harness.manager.runners["completion"]
        for _ in range(4):
            runner.emit(
                {
                    "type": "response.output_audio.delta",
                    "response_id": response_id,
                    "audio": "AAAAAA==",
                    "format": "pcm16",
                }
            )
        assert harness.outputs["completion"].pending_events == 8
        runner.session.mark_audio_sent(1000)
        runner.session.acknowledge_playback(500, 500)
        if end_before_emit:
            message = runner.session.end_response(commit_text=True)
            assert message == {"role": "assistant", "content": "abcde"}
            runner.session.register_history_item(f"item_{response_id}", message)
            assert runner.session.history == (message,)

        runner.emit(
            {"type": "response.done", "response_id": response_id, "status": "completed", "committed": end_before_emit}
        )
        await asyncio.wait_for(asyncio.gather(*tuple(harness.manager._dispatched_control_tasks)), timeout=2.0)

        events = await harness.events()
        endings = [event for event in events if isinstance(event, ResponseDone)]
        assert len(endings) == 1
        assert endings[0].response_id == response_id and endings[0].status == expected_status
        metadata = endings[0].response["metadata"]
        assert isinstance(metadata, dict) and metadata["committed"] is (expected_status == "completed")
        assert any(isinstance(event, SessionClosed) for event in events) is closed
        if expected_status == "failed":
            assert [type(event) for event in events] == [TranscriptDelta] * 4 + [
                ErrorEvent,
                ResponseDone,
                SessionClosed,
            ]
            assert endings[0].response["status_details"] == {"type": "failed", "reason": "output_backpressure"}
            assert runner.session.history == ()
        else:
            assert [type(event) for event in events[:8]] == [AudioDelta, TranscriptDelta] * 4
            assert runner.session.history == ({"role": "assistant", "content": "abcde"},)
            if closed:
                # The ending was accepted; overflowing on rate_limits.updated
                # must not replace it, emit a second ending or undo its history.
                assert [type(event) for event in events[-3:]] == [ResponseDone, ErrorEvent, SessionClosed]
                assert events[-3] is endings[0]
            else:
                assert not any(isinstance(event, ErrorEvent) for event in events)
                assert events[-2] is endings[0]
                assert events[-1].type == "rate_limits.updated"


def test_sampling_cache_checks_later_stages_after_ambiguous_equality() -> None:
    import torch

    from vllm_omni.engine.duplex.session.manager import _sampling_defaults_match

    first = torch.tensor([1, 2])
    assert not _sampling_defaults_match((first, 3), (first.clone(), 4))


def test_sampling_cache_honors_native_clone_and_detaches_default_signature() -> None:
    from vllm_omni.engine.duplex.session.manager import (
        _clone_sampling_param,
        _mutable_sampling_fields,
        _sampling_default_snapshot,
        _sampling_defaults_match,
    )

    class TokenList(list):
        pass

    params = SamplingParams(stop_token_ids=[2])
    params.stop_token_ids = TokenList([2])
    cloned = _clone_sampling_param(params, _mutable_sampling_fields(params))
    assert type(cloned.stop_token_ids) is type(params.clone().stop_token_ids)
    cloned.stop_token_ids.append(3)
    assert params.stop_token_ids == [2]

    params.temperature = 0.003
    assert _clone_sampling_param(params).temperature == params.clone().temperature
    params.extra_marker = ["cached"]
    cloned = _clone_sampling_param(params, _mutable_sampling_fields(params))
    assert cloned.__dict__ == params.clone().__dict__

    shallow = SamplingParams(skip_clone=True, stop_token_ids=[3])
    snapshot = (_sampling_default_snapshot(shallow),)
    assert _sampling_defaults_match(snapshot, (shallow,))
    shallow.stop_token_ids.append(4)
    assert not _sampling_defaults_match(snapshot, (shallow,))

    plugin_params = SamplingParams(extra_args={"enabled": True}, allowed_token_ids=[1])
    snapshot = (_sampling_default_snapshot(plugin_params),)
    plugin_params.extra_args["enabled"] = 1
    assert not _sampling_defaults_match(snapshot, (plugin_params,))
    plugin_params.extra_args["enabled"] = True
    plugin_params.allowed_token_ids.append(2)
    assert not _sampling_defaults_match(snapshot, (plugin_params,))

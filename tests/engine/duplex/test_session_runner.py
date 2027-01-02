# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Engine-resident session runner scenarios (the old serving handler tests, re-homed).

The runner is driven exactly the way ``DuplexOrchestrator`` drives it: typed
commands go through ``DuplexSessionManager.dispatch``, stage outputs are pushed
with ``runner.on_stage_output`` and everything the session says is read back
from the session's output buffer as typed events. The stage port is a recording
fake; the model plugin is the real MiniCPM-o 4.5 one so append planning and
output projection are exercised end to end.
"""

from __future__ import annotations

import asyncio
import base64
import io
import struct
import wave
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from vllm.sampling_params import SamplingParams

from tests.engine.duplex.test_playback_finalization import _assert_released
from vllm_omni.config.stage_config import DuplexSessionRuntimeConfig
from vllm_omni.engine.duplex import commands
from vllm_omni.engine.duplex.commands import DuplexCommand
from vllm_omni.engine.duplex.config import DuplexSessionConfig, DuplexSessionState
from vllm_omni.engine.duplex.contracts import (
    DuplexFence,
    DuplexOutputContext,
    DuplexRequestIdentity,
    DuplexStagePort,
    DuplexStageRequestContext,
    DuplexStageSubmission,
    DuplexStageSubmissionResult,
    duplex_resource_request_id,
    duplex_turn_id_from_request_id,
)
from vllm_omni.engine.duplex.delivery import DuplexOutputBuffer
from vllm_omni.engine.duplex.events import AudioDelta, DuplexEvent
from vllm_omni.engine.duplex.messages import (
    CloseDuplexSessionMessage,
    DuplexControlResultMessage,
    DuplexSessionCommandMessage,
    DuplexSessionEventMessage,
    OpenDuplexSessionMessage,
)
from vllm_omni.engine.duplex.plugin import DuplexModelPlugin
from vllm_omni.engine.duplex.session.emitter import SessionEmitter
from vllm_omni.engine.duplex.session.engine_session import RESPONSE_REQUEST_MEASUREMENT_ORIGIN
from vllm_omni.engine.duplex.session.manager import DuplexSessionManager
from vllm_omni.engine.duplex.session.runner import DuplexSessionRunner
from vllm_omni.entrypoints.duplex.realtime_input import RealtimeEnvelope
from vllm_omni.metrics.stats import OrchestratorAggregator, StageRequestStats, StageStats
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.plugin import MiniCPMO45DuplexPlugin

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

SESSION_ID = "duplex-test"
LISTEN_TOKEN_ID = 7


# --------------------------------------------------------------------------- #
# Fakes                                                                       #
# --------------------------------------------------------------------------- #


class AbortOnCancelPlugin(MiniCPMO45DuplexPlugin):
    """Exercise the shared epoch-cancellation contract with MiniCPM projection.

    Resident MiniCPM interruption has its own real-plugin scenarios in
    ``test_resident_interruption.py``.
    """

    def interruption_payload(self) -> None:
        return None


class RecordingStagePort(DuplexStagePort):
    """Records what the runner asks of the orchestrator; never talks to a stage."""

    def __init__(self, *, stage_count: int = 2) -> None:
        self._stage_count = stage_count
        self.ensured: list[DuplexStageRequestContext] = []
        self.submissions: list[DuplexStageSubmission] = []
        self.first_submission = asyncio.Event()
        self.cleanups: list[tuple[list[str], bool]] = []
        self.aborts: list[list[str]] = []
        self.abort_started = asyncio.Event()
        self.abort_gate: asyncio.Event | None = None
        self.fail_submit: Exception | None = None
        #: When set, ``submit`` parks on it after signalling ``submit_started``.
        self.submit_gate: asyncio.Event | None = None
        self.submit_started = asyncio.Event()
        self.cleanup_failures_remaining = 0

    @property
    def stage_count(self) -> int:
        return self._stage_count

    def sampling_defaults(self) -> tuple[object, ...]:
        return tuple(SamplingParams(max_tokens=8) for _ in range(self._stage_count))

    def ensure_request(self, context: DuplexStageRequestContext) -> None:
        self.ensured.append(context)

    async def submit(self, submission: DuplexStageSubmission) -> DuplexStageSubmissionResult:
        if self.fail_submit is not None:
            raise self.fail_submit
        if self.submit_gate is not None:
            self.submit_started.set()
            await self.submit_gate.wait()
        self.submissions.append(submission)
        self.first_submission.set()
        return DuplexStageSubmissionResult(
            request_id=submission.context.request_id,
            stage_id=submission.context.stage_id,
            replica_id=0,
        )

    async def cleanup(self, request_ids: list[str], *, abort: bool = False) -> None:
        self.cleanups.append((list(request_ids), abort))
        if self.cleanup_failures_remaining:
            self.cleanup_failures_remaining -= 1
            raise RuntimeError("transient cleanup failure")

    async def abort_requests(self, request_ids: list[str]) -> None:
        self.aborts.append(list(request_ids))
        self.abort_started.set()
        if self.abort_gate is not None:
            await self.abort_gate.wait()


def _fake_encode_audio(audio: object, sample_rate_hz: int, response_format: str, speed: float | None) -> str | None:
    del sample_rate_hz, response_format, speed
    if audio is None:
        return None
    samples = int(np.asarray(audio, dtype=np.float32).size)
    return f"wav-{samples}" if samples > 0 else None


class _NoNativeTurnPolicyPlugin(MiniCPMO45DuplexPlugin):
    """Same plugin with ``supports_model_native_turn_policy`` off from open.

    Session setup itself sees the flag down, so a runner that ever caches the
    capability at open time cannot make the dropped-flag tests pass for the
    wrong reason.
    """

    def capabilities(self, *, max_sessions: int):
        return replace(
            super().capabilities(max_sessions=max_sessions),
            supports_model_native_turn_policy=False,
        )


@dataclass
class Harness:
    manager: DuplexSessionManager
    port: RecordingStagePort
    output: asyncio.Queue[Any]
    output_buffer: DuplexOutputBuffer
    results: asyncio.Queue[Any]
    runner: DuplexSessionRunner
    events: list[DuplexEvent] = field(default_factory=list)

    @property
    def session(self):
        return self.runner.session

    def submit(self, command: DuplexCommand) -> None:
        self.manager.dispatch(DuplexSessionCommandMessage(session_id=SESSION_ID, command=command))

    async def settle(self, *, idle_s: float = 0.05, timeout_s: float = 3.0) -> list[DuplexEvent]:
        """Run the loop until the runner mailbox and append tasks are quiet; return new events."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_s
        quiet_since: float | None = None
        collected: list[DuplexEvent] = []
        while True:
            drained = False
            while self.output_buffer.pending_events:
                event = await self.output_buffer.get()
                assert event is not None
                if self.output_buffer.is_valid(event):
                    collected.append(event)
                drained = True
            while not self.output.empty():
                message = self.output.get_nowait()
                if isinstance(message, DuplexSessionEventMessage):
                    collected.append(message.event)
                    drained = True
            busy = (
                drained
                or not self.runner._mailbox.empty()
                or self.runner._pending_input_appends > 0
                or any(not task.done() for task in self.runner.tasks.append_tasks)
                or any(not task.done() for task in self.runner._background_tasks)
            )
            now = loop.time()
            if busy:
                quiet_since = None
            elif quiet_since is None:
                quiet_since = now
            elif now - quiet_since >= idle_s:
                break
            if now >= deadline:
                break
            await asyncio.sleep(0.005)
        self.events.extend(collected)
        return collected

    async def run(self, command: DuplexCommand) -> list[DuplexEvent]:
        self.submit(command)
        return await self.settle()

    def deliver(
        self,
        output: SimpleNamespace,
        *,
        stage_id: int = 1,
        segment_finished: bool = False,
        segment_output_metadata: dict[str, Any] | None = None,
        segment_token_ids: Sequence[int] = (),
        epoch: int | None = None,
        metrics: Any = None,
        stage_work: Sequence[tuple[int, int, int, int, int]] = (),
        output_chunk: tuple[int, int] | None = None,
        model_turn_id: int | None = None,
        capture_payload: bytes | None = None,
        segment_unit_bearing: bool = True,
    ) -> bool:
        session = self.session
        fence = session.fence if epoch is None else session.fence.__class__(SESSION_ID, epoch=epoch)
        identity = DuplexRequestIdentity(session_id=SESSION_ID, fence=fence)
        final_stage_id = self.port.stage_count - 1
        request_id = getattr(output, "request_id", None)
        if not isinstance(request_id, str):
            raise AssertionError("stage output is missing request_id")
        if capture_payload is not None or (segment_unit_bearing and session.config.action_capture):
            # The orchestrator queues a capture step ahead of the step's ordinary output.
            self.runner.submit_capture_step(
                stage_id,
                request_id,
                DuplexOutputContext(
                    identity=identity,
                    final_stage_id=final_stage_id,
                    segment_finished=segment_finished,
                    segment_capture_payload=capture_payload,
                    segment_unit_bearing=segment_unit_bearing,
                ),
            )
        context = DuplexOutputContext(
            identity=identity,
            final_stage_id=final_stage_id,
            segment_finished=segment_finished,
            segment_token_ids=tuple(segment_token_ids),
            segment_output_metadata=dict(segment_output_metadata or {}),
            perf_chunks={(row[1], row[2]) for row in stage_work} | ({output_chunk} if output_chunk else set()),
            model_turn_id=model_turn_id,
        )
        # The orchestrator hands spans over with the raw output, before the session output.
        self.runner.on_stage_work(stage_work)
        return self.runner.on_stage_output(stage_id, output, metrics, request_id=request_id, context=context)

    async def deliver_and_settle(self, output: SimpleNamespace, **kwargs: Any) -> list[DuplexEvent]:
        self.deliver(output, **kwargs)
        return await self.settle()

    def stage0_request_id(self, epoch: int | None = None) -> str:
        fence = self.session.fence if epoch is None else self.session.fence.__class__(SESSION_ID, epoch=epoch)
        return duplex_resource_request_id(fence, "stage0")


async def open_harness(
    *,
    auto_response: bool = True,
    modalities: Sequence[str] = ("text",),
    extra_body: dict[str, object] | None = None,
    runtime_config: DuplexSessionRuntimeConfig | None = None,
    stage_count: int = 2,
    clock: Any = None,
    log_stats: bool = False,
    plugin: DuplexModelPlugin | None = None,
    model: str = "openbmb/MiniCPM-o-4_5",
    action_capture: bool = False,
    seed: int | None = None,
) -> Harness:
    if plugin is None:
        plugin = AbortOnCancelPlugin(_fake_encode_audio)
    port = RecordingStagePort(stage_count=stage_count)
    output: asyncio.Queue[Any] = asyncio.Queue()
    results: asyncio.Queue[Any] = asyncio.Queue()
    limits = runtime_config or DuplexSessionRuntimeConfig()
    output_buffer = DuplexOutputBuffer(
        max_bytes=limits.max_pending_output_bytes_per_session,
        max_events=limits.max_pending_output_events_per_session,
    )
    manager = DuplexSessionManager(
        plugin=plugin,
        stage_port=port,
        output_sink=output,
        result_sink=results,
        runtime_config=limits,
        model_config=None,
        log_stats=log_stats,
        clock=clock,
    )
    body: dict[str, object] = {"auto_response": auto_response, **(extra_body or {})}
    config = DuplexSessionConfig(
        model=model,
        modalities=list(modalities),
        instructions="You are a concise assistant.",
        extra_body=body,
        action_capture=action_capture,
        seed=seed,
    )
    await manager.handle(
        OpenDuplexSessionMessage(
            control_id="c-open", session_id=SESSION_ID, session_config=config, output_buffer=output_buffer
        )
    )
    result = await asyncio.wait_for(results.get(), timeout=2.0)
    assert isinstance(result, DuplexControlResultMessage) and result.ok, result
    harness = Harness(
        manager=manager,
        port=port,
        output=output,
        output_buffer=output_buffer,
        results=results,
        runner=manager.runners[SESSION_ID],
    )
    await harness.settle()
    return harness


async def close_harness(harness: Harness) -> None:
    await harness.manager.shutdown()


# --------------------------------------------------------------------------- #
# Session stats (RFC #8325)                                                   #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_session_stats_get_is_refused_when_the_deployment_does_not_collect() -> None:
    h = await open_harness()
    try:
        assert h.session.perf is None
        assert h.session.capabilities.supports_session_stats is False
        events = await h.run(commands.GetSessionStats(event_id="evt_stats"))
        assert types(events) == ["error"]
        assert events[0].code == "session_stats_disabled"
        assert events[0].related_event_id == "evt_stats"
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_session_stats_report_each_chunks_stage_work_and_audio_by_turn() -> None:
    from vllm_omni.benchmarks.duplex_session_metrics import session_stats_turn_metrics

    h = await open_harness(runtime_config=DuplexSessionRuntimeConfig(collect_stats=True))
    try:
        ledger = h.session.perf
        assert ledger is not None
        assert h.session.capabilities.supports_session_stats is True
        await h.run(append_audio())
        # The append carries its chunk id so every stage can time its steps.
        assert h.port.submissions[0].prompt["model_intermediate_buffer"]["duplex"]["perf_chunk"] == [0, 1]

        before = await h.run(commands.GetSessionStats(event_id="evt_before"))
        assert types(before) == ["session.stats"]
        (turn,) = before[0].stats["turns"]
        (chunk,) = turn["chunks"]
        assert (turn["status"], chunk["seq"], chunk["complete"]) == ("open", 1, False)
        assert chunk["done_ns"] is None
        assert session_stats_turn_metrics(turn) == {"final": False, "epoch": 0, "turn_id": 0}

        start = ledger.opened_at_ns + chunk["submitted_ns"]
        ms = 1_000_000
        request_id = h.stage0_request_id()
        stage_work = ((0, 0, 1, start + 10 * ms, 50 * ms), (1, 0, 1, start + 40 * ms, 100 * ms))
        await h.deliver_and_settle(tts_output(request_id, samples=24000, text="hello"), stage_work=stage_work)
        events = await h.deliver_and_settle(tts_output(request_id, samples=24000, text="hello", turn_end=True))
        done = find(events, "response.done")

        reply = await h.run(commands.GetSessionStats(event_id="evt_after"))
        assert types(reply) == ["session.stats"]
        assert reply[0].request_event_id == "evt_after"
        stats = reply[0].stats
        assert [stage["stage_id"] for stage in stats["stages"]] == [0, 1]
        (turn,) = stats["turns"]
        assert (turn["epoch"], turn["turn_id"], turn["status"]) == (0, 0, "done")
        assert turn["response_ids"] == [done.response_id]
        (chunk,) = turn["chunks"]
        assert chunk["complete"] is True and chunk["done_ns"] >= chunk["submitted_ns"]
        assert chunk["stage_work"] == [
            {"stage_id": 0, "spans": [[chunk["submitted_ns"] + 10 * ms, 50 * ms]]},
            {"stage_id": 1, "spans": [[chunk["submitted_ns"] + 40 * ms, 100 * ms]]},
        ]
        assert sum(piece["duration_ms"] for piece in turn["audio"]) == 1000
        assert all(piece["response_id"] == done.response_id for piece in turn["audio"])

        metrics = session_stats_turn_metrics(turn)
        assert metrics["final"] is True
        # Stage spans overlap from 40 ms to 60 ms: the union is 130 ms, not 150 ms.
        assert metrics["generation_ms"] == 130.0
        assert metrics["busy_rtf"] == 0.13
        assert metrics["stall_ratio"] == pytest.approx(metrics["stall_ms"] / 1000.0)
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_an_output_without_spans_still_marks_its_chunk_handled() -> None:
    h = await open_harness(runtime_config=DuplexSessionRuntimeConfig(collect_stats=True))
    try:
        ledger = h.session.perf
        assert ledger is not None
        await h.run(append_audio())
        start = ledger.opened_at_ns + ledger.snapshot()["turns"][0]["chunks"][0]["submitted_ns"]
        request_id = h.stage0_request_id()
        # The step's spans left with an earlier output; the audio output carries none.
        h.deliver(listen_output(request_id), stage_id=0, stage_work=((0, 0, 1, start, 1),), output_chunk=(0, 1))
        first = ledger._chunk(0, 1)[1].handled_ns
        await h.deliver_and_settle(tts_output(request_id, samples=24000, text="hi"), output_chunk=(0, 1))
        assert ledger._chunk(0, 1)[1].handled_ns > first
    finally:
        await close_harness(h)


def test_output_context_keeps_an_immutable_snapshot_of_the_segment_metadata() -> None:
    metadata = {"meta.listen_token_id": 1}
    context = DuplexOutputContext(
        identity=DuplexRequestIdentity(session_id=SESSION_ID, fence=DuplexFence(SESSION_ID)),
        final_stage_id=1,
        segment_finished=False,
        segment_output_metadata=metadata,
        perf_chunks={(0, 1)},
    )
    metadata["meta.listen_token_id"] = 2
    assert context.segment_output_metadata["meta.listen_token_id"] == 1
    with pytest.raises(TypeError):
        context.segment_output_metadata["meta.listen_token_id"] = 3  # type: ignore[index]
    assert context.perf_chunks == frozenset({(0, 1)})


@pytest.mark.asyncio
async def test_spans_reported_while_the_append_submit_awaits_are_kept() -> None:
    h = await open_harness(runtime_config=DuplexSessionRuntimeConfig(collect_stats=True))
    try:
        ledger = h.session.perf
        assert ledger is not None
        submit = h.port.submit

        async def submit_and_report(submission: DuplexStageSubmission) -> DuplexStageSubmissionResult:
            # A live resumable request steps on the update before submit returns.
            h.runner.on_stage_work([(0, 0, 1, ledger.now_ns(), 1_000_000)])
            return await submit(submission)

        h.port.submit = submit_and_report  # type: ignore[method-assign]
        await h.run(append_audio())
        (turn,) = ledger.snapshot()["turns"]
        assert [work["stage_id"] for work in turn["chunks"][0]["stage_work"]] == [0]
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_a_failed_append_submit_leaves_no_chunk_behind() -> None:
    h = await open_harness(runtime_config=DuplexSessionRuntimeConfig(collect_stats=True))
    try:
        assert h.session.perf is not None
        h.port.fail_submit = RuntimeError("stage down")
        await h.run(append_audio())
        assert h.session.perf.snapshot()["turns"] == []
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_a_retried_append_does_not_take_the_failed_submits_spans() -> None:
    h = await open_harness(runtime_config=DuplexSessionRuntimeConfig(collect_stats=True))
    try:
        ledger = h.session.perf
        assert ledger is not None
        h.port.fail_submit = RuntimeError("stage down")
        await h.run(append_audio())
        h.port.fail_submit = None
        await h.run(append_audio())
        retry = h.port.submissions[-1].prompt["model_intermediate_buffer"]["duplex"]["perf_chunk"]
        assert retry != [0, 1]
        # A late span of the failed submit still carries the old id.
        h.runner.on_stage_work([(0, 0, 1, ledger.now_ns(), 1_000_000)])
        (turn,) = ledger.snapshot()["turns"]
        # The retry drains both the rolled-back audio and the fresh unit;
        # neither may inherit the failed submission's stage work.
        assert [(chunk["seq"], chunk["stage_work"]) for chunk in turn["chunks"]] == [(1, []), (2, [])]
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_session_stats_get_is_still_answered_while_the_session_closes() -> None:
    h = await open_harness(runtime_config=DuplexSessionRuntimeConfig(collect_stats=True))
    try:
        await h.run(append_audio())
        # Queued before the close began (later ones get ``session_closed`` at admission).
        h.runner.run.closing = True
        h.runner.submit(commands.GetSessionStats(event_id="evt_closing"))
        events = await h.settle()
        assert types(events) == ["session.stats"]
        assert events[0].request_event_id == "evt_closing"
    finally:
        h.runner.run.closing = False
        await close_harness(h)


@pytest.mark.asyncio
async def test_session_stats_mark_barge_in_turns_cancelled() -> None:
    h = await open_harness(runtime_config=DuplexSessionRuntimeConfig(collect_stats=True))
    try:
        await h.run(append_audio())
        assert h.session.perf is not None
        h.session.barge_in()
        (turn,) = h.session.perf.snapshot()["turns"]
        # No abort-completion signal: a cancelled turn reports raw data but never numbers.
        assert (turn["epoch"], turn["status"], turn["final"]) == (0, "cancelled", False)
        assert turn["chunks"][0]["complete"] is False
    finally:
        await close_harness(h)


# --------------------------------------------------------------------------- #
# Payload / output builders                                                   #
# --------------------------------------------------------------------------- #


def pcm_f32(samples: int, *, value: float = 0.05) -> bytes:
    return struct.pack(f"<{samples}f", *([value] * samples))


@pytest.fixture
def reference_audio_uri() -> str:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(bytes(16000 * 2))
    return "data:audio/wav;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def append_audio(
    samples: int = 16000,
    *,
    value: float = 0.05,
    is_speech: bool | None = True,
    event_id: str | None = None,
    audio_format: str = "pcm_f32le",
) -> commands.AppendAudio:
    """A client append. ``audio_format="pcm16"`` is one the runner still converts (off-loop)."""
    if audio_format == "pcm16":
        audio = struct.pack(f"<{samples}h", *([round(value * 32767)] * samples))
    else:
        audio = pcm_f32(samples, value=value)
    return commands.AppendAudio(
        audio=audio,
        format=audio_format,
        sample_rate_hz=16000,
        is_speech=is_speech,
        event_id=event_id,
    )


def stage_stats(
    *,
    stage_id: int,
    request_id: str,
    num_tokens_out: int,
    itls_ms: list[float] | None = None,
) -> StageRequestStats:
    """The per-request stats the orchestrator hands to the runner with an output."""
    return StageRequestStats(
        batch_id=0,
        batch_size=1,
        num_tokens_in=7,
        num_tokens_out=num_tokens_out,
        stage_gen_time_ms=120.0,
        rx_transfer_bytes=0,
        rx_decode_time_ms=0.0,
        rx_in_flight_time_ms=0.0,
        stage_stats=StageStats(),
        stage_id=stage_id,
        request_id=request_id,
        final_output_type="text",
        vllm_itls_ms=list(itls_ms or []),
    )


def tts_output(
    request_id: str,
    *,
    samples: int = 24000,
    finished: bool = False,
    text: str = "hello",
    tts_is_last_chunk: bool = False,
    turn_end: bool = False,
    turn_id: int = 0,
    epoch: int = 0,
) -> SimpleNamespace:
    """A Stage1 (TTS) output the way the orchestrator hands it to the runner."""
    return SimpleNamespace(
        request_id=request_id,
        finished=finished,
        outputs=[SimpleNamespace(text=text, token_ids=[], multimodal_output={})],
        multimodal_output={
            "audio": np.zeros(samples, dtype=np.float32),
            "sr": 24000,
            "meta.tts_is_last_chunk": np.array([int(tts_is_last_chunk)], dtype=np.int32),
            "meta.turn_end": np.array([int(turn_end)], dtype=np.int32),
            "meta.duplex_turn_id": np.array([turn_id], dtype=np.int32),
            "meta.duplex_epoch": np.array([epoch], dtype=np.int32),
        },
    )


def listen_output(request_id: str) -> SimpleNamespace:
    """A finished Stage0 segment that ends with the listen token."""
    return SimpleNamespace(
        request_id=request_id,
        finished=True,
        outputs=[
            SimpleNamespace(
                text="",
                token_ids=[11, 12, LISTEN_TOKEN_ID],
                stop_reason=LISTEN_TOKEN_ID,
                multimodal_output={},
            )
        ],
        multimodal_output={"meta.listen_token_id": LISTEN_TOKEN_ID},
    )


def _is_silence_unit(submission: DuplexStageSubmission) -> bool:
    """A continuation unit: the only append whose audio is all zeros."""
    payload = submission.prompt["model_intermediate_buffer"]["duplex"]["payload"]
    return set(base64.b64decode(payload["audio"])) == {0}


def types(events: Sequence[DuplexEvent]) -> list[str]:
    return [event.type for event in events]


def find(events: Sequence[DuplexEvent], wire_type: str) -> DuplexEvent:
    for event in events:
        if event.type == wire_type:
            return event
    raise AssertionError(f"no {wire_type!r} in {types(events)}")


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


# --------------------------------------------------------------------------- #
# Session lifecycle                                                           #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
@pytest.mark.parametrize("camera_update", [False, True])
async def test_aura_asr_transcript_does_not_project_as_assistant_output(camera_update: bool) -> None:
    from io import BytesIO

    from PIL import Image

    from vllm_omni.model_executor.models.aura_omni.duplex.plugin import AuraDuplexPlugin

    plugin = AuraDuplexPlugin(_fake_encode_audio)
    h = await open_harness(plugin=plugin, stage_count=4, auto_response=not camera_update)
    try:
        image = BytesIO()
        Image.new("RGB", (8, 8), "red").save(image, format="PNG")
        await h.run(
            commands.AppendAudio(
                audio=pcm_f32(1600),
                format="pcm_f32le",
                sample_rate_hz=16000,
                is_speech=True,
                video_frames=(b64(image.getvalue()),),
            )
        )
        if camera_update:
            events = await h.run(commands.Commit(final=True, create_response=False))
            speech_item_id = find(events, "input_audio_buffer.committed").to_realtime()["item_id"]
            assert not h.port.submissions
            image = BytesIO()
            Image.new("RGB", (8, 8), "blue").save(image, format="PNG")
            await h.run(commands.AppendAudio(video_frames=(b64(image.getvalue()),)))
        await h.run(commands.Commit(final=True, create_response=True))
        submission = h.port.submissions[-1]
        if camera_update:
            info = submission.prompt["additional_information"]
            assert info["realtime_item_id"] == speech_item_id
            audio, rate = submission.prompt["multi_modal_data"]["audio"]
            assert rate == 16000 and audio.tobytes() == pcm_f32(1600)
            video = info["deferred_multi_modal_data"]["video"][0][0]
            assert [tuple(frame[0, 0]) for frame in video] == [(255, 0, 0), (0, 0, 255)]
        request_id = submission.context.request_id
        output = SimpleNamespace(
            request_id=request_id,
            finished=True,
            outputs=[SimpleNamespace(text="Watch the red light.", token_ids=[], multimodal_output={})],
            multimodal_output={},
        )
        transcript = plugin.user_transcript(stage_id=0, output=output, prompt=submission.prompt, finished=True)
        context = DuplexOutputContext(
            identity=DuplexRequestIdentity(session_id=SESSION_ID, fence=submission.context.fence),
            final_stage_id=3,
            segment_finished=True,
        )
        assert not h.runner.on_stage_output(
            0,
            output,
            stage_stats(stage_id=0, request_id=request_id, num_tokens_out=5),
            request_id=request_id,
            context=context,
            input_transcript=transcript,
            input_item_id=submission.prompt["additional_information"]["realtime_item_id"],
        )
        events = await h.settle()
        transcription = find(events, "conversation.item.input_audio_transcription.completed")
        assert transcription.transcript == transcript
        if camera_update:
            assert transcription.to_realtime()["item_id"] == speech_item_id
            assert h.session.pending_input_bytes == 0
        assert not any(event.type.startswith("response.output_") for event in events)
        assert (h.session.active_response_id is not None) == camera_update

        output.outputs[0].text = "I will watch it."
        assert not h.deliver(output, stage_id=1, segment_finished=True)
        events = await h.settle()
        delta = find(events, "response.output_audio_transcript.delta")
        assert delta.delta == "I will watch it."
        # AURA starts the response on thinker output; earlier ASR metrics are
        # stashed until then and must appear on the public transcript event.
        assert _stage_metrics_of(delta)["0"]["num_tokens_out"] == 5
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
async def test_open_announces_the_session_and_reserves_the_stage0_request() -> None:
    h = await open_harness()
    try:
        assert types(h.events) == ["session.created", "session.updated"]
        created = h.events[0]
        assert created.session_id == SESSION_ID
        assert created.session["id"] == SESSION_ID
        assert created.session["capabilities"]["supports_input_append"] is True
        assert created.to_realtime()["type"] == "session.created"
        assert "incarnation" not in created.to_realtime()
        assert h.session.state == DuplexSessionState.OPEN
        # Admission reserves the resumable Stage0 request atomically with the open.
        assert [context.request_id for context in h.port.ensured] == [h.stage0_request_id(epoch=0)]
        assert h.stage0_request_id(epoch=0) == "duplex-s.ZHVwbGV4LXRlc3Q.e.0.r.stage0"
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_close_emits_session_closed_and_releases_stage_requests() -> None:
    h = await open_harness()
    await h.run(append_audio())
    request_id = h.stage0_request_id()
    await h.manager.handle(
        CloseDuplexSessionMessage(control_id="c-close", session_id=SESSION_ID, reason="client_close")
    )
    result = await asyncio.wait_for(h.results.get(), timeout=2.0)
    events = await h.settle()

    assert result.ok and result.operation == "close"
    assert types(events) == ["session.closed"]
    assert events[0].reason == "client_close"
    assert events[0].is_terminal
    assert h.session.state == DuplexSessionState.CLOSED
    assert h.port.cleanups == [([request_id], True)]
    assert SESSION_ID not in h.manager.runners
    await close_harness(h)


@pytest.mark.asyncio
async def test_close_cancels_an_inflight_response_and_aborts_its_request() -> None:
    saw_cancel = asyncio.Event()

    async def inflight() -> None:
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            saw_cancel.set()
            raise

    h = await open_harness()
    task = asyncio.create_task(inflight())
    try:
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        await h.deliver_and_settle(tts_output(request_id, samples=24000, text="hello"))
        h.runner.tasks.active_response_task = task
        await h.manager.handle(
            CloseDuplexSessionMessage(control_id="c-close-inflight", session_id=SESSION_ID, reason="client_close")
        )
        await asyncio.wait_for(h.results.get(), timeout=2.0)
        await h.settle()
        assert saw_cancel.is_set()
        assert any(request_id in batch for batch in h.port.aborts)
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await close_harness(h)


@pytest.mark.asyncio
async def test_close_skips_retirement_after_the_ledger_is_closed() -> None:
    h = await open_harness()
    try:
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        await h.deliver_and_settle(tts_output(request_id, samples=24000, text="hello"))
        asked: list[str] = []

        def explode(config, current):
            del config, current
            asked.append("retire")
            raise RuntimeError("the plugin cannot prove its queue is clean")

        h.runner.plugin.retire_pending_function_output = explode
        epoch_before = h.runner.session.epoch
        await h.manager.handle(
            CloseDuplexSessionMessage(control_id="c-close-retire", session_id=SESSION_ID, reason="client_close")
        )
        result = await asyncio.wait_for(h.results.get(), timeout=2.0)
        events = await h.settle()

        assert result.ok and result.operation == "close"
        assert h.runner.session.epoch > epoch_before
        assert asked == []
        assert "tool_result_retirement_failed" not in [getattr(event, "code", None) for event in events]
        assert "session.closed" in types(events)
        assert any(request_id in batch for batch in h.port.aborts)
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_idle_expiry_emits_session_expired() -> None:
    clock = {"now": 100.0}
    h = await open_harness(runtime_config=DuplexSessionRuntimeConfig(idle_ttl_s=1.0), clock=lambda: clock["now"])
    clock["now"] += 2.0
    assert await h.manager.reap_expired() == 1
    events = await h.settle()

    assert types(events) == ["session.expired"]
    assert events[0].reason == "idle_ttl_expired"
    assert events[0].is_terminal
    assert SESSION_ID not in h.manager.runners
    assert not h.manager._closing
    await close_harness(h)


@pytest.mark.asyncio
async def test_buffered_speech_refreshes_idle_lease() -> None:
    clock = {"now": 100.0}
    h = await open_harness(runtime_config=DuplexSessionRuntimeConfig(idle_ttl_s=2.0), clock=lambda: clock["now"])
    try:
        audio = append_audio(samples=1600)
        for count, now in enumerate((101.0, 102.0), start=1):
            clock["now"] = now
            events = await h.run(audio)
            assert "error" not in types(events)
            assert h.runner.model_state.audio_buffer.pending_byte_count == count * len(audio.audio)
            assert h.port.submissions == []
            assert await h.manager.reap_expired() == 0

        clock["now"] = 103.5
        assert await h.manager.reap_expired() == 0
        clock["now"] = 104.0
        assert await h.manager.reap_expired() == 1
        events = await h.settle()
        assert types(events) == ["session.expired"]
        assert events[0].reason == "idle_ttl_expired"
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_incomplete_float_pcm_does_not_refresh_idle_lease() -> None:
    from io import BytesIO

    from PIL import Image

    from vllm_omni.engine.duplex.realtime_commands import translate_realtime_command
    from vllm_omni.model_executor.models.aura_omni.duplex.plugin import AuraDuplexPlugin

    frame = BytesIO()
    Image.new("RGB", (8, 8)).save(frame, format="PNG")
    video = b64(frame.getvalue())
    append = translate_realtime_command(
        {
            "type": "input_audio_buffer.append",
            "format": "pcm_f32le",
            "audio": b64(bytes(1)),
            "video_frames": [video],
        }
    )
    clock = {"now": 100.0}
    h = await open_harness(
        plugin=AuraDuplexPlugin(_fake_encode_audio),
        model="aura",
        stage_count=4,
        runtime_config=DuplexSessionRuntimeConfig(idle_ttl_s=2.0),
        clock=lambda: clock["now"],
    )
    try:
        clock["now"] = 101.0
        assert "error" not in types(await h.run(append))
        assert h.runner.model_state.audio_buffer.pending_byte_count == len(video)
        assert h.port.submissions == []
        clock["now"] = 102.0
        assert await h.manager.reap_expired() == 1
        assert find(await h.settle(), "session.expired").reason == "idle_ttl_expired"
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_commands_for_a_closed_session_are_answered_with_unknown_session() -> None:
    h = await open_harness()
    await h.manager.handle(CloseDuplexSessionMessage(control_id="c-close", session_id=SESSION_ID, reason="bye"))
    await h.results.get()
    await h.settle()

    h.submit(commands.Heartbeat(event_id="evt-late"))
    events = await h.settle()

    assert types(events) == ["error"]
    assert events[0].code == "unknown_session"
    assert events[0].related_event_id == "evt-late"
    await close_harness(h)


# --------------------------------------------------------------------------- #
# Input path                                                                  #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_append_plans_and_submits_one_model_unit_in_wire_order() -> None:
    h = await open_harness()
    try:
        events = await h.run(append_audio())
        assert types(events) == ["input_audio_buffer.speech_started"]
        assert len(h.port.submissions) == 1
        first = h.port.submissions[0]
        assert first.context.request_id == h.stage0_request_id(epoch=0)
        assert first.context.stage_id == 0
        assert first.already_submitted is False
        duplex = first.prompt["model_intermediate_buffer"]["duplex"]
        assert duplex["session_id"] == SESSION_ID
        assert (duplex["epoch"], duplex["seq"], duplex["turn_id"], duplex["turn_seq"]) == (0, 1, 0, 1)
        assert duplex["final"] is False
        assert "incarnation" not in duplex
        assert len(base64.b64decode(duplex["payload"]["audio"])) == 16000 * 4
        assert duplex["payload"]["is_speech"] is True
        assert h.session.input_seq == 1
        assert h.session.stage_request_submitted(0, first.context.request_id)

        await h.run(append_audio())
        second = h.port.submissions[1]
        assert second.already_submitted is True
        assert second.prompt["model_intermediate_buffer"]["duplex"]["seq"] == 2
        assert h.session.input_seq == 2
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_partial_units_are_buffered_until_a_whole_chunk_is_available() -> None:
    h = await open_harness()
    try:
        await h.run(append_audio(samples=8000))
        assert h.port.submissions == []
        assert h.runner.model_state.audio_buffer.has_pending()

        await h.run(append_audio(samples=8000))
        assert len(h.port.submissions) == 1
        assert not h.runner.model_state.audio_buffer.has_pending()
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_manual_vision_frames_honor_the_pending_byte_limit() -> None:
    """Frame-only units have no PCM, but the base64 is still pending input."""
    frame_a = "a" * 80
    frame_b = "b" * 80
    h = await open_harness(
        auto_response=False,
        runtime_config=DuplexSessionRuntimeConfig(max_pending_input_bytes_per_session=100),
    )
    try:
        await h.run(commands.AppendAudio(format="pcm_f32le", sample_rate_hz=16000, video_frames=(frame_a,)))
        assert h.session.pending_input_bytes == len(frame_a)
        assert h.runner.model_state.audio_buffer.pending_byte_count == len(frame_a)

        events = await h.run(commands.AppendAudio(format="pcm_f32le", sample_rate_hz=16000, video_frames=(frame_b,)))
        assert types(events) == ["error"]
        assert events[0].code == "input_backpressure"
        assert h.session.pending_input_bytes == len(frame_a)
        assert [item["video_frames"] for item in h.runner.model_state.audio_buffer._vision_queue] == [[frame_a]]

        await h.run(commands.ClearInput())
        assert h.session.pending_input_bytes == 0
        assert not h.runner.model_state.audio_buffer.has_pending()

        await h.run(commands.AppendAudio(format="pcm_f32le", sample_rate_hz=16000, video_frames=(frame_a,)))
        await h.run(commands.Commit(create_response=True))
        assert h.session.pending_input_bytes == 0
        assert not h.runner.model_state.audio_buffer.has_pending()
        assert len(h.port.submissions) == 1
    finally:
        await close_harness(h)


@pytest.mark.asyncio
@pytest.mark.parametrize("discard", ["clear", "cancel", "promote"])
async def test_deferred_vision_prefixes_stay_charged_until_discard(discard: str) -> None:
    """Held VISION prefixes still count toward the pending-byte limit."""
    frame = "a" * 40
    h = await open_harness(
        auto_response=False,
        runtime_config=DuplexSessionRuntimeConfig(max_pending_input_bytes_per_session=100),
    )
    try:
        await h.run(append_audio(samples=8))
        await h.run(commands.Commit(create_response=True))
        request_id = h.port.submissions[0].context.request_id
        response_id = h.session.active_response_id
        await h.deliver_and_settle(tts_output(request_id, samples=24000, text="sure"))
        await h.run(commands.AckPlayback(response_id=response_id, played_ms=1000))

        for _ in range(2):
            await h.run(commands.AppendAudio(format="pcm_f32le", sample_rate_hz=16000, video_frames=(frame,)))
        assert h.session.pending_input_bytes == 80
        await h.run(commands.Commit(create_response=False))
        assert h.session.pending_input_bytes == 80
        assert h.runner.model_state.commit_prefix_reserved_bytes == [40]

        rejected = await h.run(commands.AppendAudio(format="pcm_f32le", sample_rate_hz=16000, video_frames=(frame,)))
        assert types(rejected) == ["error"]
        assert rejected[0].code == "input_backpressure"
        assert h.session.pending_input_bytes == 80

        if discard == "clear":
            await h.run(commands.ClearInput())
        elif discard == "cancel":
            await h.run(commands.CancelResponse())
        else:
            await h.deliver_and_settle(tts_output(request_id, samples=0, text="", finished=True))
            await h.run(commands.CreateResponse())
        assert h.session.pending_input_bytes == 0
        assert not h.runner.model_state.commit_prefix_payloads
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_input_backpressure_is_rejected_before_the_buffer_is_touched() -> None:
    h = await open_harness(runtime_config=DuplexSessionRuntimeConfig(max_pending_input_bytes_per_session=1000))
    try:
        events = await h.run(append_audio(event_id="evt-big"))
        assert types(events) == ["error"]
        assert events[0].code == "input_backpressure"
        assert events[0].related_event_id == "evt-big"
        assert h.port.submissions == []
        assert not h.runner.model_state.audio_buffer.has_pending()
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_text_append_is_not_supported_by_the_native_runtime() -> None:
    h = await open_harness()
    try:
        h.session.capabilities = replace(
            h.session.capabilities, optional_input_modalities=frozenset({"audio", "video"})
        )
        events = await h.run(commands.AppendText(text="hello", event_id="evt-text"))
        assert types(events) == ["error"]
        assert events[0].code == "native_text_append_unsupported"
        assert events[0].related_event_id == "evt-text"
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_clear_input_drops_buffered_audio() -> None:
    h = await open_harness()
    try:
        await h.run(append_audio(samples=8000))
        assert h.runner.model_state.audio_buffer.has_pending()
        events = await h.run(commands.ClearInput())
        assert types(events) == ["input_audio_buffer.cleared"]
        assert not h.runner.model_state.audio_buffer.has_pending()
        assert h.session.pending_input_bytes == 0
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_settle_waits_for_inflight_audio_preprocessing(monkeypatch) -> None:
    h = await open_harness(auto_response=False)
    started = asyncio.Event()
    release = asyncio.Event()
    run_turn_detection = h.runner.control.run_turn_detection
    settling: asyncio.Task[list[DuplexEvent]] | None = None

    async def blocked_turn_detection(event):
        started.set()
        await release.wait()
        return await run_turn_detection(event)

    monkeypatch.setattr(h.runner.control, "run_turn_detection", blocked_turn_detection)
    try:
        h.submit(append_audio(samples=8000))
        await asyncio.wait_for(started.wait(), timeout=2.0)
        assert h.runner._mailbox.empty()

        settling = asyncio.create_task(h.settle(idle_s=0.0))
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(asyncio.shield(settling), timeout=0.1)

        release.set()
        await asyncio.wait_for(settling, timeout=2.0)
        assert h.runner._pending_input_appends == 0
        assert h.runner.model_state.audio_buffer.pending_byte_count == 32_000
    finally:
        release.set()
        if settling is not None:
            settling.cancel()
            await asyncio.gather(settling, return_exceptions=True)
        await close_harness(h)


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["decode", "vad"])
@pytest.mark.parametrize("fails", [False, True])
async def test_audio_admission_is_held_until_preprocessing_finishes(monkeypatch, phase, fails) -> None:
    h = await open_harness(
        auto_response=False,
        runtime_config=DuplexSessionRuntimeConfig(max_pending_input_bytes_per_session=64_000),
    )
    started = asyncio.Event()
    release = asyncio.Event()
    finished = asyncio.Event()
    owner = h.runner if phase == "decode" else h.runner.control
    method = "offload" if phase == "decode" else "run_turn_detection"
    # Only a format the runner converts (pcm16) is decoded off-loop; pcm_f32le goes
    # straight to VAD. Same 32 kB on the wire either way; pcm16 decodes to twice that.
    audio_format, first, over, decoded = (
        ("pcm16", 16_000, 20_000, 64_000) if phase == "decode" else ("pcm_f32le", 8000, 10_000, 32_000)
    )
    original = getattr(owner, method)
    on_command = h.runner._on_command

    async def track_command(command):
        try:
            await on_command(command)
        finally:
            finished.set()

    async def blocked(*args, **kwargs):
        started.set()
        await release.wait()
        if fails:
            raise ValueError("preprocessing failed")
        return await original(*args, **kwargs)

    monkeypatch.setattr(owner, method, blocked)
    monkeypatch.setattr(h.runner, "_on_command", track_command)
    try:
        h.submit(append_audio(samples=first, audio_format=audio_format))
        await asyncio.wait_for(started.wait(), timeout=2.0)
        assert h.session.pending_input_bytes == 32_000
        h.submit(append_audio(samples=over, event_id="over-limit", audio_format=audio_format))
        events = await h.settle()
        assert any(
            event.type == "error" and event.code == "input_backpressure" and event.related_event_id == "over-limit"
            for event in events
        )

        release.set()
        await asyncio.wait_for(finished.wait(), timeout=2.0)
        events = await h.settle()
        assert h.session.pending_input_bytes == (0 if fails else decoded)
        assert h.session._input.queued_input_bytes == 0
        if fails:
            assert any(event.type == "error" and "preprocessing failed" in event.message for event in events)
        else:
            assert h.runner.model_state.audio_buffer.pending_byte_count == decoded
        await h.run(commands.ClearInput())
        assert h.session.pending_input_bytes == 0
    finally:
        release.set()
        await close_harness(h)


@pytest.mark.asyncio
@pytest.mark.parametrize("committed", [False, True])
async def test_clear_input_preserves_queued_append_byte_reservations(monkeypatch, committed) -> None:
    h = await open_harness(
        auto_response=False,
        runtime_config=DuplexSessionRuntimeConfig(max_pending_input_bytes_per_session=64_000),
    )
    blocked = asyncio.Event()
    resume = asyncio.Event()
    on_command = h.runner._on_command

    async def pause_queued_append(command):
        if command.event_id == "queued":
            blocked.set()
            await resume.wait()
        await on_command(command)

    try:
        await h.run(append_audio(samples=8000))
        if committed:
            await h.run(commands.Commit(create_response=False))
            assert h.runner.model_state.committed_audio_reserved_bytes == 32_000
        assert h.session.pending_input_bytes == 32_000
        monkeypatch.setattr(h.runner, "_on_command", pause_queued_append)
        h.submit(commands.ClearInput())
        h.submit(append_audio(samples=8000, event_id="queued"))
        assert h.session.pending_input_bytes == 64_000
        await asyncio.wait_for(blocked.wait(), timeout=2.0)

        # Only the old buffer was cleared; the later append still owns its budget.
        assert h.session.pending_input_bytes == 32_000
        assert not h.runner.model_state.audio_buffer.has_pending()
        assert h.runner.model_state.committed_audio_reserved_bytes == 0
        h.submit(append_audio(samples=10_000, event_id="over-limit"))
        events = await h.settle()
        assert any(
            event.type == "error" and event.code == "input_backpressure" and event.related_event_id == "over-limit"
            for event in events
        )

        resume.set()
        await h.settle()
        assert h.session.pending_input_bytes == 32_000
        assert h.runner.model_state.audio_buffer.pending_byte_count == 32_000
        await h.run(commands.ClearInput())
        assert h.session.pending_input_bytes == 0
    finally:
        resume.set()
        await close_harness(h)


@pytest.mark.asyncio
async def test_cleared_in_flight_append_cannot_release_later_audio(monkeypatch) -> None:
    h = await open_harness()
    started = asyncio.Event()
    release = asyncio.Event()
    processed = asyncio.Event()
    submit = h.port.submit
    on_command = h.runner._on_command

    async def blocked_submit(submission):
        started.set()
        await release.wait()
        return await submit(submission)

    async def observe_command(command):
        await on_command(command)
        if command.event_id == "later":
            processed.set()

    monkeypatch.setattr(h.port, "submit", blocked_submit)
    monkeypatch.setattr(h.runner, "_on_command", observe_command)
    try:
        h.submit(append_audio())
        await asyncio.wait_for(started.wait(), timeout=2.0)
        assert h.session.pending_input_bytes == 64_000
        h.submit(commands.ClearInput())
        h.submit(append_audio(samples=8000, event_id="later"))
        await asyncio.wait_for(processed.wait(), timeout=2.0)
        assert h.session.pending_input_bytes == 32_000
        release.set()
        await h.settle()
        assert h.session.pending_input_bytes == 32_000
        assert h.runner.model_state.audio_buffer.pending_byte_count == 32_000
    finally:
        release.set()
        await close_harness(h)


@pytest.mark.asyncio
async def test_append_chained_behind_a_cleared_append_still_submits() -> None:
    h = await open_harness()
    h.port.submit_gate = asyncio.Event()
    try:
        before = len(h.port.submissions)
        h.submit(append_audio(event_id="in-flight"))
        await asyncio.wait_for(h.port.submit_started.wait(), timeout=2.0)
        h.submit(append_audio(event_id="cleared"))
        h.submit(commands.ClearInput())
        h.submit(append_audio(event_id="after-clear"))
        for _ in range(200):
            if h.runner._mailbox.empty() and len(h.runner.tasks.append_tasks) == 3:
                break
            await asyncio.sleep(0.005)
        assert len(h.runner.tasks.append_tasks) == 3

        h.port.submit_gate.set()
        await h.settle()
        # The cleared append is called off; the one behind it is not rolled back.
        assert len(h.port.submissions) == before + 2
        assert not h.runner.model_state.audio_buffer.has_pending()
        assert h.session.pending_input_bytes == 0
    finally:
        h.port.submit_gate.set()
        await close_harness(h)


@pytest.mark.asyncio
async def test_admitted_pcm16_append_that_decodes_past_the_limit_is_rejected_cleanly() -> None:
    h = await open_harness(
        auto_response=False,
        runtime_config=DuplexSessionRuntimeConfig(max_pending_input_bytes_per_session=40_000),
    )
    try:
        pcm16 = np.full(16000, 1600, dtype="<i2").tobytes()  # 32_000 wire bytes, 64_000 as f32
        events = await h.run(commands.AppendAudio(audio=pcm16, format="pcm16", sample_rate_hz=16000, is_speech=True))
        # Admission passes on wire bytes; the PCM handoff enforces the limit on the decoded size.
        assert any(event.type == "error" and event.code == "input_backpressure" for event in events)
        assert not h.runner.model_state.audio_buffer.has_pending()
        assert not h.runner.model_state.input_since_commit
        assert h.session.pending_input_bytes == 0
        # Nothing stays charged, so audio that fits is still accepted.
        await h.run(append_audio(samples=8000))
        assert h.session.pending_input_bytes == h.runner.model_state.audio_buffer.pending_byte_count == 32_000
    finally:
        await close_harness(h)


class _SplitDetector:
    """Splits every append into one 1 s segment and its remainder."""

    def segment_steps(self, base64_audio: str, *, fmt: str, sample_rate_hz: int | None):
        yield from ()
        return self.process_segments(base64_audio, fmt=fmt, sample_rate_hz=sample_rate_hz)

    def process_segments(self, base64_audio: str, *, fmt: str, sample_rate_hz: int | None):
        from vllm_omni.engine.duplex.turn_detection import TurnDetectionResult, TurnDetectionSegment

        del fmt, sample_rate_hz
        # A client append reaches turn detection as decoded bytes; internal payloads as base64.
        audio = base64_audio if isinstance(base64_audio, bytes) else base64.b64decode(base64_audio)
        result = TurnDetectionResult(is_speech=True, speech_active=True)
        return [
            TurnDetectionSegment(base64.b64encode(part).decode(), result) for part in (audio[:64_000], audio[64_000:])
        ]

    def reset(self) -> None:
        pass


@pytest.mark.asyncio
@pytest.mark.parametrize("fails", [False, True])
async def test_vad_split_append_keeps_unprocessed_segments_charged(monkeypatch, fails) -> None:
    h = await open_harness(runtime_config=DuplexSessionRuntimeConfig(max_pending_input_bytes_per_session=120_000))
    h.runner.control._detector = _SplitDetector()
    h.port.submit_gate = asyncio.Event()
    handed_off = asyncio.Event()
    resume = asyncio.Event()
    start_append = h.runner._start_append

    async def pause_after_first_handoff(*args, **kwargs):
        task = await start_append(*args, **kwargs)
        if not handed_off.is_set():
            handed_off.set()
            await resume.wait()
            if fails:
                raise RuntimeError("append failed after handoff")
        return task

    monkeypatch.setattr(h.runner, "_start_append", pause_after_first_handoff)
    try:
        # 96_000 bytes: the first 1 s segment is handed off and its stage
        # submission stays pending; the 32_000-byte tail is not processed yet.
        h.submit(append_audio(samples=24_000))
        await asyncio.wait_for(handed_off.wait(), timeout=2.0)
        assert h.session.pending_input_bytes == 96_000
        # Fits only if the unprocessed tail is forgotten.
        h.submit(append_audio(samples=8000, event_id="over-limit"))
        events = await h.settle(timeout_s=0.2)
        assert any(
            event.type == "error" and event.code == "input_backpressure" and event.related_event_id == "over-limit"
            for event in events
        )

        resume.set()
        h.port.submit_gate.set()
        await h.settle()
        # Every charge is released once: the tail is buffered, or released on failure.
        assert h.session._input.queued_input_bytes == 0
        assert h.session.pending_input_bytes == (0 if fails else 32_000)
        await h.run(commands.ClearInput())
        assert h.session.pending_input_bytes == 0
    finally:
        resume.set()
        h.port.submit_gate.set()
        await close_harness(h)


@pytest.mark.asyncio
@pytest.mark.parametrize(("limit", "kept"), [(80_000, 64_000), (48_000, 32_000)])
async def test_vad_split_append_past_the_limit_matches_main(limit, kept) -> None:
    h = await open_harness(
        auto_response=False,
        runtime_config=DuplexSessionRuntimeConfig(max_pending_input_bytes_per_session=limit),
    )
    h.runner.control._detector = _SplitDetector()
    try:
        pcm16 = np.full(24_000, 1600, dtype="<i2").tobytes()  # 48_000 wire bytes, 64_000 + 32_000 as f32
        events = await h.run(commands.AppendAudio(audio=pcm16, format="pcm16", sample_rate_hz=16000, is_speech=True))
        # Each segment is checked as on main: the still-queued tail never blocks an
        # earlier segment, so only the segment that does not fit is rejected.
        assert [event.code for event in events if event.type == "error"] == ["input_backpressure"]
        assert h.session.pending_input_bytes == h.runner.model_state.audio_buffer.pending_byte_count == kept
        assert h.session._input.queued_input_bytes == 0
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_commit_without_audio_is_rejected() -> None:
    h = await open_harness()
    try:
        events = await h.run(commands.Commit(event_id="evt-commit"))
        assert types(events) == ["error"]
        assert events[0].code == "input_audio_buffer_empty"
        assert events[0].related_event_id == "evt-commit"
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_empty_silent_commit_acks_without_opening_response() -> None:
    """#3: empty is_speech=False commit keeps the silent-ack pair, even auto-respond."""
    h = await open_harness(auto_response=True)
    try:
        # resolve_commit only admits empty silent commits after non-speech was seen.
        projector = h.runner._require_projector()
        projector.input_audio_buffer_had_non_speech = True
        events = await h.run(commands.Commit(event_id="evt-silent"))
        assert "error" not in types(events), types(events)
        assert "input_audio_buffer.committed" in types(events), types(events)
        assert "response.listen" in types(events), types(events)
        listen = next(event for event in events if event.type == "response.listen")
        assert listen.details["reason"] == "silence_or_noise"
        committed = next(event for event in events if event.type == "input_audio_buffer.committed")
        assert committed.details.get("empty") is True
        assert committed.details.get("no_response") is True
        assert committed.details.get("realtime_event_id") == "evt-silent"
        assert h.port.submissions == []
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_trailing_commit_after_consumed_speech_units_is_a_user_turn() -> None:
    """A commit sent after the whole feed still closes the user turn.

    Each paced append is consumed as its own unit, so nothing is pending when
    the commit arrives. The commit is a turn marker then: it adds the user
    item and acks without ``empty``/``no_response``, and it must not re-submit
    audio the model already consumed.
    """
    h = await open_harness()
    try:
        for _ in range(3):
            await h.run(append_audio())
            request_id = h.port.submissions[-1].context.request_id
            await h.deliver_and_settle(
                listen_output(request_id),
                stage_id=0,
                segment_finished=True,
                segment_token_ids=[11, 12, LISTEN_TOKEN_ID],
                segment_output_metadata={"meta.listen_token_id": LISTEN_TOKEN_ID},
            )
        submitted_before = len(h.port.submissions)
        events = await h.run(commands.Commit(event_id="evt-commit"))
        assert "response.listen" not in types(events), "a speech commit must not be answered as silence"
        committed = find(events, "input_audio_buffer.committed")
        assert committed.details.get("empty") is not True
        assert committed.details.get("no_response") is not True
        assert committed.details.get("realtime_event_id") == "evt-commit"
        assert h.session.history[-1]["role"] == "user"
        assert len(h.port.submissions) == submitted_before
        assert h.runner.model_state.speech_since_commit is False
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_overlap_terminal_that_discards_nothing_keeps_speech_since_commit() -> None:
    """A response terminal that discards no input must not erase the commit marker.

    Overlap speech consumed unit-by-unit stays committable: at the terminal the
    non-promoted-overlap branch runs with an empty buffer, and clearing the
    marker there made the next trailing commit land as client-marked silence.
    """
    h = await open_harness()
    try:
        await _open_active_response(h)
        # The response is still running; overlap speech has accumulated and a
        # commit waits behind the active response.
        h.session.accumulate_overlap_speech(1000)
        h.runner.model_state.deferred_response_create = True
        context = await _append_turn(h)
        turn_id = context.fence.turn_id
        events = await _send_model_result_and_settle(h, _terminal_listen_result(context.request_id, turn_id))
        assert "response.listen" in types(events)
        assert h.runner.model_state.audio_buffer.has_pending() is False
        assert h.runner.model_state.speech_since_commit is True

        commit_events = await h.run(commands.Commit(event_id="evt-commit"))
        committed = find(commit_events, "input_audio_buffer.committed")
        assert committed.details.get("empty") is not True
        assert committed.details.get("no_response") is not True
        assert h.session.history[-1]["role"] == "user"
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_commit_after_only_silence_units_stays_silent() -> None:
    """Silence-only input keeps the silent commit semantics.

    Non-speech appends never set the commit marker, so the commit drops the
    turn: no user item enters the history and no response is scheduled.
    """
    h = await open_harness()
    try:
        for _ in range(2):
            await h.run(append_audio(is_speech=False, value=0.0))
            request_id = h.port.submissions[-1].context.request_id
            await h.deliver_and_settle(
                listen_output(request_id),
                stage_id=0,
                segment_finished=True,
                segment_token_ids=[11, 12, LISTEN_TOKEN_ID],
                segment_output_metadata={"meta.listen_token_id": LISTEN_TOKEN_ID},
            )
        events = await h.run(commands.Commit(event_id="evt-commit"))
        assert "response.listen" not in types(events), types(events)
        assert "response.created" not in types(events), types(events)
        find(events, "input_audio_buffer.committed")
        assert len(h.session.history) == 0
        assert h.runner.model_state.audio_buffer.has_pending() is False
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_commit_projects_the_user_item_and_does_not_resubmit_consumed_audio() -> None:
    h = await open_harness()
    try:
        await h.run(append_audio())
        events = await h.run(commands.Commit(event_id="evt-commit"))
        assert types(events) == [
            "input_audio_buffer.speech_stopped",
            "conversation.item.added",
            "conversation.item.created",
            "input_audio_buffer.committed",
            "conversation.item.done",
        ]
        committed = find(events, "input_audio_buffer.committed")
        assert committed.details.get("realtime_event_id") == "evt-commit"
        assert committed.item_id == find(events, "conversation.item.added").item_id
        # The unit already reached Stage0; a commit is only a turn marker here.
        assert len(h.port.submissions) == 1
        assert h.session.input_commit_seq == 1
        assert h.session.history[-1]["role"] == "user"
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_auto_response_commit_releases_residual_audio_before_the_next_turn() -> None:
    h = await open_harness(extra_body={"force_listen_count": 0})
    try:
        for turn in range(2):
            # Match streaming input with a partial final model unit. Give the
            # turns different PCM so replaying the first tail cannot go unnoticed.
            value = 0.05 + turn * 0.05
            for _ in range(7):
                await h.run(append_audio(3200, value=value))
            await h.run(commands.Commit())

            assert h.runner.model_state.committed_audio_payload is None
            assert h.session.pending_input_bytes == 0
            assert len(h.port.submissions) == (turn + 1) * 2
            streaming_append = h.port.submissions[-2].prompt["model_intermediate_buffer"]["duplex"]
            assert streaming_append["final"] is False
            assert base64.b64decode(streaming_append["payload"]["audio"]) == pcm_f32(16000, value=value)
            final_append = h.port.submissions[-1].prompt["model_intermediate_buffer"]["duplex"]
            assert final_append["final"] is True
            assert base64.b64decode(final_append["payload"]["audio"]) == (
                pcm_f32(6400, value=value) + pcm_f32(9600, value=0.0)
            )

            samples = (turn + 1) * 24000
            await h.deliver_and_settle(tts_output(h.stage0_request_id(), samples=samples, turn_id=turn))
            events = await h.deliver_and_settle(
                tts_output(h.stage0_request_id(), samples=samples, turn_end=True, turn_id=turn)
            )
            done = find(events, "response.done")
            assert done.status == "completed"
            ack = await h.run(commands.AckPlayback(played_ms=1000, response_id=done.response_id))
            assert types(ack) == ["playback.acknowledged"]
            assert ack[0].details["history_committed"] is True
            assert ack[0].details["playback"]["committed_ms"] == 1000
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_auto_response_commit_with_create_response_precreates_the_forced_answer() -> None:
    h = await open_harness(extra_body={"force_listen_count": 0})
    try:
        for _ in range(7):
            await h.run(append_audio(3200, value=0.05))
        events = await h.run(commands.Commit(create_response=True))
        # The explicit request opens the forced response at the commit itself
        # instead of leaving the answer to the model's own speak decision:
        # a native auto-response session can no longer strand the final user
        # turn on a listen decision.
        event_types = types(events)
        assert "input_audio_buffer.committed" in event_types
        committed_at = event_types.index("input_audio_buffer.committed")
        assert "response.created" in event_types[committed_at:]
        created = find(events, "response.created")
        assert created.response_id == h.session.active_response_id
        # The commit still submits the answerable final input: the residual
        # speech plus the padding silence, retained for the forced answer.
        final_append = h.port.submissions[-1].prompt["model_intermediate_buffer"]["duplex"]
        assert final_append["final"] is True
        assert base64.b64decode(final_append["payload"]["audio"]) == (
            pcm_f32(6400, value=0.05) + pcm_f32(9600, value=0.0)
        )
        await h.deliver_and_settle(tts_output(h.stage0_request_id(), samples=24000, turn_id=0))
        events = await h.deliver_and_settle(tts_output(h.stage0_request_id(), samples=24000, turn_end=True, turn_id=0))
        done = find(events, "response.done")
        assert done.status == "completed"
        # The precreated response is the one the model's answer settles.
        assert done.response_id == created.response_id
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_create_response_commit_is_dropped_while_a_response_is_still_running() -> None:
    h = await open_harness(extra_body={"force_listen_count": 0})
    try:
        # A first turn opens the response the session is still answering.
        await h.run(append_audio(3200, value=0.05))
        await h.run(commands.Commit())
        await h.deliver_and_settle(tts_output(h.stage0_request_id(), samples=24000, turn_id=0))
        running_response_id = h.session.active_response_id
        assert running_response_id is not None
        # New speech then commits with an explicit response_create: the forced
        # create is dropped rather than bound onto the running answer (which
        # would misattribute the in-flight response), and the commit still
        # submits the retained final input, keeping the client's re-ask armed
        # for after that response settles.
        await h.run(append_audio(3200, value=0.05))
        events = await h.run(commands.Commit(create_response=True))
        event_types = types(events)
        assert "input_audio_buffer.committed" in event_types
        assert "response.created" not in event_types
        assert h.session.active_response_id == running_response_id
        final_append = h.port.submissions[-1].prompt["model_intermediate_buffer"]["duplex"]
        assert final_append["final"] is True
        assert base64.b64decode(final_append["payload"]["audio"]) == (
            pcm_f32(3200, value=0.05) + pcm_f32(12800, value=0.0)
        )
        # Close the loop on the armed re-ask: once the running answer settles,
        # the submitted terminal input is the model's to answer, so a plain
        # response.create neither duplicates the response nor reports an
        # error -- the in-flight terminal append carries the turn.
        events = await h.deliver_and_settle(tts_output(h.stage0_request_id(), samples=24000, turn_end=True, turn_id=0))
        assert "response.done" in types(events)
        events = await h.run(commands.CreateResponse())
        await h.settle()
        post_create_types = [event.type for event in h.events]
        tail = post_create_types[post_create_types.index("response.done") + 1 :]
        assert "response.created" not in tail
        assert "error" not in tail
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_create_response_commit_is_dropped_without_model_native_turn_policy() -> None:
    # The session opens with the capability already off, so the commit path
    # cannot cache a stale value from session setup.
    h = await open_harness(
        plugin=_NoNativeTurnPolicyPlugin(_fake_encode_audio),
        extra_body={"force_listen_count": 0},
    )
    try:
        # The session's extra_body still drives the auto-response scheduler
        # while the capability flag is off: a non-native session keeps opening
        # its responses on model output, so the commit's forced create must
        # not precreate there either -- only the retained committed input,
        # which keeps the client's re-ask armed.
        assert h.session.capabilities.supports_model_native_turn_policy is False
        for _ in range(7):
            await h.run(append_audio(3200, value=0.05))
        events = await h.run(commands.Commit(create_response=True))
        event_types = types(events)
        assert "input_audio_buffer.committed" in event_types
        assert "response.created" not in event_types
        final_append = h.port.submissions[-1].prompt["model_intermediate_buffer"]["duplex"]
        assert final_append["final"] is True
        assert base64.b64decode(final_append["payload"]["audio"]) == (
            pcm_f32(6400, value=0.05) + pcm_f32(9600, value=0.0)
        )
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_heartbeat_touches_the_lease_and_acks() -> None:
    clock = {"now": 100.0}
    h = await open_harness(clock=lambda: clock["now"])
    try:
        clock["now"] = 150.0
        events = await h.run(commands.Heartbeat())
        assert types(events) == ["session.heartbeat_ack"]
        assert h.session.lease.last_activity == 150.0
    finally:
        await close_harness(h)


# --------------------------------------------------------------------------- #
# Model output path                                                           #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_stage1_audio_opens_a_response_and_streams_deltas() -> None:
    h = await open_harness()
    try:
        await h.run(append_audio())
        request_id = h.stage0_request_id()

        events = await h.deliver_and_settle(tts_output(request_id, samples=24000, text="he"))
        assert types(events) == [
            "response.created",
            "conversation.item.added",
            "conversation.item.created",
            "response.output_item.added",
            "response.speak",
            "response.content_part.added",
            "response.output_audio.delta",
            "response.output_audio_transcript.delta",
        ]
        response_id = find(events, "response.created").response_id
        assert response_id == h.session.active_response_id
        assert h.session.active_request_id == request_id
        delta = find(events, "response.output_audio.delta")
        assert (delta.delta, delta.format, delta.sample_rate_hz) == ("wav-24000", "wav", 24000)
        assert delta.response_id == response_id
        assert find(events, "response.output_audio_transcript.delta").delta == "he"
        assert h.session.playback.sent_ms == 1000

        # Cumulative Stage1 audio is sliced to the new samples only.
        events = await h.deliver_and_settle(tts_output(request_id, samples=48000, text="hello"))
        assert types(events) == ["response.output_audio.delta", "response.output_audio_transcript.delta"]
        assert find(events, "response.output_audio.delta").delta == "wav-24000"
        assert find(events, "response.output_audio_transcript.delta").delta == "llo"
        assert h.session.playback.sent_ms == 2000
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_turn_end_completes_the_response_and_advances_the_model_turn() -> None:
    h = await open_harness()
    try:
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        await h.deliver_and_settle(tts_output(request_id, samples=24000, text="hello"))

        events = await h.deliver_and_settle(tts_output(request_id, samples=24000, text="hello", turn_end=True))
        assert types(events) == [
            "response.output_audio.done",
            "response.output_audio_transcript.done",
            "response.content_part.done",
            "response.output_item.done",
            "conversation.item.done",
            "response.done",
            "rate_limits.updated",
        ]
        done = find(events, "response.done")
        assert done.status == "completed"
        assert find(events, "response.output_audio_transcript.done").transcript == "hello"
        assert h.session.active_response_id is None
        assert h.session.turn_id == 1
        # Ack-only playback: the assistant text enters history on playback ack.
        assert h.session.history == ()

        ack = await h.run(commands.AckPlayback(played_ms=1000, response_id=done.response_id))
        assert types(ack) == ["playback.acknowledged"]
        assert ack[0].details["history_committed"] is True
        assert ack[0].details["playback"]["committed_ms"] == 1000
        assert h.session.history == ({"role": "assistant", "content": "hello"},)
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_playback_ack_for_an_unknown_response_is_rejected() -> None:
    h = await open_harness()
    try:
        events = await h.run(commands.AckPlayback(played_ms=10, response_id="resp-unknown", event_id="evt-ack"))
        assert types(events) == ["error"]
        assert events[0].code == "playback_item_not_found"
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_stale_epoch_output_is_dropped_after_barge_in() -> None:
    h = await open_harness()
    try:
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        await h.deliver_and_settle(tts_output(request_id, samples=24000, text="he"))

        events = await h.run(commands.BargeIn())
        assert h.session.epoch == 1
        assert h.session.active_response_id is None
        assert h.port.aborts == [[request_id]]
        assert h.port.cleanups == [([request_id], True)]
        done = find(events, "response.done")
        assert done.status == "cancelled"
        assert types(events)[: types(events).index("response.done")] == [
            "response.output_audio.done",
            "response.output_audio_transcript.done",
            "response.content_part.done",
            "response.output_item.done",
            "conversation.item.done",
        ]

        late = tts_output(request_id, samples=48000, text="hello", epoch=0)
        assert h.deliver(late, epoch=0) is True  # consumed, never forwarded
        assert await h.settle() == []
    finally:
        await close_harness(h)


@pytest.mark.parametrize("fail_cleanup", [False, True])
async def test_barge_in_releases_only_successfully_cleaned_request_ids(
    fail_cleanup: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = await open_harness()
    original_cleanup = h.port.cleanup
    try:
        await h.run(append_audio())
        request_id = h.stage0_request_id()

        async def cleanup_with_new_resource(request_ids: list[str], *, abort: bool = False) -> None:
            assert h.session.resource_request_ids(submitted=True) == [request_id]
            await original_cleanup(request_ids, abort=abort)
            h.session.bind_stage_request(0, "next-epoch-request", fence=h.session.fence)
            if fail_cleanup:
                raise RuntimeError("synthetic abort failure")

        monkeypatch.setattr(h.port, "cleanup", cleanup_with_new_resource)
        events = await h.run(commands.BargeIn())
        assert h.session.epoch == 1
        assert h.port.cleanups == [([request_id], True)]
        assert "next-epoch-request" in h.session.resource_request_ids(submitted=True)
        assert (request_id in h.session.resource_request_ids(submitted=True)) is fail_cleanup
        assert any(getattr(event, "code", None) == "runtime_signal_failed" for event in events) is fail_cleanup
    finally:
        monkeypatch.setattr(h.port, "cleanup", original_cleanup)
        await close_harness(h)


async def test_barge_in_aborts_draining_tts_as_well_as_the_active_request() -> None:
    h = await open_harness()
    release_abort = asyncio.Event()
    h.port.abort_gate = release_abort
    try:
        # Admit the older response just as the model channel does before its
        # first output; it remains live while the newer response is generated.
        h.runner.emit({"type": "response.created", "response_id": "resp-old"})
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        await h.deliver_and_settle(tts_output(request_id, samples=24000, text="he"))
        h.session.bind_draining_request("duplex-drain-tts", "resp-old")
        # Draining TTS sits on an older turn fence. cancel_fence only drops
        # the fence being cancelled, so these bindings must be popped by id.
        from vllm_omni.engine.duplex.contracts import DuplexFence
        from vllm_omni.engine.duplex.session.engine_session import DuplexRequestResource

        older = DuplexFence(h.session.session_id, epoch=h.session.epoch, turn_id=h.session.turn_id + 5)
        h.session.request_resources[(2, "duplex-drain-tts")] = DuplexRequestResource(
            stage_id=2, request_id="duplex-drain-tts", fence=older, submitted=True
        )
        h.session.request_resources[(3, "duplex-drain-tts")] = DuplexRequestResource(
            stage_id=3, request_id="duplex-drain-tts", fence=older, submitted=True
        )
        h.session.request_resources[(1, "still-live")] = DuplexRequestResource(
            stage_id=1, request_id="still-live", fence=older, submitted=True
        )
        h.manager.emit(
            h.session,
            [
                AudioDelta(response_id="resp-old", delta="AAAA"),
                AudioDelta(response_id="resp-old", delta="BBBB"),
                AudioDelta(response_id=h.session.active_response_id, delta="CCCC"),
            ],
        )
        held = await h.output_buffer.get()
        assert held is not None and h.output_buffer.is_valid(held)
        h.submit(commands.BargeIn())
        await asyncio.wait_for(h.port.abort_started.wait(), timeout=2.0)
        # Both queued audio and an event held by the consumer become stale
        # before the stage abort can yield, including the older draining turn.
        assert not h.output_buffer.is_valid(held)
        assert h.output_buffer.pending_events == 0
        release_abort.set()
        events = await h.settle()
        assert h.port.aborts == [[request_id, "duplex-drain-tts"]]
        assert not h.session.is_draining_request("duplex-drain-tts")
        done_ids = [
            event.response["id"]
            for event in events
            if getattr(event, "wire_type", "") == "response.done" and isinstance(getattr(event, "response", None), dict)
        ]
        assert "resp-old" in done_ids
        assert (2, "duplex-drain-tts") not in h.session.request_resources
        assert (3, "duplex-drain-tts") not in h.session.request_resources
        assert (0, request_id) not in h.session.request_resources
        assert (1, "still-live") in h.session.request_resources
    finally:
        release_abort.set()
        await close_harness(h)


@pytest.mark.asyncio
async def test_close_invalidates_draining_audio_before_stage_abort_finishes() -> None:
    h = await open_harness()
    release_abort = asyncio.Event()
    h.port.abort_gate = release_abort
    try:
        h.session.bind_draining_request("duplex-drain-tts", "resp-old")
        h.manager.emit(
            h.session,
            [AudioDelta(response_id="resp-old", delta="AAAA"), AudioDelta(response_id="resp-old", delta="BBBB")],
        )
        held = await h.output_buffer.get()
        assert held is not None and h.output_buffer.is_valid(held)
        h.submit(commands.CloseSession())
        await asyncio.wait_for(h.port.abort_started.wait(), timeout=2.0)
        # Session close suppresses audio.cancelled notifications; it must still
        # invalidate the pending output without relying on those later events.
        assert not h.output_buffer.is_valid(held)
        assert h.output_buffer.pending_events == 0
        assert h.port.aborts == [["duplex-drain-tts"]]
        release_abort.set()
        events = await h.settle()
        assert "session.closed" in types(events)
        assert h.manager.active_count() == 0
    finally:
        release_abort.set()
        await close_harness(h)


@pytest.mark.asyncio
async def test_cancel_cleanup_failure_retains_requests_for_close_retry() -> None:
    h = await open_harness()
    try:
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        await h.deliver_and_settle(tts_output(request_id, samples=24000, text="he"))
        h.port.cleanup_failures_remaining = 1

        events = await h.run(commands.BargeIn())

        assert h.session.epoch == 1
        assert find(events, "error").code == "runtime_signal_failed"
        assert h.port.cleanups == [([request_id], True)]
        assert h.session.resource_request_ids() == [request_id]

        await h.manager.handle(
            CloseDuplexSessionMessage(control_id="c-close", session_id=SESSION_ID, reason="client_close")
        )
        result = await asyncio.wait_for(h.results.get(), timeout=2.0)

        assert result.ok and result.operation == "close"
        assert h.port.cleanups == [([request_id], True), ([request_id], True)]
        assert h.session.resource_request_ids() == []
    finally:
        await close_harness(h)


@pytest.mark.asyncio
@pytest.mark.parametrize("ended", [False, True])
@pytest.mark.parametrize("native_signal", [False, True])
async def test_audio_truncation_preserves_retrieved_and_terminal_transcript(ended, native_signal) -> None:
    h = await open_harness()
    try:
        session = h.session
        response = session.begin_response()
        item_id = f"item_{response}"
        h.runner.emit(h.runner.model.response_created_payload(response, epoch=session.epoch))
        session.append_assistant_text("abcdefghij")
        session.mark_audio_sent(10_000, text_chars=10, audio_complete=True)
        h.runner.emit(
            {
                "type": "response.output_audio.delta",
                "response_id": response,
                "audio": "AAA=",
                "text": "abcdefghij",
                "audio_duration_ms": 10_000,
                "audio_text_marks": [{"text_chars": 10, "audio_end_ms": 10_000}],
            }
        )
        if ended:
            session.register_history_item(item_id, session.end_response())
            h.runner.emit({"type": "response.done", "response_id": response})
        await h.settle()

        if native_signal:
            command = commands.SignalTurn(
                event="conversation.item.truncate", signal_payload={"item_id": item_id, "audio_end_ms": 4_000}
            )
        else:
            command = commands.TruncateItem(item_id=item_id, audio_end_ms=4_000)
        events = await h.run(command)
        assert "error" not in types(events)
        assert find(events, "conversation.item.truncated").audio_end_ms == 4_000
        for _ in range(2):
            events = await h.run(
                commands.SignalTurn(event="conversation.item.retrieve", signal_payload={"item_id": item_id})
            )
            assert find(events, "conversation.item.retrieved").item["content"][0]["transcript"] == "abcd"

        if not ended:
            session.register_history_item(item_id, session.end_response())
            h.runner.emit({"type": "response.done", "response_id": response})
            events = await h.settle()
            done = find(events, "response.done")
            assert done.response["output"][0]["content"][0]["transcript"] == "abcd"
            events = await h.run(
                commands.SignalTurn(event="conversation.item.retrieve", signal_payload={"item_id": item_id})
            )
            assert find(events, "conversation.item.retrieved").item["content"][0]["transcript"] == "abcd"
        assert session.history_item_ids[item_id]["content"] == "abcd"
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_cancel_response_without_active_response_is_rejected() -> None:
    h = await open_harness()
    try:
        events = await h.run(commands.CancelResponse(event_id="evt-cancel"))
        assert types(events) == ["error"]
        assert events[0].code == "response_not_active"
        assert events[0].related_event_id == "evt-cancel"
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_cancel_response_aborts_the_stage_request_and_reports_playback() -> None:
    h = await open_harness()
    try:
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        await h.deliver_and_settle(tts_output(request_id, samples=24000, text="hello"))
        await h.run(commands.AckPlayback(played_ms=400, response_id=h.session.active_response_id))

        events = await h.run(commands.CancelResponse())
        done = find(events, "response.done")
        assert done.status == "cancelled"
        assert done.response["status_details"]["reason"] == "client_cancelled"
        assert h.port.aborts == [[request_id]]
        assert h.session.epoch == 1
        # Only the played prefix of the cancelled answer is kept in history.
        assert h.session.history == ({"role": "assistant", "content": "he"},)
    finally:
        await close_harness(h)


@pytest.mark.asyncio
@pytest.mark.parametrize("aligned", [True, False])
@pytest.mark.parametrize("hard_cutoff_ms", [None, 500])
async def test_full_ack_releases_cancelled_replies_without_history_calibration(aligned, hard_cutoff_ms) -> None:
    h = await open_harness()
    try:
        assert h.runner.ctx.history_calibration is None
        for _ in range(8):
            await h.run(append_audio())
            await h.deliver_and_settle(
                tts_output(h.stage0_request_id(), samples=24000, text="hello", epoch=h.session.epoch)
            )
            response = h.session.active_response_id
            assert response is not None
            if not aligned:
                # Exercise the proportional fallback for outputs without alignment.
                h.session._response.assistant_audio_text_marks.clear()
            await h.run(commands.CancelResponse())
            assert not h.session.playback_for_response(response).audio_complete
            if hard_cutoff_ms is not None:
                await h.run(commands.TruncateItem(item_id=f"item_{response}", audio_end_ms=hard_cutoff_ms))
            events = await h.run(commands.AckPlayback(response_id=response, played_ms=1000))
            # TruncateItem already applied its own ACK and finalized the stop;
            # this later progress ACK must not report another history commit.
            assert find(events, "playback.acknowledged").details["history_committed"] is (hard_cutoff_ms is None)
            assert not h.session._conversation.assistant_response_snapshots
            assert not h.session._playback.by_response
            assert not h.session._conversation.hard_truncations_ms
        expected_text = "hello" if hard_cutoff_ms is None else "he"
        assert [message["content"] for message in h.session.history] == [expected_text] * 8
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_full_ack_preserves_cancelled_reply_while_history_calibration_is_pending() -> None:
    from vllm_omni.engine.duplex.session.history_calibration import HistoryCalibration

    entered, release = asyncio.Event(), asyncio.Event()

    async def calibrate(snapshot):
        entered.set()
        await release.wait()
        return 2

    h = await open_harness()
    controller = HistoryCalibration(h.session, calibrate, requires_audio=False)
    h.runner.ctx.history_calibration = controller
    try:
        await h.run(append_audio())
        await h.deliver_and_settle(tts_output(h.stage0_request_id(), samples=24000, text="hello"))
        response = h.session.active_response_id
        assert response is not None
        await h.run(commands.AckPlayback(response_id=response, played_ms=1000))
        await h.run(commands.CancelResponse())
        await asyncio.wait_for(entered.wait(), timeout=1)
        assert not h.session._conversation.heard_prefixes
        await h.run(commands.AckPlayback(response_id=response, played_ms=1000))
        assert response in h.session._conversation.assistant_response_snapshots
        assert response in h.session._playback.by_response
        assert response in controller.tasks
        release.set()
        await controller.before_prompt()
        assert h.session.history[-1]["content"] == "he"
    finally:
        release.set()
        await close_harness(h)


@pytest.mark.asyncio
async def test_cancel_response_absorbs_a_response_task_that_outlives_the_wait() -> None:
    """The 0.25 s wait after cancelling the response task may time out.

    On Python 3.10 that timeout is ``asyncio.TimeoutError``, not the builtin
    ``TimeoutError``, and it must not stop the cancel from completing.
    """

    async def outlives_the_first_cancel() -> None:
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            await asyncio.sleep(1)
            raise

    h = await open_harness()
    task = asyncio.create_task(outlives_the_first_cancel())
    try:
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        await h.deliver_and_settle(tts_output(request_id, samples=24000, text="hello"))
        h.runner.tasks.active_response_task = task

        events = await h.run(commands.CancelResponse())
        # The runner is still inside that wait when the mailbox goes quiet.
        events += await h.settle(idle_s=0.6, timeout_s=5.0)
        assert find(events, "response.done").status == "cancelled"
        assert "error" not in types(events)
        assert h.session.epoch == 1
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await close_harness(h)


async def _open_active_response(h: Harness) -> str:
    """Drive the harness until a stage1 response is streaming, as the docs assume."""
    await h.run(append_audio())
    request_id = h.stage0_request_id()
    await h.deliver_and_settle(tts_output(request_id, samples=24000, text="hello"))
    return request_id


@pytest.mark.asyncio
async def test_input_cancel_with_an_active_response_acknowledges_cleared_input_once() -> None:
    """An input.cancel that also tears down a response still acks the clear.

    Regression: ``input_audio_buffer.cleared`` only existed on the queued-input
    path, so cancelling an active response emitted no acknowledgement even
    though ``input.cancel`` promises one. The epoch still advances exactly once.
    """
    h = await open_harness()
    try:
        request_id = await _open_active_response(h)
        assert h.session.epoch == 0
        assert h.session.active_response_id is not None

        events = await h.run(commands.CancelInput())

        assert types(events).count("input_audio_buffer.cleared") == 1
        assert find(events, "response.done").status == "cancelled"
        assert h.port.aborts == [[request_id]]
        assert h.session.epoch == 1, "one cancellation advances the epoch exactly once"
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_input_cancel_with_a_data_plane_stream_acknowledges_cleared_input_once() -> None:
    """The stream-only fallback path acks the clear too, without a second epoch.

    With no active response but a resumable data-plane stream, the cancel is
    owned by the stream fallback (a different branch from the queued-input
    path); it must still emit exactly one ``input_audio_buffer.cleared``.
    """
    h = await open_harness()
    try:
        h.runner.run.stream_request_id = h.stage0_request_id()
        assert h.session.active_response_id is None

        events = await h.run(commands.CancelInput())

        assert types(events).count("input_audio_buffer.cleared") == 1
        assert h.runner.run.stream_request_id is None
        assert h.session.epoch == 1
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_input_cancel_with_only_queued_input_acknowledges_cleared_input_once() -> None:
    """The queued-input path emits one clear, one epoch bump, and the client reason.

    The internal acknowledgement carries the client's cancel reason, not the
    acoustic ``barge_in`` reason it used to inherit by falling through the
    barge-in branch.
    """
    h = await open_harness()
    try:
        await h.run(append_audio(samples=8000))
        assert h.runner.model_state.audio_buffer.has_pending()

        emitted: list[dict[str, object]] = []
        original_emit = h.runner.emit

        def capture(payload: dict[str, object]) -> None:
            emitted.append(dict(payload))
            original_emit(payload)

        h.runner.emit = capture  # type: ignore[method-assign]
        events = await h.run(commands.CancelInput())

        assert types(events).count("input_audio_buffer.cleared") == 1
        assert h.session.epoch == 1
        assert not h.runner.model_state.audio_buffer.has_pending()
        acked = [payload for payload in emitted if payload.get("type") == "input.cancelled"]
        assert len(acked) == 1
        assert acked[0]["reason"] == "client_cancelled"
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_a_barge_in_with_only_queued_input_keeps_its_input_cleared_event() -> None:
    """Preserve the established pending-only barge-in acknowledgement.

    This fix corrects the explicit ``input.cancel`` acknowledgement; it must not
    remove the input-clear a barge-in has always emitted for queued input. That
    acknowledgement carries the acoustic ``barge_in`` reason and still advances
    the epoch exactly once.
    """
    h = await open_harness()
    try:
        await h.run(append_audio(samples=8000))
        assert h.runner.model_state.audio_buffer.has_pending()
        assert h.session.active_response_id is None

        emitted: list[dict[str, object]] = []
        original_emit = h.runner.emit

        def capture(payload: dict[str, object]) -> None:
            emitted.append(dict(payload))
            original_emit(payload)

        h.runner.emit = capture  # type: ignore[method-assign]
        events = await h.run(commands.BargeIn())

        assert types(events).count("input_audio_buffer.cleared") == 1
        assert h.session.epoch == 1
        acked = [payload for payload in emitted if payload.get("type") == "input.cancelled"]
        assert len(acked) == 1
        assert acked[0]["reason"] == "barge_in"
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_a_barge_in_that_cancels_a_response_gains_no_input_clear() -> None:
    """Input-clear must not grow onto the active barge-in path.

    Only explicit ``input.cancel`` gains a new acknowledgement; a barge-in that
    tears down an active response keeps emitting output-cancel events alone.
    """
    h = await open_harness()
    try:
        await _open_active_response(h)

        events = await h.run(commands.BargeIn())

        assert "input_audio_buffer.cleared" not in types(events)
        assert find(events, "response.done").status == "cancelled"
        assert h.session.epoch == 1
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_a_response_cancel_never_acknowledges_cleared_input() -> None:
    """``response.cancel`` tears down output only; it must not clear input."""
    h = await open_harness()
    try:
        await _open_active_response(h)

        events = await h.run(commands.CancelResponse())

        assert "input_audio_buffer.cleared" not in types(events)
        assert find(events, "response.done").status == "cancelled"
        assert h.session.epoch == 1
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_listen_decision_is_consumed_and_never_forwarded_to_tts() -> None:
    h = await open_harness()
    try:
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        # An unfinished Stage0 segment is plain text for the TTS stage: forwarded.
        text_output = SimpleNamespace(
            request_id=request_id,
            finished=False,
            outputs=[SimpleNamespace(text="hi", token_ids=[11], multimodal_output={})],
            multimodal_output={},
        )
        assert h.deliver(text_output, stage_id=0) is False

        consumed = h.deliver(
            listen_output(request_id),
            stage_id=0,
            segment_finished=True,
            segment_token_ids=[11, 12, LISTEN_TOKEN_ID],
            segment_output_metadata={"meta.listen_token_id": LISTEN_TOKEN_ID},
        )
        events = await h.settle()
        assert consumed is True
        assert types(events) == ["response.listen"]
        assert events[0].details["reason"] == "model_listen"
        assert events[0].details["model_listen"] is True
        assert events[0].to_realtime()["response"]["status"] == "listening"
        assert h.session.active_response_id is None
    finally:
        await close_harness(h)


@pytest.mark.asyncio
@pytest.mark.parametrize("create_response", [True, False], ids=["submit", "retain"])
async def test_idle_manual_commit_promises_processing_only_on_submission(create_response: bool) -> None:
    h = await open_harness(auto_response=False)
    try:
        await h.run(append_audio())
        events = await h.run(commands.Commit(create_response=create_response))
        committed = find(events, "input_audio_buffer.committed")
        assert "duplex.input.processed" not in types(events)
        if create_response:
            assert committed.details["processing_required"] is True
            [submission] = h.port.submissions
            payload = submission.prompt["model_intermediate_buffer"]["duplex"]["payload"]
            assert payload["realtime_item_id"] == committed.item_id
        else:
            assert "processing_required" not in committed.details
            assert not h.port.submissions
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_committed_input_ack_waits_for_its_actual_model_unit() -> None:
    h = await open_harness()
    try:
        await h.run(append_audio(samples=16001))
        events = await h.run(commands.Commit())
        committed = find(events, "input_audio_buffer.committed")
        assert committed.details["processing_required"] is True
        assert "duplex.input.processed" not in types(events)
        payload = h.port.submissions[-1].prompt["model_intermediate_buffer"]["duplex"]["payload"]
        assert payload["realtime_item_id"] == committed.item_id
        request_id = h.stage0_request_id()

        # Delayed output of a pre-commit unit cannot acknowledge the commit.
        old_events = await h.deliver_and_settle(
            listen_output(request_id),
            stage_id=0,
            segment_finished=True,
            segment_output_metadata={"meta.listen_token_id": LISTEN_TOKEN_ID},
        )
        assert types(old_events) == ["response.listen"]
        metadata = {
            "meta.listen_token_id": LISTEN_TOKEN_ID,
            "meta.duplex_input_item_id_utf8": torch.tensor(list(committed.item_id.encode("utf-8")), dtype=torch.uint8),
        }
        events = await h.deliver_and_settle(
            listen_output(request_id),
            stage_id=0,
            segment_finished=True,
            segment_output_metadata=metadata,
        )
        assert types(events) == ["duplex.input.processed", "response.listen"]
        assert events[0].to_realtime()["event"] == {
            "type": "input.processed",
            "session_id": SESSION_ID,
            "epoch": 0,
            "item_id": committed.item_id,
            "model_listen": True,
        }
        assert h.session.active_response_id is None

        stale = await h.deliver_and_settle(
            listen_output(request_id),
            stage_id=0,
            epoch=1,
            segment_finished=True,
            segment_output_metadata=metadata,
        )
        assert "duplex.input.processed" not in types(stale)
    finally:
        await close_harness(h)


@pytest.mark.asyncio
@pytest.mark.parametrize("stage_count", [2, 3], ids=["two-stage-text", "three-stage-audio"])
async def test_listen_decision_on_a_resumable_request_closes_the_bounded_response(
    stage_count: int, reference_audio_uri: str
) -> None:
    """A live stage-0 request is resumable: its output never says ``finished``,
    only its segment does. The listen that answers the last continuation unit
    must still close the response, or the session sits forever with no
    terminal event (the live-client E2E hang)."""
    audio_requested = stage_count == 3
    h = await open_harness(
        stage_count=stage_count,
        modalities=("text", "audio") if audio_requested else ("text",),
        extra_body={"ref_audio": reference_audio_uri} if audio_requested else None,
    )
    try:
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        output = await h.deliver_and_settle(
            tts_output(request_id, samples=24000, text="hello"), stage_id=stage_count - 1
        )
        if audio_requested:
            assert "response.output_audio.delta" in types(output)
        response_id = h.session.active_response_id
        assert response_id is not None
        # The continuation budget is spent: the unit being answered was the forced listen.
        model_state = h.runner.model_state
        model_state.continuation_owner_id = f"response:{response_id}"
        model_state.continuation_units = h.runner.model._AUTO_RESPONSE_MAX_CONTINUATION_UNITS

        listen = listen_output(request_id)
        listen.finished = False
        events = await h.deliver_and_settle(
            listen,
            stage_id=0,
            segment_finished=True,
            segment_token_ids=[11, 12, LISTEN_TOKEN_ID],
            segment_output_metadata={"meta.listen_token_id": LISTEN_TOKEN_ID},
        )

        assert types(events)[0] == "response.listen"
        assert events[0].details["model_listen"] is True
        done = find(events, "response.done")
        assert types(events).count("response.done") == 1
        assert done.response_id == response_id
        assert done.status == "incomplete"
        assert done.response["status_details"] == {"type": "incomplete", "reason": "continuation_limit"}
        assert h.session.active_response_id is None
        assert model_state.continuation_units == 0
        assert len(h.port.submissions) == 1  # no further silence unit was scheduled
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_direct_response_listen_still_emits_response_done_after_continuation_clear() -> None:
    """AURA-like silent DIRECT_RESPONSE: after continuation budget is spent, emit response.done.

    Non-resumable turn-commit still closes the active response on a listen/direct
    decision so the client is not left without a terminal event.
    """
    from dataclasses import replace

    h = await open_harness()
    try:
        h.session.capabilities = replace(h.session.capabilities, supports_core_resumable_request=False)
        await h.run(append_audio())
        assert h.port.submissions, "ephemeral Stage0 must submit"
        request_id = h.port.submissions[-1].context.request_id
        assert "-turn" in request_id
        await h.deliver_and_settle(tts_output(request_id, samples=24000, text="ok"))
        response_id = h.session.active_response_id
        assert response_id is not None
        model_state = h.runner.model_state
        model_state.continuation_owner_id = f"response:{response_id}"
        model_state.continuation_units = h.runner.model._AUTO_RESPONSE_MAX_CONTINUATION_UNITS

        listen = listen_output(request_id)
        listen.finished = True
        events = await h.deliver_and_settle(
            listen,
            stage_id=0,
            segment_finished=True,
            segment_token_ids=[11, 12, LISTEN_TOKEN_ID],
            segment_output_metadata={"meta.listen_token_id": LISTEN_TOKEN_ID},
        )
        assert "response.listen" in types(events)
        done = find(events, "response.done")
        assert done.response_id == response_id
        assert h.session.active_response_id is None
    finally:
        await close_harness(h)


@asynccontextmanager
async def _turn_harness(
    *, auto_response: bool = True, runtime_config: DuplexSessionRuntimeConfig | None = None
) -> AsyncIterator[Harness]:
    h = await open_harness(auto_response=auto_response, runtime_config=runtime_config)
    h.session.capabilities = replace(h.session.capabilities, supports_core_resumable_request=False)
    try:
        yield h
    finally:
        await close_harness(h)


def _terminal_listen_result(request_id: str, turn_id: int | None) -> dict[str, object]:
    result: dict[str, object] = {
        "is_listen": True,
        "end_of_turn": True,
        "data_plane_request_id": request_id,
        "abort_data_plane_request": True,
    }
    if turn_id is not None:
        result["model_turn_id"] = turn_id
    return result


async def _send_model_result_and_settle(h: Harness, result: dict[str, object]) -> list[DuplexEvent]:
    await h.runner.model._send_one_model_output_event(result, expected_epoch=h.session.epoch)
    return await h.settle()


async def _append_turn(h: Harness, *, response: bool = False) -> DuplexStageRequestContext:
    await h.run(append_audio())
    context = h.port.submissions[-1].context
    if response:
        await h.deliver_and_settle(tts_output(context.request_id, turn_id=context.fence.turn_id))
        assert h.session.active_response_id is not None
    return context


@pytest.mark.asyncio
@pytest.mark.parametrize("future_turn", [1, 2])
async def test_future_model_turn_output_without_response_advances_the_append_fence(
    future_turn: int,
) -> None:
    h = await open_harness(runtime_config=DuplexSessionRuntimeConfig(collect_stats=True))
    try:
        session = h.session
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        assert (session.turn_id, session.active_response_id) == (0, None)

        # The model opens a future turn before turn 0 sent a terminal signal.
        events = await h.deliver_and_settle(tts_output(request_id, text="嗯，", turn_id=future_turn))
        assert "response.created" in types(events)
        assert (session.turn_id, session.active_response_turn_id) == (future_turn, future_turn)
        assert session.fence == session.accepted_fence
        assert session.perf is not None
        turns = {turn["turn_id"]: turn for turn in session.perf.snapshot()["turns"]}
        assert turns[0]["status"] == "listen"
        # Completing a skipped turn only closes existing timing records.
        assert set(turns) == {0, future_turn}
        assert turns[future_turn]["status"] == "open"
        assert turns[future_turn]["response_ids"] == [session.active_response_id]

        # A delayed terminal for the superseded turn must not close the new one.
        response_id = session.active_response_id
        await _send_model_result_and_settle(h, _terminal_listen_result(request_id, 0))
        assert session.active_response_id == response_id
        assert session.turn_id == future_turn
        turns = {turn["turn_id"]: turn for turn in session.perf.snapshot()["turns"]}
        assert set(turns) == {0, future_turn}
        assert turns[future_turn]["status"] == "open"

        submissions = len(h.port.submissions)
        events = await h.run(append_audio())
        assert "error" not in types(events)
        assert len(h.port.submissions) == submissions + 1
        assert session.fence == session.accepted_fence
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_future_model_turn_while_an_older_response_drains_keeps_ownership() -> None:
    async with _turn_harness() as h:
        session = h.session
        session.capabilities = replace(session.capabilities, supports_concurrent_turn_requests=True)
        first = await _append_turn(h, response=True)
        old_response = session.active_response_id
        assert old_response is not None
        drain_id = h.manager.stage_request_id(session.fence, stage_id=1, resumable=False)
        session.bind_stage_request(1, drain_id, fence=session.fence)
        session.bind_draining_request(drain_id, old_response)
        session.snapshot_active_response_for_drain()
        session.complete_model_turn(first.fence.turn_id)
        current_response = session.begin_response(turn_id=1)
        h.runner.emit({"type": "response.created", "response_id": current_response})
        second = await _append_turn(h)

        # A draining request is bound to its old response even if its metadata
        # announces a later model turn; it cannot reserve a new response.
        events = await _send_model_result_and_settle(
            h, {"data_plane_request_id": drain_id, "model_turn_id": 2, "text": " tail"}
        )
        assert "response.created" not in types(events)
        assert find(events, "response.output_audio_transcript.delta").response_id == old_response
        assert session.active_response_id == current_response
        assert session.turn_id == 1
        assert session.fence == session.accepted_fence

        # A future-turn output from the live request advances the fence while
        # leaving the older drain attached to its own response.
        events = await _send_model_result_and_settle(
            h, {"data_plane_request_id": second.request_id, "model_turn_id": 2, "text": "new turn"}
        )
        assert find(events, "response.created").response_id == session.active_response_id
        assert session.active_response_id not in (old_response, current_response)
        assert session.response_id_for_request(drain_id) == old_response
        assert session.turn_id == 2
        assert session.fence == session.accepted_fence
        submissions = len(h.port.submissions)
        assert "error" not in types(await h.run(append_audio()))
        assert len(h.port.submissions) == submissions + 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "state,explicit_turn",
    [
        ("unbound", True),
        ("unbound", False),
        ("bound", True),
        ("bound", False),
        ("response", True),
        ("response", False),
        ("resumable", True),
    ],
)
async def test_terminal_listen_advances_and_allows_next_response(state: str, explicit_turn: bool) -> None:
    async with _turn_harness() as h:
        session = h.session
        if state == "resumable":
            session.capabilities = replace(session.capabilities, supports_core_resumable_request=True)
        first = await _append_turn(h, response=state == "response")
        if state == "resumable":
            assert duplex_turn_id_from_request_id(first.request_id) is None
        response_id = session.active_response_id
        if state == "response":
            assert response_id is not None
            assert h.runner.model.response_continuations_remaining(response_id)
        else:
            assert response_id is None
            if state == "bound":
                session.bind_response_turn(first.fence.turn_id)
        turn = first.fence.turn_id
        events = await _send_model_result_and_settle(
            h, _terminal_listen_result(first.request_id, turn if explicit_turn else None)
        )
        if response_id is not None:
            assert "response.listen" in types(events)
            assert find(events, "response.done").response_id == response_id
        else:
            assert types(events) == ["response.listen"]
        assert (session.turn_id, session.fence.turn_id, session.active_response_id) == (turn + 1, turn + 1, None)
        second = await _append_turn(h, response=True)
        assert second.fence.turn_id == turn + 1
        if state != "resumable":
            assert second.request_id != first.request_id and f"-turn{turn + 1}" in second.request_id


@pytest.mark.asyncio
@pytest.mark.parametrize("next_response", [False, True], ids=["before-next-append", "during-next-response"])
async def test_late_terminal_listen_of_a_completed_turn_is_ignored(
    monkeypatch: pytest.MonkeyPatch, next_response: bool
) -> None:
    async with _turn_harness() as h:
        session = h.session
        committed: list[str] = []
        monkeypatch.setattr(
            h.runner.plugin,
            "commit_model_context",
            lambda *, session_id, assistant_text: committed.append(assistant_text),
        )
        first = await _append_turn(h)
        turn, epoch = first.fence.turn_id, session.epoch
        listen = {**_terminal_listen_result(first.request_id, turn), "model_context_text": "<silent>"}
        await _send_model_result_and_settle(h, listen)
        assert (session.turn_id, committed) == (turn + 1, ["<silent>"])
        aborts = len(h.port.aborts)
        if next_response:
            second = await _append_turn(h, response=True)
            assert second.request_id != first.request_id
            # Unbind the request so request-id filtering cannot hide the late-listen bug.
            await _send_model_result_and_settle(h, {"is_buffering": True, "data_plane_request_id": second.request_id})
            assert session.active_request_id is None
        response_id = session.active_response_id
        assert session.epoch == epoch
        assert await _send_model_result_and_settle(h, listen) == []
        assert committed == ["<silent>"] and len(h.port.aborts) == aborts
        assert (session.turn_id, session.active_response_id, session.epoch) == (turn + 1, response_id, epoch)
        if not next_response:
            assert f"-turn{turn + 1}" in (await _append_turn(h)).request_id


@pytest.mark.asyncio
@pytest.mark.parametrize("close", [False, True], ids=["replace-owner", "begin-close"])
async def test_terminal_listen_rechecks_state_after_abort(close: bool) -> None:
    async with _turn_harness() as h:
        session = h.session
        first = await _append_turn(h, response=True)
        turn, old_response = first.fence.turn_id, session.active_response_id
        model_state = h.runner.model_state
        model_state.continuation_owner_id, model_state.continuation_units = f"response:{old_response}", 2
        resources = dict(session.request_resources)
        h.port.abort_gate = asyncio.Event()
        pending = asyncio.create_task(
            h.runner.model._send_one_model_output_event(
                _terminal_listen_result(first.request_id, turn), expected_epoch=session.epoch
            )
        )
        try:
            await asyncio.wait_for(h.port.abort_started.wait(), timeout=2.0)
            assert not pending.done()
            assert session.turn_id == turn + 1
            assert (model_state.continuation_owner_id, model_state.continuation_units) == (None, 0)
            if close:
                h.runner._begin_close("client_close")
            else:
                session.end_response(commit_text=False, preserve_request=True)
                new_response = session.begin_response(turn_id=turn + 1)
                new_request = h.manager.stage_request_id(session.fence, stage_id=0, resumable=False)
                session.bind_request(new_request)
                session.bind_stage_request(0, new_request, fence=session.fence)
                model_state.continuation_owner_id, model_state.continuation_units = f"response:{new_response}", 1
            h.port.abort_gate.set()
            await asyncio.wait_for(pending, timeout=2.0)
            events = await h.settle()
            assert "response.done" not in types(events)
            if close:
                assert session.state == DuplexSessionState.CLOSING
                assert (session.turn_id, session.active_response_id) == (turn + 1, old_response)
                assert session.request_resources == resources and h.port.cleanups == []
            else:
                assert (session.active_response_id, session.active_response_turn_id) == (new_response, turn + 1)
                assert session.active_request_id == new_request and (0, new_request) in session.request_resources
                assert model_state.continuation_owner_id == f"response:{new_response}"
                assert model_state.continuation_units == 1
                assert (h.port.aborts, h.port.cleanups) == ([[first.request_id]], [([first.request_id], False)])
        finally:
            h.port.abort_gate.set()
            await asyncio.gather(pending, return_exceptions=True)


@pytest.mark.asyncio
async def test_terminal_listen_does_not_advance_when_its_emit_overflows() -> None:
    async with _turn_harness(runtime_config=DuplexSessionRuntimeConfig(max_pending_output_events_per_session=8)) as h:
        session = h.session
        first = await _append_turn(h)
        for _ in range(8):
            h.manager.emit(session, [AudioDelta(response_id="resp-held", delta="AAAA")])
        assert not h.runner.run.closing and h.output_buffer.pending_events == 8
        await h.runner.model._send_one_model_output_event(
            _terminal_listen_result(first.request_id, first.fence.turn_id), expected_epoch=session.epoch
        )
        assert h.runner.run.closing and h.runner.run.close_reason == "output_backpressure"
        assert session.turn_id == first.fence.turn_id
        assert (h.port.aborts, h.port.cleanups) == ([], [])
        events = await h.settle()
        assert (find(events, "error").code, find(events, "session.closed").reason) == (
            "output_backpressure",
            "output_backpressure",
        )


@pytest.mark.asyncio
async def test_terminal_listen_preserves_an_older_draining_response(monkeypatch: pytest.MonkeyPatch) -> None:
    async with _turn_harness() as h:
        session = h.session
        session.capabilities = replace(session.capabilities, supports_concurrent_turn_requests=True)
        committed: list[str] = []
        monkeypatch.setattr(
            h.runner.plugin,
            "commit_model_context",
            lambda *, session_id, assistant_text: committed.append(assistant_text),
        )
        first = await _append_turn(h, response=True)
        turn, old_response = first.fence.turn_id, session.active_response_id
        assert old_response is not None
        drain_id = h.manager.stage_request_id(session.fence, stage_id=1, resumable=False)
        session.bind_stage_request(1, drain_id, fence=session.fence)
        session.bind_draining_request(drain_id, old_response)
        session.snapshot_active_response_for_drain()
        session.complete_model_turn(turn)
        new_response = session.begin_response(turn_id=turn + 1)
        h.runner.emit({"type": "response.created", "response_id": new_response})
        second = await _append_turn(h)
        events = await _send_model_result_and_settle(
            h, {**_terminal_listen_result(drain_id, turn), "model_context_text": "old context"}
        )
        assert events == [] and committed == ["old context"]
        assert (session.active_response_id, session.response_id_for_request(drain_id)) == (new_response, old_response)
        assert h.port.aborts == []
        events = await _send_model_result_and_settle(h, _terminal_listen_result(second.request_id, turn + 1))
        assert (find(events, "response.done").response_id, session.turn_id) == (new_response, turn + 2)
        assert session.response_id_for_request(drain_id) == old_response and (1, drain_id) in session.request_resources
        assert session.assistant_transcript(old_response) == "hello" and h.port.aborts == [[second.request_id]]
        events = await _send_model_result_and_settle(
            h, {"data_plane_request_id": drain_id, "model_turn_id": turn, "text": " tail", "end_of_turn": True}
        )
        assert find(events, "response.output_audio_transcript.delta").response_id == old_response
        assert find(events, "response.done").response_id == old_response
        assert session.assistant_transcript(old_response) == "hello tail"
        assert session.active_response_id is None and not session.is_draining_request(drain_id)
        assert (1, drain_id) not in session.request_resources


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupt", [commands.BargeIn(), commands.CancelResponse()], ids=["barge-in", "cancel"])
@pytest.mark.parametrize("next_response", [False, True], ids=["after-silence", "during-next-response"])
async def test_terminal_listen_then_interrupt_recovers(interrupt: DuplexCommand, next_response: bool) -> None:
    async with _turn_harness() as h:
        session = h.session
        first = await _append_turn(h)
        turn = first.fence.turn_id
        await _send_model_result_and_settle(h, _terminal_listen_result(first.request_id, turn))
        assert session.turn_id == turn + 1
        reply = await _append_turn(h, response=True) if next_response else None
        if reply:
            assert reply.request_id != first.request_id and reply.fence.turn_id == turn + 1
        response_id, epoch = session.active_response_id, session.epoch
        events = await h.run(interrupt)
        if reply:
            done = [e for e in events if e.type == "response.done"]
            assert len(done) == 1 and (done[0].response_id, done[0].status) == (response_id, "cancelled")
            assert any(reply.request_id in ids for ids in h.port.aborts)
            assert any(reply.request_id in ids and abort for ids, abort in h.port.cleanups)
        else:
            assert "response.done" not in types(events) and len(h.port.submissions) == 1
        idle_cancel = not next_response and isinstance(interrupt, commands.CancelResponse)
        if idle_cancel:
            assert types(events) == ["error"] and events[0].code == "response_not_active"
        else:
            assert "error" not in types(events)
        assert session.epoch == epoch + int(not idle_cancel) and session.active_response_id is None
        if reply:
            aborts = len(h.port.aborts)
            await h.runner.model._send_one_model_output_event(
                _terminal_listen_result(first.request_id, turn), expected_epoch=epoch
            )
            h.deliver(tts_output(reply.request_id, text="late", turn_id=reply.fence.turn_id, epoch=epoch), epoch=epoch)
            assert await h.settle() == [] and len(h.port.aborts) == aborts
        else:
            assert session.turn_id == turn + 1
        recovered = await _append_turn(h)
        assert recovered.request_id not in {first.request_id, reply.request_id if reply else first.request_id}
        if reply:
            assert recovered.fence.epoch == epoch + 1
        else:
            assert recovered.fence.turn_id == turn + 1
        events = await h.deliver_and_settle(
            tts_output(recovered.request_id, turn_id=recovered.fence.turn_id, epoch=session.epoch, turn_end=True)
        )
        assert "response.output_audio.delta" in types(events)
        if reply:
            assert "response.output_audio_transcript.delta" in types(events)
        assert find(events, "response.done").status == "completed" and session.active_response_id is None


@pytest.mark.asyncio
@pytest.mark.parametrize("next_response", [False, True], ids=["after-silence", "during-next-response"])
async def test_close_after_terminal_listen_releases_the_session(next_response: bool) -> None:
    async with _turn_harness() as h:
        session = h.session
        first = await _append_turn(h)
        turn = first.fence.turn_id
        await _send_model_result_and_settle(h, _terminal_listen_result(first.request_id, turn))
        assert sum(first.request_id in ids for ids, _ in h.port.cleanups) == 1
        reply = await _append_turn(h, response=True) if next_response else None
        if reply:
            assert reply.request_id != first.request_id
        await h.manager.handle(
            CloseDuplexSessionMessage(control_id="c-close", session_id=SESSION_ID, reason="client_close")
        )
        result = await asyncio.wait_for(h.results.get(), timeout=2.0)
        events = await h.settle()
        assert result.ok and result.operation == "close"
        assert types(events).count("session.closed") == 1 and "response.listen" not in types(events)
        assert session.state == DuplexSessionState.CLOSED and session.active_response_id is None
        assert not session.request_resources and SESSION_ID not in h.manager.runners and not h.manager._closing
        assert sum(first.request_id in ids for ids, _ in h.port.cleanups) == 1
        if reply:
            assert any(reply.request_id in ids and abort for ids, abort in h.port.cleanups)
        h.deliver(tts_output(reply.request_id if reply else first.request_id, turn_id=turn + 1))
        assert await h.settle() == []
        events = await h.run(commands.Heartbeat(event_id="evt-after-close"))
        assert types(events) == ["error"] and events[0].code == "unknown_session"


@pytest.mark.asyncio
@pytest.mark.parametrize("budget_spent", [False, True], ids=["continuations-left", "budget-spent"])
async def test_terminal_listen_preserves_manual_turn_lifecycle(budget_spent: bool) -> None:
    async with _turn_harness(auto_response=False) as h:
        session = h.session
        await h.run(append_audio())
        assert h.port.submissions == []
        await h.run(commands.Commit(create_response=True))
        first = h.port.submissions[-1].context
        response_id, turn = session.active_response_id, session.turn_id
        assert response_id is not None
        if budget_spent:
            h.runner.model_state.continuation_owner_id = f"response:{response_id}"
            h.runner.model_state.continuation_units = h.runner.model._RESPONSE_MAX_CONTINUATION_UNITS
        events = await _send_model_result_and_settle(h, _terminal_listen_result(first.request_id, turn))
        assert types(events).count("response.listen") == types(events).count("response.done") == 1
        assert find(events, "response.done").response_id == response_id
        assert session.active_response_id is None and session.active_request_id is None
        assert (session.turn_id, len(h.port.submissions)) == (turn, 1)
        assert h.port.aborts == [[first.request_id]] and sum(first.request_id in ids for ids, _ in h.port.cleanups) == 1
        await h.run(append_audio())
        assert len(h.port.submissions) == 1
        await h.run(commands.Commit(create_response=True))
        reply = h.port.submissions[-1].context
        assert len(h.port.submissions) == 2
        events = await h.deliver_and_settle(tts_output(reply.request_id, turn_id=reply.fence.turn_id, finished=True))
        assert find(events, "response.done").status == "completed" and "response.output_audio.delta" in types(events)


@pytest.mark.asyncio
async def test_forced_response_first_silence_unit_opens_the_assistant_turn() -> None:
    """The first silence unit of a response.create-owned response must carry
    ``open_assistant_turn`` so the model can release a stale turn-ended latch
    (left set by a truncated prior turn) and actually answer.

    The recognition CI sessions run with auto-responds enabled and hit exactly
    this path, so the marker must be tied to the explicitly created response,
    not to the session mode (silence continuations only run in auto sessions
    anyway -- a manual session's listen clears the active request first).
    """
    h = await open_harness(extra_body={"force_listen_count": 0})
    try:
        for _ in range(7):
            await h.run(append_audio(3200, value=0.05))
        await h.run(commands.Commit(create_response=True))
        first = h.port.submissions[-1].context
        assert h.session.active_response_id is not None
        submissions_before = len(h.port.submissions)

        def silence_payload(index: int) -> dict:
            duplex = h.port.submissions[index].prompt["model_intermediate_buffer"]["duplex"]
            return duplex["payload"]

        listen = listen_output(first.request_id)
        listen.finished = False
        await h.deliver_and_settle(
            listen,
            stage_id=0,
            segment_finished=True,
            segment_token_ids=[11, 12, LISTEN_TOKEN_ID],
            segment_output_metadata={"meta.listen_token_id": LISTEN_TOKEN_ID},
        )
        assert len(h.port.submissions) == submissions_before + 1
        assert silence_payload(submissions_before).get("open_assistant_turn") is True

        # Later units of the same response do not repeat the marker.
        second = h.port.submissions[-1].context
        listen_again = listen_output(second.request_id)
        listen_again.finished = False
        await h.deliver_and_settle(
            listen_again,
            stage_id=0,
            segment_finished=True,
            segment_token_ids=[11, 12, LISTEN_TOKEN_ID],
            segment_output_metadata={"meta.listen_token_id": LISTEN_TOKEN_ID},
        )
        assert len(h.port.submissions) == submissions_before + 2
        assert "open_assistant_turn" not in silence_payload(submissions_before + 1)
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_auto_response_silence_unit_has_no_turn_marker() -> None:
    """Engine-owned auto responses must not carry the open-turn marker."""
    h = await open_harness()
    try:
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        await h.deliver_and_settle(tts_output(request_id, samples=24000, text="hello"))
        assert h.session.active_response_id is not None
        submissions_before = len(h.port.submissions)

        listen = listen_output(request_id)
        listen.finished = False
        await h.deliver_and_settle(
            listen,
            stage_id=0,
            segment_finished=True,
            segment_token_ids=[11, 12, LISTEN_TOKEN_ID],
            segment_output_metadata={"meta.listen_token_id": LISTEN_TOKEN_ID},
        )
        assert len(h.port.submissions) == submissions_before + 1
        duplex = h.port.submissions[-1].prompt["model_intermediate_buffer"]["duplex"]
        assert "open_assistant_turn" not in duplex["payload"]
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_listen_decision_on_a_resumable_request_keeps_the_turn_going() -> None:
    """Same unfinished listen, budget left: it must schedule the next unit.

    A non-terminal auto-response listen is answered with the next silence
    unit, not with a ``response.listen`` event, so the submission is the
    observable. Before the fix the projector saw ``finished=False`` and
    yielded nothing: no silence unit, the response left open with nothing in
    flight -- the same hang, one unit earlier.
    """
    h = await open_harness()
    try:
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        await h.deliver_and_settle(tts_output(request_id, samples=24000, text="hello"))
        response_id = h.session.active_response_id
        assert response_id is not None
        submissions_before = len(h.port.submissions)

        listen = listen_output(request_id)
        listen.finished = False
        events = await h.deliver_and_settle(
            listen,
            stage_id=0,
            segment_finished=True,
            segment_token_ids=[11, 12, LISTEN_TOKEN_ID],
            segment_output_metadata={"meta.listen_token_id": LISTEN_TOKEN_ID},
        )

        assert not [event for event in events if event.type == "error"], types(events)
        assert len(h.port.submissions) == submissions_before + 1, "the next silence unit was not scheduled"
        assert h.runner.model_state.continuation_units == 1
        assert h.session.active_response_id == response_id
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_tts_segment_end_schedules_a_silence_continuation_unit() -> None:
    h = await open_harness()
    try:
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        await h.deliver_and_settle(tts_output(request_id, samples=24000, text="hello"))
        await h.deliver_and_settle(
            tts_output(request_id, samples=48000, text="hello", tts_is_last_chunk=True, finished=True)
        )

        assert len(h.port.submissions) == 2
        silence = h.port.submissions[1]
        assert silence.already_submitted is True
        duplex = silence.prompt["model_intermediate_buffer"]["duplex"]
        assert duplex["seq"] == 2
        assert duplex["payload"]["duplex_turn_id"] == 0
        assert set(base64.b64decode(duplex["payload"]["audio"])) == {0}
        assert h.runner.model_state.continuation_units == 1
        # The response stays open across the segment boundary.
        assert h.session.active_response_id is not None
    finally:
        await close_harness(h)


@pytest.mark.asyncio
@pytest.mark.parametrize("budget_spent", [False, True], ids=["one-continuation-left", "budget-spent"])
async def test_audio_segment_end_respects_the_continuation_limit(budget_spent: bool, reference_audio_uri: str) -> None:
    h = await open_harness(stage_count=3, modalities=("text", "audio"), extra_body={"ref_audio": reference_audio_uri})
    try:
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        audio = await h.deliver_and_settle(tts_output(request_id), stage_id=2)
        assert "response.output_audio.delta" in types(audio)
        response_id = h.session.active_response_id
        assert response_id is not None
        model_state = h.runner.model_state
        limit = h.runner.model._AUTO_RESPONSE_MAX_CONTINUATION_UNITS
        model_state.continuation_owner_id = f"response:{response_id}"
        model_state.continuation_units = limit if budget_spent else limit - 1
        submissions_before = len(h.port.submissions)

        events = await h.deliver_and_settle(
            tts_output(request_id, samples=48000, tts_is_last_chunk=True, finished=True), stage_id=2
        )

        assert "error" not in types(events)
        if budget_spent:
            assert types(events).count("response.done") == 1
            done = find(events, "response.done")
            assert done.response_id == response_id
            assert done.status == "incomplete"
            assert done.response["status_details"] == {"type": "incomplete", "reason": "continuation_limit"}
            assert find(events, "response.listen").details["reason"] == "continuation_limit"
            assert h.session.active_response_id is None
            assert model_state.continuation_units == 0
            assert len(h.port.submissions) == submissions_before
            assert not any(message.get("role") == "assistant" for message in h.session.history)
            # Audio already sent still needs its ACK; the zero-audio cleanup
            # must not retire this response's transcript or playback cursor.
            assert response_id in h.session._conversation.assistant_response_snapshots
            assert response_id in h.session._playback.by_response
            assert h.session.playback_for_response(response_id).committed_ms == 0
            ack = await h.run(commands.AckPlayback(response_id=response_id, played_ms=2000))
            assert types(ack) == ["playback.acknowledged"]
            assert response_id not in h.session._playback.by_response
            assert response_id not in h.session._conversation.assistant_response_snapshots
        else:
            assert "response.done" not in types(events)
            assert h.session.active_response_id == response_id
            assert model_state.continuation_units == limit
            assert len(h.port.submissions) == submissions_before + 1
            payload = h.port.submissions[-1].prompt["model_intermediate_buffer"]["duplex"]["payload"]
            assert payload["force_listen"] is True
    finally:
        await close_harness(h)


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["tts_segment", "model_listen"])
async def test_silent_capped_three_stage_reply_rejects_late_playback_ack(ending: str, reference_audio_uri: str) -> None:
    h = await open_harness(stage_count=3, modalities=("text", "audio"), extra_body={"ref_audio": reference_audio_uri})
    try:
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        # Let the real model channel open a response from pending transcript
        # text while the three-stage deployment has produced no audio.
        await h.runner.model._send_one_model_output_event(
            {
                "data_plane_request_id": request_id,
                "model_turn_id": h.session.turn_id,
                "stage_role": "tts",
                "text": "not yet spoken",
            }
        )
        await h.settle()
        response_id = h.session.active_response_id
        assert response_id is not None
        assert h.session.capabilities.emits_audio
        assert h.session.playback_for_response(response_id).sent_ms == 0
        assert h.session.playback_for_response(response_id).generated_ms == 0
        h.runner.model_state.continuation_owner_id = f"response:{response_id}"
        h.runner.model_state.continuation_units = h.runner.model._AUTO_RESPONSE_MAX_CONTINUATION_UNITS

        if ending == "tts_segment":
            events = await h.deliver_and_settle(
                tts_output(request_id, samples=0, text="", tts_is_last_chunk=True), stage_id=2
            )
        else:
            output = listen_output(request_id)
            output.finished = False
            events = await h.deliver_and_settle(output, stage_id=0, segment_finished=True)
        done = find(events, "response.done")
        assert done.response_id == response_id
        assert done.status == "incomplete"
        assert done.response["status_details"] == {"type": "incomplete", "reason": "continuation_limit"}
        assert response_id not in h.session._playback.by_response
        assert response_id not in h.session._conversation.assistant_response_snapshots
        assert f"item_{response_id}" not in h.session._conversation.history_item_placeholders
        assert not any(message.get("role") == "assistant" for message in h.session.history)
        history_before = tuple(h.session.history)

        ack = await h.run(commands.AckPlayback(response_id=response_id, played_ms=0))
        assert types(ack) == ["error"]
        assert ack[0].code == "playback_item_not_found"
        assert response_id not in h.session._playback.by_response
        assert tuple(h.session.history) == history_before
    finally:
        await close_harness(h)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_before_audio", [False, True], ids=["late-audio", "cancel-before-audio"])
async def test_short_three_stage_unit_before_first_audio(reference_audio_uri: str, cancel_before_audio: bool) -> None:
    h = await open_harness(stage_count=3, modalities=("text", "audio"), extra_body={"ref_audio": reference_audio_uri})
    try:
        await h.run(append_audio(samples=16001))
        committed = find(await h.run(commands.Commit()), "input_audio_buffer.committed")
        session = h.session
        request_id, turn_id, epoch = h.stage0_request_id(), session.turn_id, session.epoch
        output = listen_output(request_id)
        output.finished = False
        output.outputs[0].text = "hello"
        output.outputs[0].token_ids = [LISTEN_TOKEN_ID]
        output.outputs[0].cumulative_token_ids = [LISTEN_TOKEN_ID, 8, 100, 9, LISTEN_TOKEN_ID]
        output.multimodal_output["special_token_ids"] = {
            "speak_token_id": 8,
            "turn_eos_token_id": 9,
            "listen_token_id": LISTEN_TOKEN_ID,
        }
        assert not h.deliver(
            output,
            stage_id=0,
            model_turn_id=turn_id,
            segment_finished=True,
            segment_token_ids=[LISTEN_TOKEN_ID],
            segment_output_metadata={
                "segment_output_token_count": 4,
                "meta.duplex_input_item_id_utf8": torch.tensor(list(committed.item_id.encode()), dtype=torch.uint8),
            },
        )
        processed = find(await h.settle(), "duplex.input.processed").to_realtime()["event"]
        assert processed["item_id"] == committed.item_id
        assert processed["model_listen"] is False
        assert session.active_response_id is None
        assert not session._playback.by_response

        if cancel_before_audio:
            events = await h.run(commands.CancelResponse())
            assert types(events) == ["error"]
            assert events[0].code == "response_not_active"
            assert session.epoch == epoch
        events = await h.deliver_and_settle(
            tts_output(request_id, text="hello", tts_is_last_chunk=True, turn_end=True, turn_id=turn_id, epoch=epoch),
            stage_id=2,
            epoch=epoch,
        )
        created = find(events, "response.created").to_realtime()["response"]["metadata"]["duplex_event"]
        assert created["model_turn_id"] == processed["model_turn_id"] == turn_id
        response_id = find(events, "response.output_audio.delta").response_id
        assert response_id is not None
        assert find(events, "response.done").response_id == response_id
        assert find(events, "response.done").status == "completed"
        ack = await h.run(commands.AckPlayback(response_id=response_id, played_ms=1000))
        assert "error" not in types(ack)
        assert find(ack, "playback.acknowledged").details["item_id"] == f"item_{response_id}"
        assert {"role": "assistant", "content": "hello"} in session.history
        _assert_released(session, response_id)
        assert session.active_response_id is None
    finally:
        await close_harness(h)


@pytest.mark.asyncio
@pytest.mark.parametrize("auto_response", [False, True], ids=["explicit", "auto"])
@pytest.mark.parametrize("budget_spent", [False, True], ids=["continuations-left", "budget-spent"])
async def test_audio_turn_end_completes_regardless_of_continuation_budget(
    auto_response: bool, budget_spent: bool, reference_audio_uri: str
) -> None:
    h = await open_harness(
        auto_response=auto_response,
        stage_count=3,
        modalities=("text", "audio"),
        extra_body={"ref_audio": reference_audio_uri},
    )
    try:
        await h.run(append_audio())
        if not auto_response:
            await h.run(commands.Commit(create_response=True))
        request_id = h.stage0_request_id()
        audio = await h.deliver_and_settle(tts_output(request_id), stage_id=2)
        assert "response.output_audio.delta" in types(audio)
        response_id = h.session.active_response_id
        assert response_id is not None
        model = h.runner.model
        limit = model._AUTO_RESPONSE_MAX_CONTINUATION_UNITS if auto_response else model._RESPONSE_MAX_CONTINUATION_UNITS
        h.runner.model_state.continuation_owner_id = f"response:{response_id}"
        h.runner.model_state.continuation_units = limit if budget_spent else 0
        submissions_before = len(h.port.submissions)

        events = await h.deliver_and_settle(
            tts_output(request_id, samples=48000, tts_is_last_chunk=True, finished=True, turn_end=True), stage_id=2
        )

        assert "error" not in types(events)
        assert types(events).count("response.done") == 1
        done = find(events, "response.done")
        assert done.response_id == response_id
        assert done.status == "completed"
        assert done.response["status_details"] == {"type": "completed", "reason": "stop"}
        assert h.session.active_response_id is None
        assert len(h.port.submissions) == submissions_before
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_explicit_speech_response_still_reports_a_stage0_listen() -> None:
    h = await open_harness(auto_response=False)
    try:
        await h.run(append_audio())
        await h.run(commands.Commit(create_response=True))
        request_id = h.stage0_request_id()
        submissions = len(h.port.submissions)

        events = await h.deliver_and_settle(listen_output(request_id))

        assert "response.listen" in types(events)
        assert len(h.port.submissions) == submissions
        assert h.session.active_request_id is None
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_explicit_response_does_not_continue_on_an_empty_tts_segment_end() -> None:
    h = await open_harness(auto_response=False)
    try:
        await h.run(append_audio())
        await h.run(commands.Commit(create_response=True))
        request_id = h.stage0_request_id()
        response_id = h.session.active_response_id
        await h.deliver_and_settle(tts_output(request_id, samples=24000, text="hello"))
        submissions = len(h.port.submissions)

        await h.deliver_and_settle(tts_output(request_id, samples=0, text="", tts_is_last_chunk=True))

        assert len(h.port.submissions) == submissions
        assert h.runner.model_state.continuation_units == 0
        assert h.session.active_response_id == response_id
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_speech_after_silence_continuation_is_not_the_first_audio_window() -> None:
    """VISION then generated silence consumes the 1035 ms window.

    Two buffered seconds of later speech are two normal chunks (25 slots),
    not the single first-window unit (13).
    """
    h = await open_harness()
    try:
        await h.run(commands.AppendAudio(format="pcm_f32le", sample_rate_hz=16000, video_frames=("frame",)))
        request_id = h.stage0_request_id()
        await h.deliver_and_settle(tts_output(request_id, samples=24000, text="hello"))
        await h.deliver_and_settle(
            tts_output(request_id, samples=48000, text="hello", tts_is_last_chunk=True, finished=True)
        )
        assert h.runner.model_state.audio_buffer._audio_window_started is True
        assert h.session.active_response_id is not None
        h.session.config.overlap_policy = "barge_in_on_speech"

        await h.run(
            commands.AppendAudio(
                audio=pcm_f32(32000),
                format="pcm_f32le",
                sample_rate_hz=16000,
                is_speech=True,
                hints={"overlap_action": "listen"},
            )
        )
        assert h.runner.model_state.audio_buffer.pending_byte_count == 32000 * 4
        before = len(h.port.submissions)
        await h.run(commands.Commit(create_response=False))
        if len(h.port.submissions) == before:
            await h.deliver_and_settle(tts_output(request_id, samples=0, text="", finished=True, turn_end=True))
        speech = h.port.submissions[before:]
        assert len(speech) == 1
        payload = speech[0].prompt["model_intermediate_buffer"]["duplex"]["payload"]
        assert "first_audio_window" not in payload
        assert len(speech[0].prompt["prompt_token_ids"]) == 25
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_answer_continues_when_the_segment_end_arrives_before_the_answer() -> None:
    """A continuation planned for the model turn is re-aimed at the answer that opened (#7729)."""
    h = await open_harness()
    try:
        for _ in range(4):
            await h.run(append_audio())
        request_id = h.stage0_request_id()

        # A TTS segment ends with no text or audio before any response exists.
        # This schedules a continuation, which waits for up to one chunk period.
        h.deliver(tts_output(request_id, samples=0, text="", tts_is_last_chunk=True))
        await asyncio.sleep(0.1)

        # During that wait the last real units arrive and the answer starts.
        h.submit(append_audio())
        await asyncio.sleep(0.1)
        h.deliver(tts_output(request_id, samples=24000, text="no"))
        await asyncio.sleep(0.1)
        h.submit(append_audio())
        h.submit(commands.Commit())
        await h.settle(timeout_s=5.0)

        # More of the answer. Its segment only ends after another unit is processed.
        for samples, text in ((48000, "no fi"), (72000, "no fight, bu"), (96000, "no fight, but yes,")):
            await h.deliver_and_settle(tts_output(request_id, samples=samples, text=text))
        await h.settle(idle_s=2.5, timeout_s=8.0)

        assert h.session.active_response_id is not None
        # 6 real units, then a silence unit that keeps the answer going.
        assert len(h.port.submissions) == 7
        assert _is_silence_unit(h.port.submissions[6])
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_a_dropped_continuation_is_not_re_aimed_across_a_barge_in() -> None:
    """The re-aim in #7729 stays inside the epoch that planned the unit.

    The next answer must open while the old continuation is still waiting out
    its chunk period, so this drives the runner with ``submit``/``deliver`` and
    short sleeps. ``run``/``settle`` would wait for that continuation to drop
    first, and then a fix that re-arms with the current epoch passes too.
    """
    h = await open_harness()
    try:
        for _ in range(2):
            await h.run(append_audio())
        request_id = h.stage0_request_id()

        # Plan a continuation for the model turn of epoch 0. It waits for up to
        # one chunk period (1 s) before it submits.
        h.deliver(tts_output(request_id, samples=0, text="", tts_is_last_chunk=True))
        await asyncio.sleep(0.1)

        # The user barges in while it waits, and the next turn opens its own answer.
        h.submit(commands.BargeIn())
        await asyncio.sleep(0.1)
        assert h.session.epoch == 1
        h.submit(append_audio())
        await asyncio.sleep(0.1)
        assert any(task.get_name() == "duplex-continue" and not task.done() for task in h.runner._background_tasks), (
            "the old continuation should still be waiting when the new answer opens"
        )
        h.deliver(tts_output(h.stage0_request_id(), samples=24000, text="hi", epoch=1))
        await h.settle(idle_s=2.5, timeout_s=8.0)

        assert h.session.epoch == 1
        assert h.session.active_response_id is not None
        assert [s for s in h.port.submissions if _is_silence_unit(s)] == []
    finally:
        await close_harness(h)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reason", "code"),
    [
        ("boom", "runtime_data_plane_stream_failed"),
        ("context_length_exceeded: prompt too long", "context_length_exceeded"),
    ],
)
async def test_stage_failure_fails_the_active_response(reason, code) -> None:
    h = await open_harness()
    try:
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        await h.deliver_and_settle(tts_output(request_id, samples=24000, text="hello"))

        h.runner.on_stage_failure(1, RuntimeError(reason))
        events = await h.settle()
        assert types(events)[0] == "error"
        assert events[0].code == code
        done = find(events, "response.done")
        assert done.status == "failed"
        assert done.response["status_details"]["reason"] == code
        assert h.session.active_response_id is None
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_stage_failure_on_draining_request_fails_that_response_only() -> None:
    """Overlapped: a draining older request failure must not wipe the active response."""
    from dataclasses import replace

    h = await open_harness()
    try:
        h.session.capabilities = replace(h.session.capabilities, supports_concurrent_turn_requests=True)
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        await h.deliver_and_settle(tts_output(request_id, samples=24000, text="hello"))
        r1 = h.session.active_response_id
        assert r1 is not None
        draining_req = "req-r1-talker-drain"
        h.session.bind_draining_request(draining_req, r1)
        # Open a newer active response while R1 TTS is still draining.
        r2 = h.session.begin_response(turn_id=(h.session.turn_id or 0) + 1)
        assert h.session.active_response_id == r2
        assert r2 != r1

        h.runner.on_stage_failure(2, RuntimeError("drain-boom"), request_id=draining_req)
        events = await h.settle()
        assert types(events)[0] == "error"
        done = find(events, "response.done")
        assert done.response_id == r1
        assert done.status == "failed"
        assert h.session.active_response_id == r2
        assert not h.session.is_draining_request(draining_req)
    finally:
        await close_harness(h)


@pytest.mark.asyncio
@pytest.mark.parametrize("termination", ["barge_in", "stage_failure"])
@pytest.mark.parametrize("deleted", [False, True])
async def test_interrupted_drain_releases_only_deleted_item_playback(termination: str, deleted: bool) -> None:
    from dataclasses import replace

    h = await open_harness()
    try:
        h.session.capabilities = replace(h.session.capabilities, supports_concurrent_turn_requests=True)
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        await h.deliver_and_settle(tts_output(request_id, samples=24000, text="hello"))
        old_response = h.session.active_response_id
        assert old_response is not None
        item_id = f"item_{old_response}"
        h.session.snapshot_active_response_for_drain()
        # Multiple stage requests can drain for the same older response.
        for draining_request in ("old-talker", "old-vocoder"):
            h.session.bind_draining_request(draining_request, old_response)
        active_response = h.session.begin_response(turn_id=h.session.turn_id + 1)
        h.runner.emit({"type": "response.created", "response_id": active_response})
        h.session.append_assistant_text("newer reply")
        h.session.mark_audio_sent(duration_ms=250)
        await h.settle()
        if deleted:
            events = await h.run(commands.DeleteItem(item_id=item_id))
            assert types(events) == ["conversation.item.deleted"]
        assert h.session.playback_for_response(old_response).sent_ms == 1000

        if termination == "barge_in":
            events = await h.run(commands.BargeIn())
            assert h.port.aborts == [[request_id, "old-talker", "old-vocoder"]]
            assert h.session.active_response_id is None
        else:
            h.runner.on_stage_failure(1, RuntimeError("drain failed"), request_id="old-talker")
            events = await h.settle()
            assert h.session.active_response_id == active_response
        done = next(event for event in events if event.type == "response.done" and event.response_id == old_response)
        assert done.status == ("cancelled" if termination == "barge_in" else "failed")
        assert done.response["metadata"]["playback"]["sent_ms"] == 1000
        assert not h.session.response_has_draining_request(old_response)
        assert h.session.playback_for_response(active_response).sent_ms == 250
        assert (old_response in h.session._playback.by_response) is not deleted

        ack = await h.run(commands.AckPlayback(response_id=old_response, played_ms=500))
        if deleted:
            assert types(ack) == ["error"]
            assert ack[0].code == "playback_item_not_found"
            assert old_response not in h.session._playback.by_response
        else:
            assert types(ack) == ["playback.acknowledged"]
            assert h.session.playback_for_response(old_response).committed_ms == 500
            events = await h.run(commands.TruncateItem(item_id=item_id, audio_end_ms=250))
            assert types(events) == ["conversation.item.truncated", "playback.acknowledged"]
            assert find(events, "playback.acknowledged").details["playback"]["committed_ms"] == 250
            assert h.session.history_item_ids[item_id]["content"] == "h"
            assert old_response not in h.session._playback.by_response
            assert old_response not in h.session._conversation.assistant_response_snapshots
            assert item_id not in h.session._conversation.hard_truncations_ms
            assert h.session.playback_for_response(active_response).sent_ms == 250
    finally:
        await close_harness(h)


@pytest.mark.asyncio
@pytest.mark.parametrize("termination", ["barge_in", "stage_failure"])
async def test_interrupted_silent_drain_releases_snapshot_cursor_and_placeholder(termination: str) -> None:
    from dataclasses import replace

    h = await open_harness()
    try:
        h.session.capabilities = replace(h.session.capabilities, supports_concurrent_turn_requests=True)
        await h.run(append_audio())
        old_response = h.session.begin_response(turn_id=h.session.turn_id)
        h.runner.emit({"type": "response.created", "response_id": old_response})
        h.session.append_assistant_text("not yet spoken")
        h.session.snapshot_active_response_for_drain()
        h.session.bind_draining_request("silent-talker", old_response)
        active_response = h.session.begin_response(turn_id=h.session.turn_id + 1)
        h.runner.emit({"type": "response.created", "response_id": active_response})
        h.session.append_assistant_text("newer reply")
        h.session.mark_audio_sent(duration_ms=250)
        await h.settle()

        if termination == "barge_in":
            events = await h.run(commands.BargeIn())
        else:
            h.runner.on_stage_failure(1, RuntimeError("silent drain failed"), request_id="silent-talker")
            events = await h.settle()
            assert h.session.active_response_id == active_response
        done = next(event for event in events if event.type == "response.done" and event.response_id == old_response)
        assert done.response["metadata"]["playback"]["sent_ms"] == 0
        assert not h.session.response_has_draining_request(old_response)
        assert old_response not in h.session._conversation.assistant_response_snapshots
        assert old_response not in h.session._playback.by_response
        assert f"item_{old_response}" not in h.session._conversation.history_item_placeholders
        assert h.session.playback_for_response(active_response).sent_ms == 250
    finally:
        await close_harness(h)


# --------------------------------------------------------------------------- #
# Turn mode (no auto response)                                                #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_turn_mode_skips_silent_chunks() -> None:
    h = await open_harness(auto_response=False)
    try:
        events = await h.run(append_audio(is_speech=False, value=0.0))
        assert types(events) == ["response.listen"]
        assert events[0].details["reason"] == "silence_or_noise"
        assert h.port.submissions == []
        projector = h.runner._require_projector()
        assert projector.input_audio_buffer_had_non_speech is True
        assert projector.input_audio_buffer_has_audio is False
        commit_events = await h.run(commands.Commit(event_id="evt-silent"))
        assert "error" not in types(commit_events), types(commit_events)
        committed = find(commit_events, "input_audio_buffer.committed")
        assert committed.details.get("empty") is True
        assert committed.details.get("no_response") is True
        assert committed.details.get("realtime_event_id") == "evt-silent"
        assert h.port.submissions == []
    finally:
        await close_harness(h)


def _video_without_audio_caps(session) -> None:
    session.capabilities = replace(
        session.capabilities,
        required_input_modalities=frozenset({"video"}),
        optional_input_modalities=frozenset({"audio"}),
        drops_vad_silence_with_video=True,
    )


def _vad_silent_mic_with_jpeg() -> commands.AppendAudio:
    """Detector-classified silence: Silero stamped ``vad`` onto a sticky-JPEG mic chunk."""
    return commands.AppendAudio(
        audio=pcm_f32(160, value=0.0),
        format="pcm_f32le",
        sample_rate_hz=16000,
        is_speech=False,
        video_frames=("frame",),
        hints={"vad": {"is_speech": False, "backend": "silero"}},
    )


@pytest.mark.asyncio
async def test_turn_mode_keeps_silent_chunks_with_video_frames() -> None:
    """Legacy non-VAD vision-follow: is_speech=false + silent PCM + JPEG still buffers."""
    h = await open_harness(auto_response=False)
    try:
        _video_without_audio_caps(h.session)
        events = await h.run(
            commands.AppendAudio(
                audio=pcm_f32(160, value=0.0),
                format="pcm_f32le",
                sample_rate_hz=16000,
                is_speech=False,
                video_frames=("frame",),
            )
        )
        assert "response.listen" not in types(events)
        assert h.runner.model_state.audio_buffer.has_pending()
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_turn_mode_keeps_video_only_chunks() -> None:
    """Frames-only observations still buffer."""
    h = await open_harness(auto_response=False)
    try:
        _video_without_audio_caps(h.session)
        events = await h.run(
            commands.AppendAudio(
                format="pcm_f32le",
                sample_rate_hz=16000,
                video_frames=("frame",),
            )
        )
        assert "response.listen" not in types(events)
        assert h.runner.model_state.audio_buffer.has_pending()
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_turn_mode_drops_vad_mic_silence_with_sticky_jpeg() -> None:
    """Detector-classified VAD silence plus a sticky JPEG is not vision-follow."""
    h = await open_harness(auto_response=False)
    try:
        _video_without_audio_caps(h.session)
        events = await h.run(_vad_silent_mic_with_jpeg())
        listen = find(events, "response.listen")
        assert listen.details["reason"] == "silence_or_noise"
        assert not h.runner.model_state.audio_buffer.has_pending()
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_turn_mode_dropped_vad_silence_with_jpeg_is_not_committable() -> None:
    h = await open_harness(auto_response=False)
    try:
        _video_without_audio_caps(h.session)
        events = await h.run(
            commands.AppendAudio(
                audio=pcm_f32(160, value=0.0),
                format="pcm_f32le",
                sample_rate_hz=16000,
                is_speech=False,
                video_frames=("frame",),
                hints={"vad": {"is_speech": False, "backend": "silero"}},
                event_id="append-silent",
            )
        )
        listen = find(events, "response.listen")
        assert listen.details["reason"] == "silence_or_noise"
        assert listen.details["input_event_id"] == "append-silent"
        projector = h.runner._require_projector()
        assert projector.input_audio_buffer_has_audio is False
        commit_events = await h.run(commands.Commit(event_id="evt-commit"))
        assert types(commit_events) == ["error"]
        assert commit_events[0].code == "input_audio_buffer_empty"
        assert commit_events[0].related_event_id == "evt-commit"
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_turn_mode_keeps_silent_vision_while_response_in_progress() -> None:
    """TTS still playing: explicit is_speech=false + silent PCM + JPEG must buffer."""
    h = await open_harness(auto_response=False)
    try:
        _video_without_audio_caps(h.session)
        h.session._response.active_response_id = "resp-tts"
        events = await h.run(
            commands.AppendAudio(
                audio=pcm_f32(160, value=0.0),
                format="pcm_f32le",
                sample_rate_hz=16000,
                is_speech=False,
                video_frames=("frame",),
            )
        )
        reasons = []
        for event in events:
            details = getattr(event, "details", None) or {}
            if isinstance(details, dict) and details.get("reason"):
                reasons.append(details["reason"])
        assert "silence_or_noise" not in reasons
        assert h.runner.model_state.audio_buffer.has_pending()
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_turn_mode_drops_sticky_mic_silence_while_response_in_progress() -> None:
    """TTS still playing: VAD mic silence plus a JPEG must drop, not accumulate as the next turn."""
    h = await open_harness(auto_response=False)
    try:
        _video_without_audio_caps(h.session)
        h.session._response.active_response_id = "resp-tts"
        events = await h.run(_vad_silent_mic_with_jpeg())
        reasons = []
        for event in events:
            details = getattr(event, "details", None) or {}
            if isinstance(details, dict) and details.get("reason"):
                reasons.append(details["reason"])
        assert "silence_or_noise" in reasons
        assert not h.runner.model_state.audio_buffer.has_pending()

        events = await h.run(
            commands.AppendAudio(
                format="pcm_f32le",
                sample_rate_hz=16000,
                video_frames=("frame",),
            )
        )
        assert h.runner.model_state.audio_buffer.has_pending()
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_overlap_drop_preserves_uncommitted_video() -> None:
    h = await open_harness(auto_response=False)
    try:
        _video_without_audio_caps(h.session)
        h.session._response.active_response_id = "resp-tts"
        await h.run(commands.AppendAudio(video_frames=("frame",), is_speech=False))
        await h.run(_vad_silent_mic_with_jpeg())
        events = await h.run(commands.Commit(is_speech=False, create_response=True))
        assert "input_audio_buffer.committed" in types(events)
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_overlap_drop_reports_discarded_append_id_without_listen() -> None:
    h = await open_harness(auto_response=False)
    try:
        _video_without_audio_caps(h.session)
        h.session._response.active_response_id = "resp-tts"
        events = await h.run(
            commands.AppendAudio(
                audio=pcm_f32(160, value=0.0),
                format="pcm_f32le",
                sample_rate_hz=16000,
                is_speech=False,
                video_frames=("frame",),
                hints={"vad": {"is_speech": False, "backend": "silero"}},
                event_id="sil-1",
            )
        )
        decision = find(events, "overlap.decision").to_realtime()
        assert decision["action"] == "drop"
        assert decision["reason"] == "silence_or_noise"
        assert decision["metadata"]["input_event_id"] == "sil-1"
        assert "response.listen" not in types(events)
        assert not h.runner.model_state.audio_buffer.has_pending()
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_turn_mode_commit_with_response_create_starts_one_response() -> None:
    h = await open_harness(auto_response=False)
    try:
        events = await h.run(append_audio())
        assert types(events) == ["input_audio_buffer.speech_started"]
        assert h.port.submissions == []  # buffered until the commit

        events = await h.run(commands.Commit(create_response=True))
        assert "input_audio_buffer.committed" in types(events)
        assert "response.created" in types(events)
        assert len(h.port.submissions) == 1
        final = h.port.submissions[0]
        assert final.prompt["model_intermediate_buffer"]["duplex"]["final"] is True
        request_id = final.context.request_id
        response_id = h.session.active_response_id
        assert response_id is not None

        events = await h.deliver_and_settle(tts_output(request_id, samples=24000, text="sure"))
        assert types(events)[-2:] == ["response.output_audio.delta", "response.output_audio_transcript.delta"]
        events = await h.deliver_and_settle(tts_output(request_id, samples=24000, text="sure", finished=True))
        done = find(events, "response.done")
        assert done.response_id == response_id
        assert done.status == "completed"
        assert h.session.active_response_id is None
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_response_create_with_no_input_at_all_is_rejected() -> None:
    """Nothing committed and no items: refuse rather than emit an empty turn."""
    h = await open_harness(auto_response=False)
    try:
        events = await h.run(commands.CreateResponse(event_id="evt-resp"))
        assert types(events) == ["error"]
        assert events[0].code == "response_create_without_input"
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_an_item_only_response_create_is_refused_not_left_hanging() -> None:
    """Items are context, not a turn, and the refusal must be immediate.

    A model-native model decides to speak from the audio it hears, so a turn
    with no audio in it is one it never answers. Opening a response anyway
    submits work that never completes, and the caller only finds out when the
    session idles out -- observed as a 300-second HTTP 500 against a real
    server. Refusing costs the same information and none of the wait.
    """
    h = await open_harness(auto_response=False)
    try:
        await h.run(
            commands.CreateItem(
                item={
                    "id": "item_prompt",
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "What is 2+2?"}],
                }
            )
        )
        events = await h.run(commands.CreateResponse(event_id="evt-resp"))
        assert types(events) == ["error"], events
        assert events[0].code == "text_only_turn_unsupported"
        assert not h.port.submissions, "nothing may be submitted for a turn the model cannot answer"
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_conversation_items_are_consumed_by_the_turn_they_start() -> None:
    """The items belong to the turn that answered them, not to the next one.

    Without this, a session that once received an item would let every later
    ``response.create`` start an empty turn off the same stale input.
    """
    h = await open_harness(auto_response=False)
    try:
        await h.run(
            commands.CreateItem(
                item={
                    "id": "item_hi",
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "hi"}],
                }
            )
        )
        assert h.session.unanswered_user_items() == 1
        # Consumed by the response.create that refused them: a later one must
        # not see the same stale input and refuse for a second time.
        await h.run(commands.CreateResponse(event_id="evt-first"))
        assert h.session.unanswered_user_items() == 0
        events = await h.run(commands.CreateResponse(event_id="evt-second"))
        assert events[0].code == "response_create_without_input"
    finally:
        await close_harness(h)


# --------------------------------------------------------------------------- #
# Session update and conversation items                                       #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_session_update_rejects_instruction_changes_after_the_context_is_locked() -> None:
    h = await open_harness()
    try:
        await h.run(append_audio())
        assert h.runner.model_state.context_locked
        events = await h.run(commands.UpdateSession(patch={"instructions": "changed"}, event_id="evt-upd"))
        assert types(events) == ["error"]
        assert events[0].code == "instructions_update_unsupported"
        assert events[0].related_event_id == "evt-upd"
        assert h.session.config.instructions == "You are a concise assistant."
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_uncaught_session_update_error_names_that_update(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failure outside the handled update branches still answers that command.

    The serving reader matches ``related_event_id``. Without it, the next
    append waits forever.     The failure is before the session adopts the candidate, so the live
    config stays and the staged detector is not installed.
    """

    def explode(self, patch, *, session_id=None, audio_started=False):
        del self, patch, session_id, audio_started
        raise RuntimeError("update exploded")

    class _StagedDetector:
        def __init__(self) -> None:
            self.reset_calls = 0

        def reset(self) -> None:
            self.reset_calls += 1

    staged = _StagedDetector()

    def fake_prepare(cls, payload, *, backend_provider=None, semantic_backend_provider=None):
        del cls, payload, backend_provider, semantic_backend_provider
        from vllm_omni.engine.duplex.turn_detection import PendingTurnDetectionUpdate

        return PendingTurnDetectionUpdate(config=None, detector=staged)

    monkeypatch.setattr("vllm_omni.engine.duplex.config.DuplexSessionConfig.apply_realtime_update", explode)
    monkeypatch.setattr(
        "vllm_omni.engine.duplex.session.control.PendingTurnDetectionUpdate.prepare",
        classmethod(fake_prepare),
    )
    h = await open_harness()
    try:
        temperature = h.session.config.temperature
        events = await h.run(commands.UpdateSession(patch={"temperature": 0.2}, event_id="evt-boom"))
        assert types(events) == ["error"]
        assert events[0].code == "internal_error"
        assert events[0].related_event_id == "evt-boom"
        assert h.session.config.temperature == temperature
        assert h.runner.control._detector is not staged
        later = await h.run(commands.UpdateSession(patch={"temperature": 0.4}, event_id="evt-later"))
        assert later[0].code == "internal_error"
        assert later[0].related_event_id == "evt-later"
        assert h.runner.control._detector is not staged
        assert h.session.config.temperature == temperature
    finally:
        await close_harness(h)


def _accepted_format_patch() -> dict[str, object]:
    return {
        "temperature": 0.3,
        "audio": {"input": {"format": {"type": "audio/pcm", "rate": 24000}}},
    }


def _assert_serving_applies_adopted_session(session: object) -> None:
    """The object serving applies must move the live wire defaults, not only the event type."""
    assert isinstance(session, dict)
    assert session["id"] == SESSION_ID
    assert session["temperature"] == 0.3
    envelope = RealtimeEnvelope()
    assert envelope.defaults.input_sample_rate_hz == 16000
    envelope.apply_accepted_session(session)
    assert envelope.defaults.input_audio_format == "pcm16"
    assert envelope.defaults.input_sample_rate_hz == 24000


@pytest.mark.asyncio
async def test_adopted_session_update_publishes_when_the_snapshot_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """After the live config is replaced, a snapshot failure is still ``session.updated``.

    A stamped ``internal_error`` would tell serving the update was rejected
    while the engine had already adopted it. The fallback session is the
    accepted client payload, so serving's apply path picks up the new rate.
    """

    def explode(self):
        del self
        raise RuntimeError("snapshot exploded")

    h = await open_harness(extra_body={"realtime_turn_detection": {"type": "server_vad", "threshold": 0.75}})
    monkeypatch.setattr(
        "vllm_omni.engine.duplex.session.engine_session.DuplexEngineSession.as_public_dict",
        explode,
    )
    try:
        events = await h.run(commands.UpdateSession(patch=_accepted_format_patch(), event_id="evt-pub"))
        assert types(events) == ["session.updated"]
        assert h.session.config.temperature == 0.3
        assert events[0].session["turn_detection"]["threshold"] == 0.75
        assert all(getattr(event, "code", None) != "internal_error" for event in events)
        _assert_serving_applies_adopted_session(events[0].session)
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_adopted_session_update_publishes_when_replace_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed replace still publishes ``session.updated`` so serving takes the new rate.

    The live config did not change, so the event must not echo the patch's
    temperature. Projection fills the format and rate from the projector.
    """

    def explode(self, config: object) -> None:
        del self, config
        raise RuntimeError("replace exploded")

    h = await open_harness(extra_body={"realtime_turn_detection": {"type": "server_vad", "threshold": 0.75}})
    monkeypatch.setattr(
        "vllm_omni.engine.duplex.session.engine_session.DuplexEngineSession.replace_config",
        explode,
    )
    try:
        temperature = h.session.config.temperature
        events = await h.run(commands.UpdateSession(patch=_accepted_format_patch(), event_id="evt-replace"))
        assert types(events) == ["session.updated"]
        assert h.session.config.temperature == temperature
        assert events[0].session.get("temperature") != 0.3
        assert events[0].session["turn_detection"]["threshold"] == 0.75
        assert all(getattr(event, "code", None) != "internal_error" for event in events)
        envelope = RealtimeEnvelope()
        envelope.apply_accepted_session(events[0].session)
        assert envelope.defaults.input_audio_format == "pcm16"
        assert envelope.defaults.input_sample_rate_hz == 24000
    finally:
        await close_harness(h)


def _stage_turn_detection(monkeypatch: pytest.MonkeyPatch):
    """Stage a detector without building Silero. ``prepare`` still leaves the patch in place."""

    class _StagedDetector:
        def __init__(self) -> None:
            self.reset_calls = 0

        def reset(self) -> None:
            self.reset_calls += 1

    staged = _StagedDetector()

    def fake_prepare(cls, payload, *, backend_provider=None, semantic_backend_provider=None):
        del cls, payload, backend_provider, semantic_backend_provider
        from vllm_omni.engine.duplex.turn_detection import PendingTurnDetectionUpdate

        return PendingTurnDetectionUpdate(config=None, detector=staged)

    monkeypatch.setattr(
        "vllm_omni.engine.duplex.session.control.PendingTurnDetectionUpdate.prepare",
        classmethod(fake_prepare),
    )
    return staged


def _patch_with_turn_detection() -> dict[str, object]:
    patch = _accepted_format_patch()
    patch["turn_detection"] = {"type": "server_vad", "threshold": 0.5}
    return patch


@pytest.mark.asyncio
async def test_runtime_replace_failure_finishes_adoption_before_echo(monkeypatch: pytest.MonkeyPatch) -> None:
    """A runtime-config failure after ``replace_config`` is finished before the echo.

    The first replace raises. The except path applies the runtime config and
    commits the staged detector, so the echoed ``turn_detection`` is live and
    the engine is not left on the new config with the old runtime config.
    """
    from vllm_omni.engine.duplex.session.engine_session import DuplexEngineSession

    calls = {"n": 0}
    original = DuplexEngineSession.replace_runtime_config

    def flaky(self, runtime_config: object) -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("runtime replace exploded")
        original(self, runtime_config)

    staged = _stage_turn_detection(monkeypatch)
    h = await open_harness()
    monkeypatch.setattr(DuplexEngineSession, "replace_runtime_config", flaky)
    try:
        events = await h.run(commands.UpdateSession(patch=_patch_with_turn_detection(), event_id="evt-runtime"))
        assert calls["n"] == 2
        assert types(events) == ["session.updated"]
        assert h.session.config.temperature == 0.3
        assert h.session.runtime_config["duplex_stage_sampling_params"]["0"]["temperature"] == 0.3
        assert h.runner.control._detector is staged
        assert staged.reset_calls == 0
        assert events[0].session["turn_detection"]["type"] == "server_vad"
        assert all(getattr(event, "code", None) != "internal_error" for event in events)
        _assert_serving_applies_adopted_session(events[0].session)
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_runtime_replace_that_cannot_finish_drops_the_uncommitted_vad(monkeypatch: pytest.MonkeyPatch) -> None:
    """If the runtime config never lands, restore the previous config and reject the detector.

    The echo must not advertise the patch's ``turn_detection``. Projection still
    carries the format and rate the projector already adopted.
    """

    def explode(self, runtime_config: object) -> None:
        del self, runtime_config
        raise RuntimeError("runtime replace exploded")

    staged = _stage_turn_detection(monkeypatch)
    h = await open_harness()
    temperature = h.session.config.temperature
    monkeypatch.setattr(
        "vllm_omni.engine.duplex.session.engine_session.DuplexEngineSession.replace_runtime_config",
        explode,
    )
    try:
        events = await h.run(commands.UpdateSession(patch=_patch_with_turn_detection(), event_id="evt-runtime-stuck"))
        assert types(events) == ["session.updated"]
        assert h.session.config.temperature == temperature
        assert h.runner.control._detector is not staged
        # Projection fills a missing turn_detection with None. That is not the
        # new server_vad config prepare wrote into the patch.
        assert events[0].session.get("turn_detection") is None
        assert all(getattr(event, "code", None) != "internal_error" for event in events)
        envelope = RealtimeEnvelope()
        envelope.apply_accepted_session(events[0].session)
        assert envelope.defaults.input_audio_format == "pcm16"
        assert envelope.defaults.input_sample_rate_hz == 24000
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_rejected_runtime_replace_does_not_count_the_candidate_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Restoring the previous config must not go through ``replace_config``.

    The forward replace already counted the candidate seed and bumped
    ``config_generation``. A second ``replace_config`` would count the old
    seed as well, so a later ``response.create`` sees input that never landed.
    """
    from vllm_omni.engine.duplex.config import DuplexSessionConfig

    original = DuplexSessionConfig.apply_realtime_update

    def apply_seed(self, patch, *, session_id=None, audio_started=False):
        original(self, patch, session_id=session_id, audio_started=audio_started)
        seed = patch.get("initial_user_text")
        if isinstance(seed, str):
            self.initial_user_text = seed

    def explode(self, runtime_config: object) -> None:
        del self, runtime_config
        raise RuntimeError("runtime replace exploded")

    h = await open_harness()
    h.session.config.initial_user_text = "ask about A"
    unanswered = h.session.unanswered_user_items()
    generation = h.session.config_generation
    temperature = h.session.config.temperature
    monkeypatch.setattr(DuplexSessionConfig, "apply_realtime_update", apply_seed)
    monkeypatch.setattr(
        "vllm_omni.engine.duplex.session.engine_session.DuplexEngineSession.replace_runtime_config",
        explode,
    )
    try:
        patch = _accepted_format_patch()
        patch["initial_user_text"] = "ask about B"
        events = await h.run(commands.UpdateSession(patch=patch, event_id="evt-seed"))
        assert types(events) == ["session.updated"]
        assert h.session.config.initial_user_text == "ask about A"
        assert h.session.config.temperature == temperature
        assert h.session.unanswered_user_items() == unanswered
        assert h.session.config_generation == generation
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_detector_reset_failure_still_adopts_the_staged_detector(monkeypatch: pytest.MonkeyPatch) -> None:
    """A reset failure while swapping detectors still leaves one consistent update.

    ``commit`` discards the old detector either way. Keeping it after the new
    config and overlap policy landed would advertise a VAD the runner is not
    running.
    """
    from vllm_omni.engine.duplex.turn_detection import (
        PendingTurnDetectionUpdate,
        TurnDetectionConfig,
        normalize_turn_detection_session_payload,
    )

    class _OldDetector:
        def __init__(self) -> None:
            self.config = TurnDetectionConfig(threshold=0.2)
            self.reset_calls = 0

        def reset(self) -> None:
            self.reset_calls += 1
            raise RuntimeError("reset exploded")

    class _StagedDetector:
        def __init__(self) -> None:
            self.reset_calls = 0

        def reset(self) -> None:
            self.reset_calls += 1

    staged = _StagedDetector()
    old = _OldDetector()

    def fake_prepare(cls, payload, *, backend_provider=None, semantic_backend_provider=None):
        del cls, backend_provider, semantic_backend_provider
        _configured, config = normalize_turn_detection_session_payload(payload)
        return PendingTurnDetectionUpdate(config=config, detector=staged)

    monkeypatch.setattr(
        "vllm_omni.engine.duplex.session.control.PendingTurnDetectionUpdate.prepare",
        classmethod(fake_prepare),
    )
    h = await open_harness()
    h.runner.control._detector = old
    h.runner.control._config = old.config
    try:
        events = await h.run(commands.UpdateSession(patch=_patch_with_turn_detection(), event_id="evt-reset"))
        assert types(events) == ["session.updated"]
        assert old.reset_calls == 1
        assert h.runner.control._detector is staged
        assert h.session.config.overlap_policy == "barge_in_on_speech"
        assert events[0].session["overlap_policy"] == h.session.config.overlap_policy
        assert events[0].session["turn_detection"]["type"] == "server_vad"
        assert h.session.config.extra_body["realtime_turn_detection"]["type"] == "server_vad"
        assert h.runner.control._config is not old.config
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_publish_failure_after_replace_carries_the_accepted_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    """Once the live config is replaced, a failed publish still echoes the accepted patch."""
    calls = {"n": 0}
    original = SessionEmitter.emit

    def flaky(self: SessionEmitter, payload: dict[str, object]) -> None:
        if payload.get("type") == "session.updated" and calls["n"] == 0:
            calls["n"] += 1
            raise RuntimeError("emit exploded")
        original(self, payload)

    h = await open_harness(extra_body={"realtime_turn_detection": {"type": "server_vad", "threshold": 0.75}})
    monkeypatch.setattr(SessionEmitter, "emit", flaky)
    try:
        events = await h.run(commands.UpdateSession(patch=_accepted_format_patch(), event_id="evt-emit"))
        assert calls["n"] == 1
        assert types(events) == ["session.updated"]
        assert h.session.config.temperature == 0.3
        assert events[0].session["turn_detection"]["threshold"] == 0.75
        _assert_serving_applies_adopted_session(events[0].session)
    finally:
        await close_harness(h)


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("disable_nested", [False, True])
@pytest.mark.asyncio
async def test_session_updated_keeps_effective_turn_detection_across_unrelated_updates(
    nested: bool, disable_nested: bool
) -> None:
    from vllm_omni.engine.duplex.realtime_commands import translate_realtime_command

    h = await open_harness()
    try:
        detector_fields = {"type": "server_vad", "threshold": 0.65}
        patch: dict[str, object] = {"turn_detection": detector_fields}
        if nested:
            patch = {
                "audio": {"input": {"format": {"type": "audio/pcm", "rate": 16000}, "turn_detection": detector_fields}}
            }
        events = await h.run(commands.UpdateSession(patch=patch))
        assert types(events) == ["session.updated"]
        original = events[0].session["turn_detection"]
        assert original["type"] == "server_vad" and original["threshold"] == 0.65
        detector = h.runner.control._detector
        assert detector is not None

        events = await h.run(commands.UpdateSession(patch={"temperature": 0.25}))
        assert types(events) == ["session.updated"]
        snapshot = events[0].session
        assert snapshot["turn_detection"] == original
        assert h.runner.control._detector is detector
        if nested:
            assert snapshot["audio"]["input"]["turn_detection"] == original
            assert snapshot["audio"]["input"]["format"] == {"type": "audio/pcm", "rate": 16000}

        mixed_update = {"turn_detection": original, "extra_body": {"overlap_policy": " listen_only "}}
        events = await h.run(translate_realtime_command({"type": "session.update", "session": mixed_update}))
        assert find(events, "error").code == "unsupported_turn_detection"
        assert h.session.config.overlap_policy == "barge_in_on_speech"
        assert h.runner.control._detector is detector

        events = await h.run(commands.UpdateSession(patch={"overlap_policy": "listen_only"}))
        assert types(events) == ["session.updated"]
        assert events[0].session["overlap_policy"] == "listen_only"
        assert events[0].session["turn_detection"] == original
        assert h.runner.control._detector is detector

        echo = events[0].to_realtime()["session"]
        await h.run(append_audio(samples=160))
        assert h.runner.model_state.audio_buffer.has_pending()
        events = await h.run(translate_realtime_command({"type": "session.update", "session": echo}))
        assert types(events) == ["session.updated"]
        assert events[0].session["overlap_policy"] == "listen_only"
        assert events[0].session["turn_detection"] == original
        assert h.runner.control._detector is detector
        assert h.runner.model_state.audio_buffer.has_pending()

        conflicting_echo = {
            "turn_detection": original,
            "overlap_policy": "listen_only",
            "extra_body": {"overlap_policy": "barge_in_on_speech"},
        }
        events = await h.run(commands.UpdateSession(patch=conflicting_echo))
        assert find(events, "error").code == "unsupported_turn_detection"
        assert h.session.config.overlap_policy == "listen_only"
        assert h.runner.control._detector is detector

        changed = {"turn_detection": {**original, "threshold": 0.75}, "overlap_policy": "listen_only"}
        events = await h.run(translate_realtime_command({"type": "session.update", "session": changed}))
        assert find(events, "error").code == "unsupported_turn_detection"
        assert h.runner.control._detector is detector

        events = await h.run(
            commands.UpdateSession(
                patch={"extra_body": {"realtime_turn_detection": {"type": "server_vad", "threshold": 0.9}}}
            )
        )
        assert find(events, "error").code == "unsupported_turn_detection"
        assert h.runner.control._detector is detector

        disable_patch: dict[str, object] = {"turn_detection": None}
        if disable_nested:
            disable_patch = {"audio": {"input": {"turn_detection": None}}}
        events = await h.run(commands.UpdateSession(patch=disable_patch))
        assert find(events, "error").code == "unsupported_turn_detection"
        assert h.runner.control._detector is detector
        assert h.runner.model_state.audio_buffer.has_pending()
        await h.run(commands.ClearInput())
        h.runner.control._detector = None
        events = await h.run(translate_realtime_command({"type": "session.update", "session": echo}))
        assert find(events, "error").code == "unsupported_turn_detection"
        assert h.session.as_public_dict()["turn_detection"] == original
        events = await h.run(commands.UpdateSession(patch=disable_patch))
        assert types(events) == ["session.updated"]
        snapshot = events[0].session
        assert snapshot["turn_detection"] is None
        assert h.runner.control._detector is None
        if nested or disable_nested:
            assert snapshot["audio"]["input"]["turn_detection"] is None
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_session_update_replaces_config_and_runtime_config_together() -> None:
    h = await open_harness()
    try:
        generation = h.session.config_generation
        events = await h.run(commands.UpdateSession(patch={"temperature": 0.3}))
        assert types(events) == ["session.updated"]
        assert events[0].session["temperature"] == 0.3
        assert h.session.config.temperature == 0.3
        assert h.session.runtime_config["duplex_stage_sampling_params"]["0"]["temperature"] == 0.3
        assert h.session.config_generation == generation + 2
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_conversation_items_can_be_injected_and_deleted() -> None:
    h = await open_harness()
    try:
        item = {"id": "item_hist", "type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}
        events = await h.run(commands.CreateItem(item=item))
        assert types(events) == ["conversation.item.added", "conversation.item.created", "conversation.item.done"]
        assert h.session.history == ({"role": "user", "content": "hi"},)

        events = await h.run(commands.DeleteItem(item_id="item_hist"))
        assert types(events) == ["conversation.item.deleted"]
        assert h.session.history == ()

        events = await h.run(commands.DeleteItem(item_id="item_missing", event_id="evt-del"))
        assert types(events) == ["error"]
        assert events[0].code == "item_not_found"
    finally:
        await close_harness(h)


def _stage_metrics_of(event: DuplexEvent) -> dict[str, dict[str, object]]:
    """Per-stage engine metrics as the client reads them off one wire event."""
    payload = event.to_realtime()
    metadata = payload.get("metadata")
    assert isinstance(metadata, dict), payload
    vllm_omni = metadata.get("vllm_omni")
    assert isinstance(vllm_omni, dict), metadata
    stage_metrics = vllm_omni.get("stage_metrics")
    assert isinstance(stage_metrics, dict), vllm_omni
    return stage_metrics


@pytest.mark.asyncio
async def test_stage0_metrics_reach_the_response_even_though_its_output_feeds_tts() -> None:
    """A pass-through Stage0 output still has to report its tokens.

    Stage0 text with no decision is forwarded to the TTS stage rather than
    consumed, and before sessions moved into the engine the orchestrator
    published its metrics separately. Returning ``False`` here must not also
    throw the metrics away, or every response reports no engine token count and
    the benchmark cannot compute TPOT.
    """
    h = await open_harness()
    try:
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        text_output = SimpleNamespace(
            request_id=request_id,
            finished=False,
            outputs=[SimpleNamespace(text="hi", token_ids=[11], multimodal_output={})],
            multimodal_output={},
        )
        forwarded = h.deliver(
            text_output,
            stage_id=0,
            metrics=stage_stats(stage_id=0, request_id=request_id, num_tokens_out=3, itls_ms=[9.0, 11.0]),
        )
        assert forwarded is False
        assert await h.settle() == []

        events = await h.deliver_and_settle(tts_output(request_id, samples=24000, text="hi"))
        stage_metrics = _stage_metrics_of(find(events, "response.output_audio.delta"))
        assert stage_metrics["0"]["num_tokens_out"] == 3
        assert stage_metrics["0"]["vllm_itls_ms"] == [9.0, 11.0]
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_projected_stage1_metrics_reach_the_spoken_audio_event() -> None:
    """Thinker text is projected, but its TTFT/TPOT still have to ride the audio event."""
    h = await open_harness(stage_count=3)
    try:
        plugin = h.runner.model._ctx.plugin

        def project_stage1(*, stage_id: int, output: object, context: object) -> bool:
            del output, context
            return stage_id == 1

        plugin.project_intermediate_output = project_stage1
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        thinker = SimpleNamespace(
            request_id=request_id,
            finished=True,
            outputs=[SimpleNamespace(text="hello", token_ids=[7, 8], multimodal_output={})],
            multimodal_output={},
        )
        forwarded = h.deliver(
            thinker,
            stage_id=1,
            segment_finished=False,
            metrics=stage_stats(stage_id=1, request_id=request_id, num_tokens_out=2, itls_ms=[6.0]),
        )
        assert forwarded is False
        events = await h.deliver_and_settle(tts_output(request_id, samples=24000, text="hello"), stage_id=2)
        stage_metrics = _stage_metrics_of(find(events, "response.output_audio.delta"))
        assert stage_metrics["1"]["num_tokens_out"] == 2
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_stage0_metrics_from_several_units_are_summed_into_one_response() -> None:
    """Two pass-through segments before the first audio are one response's tokens."""
    h = await open_harness()
    try:
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        for tokens in (3, 4):
            h.deliver(
                SimpleNamespace(
                    request_id=request_id,
                    finished=False,
                    outputs=[SimpleNamespace(text="hi", token_ids=[11], multimodal_output={})],
                    multimodal_output={},
                ),
                stage_id=0,
                metrics=stage_stats(stage_id=0, request_id=request_id, num_tokens_out=tokens),
            )
        assert await h.settle() == []

        events = await h.deliver_and_settle(tts_output(request_id, samples=24000, text="hi"))
        stage_metrics = _stage_metrics_of(find(events, "response.output_audio.delta"))
        assert stage_metrics["0"]["num_tokens_out"] == 7
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_response_done_logs_orchestrator_stage_table(monkeypatch: pytest.MonkeyPatch) -> None:
    logged: list[OrchestratorAggregator] = []

    def _capture(self: OrchestratorAggregator) -> dict[str, object]:
        logged.append(self)
        return {}

    monkeypatch.setattr(OrchestratorAggregator, "build_and_log_summary", _capture)
    h = await open_harness(log_stats=True)
    try:
        assert h.session.log_stats is True
        assert h.session.num_stages == 2
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        h.deliver(
            SimpleNamespace(
                request_id=request_id,
                finished=False,
                outputs=[SimpleNamespace(text="hi", token_ids=[11], multimodal_output={})],
                multimodal_output={},
            ),
            stage_id=0,
            metrics=stage_stats(stage_id=0, request_id=request_id, num_tokens_out=3),
        )
        assert await h.settle() == []

        events = await h.deliver_and_settle(
            tts_output(request_id, samples=24000, text="hi", turn_end=True),
            metrics=stage_stats(stage_id=1, request_id=request_id, num_tokens_out=4),
        )
        done = find(events, "response.done")
        assert done.status == "completed"
        assert len(logged) == 1
        aggregator = logged[0]
        assert aggregator.num_stages == 2
        stage_ids = [event.stage_id for event in aggregator.stage_events[done.response_id]]
        assert stage_ids == [0, 1]
        assert done.response_id in aggregator.e2e_done
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_duplex_stage_request_stamps_wall_clock_request_timestamp() -> None:
    """serving_time_to_first_output_ms is (first_output_ts - request_timestamp)*1000.

    Duplex used to leave request_timestamp at 0, so the table printed unix_ts*1000.
    """
    from tests.engine.test_duplex_orchestrator import (
        SESSION_ID as ORCH_SESSION_ID,
    )
    from tests.engine.test_duplex_orchestrator import (
        _build,
        _close,
        _open,
        _stage0_request_id,
    )
    from vllm_omni.engine.duplex_orchestrator import DuplexOrchestratorRequestState

    orchestrator, _, rpc_q, _ = _build()
    try:
        result = await _open(orchestrator, rpc_q)
        assert result.ok
        state = orchestrator.request_states[_stage0_request_id()]
        assert isinstance(state, DuplexOrchestratorRequestState)
        assert state.request_timestamp > 1_000_000_000.0
    finally:
        if ORCH_SESSION_ID in orchestrator.session_manager.runners:
            await _close(orchestrator, rpc_q)
        await orchestrator.session_manager.shutdown()


def _response_request_metrics_of(event: DuplexEvent) -> dict[str, object]:
    """Server request-start clocks as the client reads them off one wire event."""
    payload = event.to_realtime()
    metadata = payload.get("metadata")
    assert isinstance(metadata, dict), payload
    vllm_omni = metadata.get("vllm_omni")
    assert isinstance(vllm_omni, dict), metadata
    metrics = vllm_omni.get("response_request_metrics")
    assert isinstance(metrics, dict), vllm_omni
    return metrics


@pytest.mark.asyncio
async def test_first_audio_delta_carries_server_request_start_metrics() -> None:
    clock = {"now": 1000.0}
    h = await open_harness(clock=lambda: clock["now"])
    try:
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        clock["now"] = 1001.3
        events = await h.deliver_and_settle(tts_output(request_id, samples=24000, text="hi"))
        metrics = _response_request_metrics_of(find(events, "response.output_audio.delta"))
        assert metrics["source"] == "server_monotonic_request_start"
        assert metrics["measurement_origin"] == dict(RESPONSE_REQUEST_MEASUREMENT_ORIGIN)
        assert metrics["ttft_ms"] == pytest.approx(1300.0)
        assert metrics["ttfp_ms"] == pytest.approx(1300.0)
        speak_metrics = _response_request_metrics_of(find(events, "response.speak"))
        assert speak_metrics["ttft_ms"] == pytest.approx(1300.0)
        assert speak_metrics["ttfp_ms"] == pytest.approx(1300.0)

        clock["now"] = 1002.0
        later = await h.deliver_and_settle(tts_output(request_id, samples=48000, text="hello"))
        later_payload = find(later, "response.output_audio.delta").to_realtime()
        later_metadata = later_payload.get("metadata")
        later_vllm_omni = later_metadata.get("vllm_omni") if isinstance(later_metadata, dict) else None
        later_metrics = later_vllm_omni.get("response_request_metrics") if isinstance(later_vllm_omni, dict) else None
        assert later_metrics is None
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_pre_protocol_first_text_stamps_ttft_without_stage_handoff() -> None:
    clock = {"now": 1000.0}
    h = await open_harness(clock=lambda: clock["now"])
    try:
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        clock["now"] = 1000.2
        await _send_model_result_and_settle(
            h,
            {
                "data_plane_request_id": request_id,
                "text": "hi",
                "observes_first_text": True,
                "ttft_origin": "plugin-pre-protocol-origin",
                "model_turn_id": 0,
            },
        )
        clock["now"] = 1001.3
        events = await h.deliver_and_settle(tts_output(request_id, samples=24000, text="hi"))
        metrics = _response_request_metrics_of(find(events, "response.output_audio.delta"))
        assert metrics["ttft_ms"] == pytest.approx(200.0)
        assert metrics["ttfp_ms"] == pytest.approx(1300.0)
        origin = metrics["measurement_origin"]
        assert isinstance(origin, dict)
        assert origin["ttft"] == "plugin-pre-protocol-origin"
        assert origin["ttft"] != RESPONSE_REQUEST_MEASUREMENT_ORIGIN["ttft"]
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_stale_epoch_append_does_not_own_request_start() -> None:
    clock = {"now": 1000.0}
    h = await open_harness(clock=lambda: clock["now"])
    try:
        await h.run(append_audio())
        request_id = h.stage0_request_id()
        clock["now"] = 1000.5
        append_ok, emitted = await h.runner.model.append_runtime_input(
            {"duplex_turn_id": 0},
            final=False,
            expected_epoch=h.session.epoch + 1,
        )
        assert append_ok is True
        assert emitted is False
        clock["now"] = 1001.3
        events = await h.deliver_and_settle(tts_output(request_id, samples=24000, text="hi"))
        metrics = _response_request_metrics_of(find(events, "response.output_audio.delta"))
        assert metrics["ttft_ms"] == pytest.approx(1300.0)
        assert metrics["ttfp_ms"] == pytest.approx(1300.0)
    finally:
        await close_harness(h)


# --------------------------------------------------------------------------- #
# Server VAD                                                                  #
# --------------------------------------------------------------------------- #


class _ScriptedDetector:
    """A turn detector that answers each appended chunk with a pre-decided result."""

    def __init__(self, results: Sequence[object]) -> None:
        self._results = list(results)
        self.resets = 0

    def process(self, base64_audio: str, *, fmt: str, sample_rate_hz: int | None, audio_end_ms: int | None = None):
        del base64_audio, fmt, sample_rate_hz, audio_end_ms
        return self._results.pop(0)

    def segment_steps(self, base64_audio: str, *, fmt: str, sample_rate_hz: int | None):
        yield from ()
        return self.process_segments(base64_audio, fmt=fmt, sample_rate_hz=sample_rate_hz)

    def process_segments(self, base64_audio: str, *, fmt: str, sample_rate_hz: int | None):
        from vllm_omni.engine.duplex.turn_detection import TurnDetectionSegment

        return [TurnDetectionSegment(base64_audio, self.process(base64_audio, fmt=fmt, sample_rate_hz=sample_rate_hz))]

    def reset(self) -> None:
        self.resets += 1


def _speech_then_stop(*, continuation: bool = False) -> _ScriptedDetector:
    from vllm_omni.engine.duplex.turn_detection import TurnDetectionResult

    results = [TurnDetectionResult(is_speech=True, speech_active=True, speech_started=True, speech_probability=0.9)]
    if continuation:
        results.append(TurnDetectionResult(is_speech=True, speech_active=True))
    results.append(
        TurnDetectionResult(
            is_speech=False,
            speech_active=False,
            speech_stopped=True,
            speech_probability=0.05,
            should_commit=True,
            create_response=True,
        )
    )
    return _ScriptedDetector(results)


def _final_submissions(h: Harness) -> list[object]:
    return [s for s in h.port.submissions if s.prompt["model_intermediate_buffer"]["duplex"].get("final") is True]


@pytest.mark.asyncio
async def test_server_vad_speech_stopped_does_not_end_the_turn_of_an_auto_response_session() -> None:
    """A model-native session keeps its turn open past the detector's stop.

    Committing at ``speech_stopped`` cut the utterance short: the model
    listened on that early final unit, the trailing silence became a second,
    near-empty turn, and the client's own commit answered nothing (the
    server-VAD hard-interrupt E2E timed out waiting for the follow-up
    response). The old translator synthesized that commit for turn-based
    server VAD only.
    """
    h = await open_harness()
    try:
        h.runner.control._detector = _speech_then_stop()
        first = await h.run(append_audio())
        assert "input_audio_buffer.speech_started" in types(first)
        # A partial unit, like the trailing silence of a real utterance: it is
        # what a commit here would submit as the turn's final append.
        second = await h.run(append_audio(samples=8000, is_speech=False, value=0.0))
        assert "input_audio_buffer.speech_stopped" in types(second)
        assert "input_audio_buffer.committed" not in types(first) + types(second)
        assert _final_submissions(h) == [], "the detector must not close a model-native turn"

        events = await h.run(commands.Commit())
        assert types(events).count("input_audio_buffer.committed") == 1
        assert len(_final_submissions(h)) == 1, "the client's commit closes the turn exactly once"
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_server_vad_speech_stopped_still_commits_a_turn_mode_session() -> None:
    """Turn-based server VAD keeps the contract the old translator implemented."""
    h = await open_harness(auto_response=False)
    try:
        h.runner.control._detector = _speech_then_stop()
        await h.run(append_audio())
        events = await h.run(append_audio(is_speech=False, value=0.0))
        assert "input_audio_buffer.speech_stopped" in types(events)
        assert "input_audio_buffer.committed" in types(events)
        committed = find(events, "input_audio_buffer.committed")
        assert "realtime_event_id" not in committed.details
        assert len(_final_submissions(h)) == 1, "the detector's stop commits the turn and starts the response"
    finally:
        await close_harness(h)


def _aura_frame(color: str) -> str:
    from PIL import Image

    image = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(image, format="PNG")
    return b64(image.getvalue())


@pytest.mark.asyncio
@pytest.mark.parametrize(("tail_ms", "frames_before_speech"), [(0, False), (200, False), (1000, False), (0, True)])
async def test_aura_vad_observation_during_speech_yields_to_the_spoken_turn(
    tail_ms: int, frames_before_speech: bool
) -> None:
    from vllm_omni.model_executor.models.aura_omni.duplex.plugin import AuraDuplexPlugin

    h = await open_harness(
        auto_response=False, plugin=AuraDuplexPlugin(_fake_encode_audio), model="aura", stage_count=4
    )
    try:
        h.session.config.overlap_policy = "barge_in_on_speech"
        detector = _speech_then_stop(continuation=bool(tail_ms))
        h.runner.control._detector = detector
        mic = replace(append_audio(samples=3200, event_id="first"), video_frames=(_aura_frame("red"),))
        observation = commands.AppendAudio(video_frames=(_aura_frame("blue"),) * 2, is_speech=False)
        if frames_before_speech:
            await h.run(observation)
        started = find(await h.run(mic), "input_audio_buffer.speech_started")
        if not frames_before_speech:
            await h.run(observation)
        events = await h.run(commands.Commit(is_speech=False, create_response=True, event_id="idle"))
        ack = find(events, "input_audio_buffer.committed")
        assert ack.details["realtime_event_id"] == "idle"
        assert ack.details.get("no_response") is True
        assert "response.created" not in types(events)
        assert not h.port.submissions
        assert h.session.pending_input_bytes == len(mic.audio) + len(mic.video_frames[0])
        assert detector.resets == 0

        tail = pcm_f32(tail_ms * 16)
        if tail_ms:
            await h.run(replace(mic, audio=tail, video_frames=(_aura_frame("lime"),), event_id="last"))
        pause = replace(mic, audio=pcm_f32(8000, value=0.0), video_frames=(_aura_frame("blue"),), event_id="pause")
        events = await h.run(pause)
        spoken = find(events, "input_audio_buffer.committed")
        assert spoken.item_id == started.item_id
        assert spoken.details["input_event_id"] == ("last" if tail_ms else "first")
        assert types(events).count("response.created") == 1
        assert len(h.port.submissions) == 1
        prompt = h.port.submissions[0].prompt
        audio, _ = prompt["multi_modal_data"]["audio"]
        assert audio.tobytes() == mic.audio + tail
        video = prompt["additional_information"]["deferred_multi_modal_data"]["video"][0][0]
        expected = (0, 255, 0) if tail_ms else (255, 0, 0)
        assert [tuple(image[0, 0]) for image in video] == [expected, expected]
        assert not h.runner.model_state.audio_buffer.has_pending()
    finally:
        await close_harness(h)


@pytest.mark.asyncio
@pytest.mark.parametrize("refusal", ["missing", "admission", "runner"])
async def test_empty_observation_does_not_commit_speech(refusal: str) -> None:
    from vllm_omni.model_executor.models.aura_omni.duplex.plugin import AuraDuplexPlugin

    mic = replace(append_audio(samples=3200, event_id="mic"), video_frames=(_aura_frame("red"),))
    limit = len(mic.audio) + len(mic.video_frames[0])
    h = await open_harness(
        auto_response=False,
        plugin=AuraDuplexPlugin(_fake_encode_audio),
        model="aura",
        stage_count=4,
        runtime_config=DuplexSessionRuntimeConfig(max_pending_input_bytes_per_session=limit),
    )
    try:
        observation = commands.AppendAudio(video_frames=(_aura_frame("blue"),), is_speech=False, event_id="frame")
        if refusal == "runner":
            h.runner.control._detector = _speech_then_stop()
        started = find(await h.run(mic), "input_audio_buffer.speech_started")
        if refusal != "missing":
            config = h.manager.runtime_config
            if refusal == "runner":
                h.manager.runtime_config = replace(
                    config, max_pending_input_bytes_per_session=limit + len(observation.video_frames[0])
                )
            h.submit(observation)
            h.manager.runtime_config = replace(config, max_pending_input_bytes_per_session=limit - 1)
            assert find(await h.settle(), "error").code == "input_backpressure"
            h.manager.runtime_config = config
            assert not h.runner._require_projector().input_audio_buffer_has_independent_video

        events = await h.run(commands.Commit(is_speech=False, create_response=True, event_id="camera"))
        assert types(events) == ["error"]
        assert events[0].code == "input_audio_buffer_empty" and events[0].related_event_id == "camera"
        assert not h.port.submissions
        assert h.session.pending_input_bytes == limit

        spoken = await h.run(commands.Commit(create_response=True, event_id="speech"))
        ack = find(spoken, "input_audio_buffer.committed")
        assert ack.item_id == started.item_id
        assert ack.details["input_event_id"] == "mic" and ack.details["realtime_event_id"] == "speech"
        assert len(h.port.submissions) == 1
        prompt = h.port.submissions[0].prompt
        assert prompt["multi_modal_data"]["audio"][0].tobytes() == mic.audio
        video = prompt["additional_information"]["deferred_multi_modal_data"]["video"][0][0]
        assert [tuple(image[0, 0]) for image in video] == [(255, 0, 0)] * 2
    finally:
        await close_harness(h)


@pytest.mark.asyncio
@pytest.mark.parametrize("create_response", [False, True])
async def test_observation_commit_preserves_the_buffered_speech_id(create_response: bool) -> None:
    from vllm_omni.model_executor.models.aura_omni.duplex.plugin import AuraDuplexPlugin

    h = await open_harness(
        auto_response=False, plugin=AuraDuplexPlugin(_fake_encode_audio), model="aura", stage_count=4
    )
    try:
        await h.run(replace(append_audio(event_id="mic"), video_frames=(_aura_frame("red"),)))
        await h.run(commands.AppendAudio(video_frames=(_aura_frame("blue"),), is_speech=False))
        observation = await h.run(commands.Commit(is_speech=False, create_response=create_response))
        assert not find(observation, "input_audio_buffer.committed").details.get("input_event_id")
        spoken = await h.run(commands.Commit(is_speech=True, create_response=False))
        assert find(spoken, "input_audio_buffer.committed").details["input_event_id"] == "mic"
    finally:
        await close_harness(h)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [commands.CancelInput(), commands.BargeIn()])
async def test_discarding_turn_clears_its_input_id(cancel) -> None:
    h = await open_harness(auto_response=False)
    try:
        await h.run(append_audio(event_id="discarded"))
        await h.run(cancel)
        await h.run(append_audio())
        ack = find(await h.run(commands.Commit(create_response=True)), "input_audio_buffer.committed")
        assert not ack.details.get("input_event_id")
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_short_overlap_ack_retires_only_its_own_speech_id() -> None:
    h = await open_harness(auto_response=False)
    try:
        await h.run(append_audio(event_id="first"))
        await h.run(commands.Commit(create_response=True))
        h.session.config.overlap_policy = "turn_controller"
        await h.run(append_audio(samples=160, event_id="short"))
        events = await h.run(commands.Commit(create_response=True))
        ack = find(events, "input_audio_buffer.committed")
        assert ack.details["overlap_ack"] and ack.details["input_event_id"] == "short"
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_server_vad_commit_echoes_the_last_speech_append_event_id() -> None:
    """A VAD ack names the speech append that filled the committed buffer."""
    h = await open_harness(auto_response=False)
    try:
        h.runner.control._detector = _speech_then_stop()
        await h.run(append_audio(event_id="append-a"))
        events = await h.run(append_audio(is_speech=False, value=0.0, event_id="append-silence"))
        committed = find(events, "input_audio_buffer.committed")
        assert committed.details.get("input_event_id") == "append-a"
        assert "realtime_event_id" not in committed.details
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_input_clear_resets_the_turn_detector() -> None:
    """A clear starts a new turn, so the detector's speech/pause state goes with the audio."""
    h = await open_harness(auto_response=False)
    try:
        detector = _speech_then_stop()
        h.runner.control._detector = detector
        await h.run(append_audio())
        await h.run(commands.ClearInput())
        assert detector.resets == 1
    finally:
        await close_harness(h)


def _semantic_detector(*turn_probabilities: float | Exception):
    from vllm_omni.engine.duplex.turn_detection import SemanticTurnDetector, TurnDetectionConfig

    answers = list(turn_probabilities)

    def turn_scorer(_audio: np.ndarray) -> float:
        if not answers:
            pytest.fail("Smart Turn was called more often than the test expects")
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    return SemanticTurnDetector(
        TurnDetectionConfig.from_realtime({"type": "semantic_vad", "eagerness": "high"}),
        turn_scorer=turn_scorer,
        frame_scorer=lambda frame: 0.95 if float(np.abs(frame).max()) >= 0.01 else 0.02,
    )


@pytest.mark.parametrize(
    ("answer", "decision"),
    [(0.1, "smart_turn_incomplete"), (RuntimeError("inference failed"), "smart_turn_error")],
)
@pytest.mark.asyncio
async def test_semantic_timeout_logs_session_and_last_decision(answer, decision, monkeypatch) -> None:
    from vllm_omni.engine.duplex.session import control

    messages: list[str] = []
    monkeypatch.setattr(control.logger, "info", lambda fmt, *args: messages.append(fmt % args))
    h = await open_harness(auto_response=False)
    try:
        h.runner.control._detector = _semantic_detector(answer)
        await h.run(append_audio(samples=8000, is_speech=None))
        pause = await h.run(append_audio(samples=9600, value=0.0, is_speech=None))
        assert "input_audio_buffer.committed" not in types(pause)
        decisions = [message for message in messages if f"semantic_decision={decision}" in message]
        assert len(decisions) == 1
        assert f"session={SESSION_ID}" in decisions[0] and "commit=False" in decisions[0]
        events = await h.run(append_audio(samples=32000, value=0.0, is_speech=None))
        assert types(events).count("input_audio_buffer.committed") == 1
        commits = [message for message in messages if "commit_reason=silence_timeout" in message]
        assert len(commits) == 1
        assert f"session={SESSION_ID}" in commits[0] and f"semantic_decision={decision}" in commits[0]
        assert "commit=True" in commits[0]
    finally:
        await close_harness(h)


@pytest.mark.parametrize("command", [commands.ClearInput, commands.CancelInput, commands.BargeIn])
@pytest.mark.asyncio
async def test_discard_input_starts_a_fresh_semantic_turn(command) -> None:
    """Discarding an incomplete turn must also discard its pending semantic pause."""
    h = await open_harness(auto_response=False)
    try:
        h.runner.control._detector = _semantic_detector(0.1, 0.9)
        await h.run(append_audio(samples=8000, is_speech=None))
        pause = await h.run(append_audio(samples=9600, value=0.0, is_speech=None))
        assert "input_audio_buffer.committed" not in types(pause)

        await h.run(command())
        events = await h.run(append_audio(samples=8000, is_speech=None))
        events += await h.run(append_audio(samples=9600, value=0.0, is_speech=None))
        assert types(events).count("input_audio_buffer.speech_started") == 1
        assert types(events).count("input_audio_buffer.speech_stopped") == 1
        assert types(events).count("input_audio_buffer.committed") == 1
    finally:
        await close_harness(h)


@pytest.mark.asyncio
@pytest.mark.parametrize("deploy", ["aura_omni_v2.yaml", "aura_omni_v2_2gpu.yaml"])
@pytest.mark.parametrize("semantic", [False, True], ids=["server_vad", "semantic_vad"])
async def test_aura_v2_vad_submits_one_multimodal_turn(
    monkeypatch: pytest.MonkeyPatch, deploy: str, semantic: bool
) -> None:
    """Drive a hands-free turn through the V2 sampling setup and AURA input buffer."""
    from tests.helpers.stage_config import get_deploy_config_stage
    from vllm_omni.model_executor.models.aura_omni.control_tokens import AURA_V2
    from vllm_omni.model_executor.models.aura_omni.duplex.plugin import AuraDuplexPlugin

    plugin = AuraDuplexPlugin(_fake_encode_audio)
    thinker = get_deploy_config_stage(deploy, plugin.stages.aura)
    original = RecordingStagePort.sampling_defaults

    def sampling_defaults(port: RecordingStagePort) -> tuple[object, ...]:
        defaults = list(original(port))
        defaults[plugin.stages.aura] = SamplingParams(**thinker["default_sampling_params"])
        return tuple(defaults)

    monkeypatch.setattr(RecordingStagePort, "sampling_defaults", sampling_defaults)
    h = await open_harness(
        auto_response=False, plugin=plugin, stage_count=4, model=thinker["model"], modalities=("audio", "text")
    )
    try:
        h.session.config.overlap_policy = "barge_in_on_speech"
        h.runner.control._detector = _semantic_detector(0.1, 0.9) if semantic else _speech_then_stop()
        frames = (_aura_frame("red"),)
        speech = replace(append_audio(samples=8000, is_speech=None, audio_format="pcm16"), video_frames=frames)
        pause = replace(speech, audio=bytes(9600 * 2))
        events = await h.run(speech)
        started = find(events, "input_audio_buffer.speech_started")
        if semantic:
            events += await h.run(pause)
            assert not h.port.submissions
            events += await h.run(speech)
        events += await h.run(pause)

        assert types(events).count("input_audio_buffer.committed") == 1
        assert find(events, "input_audio_buffer.committed").item_id == started.item_id
        (submission,) = h.port.submissions
        info = submission.prompt["additional_information"]
        assert info["aura_two_token"] is True
        assert info["is_speech"] is True
        assert info["deferred_multi_modal_data"]["video"]
        params = submission.context.sampling_params[plugin.stages.aura]
        assert params.extra_args["aura_mode"] == "streaming"
        assert AURA_V2.silent_id in params.stop_token_ids
        assert AURA_V2.respond_id not in params.stop_token_ids
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_semantic_vad_keeps_a_thinking_pause_inside_one_committed_turn() -> None:
    h = await open_harness(auto_response=False)
    try:
        h.runner.control._detector = _semantic_detector(0.1, 0.9)
        events = await h.run(append_audio(samples=8000, is_speech=None))
        # Smart Turn calls this pause incomplete: no stop, no commit, and the
        # silence is buffered rather than skipped as silence_or_noise.
        pause = await h.run(append_audio(samples=9600, value=0.0, is_speech=None))
        assert "input_audio_buffer.speech_stopped" not in types(pause)
        assert "input_audio_buffer.committed" not in types(pause)
        assert "response.listen" not in types(pause)
        events += pause
        events += await h.run(append_audio(samples=8000, is_speech=None))
        events += await h.run(append_audio(samples=9600, value=0.0, is_speech=None))

        assert types(events).count("input_audio_buffer.speech_started") == 1
        assert types(events).count("input_audio_buffer.speech_stopped") == 1
        assert types(events).count("input_audio_buffer.committed") == 1
        assert len(_final_submissions(h)) == 1
    finally:
        await close_harness(h)


@pytest.mark.parametrize("mode", ["server_vad", "semantic_vad"])
@pytest.mark.asyncio
async def test_one_append_preserves_multiple_vad_turns(mode: str) -> None:
    from vllm_omni.engine.duplex.turn_detection import SemanticTurnDetector, TurnDetectionConfig

    h = await open_harness(auto_response=False)
    try:
        config = TurnDetectionConfig(type=mode, create_response=False)
        if mode == "semantic_vad":
            detector = SemanticTurnDetector(config, turn_scorer=lambda _: 0.1)
        else:
            detector = config.build_detector()
        detector.vad._frame_scorer = lambda frame: 0.95 if np.abs(frame).max() > 0.1 else 0.02
        h.runner.control._detector = detector
        audio = np.concatenate([np.full(16000, 0.2), np.zeros(80000), np.full(16000, 0.4), np.zeros(80000)]).astype(
            "<f4"
        )
        events = await h.run(commands.AppendAudio(audio=audio.tobytes(), format="pcm_f32le", sample_rate_hz=16000))
        assert types(events).count("input_audio_buffer.speech_started") == 2
        assert types(events).count("input_audio_buffer.speech_stopped") == 2
        assert types(events).count("input_audio_buffer.committed") == 2
        assert "error" not in types(events)
        assert "response.created" not in types(events)
    finally:
        await close_harness(h)


@pytest.mark.parametrize("command", [commands.CancelResponse, commands.ClearOutputAudio])
@pytest.mark.asyncio
async def test_cancelling_output_keeps_the_pending_semantic_turn(command) -> None:
    h = await open_harness(auto_response=False)
    try:
        await h.run(append_audio())
        await h.run(commands.Commit(create_response=True))
        assert h.session.active_response_id is not None
        h.runner.control._detector = _semantic_detector(0.1, 0.9)
        await h.run(append_audio(samples=8000, is_speech=None))
        await h.run(append_audio(samples=9600, value=0.0, is_speech=None))
        await h.run(command())
        events = await h.run(append_audio(samples=8000, is_speech=None))
        events += await h.run(append_audio(samples=9600, value=0.0, is_speech=None))
        assert "input_audio_buffer.speech_started" not in types(events)
        assert types(events).count("input_audio_buffer.committed") == 1
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_coalesced_deferred_commits_do_not_promise_individual_processing_acks() -> None:
    h = await open_harness(auto_response=False)
    try:
        await h.run(append_audio())
        await h.run(commands.Commit(create_response=True))
        request_id = h.stage0_request_id()
        await h.deliver_and_settle(tts_output(request_id, samples=24000, text="hello"))
        await h.run(commands.AckPlayback(response_id=h.session.active_response_id, played_ms=1000))

        item_ids = []
        for _ in range(2):
            await h.run(append_audio(samples=3200))
            events = await h.run(commands.Commit(create_response=True))
            committed = find(events, "input_audio_buffer.committed")
            assert committed.details["overlap_deferred"] is True
            assert "processing_required" not in committed.details
            item_ids.append(committed.item_id)

        assert len(h.port.submissions) == 1
        await h.deliver_and_settle(
            tts_output(request_id, samples=24000, text="hello", tts_is_last_chunk=True, finished=True),
            segment_finished=True,
        )
        assert len(h.port.submissions) == 2
        payload = h.port.submissions[-1].prompt["model_intermediate_buffer"]["duplex"]["payload"]
        assert [segment["item_id"] for segment in payload["committed_audio_segments"]] == item_ids
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_response_cancel_keeps_a_commit_deferred_behind_the_active_response() -> None:
    """Cancelling the answer in flight must not discard the next turn's audio.

    A commit that arrives while a response is still generating is retained
    with the response it should start. ``response.cancel`` then tears down only
    the in-flight answer; the client's already-committed turn has to survive so
    the ``response.create`` that follows can answer it.
    """
    h = await open_harness(auto_response=False)
    try:
        await h.run(append_audio())
        await h.run(commands.Commit(create_response=True))
        await h.deliver_and_settle(tts_output(h.stage0_request_id(), samples=24000, text="hello", finished=False))
        assert h.runner.model_state.committed_audio_payload is None

        await h.run(append_audio(samples=8000, value=0.07))
        await h.run(commands.Commit(create_response=True))
        model_state = h.runner.model_state
        assert model_state.committed_audio_payload is not None
        assert model_state.deferred_response_create is True

        await h.run(commands.CancelResponse())
        assert model_state.committed_audio_payload is not None, "the committed turn was discarded"
        assert model_state.deferred_response_create is True
        assert h.session.pending_input_bytes > 0

        events = await h.run(commands.CreateResponse())
        assert "error" not in types(events), types(events)
        assert find(events, "response.created")
        assert model_state.committed_audio_payload is None
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_response_cancel_releases_audio_retained_for_the_cancelled_answer() -> None:
    """A retain that belongs to the cancelled answer is still released."""
    h = await open_harness(auto_response=False)
    try:
        await h.run(append_audio())
        await h.run(commands.Commit(create_response=True))
        request_id = h.stage0_request_id()
        await h.deliver_and_settle(tts_output(request_id, samples=24000, text="hello", finished=False))
        # Speech arriving mid-answer, committed without asking for a response:
        # the retain belongs to the answer being generated, so
        # ``deferred_response_create`` stays False and no new turn owns it.
        await h.run(append_audio(samples=8000, value=0.07))
        await h.run(commands.Commit(create_response=False))
        model_state = h.runner.model_state
        assert model_state.committed_audio_payload is not None
        assert model_state.deferred_response_create is False

        await h.run(commands.CancelResponse())

        assert model_state.committed_audio_payload is None
        assert h.session.pending_input_bytes == 0
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_auto_commit_does_not_reset_later_speech_in_the_same_append() -> None:
    h = await open_harness(auto_response=False)
    try:
        h.runner.control._detector = _semantic_detector(0.9, 0.9)
        audio = np.concatenate([np.full(16000, 0.2), np.zeros(16000), np.full(8000, 0.2)])
        first = await h.run(
            commands.AppendAudio(audio=audio.astype("<f4").tobytes(), format="pcm_f32le", sample_rate_hz=16000)
        )
        assert types(first).count("input_audio_buffer.speech_started") == 2
        assert types(first).count("input_audio_buffer.committed") == 1
        second = await h.run(append_audio(samples=9600, value=0.0, is_speech=None))
        assert "input_audio_buffer.speech_started" not in types(second)
        assert types(second).count("input_audio_buffer.committed") == 1
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_a_missing_smart_turn_model_disables_turn_detection_with_its_own_code(tmp_path) -> None:
    from vllm_omni.engine.duplex.smart_turn import SmartTurnBackendProvider
    from vllm_omni.engine.duplex.turn_detection import SemanticTurnDetector, TurnDetectionConfig

    h = await open_harness(auto_response=False)
    try:
        h.runner.control._detector = SemanticTurnDetector(
            TurnDetectionConfig.from_realtime({"type": "semantic_vad"}),
            smart_turn_provider=SmartTurnBackendProvider(model_path=str(tmp_path / "missing.onnx")),
            frame_scorer=lambda _frame: 0.0,
        )
        events = await h.run(append_audio(is_speech=None))
        assert find(events, "error").code == "semantic_vad_unavailable"
        assert h.runner.control._detector is None
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_semantic_vad_is_not_started_for_an_auto_responding_session() -> None:
    h = await open_harness(auto_response=True, extra_body={"realtime_turn_detection": {"type": "semantic_vad"}})
    try:
        assert h.runner.control._detector is None
        assert h.session.as_public_dict()["turn_detection"] is None
        events = await h.run(commands.UpdateSession(patch={"temperature": 0.25}))
        assert types(events) == ["session.updated"]
        assert events[0].session["turn_detection"] is None
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_auto_response_cannot_be_turned_on_under_semantic_vad() -> None:
    h = await open_harness(auto_response=False)
    try:
        await h.run(commands.UpdateSession(patch={"turn_detection": {"type": "semantic_vad"}}))
        assert h.runner.control._detector is not None
        events = await h.run(commands.UpdateSession(patch={"extra_body": {"auto_response": True}}))
        assert find(events, "error").code == "unsupported_turn_detection"
        assert h.session.config.extra_body.get("auto_response") is False
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_semantic_vad_is_refused_for_an_auto_responding_session() -> None:
    h = await open_harness(auto_response=True)
    try:
        events = await h.run(
            commands.UpdateSession(patch={"turn_detection": {"type": "semantic_vad"}}, event_id="evt-sem")
        )
        error = find(events, "error")
        assert error.code == "unsupported_turn_detection"
        assert "semantic_vad" in error.message
        assert h.runner.control._detector is None
    finally:
        await close_harness(h)


# --------------------------------------------------------------------------- #
# Cancelled append and its precreated response (#7636 Issue 2)                #
# --------------------------------------------------------------------------- #


async def _commit_with_pending_response(h: Harness) -> str:
    """Commit a turn whose final append parks in the stage port; return the precreated response id."""
    await h.run(append_audio())
    h.port.submit_gate = asyncio.Event()
    h.submit(commands.Commit(create_response=True))
    await asyncio.wait_for(h.port.submit_started.wait(), timeout=2.0)
    # The parked append keeps the runner "busy": settle only until the mailbox is quiet.
    events = await h.settle(timeout_s=0.3)
    assert "response.created" in types(events)
    response_id = h.session.active_response_id
    assert response_id is not None
    assert h.runner.tasks.append_tail is not None and not h.runner.tasks.append_tail.done()
    return response_id


@pytest.mark.asyncio
async def test_an_append_cancelled_from_outside_fails_the_response_it_precreated() -> None:
    """A cancelled append gives back the response it precreated, as its docstring promises.

    The ``CancelledError`` branch used to roll back only the PCM reservation,
    so ``active_response_id`` stayed pinned to a response nobody would ever
    finish: the client had seen ``response.created`` and waited forever.
    """
    h = await open_harness(auto_response=False)
    try:
        response_id = await _commit_with_pending_response(h)

        pending = h.runner.tasks.append_tail
        assert pending is not None
        pending.cancel()
        events = await h.settle()

        done = find(events, "response.done")
        assert done.response_id == response_id
        assert done.status == "failed"
        assert done.response["status_details"]["reason"] == "append_cancelled"
        assert h.session.active_response_id is None
        assert h.session.state == DuplexSessionState.OPEN

        # The cancelled append counts as a failed one: the chain behind it is
        # refused with the documented error, not left hanging.
        h.port.submit_gate = None
        await h.run(append_audio())
        events = await h.run(commands.Commit(create_response=True))
        assert "response.created" not in types(events)
        assert find(events, "error").code == "commit_aborted"
        assert h.session.active_response_id is None
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_commit_aborted_does_not_claim_the_next_commit_item_id() -> None:
    """An aborted commit drops its own id, so a later FIFO ack keeps its own.

    ``resolve_commit`` pushes the id before ``_on_commit``. The abort discards
    that id, not whatever happens to be at the head. The next acknowledgement
    carries no explicit id, so it pops the FIFO.
    """
    h = await open_harness(auto_response=False)
    try:
        await _commit_with_pending_response(h)
        pending = h.runner.tasks.append_tail
        assert pending is not None
        pending.cancel()
        await h.settle()
        h.port.submit_gate = None

        await h.run(append_audio())
        aborted = await h.run(commands.Commit(create_response=False, realtime_item_id="item_abort"))
        assert find(aborted, "error").code == "commit_aborted"
        assert "input_audio_buffer.committed" not in types(aborted)
        projector = h.runner.out.require_projector()
        assert projector.pending_commit_item_ids == []

        # No explicit id: the ack has to pop the FIFO. A leftover item_abort
        # would come out here instead of item_fifo.
        projector.pending_commit_item_ids.append("item_fifo")
        h.runner.emit({"type": "input.committed", "message": {"role": "user", "content": "later"}})
        fifo = await h.settle()
        assert find(fifo, "input_audio_buffer.committed").to_realtime()["item_id"] == "item_fifo"
        assert projector.pending_commit_item_ids == []

        # The failed append stays on the tail. A non-resumable retry is what
        # starts a new chain, so the next commit can be acknowledged.
        h.session.capabilities = replace(h.session.capabilities, supports_core_resumable_request=False)
        await h.run(append_audio())
        accepted = await h.run(commands.Commit(create_response=False))
        stopped = find(accepted, "input_audio_buffer.speech_stopped")
        committed = find(accepted, "input_audio_buffer.committed")
        assert committed.to_realtime()["item_id"] == stopped.item_id
        assert stopped.item_id != "item_abort"
        assert projector.pending_commit_item_ids == []
        assert h.session.state == DuplexSessionState.OPEN
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_response_cancel_of_a_pending_append_ends_the_response_once_as_cancelled() -> None:
    """When the runner cancels the append itself, it owns the response: one terminal, status cancelled.

    The append must not also fail the response on its way out, or the client
    would get a failed ``response.done`` for a response it cancelled.
    """
    h = await open_harness(auto_response=False)
    try:
        response_id = await _commit_with_pending_response(h)

        events = await h.run(commands.CancelResponse())

        terminals = [event for event in events if event.type == "response.done"]
        assert [event.response_id for event in terminals] == [response_id]
        assert terminals[0].status == "cancelled"
        assert h.session.active_response_id is None
        assert h.session.state == DuplexSessionState.OPEN
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_closing_the_session_with_a_pending_append_emits_no_failed_response() -> None:
    """A close ends the active response itself; the append it cancels stays quiet."""
    h = await open_harness(auto_response=False)
    try:
        await _commit_with_pending_response(h)

        events = await h.run(commands.CloseSession(reason="client_close"))
        events += await h.settle()

        assert [event.type for event in events if event.type == "response.done"] == []
        assert "session.closed" in types(events)
        assert h.session.active_response_id is None
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_input_clear_racing_a_queued_append_drops_it_as_the_clients_doing() -> None:
    """An ``input_audio_buffer.clear`` that lands while an append waits its turn is not a runtime failure.

    The clear deactivates the queued append's reservation; when its turn
    comes it gives everything back and stops, without an error and without
    failing the session, and its reason is the client's clear rather than
    ``runtime_append_failed``.
    """
    h = await open_harness()
    try:
        h.port.submit_gate = asyncio.Event()
        h.submit(append_audio())
        await asyncio.wait_for(h.port.submit_started.wait(), timeout=2.0)
        h.submit(append_audio())
        await h.settle(timeout_s=0.3)
        assert len(h.runner.tasks.append_tasks) == 2, "the second append is queued behind the parked one"
        queued = h.runner.tasks.append_tail
        assert queued is not None and not queued.done()

        h.submit(commands.ClearInput())
        events = await h.settle(timeout_s=0.3)
        assert types(events) == ["input_audio_buffer.cleared"]

        h.port.submit_gate.set()
        events = await h.settle()
        assert queued.done() and queued.result() is True, "called off, not failed: later appends still run"
        assert len(h.port.submissions) == 1, "only the append that was already in flight reached the stage"
        assert [event.type for event in events if event.type in {"error", "response.done", "session.closed"}] == []
        assert h.session.pending_input_bytes == 0
        assert h.session.state == DuplexSessionState.OPEN
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_minicpmo_video_only_append_submits_without_commit() -> None:
    h = await open_harness()
    try:
        assert h.session.capabilities.allows_video_without_audio()
        events = await h.run(
            commands.AppendAudio(
                format="pcm_f32le",
                sample_rate_hz=16000,
                video_frames=("frame",),
            )
        )
        assert "error" not in types(events)
        assert len(h.port.submissions) == 1
        payload = h.port.submissions[0].prompt["model_intermediate_buffer"]["duplex"]["payload"]
        assert payload["video_frames"] == ["frame"]
        assert not payload.get("audio")
    finally:
        await close_harness(h)


@pytest.mark.asyncio
@pytest.mark.parametrize("with_speech", [False, True])
@pytest.mark.parametrize("create_response", [False, True])
async def test_manual_commit_drains_vision_units_before_response(with_speech: bool, create_response: bool) -> None:
    h = await open_harness(auto_response=False)
    try:
        for frame in ("frame-1", "frame-2"):
            await h.run(commands.AppendAudio(format="pcm_f32le", sample_rate_hz=16000, video_frames=(frame,)))
        if with_speech:
            await h.run(
                commands.AppendAudio(audio=pcm_f32(1600), format="pcm_f32le", sample_rate_hz=16000, is_speech=True)
            )
        assert not h.port.submissions
        events = await h.run(commands.Commit(create_response=create_response))
        assert "input_audio_buffer.committed" in types(events)
        assert not h.runner.model_state.audio_buffer.has_pending()
        if not create_response:
            await h.run(commands.CreateResponse())
        payloads = [s.prompt["model_intermediate_buffer"]["duplex"]["payload"] for s in h.port.submissions]
        assert [p["video_frames"] for p in payloads if p.get("video_frames")] == [["frame-1"], ["frame-2"]]
        assert len(payloads) == (3 if with_speech else 2)
        assert all(p.get("force_listen") is True for p in payloads[:-1])
        assert bool(payloads[-1].get("audio")) is with_speech
    finally:
        await close_harness(h)


@pytest.mark.asyncio
@pytest.mark.parametrize("create_response", [False, True])
@pytest.mark.parametrize("with_speech", [False, True])
async def test_deferred_commit_keeps_vision_units_ahead_of_the_speech_tail(
    create_response: bool, with_speech: bool
) -> None:
    """A commit during an active response must not collapse queued VISION units.

    Overlap deferral retains the turn until the response ends. Taking only the
    first VISION unit there leaves the other frames and the speech tail in the
    buffer, and prepare_commit clears the speech flag so that tail is stranded.
    """
    h = await open_harness(auto_response=False)
    try:
        await h.run(append_audio())
        await h.run(commands.Commit(create_response=True))
        assert h.session.active_response_id is not None
        assert len(h.port.submissions) == 1

        request_id = h.port.submissions[0].context.request_id
        response_id = h.session.active_response_id
        await h.deliver_and_settle(tts_output(request_id, samples=24000, text="sure"))
        await h.run(commands.AckPlayback(response_id=response_id, played_ms=1000))
        for frame in ("frame-1", "frame-2"):
            await h.run(commands.AppendAudio(format="pcm_f32le", sample_rate_hz=16000, video_frames=(frame,)))
        if with_speech:
            await h.run(
                commands.AppendAudio(audio=pcm_f32(16000), format="pcm_f32le", sample_rate_hz=16000, is_speech=True)
            )
        events = await h.run(commands.Commit(create_response=create_response))
        assert "input_audio_buffer.committed" in types(events)
        assert len(h.port.submissions) == 1
        assert not h.runner.model_state.audio_buffer.has_pending()
        assert [p["video_frames"] for p in h.runner.model_state.commit_prefix_payloads] == (
            [["frame-1"], ["frame-2"]] if with_speech else [["frame-1"]]
        )

        await h.deliver_and_settle(tts_output(request_id, samples=0, text="", finished=True))
        if not create_response:
            create_events = await h.run(commands.CreateResponse())
            if with_speech:
                # The speech tail's units were promoted as the response
                # ended, so the retained audio is gone by the time this
                # create lands. There is nothing left to answer, and the
                # refusal is how a native session says so instead of
                # silently dropping the ask (a silent drop strands the
                # client until its drain times out).
                assert types(create_events) == ["error"], create_events
                assert create_events[0].code == "response_create_without_input"
            else:
                # Vision-only retained units are not promoted by the ending
                # response, so this create still starts the turn.
                assert "error" not in types(create_events), create_events
        payloads = [s.prompt["model_intermediate_buffer"]["duplex"]["payload"] for s in h.port.submissions]
        assert [p.get("video_frames") for p in payloads[1:]] == (
            [["frame-1"], ["frame-2"], None] if with_speech else [["frame-1"], ["frame-2"]]
        )
        assert all(p.get("force_listen") is True for p in payloads[1:-1])
        assert bool(payloads[-1].get("audio")) is with_speech
        assert not h.runner.model_state.commit_prefix_payloads
    finally:
        await close_harness(h)


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["deferred_twice", "retained_twice", "deferred_then_flushed"])
async def test_later_commit_keeps_earlier_retained_vision_units_in_wire_order(scenario: str) -> None:
    """A retained turn must neither merge into nor trail a later commit's VISION units."""

    async def commit_frames(frames: tuple[str, ...], *, create_response: bool) -> None:
        for frame in frames:
            await h.run(commands.AppendAudio(format="pcm_f32le", sample_rate_hz=16000, video_frames=(frame,)))
        await h.run(commands.Commit(create_response=create_response))

    h = await open_harness(auto_response=False)
    try:
        request_id = None
        if scenario != "retained_twice":
            await h.run(append_audio())
            await h.run(commands.Commit(create_response=True))
            request_id = h.port.submissions[0].context.request_id
            response_id = h.session.active_response_id
            await h.deliver_and_settle(tts_output(request_id, samples=24000, text="sure"))
            await h.run(commands.AckPlayback(response_id=response_id, played_ms=1000))

        await commit_frames(("a1", "a2"), create_response=scenario == "deferred_twice")
        if scenario == "deferred_then_flushed":
            assert isinstance(request_id, str)
            await h.deliver_and_settle(tts_output(request_id, samples=0, text="", finished=True))
        await commit_frames(("b1", "b2"), create_response=scenario != "retained_twice")
        if scenario == "deferred_twice":
            assert isinstance(request_id, str)
            await h.deliver_and_settle(tts_output(request_id, samples=0, text="", finished=True))
        if scenario == "retained_twice":
            await h.run(commands.CreateResponse())

        payloads = [s.prompt["model_intermediate_buffer"]["duplex"]["payload"] for s in h.port.submissions]
        turn = payloads if scenario == "retained_twice" else payloads[1:]
        assert [p.get("video_frames") for p in turn] == [["a1"], ["a2"], ["b1"], ["b2"]]
        assert all(p.get("force_listen") is True for p in turn[:-1])
        assert not h.runner.model_state.commit_prefix_payloads
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_response_create_with_only_a_surviving_stream_claim_is_refused() -> None:
    """A listen claim that outlived its input is not pending work.

    A native session keeps the stream bound after the input stops, and the
    last unit leaves ``active_request_id`` pointing at it. Neither owns the
    turn, so the create must reach the nothing-to-answer refusal instead of
    ``response_already_active`` (nothing is active) or a silent drop.
    """
    h = await open_harness(auto_response=True)
    try:
        await h.run(append_audio(is_speech=False))
        request_id = h.stage0_request_id()
        await h.deliver_and_settle(
            listen_output(request_id),
            stage_id=0,
            segment_finished=True,
            segment_token_ids=[11, 12, LISTEN_TOKEN_ID],
            segment_output_metadata={"meta.listen_token_id": LISTEN_TOKEN_ID},
        )
        await h.run(commands.Commit(create_response=True))
        assert h.runner.run.stream_request_id is not None
        assert not h.runner.tasks.append_tasks
        assert h.session.active_response_id is None

        events = await h.run(commands.CreateResponse(event_id="evt-create"))
        assert types(events) == ["error"], events
        assert events[0].code == "response_create_without_input"
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_response_create_waits_while_a_held_prefix_is_still_submitting() -> None:
    """A create with an in-flight append behind it must wait, not be refused.

    ``_submit_held_commit_prefixes`` admits one retained listen-only unit at a
    time before the terminal payload. During that window the only trace of the
    pending turn is the tracked append task, so the nothing-to-answer refusals
    must not fire -- the terminal append that follows answers the create.
    """
    h = await open_harness(auto_response=False)
    try:
        release = asyncio.Event()

        async def _pending_append() -> bool:
            await release.wait()
            return True

        task = asyncio.create_task(_pending_append())
        h.runner.tasks.track_append_task(task, epoch=h.session.epoch, final=False, response_bound=False)
        try:
            events = await h.run(commands.CreateResponse(event_id="evt-create"))
            assert types(events) == [], events
        finally:
            release.set()
            await task
    finally:
        await close_harness(h)


@pytest.mark.parametrize("input_clock", [False, True])
@pytest.mark.parametrize("retained_request", [False, True])
@pytest.mark.parametrize("interrupt", ["vad", "client"])
@pytest.mark.asyncio
async def test_barge_in_clears_completed_response_on_retained_stream(
    monkeypatch: pytest.MonkeyPatch, retained_request: bool, interrupt: str, input_clock: bool
) -> None:
    if input_clock:
        # Opt in only the harness model, as in the input-clock runner tests.
        monkeypatch.setattr(MiniCPMO45DuplexPlugin, "supports_input_clock", True)
    h = await open_harness(extra_body={"clock": "input"} if input_clock else None)
    try:
        h.session.config.playback_commit_policy = "ack_only"
        request_id = await _open_active_response(h)
        response_id = h.session.active_response_id
        events = await h.deliver_and_settle(tts_output(request_id, samples=24000, text="hello", turn_end=True))
        assert find(events, "response.done").status == "completed"
        assert h.session.active_response_id is None
        assert h.session.playback.sent_ms > h.session.playback.committed_ms
        h.runner.run.stream_request_id = request_id
        if not retained_request:
            h.session.clear_request()
        if interrupt == "vad":
            assert await h.runner._barge_in_for_overlap({}, {"cancel_reason": "turn_detected"})
            events = await h.settle()
        else:
            events = await h.run(commands.BargeIn())
        cleared = [event for event in events if event.type == "output_audio_buffer.cleared"]
        assert len(cleared) == 1, types(events)
        assert cleared[0].response_id == response_id
        assert "response.done" not in types(events)
        assert h.session.epoch == 1
    finally:
        await close_harness(h)

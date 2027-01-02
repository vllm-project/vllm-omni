# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Engine-resident session runner: one ordered mailbox and one session state per duplex session.

``DuplexSessionRunner`` owns the whole lifecycle of one session on the
orchestrator loop (the session is never touched from another thread):

* every mutation of ``DuplexEngineSession`` happens on this loop, through the
  mailbox worker (commands, stage outputs, internal items) or through tracked
  tasks that re-validate ``(epoch, turn_id)`` after each ``await``;
* appends are planned with the model plugin and submitted to the stage port
  in wire order on the per-session append tail (no RPC hop);
* stage outputs are pushed in by ``DuplexOrchestrator._intercept_stage_output``
  instead of being polled through request queues;
* everything the session says leaves as typed events through
  ``DuplexSessionManager.emit`` after terminal-acceptance / stale-epoch
  filtering, so a cancelled epoch can never speak again.
"""

from __future__ import annotations

import asyncio
import sys
import time
import uuid
from collections import deque
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import TYPE_CHECKING, Literal, TypeVar, cast

import pybase64 as base64
import torch
from vllm.logger import init_logger

from vllm_omni.engine import CONTEXT_LENGTH_EXCEEDED
from vllm_omni.engine.duplex.commands import (
    AckPlayback,
    AppendAudio,
    AppendText,
    BargeIn,
    CancelFunctionCall,
    CancelInput,
    CancelResponse,
    ClearInput,
    ClearOutputAudio,
    CloseSession,
    Commit,
    CreateItem,
    CreateResponse,
    DeleteItem,
    DuplexCommand,
    DuplexCommandError,
    GetSessionStats,
    Heartbeat,
    SignalTurn,
    TruncateItem,
    UpdateSession,
    command_from_realtime,
)
from vllm_omni.engine.duplex.config import (
    FUNCTION_CALL_INTERRUPT_POLICY_KEY,
    DuplexConfigError,
    DuplexOverlapPolicy,
    DuplexPlaybackCommitPolicy,
    DuplexSessionState,
    DuplexTurnState,
    ResponseCreateOptions,
    effective_function_call_retry_policy,
    input_clocked,
    resolve_function_call_policy,
    resolve_tool_result_timeout_s,
)
from vllm_omni.engine.duplex.contracts import (
    DuplexOutputContext,
    DuplexOutputDecision,
    DuplexStagePort,
)
from vllm_omni.engine.duplex.events import (
    DuplexEvent,
    InputCleared,
    OutputAudioCleared,
    PlaybackAcknowledged,
    ResponseDone,
    SessionExpired,
    SessionHeartbeatAck,
    SessionStats,
    TurnEvent,
)
from vllm_omni.engine.duplex.plugin import (
    DuplexModelPlugin,
    DuplexModelSessionState,
    DuplexUnitDecision,
    PcmAppendReservation,
    settle_response_runtime,
)
from vllm_omni.engine.duplex.realtime_events import (
    RealtimeProjectionState,
    clear_input_buffer,
    discard_pending_commit_item,
    discard_pending_input_audio,
    note_input_append,
    resolve_cancel_response,
    resolve_clear_output_audio,
    resolve_commit,
    resolve_create_item,
    resolve_delete_item,
    resolve_truncate_item,
    retrieve_item_events,
)
from vllm_omni.engine.duplex.session import helpers, overlap_policy, playback_ledger
from vllm_omni.engine.duplex.session.append_task import AppendAttempt
from vllm_omni.engine.duplex.session.commit_policy import CommitAction, CommitSnapshot, decide_commit_action
from vllm_omni.engine.duplex.session.context import (
    DuplexRunState,
    DuplexSessionContext,
    DuplexSessionTasks,
    StageOutput,
)
from vllm_omni.engine.duplex.session.control import SessionControl, TurnDetectionAudioError
from vllm_omni.engine.duplex.session.emitter import SessionEmitter
from vllm_omni.engine.duplex.session.engine_session import DuplexEngineSession
from vllm_omni.engine.duplex.session.history_calibration import HistoryCalibration
from vllm_omni.engine.duplex.session.input_clock import (
    ACKNOWLEDGED_INPUTS,
    DECISION_CANCELLED,
    DECISION_TIMED_OUT,
    InputClock,
    InputClockUnit,
    PendingAck,
    StageProgress,
    unit_max_age_s,
    unit_receipts_enabled,
    unit_timeout_s,
)
from vllm_omni.engine.duplex.session.lease import DuplexLeaseActivity
from vllm_omni.engine.duplex.session.memory_runtime import SessionMemoryRuntime
from vllm_omni.engine.duplex.session.model_channel import ModelChannel
from vllm_omni.engine.duplex.session.tool_calls import (
    LoopTimerScheduler,
    ToolCallAbandonment,
    ToolCallLedger,
    ToolCallSettlement,
    ToolCallState,
)
from vllm_omni.engine.duplex.session.tool_input import BufferedAudioItem, NativeToolInput
from vllm_omni.engine.duplex.turn_detection import (
    TurnDetectionResult,
)
from vllm_omni.metrics.stats import StageRequestStats
from vllm_omni.protocol.duplex import CONVERTIBLE_INPUT_FORMATS, convert_input_audio_with_rate
from vllm_omni.protocol.duplex.action_records import STATUS_TRUNCATED_CLOSE, STATUS_TRUNCATED_INTERRUPTION

if TYPE_CHECKING:
    from vllm.config import ModelConfig
    from vllm.outputs import RequestOutput

    from vllm_omni.engine.duplex.session.manager import DuplexSessionManager

logger = init_logger(__name__)

#: How long a stage-progress record of an input-clocked session waits for the
#: response continuations spawned by its output's handler before the
#: acknowledgement goes out without them (``_on_stage_progress``).
CONTINUATION_SETTLE_TIMEOUT_S = 1.0
#: How long a client close waits for submitted audio to reach the action
#: ledger before it seals, and how long when nothing has been recorded yet.
GRACEFUL_CLOSE_FLUSH_TIMEOUT_S = 5.0
GRACEFUL_CLOSE_FIRST_UNIT_TIMEOUT_S = 2.0

_OffloadT = TypeVar("_OffloadT")


def capture_flush_status(recorded: int, unclaimed: int, *, elapsed: float) -> Literal["wait", "ready", "incomplete"]:
    """Whether a capture close may seal: ``wait``, ``ready`` or ``incomplete``.

    ``recorded`` is the units in the open scope, ``unclaimed`` the submitted
    input notes no unit has claimed and ``elapsed`` the seconds waited so far.
    ``ready`` once nothing is outstanding, or at ``GRACEFUL_CLOSE_FLUSH_TIMEOUT_S``
    with one note still open after something was recorded (a partial unit the
    model never sampled). ``incomplete`` at ``GRACEFUL_CLOSE_FIRST_UNIT_TIMEOUT_S``
    with nothing recorded, or at the flush timeout with more than that one note
    missing.
    """
    if unclaimed <= 0:
        return "ready"
    if recorded == 0 and elapsed >= GRACEFUL_CLOSE_FIRST_UNIT_TIMEOUT_S:
        return "incomplete"
    if elapsed >= GRACEFUL_CLOSE_FLUSH_TIMEOUT_S:
        return "ready" if recorded > 0 and unclaimed <= 1 else "incomplete"
    return "wait"


@dataclass(frozen=True, slots=True)
class _Internal:
    """Runner-internal mailbox item (its payload runs through the dict-based handlers)."""

    kind: str
    payload: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class _DeferredSilenceContinuation:
    """A continuation that lost the race to audio still awaiting decode.

    Replay it only if that audio settles without a submission. The fences are
    the ones ``maybe_continue_response`` already checks, so a barge-in or a
    finished response drops the replay instead of appending into a new turn.
    """

    expected_epoch: int | None
    expected_response_id: str | None
    expected_model_turn_id: int | None
    # Real input can replace the append chain without changing these owners.
    # A sleeper from the previous chain must leave the newer deferred slot alone.
    append_tail: asyncio.Task[bool] | None
    # ``None`` and an already-finished task are not unique chain ids. This
    # increases every time a continuation stores the slot, so an older sleeper
    # cannot clear or replace one stored while it was waiting.
    defer_generation: int
    playback_backpressured: bool = False


@dataclass(frozen=True, slots=True)
class _RefusedInput:
    """An input the manager refused at admission (``input_refused``) in an input-clocked session.

    Only its acknowledgement travels, in input order; its payload is not kept.
    """

    ack: PendingAck


_CANCEL_EVENTS = frozenset({"input.cancel", "response.cancel", "barge_in", "output_audio_buffer.clear"})
#: How often an input-clocked session checks its unit timeouts while units are in flight.
_INPUT_CLOCK_CHECK_INTERVAL_S = 1.0


# A client streaming real input at exactly chunk_period_s races the first
# continuation's deadline: ordinary jitter can let the deadline fire before
# the next real append physically arrives, so both get submitted as separate
# model steps instead of the real append superseding the continuation. A
# fixed 30ms margin measurably reduced but did not eliminate this -- real
# client jitter (network, scheduling, bursty delivery) regularly exceeds a
# small fixed constant. Too little margin recreates the race; too much just
# delays idle-continuation by a few hundred ms, imperceptible in a voice
# conversation -- so scale generously with the model's own cadence rather
# than guessing one constant for every model's chunk_period_s, with a cap so
# large-native-unit models (e.g. a 1 s chunk_period_s) don't get an
# excessive multi-second idle-detection delay.
_CONTINUATION_JITTER_MARGIN_FACTOR = 2.0
_CONTINUATION_JITTER_MARGIN_CAP_S = 0.25


def _continuation_jitter_margin_s(chunk_period_s: float) -> float:
    if chunk_period_s <= 0:
        return 0.0
    return min(_CONTINUATION_JITTER_MARGIN_FACTOR * chunk_period_s, _CONTINUATION_JITTER_MARGIN_CAP_S)


def compute_silence_continuation_deadline(
    *,
    chunk_period_s: float,
    now: float,
    last_submit: float | None,
    current_deadline: float | None,
) -> tuple[float, float]:
    """Return the silence continuation schedule ``(delay_s, next_silence_deadline)``.

    The first continuation anchors to the latest accepted append's submission
    time plus a jitter margin (see :func:`_continuation_jitter_margin_s`),
    falling back to ``now`` when no submission exists. Later continuations
    advance from the current deadline instead of from ``now``, so pipeline
    processing time does not accumulate as timer drift (the margin is only
    added once per anchor, not every period). When the schedule is more than
    one period overdue it is stale: one continuation submits immediately and
    the schedule restarts from ``now`` (``next_silence_deadline = now +
    chunk_period_s``) instead of firing a burst of catch-ups.

    ``delay_s`` is the wait before this continuation and
    ``next_silence_deadline`` the deadline for the following one.
    """
    if current_deadline is None:
        base = last_submit if last_submit is not None else now
        deadline = base + chunk_period_s + _continuation_jitter_margin_s(chunk_period_s)
    else:
        deadline = current_deadline
    if now - deadline > chunk_period_s:
        deadline = now
    delay_s = max(0.0, deadline - now)
    return delay_s, deadline + chunk_period_s


def _is_vision_unit(payload: dict[str, object]) -> bool:
    return bool(payload.get("video_frames")) and not payload.get("audio")


def _restore_buffer_flags(projector: RealtimeProjectionState, flags: tuple[bool, bool]) -> None:
    projector.input_audio_buffer_has_audio, projector.input_audio_buffer_has_independent_video = flags


class DuplexSessionRunner:
    """Owns one ``DuplexEngineSession`` on the orchestrator loop (see module docstring)."""

    def __init__(
        self,
        *,
        session: DuplexEngineSession,
        plugin: DuplexModelPlugin,
        stage_port: DuplexStagePort,
        manager: DuplexSessionManager,
        model_config: ModelConfig | None,
    ) -> None:
        self.session = session
        self.plugin = plugin
        self.stage_port = stage_port
        self.manager = manager
        self.model_config = model_config
        if session.model_state is None:
            session.model_state = plugin.create_session_state()
        self.model_state: DuplexModelSessionState = session.model_state
        self.tasks = DuplexSessionTasks()
        self._mailbox: asyncio.Queue[DuplexCommand | StageOutput | StageProgress | _RefusedInput | _Internal] = (
            asyncio.Queue()
        )
        # Audio awaiting mailbox dispatch or offloaded decoding is real input
        # too, even before it reaches the PCM buffer. Continuations must not
        # insert a synthetic frame ahead of that already-received audio.
        self._pending_input_appends = 0
        # Last speech append the current uncommitted buffer accepted. A VAD
        # commit echoes it so a later mic frame cannot steal this turn's JPEG.
        self._last_speech_input_event_id: str | None = None
        # Set when a continuation bails because of that counter, and replayed
        # only if the append then submits nothing (overlap drop / ack /
        # continue_output). A real submission clears it.
        self._deferred_silence: _DeferredSilenceContinuation | None = None
        self._silence_defer_generation = 0
        self._resuming_playback_for: tuple[int, str] | None = None
        self._worker: asyncio.Task[None] | None = None
        self._worker_stopped = False
        self._loop: asyncio.AbstractEventLoop | None = None
        self._background_tasks: set[asyncio.Task[None]] = set()
        #: Response continuations a stage-progress record already waited for in vain
        #: (``_on_stage_progress``): later records do not wait for them again.
        self._timed_out_continuations: set[asyncio.Task[None]] = set()
        #: Flags more than one component reads and writes (see session_context).
        self.run = DuplexRunState()
        # Delivery fences for immutable decisions, not another admission book.
        # IDs cannot be rebound and their count is bounded by the ledger budget.
        self._finalized_tool_calls: set[str] = set()
        self._applied_tool_call_settlements: set[str] = set()
        #: Function calls this session exposed and their one terminal state each.
        #: Created before the context because the components read it through the
        #: context; the timer seam is attached in ``start`` (it needs the loop).
        self.tool_calls = ToolCallLedger(
            max_calls=manager.runtime_config.max_tool_calls_per_session,
            clock=session._clock,
            timeout_s=resolve_tool_result_timeout_s(session.config.extra_body),
            on_expire=self._enqueue_tool_call_expiry,
            on_settle=self._enqueue_tool_call_settlement,
            keep_on_epoch_advance=(
                resolve_function_call_policy(session.config.extra_body, FUNCTION_CALL_INTERRUPT_POLICY_KEY) == "keep"
            ),
            user_turn_seq=(
                session.user_turn_seq
                if effective_function_call_retry_policy(session.capabilities, session.config.extra_body) == "user_turn"
                else None
            ),
        )
        self.ctx = DuplexSessionContext(
            session=session,
            model_state=self.model_state,
            plugin=plugin,
            stage_port=stage_port,
            manager=manager,
            tasks=self.tasks,
            run=self.run,
            services=self,
            tool_calls=self.tool_calls,
        )
        self.out = SessionEmitter(self.ctx, promote_deferred_overlap=self._promote_deferred_overlap_later)
        self.memory = SessionMemoryRuntime(self.ctx, post=self._post_memory_event, wake=self._wake_memory)
        calibration = plugin.history_calibrator(manager.runtime_config) if session.capabilities.emits_audio else None
        if calibration is not None:
            self.ctx.history_calibration = HistoryCalibration(
                session,
                calibration.calibrate,
                max_bytes=manager.runtime_config.history_audio_max_bytes_per_session,
                timeout_s=manager.runtime_config.history_calibration_timeout_ms / 1000,
                requires_audio=calibration.requires_audio,
                on_applied=self._settle_stored_answer,
            )
        self.model = ModelChannel(
            self.ctx,
            self.out,
            close_from_runtime=self._close_from_runtime,
            schedule_silence_continuation=self._schedule_silence_continuation,
            silence_continuation_enabled=self._silence_continuation_enabled,
            abort_request=self._abort_request_background,
            rearm_playback_deferred_silence=self._maybe_rearm_playback_deferred_silence,
        )
        self.control = SessionControl(
            self.ctx,
            self.out,
            self.model,
            wait_for_append_tail=self._wait_for_append_tail,
        )
        self._resident_stage0_segments = 0
        self._resident_tts_drained_at_turn: int | None = 0
        self._last_buffered_pcm_at: float | None = None
        clocked = input_clocked(session.config.extra_body)
        self._unit_tracker: InputClock | None = None
        if clocked or unit_receipts_enabled(session.config.extra_body):
            clock_options = session.config.extra_body if clocked else None
            self._unit_tracker = InputClock(
                receipts_only=not clocked,
                emit=self._emit_events,
                plugin=plugin,
                runtime_config=self._input_clock_runtime_config,
                unit_timeout_s=unit_timeout_s(clock_options),
                unit_max_age_s=unit_max_age_s(clock_options),
                clock=session._clock,
            )
        self._input_clock = self._unit_tracker if clocked else None
        #: Acknowledgement owed for the client input being handled right now.
        self._current_input_ack: PendingAck | None = None
        #: Acknowledgements of the clocked inputs on the mailbox, in admission order.
        self._admitted_acks: deque[PendingAck] = deque()
        #: The unit each append task in flight carries, until its outcome is settled.
        self._input_clock_appends: dict[asyncio.Task[bool], InputClockUnit] = {}
        #: Timeout-check timer, armed while the input clock has units in flight.
        self._input_clock_timer: asyncio.TimerHandle | None = None
        self._input_clock_expire_queued = False
        self._input_clock_config: tuple[int, Mapping[str, object]] | None = None
        self.tool_input = NativeToolInput(self)

    # ------------------------------------------------------------------ #
    # Public interface                                                   #
    # ------------------------------------------------------------------ #

    def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        self.tool_calls.set_scheduler(LoopTimerScheduler(self._loop))
        session = self.session
        if self.out.projector is None:
            default_payload = session.config.extra_body.get("realtime_session_payload")
            self.out.projector = RealtimeProjectionState(
                session_id=session.session_id,
                model=session.config.model,
                default_payload=default_payload if isinstance(default_payload, Mapping) else None,
                initial_session_update=True,
            )
        # Every client speaks the Realtime protocol now; the old runner forced
        # the ACK-only playback ledger for that path.
        session.config.playback_commit_policy = DuplexPlaybackCommitPolicy.ACK_ONLY.value
        self.control.init_turn_detection()
        self._worker = self._loop.create_task(self._run(), name=f"duplex-session-{session.session_id}")
        self.emit({"type": "session.created", "session": session.as_public_dict()})

    def submit(self, command: DuplexCommand) -> None:
        if isinstance(command, AppendAudio | AppendText):
            self._pending_input_appends += 1
        clock = self._input_clock
        if clock is not None and command.wire_type in ACKNOWLEDGED_INPUTS:
            # Indexed on admission, in wire order: a teardown before the worker
            # reaches it still acknowledges it. The worker takes the commands in
            # the same order, so it takes their acknowledgements in order too.
            self._admitted_acks.append(clock.admit_input(command.wire_type))
        self._mailbox.put_nowait(command)

    def on_stage_work(self, rows: Sequence[tuple[int, int, int, int, int]]) -> None:
        """Record ``(stage_id, epoch, seq, start_ns, duration_ns)`` step spans (orchestrator loop).

        Spans arrive with the raw stage output, not with a session output: a step
        whose output never reaches the session still did work for its chunk.
        """
        if self.session.perf is not None:
            self.session.perf.record_stage_work(rows)

    def input_refused(self, command: DuplexCommand, code: str) -> None:
        """The manager refused ``command`` at admission and answered it with error ``code``.

        An input-clocked session still owes an append / commit /
        ``response.create`` its acknowledgement, in input order, as
        ``decision: "rejected"`` with ``reason`` = ``code``: only a marker joins
        the mailbox (the payload is not kept), and the acknowledgement follows
        those of the inputs before it. A no-op without the clock.
        """
        clock = self._input_clock
        if clock is None or command.wire_type not in ACKNOWLEDGED_INPUTS:
            return
        self._mailbox.put_nowait(_RefusedInput(clock.admit_input(command.wire_type, refused=code)))

    def submit_capture_step(self, stage_id: int, request_id: str, context: DuplexOutputContext) -> None:
        """Queue one step's action-capture payload for ledger ingest, nothing else."""
        self._mailbox.put_nowait(
            StageOutput(
                stage_id=stage_id,
                output=None,
                metrics=None,
                request_id=request_id,
                context=context,
                decision=None,
                project_output=False,
                capture_only=True,
            )
        )

    def on_turn_controller_output(
        self,
        stage_id: int,
        output: RequestOutput,
        *,
        request_id: str,
    ) -> bool:
        """Consume one decoupled control-plane sidecar output (never forwarded to data plane)."""
        del stage_id
        handler = getattr(self.plugin, "on_turn_controller_output", None)
        if callable(handler):
            try:
                handler(self.model_state, output, request_id=request_id)
            except TypeError:
                handler(self.model_state, output)
        return True

    def on_stage_output(
        self,
        stage_id: int,
        output: RequestOutput,
        metrics: StageRequestStats | None,
        *,
        request_id: str,
        context: DuplexOutputContext,
        streaming_context: object | None = None,
        input_transcript: str | None = None,
        input_item_id: str | None = None,
    ) -> bool:
        """Accept one stage output (orchestrator loop); return True when it must not be forwarded."""
        perf = self.session.perf
        if perf is not None and context.perf_chunks:
            # Marked here, not on the mailbox: forwarded outputs never reach it.
            perf.mark_handled(context.perf_chunks)
        if self.memory.on_output(request_id, output, finished=context.segment_finished):
            return True
        self.memory.on_foreground_stage_output(
            stage_id, request_id, context, finished=bool(getattr(output, "finished", False))
        )
        if self.model.is_input_transcription(request_id):
            self._mailbox.put_nowait(
                StageOutput(
                    stage_id=stage_id,
                    output=output,
                    metrics=metrics,
                    request_id=request_id,
                    context=context,
                    decision=None,
                    input_transcript=input_transcript,
                    input_item_id=input_item_id,
                    project_output=False,
                )
            )
            return True
        decision: DuplexOutputDecision | None = None
        project = False
        if stage_id < context.final_stage_id or (stage_id == 0 and self.run.interruption_pending):
            decision = self.model.decide_output(stage_id, output, context, streaming_context=streaming_context)
            # Optional mid-pipeline projection: client sees this stage; TTS still runs.
            if decision is None:
                project = self.model.project_intermediate_output(stage_id, output, context)
        if (
            stage_id == 0
            and context.segment_finished
            and self.session.capabilities.supports_input_processing_ack
            and context.identity.fence.epoch == self.session.epoch
            and not self.run.closing
            and self.session.state == DuplexSessionState.OPEN
        ):
            encoded_item_id = context.segment_output_metadata.get("meta.duplex_input_item_id_utf8")
            if isinstance(encoded_item_id, torch.Tensor) and encoded_item_id.numel():
                item_id = bytes(encoded_item_id.reshape(-1).tolist()).decode("utf-8")
                self._mailbox.put_nowait(
                    _Internal(
                        "input_processed",
                        {
                            "epoch": self.session.epoch,
                            "item_id": item_id,
                            "model_listen": decision is not None and decision.metadata.get("model_listen") is True,
                            "model_turn_id": context.model_turn_id,
                            "final_stage0_output": output if context.final_stage_id == 0 and decision is None else None,
                        },
                    )
                )
        if self.session.capabilities.supports_concurrent_turn_requests and self.model.release_concurrent_turn_requests(
            stage_id, output, context, streaming_context=streaming_context
        ):
            # Never true in an input-clocked session: ``apply_input_clock_capabilities``
            # clears the capability at creation, so a commit during a response waits
            # for it (the deferred-turn path) and the clock credits outputs in order.
            self.run.concurrent_turn_requests_released = True
        progress = self._input_clock_progress(stage_id, output, decision, context)
        consume = decision is not None or stage_id >= context.final_stage_id
        if stage_id == 0 and not consume:
            self._note_resident_stage0_end(request_id, context, forwarded=True)
        project_intermediate = self.plugin.projects_intermediate_outputs and stage_id == 0
        project_output = consume or project or project_intermediate
        # Every capture-stage delivery must reach the mailbox: the ledger ingests
        # there and a missing payload is only detectable there.
        ingest_capture = self.session.config.action_capture and stage_id in self.plugin.action_capture_stage_ids()
        if not project_output:
            # Stage0 text without a direct decision feeds the TTS stage as before.
            # Its metrics still have to reach the client: before sessions moved
            # into the engine the orchestrator published them as a standalone
            # ``StageMetricsMessage``, a path session-owned requests no longer
            # take. Hand them to the session instead of dropping them, on the
            # mailbox so they stay ordered with this session's other work.
            self._stash_stage_metrics(stage_id, metrics, output)
            if not input_transcript and not ingest_capture:
                if progress is not None and not self.run.closing and self.session.state != DuplexSessionState.CLOSED:
                    # Behind everything this output put on the mailbox.
                    self._mailbox.put_nowait(progress)
                return False
        if project and not consume:
            # Stage1 thinker text is projected to the client, but that event
            # does not carry engine metrics. Stash them on the same mailbox as
            # a pass-through stage so the spoken-turn audio events include
            # Stage1 TTFT/TPOT.
            self._stash_stage_metrics(stage_id, metrics, output)
        if self.run.closing or self.session.state == DuplexSessionState.CLOSED:
            return True
        self._mailbox.put_nowait(
            StageOutput(
                stage_id=stage_id,
                output=output,
                metrics=metrics,
                request_id=request_id,
                context=context,
                decision=decision,
                input_transcript=input_transcript,
                input_item_id=input_item_id,
                project_output=project_output,
            )
        )
        if progress is not None:
            # Behind the output it describes: the unit is only accounted for
            # once that output's events have been emitted.
            self._mailbox.put_nowait(progress)
        # Projection-only must still forward to the next stage (return False).
        return consume

    def _note_resident_stage0_end(self, request_id: str, context: DuplexOutputContext, *, forwarded: bool) -> None:
        if (
            context.segment_finished
            and context.identity.fence.epoch == self.session.epoch
            and request_id == self.manager.stage_request_id(context.identity.fence, stage_id=0)
        ):
            self._resident_stage0_segments += 1
            if forwarded:
                # Direct LISTENs leave any preceding Talker handoff outstanding.
                self._resident_tts_drained_at_turn = (
                    None if context.model_turn_id is None else context.model_turn_id + 1
                )
                if not self.run.closing and self.session.state != DuplexSessionState.CLOSED:
                    self._mailbox.put_nowait(
                        _Internal(
                            "stage0_unit_forwarded",
                            {
                                "epoch": context.identity.fence.epoch,
                                "model_turn_id": context.model_turn_id,
                                "ledger_generation": self.run.submitted_unit_ledger_generation,
                            },
                        )
                    )

    # ------------------------------------------------------------------ #
    # Input clock (``extra_body.clock == "input"``)                       #
    # ------------------------------------------------------------------ #

    @property
    def input_clocked(self) -> bool:
        """Whether model time advances only with client input (see ``input_clock``)."""
        return self._input_clock is not None

    @property
    def admitted_inputs(self) -> int | None:
        """Input-clocked sessions: inputs admitted so far (the latest ``input_index``); ``None`` otherwise."""
        return self._input_clock.input_count if self._input_clock is not None else None

    def _input_clock_runtime_config(self) -> Mapping[str, object]:
        """The session's runtime configuration for the clock's plugin hooks, re-read after a ``session.update``."""
        # ``session.runtime_config`` copies; take a new copy only after a session.update replaced it.
        generation = self.session.config_generation
        cached = self._input_clock_config
        if cached is None or cached[0] != generation:
            cached = (generation, self.session.runtime_config)
            self._input_clock_config = cached
        return cached[1]

    def _arm_input_clock_timer(self) -> None:
        """Check the unit timeouts once a second while units are in flight (a timer, not a task)."""
        if self._input_clock_timer is not None or self._worker_stopped:
            return
        loop = self._loop or asyncio.get_running_loop()
        self._input_clock_timer = loop.call_later(_INPUT_CLOCK_CHECK_INTERVAL_S, self._on_input_clock_timer)

    def _on_input_clock_timer(self) -> None:
        """The once-a-second timer fired (off the mailbox): queue the check, which runs on it."""
        self._input_clock_timer = None
        self._queue_input_clock_expire()

    def _queue_input_clock_expire(self) -> None:
        """Queue one timeout check (at most one is queued at a time; none once the session is closing)."""
        # Checked on the mailbox, behind the outputs already queued: a timeout
        # never overtakes an output (or its acknowledgement) that arrived first.
        if self._input_clock_expire_queued or self.run.closing or self.session.state == DuplexSessionState.CLOSED:
            return
        self._input_clock_expire_queued = True
        self._mailbox.put_nowait(_Internal("input_clock_expire"))

    def _on_input_clock_expire(self) -> None:
        """Run the queued timeout check: settle the units that are due and re-arm the timer while units are open."""
        self._input_clock_expire_queued = False
        clock = self._unit_tracker
        if clock is None or self.run.closing or self.session.state == DuplexSessionState.CLOSED:
            return
        clock.expire()
        if clock.has_open_units():
            self._arm_input_clock_timer()

    def _acknowledge_refused_input(self, ack: PendingAck) -> None:
        """An input refused at admission caused nothing: acknowledge it after the inputs before it."""
        clock = self._input_clock
        assert clock is not None, "only an input-clocked session queues these"
        clock.begin_input(ack)
        clock.end_input(ack)

    async def _on_clocked_command(self, command: DuplexCommand, ack: PendingAck) -> None:
        """Run one acknowledged input of an input-clocked session; it is acknowledged once its outputs are out.

        Every such input gets its acknowledgement, including one the handler
        rejects with an error: it then caused nothing.
        """
        clock = self._input_clock
        assert clock is not None, "only an input-clocked session takes acknowledgements"
        clock.begin_input(ack)
        self._current_input_ack = ack
        try:
            await self._on_command(command)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # Reported before the acknowledgement, which then follows it.
            self._report_handler_failure(command, exc)
        finally:
            self._current_input_ack = None
            clock.end_input(ack)

    def _track_input_clock_append(self, task: asyncio.Task[bool], unit: InputClockUnit) -> None:
        """Settle ``unit`` from the outcome of the append task that carries its Stage-0 submission.

        The task's done callback only queues an ``input_clock_settle`` item;
        ``_on_input_clock_settle`` does the settling on the mailbox.
        """
        self._input_clock_appends[task] = unit

        def _append_done(done: asyncio.Task[bool]) -> None:
            # Settled on the mailbox, behind the outputs already queued, so the
            # acknowledgement it may release cannot overtake them.
            self._mailbox.put_nowait(_Internal("input_clock_settle", {"task": done}))

        task.add_done_callback(_append_done)

    def _on_input_clock_settle(self, task: asyncio.Task[bool]) -> None:
        """An append task ended: settle its unit if it never reached Stage 0."""
        unit = self._input_clock_appends.pop(task, None)
        clock = self._unit_tracker
        if unit is None or clock is None:
            return
        if task.cancelled():
            # Cancelled by a cancel / barge-in (which settled the unit with its
            # reason) or a teardown (which settles every unit).
            return
        clock.append_finished(unit)

    def _settle_cancelled_units(self, reason: str) -> None:
        """After a cancel: settle the appends it called off, the cancelled epochs' units, a dropped deferred turn."""
        clock = self._unit_tracker
        if clock is None:
            return
        for task, unit in list(self._input_clock_appends.items()):
            if task.cancelled() or self.tasks.cancelled_by_runner(task):
                # Called off by this cancel, whether or not it advanced the epoch.
                del self._input_clock_appends[task]
                clock.settle_unit(unit, DECISION_CANCELLED, reason=reason)
        clock.cancel_open(reason, before_epoch=self.session.epoch)
        # A deferred turn is submitted by the end of the response it waits for,
        # and a cancelled response does not submit it: its slot is released
        # even when the cancel kept its audio (``output_audio_buffer.clear``,
        # an overlap barge-in). That audio is then submitted by the next
        # commit or ``response.create``, as that input's own unit.
        self._release_dropped_deferred_turn(reason, response_cancelled=True)

    def _release_dropped_deferred_turn(self, reason: str, *, response_cancelled: bool = False) -> None:
        """Release the reserved slot of a deferred turn whose audio is gone or whose response was cancelled."""
        clock = self._input_clock
        if clock is None:
            return
        model_state = self.model_state
        live_turn = (
            model_state.committed_audio_operation_id if model_state.committed_audio_payload is not None else None
        )
        for turn in clock.placeholder_turns():
            if response_cancelled or turn is None or turn != live_turn:
                clock.release_placeholder(turn, reason)

    def _close_input_clock(self, reason: str) -> None:
        """Teardown: acknowledge every owed input (``aborted`` units) before the terminal event."""
        clock = self._unit_tracker
        if clock is not None:
            clock.close(reason)

    async def _on_stage_progress(self, progress: StageProgress) -> None:
        """Credit one stage output to the input clock, behind the events that output emitted.

        Queued by ``on_stage_output`` right after the output's events, so an
        acknowledgement the record releases follows them. Waits (bounded) for
        a response continuation the output's handler spawned, see below.
        """
        clock = self._unit_tracker
        if clock is None:
            return
        if self._input_clock is None:
            clock.on_stage_progress(progress)
            return
        # The output's handler may have spawned the response continuation,
        # which can end the response (``response.done``) on its first step;
        # let it finish first, so the acknowledgement follows those events too.
        # In a clocked session it never suspends (no silence continuation), so
        # it is done within a few loop turns. That is an invariant of the
        # continuation, not something this wait can enforce: it is bounded, so
        # a continuation that does block (one that waits for this worker would
        # otherwise deadlock the session) costs an early acknowledgement and a
        # warning, not a stuck session. Once: a continuation this wait gave up
        # on is not waited for by later records, so a persistently blocked one
        # delays one acknowledgement, not every one after it.
        self._timed_out_continuations = {task for task in self._timed_out_continuations if not task.done()}
        continuations = [
            task
            for task in self._background_tasks
            if task.get_name() == "duplex-continue" and not task.done() and task not in self._timed_out_continuations
        ]
        if continuations:
            done, pending = await asyncio.wait(continuations, timeout=CONTINUATION_SETTLE_TIMEOUT_S)
            self._timed_out_continuations.update(pending)
            for task in done:
                if not task.cancelled() and task.exception() is not None:
                    logger.warning(
                        "Duplex session %s response continuation failed: %r",
                        self.session.session_id,
                        task.exception(),
                    )
            if pending:
                logger.warning(
                    "Duplex session %s: %d response continuation(s) still running after %.1fs; acknowledging the "
                    "stage progress without them (a clocked continuation must not block)",
                    self.session.session_id,
                    len(pending),
                    CONTINUATION_SETTLE_TIMEOUT_S,
                )
        clock.on_stage_progress(progress)

    def _input_clock_progress(
        self,
        stage_id: int,
        output: RequestOutput,
        decision: DuplexOutputDecision | None,
        context: DuplexOutputContext,
    ) -> StageProgress | None:
        """The unit-progress record a stage output owes the input clock, or None."""
        clock = self._unit_tracker
        if clock is None:
            return None
        clock.note_progress(context.identity.fence.epoch)
        if stage_id == 0 and not context.segment_finished:
            # Only a Stage-0 segment end decides a unit (``supports_input_clock``):
            # the outputs before it owe the clock nothing but the liveness note.
            return None
        final_stage_id = context.final_stage_id
        final = stage_id >= final_stage_id
        if not (context.segment_finished or final or decision is not None):
            return None
        unit_decision = None
        if decision is not None or (context.segment_finished and not final):
            unit_decision = clock.unit_decision(stage_id=stage_id, decision=decision, output=output, context=context)
        elif stage_id == 0 and final and self.plugin.data_plane.final_stage0_is_listen(output):
            # Projection advances the Thinker's token cursor, so read the outcome first.
            unit_decision = DuplexUnitDecision(label="listen")
        return StageProgress(
            stage_id=stage_id,
            final_stage_id=final_stage_id,
            epoch=context.identity.fence.epoch,
            segment_finished=context.segment_finished,
            decision=unit_decision,
            output=output if final else None,
            context=context if final else None,
        )

    def _stash_stage_metrics(self, stage_id: int, metrics: StageRequestStats | None, output: object) -> None:
        snapshot = self.model.stage_metrics_snapshot(stage_id, metrics, output)
        if snapshot is None or self.run.closing or self.session.state == DuplexSessionState.CLOSED:
            return
        self._mailbox.put_nowait(_Internal("stage_metrics", {"stage_metrics": snapshot}))

    def on_stage_failure(self, stage_id: int, exc: BaseException, *, request_id: str | None = None) -> None:
        """A stage rejected this session's request: fail the owning response.

        Under concurrent turn requests the failing request may belong to a draining
        older response; resolve via ``response_id_for_request`` before falling
        back to ``active_response_id``.

        Runs synchronously on the loop (no mailbox hop): the orchestrator
        expires the session right after this call, so a queued item could be
        cancelled with the worker and the client would only see
        ``session.expired``. Emitting here keeps the order
        ``error`` -> failed ``response.done`` -> ``session.expired``.
        """
        if self.memory.on_error(request_id, exc):
            return
        session = self.session
        if session.state == DuplexSessionState.CLOSED:
            return
        reason = str(exc)
        if reason.partition(":")[0] == CONTEXT_LENGTH_EXCEEDED:
            code = CONTEXT_LENGTH_EXCEEDED
            self._emit_error(code, reason)
        else:
            code = "runtime_data_plane_stream_failed"
            self._emit_error(code, f"Stage-{stage_id} input processor failed: {type(exc).__name__}: {exc}")
        draining_response_id = (
            session.response_id_for_request(request_id)
            if isinstance(request_id, str) and session.is_draining_request(request_id)
            else None
        )
        response_id = draining_response_id or session.active_response_id
        if response_id is None:
            return
        playback = session.playback_for_response(response_id).as_dict()
        if draining_response_id is not None:
            session.clear_draining_for_response(draining_response_id)
            if session.finalize_response_playback(
                draining_response_id, require_audio_complete=self.ctx.history_calibration is not None
            ):
                self._settle_stored_answer(draining_response_id)
            if isinstance(request_id, str):
                session.request_resources.pop((stage_id, request_id), None)
        elif response_id == session.active_response_id:
            session.end_response(commit_text=False)
            session.release_zero_audio_response(response_id)
            settle_response_runtime(self.plugin, session, committed=False, response_id=response_id, release_owner=True)
        self.emit(
            {
                "type": "response.done",
                "session_id": session.session_id,
                "response_id": response_id,
                "epoch": session.epoch,
                "committed": False,
                "status": "failed",
                "status_details": {"type": "failed", "reason": code},
                "playback": playback,
            }
        )

    @property
    def closed_emitted(self) -> bool:
        """Whether ``session.closed`` / ``session.expired`` already left this runner."""
        return self.run.closed_emitted

    def fail_output(self, message: str, *, response_id: str | None, terminal: ResponseDone | None) -> list[DuplexEvent]:
        """Experimental overflow policy: fail this response and close only its session."""
        if self.closing:
            return []
        events = self.out.fail_output(message, response_id=response_id, terminal=terminal)
        self._begin_close("output_backpressure")
        self.manager.close_from_runner(self, "output_backpressure")
        return events

    def mark_closed_emitted(self) -> None:
        """Claim the session's one terminal event for the caller.

        The manager emits the deferred terminal itself, after the stage cleanup;
        recording it here stops a late runtime close emitting a second one.
        """
        self.run.closed_emitted = True
        self.run.closed_deferred = False

    @property
    def closing(self) -> bool:
        """Whether new commands are refused: a capture drain or an irreversible close has begun."""
        return self.run.draining or self.run.closing or self.session.state != DuplexSessionState.OPEN

    async def flush_capture_before_close(self) -> None:
        """Let submitted audio reach the action ledger before the close seals it.

        New commands are refused meanwhile (``closing``); ``run.closing`` stays
        false so the mailbox still ingests the stage outputs in flight. Returns
        at once without a ledger or with capture off, and stops waiting once
        another path has begun the close.
        """
        session = self.session
        if session.actions is None or not session.config.action_capture:
            return
        self.run.draining = True
        loop = asyncio.get_running_loop()
        started = loop.time()
        while not self.run.closing:
            recorded, unclaimed = session.actions.capture_account(session.epoch)
            status = capture_flush_status(recorded, unclaimed, elapsed=loop.time() - started)
            if status != "wait":
                if status == "incomplete":
                    logger.error(
                        "action_capture_incomplete session=%s: %d unit(s) recorded, %d submitted unit(s) unrecorded",
                        session.session_id,
                        recorded,
                        unclaimed,
                    )
                return
            await asyncio.sleep(0.01)

    async def close(self, reason: str, *, emit_closed: bool = True) -> None:
        """Graceful close: cancel work, release the data plane, emit ``session.closed``.

        With ``emit_closed=False`` the manager emits ``session.closed`` itself
        once the stage resources are released, so the event also means "the
        admission slot is free again".
        """
        session = self.session
        if session.state == DuplexSessionState.CLOSED and (self.run.closed_emitted or self.run.closed_deferred):
            await self._stop_worker()
            return
        self._begin_close(reason)
        self._close_input_clock(reason)
        self._discard_buffered_input()
        await self.tasks.cancel_append_tasks()
        self.model.cancel_data_plane_stream()
        await self._cancel_active_response(self.tasks.active_response_task, reason=reason, notify=False)
        self.tasks.active_response_task = None
        self._cleanup_duplex_session_state()
        tc_req_id = getattr(self.model_state, "turn_controller_request_id", None)
        if isinstance(tc_req_id, str) and tc_req_id:
            await self.stage_port.close_turn_controller(tc_req_id, abort=True)
            setattr(self.model_state, "turn_controller_request_id", None)
        if not self.run.closed_emitted and not self.run.closed_deferred:
            self.run.close_reason = self.run.close_reason or reason
            if emit_closed:
                self.run.closed_emitted = True
                self.emit({"type": "session.closed", "session_id": session.session_id, "reason": reason})
            else:
                self.run.closed_deferred = True
        session.close()
        await self._stop_worker()

    async def expire(self, reason: str, *, emit_expired: bool = True) -> None:
        """Lease expiry / runtime cleanup: emit ``session.expired`` and tear down.

        With ``emit_expired=False`` the manager emits the event after the stage
        cleanup (see ``close``).
        """
        session = self.session
        self._begin_close(reason)
        self._close_input_clock(reason)
        if not self.run.closed_emitted:
            if emit_expired:
                # Also when the event was deferred: the manager only emits a
                # deferred terminal for the teardown it drives itself, and an
                # expiry that arrives first (a stage failure racing a wire
                # ``session.close``) takes the runner away from it. Emitting
                # here keeps "every session ends with one terminal event".
                self.run.closed_emitted = True
                self._emit_events([SessionExpired(reason=reason)])
            else:
                self.run.closed_deferred = True
        await self.tasks.cancel_append_tasks()
        self.model.cancel_data_plane_stream()
        active_response_task = self.tasks.active_response_task
        if active_response_task is not None and not active_response_task.done():
            active_response_task.cancel()
            await asyncio.gather(active_response_task, return_exceptions=True)
        self.tasks.active_response_task = None
        if session.active_response_id is not None:
            closing_response_id = session.active_response_id
            session.end_response(commit_text=False, seal_status=STATUS_TRUNCATED_CLOSE)
            settle_response_runtime(self.plugin, session, committed=False, response_id=closing_response_id)
        self._cleanup_duplex_session_state()
        session.close()
        await self._stop_worker()

    async def shutdown(self) -> None:
        self._begin_close("shutdown")
        self.run.closed_emitted = True
        await self.tasks.cancel_append_tasks()
        self.model.cancel_data_plane_stream()
        active_response_task = self.tasks.active_response_task
        if active_response_task is not None and not active_response_task.done():
            active_response_task.cancel()
            await asyncio.gather(active_response_task, return_exceptions=True)
        self.session.close()
        # shutdown clears runners without the normal close path; stash first.
        self.manager._stash_terminal_action_records(self.session)
        await self._stop_worker()

    # ------------------------------------------------------------------ #
    # Worker                                                             #
    # ------------------------------------------------------------------ #

    async def _run(self) -> None:
        while not self._worker_stopped:
            item = await self._mailbox.get()
            try:
                await self._handle_item(item)
                if isinstance(item, (DuplexCommand, StageOutput)):
                    self.memory.maybe_start()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._report_handler_failure(item, exc)
            finally:
                if isinstance(item, AppendAudio | AppendText):
                    self._pending_input_appends -= 1
                    if self._pending_input_appends == 0 and self._deferred_silence is not None:
                        if self._deferred_silence.playback_backpressured:
                            self._maybe_rearm_playback_deferred_silence()
                        else:
                            self.spawn(self._rearm_deferred_silence(), name="duplex-continue")

    def _report_handler_failure(self, item: object, exc: Exception) -> None:
        """Log a command handler's exception and answer the command with an ``internal_error`` carrying its id."""
        logger.exception("Duplex session %s failed handling %r: %s", self.session.session_id, item, exc)
        # The serving reader waits for this command's id. An unstamped
        # internal_error never matches, so the connection parks forever.
        event_id = getattr(item, "event_id", None)
        self._emit_error(
            "internal_error",
            str(exc),
            event_id=event_id if isinstance(event_id, str) and event_id else None,
        )

    async def _stop_worker(self) -> None:
        self.memory.cancel_retry()
        if self.ctx.history_calibration is not None:
            self.ctx.history_calibration.close()
        worker = self._worker
        self._worker = None
        # Set even when the worker itself is stopping (a wire ``session.close``
        # runs inside it): its loop exits after the current item instead of
        # parking on the mailbox forever.
        self._worker_stopped = True
        self.tool_input.cancel_timer()
        if self._input_clock_timer is not None:
            self._input_clock_timer.cancel()
            self._input_clock_timer = None
        for task in list(self._background_tasks):
            task.cancel()
        if self._background_tasks:
            await asyncio.gather(*self._background_tasks, return_exceptions=True)
        self._background_tasks.clear()
        if worker is not None and worker is not asyncio.current_task() and not worker.done():
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)

    def spawn(self, coro: Awaitable[None], *, name: str) -> None:
        task = asyncio.ensure_future(coro)
        task.set_name(name)
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    async def offload(self, fn: Callable[..., _OffloadT], *args: object, **kwargs: object) -> _OffloadT:
        loop = self._loop or asyncio.get_running_loop()
        if kwargs:
            return await loop.run_in_executor(self.manager.executor, lambda: fn(*args, **kwargs))
        return await loop.run_in_executor(self.manager.executor, fn, *args)

    async def _handle_item(self, item: DuplexCommand | StageOutput | StageProgress | _RefusedInput | _Internal) -> None:
        session = self.session
        if isinstance(item, StageOutput):
            if item.capture_only:
                await self.model.on_stage_output_item(item)
                return
            if item.stage_id == 0 and (item.context.final_stage_id == 0 or item.decision is not None):
                # The clear ahead of a direct/final result still sees pending input.
                self._note_resident_stage0_end(item.request_id, item.context, forwarded=False)
            if self.model.is_input_transcription(item.request_id) and not await self._wait_for_append_tail():
                await self.model.finish_input_transcription(item, abandon=True)
                return
            remaining_input = await self.model.on_stage_output_item(item)
            self.tool_input.output(item)
            if remaining_input is not None:
                await self._start_append(
                    remaining_input.payload,
                    final=True,
                    precreate_response=True,
                    input_audio_parts=remaining_input.audio_parts,
                )
            return
        if isinstance(item, StageProgress):
            await self._on_stage_progress(item)
            return
        if isinstance(item, _Internal):
            await self._on_internal(item)
            return
        if isinstance(item, _RefusedInput):
            if not self.run.closing and session.state != DuplexSessionState.CLOSED:
                # Otherwise its acknowledgement went out with the teardown.
                self._acknowledge_refused_input(item.ack)
            return
        ack = (
            self._admitted_acks.popleft()
            if self._input_clock is not None and item.wire_type in ACKNOWLEDGED_INPUTS
            else None
        )
        if self.closing:
            # A clocked input's acknowledgement went out with the teardown.
            self._release_admission(item)
            return
        if ack is None:
            await self._on_command(item)
            return
        await self._on_clocked_command(item, ack)

    def _release_admission(self, command: DuplexCommand) -> None:
        """A command dropped unhandled (the session is closing) gives back what admission reserved for it."""
        if isinstance(command, BufferedAudioItem):
            self.session.release_input_bytes(command.pending_bytes, queued=True)
            self.session.release_pending_turn()
        elif isinstance(command, Commit) or (isinstance(command, CreateResponse) and self.tool_input.enabled):
            self.session.release_pending_turn()
        elif isinstance(command, AppendAudio):
            self.session.release_input_bytes(
                len(command.audio) + sum(len(frame) for frame in command.video_frames), queued=True
            )
        elif isinstance(command, AppendText):
            self.session.release_input_bytes(len(command.text.encode("utf-8")), queued=True)
        elif isinstance(command, GetSessionStats):
            # Still answered, so the client need not time out: final turns
            # keep their numbers and the rest read as cancelled.
            self._on_get_session_stats(command)

    async def _on_internal(self, item: _Internal) -> None:
        if item.kind == "native_tool_input_tick":
            await self.tool_input.tick(
                cast(int, item.payload["generation"]),
                failed=cast(AppendAttempt | None, item.payload.get("failed")),
            )
            return
        if item.kind == "interruption_submit_failed":
            # A rejected predecessor can prevent the control from reaching
            # Stage 0. Its LISTEN will never arrive; retire the stream before
            # another reply can escape suppression. A later epoch owns itself.
            if (
                not self.run.closing
                and self.session.state == DuplexSessionState.OPEN
                and self.session.epoch == item.payload["epoch"]
                and self.run.interruption_pending
            ):
                await self._on_cancel({"type": "input.cancel"}, reason="interruption_control_failed")
            return
        if item.kind == "input_clock_settle":
            task = item.payload.get("task")
            if isinstance(task, asyncio.Task):
                self._on_input_clock_settle(task)
            return
        if item.kind == "input_clock_expire":
            self._on_input_clock_expire()
            return
        if self.memory.handle_event(item.kind, item.payload):
            return
        if item.kind == "input_processed":
            if (
                item.payload.get("epoch") == self.session.epoch
                and not self.run.closing
                and self.session.state == DuplexSessionState.OPEN
            ):
                output = item.payload.get("final_stage0_output")
                model_listen = (
                    self.plugin.data_plane.final_stage0_is_listen(output)
                    if output is not None
                    else item.payload["model_listen"]
                )
                processed = {
                    "type": "input.processed",
                    "session_id": self.session.session_id,
                    "epoch": self.session.epoch,
                    "item_id": item.payload["item_id"],
                    "model_listen": model_listen,
                }
                if not model_listen:
                    producer_turn = item.payload.get("model_turn_id")
                    turn = producer_turn
                    if output is not None:
                        # The final Thinker projects this snapshot next, on the same mailbox.
                        turn = self.session.active_response_turn_id
                        if turn is None:
                            turn = self.session.turn_id
                    if turn is not None:
                        processed["model_turn_id"] = turn
                        if (
                            not self.run.interruption_pending
                            and self.session.active_response_id is not None
                            and self.session.active_response_turn_id == turn
                            and producer_turn in (None, turn)
                        ):
                            processed["response_id"] = self.session.active_response_id
                self.emit(processed)
            return
        if item.kind == "stage_metrics":
            stage_metrics = item.payload.get("stage_metrics")
            if isinstance(stage_metrics, Mapping):
                self.session.stash_stage_metrics(stage_metrics)
            return
        if item.kind == "stage0_unit_forwarded":
            epoch = item.payload.get("epoch")
            model_turn_id = item.payload.get("model_turn_id")
            ledger_generation = item.payload.get("ledger_generation")
            if isinstance(epoch, int) and epoch == self.session.epoch:
                self.model.record_unit_stage0_forwarded(
                    epoch=epoch,
                    model_turn_id=model_turn_id if isinstance(model_turn_id, int) else None,
                    ledger_generation=ledger_generation if isinstance(ledger_generation, int) else None,
                )
                self._maybe_rearm_playback_deferred_silence()
            return
        if item.kind == "promote_deferred_overlap":
            if self.run.closing or self.session.state != DuplexSessionState.OPEN:
                return
            payload = item.payload.get("payload")
            if not isinstance(payload, dict):
                return
            # Commands ahead of this queued promotion may replace or clear its
            # committed input. Only the payload still owned by the session can
            # start a turn; replaying an old one could abort the newer request.
            if self.model_state.committed_audio_payload is not payload:
                return
            clock = self._input_clock
            if clock is not None and not clock.turn_submittable(self.model_state.committed_audio_operation_id):
                # Input-clocked sessions: a cancel between the response's end
                # and this promotion (an ``output_audio_buffer.clear`` that kept
                # the audio) released the turn's slot and acknowledged its
                # commit as ``cancelled``. Submitting it now would stream a
                # response no acknowledgement covers; the kept audio waits for
                # the client's next commit or ``response.create`` instead.
                return
            if not await self._submit_held_commit_prefixes():
                return
            await self._start_append(
                payload,
                final=True,
                precreate_response=bool(item.payload.get("precreate_response", False)),
                operation_id=self.model_state.committed_audio_operation_id,
                retained_committed_payload=payload,
            )
            return
        if item.kind == "tool_call_expiry":
            self._on_tool_call_expiry(item.payload)
            return
        if item.kind == "tool_call_settlement":
            await self._on_tool_call_settlement(item.payload)
            if self.tool_input.started:
                self.tool_input.wake()
            return
        logger.warning("Unknown duplex runner internal item: %s", item.kind)

    def _settle_stored_answer(self, response_id: str | None) -> None:
        """Settle only a nonempty stored answer; close on unsafe tool state."""
        if response_id is None:
            return
        message = self.session.history_item_ids.get(f"item_{response_id}")
        content = message.get("content") if message is not None else None
        if not isinstance(content, str) or not content:
            return
        try:
            settle_response_runtime(self.plugin, self.session, committed=True, response_id=response_id)
        except Exception:
            logger.exception("Failed to settle runtime for a stored assistant answer")
            self._emit_error("tool_call_settlement_failed", "the session could not settle a stored assistant answer")
            self._begin_close("tool_call_settlement_failed")
            self.manager.close_from_runner(self, "tool_call_settlement_failed")

    def _settle_playback_committed_answer(self, events) -> None:
        """Drop a tool pair only when this ACK stored that response's answer."""
        for event in events:
            if not isinstance(event, PlaybackAcknowledged):
                continue
            details = event.details
            if not isinstance(details, Mapping) or not details.get("history_committed"):
                continue
            item_id = details.get("item_id")
            response_id = (
                item_id.removeprefix("item_") if isinstance(item_id, str) and item_id.startswith("item_") else None
            )
            self._settle_stored_answer(response_id)

    async def _run_internal_payload(self, payload: dict[str, object]) -> None:
        """Run one internal event dictionary through the matching handler."""
        event_type = payload.get("type")
        if event_type == "input_audio_buffer.append":
            await self._on_append_audio(payload)
        elif event_type in {"input_audio_buffer.commit", "input.commit", "response.create"}:
            await self._on_commit(payload)
        elif event_type == "playback.ack":
            events = playback_ledger.apply_playback_ack(
                self.session,
                payload,
                require_audio_complete=self.ctx.history_calibration is not None,
            )
            self._emit_events(events)
            self._settle_playback_committed_answer(events)
            self.model.prune_submitted_unit_ledger()
            self._maybe_rearm_playback_deferred_silence()
        elif event_type in _CANCEL_EVENTS:
            await self._on_cancel(payload)
        elif event_type == "turn.signal":
            await self.control.on_turn_signal(payload)
            self._maybe_rearm_playback_deferred_silence()
        else:
            self._emit_error("unknown_event", f"Unknown duplex event: {event_type}")

    # ------------------------------------------------------------------ #
    # Commands                                                           #
    # ------------------------------------------------------------------ #

    def _enqueue_tool_input_tick(self, generation: int, *, failed: AppendAttempt | None = None) -> None:
        self._mailbox.put_nowait(_Internal("native_tool_input_tick", {"generation": generation, "failed": failed}))

    async def _on_command(self, command: DuplexCommand, *, tool_input_replay: bool = False) -> None:
        if not tool_input_replay:
            if isinstance(command, BufferedAudioItem):
                resolved_item = self.tool_input.resolve_item(command)
                if resolved_item is None:
                    return
                command = resolved_item
            if self.tool_input.enqueue(command):
                return
        session = self.session
        projector = self._require_projector()
        playback_signal = isinstance(command, SignalTurn) and command.event == "playback_ack"
        if isinstance(command, SignalTurn) and command.event in {"conversation.item.truncate", "playback_ack"}:
            signal_payload = (
                {**(command.signal_payload or {}), "type": "playback.ack"} if playback_signal else command.payload()
            )
            try:
                command = command_from_realtime({**signal_payload, "event_id": command.event_id})
            except DuplexCommandError as exc:
                self._emit_error(exc.code, str(exc), event_id=exc.event_id)
                return
        if isinstance(command, BufferedAudioItem):
            await self.tool_input.replay_item_part(command)
        elif isinstance(command, AppendAudio):
            # The manager charged the wire size (audio + video) at admission.
            # Keep it charged across decoding/VAD and release it once: at the
            # PCM handoff, or on an earlier return, error or cancellation.
            admission = len(command.audio) + sum(len(frame) for frame in command.video_frames)
            with ExitStack() as reservation:
                reservation.callback(session.release_input_bytes, admission, queued=True)
                await self._on_append_audio(command.payload(encode_audio=False), release_queued_input=reservation.close)
        elif isinstance(command, AppendText):
            # Keep the admitted UTF-8 bytes charged while this append waits
            # behind earlier media; cancellation and failures release them too.
            with ExitStack() as reservation:
                reservation.callback(session.release_input_bytes, len(command.text.encode("utf-8")), queued=True)
                if not self._session_auto_responds():
                    self._emit_error("bad_event", "Text append requires auto_response=true", event_id=command.event_id)
                    return
                self._reset_failed_append_tail()
                if not await self._submit_buffered_media():
                    return
                session.mark_user_input_activity()
                payload: dict[str, object] = {
                    "type": "text",
                    "text": command.text,
                    "force_listen": command.force_listen is True,
                }
                if (
                    command.force_listen is not True
                    and session.active_response_id is None
                    and (
                        self.run.interruption_pending
                        or self.run.interrupted_through_turn == (session.epoch, session.turn_id - 1)
                    )
                ):
                    payload["opens_after_interruption"] = True
                task = await self._start_append(
                    payload,
                    final=False,
                    precreate_response=command.force_listen is not True,
                )
                release = reservation.pop_all().close
                task.add_done_callback(lambda _done: release())
        elif isinstance(command, Commit):
            session.release_pending_turn()
            if (
                command.is_speech is False
                and not self.model_state.audio_buffer.can_commit_observation()
                and not (projector.input_audio_buffer_has_independent_video and self.control.vad_turn_in_progress())
            ):
                self._emit_error(
                    "input_audio_buffer_empty", "No pending observation to commit.", event_id=command.event_id
                )
                return
            resolved = resolve_commit(projector, command)
            self._emit_events(resolved.events)
            if resolved.reset_vad:
                self.control.reset_vad()
            if resolved.payload is not None:
                await self._on_commit(resolved.payload)
        elif isinstance(command, CreateResponse):
            if tool_input_replay:
                session.release_pending_turn()
            await self._on_commit(command.payload())
        elif isinstance(command, ClearInput):
            self._on_clear_input()
        elif isinstance(command, CancelResponse):
            control = resolve_cancel_response(projector, command)
            self._emit_events(control.events)
            for payload in control.payloads:
                await self._on_cancel(payload)
        elif isinstance(command, ClearOutputAudio):
            control = resolve_clear_output_audio(projector, command)
            self._emit_events(control.events)
            for payload in control.payloads:
                await self._on_cancel(payload)
        elif isinstance(command, CancelInput | BargeIn):
            await self._on_cancel(command.payload())
        elif isinstance(command, CancelFunctionCall):
            self.control.on_function_call_cancel(command)
        elif isinstance(command, SignalTurn):
            if command.event == "conversation.item.retrieve":
                self._emit_events(
                    retrieve_item_events(
                        projector,
                        {
                            **dict(command.signal_payload),
                            **({"event_id": command.event_id} if command.event_id else {}),
                        },
                    )
                )
                return
            payload = command.payload()
            if command.event in _CANCEL_EVENTS:
                inner = payload.get("payload")
                normalized: dict[str, object] = dict(inner) if isinstance(inner, Mapping) else {}
                normalized.update(payload)
                normalized["type"] = command.event
                await self._on_cancel(normalized)
            else:
                await self.control.on_turn_signal(payload)
                self._maybe_rearm_playback_deferred_silence()
        elif isinstance(command, UpdateSession):
            await self.control.on_session_update(dict(command.patch), realtime_event_id=command.event_id)
            self._maybe_rearm_playback_deferred_silence()
        elif isinstance(command, AckPlayback):
            events = playback_ledger.apply_playback_ack(
                self.session,
                command.payload(),
                require_audio_complete=self.ctx.history_calibration is not None,
            )
            self._emit_events(events)
            if playback_signal and any(isinstance(event, PlaybackAcknowledged) for event in events):
                self._emit_events([TurnEvent(event="playback_ack", turn_state=session.turn_state.value)])
            self._settle_playback_committed_answer(events)
            self.model.prune_submitted_unit_ledger()
            self._maybe_rearm_playback_deferred_silence()
            # A camera commit can arrive after response.done while its audio
            # is still playing. In that case the final ACK, not another model
            # terminal event, releases the next observation.
            if (
                any(isinstance(event, PlaybackAcknowledged) for event in events)
                and self.session.capabilities.allows_video_without_audio()
                and not self.session.capabilities.supports_concurrent_turn_requests
                and not helpers.response_in_progress(self.session, self.tasks)
                and self.model_state.deferred_response_create
                and (pending_observation := self.model_state.committed_audio_payload) is not None
            ):
                precreate_response = self.model_state.deferred_precreate_response
                self.model_state.deferred_response_create = False
                self.model_state.deferred_precreate_response = False
                self._promote_deferred_overlap_later(pending_observation, precreate_response)
        elif isinstance(command, Heartbeat):
            self._on_heartbeat(command)
        elif isinstance(command, GetSessionStats):
            self._on_get_session_stats(command)
        elif isinstance(command, CreateItem):
            previous_user_items = session.unanswered_user_items()
            control = resolve_create_item(projector, command)
            self._emit_events(control.events)
            for payload in control.payloads:
                await self._run_internal_payload(payload)
            if session.unanswered_user_items() > previous_user_items:
                self.memory.note_user_item(command.payload(), str(command.item["id"]))
        elif isinstance(command, DeleteItem):
            deleted_user_source = bool(session.user_source_ids_for_items((command.item_id,)))
            if not self.tool_input.allow_delete_item(command.item_id):
                self._emit_error(
                    "item_in_progress", "Cannot delete a partially replayed audio item", event_id=command.event_id
                )
                return
            control = resolve_delete_item(projector, command)
            self._emit_events(control.events)
            for payload in control.payloads:
                await self.control.on_turn_signal(payload)
            if control.payloads:
                self.memory.forget_user_item(command.item_id)
                if deleted_user_source and not session.user_source_ids_for_items((command.item_id,)):
                    session.release_input_bytes(
                        self.plugin.on_history_item_deleted(state=self.model_state, item_id=command.item_id)
                    )
        elif isinstance(command, TruncateItem):
            if not self.control.check_audio_truncate_support(event_id=command.event_id):
                return
            control = resolve_truncate_item(
                projector, command, has_audio=self.session.history_item_has_audio(command.item_id)
            )
            self._emit_events(control.events)
            for payload in control.payloads:
                await self._run_internal_payload(payload)
        elif isinstance(command, CloseSession):
            await self._on_close_command(command.reason)
        else:
            self._emit_error("unknown_event", f"Unknown duplex command: {type(command).__name__}")
        if self.ctx.history_calibration is not None:
            if isinstance(command, AckPlayback):
                self.ctx.history_calibration.release_confirmed()
                # A final ACK may arrive after cancel/clear. Start while the
                # user speaks, without running ASR on periodic playback ACKs.
                if not helpers.assistant_playback_active(self.session):
                    self.ctx.history_calibration.request_ready()
            elif isinstance(command, DeleteItem):
                self.ctx.history_calibration.discard(command.item_id.removeprefix("item_"))
            elif isinstance(command, TruncateItem | CancelResponse | ClearOutputAudio | CancelInput | BargeIn):
                self.ctx.history_calibration.request_ready()

    async def _on_close_command(self, reason: str) -> None:
        """End the session like the control RPC does, refusing what follows the command first.

        With capture on, the manager drains the ledger before sealing, which the
        worker cannot await.
        """
        if self.session.actions is not None and self.session.config.action_capture:
            self.run.draining = True
            self.manager.close_from_runner(self, reason)
            return
        self._begin_close(reason)
        await self.close(reason, emit_closed=False)
        self.manager.close_from_runner(self, reason)

    def _on_get_session_stats(self, command: GetSessionStats) -> None:
        """Answer ``session.stats.get`` with a snapshot of the perf ledger (RFC #8325).

        It rides the same mailbox as appends, so the snapshot reflects every
        command the client sent before it.
        """
        perf = self.session.perf
        if perf is None:
            self._emit_error(
                "session_stats_disabled",
                "This deployment does not collect session stats (duplex_session.collect_stats)",
                event_id=command.event_id,
            )
            return
        self._emit_events([SessionStats(request_event_id=command.event_id, stats=perf.snapshot())])

    def _on_heartbeat(self, command: Heartbeat) -> None:
        try:
            self.session.touch_lease(DuplexLeaseActivity.HEARTBEAT)
        except Exception as exc:
            self._emit_error("runtime_touch_failed", str(exc), event_id=command.event_id)
            return
        self._emit_events([SessionHeartbeatAck()])

    def _discard_buffered_input(self) -> None:
        model_state = self.model_state
        model_state.audio_buffer.clear()
        self.session.release_buffered_input_bytes()
        model_state.input_since_commit = False
        model_state.speech_since_commit = False
        self._last_speech_input_event_id = None
        model_state.clear_committed_audio()

    def _on_clear_input(self) -> None:
        self.tool_input.discard()
        session = self.session
        self._discard_buffered_input()
        if self.tool_input.started:
            self.tool_input.wake()
        self.memory.forget_committed_input()
        session.turn_state = DuplexTurnState.IDLE
        # A clear starts a new turn: drop the detector's speech (and semantic
        # pause) state too, or a later stop would commit the cleared turn.
        self.control.reset_vad()
        projector = self.out.projector
        if projector is not None:
            clear_input_buffer(projector)
        self._emit_events([InputCleared()])
        self._release_dropped_deferred_turn("input_cleared")
        self._maybe_rearm_playback_deferred_silence()

    def _take_speech_input_event_id(self, event: dict[str, object]) -> str | None:
        if event.get("is_speech") is False and self.model_state.audio_buffer.has_pending():
            return None
        event_id = self._last_speech_input_event_id
        self._last_speech_input_event_id = None
        return event_id

    def _emit_silence_or_noise_listen(self, event: dict[str, object] | None = None) -> None:
        payload: dict[str, object] = {
            "type": "response.listen",
            "session_id": self.session.session_id,
            "epoch": self.session.epoch,
            "reason": "silence_or_noise",
        }
        related = event.get("realtime_event_id") if event is not None else None
        if isinstance(related, str) and related:
            payload["input_event_id"] = related
        self.emit(payload)

    # ------------------------------------------------------------------ #
    # Emission (delegated to SessionEmitter)                             #
    # ------------------------------------------------------------------ #

    def emit(self, payload: dict[str, object]) -> None:
        """Apply an internal event to the session, project it, and send it."""
        self.out.emit(payload)

    def _emit_events(self, events: list[DuplexEvent]) -> None:
        self.out.emit_events(events)

    def _emit_error(
        self,
        code: str,
        message: str,
        *,
        event_id: object | None = None,
        retryable: bool | None = None,
    ) -> None:
        self.out.emit_error(code, message, event_id=event_id, retryable=retryable)

    def _discard_aborted_commit_item(self, realtime_item_id: object) -> None:
        """Drop the id ``resolve_commit`` pushed for this command, and no other.

        ``commit_aborted`` is also emitted for a held prefix that never went
        through ``resolve_commit``. Those paths must not pop the FIFO head.
        """
        if not isinstance(realtime_item_id, str) or not realtime_item_id:
            return
        projector = self.out.projector
        if projector is None:
            return
        discard_pending_commit_item(projector, realtime_item_id)

    def _refuse_append(
        self, code: str, message: str, event: Mapping[str, object], *, reset_detector: bool = False
    ) -> None:
        """Reject an append, or the rest of one, before that audio reaches the model.

        The error carries the client's ``event_id``. In an input-clocked
        session the append is acknowledged as ``decision: "rejected"`` with
        ``reason`` = ``code``, like an input the manager refused at admission;
        its ``audio_end_ms`` says where the audio the session kept ends (the
        segments server VAD split off before the refused one stay buffered,
        ``_on_append_audio``).

        ``reset_detector`` is for a refusal after turn detection scored the
        audio (``_append_detected_audio``): the client sends it again from
        ``audio_end_ms``, and the detector must not hear it twice. A refusal
        before detection (modality, decoding, unreadable audio) leaves the
        detector alone: it heard none of the refused audio, and its speech
        state belongs to the appends accepted before it.
        """
        self._emit_error(code, message, event_id=event.get("realtime_event_id"))
        ack = self._current_input_ack
        if self._input_clock is not None and ack is not None:
            # Rejected, and the refused audio no longer counts in ``audio_end_ms``.
            self._input_clock.refuse_input(ack, code)
            if reset_detector:
                self.control.reset_vad()

    def _require_projector(self) -> RealtimeProjectionState:
        return self.out.require_projector()

    def _promote_deferred_overlap_later(self, payload: dict[str, object], precreate_response: bool) -> None:
        """Re-enter the mailbox so the promoted turn is handled in command order."""
        self._mailbox.put_nowait(
            _Internal(
                "promote_deferred_overlap",
                {"payload": payload, "precreate_response": precreate_response},
            )
        )

    # ------------------------------------------------------------------ #
    # Epoch advance / tool-call ledger                                   #
    # ------------------------------------------------------------------ #

    def _advance_epoch(self) -> tuple[int, dict[str, int], bool]:
        """Advance the barge-in epoch and let every epoch-scoped owner observe it.

        The only way the session's epoch moves: an epoch bump is the one
        statement that means "the model's committed output for the previous
        generation is void", so the session-owned consequences of it -- pending
        function calls settling as cancelled, queued tool results the model has
        not consumed yet being retired -- hang off this call instead of being
        repeated at each of the seven sites that cancel something.

        The bool is false only when this bump's retirement failed and closed
        the session. Callers still finish request teardown; they must not emit
        a further ``audio.cancelled`` or ``input.cancelled``. A close that had
        already begun skips retirement and stays true: the ledger is already
        closed, and a plugin error must not emit ``tool_result_retirement_failed``
        ahead of the terminal event.
        """
        session = self.session
        closing_before = self.run.closing
        old_epoch = session.epoch
        new_epoch, old_playback = helpers.advance_barge_in_epoch(session)
        retired = True
        if new_epoch != old_epoch:
            self.run.pending_interruptions = 0
            self.run.interrupted_through_turn = None
            self._resident_stage0_segments = 0
            self._resident_tts_drained_at_turn = 0
            self.tool_calls.invalidate_epoch(new_epoch)
            if not closing_before:
                retired = self._retire_pending_function_output()
        return new_epoch, old_playback, retired

    def _retire_pending_function_output(self) -> bool:
        """Drop tool results the model accepted but never consumed.

        An accepted result is written into the session's runtime config, and
        some runtimes only apply it on their next frame. Cancelling the epoch
        under it must not let that queued frame speak in the new generation, so
        the plugin is asked to retire what is still queued. A plugin that
        splices the pair into a later prompt leaves this hook as a no-op;
        ``runtime_config_after_response`` decides whether that pair is still
        answerable. False means the session is closing because the plugin could
        not prove the queue is clean.
        """
        session = self.session
        try:
            candidate = self.plugin.retire_pending_function_output(session.config, dict(session.runtime_config))
        except Exception as exc:
            # Failing open would carry the cancelled epoch's queued batches into
            # the new one, which is precisely what the epoch change voided, and
            # without the plugin there is no way to prove the runtime is clean.
            # So the session ends instead: a closed session cannot speak a
            # result it cancelled.
            logger.exception("Failed to retire pending function output: %s", exc)
            self._emit_error(
                "tool_result_retirement_failed",
                "the session could not retire a queued tool result for the new epoch",
            )
            self._begin_close("tool_result_retirement_failed")
            self.manager.close_from_runner(self, "tool_result_retirement_failed")
            return False
        if candidate is not None:
            session.replace_runtime_config(candidate)
        return True

    def _enqueue_tool_call_settlement(self, settlement: ToolCallSettlement) -> None:
        """Keep every settlement path on one ordered model-effect boundary."""
        self._mailbox.put_nowait(_Internal("tool_call_settlement", {"settlement": settlement}))

    def finalize_tool_call(self, call_id: str) -> bool:
        """Complete terminal bookkeeping before result install/ack/continuation."""
        if self.run.closing or self.session.state != DuplexSessionState.OPEN:
            return False
        call = self.tool_calls.record(call_id)
        if call is None or not call.is_terminal or call.settled_epoch is None:
            return False
        return self._finalize_tool_call(ToolCallSettlement(call.origin, call.state, call.settled_epoch, call.reason))

    def _finalize_tool_call(self, settlement: ToolCallSettlement) -> bool:
        call_id = settlement.origin.call_id
        if call_id in self._finalized_tool_calls:
            return True
        self._finalized_tool_calls.add(call_id)
        try:
            self.plugin.on_tool_call_settled(settlement)
        except Exception as exc:
            logger.exception("Failed to finalize tool-call bookkeeping: %s", exc)
            self._emit_error("tool_call_settlement_failed", "the session could not finalize a tool-call decision")
            self._begin_close("tool_call_settlement_failed")
            self.manager.close_from_runner(self, "tool_call_settlement_failed")
            return False
        return True

    async def _on_tool_call_settlement(self, payload: dict[str, object]) -> None:
        settlement = payload.get("settlement")
        if not isinstance(settlement, ToolCallSettlement):
            return
        session = self.session
        if self.run.closing or session.state != DuplexSessionState.OPEN:
            return
        call = self.tool_calls.record(settlement.origin.call_id)
        if call is None or call.origin != settlement.origin or call.state != settlement.state:
            return
        call_id = settlement.origin.call_id
        # Every TIMED_OUT settlement emits one notice, including a result that
        # crosses the deadline before the timer mailbox item runs. ``expire``
        # no longer emits, so the opposite order cannot send the notice twice.
        if settlement.state is ToolCallState.TIMED_OUT and call_id not in self._applied_tool_call_settlements:
            self._emit_error(
                "tool_result_timeout",
                f"no function_call_output for {call_id} arrived before tool_result_timeout_s; "
                "the call expired in the session ledger and a late result is refused",
            )
        reason = settlement.reason
        if reason is not None and call_id not in self._applied_tool_call_settlements:
            self.emit(
                {
                    "type": "function_call.settled",
                    "session_id": session.session_id,
                    "epoch": settlement.settled_epoch,
                    "call_id": call_id,
                    "state": settlement.state.value,
                    "reason": reason.value,
                }
            )
        if not self._finalize_tool_call(settlement):
            return
        # Acceptance installs only its prepared candidate, so it cannot
        # reconfigure through the deferred recovery hook after an acknowledgement.
        if reason is None:
            return
        if call_id in self._applied_tool_call_settlements:
            return
        self._applied_tool_call_settlements.add(call_id)
        try:
            if settlement.settled_epoch != session.epoch:
                # Finalize old metadata, but never change the new epoch's input.
                return
            candidate = self.plugin.runtime_config_for_abandoned_tool_call(
                session.config,
                deepcopy(dict(session.runtime_config)),
                ToolCallAbandonment(settlement.origin, reason, overlapped=settlement.overlapped),
                history_len=len(session.history),
            )
            if candidate is not None:
                session.replace_runtime_config(deepcopy(candidate))
        except Exception as exc:
            logger.exception("Failed to apply tool-call settlement: %s", exc)
            self._emit_error(
                "tool_call_settlement_failed",
                "the session could not apply a tool-call terminal decision",
            )
            await self._close_from_runtime("tool_call_settlement_failed")

    def _enqueue_tool_call_expiry(self, call_id: str) -> None:
        """Timer callback: hand the identity back to the mailbox, decide nothing.

        The deadline decision belongs to the mailbox worker (``_on_internal``),
        so that it is serialized with every other command instead of running in
        an ``asyncio`` timer callback that could interleave with one.
        """
        self._mailbox.put_nowait(_Internal("tool_call_expiry", {"call_id": call_id}))

    def _on_tool_call_expiry(self, payload: dict[str, object]) -> None:
        call_id = payload.get("call_id")
        if not isinstance(call_id, str) or not call_id:
            return
        if self.run.closing or self.session.state != DuplexSessionState.OPEN:
            return
        # Idempotent: a timer that fires after the call settled does nothing.
        # The notice itself is emitted once from ``_on_tool_call_settlement``.
        self.tool_calls.expire(call_id)

    # ------------------------------------------------------------------ #
    # Session lifecycle helpers                                          #
    # ------------------------------------------------------------------ #

    def _begin_close(self, reason: str) -> None:
        self.tool_input.clear()
        first_close = not self.run.closing
        if self.ctx.history_calibration is not None:
            self.ctx.history_calibration.close()
        self.run.closing = True
        self.run.close_reason = self.run.close_reason or reason
        self.session.mark_closing()
        self.memory.close()
        # Every terminal path funnels through here: the control-RPC close, the
        # lease expiry, a runtime close raised by the model channel, and the
        # output-backpressure close. Releasing the call ledger here (rather than
        # at each of those) is what guarantees no deadline timer outlives the
        # session it would settle a call for.
        if first_close:
            try:
                self.plugin.on_tool_calls_closed(self.tool_calls.origins())
            except Exception:
                # Closing remains irreversible even if disposal itself fails.
                logger.exception("Failed to dispose tool-call metadata during close")
        self.tool_calls.close()
        self._finalized_tool_calls.clear()
        self._applied_tool_call_settlements.clear()

    def _post_memory_event(self, kind: str, payload: dict[str, object]) -> None:
        self._mailbox.put_nowait(_Internal(kind, payload))

    def _wake_memory(self, _completed: object = None) -> None:
        """Wake memory policy on the mailbox after accepted input or owned work finishes."""
        if self.plugin.supports_auxiliary_requests and not self.closing and not self._worker_stopped:
            self._post_memory_event("auxiliary_ready", {})

    def _session_auto_responds(self) -> bool:
        return self.out.auto_responds()

    def _cleanup_duplex_session_state(self) -> None:
        session = self.session
        self.plugin.data_plane.close_session(session.session_id, active_request_id=session.active_request_id)
        self.model.cancel_data_plane_stream()

    # ------------------------------------------------------------------ #
    # Append path (was the audio-append branch + start_native_append)    #
    # ------------------------------------------------------------------ #

    async def _barge_in_for_overlap(self, event: dict[str, object], decision: dict[str, object]) -> bool:
        """Interrupt the model so the user's overlapping speech becomes the turn.

        Cancels the active response and the data-plane stream, advances the
        barge-in epoch so stale output is dropped, and reports what was cut.
        Returns whether the append should continue: losing the fence race
        means this append belongs to a superseded epoch and is abandoned.
        """
        session = self.session
        model_state = self.model_state
        event["force_barge_in"] = True
        cancelled_fence = session.fence
        playback_was_active = helpers.assistant_playback_active(self.session)
        model_state.audio_buffer.clear_force_listen()
        session.reset_overlap_speech()
        cancel_reason = str(decision.get("cancel_reason") or "barge_in")
        if await self._interrupt_resident_response(reason=cancel_reason):
            return not self.run.closing
        model_state.input_since_commit = False
        model_state.speech_since_commit = False
        had_append = await self.tasks.cancel_append_tasks()
        had_stream = self.run.stream_request_id is not None
        cancelled = await self._cancel_active_response(
            self.tasks.active_response_task,
            reason=cancel_reason,
        )
        if self.run.closing:
            return False
        had_stream = self.model.cancel_data_plane_stream() or had_stream
        # Input-clocked sessions: an append called off mid-submission may already
        # have reached Stage 0; a new epoch drops its output, as in ``_on_cancel``.
        # (With client playback still active, the playback branch below does it.)
        clocked_append = had_append and self._input_clock is not None and not playback_was_active
        if not cancelled and not playback_was_active and (had_stream or clocked_append):
            old_epoch = session.epoch
            old_response_id = session.active_response_id
            committed_ms = session.playback.committed_ms
            helpers.commit_played_response_history(session, old_response_id, committed_ms)
            new_epoch, old_playback, retired = self._advance_epoch()
            if not retired:
                return False
            self.emit(
                {
                    "type": "audio.cancelled",
                    "session_id": session.session_id,
                    "response_id": old_response_id,
                    "reason": cancel_reason,
                    "cancelled_epoch": old_epoch,
                    "epoch": new_epoch,
                    "committed_ms": committed_ms,
                    "playback": old_playback,
                }
            )
            cancelled = True
        if not cancelled and playback_was_active:
            old_epoch = session.epoch
            playback_response_id = session.last_response_id
            committed_ms = session.playback.committed_ms
            helpers.commit_played_response_history(session, playback_response_id, committed_ms)
            if committed_ms <= 0 and isinstance(playback_response_id, str):
                settle_response_runtime(self.plugin, session, committed=False, response_id=playback_response_id)
            new_epoch, old_playback, retired = self._advance_epoch()
            if not retired:
                return False
            self.emit(
                {
                    "type": "audio.cancelled",
                    "session_id": session.session_id,
                    "response_id": session.last_response_id,
                    "reason": cancel_reason,
                    "cancelled_epoch": old_epoch,
                    "epoch": new_epoch,
                    "committed_ms": committed_ms,
                    "playback": old_playback,
                }
            )
            cancelled = True
        self._settle_cancelled_units(cancel_reason)
        if session.epoch > cancelled_fence.epoch:
            if not await self.model.signal_cancel_fence(cancelled_fence):
                return False
        self.tasks.active_response_task = None
        return True

    def _drop_frame_on_fast_path(self) -> bool:
        """Consume one client append without submitting it while the model is on the fast path.

        A fast-path append already supplies the model's next 80 ms frame, so a
        real frame would queue a second unit for the same step. It is never
        buffered, appended or replayed. Input-clocked sessions never enter
        this path: their real input must drive every model step.
        """
        if (
            not self.run.fast_path_active
            or not self._silence_continuation_enabled()
            or self.run.fast_path_config_generation != self.session.config_generation
            or self.session.active_request_id is None
        ):
            self.run.fast_path_active = False
            return False
        self.run.fast_path_dropped_frames += 1
        logger.debug(
            "Duplex session %s: dropped client frame #%d while the model decodes a tool call",
            self.session.session_id,
            self.run.fast_path_dropped_frames,
        )
        return True

    async def _on_append_audio(
        self,
        event: dict[str, object],
        *,
        release_queued_input: Callable[[], None] | None = None,
    ) -> None:
        """Prepare audio, then replace its admission charge with a PCM reservation."""
        if self._drop_frame_on_fast_path():
            return
        session = self.session
        session.mark_user_input_activity()
        audio = event.get("audio") or event.get("data")
        video_frames_raw = event.get("video_frames")
        video_frames = (
            [frame for frame in video_frames_raw if isinstance(frame, str) and frame]
            if isinstance(video_frames_raw, list)
            else []
        )
        # A client append arrives as the decoded bytes (``payload(encode_audio=False)``);
        # internal payloads carry base64.
        has_audio = isinstance(audio, str | bytes) and bool(audio)
        has_video = bool(video_frames)
        modality_error = session.capabilities.validate_append_modalities(has_audio=has_audio, has_video=has_video)
        if modality_error is not None:
            self._refuse_append("invalid_input_modality", modality_error, event)
            return
        video_only = has_video and not has_audio
        if not session.capabilities.supports_barge_in and overlap_policy.event_requests_barge_in(event):
            self._emit_events([helpers.barge_in_unsupported_error()])
            event = dict(event)
            event.pop("force_barge_in", None)
            for key in ("overlap_action", "overlap"):
                value = event.get(key)
                if isinstance(value, str) and value.strip().lower() in {"barge_in", "interrupt", "cancel"}:
                    event.pop(key, None)
        fmt_raw = event.get("format")
        fmt = fmt_raw if isinstance(fmt_raw, str) else "pcm16"
        sr_raw = event.get("sample_rate_hz") or event.get("sample_rate")
        sample_rate_hz = sr_raw if isinstance(sr_raw, int | float) else 16000
        client_force_listen = bool(event.get("force_listen", False))
        clock = self._input_clock
        ack = self._current_input_ack
        detected: list[tuple[dict[str, object], TurnDetectionResult | None]]
        if video_only:
            # No PCM to decode; frames alone are the turn content.
            fmt = "pcm_f32le"
            event = dict(event)
            event.pop("audio", None)
            event.pop("data", None)
            event["format"] = fmt
            event["sample_rate_hz"] = sample_rate_hz
            event["independent_video"] = event.get("is_speech") is False
            event["is_speech"] = False
            event["video_frames"] = video_frames
            detected = [(event, None)]
        else:
            # The front end already decodes appends to pcm_f32le, where conversion is a
            # no-op; only pcm16 / G.711 still left as such goes to the pool to convert.
            if fmt.lower() in CONVERTIBLE_INPUT_FORMATS:
                if isinstance(audio, bytes):
                    audio = base64.b64encode(audio).decode("ascii")
                try:
                    converted: tuple[object, object, int | float | None] = await self.offload(
                        convert_input_audio_with_rate,
                        audio,
                        fmt,
                        sample_rate_hz=sample_rate_hz,
                    )
                except ValueError as exc:
                    self._refuse_append("bad_event", str(exc), event)
                    return
                audio, converted_fmt, converted_rate = converted
                fmt = cast("str", converted_fmt)  # a str format comes back as a str
                if converted_rate is not None:
                    sample_rate_hz = converted_rate
                if isinstance(fmt, str) and fmt.lower() in {"pcm16", "pcm_s16le", "s16le"}:
                    self._refuse_append(
                        "bad_audio", "input_audio_buffer.append pcm16 audio could not be decoded", event
                    )
                    return
            event["audio"] = audio
            event["format"] = fmt
            event["sample_rate_hz"] = sample_rate_hz
            if self.plugin.input_audio_channels > 1:
                event["channels"] = self.plugin.input_audio_channels
            if clock is not None and ack is not None and isinstance(sample_rate_hz, int | float):
                clock.note_input_audio(
                    ack,
                    samples=helpers.pcm_sample_count(audio, fmt),
                    sample_rate_hz=int(sample_rate_hz) * self.plugin.input_audio_channels,
                )
            try:
                detected = await self.control.run_turn_detection(event)
            except TurnDetectionAudioError as exc:
                # Nothing of the append was buffered: refused like audio that
                # failed to decode (its acknowledgement is ``rejected``).
                self._refuse_append("bad_audio", str(exc), event)
                return
            for segment, _ in detected:
                # Turn detection hands back base64 segments; audio it did not split
                # (no detector) is still the decoded bytes, encoded here for the plugin.
                segment_audio = segment.get("audio")
                if isinstance(segment_audio, bytes):
                    segment["audio"] = base64.b64encode(segment_audio).decode("ascii")
        with ExitStack() as unprocessed:
            releases: list[Callable[[], None] | None] = [None] * len(detected)
            charges = [0] * len(detected)
            if release_queued_input is not None:
                # Swap the wire charge for each segment's decoded size in one step
                # (no await), so segments not yet handed off stay charged while an
                # earlier one runs. Each handoff releases only its own segment.
                for index, (segment, _) in enumerate(detected):
                    frames = segment.get("video_frames")
                    charge = helpers.audio_payload_size_bytes(segment) + (
                        sum(len(frame) for frame in frames) if isinstance(frames, list) else 0
                    )
                    session.reserve_input_bytes(charge, limit=sys.maxsize, queued=True)
                    segment_charge = unprocessed.enter_context(ExitStack())
                    segment_charge.callback(session.release_input_bytes, charge, queued=True)
                    releases[index] = segment_charge.close
                    charges[index] = charge
                release_queued_input()
            for index, ((segment, vad_result), release) in enumerate(zip(detected, releases)):
                if (
                    vad_result is not None
                    and not session.capabilities.supports_core_resumable_request
                    and not client_force_listen
                ):
                    # VAD's force_listen hint controls native model decoding. Committed
                    # turn models already buffer speech; it must not suppress barge-in.
                    segment.pop("force_listen", None)
                await self._append_detected_audio(
                    segment,
                    vad_result,
                    release_queued_input=release,
                    # Later segments stay charged for admission but, as on main,
                    # do not count against this segment's limit: overflow drops the tail.
                    queued_tail_bytes=sum(charges[index + 1 :]),
                )
                if release is not None:
                    # A dropped or skipped segment never reached its handoff.
                    release()
                if clock is None or ack is None:
                    continue
                if ack.refused is not None:
                    # Input-clocked sessions: the input is refused from this segment
                    # on. Its acknowledgement says where the kept audio ends
                    # (``audio_end_ms``) and the client resends from there, which one
                    # position can only say if the segments after it are not tried
                    # (without the clock each segment is tried on its own, as on main).
                    break
                segment_audio = segment.get("audio")
                segment_rate = segment.get("sample_rate_hz")
                if isinstance(segment_audio, str | bytes) and segment_audio and isinstance(segment_rate, int | float):
                    clock.note_input_handled(
                        ack,
                        samples=helpers.pcm_sample_count(segment_audio, segment.get("format")),
                        sample_rate_hz=int(segment_rate) * self.plugin.input_audio_channels,
                    )

    async def _append_detected_audio(
        self,
        event: dict[str, object],
        vad_result: TurnDetectionResult | None,
        *,
        release_queued_input: Callable[[], None] | None = None,
        queued_tail_bytes: int = 0,
    ) -> None:
        """Buffer one segment and apply its commit before accepting the next one."""
        session = self.session
        model_state = self.model_state
        audio = event.get("audio")
        fmt = event.get("format")
        sample_rate_hz = event.get("sample_rate_hz")
        video_frames = event.get("video_frames")
        video_only = bool(video_frames) and not audio
        projector = self._require_projector()
        buffer_flags = (
            projector.input_audio_buffer_has_audio,
            projector.input_audio_buffer_has_independent_video,
        )
        self._emit_events(
            note_input_append(
                projector,
                event,
                vad_result=vad_result,
                capabilities=session.capabilities,
            )
        )
        if self.run.closing or session.state != DuplexSessionState.OPEN:
            return

        force_listen = bool(event.get("force_listen", False))
        payload: dict[str, object] = {
            "type": "audio",
            "force_listen": force_listen,
        }
        if video_only:
            payload["format"] = fmt
            payload["sample_rate_hz"] = sample_rate_hz
            payload["independent_video"] = event.get("independent_video", True)
        else:
            payload["audio"] = audio
            payload["format"] = fmt
            payload["sample_rate_hz"] = sample_rate_hz
            payload["channels"] = self.plugin.input_audio_channels
        if video_frames:
            payload["video_frames"] = video_frames
        if (video_only or vad_result is not None) and self.control.vad_turn_in_progress():
            payload["speech_active"] = True
        payload["is_speech"] = (
            False if video_only else overlap_policy.input_looks_like_speech(self.session, event, payload)
        )
        # Decoupled control-plane sidecar (e.g. Fish ATD): feed live reverse
        # assistant_playing feedback and annotate turn_controller_event before
        # overlap_policy.decide() runs.
        step_cp = getattr(self.plugin, "step_control_plane_audio", None)
        if not video_only and callable(step_cp):
            cp_playing = helpers.response_in_progress(self.session, self.tasks)
            cp_event = await step_cp(
                self.model_state,
                self.stage_port,
                event,
                assistant_playing=cp_playing,
                session=self.session,
            )
            if isinstance(cp_event, Mapping):
                event = {**event, **cp_event}
                if "turn_controller_event" in cp_event:
                    payload["turn_controller_event"] = cp_event["turn_controller_event"]
                cp_payload = cp_event.get("control_plane_payload")
                if isinstance(cp_payload, Mapping):
                    payload.update(cp_payload)
                promoted_events = cp_event.get("promoted_model_events")
                if isinstance(promoted_events, list) and promoted_events:
                    for promoted_ev in promoted_events:
                        if isinstance(promoted_ev, dict):
                            await self.model._send_one_model_output_event(
                                promoted_ev,
                                expected_epoch=self.session.epoch,
                            )
        auto_responds = self._session_auto_responds()
        defer_append = False
        buffer_overlap_audio = True
        self._mark_pending_silence_superseded()
        overlap_active = helpers.response_in_progress(self.session, self.tasks) and (
            not auto_responds
            or (
                session.capabilities.supports_barge_in
                and (
                    session.config.overlap_policy
                    in (
                        DuplexOverlapPolicy.BARGE_IN_ON_SPEECH.value,
                        DuplexOverlapPolicy.TURN_CONTROLLER.value,
                    )
                    or overlap_policy.event_requests_barge_in(event)
                    or bool(event.get("turn_controller_event") or payload.get("turn_controller_event"))
                )
            )
        )
        if overlap_active:
            decision = overlap_policy.decide(self.session, event, payload, auto_responds=auto_responds)
            if decision.get("action") == "drop":
                related = event.get("realtime_event_id")
                if isinstance(related, str) and related:
                    decision["input_event_id"] = related
            self._emit_events([helpers.overlap_decision_event(self.session, decision)])
            action = decision.get("action")
            if action == "drop":
                if any(buffer_flags):
                    _restore_buffer_flags(projector, buffer_flags)
                else:
                    duration_ms = overlap_policy.input_audio_duration_ms(event, payload)
                    self._emit_events(discard_pending_input_audio(projector, duration_ms))
                await self._maybe_commit_vad_turn(vad_result)
                return
            if action == "continue_output":
                duration_ms = overlap_policy.input_audio_duration_ms(event, payload)
                self._emit_events(discard_pending_input_audio(projector, duration_ms))
                await self._maybe_commit_vad_turn(vad_result)
                return
            if action == "listen":
                buffer_overlap_audio = bool(decision.get("buffer_audio", True))
                defer_append = bool(decision.get("defer_runtime_append", True))
                if not buffer_overlap_audio and decision.get("preserve_realtime_input") is not True:
                    self._emit_events(
                        discard_pending_input_audio(projector, overlap_policy.input_audio_duration_ms(event, payload))
                    )
                if decision.get("force_listen", True) is True:
                    payload["force_listen"] = True
            else:
                if not await self._barge_in_for_overlap(event, decision):
                    return
                buffer_overlap_audio = True
                defer_append = False
        elif not auto_responds and not overlap_policy.input_looks_like_speech(self.session, event, payload):
            # Turn-mode only: skip silent chunks so they don't open a response.
            # Video-only observations still buffer. Silent PCM + JPEG is the
            # legacy non-VAD vision-follow. A VAD detector chunk that only
            # happens to carry a sticky JPEG is silence — otherwise TTS echo
            # accumulates until the next VAD commit.
            if not overlap_policy.is_vision_follow_observation(session, event, payload, video_only=video_only):
                # Keep ``had_non_speech``: an audio-only silent append still
                # marks a turn the following empty commit can ack. Roll back
                # ``has_audio`` so a discarded VAD JPEG cannot become committable.
                _restore_buffer_flags(projector, buffer_flags)
                self._emit_silence_or_noise_listen(event)
                await self._maybe_commit_vad_turn(vad_result)
                return
        if overlap_policy.should_force_listen_for_auto_response_overlap(event, payload, auto_responds=auto_responds):
            payload["force_listen"] = True
        if self._input_clock is not None and video_frames and (defer_append or not auto_responds):
            _restore_buffer_flags(projector, buffer_flags)
            self._refuse_append(
                "invalid_input_modality", "Clocked video requires automatic streaming input", event, reset_detector=True
            )
            return
        if not buffer_overlap_audio:
            await self._maybe_commit_vad_turn(vad_result)
            return
        session.mark_user_input_activity()
        speech_since_commit = model_state.speech_since_commit or overlap_policy.input_looks_like_speech(
            self.session, event, payload
        )
        raw_audio_bytes = helpers.audio_payload_size_bytes(payload)
        input_bytes = raw_audio_bytes
        if raw_audio_bytes and video_frames:
            input_bytes += model_state.audio_buffer.joint_frame_bytes(video_frames)
        pending_before = model_state.audio_buffer.pending_byte_count
        limit = int(self.manager.runtime_config.max_pending_input_bytes_per_session) + queued_tail_bytes
        # No await between releasing this segment's charge and reserving retained media.
        if release_queued_input is not None:
            release_queued_input()
        try:
            if not session.reserve_input_bytes(input_bytes, limit=limit):
                _restore_buffer_flags(projector, buffer_flags)
                self._refuse_append(
                    "input_backpressure",
                    "Duplex session pending input exceeds server limit",
                    event,
                    reset_detector=True,
                )
                return
            # Full-duplex: emit each ~chunk_period of audio so the model runs
            # per-chunk generation without an explicit response.create.
            allow_emit = not defer_append and self._session_auto_responds()
            pcm_reservation = model_state.audio_buffer.prepare_append(
                payload,
                operation_id=uuid.uuid4().hex,
                chunk_period_ms=session.capabilities.chunk_period_ms or 1000,
                allow_emit=allow_emit,
            )
            if raw_audio_bytes:
                self._last_buffered_pcm_at = time.monotonic()
        except ValueError as exc:
            session.release_input_bytes(input_bytes)
            _restore_buffer_flags(projector, buffer_flags)
            self._refuse_append("bad_event", str(exc), event, reset_detector=True)
            return
        if self.tool_input.replaying_item:
            self.tool_input.record_item_audio(raw_audio_bytes)
        # Only audio the buffer actually took counts as input for the next commit.
        model_state.input_since_commit = True
        model_state.speech_since_commit = speech_since_commit
        if event.get("is_speech") is not False and not video_only:
            input_event_id = event.get("realtime_event_id")
            if isinstance(input_event_id, str) and input_event_id:
                self._last_speech_input_event_id = input_event_id
        if pcm_reservation is None or pcm_reservation.payload is None:
            # Buffered appends emit no payload. Transactional buffers also
            # return a reservation so a rejected mutation can be rolled back.
            # Undo the speculative media reserve and re-apply the exact pending
            # delta so retained video frames are counted (and later released).
            session.release_input_bytes(input_bytes)
            pending_delta = model_state.audio_buffer.pending_byte_count - pending_before
            if pending_delta > 0 and not session.reserve_input_bytes(pending_delta, limit=limit):
                if pcm_reservation is not None:
                    pcm_reservation.rollback()
                    _restore_buffer_flags(projector, buffer_flags)
                self._emit_error(
                    "input_backpressure",
                    "Duplex session pending input exceeds server limit",
                    event_id=event.get("realtime_event_id"),
                )
                return
            if pending_delta < 0:
                session.release_input_bytes(-pending_delta)
            if pcm_reservation is not None:
                pcm_reservation.commit()
            # A buffer can retain video while dropping an incomplete float PCM sample.
            if payload["is_speech"] and raw_audio_bytes > 0 and (fmt != "pcm_f32le" or raw_audio_bytes % 4 == 0):
                session.touch_lease(DuplexLeaseActivity.APPEND)
            # Fresh input for an ephemeral request is an explicit retry even
            # when the buffer waits until commit to start the append.
            if not session.capabilities.supports_core_resumable_request:
                self._reset_failed_append_tail()
            await self._maybe_commit_vad_turn(vad_result)
            return
        if pcm_reservation.byte_count == 0:
            session.release_input_bytes(input_bytes)
        append_payload = pcm_reservation.payload
        await self._start_append(append_payload, final=False, pcm_reservation=pcm_reservation)
        if allow_emit:
            # Submit every eligible whole unit on either clock. Leaving a
            # complete unit buffered can block a text reply's continuation
            # after the client has stopped sending input.
            await self._submit_buffered_media()
        await self._maybe_commit_vad_turn(vad_result)

    async def _submit_buffered_media(self) -> bool:
        """Queue complete buffered units in wire order, retaining partial PCM."""
        while self._append_chain_healthy():
            backlog = self.model_state.audio_buffer.prepare_backlog(
                operation_id=uuid.uuid4().hex, chunk_period_ms=self.session.capabilities.chunk_period_ms or 1000
            )
            if backlog is None:
                return True
            if backlog.payload is None:
                backlog.rollback()
                return True
            await self._start_append(backlog.payload, final=False, pcm_reservation=backlog)
        return False

    def _append_chain_healthy(self) -> bool:
        """Whether more of the buffered audio may be submitted: the session is open and no append in it failed."""
        if self.run.closing or self.session.state != DuplexSessionState.OPEN:
            return False
        tail = self.tasks.append_tail
        if tail is None or not tail.done():
            return True
        return not tail.cancelled() and tail.exception() is None and tail.result() is not False

    async def _maybe_commit_vad_turn(self, vad_result: TurnDetectionResult | None) -> None:
        """Commit at the detected boundary, before later audio can enter the buffer."""
        if vad_result is None or not vad_result.should_commit:
            return
        if self._session_auto_responds():
            # A model-native session decides its own turns; server VAD is there
            # to hear the user (speech_started / speech_stopped, barge-in), not
            # to end the turn. Committing at the detector's stop cuts the
            # utterance short: the model listens on that early final unit, the
            # trailing silence lands in a second, near-empty turn, and the
            # client's own commit then has nothing left to answer. The old
            # translator synthesized this commit for turn-based server VAD only.
            return
        command = Commit(final=True, create_response=vad_result.create_response)
        resolved = resolve_commit(self._require_projector(), command)
        self._emit_events(resolved.events)
        # Detection already reset at this boundary and may have scored later
        # segments of the same append. Resetting here would erase their state.
        if resolved.payload is not None:
            await self._on_commit(resolved.payload)

    def _silence_continuation_enabled(self) -> bool:
        """Whether the runner may feed the model silence units the client never sent.

        A client that streams its microphone continuously (silence and
        background noise included) turns this off with
        ``extra_body.silence_continuation: false``, so the model only ever
        hears audio the client actually sent.
        """
        if self._input_clock is not None or self.tool_input.enabled:
            # Input-clocked sessions: the model hears only what the client sends.
            return False
        return self.session.config.extra_body.get("silence_continuation") is not False

    def _clear_completed_pending_silence(self) -> None:
        task = self.model_state.pending_silence_task
        if task is not None and task.done():
            self.model_state.pending_silence_task = None
            self.model_state.pending_silence_owner_id = None

    def _mark_pending_silence_superseded(self) -> None:
        task = self.model_state.pending_silence_task
        if task is None:
            return
        if task.done():
            self.model_state.pending_silence_task = None
        # Do not cancel the task here: a silence append may already have
        # reached the stage; before_append skips silence that has not started.
        self.model_state.pending_silence_owner_id = None

    def _real_input_waiting(self, *, include_queued: bool = True) -> bool:
        self._clear_completed_pending_silence()
        buffer = self.model_state.audio_buffer
        if (include_queued and self._pending_input_appends > 0) or buffer.has_reserved():
            return True
        if self.run.partial_input_continuation_turn == (self.session.epoch, self.session.active_response_turn_id):
            # Text can release a reply without an audio commit. Keep partial PCM
            # buffered and charged, but do not let it stall that reply forever.
            # Complete audio/vision units still precede generated silence.
            return buffer.has_ready_unit(chunk_period_ms=self.session.capabilities.chunk_period_ms or 1000)
        return buffer.has_pending()

    async def _start_append(
        self,
        payload: dict[str, object],
        *,
        final: bool,
        precreate_response: bool = False,
        pcm_reservation: PcmAppendReservation | None = None,
        operation_id: str | None = None,
        retained_committed_payload: dict[str, object] | None = None,
        silence_continuation: bool = False,
        on_append_accepted: Callable[[float], None] | None = None,
        before_append: Callable[[], bool] | None = None,
        prepare_pcm_reservation: Callable[[], PcmAppendReservation | None] | None = None,
        input_audio_parts: dict[str, dict[str, object] | None] | None = None,
        unanswered_source_ids: tuple[int, ...] = (),
    ) -> asyncio.Task[bool]:
        session = self.session
        model_state = self.model_state
        interactive = self.memory.begin_append(payload, silence_continuation=silence_continuation)
        if not silence_continuation:
            # This append is being admitted. Do not also replay a continuation
            # that was waiting to see whether the same audio would be dropped.
            self._deferred_silence = None
            self._resuming_playback_for = None
            self._mark_pending_silence_superseded()
            if on_append_accepted is None:
                # A real (non-silence) input re-anchors the silence pacing
                # chain: its submission becomes the anchor and the stored
                # deadline is cleared until the next continuation sets one.
                def _reanchor_chain(submit_time: float) -> None:
                    model_state.last_native_submit_monotonic = submit_time
                    model_state.silence_deadline_monotonic = None

                on_append_accepted = _reanchor_chain
        accepted_callback = on_append_accepted

        def _accepted(submit_time: float) -> None:
            if accepted_callback is not None:
                accepted_callback(submit_time)
            self._wake_memory()

        on_append_accepted = _accepted
        clock = self._unit_tracker
        append_epoch = session.epoch
        append_fence = helpers.append_fence(session, payload, epoch=append_epoch)
        append_turn_id = append_fence.turn_id
        request_id = self.ctx.manager.stage_request_id(
            append_fence,
            stage_id=0,
            resumable=session.capabilities.supports_core_resumable_request,
        )
        if interactive:
            self.memory.bind_interaction_turn(append_turn_id, request_id=request_id)
        if final or precreate_response:
            session.bind_request(request_id)
        if precreate_response:
            session.bind_response_turn(append_turn_id)
        if precreate_response and session.active_response_id is None:
            response_id = session.begin_response(turn_id=append_turn_id)
            # Remember this response was opened by an explicit response.create
            # (vs an engine-owned auto response): its first silence unit must
            # be able to release a stale turn-ended latch in the model.
            model_state.explicit_response_create_id = response_id
            self.emit(self.model.response_created_payload(response_id, epoch=append_epoch))
        if final and not session.capabilities.supports_core_resumable_request:
            logger.info(
                "Duplex committed turn session=%s request=%s response=%s audio_bytes=%s",
                session.session_id,
                request_id,
                session.active_response_id,
                helpers.audio_payload_size_bytes(payload),
            )
        input_item_id = payload.get("realtime_item_id")
        segments = payload.get("committed_audio_segments")
        if input_audio_parts is None and isinstance(segments, list):
            input_audio_parts = {
                segment["item_id"]: session.input_audio_part(segment["item_id"])
                for segment in segments
                if isinstance(segment, dict) and isinstance(segment.get("item_id"), str)
            }
        if final:
            # Automatic speech commits need the same retry eligibility as an
            # explicit response.create, even without a new text-item counter.
            item_ids = {input_item_id} if isinstance(input_item_id, str) else set()
            if isinstance(segments, list):
                item_ids.update(
                    segment["item_id"]
                    for segment in segments
                    if isinstance(segment, dict) and isinstance(segment.get("item_id"), str)
                )
            if item_ids:
                unanswered_source_ids = tuple(
                    dict.fromkeys((*unanswered_source_ids, *session.user_source_ids_for_items(item_ids)))
                )
        prefixes, terminal = (
            self.plugin.split_committed_audio(payload, session.runtime_config)
            if pcm_reservation is None and not silence_continuation
            else ((), payload)
        )
        attempt = AppendAttempt(
            ctx=self.ctx,
            out=self.out,
            model=self.model,
            fail_session=self._fail_session_from_append,
            payload={**terminal, "_native_explicit_reply": True} if precreate_response and final else terminal,
            epoch=append_epoch,
            request_id=request_id,
            final=final,
            pcm_reservation=pcm_reservation,
            operation_id=operation_id,
            retained_committed_payload=retained_committed_payload,
            precreated_response_id=session.active_response_id if precreate_response else None,
            owns_request=final or precreate_response,
            input_audio_part=session.input_audio_part(input_item_id) if isinstance(input_item_id, str) else None,
            input_audio_parts=input_audio_parts,
            unanswered_source_ids=unanswered_source_ids,
            on_append_accepted=on_append_accepted,
            on_append_prepared=self.memory.preempt_for_submission if interactive else None,
            before_append=before_append,
            prepare_pcm_reservation=prepare_pcm_reservation,
            on_item_refusal=(
                self.tool_input.item_refusal_handler()
                if self.tool_input.replaying_item
                and (pcm_reservation is not None or retained_committed_payload is not None)
                else None
            ),
        )

        self._reset_failed_append_tail()
        remaining_us = Fraction(0)
        if clock is not None and not (silence_continuation and self._input_clock is None):
            remaining_us = self._unit_input_us(payload, pcm_reservation, retained_committed_payload)

        def reserve_unit(duration: Fraction, turn: str | None) -> InputClockUnit | None:
            if clock is None:
                return None
            return clock.new_unit(
                input_us=duration, epoch=append_epoch, turn=turn, from_input=self._current_input_ack is not None
            )

        if prefixes and attempt.still_owns_audio():
            model_state.mark_committed_audio_consume_started()
        turn = operation_id if final else None
        for prefix in prefixes:
            duration = min(remaining_us, self._unit_input_us(prefix, None, None)) if clock is not None else Fraction(0)
            part = replace(
                attempt,
                payload=prefix,
                final=False,
                operation_id=None,
                retained_committed_payload=None,
                precreated_response_id=None,
                on_append_accepted=None,
                on_item_refusal=None,
            )
            await self._launch_append(part, clock_unit=reserve_unit(duration, turn), yield_to_loop=False)
            remaining_us -= duration
            turn = None
        return await self._launch_append(
            attempt, clock_unit=reserve_unit(remaining_us, turn), silence_continuation=silence_continuation
        )

    async def _launch_append(
        self,
        attempt: AppendAttempt,
        *,
        clock_unit: InputClockUnit | None = None,
        silence_continuation: bool = False,
        yield_to_loop: bool = True,
    ) -> asyncio.Task[bool]:
        """Start or resume a prepared append without repeating admission or commit side effects."""
        if clock_unit is not None:
            clock = self._unit_tracker
            assert clock is not None
            if attempt.prepare_pcm_reservation is not None:
                reserve = attempt.prepare_pcm_reservation

                def _reserve_tracked_pcm() -> PcmAppendReservation | None:
                    reservation = reserve()
                    if reservation is not None and reservation.payload is not None:
                        clock_unit.reserved_input_us = self._unit_input_us(reservation.payload, reservation, None)
                    return reservation

                attempt.prepare_pcm_reservation = _reserve_tracked_pcm

            accepted = attempt.on_append_accepted

            def _accepted_by_runtime(submit_time: float) -> None:
                clock.unit_submitted(clock_unit)
                if accepted is not None:
                    accepted(submit_time)

            attempt.on_append_accepted = _accepted_by_runtime
        task = asyncio.create_task(attempt.run_in_wire_order(self.tasks.append_tail))
        task.add_done_callback(attempt.release_on_failure)
        if clock_unit is not None:
            self._track_input_clock_append(task, clock_unit)
            self._arm_input_clock_timer()
        self.tasks.append_tail = task
        self.tasks.track_append_task(
            task,
            epoch=attempt.epoch,
            final=attempt.final,
            response_bound=attempt.owns_request,
        )
        task.add_done_callback(self._wake_memory)
        if self.tool_input.enabled and self.tool_input.started:
            self.tool_input._watch_append(task, attempt)
        if silence_continuation:
            self.model_state.pending_silence_task = task
            task.add_done_callback(attempt.clear_pending_silence)
        # Let this wire-order effect start before the next mailbox item can cancel it.
        if yield_to_loop:
            await asyncio.sleep(0)
        return task

    def _unit_input_us(
        self,
        payload: Mapping[str, object],
        pcm_reservation: PcmAppendReservation | None,
        retained_committed_payload: Mapping[str, object] | None,
    ) -> Fraction:
        """Client input one submission consumes, in microseconds.

        An input-clocked session never submits silence of its own.
        """
        sample_rate = payload.get("sample_rate_hz")
        if not isinstance(sample_rate, int | float) or int(sample_rate) <= 0:
            return Fraction(0)
        model_state = self.model_state
        if pcm_reservation is not None:
            byte_count = pcm_reservation.byte_count - model_state.audio_buffer.joint_frame_bytes(
                payload.get("video_frames")
            )
        elif isinstance(unit_pcm_bytes := payload.get("unit_pcm_bytes"), list):
            byte_count = sum(unit_pcm_bytes)
        elif retained_committed_payload is not None and model_state.committed_audio_reserved_bytes > 0:
            # The committed payload is padded to a whole unit; count the client's audio only.
            byte_count = model_state.committed_audio_reserved_bytes - model_state.audio_buffer.joint_frame_bytes(
                retained_committed_payload.get("video_frames")
            )
        else:
            byte_count = helpers.audio_payload_size_bytes(retained_committed_payload or payload)
        return Fraction(
            byte_count // helpers.pcm_bytes_per_sample(payload.get("format")) * 1_000_000,
            int(sample_rate) * self.plugin.input_audio_channels,
        )

    def _fail_session_from_append(self, reason: str) -> None:
        """An append task died: mark the session closing now, close it out next."""
        self._begin_close(reason)
        self.spawn(self._close_from_runtime(reason), name="duplex-runtime-close")

    def _reset_failed_append_tail(self) -> None:
        predecessor = self.tasks.append_tail
        if predecessor is None or not predecessor.done():
            return
        try:
            predecessor_ok = predecessor.result()
        except (asyncio.CancelledError, Exception):
            predecessor_ok = False
        if not predecessor_ok:
            # Appends queued behind a failed predecessor stop; a later
            # command is an explicit retry and starts a new chain.
            self.tasks.append_tail = None

    async def _wait_for_append_tail(self) -> bool:
        predecessor = self.tasks.append_tail
        if predecessor is None:
            return True
        try:
            clock = self._input_clock
            if clock is not None and not await self._input_clock_wait_for_append(clock, predecessor):
                return False
            if self.tool_input.inflight and not await self.tool_input.wait_for_submission(predecessor):
                return False
            return await predecessor
        except asyncio.CancelledError:
            if helpers.task_is_cancelling(asyncio.current_task()):
                raise
            return False
        except Exception:
            return False

    def _clear_deferred_silence_if_same(
        self,
        *,
        expected_epoch: int | None,
        expected_response_id: str | None,
        expected_model_turn_id: int | None,
        append_tail: asyncio.Task[bool] | None,
    ) -> None:
        """Drop only this owner's slot from the same append chain."""
        deferred = self._deferred_silence
        if deferred is None:
            return
        if (
            not deferred.playback_backpressured
            and deferred.expected_epoch == expected_epoch
            and deferred.expected_response_id == expected_response_id
            and deferred.expected_model_turn_id == expected_model_turn_id
            and deferred.append_tail is append_tail
        ):
            self._deferred_silence = None

    def _deferred_silence_is_newer(self, seen_generation: int) -> bool:
        deferred = self._deferred_silence
        return deferred is not None and deferred.defer_generation > seen_generation

    def _defer_silence_continuation(
        self,
        *,
        expected_epoch: int | None,
        expected_response_id: str | None,
        expected_model_turn_id: int | None,
        append_tail: asyncio.Task[bool] | None,
        seen_generation: int,
    ) -> None:
        """Retain playback resumes through partial input, and other continuations only during decode."""
        if self._deferred_silence_is_newer(seen_generation):
            return
        resume_playback = expected_response_id is not None and self._resuming_playback_for == (
            self.session.epoch,
            expected_response_id,
        )
        if not resume_playback and self._pending_input_appends <= 0:
            # PCM is already buffered. Replaying when that audio drains would
            # put silence ahead of it. Only this continuation's own slot is
            # dropped; another owner may still be waiting on audio in flight.
            self._clear_deferred_silence_if_same(
                expected_epoch=expected_epoch,
                expected_response_id=expected_response_id,
                expected_model_turn_id=expected_model_turn_id,
                append_tail=append_tail,
            )
            return
        self._silence_defer_generation += 1
        self._deferred_silence = _DeferredSilenceContinuation(
            expected_epoch=expected_epoch,
            expected_response_id=expected_response_id,
            expected_model_turn_id=expected_model_turn_id,
            append_tail=append_tail,
            defer_generation=self._silence_defer_generation,
            playback_backpressured=resume_playback,
        )

    def _active_deferred_silence(self) -> _DeferredSilenceContinuation | None:
        deferred = self._deferred_silence
        if deferred is None or not deferred.playback_backpressured:
            return deferred
        session = self.session
        stale_owner = (
            session.active_response_id != deferred.expected_response_id
            if deferred.expected_response_id is not None
            else (
                session.active_response_id is not None
                or (deferred.expected_model_turn_id is not None and session.turn_id != deferred.expected_model_turn_id)
            )
        )
        if (
            not self._silence_continuation_enabled()
            or self.run.closing
            or session.state != DuplexSessionState.OPEN
            or self.run.interruption_pending
            or session.active_request_id is None
            or (deferred.expected_epoch is not None and session.epoch != deferred.expected_epoch)
            or stale_owner
        ):
            self._deferred_silence = None
            return None
        return deferred

    async def _rearm_deferred_silence(self) -> None:
        """Replay one blocked continuation after an append submitted nothing."""
        deferred = self._active_deferred_silence()
        if deferred is None or self.run.closing:
            return
        if deferred.playback_backpressured:
            if self.model.silence_continuation_playback_backpressured():
                return
        elif self._pending_input_appends > 0:
            # The final queued append will rearm us. It may leave only partial
            # PCM, which no longer blocks a text-opened response.
            return
        # A model-turn continuation stored no response id. A response that
        # began since then (queued stage output can begin_response before this
        # replay runs) must keep its own chain.
        if deferred.expected_response_id is None and self.session.active_response_id is not None:
            self._deferred_silence = None
            return
        waiting_for_input = self._client_input_blocks_continuation(
            response_owned=deferred.expected_response_id is not None
        )
        if waiting_for_input and deferred.playback_backpressured:
            return
        self._deferred_silence = None
        if waiting_for_input or self.session.state != DuplexSessionState.OPEN:
            return
        if (
            deferred.playback_backpressured
            and deferred.expected_response_id is not None
            and self._session_auto_responds()
            and self.model_state.audio_buffer.supports_silent_tail_padding
        ):
            self._resuming_playback_for = (self.session.epoch, deferred.expected_response_id)
        await self.model.maybe_continue_response(
            expected_epoch=deferred.expected_epoch,
            expected_model_turn_id=deferred.expected_model_turn_id,
            expected_response_id=deferred.expected_response_id,
        )

    def _maybe_rearm_playback_deferred_silence(self) -> None:
        if self._resuming_playback_for is not None and (
            self._resuming_playback_for != (self.session.epoch, self.session.active_response_id)
            or not self._silence_continuation_enabled()
        ):
            self._resuming_playback_for = None
        if self.tool_input.playback_paused and not self.model.silence_continuation_playback_backpressured():
            self.tool_input.wake()
        deferred = self._active_deferred_silence()
        if deferred is None or not deferred.playback_backpressured:
            return
        if self.model.silence_continuation_playback_backpressured() or self._client_input_blocks_continuation(
            response_owned=deferred.expected_response_id is not None
        ):
            return
        self.spawn(self._rearm_deferred_silence(), name="duplex-continue")

    async def _input_clock_wait_for_append(self, clock: InputClock, append: asyncio.Task[bool]) -> bool:
        """Wait for ``append`` from a command, but not for a submission the input clock has timed out.

        The command blocks the session's single mailbox worker, so the timeout
        check queued behind it could never run, and a stalled submission would
        hold every acknowledgement back. The wait therefore watches the units
        of the appends still running (``append`` and the ones it is queued
        behind) and gives up -- the caller rejects its command as for a failed
        append -- once one of them was settled by a timeout or a timeout is
        due for it. A timeout due for any other unit does not abort the
        command; it is settled once the worker is free. The settling itself
        happens on the mailbox (queued here if the timer has not queued it
        yet), after the outputs that arrived first, so output-before-
        acknowledgement order is unchanged. Returns whether ``append`` finished.
        """
        while not append.done():
            running = [unit for task, unit in self._input_clock_appends.items() if not task.done()]
            if any(unit.decision == DECISION_TIMED_OUT for unit in running) or clock.timeout_due(running):
                logger.warning(
                    "Duplex session %s: a command stopped waiting for an append the input clock timed out",
                    self.session.session_id,
                )
                self._queue_input_clock_expire()
                return False
            await asyncio.wait({append}, timeout=_INPUT_CLOCK_CHECK_INTERVAL_S)
        return True

    def _client_input_blocks_continuation(self, *, response_owned: bool) -> bool:
        return self._real_input_waiting() and not self._can_pad_silent_tail(response_owned=response_owned)

    def _can_pad_silent_tail(self, *, response_owned: bool) -> bool:
        return (
            response_owned
            and self.session.active_response_id is not None
            and self._session_auto_responds()
            and self.run.partial_input_continuation_turn != (self.session.epoch, self.session.active_response_turn_id)
            and self._pending_input_appends == 0
            and self._last_buffered_pcm_at is not None
            and self._silence_continuation_enabled()
            and self.model_state.audio_buffer.can_pad_silent_tail(
                chunk_period_ms=self.session.capabilities.chunk_period_ms or 1000
            )
        )

    async def _schedule_silence_continuation(
        self,
        payload: dict[str, object] | Callable[[], dict[str, object] | None],
        *,
        request_id: str,
        owner_id: str,
        response_id: str | None,
        response_owned: bool,
        expected_epoch: int | None,
        expected_model_turn_id: int | None,
        fast_path: bool = False,
        waited_for_tail: bool = False,
    ) -> bool:
        session = self.session
        model_state = self.model_state
        if not self._silence_continuation_enabled():
            return False
        if fast_path and (
            not self.run.fast_path_active or self.run.fast_path_config_generation != session.config_generation
        ):
            return False
        config_generation = session.config_generation

        def _owner_is_stale() -> bool:
            return self.model.silence_continuation_is_stale(
                request_id=request_id,
                response_id=response_id,
                response_owned=response_owned,
                expected_epoch=expected_epoch,
                expected_model_turn_id=expected_model_turn_id,
            )

        # Captured before every await. A continuation that stores the slot
        # while this one waits is newer, even when both saw append_tail None
        # or the same already-finished task.
        seen_generation = self._silence_defer_generation
        self._clear_completed_pending_silence()
        pending_silence = model_state.pending_silence_task
        if pending_silence is not None and not pending_silence.done():
            if pending_silence is asyncio.current_task():
                return False
            try:
                if not await pending_silence:
                    return False
            except asyncio.CancelledError:
                if helpers.task_is_cancelling(asyncio.current_task()):
                    raise
                return False
            except Exception:
                return False
            self._clear_completed_pending_silence()
            pending_silence = model_state.pending_silence_task
            if pending_silence is not None and not pending_silence.done():
                return False

        def defer_if_playback_backpressured() -> bool:
            if fast_path or not self.model.silence_continuation_playback_backpressured():
                return False
            self._silence_defer_generation += 1
            self._deferred_silence = _DeferredSilenceContinuation(
                expected_epoch=expected_epoch,
                expected_response_id=response_id,
                expected_model_turn_id=expected_model_turn_id,
                append_tail=None,
                defer_generation=self._silence_defer_generation,
                playback_backpressured=True,
            )
            return True

        append_tail = self.tasks.append_tail
        if defer_if_playback_backpressured():
            return False
        count_on_acceptance = callable(payload)
        if callable(payload):
            if self.run.interruption_pending or _owner_is_stale() or not self._silence_continuation_enabled():
                return False
            resolved_payload = payload()
            if resolved_payload is None:
                return False
        else:
            resolved_payload = payload

        if (
            not fast_path
            and (append_tail is None or append_tail.done())
            and self._client_input_blocks_continuation(response_owned=response_owned)
        ):
            self._defer_silence_continuation(
                expected_epoch=expected_epoch,
                expected_response_id=response_id,
                expected_model_turn_id=expected_model_turn_id,
                append_tail=append_tail,
                seen_generation=seen_generation,
            )
            return False
        chunk_period_s = max(0.0, float(session.capabilities.chunk_period_ms or 1000) / 1000.0)
        # Snapshot the anchor after any wait for pending silence. A real append
        # accepted between the snapshot and this continuation's submission
        # re-anchors the chain; _still_valid() then skips the stale unit.
        anchor = model_state.last_native_submit_monotonic
        if fast_path:
            # The model is decoding back to back: nothing to wait for and no
            # paced deadline to keep. The client frames this step replaces are
            # dropped, so a real append cannot have moved the anchor either.
            delay_s, next_silence_deadline = 0.0, 0.0
        else:
            # Align the next silence unit to submission_time_N + chunk_period and
            # sleep only the remaining budget. The deadline is stored by the
            # acceptance callback when the append actually submits, so skipped or
            # stale continuations never advance the clock.
            delay_s, next_silence_deadline = compute_silence_continuation_deadline(
                chunk_period_s=chunk_period_s,
                now=time.monotonic(),
                last_submit=anchor,
                current_deadline=model_state.silence_deadline_monotonic,
            )
        if delay_s > 0:
            await asyncio.sleep(delay_s)
        while (
            not fast_path
            and not self.run.closing
            and not self.run.interruption_pending
            and self.tasks.append_tail is append_tail
            and self._silence_continuation_enabled()
            and (expected_epoch is None or session.epoch == expected_epoch)
            and session.active_response_id == response_id
            and self._can_pad_silent_tail(response_owned=response_owned)
        ):
            last_input = self._last_buffered_pcm_at
            assert last_input is not None
            idle_wait = last_input + chunk_period_s - time.monotonic()
            if idle_wait <= 0:
                break
            waited_for_tail = True
            await asyncio.sleep(idle_wait)
        # A session.update may have turned continuation off while this one waited.
        disabled = not self._silence_continuation_enabled()
        waiting_for_input = (
            not fast_path
            and (append_tail is None or append_tail.done())
            and self._client_input_blocks_continuation(response_owned=response_owned)
        )
        tail_moved = self.tasks.append_tail is not append_tail
        stale = _owner_is_stale()
        if disabled or tail_moved or waiting_for_input or stale:
            if waiting_for_input and not disabled and not tail_moved and not stale:
                self._defer_silence_continuation(
                    expected_epoch=expected_epoch,
                    expected_response_id=response_id,
                    expected_model_turn_id=expected_model_turn_id,
                    append_tail=append_tail,
                    seen_generation=seen_generation,
                )
            elif not self._deferred_silence_is_newer(seen_generation):
                self._clear_deferred_silence_if_same(
                    expected_epoch=expected_epoch,
                    expected_response_id=response_id,
                    expected_model_turn_id=expected_model_turn_id,
                    append_tail=append_tail,
                )
            return False
        if defer_if_playback_backpressured():
            return False

        continuation_payload = dict(resolved_payload)
        can_recheck_tail = (
            not fast_path
            and response_owned
            and self._session_auto_responds()
            and model_state.audio_buffer.supports_silent_tail_padding
        )
        pad_tail = (
            can_recheck_tail
            and (append_tail is None or append_tail.done())
            and self._can_pad_silent_tail(response_owned=response_owned)
        )

        def _prepare_tail() -> PcmAppendReservation | None:
            reservation = model_state.audio_buffer.prepare_silent_tail(
                operation_id=uuid.uuid4().hex,
                chunk_period_ms=session.capabilities.chunk_period_ms or 1000,
            )
            if reservation is not None and reservation.payload is not None:
                for field in ("audio", "sample_rate_hz", "format", "first_audio_window"):
                    if field in reservation.payload:
                        continuation_payload[field] = reservation.payload[field]
            return reservation

        recheck_tail = False

        def _still_valid() -> bool:
            nonlocal recheck_tail
            if fast_path and (not self.run.fast_path_active or session.config_generation != config_generation):
                return False
            if not self._silence_continuation_enabled():
                # Still allowed: a session.update may have turned continuation off
                # while this unit waited behind the append in flight.
                return False
            if _owner_is_stale() or (count_on_acceptance and self.run.interruption_pending):
                return False
            if not fast_path:
                if defer_if_playback_backpressured():
                    return False
                # The anchor changed (a real append was accepted) after this
                # continuation was planned; the unit is outdated. A fast-path
                # unit owns the frame, so its own append is the only claimant.
                if model_state.last_native_submit_monotonic != anchor:
                    return False
                waiting_for_input = self._real_input_waiting()
                if not pad_tail and not waiting_for_input:
                    return True
                if not can_recheck_tail or self.tasks.append_tail is not asyncio.current_task():
                    return False
                can_pad = self._can_pad_silent_tail(response_owned=response_owned)
                last_input = self._last_buffered_pcm_at
                if pad_tail and can_pad and last_input is not None and time.monotonic() >= last_input + chunk_period_s:
                    return True
                if can_pad or not waiting_for_input:
                    recheck_tail = True
                    return False
                self._defer_silence_continuation(
                    expected_epoch=expected_epoch,
                    expected_response_id=response_id,
                    expected_model_turn_id=expected_model_turn_id,
                    append_tail=self.tasks.append_tail,
                    seen_generation=seen_generation,
                )
                return False
            return True

        append_accepted = False

        def _on_append_accepted(submit_time: float) -> None:
            nonlocal append_accepted
            append_accepted = True
            if self._resuming_playback_for == (session.epoch, response_id) and not _owner_is_stale():
                self._resuming_playback_for = None
                if self._deferred_silence is not None and self._deferred_silence.expected_response_id == response_id:
                    self._deferred_silence = None
            if count_on_acceptance and not self.run.interruption_pending and not _owner_is_stale():
                if model_state.continuation_owner_id != owner_id:
                    model_state.continuation_owner_id = owner_id
                    model_state.continuation_units = 0
                model_state.continuation_units += 1
            # Commit timing state once the runtime accepts the append.
            model_state.last_native_submit_monotonic = submit_time
            if not fast_path:
                model_state.silence_deadline_monotonic = (
                    submit_time + chunk_period_s
                    if pad_tail or waited_for_tail or submit_time > next_silence_deadline
                    else next_silence_deadline
                )
            # This unit is encoded outside the PCM buffer, so the buffer would
            # otherwise still treat the next speech as the 1035 ms first window.
            note_audio_window = getattr(model_state.audio_buffer, "note_audio_window_started", None)
            if callable(note_audio_window):
                note_audio_window()

        model_state.pending_silence_owner_id = owner_id
        task = await self._start_append(
            continuation_payload,
            final=False,
            prepare_pcm_reservation=_prepare_tail if pad_tail else None,
            silence_continuation=True,
            on_append_accepted=_on_append_accepted,
            before_append=_still_valid,
        )
        if can_recheck_tail:

            async def _recheck_silent_tail() -> None:
                if (
                    self.tasks.append_tail is not task
                    or model_state.last_native_submit_monotonic != anchor
                    or _owner_is_stale()
                ):
                    return
                await self.model.maybe_continue_response(
                    expected_epoch=expected_epoch,
                    expected_response_id=response_id,
                    expected_model_turn_id=expected_model_turn_id,
                    waited_for_tail=waited_for_tail,
                )

            def _recheck_after_skip(done: asyncio.Task[bool]) -> None:
                if recheck_tail and not done.cancelled() and done.exception() is None:
                    self.spawn(_recheck_silent_tail(), name="duplex-continue")

            task.add_done_callback(_recheck_after_skip)
        if fast_path or pad_tail:
            # Creating a wire-order task is not acceptance: its validity guard
            # or the preceding append can still refuse it. A refused fast unit
            # must release client input instead of leaving the session dropping.
            await task
            return append_accepted
        return task is not None

    # ------------------------------------------------------------------ #
    # Runtime-initiated close                                             #
    # ------------------------------------------------------------------ #

    async def _close_from_runtime(self, reason: str) -> None:
        """A runtime failure closed the session from inside the engine."""
        session = self.session
        if session.state == DuplexSessionState.CLOSED:
            return
        self.run.runtime_closed = True
        self._begin_close(reason)
        self._close_input_clock(reason)
        self._cleanup_duplex_session_state()
        # ``closed_deferred`` means a manager-driven close already promised the
        # terminal after its stage cleanup. Emitting here too would give the
        # session two terminal events: this path can run concurrently, when an
        # append task abandoned by that close fails and calls back in.
        if not self.run.closed_emitted and not self.run.closed_deferred:
            self.run.closed_emitted = True
            self.emit({"type": "session.closed", "session_id": session.session_id, "reason": reason})
        session.close()
        # The manager aborts the stage requests (if any) and frees the
        # admission slot; a session without stage requests must not stay
        # registered until its idle TTL.
        self.manager.close_from_runner(self, reason)

    # ------------------------------------------------------------------ #
    # Cancel / barge-in                                                  #
    # ------------------------------------------------------------------ #

    def _retained_turn_awaits_its_own_response(self) -> bool:
        """Whether the retained PCM belongs to a turn this cancel must keep.

        A commit that arrived while the previous response was still running is
        retained together with the response it should start
        (``_defer_commit_behind_active_response``). That turn owns its audio,
        not the response in flight: cancelling the in-flight answer must not
        discard a turn the client has already committed, or the ``response.create``
        that follows finds nothing to answer and the user's speech is lost.
        """
        model_state = self.model_state
        return (
            model_state.deferred_response_create is True
            and model_state.committed_audio_payload is not None
            and not model_state.committed_audio_consume_started
        )

    async def _on_cancel(self, event: dict[str, object], *, reason: str | None = None) -> None:
        session = self.session
        model_state = self.model_state
        event_type = str(event.get("type"))
        if event_type == "barge_in" and not session.capabilities.supports_barge_in:
            self._emit_events([helpers.barge_in_unsupported_error()])
            return
        cancel_reason = reason or (
            "output_audio_buffer_clear"
            if event_type == "output_audio_buffer.clear"
            else "client_cancelled"
            if event_type in {"response.cancel", "input.cancel"}
            else "barge_in"
        )
        cancelled_fence = session.fence
        if event_type == "response.cancel":
            requested_response_id = event.get("response_id")
            has_active_response_work = helpers.response_in_progress(self.session, self.tasks)
            if (
                isinstance(requested_response_id, str)
                and session.active_response_id is not None
                and requested_response_id != session.active_response_id
            ):
                self._emit_error(
                    "response_not_active",
                    f"Response is not active: {requested_response_id}",
                    event_id=event.get("realtime_event_id"),
                )
                return
            if not has_active_response_work:
                if isinstance(requested_response_id, str):
                    return
                self._emit_error(
                    "response_not_active",
                    "response.cancel requires an active response",
                    event_id=event.get("realtime_event_id"),
                )
                return
        # A client cancel seals ``truncated_cancel``; other epoch advances interrupt.
        # Set only once the cancel is accepted: a rejected cancel seals nothing.
        if event_type == "response.cancel":
            session.capture_epoch_cause = "truncated_cancel"
        self.tool_input.clear()
        if event_type != "input.cancel" and await self._interrupt_resident_response(reason=cancel_reason):
            return
        had_unbuffered_append = model_state.input_since_commit and not model_state.audio_buffer.has_pending()
        self.memory.cancel_interaction()
        playback_was_active = helpers.assistant_playback_active(self.session)
        if event_type in {"input.cancel", "barge_in"}:
            self._discard_buffered_input()
            self.control.reset_vad()
            if self.out.projector is not None:
                clear_input_buffer(self.out.projector)
        had_append = await self.tasks.cancel_append_tasks(
            response_bound_only=event_type in {"response.cancel", "output_audio_buffer.clear"},
        )
        if event_type == "response.cancel" and not self._retained_turn_awaits_its_own_response():
            session.release_input_bytes(model_state.clear_committed_audio())
        had_stream = self.run.stream_request_id is not None
        cancelled = await self._cancel_active_response(self.tasks.active_response_task, reason=cancel_reason)
        if self.run.closing:
            return
        had_stream = self.model.cancel_data_plane_stream() or had_stream
        if not cancelled and not playback_was_active and (had_stream or had_append or had_unbuffered_append):
            old_epoch = session.epoch
            old_response_id = session.active_response_id
            committed_ms = session.playback.committed_ms
            helpers.commit_played_response_history(session, old_response_id, committed_ms)
            new_epoch, old_playback, retired = self._advance_epoch()
            if not retired:
                return
            self.emit(
                {
                    "type": "audio.cancelled",
                    "session_id": session.session_id,
                    "response_id": old_response_id,
                    "reason": cancel_reason,
                    "cancelled_epoch": old_epoch,
                    "epoch": new_epoch,
                    "committed_ms": committed_ms,
                    "playback": old_playback,
                }
            )
            cancelled = True
        if not cancelled and playback_was_active:
            old_epoch = session.epoch
            playback_response_id = session.last_response_id
            committed_ms = session.playback.committed_ms
            helpers.commit_played_response_history(session, playback_response_id, committed_ms)
            # Generation already finished. A clear or cancel before any
            # committed audio never reaches the playback ACK, so the tool
            # pair would stay inflight and drop out of the next prompt.
            if committed_ms <= 0 and isinstance(playback_response_id, str):
                settle_response_runtime(self.plugin, session, committed=False, response_id=playback_response_id)
            new_epoch, old_playback, retired = self._advance_epoch()
            if not retired:
                return
            self.emit(
                {
                    "type": "audio.cancelled",
                    "session_id": session.session_id,
                    "response_id": session.last_response_id,
                    "reason": cancel_reason,
                    "cancelled_epoch": old_epoch,
                    "epoch": new_epoch,
                    "committed_ms": committed_ms,
                    "playback": old_playback,
                }
            )
            cancelled = True
        if not cancelled and event_type == "response.cancel":
            old_epoch = session.epoch
            old_response_id = session.active_response_id
            committed_ms = session.playback.committed_ms
            helpers.commit_played_response_history(session, old_response_id, committed_ms)
            new_epoch, old_playback, retired = self._advance_epoch()
            if not retired:
                return
            self.emit(
                {
                    "type": "audio.cancelled",
                    "session_id": session.session_id,
                    "response_id": old_response_id,
                    "reason": cancel_reason,
                    "cancelled_epoch": old_epoch,
                    "epoch": new_epoch,
                    "committed_ms": committed_ms,
                    "playback": old_playback,
                }
            )
            cancelled = True
        if not cancelled and event_type == "output_audio_buffer.clear":
            old_playback = session.playback.as_dict()
            committed_ms = session.playback.committed_ms
            session.clear_playback_cursor()
            self.emit(
                {
                    "type": "audio.cancelled",
                    "session_id": session.session_id,
                    "response_id": event.get("response_id") or session.active_response_id,
                    "reason": cancel_reason,
                    "cancelled_epoch": session.epoch,
                    "epoch": session.epoch,
                    "committed_ms": committed_ms,
                    "playback": old_playback,
                }
            )
            self.tasks.active_response_task = None
            return
        if not cancelled:
            self._cancel_pending_input(reason=cancel_reason)
            if self.run.closing:
                return
        elif event_type == "input.cancel":
            # The branch above owns the queued-input acknowledge together with
            # its single epoch advance. When instead an active response or a
            # data-plane stream already tore the turn down and advanced the
            # epoch, an explicit input.cancel still owes exactly one
            # acknowledgement -- emitted here at the current epoch, with no
            # second cancellation and no second epoch advance. Acoustic barge_in
            # never reaches this branch, so it gains no input-clear event.
            self.emit(
                {
                    "type": "input.cancelled",
                    "session_id": session.session_id,
                    "reason": cancel_reason,
                    "epoch": session.epoch,
                }
            )
        self._settle_cancelled_units(cancel_reason)
        if not await self.model.signal_cancel_fence(cancelled_fence):
            return
        self.tasks.active_response_task = None
        if self.ctx.history_calibration is not None:
            self.ctx.history_calibration.request_ready()

    def _resident_output_drained(self) -> bool:
        session = self.session
        playback = session.playback
        audio_ms = max(playback.sent_ms, playback.generated_ms)
        if (
            session.turn_state not in (DuplexTurnState.IDLE, DuplexTurnState.USER_SPEAKING)
            or playback.committed_ms < audio_ms
            or helpers.response_in_progress(session, self.tasks)
            or self.run.interruption_pending
            or self.tasks.append_tasks
            # A clear only observes inputs preceding it in the session mailbox.
            or self._real_input_waiting(include_queued=False)
            or self.model_state.committed_audio_payload is not None
            or self._active_deferred_silence() is not None
            or any(t.get_name() == "duplex-continue" and not t.done() for t in self._background_tasks)
        ):
            return False
        if self._resident_stage0_segments == session.input_seq and session.input_seq > 0:
            return (
                self._resident_tts_drained_at_turn is not None and session.turn_id >= self._resident_tts_drained_at_turn
            )
        # A terminal from the only accepted input also proves that input drained
        # when it reached the session before its Stage 0 notification.
        return (
            self._resident_stage0_segments == 0
            and session.input_seq == 1
            and session.turn_state == DuplexTurnState.IDLE
            and session.last_response_id is not None
            and session.turn_id > 0
        )

    async def _interrupt_resident_response(self, *, reason: str) -> bool:
        """Stop playback and enqueue the model's ordered resident control, if supported."""
        session = self.session
        if not (
            self.out.auto_responds()
            and session.capabilities.supports_core_resumable_request
            and (self.run.stream_request_id is not None or session.active_request_id is not None)
            and (payload := self.plugin.interruption_payload()) is not None
        ):
            return False
        playback_snapshot = self.model.capture_interruption_playback_snapshot()
        if (
            reason == "output_audio_buffer_clear"
            and self._resident_output_drained()
            and (
                session.playback_rollback_cutoff_ms is None
                or playback_snapshot is None
                or self.model.resolve_interruption_rollback_seq(playback_snapshot) is None
            )
        ):
            # The resident request outlives playback. Clearing a drained
            # reply only owes the client its acknowledgement.
            self._emit_events([OutputAudioCleared(response_id=session.last_response_id)])
            return True
        active_req_id = self.run.stream_request_id or session.active_request_id
        self.run.pending_interruptions += 1
        self.model_state.clear_continuation()
        self._deferred_silence = None
        self._resuming_playback_for = None
        self.memory.cancel_interaction()
        cancelled = await self._cancel_active_response(
            self.tasks.active_response_task, reason=reason, preserve_request=True
        )
        # Abort any turn-scoped downstream stages (e.g. Talker / DAC) declared by
        # the plugin so late audio from the cancelled turn cannot stream under a
        # newly minted response ID after the resident Stage 0 barrier completes.
        declare_draining = getattr(self.plugin, "draining_stage_ids", None)
        abort_downstream = getattr(self.stage_port, "abort_downstream_stages", None)
        if active_req_id and callable(declare_draining) and callable(abort_downstream):
            stage_count = int(getattr(self.stage_port, "stage_count", 0) or 0)
            draining = declare_draining(stage_count=stage_count)
            if draining:
                try:
                    await abort_downstream(active_req_id, from_stage_id=min(draining))
                except Exception:
                    # No barrier will complete this interruption. Retire the
                    # resident stream through the existing epoch-fenced path.
                    self._mailbox.put_nowait(_Internal("interruption_submit_failed", {"epoch": session.epoch}))
                    raise
        if not cancelled and reason == "output_audio_buffer_clear":
            # Input can still be in flight after the failed response released its binding.
            self._emit_events([OutputAudioCleared(response_id=session.last_response_id)])
        control_payload = dict(payload)

        def _resolve_rollback_before_control() -> bool:
            if playback_snapshot is not None and session.epoch == playback_snapshot.epoch:
                rollback_after_seq = self.model.resolve_interruption_rollback_seq(playback_snapshot)
                if rollback_after_seq is not None:
                    control_payload["rollback_after_seq"] = rollback_after_seq
            return True

        # Already accepted units finish before this control, and subsequent
        # client input follows it. Cancelling their submit tasks would
        # compensate by aborting the resident KV.
        epoch = session.epoch
        task = await self._start_append(
            control_payload,
            final=False,
            before_append=_resolve_rollback_before_control,
        )

        def settle_control(done: asyncio.Task[bool]) -> None:
            if done.cancelled() or done.exception() is not None or not done.result():
                self._mailbox.put_nowait(_Internal("interruption_submit_failed", {"epoch": epoch}))

        task.add_done_callback(settle_control)
        return True

    async def _cancel_active_response(
        self,
        active_task: asyncio.Task[None] | None,
        *,
        reason: str,
        notify: bool = True,
        preserve_request: bool = False,
    ) -> bool:
        session = self.session
        self._resuming_playback_for = None
        if self._deferred_silence is not None and self._deferred_silence.playback_backpressured:
            self._deferred_silence = None
        has_running_task = active_task is not None and not active_task.done()
        old_request_id = session.active_request_id
        draining_ids = [
            request_id for request_id in session.draining_request_ids() if request_id and request_id != old_request_id
        ]
        if not has_running_task and old_request_id is None and session.active_response_id is None and not draining_ids:
            return False

        old_epoch = session.epoch
        old_response_id = session.active_response_id
        if old_response_id is None and helpers.assistant_playback_active(session):
            # Generation can end before the retained request or its playback.
            old_response_id = session.last_response_id
        committed_ms = session.playback.committed_ms
        audio_started = session.playback.generated_ms > 0 or session.playback.sent_ms > 0
        # Cancelling the reply clears the concurrent-turn release.
        self.run.concurrent_turn_requests_released = False
        # The model is no longer filling the call this cancel tears down, so
        # client frames are appended again instead of dropped.
        self.run.fast_path_active = False
        self.run.fast_path_dropped_frames = 0
        should_commit = self.model.should_commit_response_to_history(session, old_response_id)
        # The terminating funnel owns the scope's status; ``barge_in`` then finds
        # no open scope to seal.
        if self.run.closing:
            seal_status = STATUS_TRUNCATED_CLOSE
        else:
            seal_status = session.capture_epoch_cause or STATUS_TRUNCATED_INTERRUPTION
        session.capture_epoch_cause = None
        committed_message = session.end_response(
            commit_text=should_commit,
            playback_commit_policy=DuplexPlaybackCommitPolicy.ACK_ONLY.value,
            preserve_request=preserve_request,
            seal_status=seal_status,
        )
        committed = committed_message is not None
        if old_response_id is not None:
            item_id = f"item_{old_response_id}"
            if committed_message is not None:
                session.register_history_item(item_id, committed_message)
            elif should_commit and committed_ms > 0 and not session.playback_ack_is_too_late(old_response_id, item_id):
                committed = session.truncate_history_item(item_id, audio_end_ms=committed_ms)
            if should_commit:
                committed = (
                    session.finalize_response_playback(
                        old_response_id, require_audio_complete=self.ctx.history_calibration is not None
                    )
                    or committed
                )
        session.release_zero_audio_response(old_response_id)
        # Settle once, after every history write. A new user input may prevent
        # end_response from committing while the reserved older item still can.
        # Cancelling before audio starts releases the tool pair for a retry.
        settle_response_runtime(
            self.plugin,
            session,
            committed=committed,
            response_id=old_response_id,
            release_owner=not committed and committed_ms == 0 and not audio_started,
        )
        if preserve_request:
            old_playback = session.playback.as_dict()
            session.clear_playback_cursor()
            self.emit(
                {
                    "type": "audio.cancelled",
                    "session_id": session.session_id,
                    "response_id": old_response_id,
                    "reason": reason,
                    "cancelled_epoch": old_epoch,
                    "epoch": old_epoch,
                    "committed_ms": committed_ms,
                    "playback": old_playback,
                }
            )
            return True
        draining_cancels: list[tuple[str, int, dict[str, int]]] = []
        seen_responses: set[str] = set()
        if isinstance(old_response_id, str) and old_response_id:
            seen_responses.add(old_response_id)
        for request_id in draining_ids:
            response_id = session.response_id_for_request(request_id)
            if not isinstance(response_id, str) or not response_id or response_id in seen_responses:
                continue
            seen_responses.add(response_id)
            playback = session.playback_for_response(response_id).as_dict()
            draining_cancels.append((response_id, int(playback.get("committed_ms") or 0), playback))
        # The epoch bump is the atomic part: from here on every model output
        # and append of the old epoch is dropped by the stale-epoch filter in
        # ``emit`` / the append tail, whatever the awaits below interleave with.
        # ``cancel_fence`` only drops the fence being cancelled, and that is
        # what tells the orchestrator to cleanup(abort=True). Releasing those
        # ids here first leaves the stage request in ``request_states``.
        # Draining output stages sit on an older turn fence, so drop only those.
        abort_ids = [request_id for request_id in (old_request_id, *draining_ids) if request_id]
        cancelled_ids = set(session.resource_request_ids(session.fence))
        older_abort_ids = [request_id for request_id in abort_ids if request_id not in cancelled_ids]
        if older_abort_ids:
            session.release_resources_for_request_ids(older_abort_ids)
        if self.run.closing and session.actions is not None and session.actions.has_open_scope:
            session.actions.seal_for_close()
        new_epoch, old_playback, retired = self._advance_epoch()
        self.manager.invalidate_output(session.session_id, old_response_id, through_epoch=old_epoch)
        for response_id, _, _ in draining_cancels:
            self.manager.invalidate_output(session.session_id, response_id, through_epoch=old_epoch)
        if old_request_id is not None:
            # Release projector/parser cursors so cancelled epochs do not
            # accumulate until the whole session closes.
            self.plugin.data_plane.close_stream(old_request_id)
        for request_id in draining_ids:
            self.plugin.data_plane.close_stream(request_id)
        session.clear_draining_requests()
        for response_id, _, _ in draining_cancels:
            if session.finalize_response_playback(
                response_id, require_audio_complete=self.ctx.history_calibration is not None
            ):
                self._settle_stored_answer(response_id)
        if abort_ids:
            await self._abort_request_background(abort_ids, notify=notify)
        if has_running_task and active_task is not None:
            active_task.cancel()
            try:
                await asyncio.wait_for(asyncio.gather(active_task, return_exceptions=True), timeout=0.25)
            # asyncio.TimeoutError is not the builtin TimeoutError before Python 3.11.
            except (TimeoutError, asyncio.TimeoutError):
                pass
        if notify and retired:
            self.emit(
                {
                    "type": "audio.cancelled",
                    "session_id": session.session_id,
                    "response_id": old_response_id,
                    "reason": reason,
                    "cancelled_epoch": old_epoch,
                    "epoch": new_epoch,
                    "committed_ms": committed_ms,
                    "playback": old_playback,
                }
            )
            for response_id, drain_committed_ms, drain_playback in draining_cancels:
                self.emit(
                    {
                        "type": "audio.cancelled",
                        "session_id": session.session_id,
                        "response_id": response_id,
                        "reason": reason,
                        "cancelled_epoch": old_epoch,
                        "epoch": new_epoch,
                        "committed_ms": drain_committed_ms,
                        "playback": drain_playback,
                    }
                )
        return True

    async def _abort_request_background(self, request_ids: list[str], *, notify: bool) -> None:
        try:
            await self.stage_port.abort_requests(request_ids)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("Failed to abort duplex request %s: %s", request_ids, exc)
            if notify and self.session.state != DuplexSessionState.CLOSED:
                self.model.send_runtime_error("runtime_abort_failed", exc)

    def _cancel_pending_input(self, *, reason: str) -> None:
        session = self.session
        cancelled = session.cancel_pending_input()
        _, _, retired = self._advance_epoch()
        if not retired:
            return
        self.emit(
            {
                "type": "input.cancelled",
                "session_id": session.session_id,
                "reason": reason,
                "epoch": session.epoch,
                "cancelled": cancelled,
            }
        )

    # ------------------------------------------------------------------ #
    # Commit / response.create                                           #
    # ------------------------------------------------------------------ #

    def _apply_response_create_options(self, response_payload: dict[str, object]) -> DuplexConfigError | None:
        session = self.session
        try:
            options = ResponseCreateOptions.from_realtime(
                response_payload,
                private_runtime_config_keys=self.plugin.private_runtime_config_keys,
                capabilities=session.capabilities,
            )
        except DuplexConfigError as exc:
            return exc
        try:
            session.reserve_response_options(options)
        except DuplexConfigError as exc:
            return exc
        except RuntimeError as exc:
            return DuplexConfigError(str(exc), code="response_already_active")
        return None

    def _reserve_commit(self, event: dict[str, object]) -> PcmAppendReservation:
        buffer = self.model_state.audio_buffer
        prepare = buffer.prepare_observation if event.get("is_speech") is False else buffer.prepare_commit
        return prepare(operation_id=uuid.uuid4().hex, chunk_period_ms=self.session.capabilities.chunk_period_ms or 1000)

    def _reserve_commit_prefixes(self) -> list[PcmAppendReservation]:
        """Reserve every non-terminal unit a commit must keep separate."""
        reserved: list[PcmAppendReservation] = []
        while True:
            reservation = self.model_state.audio_buffer.prepare_commit_prefix(
                operation_id=uuid.uuid4().hex,
                chunk_period_ms=self.session.capabilities.chunk_period_ms or 1000,
            )
            if reservation is None:
                return reserved
            reserved.append(reservation)

    def _rollback_commit_reservations(
        self,
        prefixes: list[PcmAppendReservation],
        terminal: PcmAppendReservation,
    ) -> None:
        """Put a deferred commit back. The first prefix rolls later reservations back too."""
        if prefixes:
            prefixes[0].rollback()
            return
        terminal.rollback()

    def _hold_commit_prefixes(
        self,
        prefixes: list[PcmAppendReservation],
        terminal_payload: dict[str, object] | None,
    ) -> bool:
        """Queue a commit's prefixes, in wire order, ahead of its terminal payload.

        A turn still retained from an earlier commit is queued first when this
        commit has its own prefixes, or when that retained payload is a VISION
        unit the model replays separately. A model can also preserve a retained
        audio prefix to keep frames on their own PCM units. Merging into the
        terminal would reorder or collapse separate units. A single-terminal
        model coalesces retained camera frames into the newer terminal, so a
        promotion queued for the old payload no longer matches. A vision-only
        terminal still merges into retained
        speech, which keeps that speech's transcript owner and accumulates
        the frames. Returns False if the model state cannot hold prefixes;
        the caller then rolls the commit back.
        """
        model_state = self.model_state
        held = getattr(model_state, "commit_prefix_payloads", None)
        if held is None:
            return not prefixes
        retained = model_state.committed_audio_payload
        replay_vision = (
            retained is not None
            and _is_vision_unit(retained)
            and model_state.audio_buffer.retains_separate_vision_units()
        )
        prefix_bytes = getattr(model_state, "commit_prefix_reserved_bytes", None)
        audio_prefix = None
        if (
            terminal_payload is not None
            and retained is not None
            and model_state.mergeable_committed_audio() is not None
        ):
            audio_prefix = model_state.audio_buffer.retained_audio_prefix(
                retained, terminal_payload, has_prefixes=bool(prefixes)
            )
        if retained is not None and terminal_payload is not None and (prefixes or replay_vision or audio_prefix):
            held.append({**(audio_prefix or retained), "force_listen": True})
            if isinstance(prefix_bytes, list):
                if audio_prefix is not None:
                    prefix_bytes.append(model_state.committed_audio_reserved_bytes)
                    model_state.committed_audio_reserved_bytes = 0
                else:
                    prefix_bytes.append(0)
            model_state.committed_audio_payload = None
        for reservation in prefixes:
            assert reservation.payload is not None
            held.append({**reservation.payload, "force_listen": True})
            reservation.commit()
            if isinstance(prefix_bytes, list):
                # The payload stays retained until submit or discard. Releasing
                # here would let another frame in under the pending-byte limit.
                prefix_bytes.append(reservation.byte_count)
            else:
                self.session.release_input_bytes(reservation.byte_count)
        return True

    async def _submit_held_commit_prefixes(self, *, event_id: object = None) -> bool:
        """Submit held listen-only units before the terminal payload that follows them."""
        held = getattr(self.model_state, "commit_prefix_payloads", None)
        prefix_bytes = getattr(self.model_state, "commit_prefix_reserved_bytes", None)
        while held:
            await self._start_append(held[0], final=False)
            if not await self._wait_for_append_tail():
                self._emit_error(
                    "commit_aborted",
                    "the commit was not applied because an input prefix failed",
                    event_id=event_id,
                )
                return False
            held.pop(0)
            if prefix_bytes:
                self.session.release_input_bytes(prefix_bytes.pop(0))
        return True

    async def _flush_and_submit_committed_turn(
        self,
        event: dict[str, object],
        *,
        event_type: str,
        realtime_item_id: object,
        should_create_response: bool,
    ) -> bool:
        """Flush the buffered turn and submit it, with no response yet running.

        Returns whether the turn was flushed. An empty buffer falls through to
        the bare acknowledgement at the end of ``_on_commit``.
        """
        session = self.session
        model_state = self.model_state
        is_commit = event_type in {"input.commit", "input_audio_buffer.commit"}
        prefix_reservations = self._reserve_commit_prefixes() if is_commit else []
        commit_reservation = self._reserve_commit(event) if is_commit else None
        if commit_reservation is not None:
            if not self._hold_commit_prefixes(prefix_reservations, commit_reservation.payload):
                self._rollback_commit_reservations(prefix_reservations, commit_reservation)
                return False
            if not await self._submit_held_commit_prefixes(event_id=event.get("realtime_event_id")):
                commit_reservation.rollback()
                self._discard_aborted_commit_item(realtime_item_id)
                return True
        flushed_buffer_reserved_bytes = model_state.audio_buffer.pending_byte_count if commit_reservation is None else 0
        flushed = (
            commit_reservation.payload
            if commit_reservation is not None
            else model_state.audio_buffer.flush(chunk_period_ms=session.capabilities.chunk_period_ms or 1000)
        )
        if flushed is not None and isinstance(realtime_item_id, str) and realtime_item_id:
            # Stamp before merge. The merger reads this id to keep each commit's
            # owner; assigning it afterwards drops segments and replaces a
            # retained speech owner with a later camera item.
            flushed = {**flushed, "realtime_item_id": realtime_item_id}
        prior_committed = model_state.mergeable_committed_audio()
        if prior_committed is not None:
            if flushed is not None:
                flushed = overlap_policy.merge_audio_payloads(prior_committed, flushed)
            else:
                flushed = prior_committed
        if commit_reservation is not None:
            commit_reservation.commit()
        if flushed is None:
            # Non-speech residual: prepare_commit refused a Stage0 unit. Clear
            # the PCM and its byte reservation so silence does not leak into
            # the next turn (MiniCPM-o / auto-response silent commit).
            if event_type in {"input.commit", "input_audio_buffer.commit"} and not model_state.speech_since_commit:
                pending_bytes = model_state.audio_buffer.pending_byte_count
                model_state.audio_buffer.clear()
                self._last_speech_input_event_id = None
                if pending_bytes:
                    session.release_input_bytes(pending_bytes)
                model_state.input_since_commit = False
            return False
        self.memory.note_committed_input(flushed)
        if overlap_policy.should_force_listen_for_short_commit(self.session, event, flushed):
            flushed = dict(flushed)
            flushed["force_listen"] = True
        model_state.input_since_commit = False
        committed = helpers.commit_audio_input(
            session,
            realtime_item_id=realtime_item_id,
            transcript=event.get("transcript"),
        )
        self.emit(
            helpers.audio_committed_payload(
                session,
                committed=committed,
                realtime_item_id=realtime_item_id,
                transcript=event.get("transcript"),
                submitted_payload=flushed if should_create_response else None,
                realtime_event_id=event.get("realtime_event_id"),
                input_event_id=self._take_speech_input_event_id(event),
            )
        )
        operation_id = commit_reservation.operation_id if commit_reservation is not None else uuid.uuid4().hex
        reserved_bytes = (
            commit_reservation.byte_count if commit_reservation is not None else flushed_buffer_reserved_bytes
        )
        if self._input_clock is not None and model_state.committed_audio_payload is not None:
            # A deferred turn merged into this commit is submitted with it.
            self._input_clock.rekey_placeholder(model_state.committed_audio_operation_id, operation_id)
        model_state.retain_committed_audio(flushed, operation_id=operation_id, reserved_bytes=reserved_bytes)
        if should_create_response:
            await self._start_append(
                flushed,
                final=True,
                precreate_response=True,
                operation_id=model_state.committed_audio_operation_id,
                retained_committed_payload=flushed,
            )
        else:
            model_state.deferred_response_create = False
        return True

    async def _start_response_from_committed_audio(self, *, event_id: object = None) -> None:
        """Answer a client ``response.create``.

        A turn starts from committed input. Audio is the usual kind, but the
        Realtime protocol also lets a client build the turn out of
        ``conversation.item.create`` and ask for a response with no audio at
        all; those items are input too. A model-native session still generates
        per audio unit, so an item-only turn is primed with the model's own
        silence unit -- the one continuations already use -- rather than with
        anything this layer invents.

        Refused only when nothing is waiting, or a response is already running,
        rather than silently producing an empty turn; the error carries the
        ``event_id`` of the client's ``response.create``.
        """
        session = self.session
        model_state = self.model_state
        # A listen stream can still hold the data-plane claim with nothing
        # committed -- in a native session that claim survives its input on
        # purpose (model_channel deliberately keeps the stream bound for the
        # next turn). Neither guard here looks at it: ``response_in_progress``
        # only reports an active response, unplayed assistant audio, a live
        # response task or a response-bound append, and ``append_tasks`` only
        # tracks appends. Counting the surviving claim as pending work would
        # strand the create forever -- no later append releases it once the
        # input has stopped, and the client only finds out when its drain
        # times out -- so a create that finds nothing else in flight falls
        # through to the nothing-to-answer refusals below, which answer it
        # immediately. Only a turn that still owns the model reaches the
        # response_already_active branch.
        if helpers.response_in_progress(self.session, self.tasks) or self.tasks.append_tasks:
            if session.active_response_id is None and (
                session.active_request_id is not None or self.tasks.append_tasks
            ):
                # An append is in flight: its terminal append follows in the
                # same wire order and carries the turn this create asks for.
                return
            self._emit_error(
                "response_already_active",
                "response.create cannot start while another response is active.",
                event_id=event_id,
            )
            session.discard_response_options()
            return
        if model_state.committed_audio_payload is not None:
            committed_payload = model_state.committed_audio_payload
            if not await self._submit_held_commit_prefixes():
                return
            operation_id = model_state.committed_audio_operation_id
            if operation_id is None:
                operation_id = uuid.uuid4().hex
                model_state.committed_audio_operation_id = operation_id
            unanswered_source_ids = session.pending_user_source_ids()
            session.reset_unanswered_user_items()
            await self._start_append(
                committed_payload,
                final=True,
                precreate_response=True,
                operation_id=operation_id,
                retained_committed_payload=committed_payload,
                unanswered_source_ids=unanswered_source_ids,
            )
            return
        if session.unanswered_user_items() and session.capabilities.supports_text_only_turn:
            unanswered_source_ids = session.pending_user_source_ids()
            session.reset_unanswered_user_items()
            await self._start_append(
                {"type": "conversation"},
                final=True,
                precreate_response=True,
                unanswered_source_ids=unanswered_source_ids,
            )
            return
        if (
            session.capabilities.supports_text_only_turn
            or session.capabilities.function_call_output_continuation == "client_response_create"
        ):
            runtime = session.runtime_config
            updated = self.plugin.prune_tool_followups(runtime, history_source_ids=session.history_source_ids)
            if updated is not None:
                session.replace_runtime_config(updated)
                runtime = updated
            if self.plugin.has_pending_tool_followup(runtime):
                await self._start_append({"type": "conversation"}, final=True, precreate_response=True)
                return
        if session.unanswered_user_items():
            # Conversation items are context, not a turn. A model-native model
            # decides to speak from the audio it hears, and there is no audio
            # here: opening a response anyway produces one the model never
            # fills, which the caller only discovers when the session idles
            # out. Text reaches such a model through the seeded opening turn
            # (``DuplexSessionConfig.initial_user_text``) instead.
            self._emit_error(
                "text_only_turn_unsupported",
                "This duplex model answers speech input only. Seed the session with "
                "initial_user_text to ask it in text."
                if session.capabilities.supports_chat_completions
                else "This duplex model answers speech input only.",
                event_id=event_id,
            )
            session.reset_unanswered_user_items()
            session.discard_response_options()
            return
        self._emit_error(
            "response_create_without_input",
            "Duplex response.create requires committed audio to answer.",
            event_id=event_id,
        )
        session.discard_response_options()

    def _discard_short_overlap_ack(self, *, realtime_item_id: object, event_id: object) -> None:
        """Drop a sub-threshold interjection made while the model is speaking.

        Too short to be a turn, so it neither interrupts the response nor
        becomes one: the buffered audio is discarded and the turn stays with
        the model.
        """
        session = self.session
        input_event_id = self._last_speech_input_event_id
        self._discard_buffered_input()
        self._emit_events(discard_pending_input_audio(self._require_projector(), session.overlap_speech_ms))
        self.emit(
            {
                "type": "input.committed",
                "session_id": session.session_id,
                "turn_id": session.turn_id,
                "epoch": session.epoch,
                "empty": True,
                "is_speech": False,
                "overlap_ack": True,
                **({"input_event_id": input_event_id} if input_event_id else {}),
                "no_response": True,
                "realtime_item_id": realtime_item_id,
                "realtime_event_id": event_id,
            }
        )
        session.reset_overlap_speech()
        # The cleared committed audio may have been a turn deferred behind the response.
        self._release_dropped_deferred_turn("short_overlap_discarded")
        session.discard_response_options()

    def _defer_commit_behind_active_response(
        self,
        event: dict[str, object],
        *,
        realtime_item_id: object,
        should_create_response: bool,
        precreate_response_requested: bool,
        video_only: bool = False,
    ) -> bool:
        """Retain a commit that arrived while a response is still running.

        The audio is kept so the turn is not lost, and the response it should
        start is remembered; ``_maybe_promote_deferred_overlap`` replays it once
        the active response ends. Returns whether the commit was deferred --
        an empty buffer has nothing to retain and falls through.
        """
        session = self.session
        model_state = self.model_state
        prefix_reservations = self._reserve_commit_prefixes()
        commit_reservation = self._reserve_commit(event)
        deferred_payload = commit_reservation.payload
        if deferred_payload is None:
            if prefix_reservations:
                self._rollback_commit_reservations(prefix_reservations, commit_reservation)
            else:
                commit_reservation.commit()
            return False
        if (video_only and (not deferred_payload.get("video_frames") or deferred_payload.get("audio"))) or (
            not self._hold_commit_prefixes(prefix_reservations, deferred_payload)
        ):
            self._rollback_commit_reservations(prefix_reservations, commit_reservation)
            return False
        if isinstance(realtime_item_id, str) and realtime_item_id:
            deferred_payload = {**deferred_payload, "realtime_item_id": realtime_item_id}
        self.memory.note_committed_input(deferred_payload)
        retained_payload: dict[str, object]
        prior_committed = model_state.mergeable_committed_audio()
        if prior_committed is not None:
            retained_payload = overlap_policy.merge_audio_payloads(
                prior_committed,
                deferred_payload,
            )
        else:
            retained_payload = deferred_payload
        model_state.retain_committed_audio(
            retained_payload,
            operation_id=commit_reservation.operation_id,
            reserved_bytes=commit_reservation.byte_count,
        )
        commit_reservation.commit()
        model_state.deferred_response_create = should_create_response
        model_state.deferred_precreate_response = precreate_response_requested
        model_state.input_since_commit = False
        model_state.speech_since_commit = False
        committed = helpers.commit_audio_input(
            session,
            realtime_item_id=realtime_item_id,
            transcript=event.get("transcript"),
        )
        committed_payload = helpers.audio_committed_payload(
            session,
            committed=committed,
            realtime_item_id=realtime_item_id,
            transcript=event.get("transcript"),
            realtime_event_id=event.get("realtime_event_id"),
            input_event_id=self._take_speech_input_event_id(event),
        )
        committed_payload["overlap_deferred"] = True
        committed_payload["response_create_deferred"] = should_create_response
        self.emit(committed_payload)
        clock = self._input_clock
        if clock is not None and should_create_response:
            # The turn is submitted once the active response ends; its
            # acknowledgement still waits for it.
            clock.reserve_unit(model_state.committed_audio_operation_id)
            self._arm_input_clock_timer()
        return True

    async def _commit_and_start_auto_response(
        self, event: dict[str, object], *, realtime_item_id: object, precreate_response: bool = False
    ) -> None:
        """Commit the buffered turn and submit it, letting the model answer it.

        ``precreate_response`` honors an explicit ``response_create`` on the
        commit -- but only for a model-native session whose model can decide
        per unit to keep listening and thereby strand the final user turn;
        then the forced answer opens its response immediately instead of
        waiting for the model's own speak decision (or for the client's
        ``response.create`` re-ask). A session without model-native turn policy
        (e.g. AURA) keeps opening its responses on model output, and while
        another response is still running the flag is dropped as well:
        binding this turn onto the active response would misattribute the
        in-flight answer. In both skipped cases the retained committed input
        keeps the client's re-ask armed.
        """
        session = self.session
        model_state = self.model_state
        prefix_reservations = self._reserve_commit_prefixes()
        commit_reservation = self._reserve_commit(event)
        if not self._hold_commit_prefixes(prefix_reservations, commit_reservation.payload):
            self._rollback_commit_reservations(prefix_reservations, commit_reservation)
            return
        if not await self._submit_held_commit_prefixes(event_id=event.get("realtime_event_id")):
            commit_reservation.rollback()
            self._discard_aborted_commit_item(realtime_item_id)
            return
        final_payload = commit_reservation.payload
        if final_payload is not None and isinstance(realtime_item_id, str) and realtime_item_id:
            # Stamp before merge, same as the deferred commit path. A copy made
            # after merge would replace the retained owner.
            final_payload = {**final_payload, "realtime_item_id": realtime_item_id}
        prior_committed = model_state.mergeable_committed_audio()
        if prior_committed is not None:
            if final_payload is not None:
                final_payload = overlap_policy.merge_audio_payloads(prior_committed, final_payload)
            else:
                final_payload = prior_committed
        commit_reservation.commit()
        if final_payload is not None:
            model_state.retain_committed_audio(
                final_payload,
                operation_id=commit_reservation.operation_id,
                reserved_bytes=commit_reservation.byte_count,
            )
        model_state.deferred_response_create = False
        model_state.input_since_commit = False
        model_state.speech_since_commit = False
        data_plane_turn_id = session.turn_id
        committed = helpers.commit_audio_input(
            session,
            realtime_item_id=realtime_item_id,
            transcript=event.get("transcript"),
            turn_id=data_plane_turn_id,
        )
        self.emit(
            helpers.audio_committed_payload(
                session,
                committed=committed,
                realtime_item_id=realtime_item_id,
                transcript=event.get("transcript"),
                submitted_payload=final_payload,
                realtime_event_id=event.get("realtime_event_id"),
                input_event_id=self._take_speech_input_event_id(event),
            )
        )
        if final_payload is not None:
            await self._start_append(
                {**final_payload, "duplex_turn_id": data_plane_turn_id},
                final=True,
                precreate_response=(
                    precreate_response
                    and session.capabilities.supports_model_native_turn_policy
                    and session.active_response_id is None
                ),
                operation_id=commit_reservation.operation_id,
                retained_committed_payload=final_payload,
            )

    def _commit_silent_input(self, *, event_id: str | None = None) -> None:
        """Commit a turn the client itself marked as silence: drop it and keep listening."""
        self._discard_buffered_input()
        self._acknowledge_empty_commit(event_id=event_id)
        self._emit_silence_or_noise_listen()

    def _acknowledge_empty_commit(self, *, event_id: object, item_id: object = None) -> None:
        session = self.session
        self.emit(
            {
                "type": "input.committed",
                "session_id": session.session_id,
                "turn_id": session.turn_id,
                "epoch": session.epoch,
                "empty": True,
                "is_speech": False,
                "no_response": True,
                **({"realtime_event_id": event_id} if event_id is not None else {}),
                **({"realtime_item_id": item_id} if item_id is not None else {}),
            }
        )

    async def _on_commit(self, event: dict[str, object]) -> None:
        session = self.session
        model_state = self.model_state
        event_type = str(event.get("type"))
        realtime_item_id = event.get("realtime_item_id")
        realtime_validated_audio_commit = (
            event_type == "input_audio_buffer.commit" and isinstance(realtime_item_id, str) and bool(realtime_item_id)
        )
        if event_type in {"input.commit", "input_audio_buffer.commit"} and not await self._wait_for_append_tail():
            # resolve_commit has already applied this commit's side effects
            # (speech_stopped emitted, input flags cleared), so returning
            # silently leaves the client with those effects, no
            # input_audio_buffer.committed and no error. The session.update
            # path says so explicitly; this one now does too.
            self._discard_aborted_commit_item(realtime_item_id)
            self._emit_error(
                "commit_aborted",
                "the commit was not applied because the preceding append failed",
                event_id=event.get("realtime_event_id"),
            )
            return
        should_create_response = (
            event_type == "response.create"
            or bool(event.get("response_create", event_type == "input.commit"))
            or (event_type == "input_audio_buffer.commit" and self._session_auto_responds())
        )
        # Pure silence with nothing buffered: drop and keep listening.
        # Pending silent+video (or an explicit create_response) must flush.
        if event_type == "input_audio_buffer.commit" and event.get("is_speech") is False:
            if self.control.vad_turn_in_progress():
                self._acknowledge_empty_commit(event_id=event.get("realtime_event_id"), item_id=realtime_item_id)
                return
            has_pending_turn = (
                model_state.input_since_commit
                or model_state.audio_buffer.has_pending()
                or model_state.committed_audio_payload is not None
            )
            if not has_pending_turn:
                event_id = event.get("realtime_event_id")
                self._commit_silent_input(event_id=event_id if isinstance(event_id, str) else None)
                return
        precreate_response_requested = event_type == "response.create" or bool(
            event.get("response_create", event_type == "input.commit")
        )
        if event_type == "response.create":
            response_payload = event.get("response")
            if isinstance(response_payload, dict):
                response_options_error = self._apply_response_create_options(response_payload)
                if response_options_error is not None:
                    self._emit_error(
                        response_options_error.code,
                        str(response_options_error),
                        event_id=event.get("realtime_event_id"),
                    )
                    return
        if event_type == "input_audio_buffer.commit":
            has_pending_audio = (
                model_state.input_since_commit
                or model_state.audio_buffer.has_pending()
                or model_state.committed_audio_payload is not None
                or realtime_validated_audio_commit
            )
            if not has_pending_audio and not self.tasks.append_tasks and self.run.stream_request_id is None:
                self._emit_error(
                    "input_audio_buffer_empty", "input_audio_buffer.commit requires a non-empty input audio buffer."
                )
                return
            commit_action = decide_commit_action(
                CommitSnapshot(
                    auto_responds=self._session_auto_responds(),
                    speech_since_commit=model_state.speech_since_commit,
                    active_response_id=session.active_response_id,
                    overlap_speech_ms=session.overlap_speech_ms,
                    response_in_progress=helpers.response_in_progress(self.session, self.tasks),
                    playback_active=helpers.assistant_playback_active(self.session),
                )
            )
            if commit_action is CommitAction.DEFER_ACTIVE_RESPONSE:
                if not helpers.next_commit_allowed(
                    self.session,
                    self.tasks,
                    concurrent_turn_requests_released=self.run.concurrent_turn_requests_released,
                ):
                    if (
                        session.config.overlap_policy != DuplexOverlapPolicy.LISTEN_ONLY.value
                        and session.overlap_speech_ms <= session.config.overlap_short_ack_ms
                    ):
                        self._discard_short_overlap_ack(
                            realtime_item_id=realtime_item_id, event_id=event.get("realtime_event_id")
                        )
                        return

                    if self._defer_commit_behind_active_response(
                        event,
                        realtime_item_id=realtime_item_id,
                        should_create_response=should_create_response,
                        precreate_response_requested=precreate_response_requested,
                    ):
                        return
            if commit_action is CommitAction.START_AUTO_RESPONSE:
                await self._commit_and_start_auto_response(
                    event,
                    realtime_item_id=realtime_item_id,
                    precreate_response=precreate_response_requested,
                )
                return
        if event_type == "response.create":
            if session.unanswered_user_items() or model_state.committed_audio_payload is not None:
                self.memory.note_committed_input(event, has_new_user_input=True)
            await self._start_response_from_committed_audio(event_id=event.get("realtime_event_id"))
            return
        next_commit_allowed = helpers.next_commit_allowed(
            self.session,
            self.tasks,
            concurrent_turn_requests_released=self.run.concurrent_turn_requests_released,
        )
        if next_commit_allowed and await self._flush_and_submit_committed_turn(
            event,
            event_type=event_type,
            realtime_item_id=realtime_item_id,
            should_create_response=should_create_response,
        ):
            return
        # A video-only commit also owns a pending turn, even though it has no
        # overlapping speech. Keep it for the existing terminal-event promotion
        # path while a response is still running, including native resumable
        # requests: their next unit must wait for the current response too.
        if (
            not next_commit_allowed
            and session.capabilities.allows_video_without_audio()
            and not session.capabilities.supports_concurrent_turn_requests
            and self._defer_commit_behind_active_response(
                event,
                realtime_item_id=realtime_item_id,
                should_create_response=should_create_response,
                precreate_response_requested=precreate_response_requested,
                video_only=True,
            )
        ):
            return
        # Nothing flushed (or a response is still in progress without
        # concurrent-turn release): acknowledge without starting a new response.
        had_uncommitted_audio = (
            model_state.input_since_commit
            or model_state.audio_buffer.has_pending()
            or model_state.committed_audio_payload is not None
            or realtime_validated_audio_commit
        )
        if event_type in {"input_audio_buffer.commit", "input.commit"}:
            model_state.input_since_commit = False
            model_state.speech_since_commit = False
        committed = (
            helpers.commit_audio_input(
                session,
                realtime_item_id=realtime_item_id,
                transcript=event.get("transcript"),
            )
            if had_uncommitted_audio
            else None
        )
        self.emit(
            helpers.audio_committed_payload(
                session,
                committed=committed,
                realtime_item_id=realtime_item_id,
                transcript=event.get("transcript"),
                realtime_event_id=event.get("realtime_event_id"),
                input_event_id=self._take_speech_input_event_id(event),
            )
        )

    # ------------------------------------------------------------------ #
    # playback.ack (moved from OmniDuplexSessionHandler)                 #
    # ------------------------------------------------------------------ #


__all__ = ["DuplexSessionRunner"]

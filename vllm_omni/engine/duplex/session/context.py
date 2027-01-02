# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Shared state for :class:`DuplexSessionRunner` and its components.

The runner is a state machine that several components read and write. Splitting
it into modules only helps if the shared part stops being implicit: a component
holding a back-reference to the runner is a mixin with extra steps, and one
holding its own copy of a flag diverges from the others.

So the mutable part is named. ``DuplexRunState`` is the small set of flags that
more than one component touches -- ``grep "\\.run\\."`` finds every mutation --
and ``DuplexSessionContext`` is the read-mostly collaborator bundle everything
is constructed with. Anything a component needs from the runner that is neither
of those is infrastructure, and goes through :class:`RunnerServices`.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, TypeVar

from vllm_omni.protocol.duplex import PCM16InputStream

if TYPE_CHECKING:
    from vllm.outputs import RequestOutput

    from vllm_omni.engine.duplex.contracts import (
        DuplexOutputContext,
        DuplexOutputDecision,
        DuplexStagePort,
    )
    from vllm_omni.engine.duplex.plugin import DuplexModelPlugin, DuplexModelSessionState
    from vllm_omni.engine.duplex.session.engine_session import DuplexEngineSession
    from vllm_omni.engine.duplex.session.history_calibration import HistoryCalibration
    from vllm_omni.engine.duplex.session.manager import DuplexSessionManager
    from vllm_omni.engine.duplex.session.tool_calls import ToolCallLedger
    from vllm_omni.metrics.stats import StageRequestStats

_OffloadT = TypeVar("_OffloadT")


@dataclass(slots=True)
class SubmittedUnitAudioSpan:
    """Per-unit submission and audio playback window for resident KV rollback."""

    epoch: int
    seq: int
    turn_id: int
    silence_continuation: bool = False
    stage0_decided: str | None = None
    audio_start_ms: int | None = None
    audio_completed: bool = False
    audio_end_ms: int | None = None


@dataclass(frozen=True, slots=True)
class InterruptionPlaybackSnapshot:
    """Playback truth captured before response cancellation clears the active cursor."""

    epoch: int
    active_turn: int
    ack_received: bool
    acked_ms: int
    playback_owner_turn: int | None

    def heard(self, turn_id: int, audio_start_ms: int | None) -> bool:
        return audio_start_ms is not None and (
            not self.ack_received or (turn_id == self.playback_owner_turn and audio_start_ms < self.acked_ms)
        )


@dataclass(slots=True)
class DuplexRunState:
    """Mutable per-run flags shared by the runner and its components.

    Every field here is written by one component and read by another; that is
    the criterion for being in this object rather than private to a component.

    ``input_stream`` resamples the audio that goes into the model's input
    buffer. Whoever discards audio from that buffer resets it.
    """

    #: An irreversible close has begun: commands and control ops are refused.
    closing: bool = False
    #: A close is waiting for admitted audio to reach the action ledger. New
    #: commands are refused, but ``closing`` stays false so the mailbox keeps
    #: ingesting the stage outputs in flight.
    draining: bool = False
    #: ``session.closed`` / ``session.expired`` already left the runner.
    closed_emitted: bool = False
    #: The terminal event is deferred to the manager, which emits it after the
    #: stage cleanup so it also means "the admission slot is free again".
    closed_deferred: bool = False
    close_reason: str | None = None
    #: The model runtime reported a close; further data-plane work is pointless.
    runtime_closed: bool = False
    #: Request id of the resumable data-plane stream currently bound to the session.
    stream_request_id: str | None = None
    #: Suppress output until the ordered resident interruption reaches Stage 0.
    pending_interruptions: int = 0
    #: Late downstream output from these model turns must not reopen a reply.
    interrupted_through_turn: tuple[int, int] | None = None
    #: Model-confirmed (epoch, turn) allowed to continue past incomplete PCM.
    partial_input_continuation_turn: tuple[int, int] | None = None
    #: Plugin signaled that the next user commit may start while the current
    #: assistant audio is still draining. Cleared on barge-in/cancel, or when
    #: the next ephemeral turn begins. Orthogonal to barge-in (which cancels the reply).
    concurrent_turn_requests_released: bool = False
    #: The plugin wants the next silence append issued immediately instead of on
    #: the 80 ms pacing clock (for example while a model decodes a tool call).
    fast_path_active: bool = False
    #: Invalidate queued fast appends and dropping across session updates.
    fast_path_config_generation: int | None = None
    #: Client frames dropped because the model was on the fast path.
    fast_path_dropped_frames: int = 0
    input_stream: PCM16InputStream = field(default_factory=PCM16InputStream)
    submitted_unit_ledger: list[SubmittedUnitAudioSpan] = field(default_factory=list)
    submitted_unit_ledger_generation: int = 0

    @property
    def interruption_pending(self) -> bool:
        return self.pending_interruptions > 0


class RunnerServices(Protocol):
    """The only things a component may ask the runner for.

    Scheduling and terminal bookkeeping stay in the runner; components do not
    acquire their own delivery queue or call-lifecycle authority.
    """

    def spawn(self, coro: Awaitable[None], *, name: str) -> None:
        """Run ``coro`` as a tracked background task on the session's loop."""
        ...

    async def offload(self, fn: Callable[..., _OffloadT], *args: object, **kwargs: object) -> _OffloadT:
        """Run a blocking call off the orchestrator loop."""
        ...

    def finalize_tool_call(self, call_id: str) -> bool:
        """Finalize terminal plugin bookkeeping before acknowledging a result."""
        ...


@dataclass(slots=True)
class DuplexSessionContext:
    """Collaborators one session's components are built with.

    Read-mostly: the session and the model state are mutated through their own
    APIs, not by rebinding these fields. The mutable flags live in ``run``.
    """

    session: DuplexEngineSession
    model_state: DuplexModelSessionState
    plugin: DuplexModelPlugin
    stage_port: DuplexStagePort
    manager: DuplexSessionManager
    tasks: DuplexSessionTasks
    run: DuplexRunState
    services: RunnerServices
    #: Admission authority for ``function_call_output`` items (see
    #: ``session.tool_calls``): the calls this session exposed and their one
    #: terminal state each.
    tool_calls: ToolCallLedger
    history_calibration: HistoryCalibration | None = None


# --------------------------------------------------------------------------- #
# Task bookkeeping                                                            #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class DuplexAppendTaskMeta:
    epoch: int
    final: bool
    response_bound: bool


@dataclass
class DuplexSessionTasks:
    """Tracked task handles of one session (append tail, active response, pending silence)."""

    append_tasks: dict[asyncio.Task[bool], DuplexAppendTaskMeta] = field(default_factory=dict)
    append_tail: asyncio.Task[bool] | None = None
    active_response_task: asyncio.Task[None] | None = None
    #: Appends the runner cancelled on purpose (a cancel, barge-in or close).
    #: The runner ends the response such an append precreated, so the append
    #: leaves it alone on its way out instead of failing it.
    runner_cancelled: set[asyncio.Task[bool]] = field(default_factory=set)

    def track_append_task(
        self,
        task: asyncio.Task[bool],
        *,
        epoch: int,
        final: bool,
        response_bound: bool,
    ) -> None:
        self.append_tasks[task] = DuplexAppendTaskMeta(epoch, final, response_bound)
        task.add_done_callback(self._forget_append_task)

    def _forget_append_task(self, task: asyncio.Task[bool]) -> None:
        self.append_tasks.pop(task, None)
        self.runner_cancelled.discard(task)

    def cancelled_by_runner(self, task: asyncio.Task[Any] | None) -> bool:
        """Whether ``task`` is an append the runner cancelled through ``cancel_append_tasks``."""
        return task is not None and task in self.runner_cancelled

    def has_response_bound_append_tasks(self) -> bool:
        # A finished task can remain tracked until its done callback runs.
        return any(meta.response_bound and not task.done() for task, meta in self.append_tasks.items())

    async def cancel_append_tasks(self, timeout_s: float = 0.25, *, response_bound_only: bool = False) -> bool:
        """Cancel the tracked appends; the caller owns their responses from here on.

        Every caller ends the active response itself right after (with the
        cancel status, or silently as part of a close), so the cancelled
        appends are told not to fail the response they precreated.
        """
        tasks = [task for task, meta in self.append_tasks.items() if not response_bound_only or meta.response_bound]
        if not tasks:
            return False
        cancelled_tail = self.append_tail if self.append_tail in tasks else None
        self.runner_cancelled.update(tasks)
        for task in tasks:
            task.cancel()
        try:
            await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout=timeout_s)
        # asyncio.TimeoutError is not the builtin TimeoutError before Python 3.11.
        except (TimeoutError, asyncio.TimeoutError):
            pass
        if cancelled_tail is not None and self.append_tail is cancelled_tail:
            self.append_tail = None
        return True


# --------------------------------------------------------------------------- #
# Stage output (the mailbox item the orchestrator hands the runner)           #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class CommittedInputContinuation:
    """Server-owned remainder of a batch, fenced to its original audio parts."""

    payload: dict[str, object]
    audio_parts: dict[str, dict[str, object] | None]


@dataclass(frozen=True, slots=True)
class StageOutput:
    """One stage result, queued for the session that owns the request.

    A capture step (``capture_only``) carries a step's action-capture payload
    and nothing else: no output, no decision, no projection.
    """

    stage_id: int
    output: RequestOutput | None
    metrics: StageRequestStats | None
    request_id: str
    context: DuplexOutputContext
    decision: DuplexOutputDecision | None
    input_transcript: str | None = None
    input_item_id: str | None = None
    project_output: bool = True
    capture_only: bool = False

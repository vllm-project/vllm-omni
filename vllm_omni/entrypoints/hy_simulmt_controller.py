# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bounded Hy-SimulMT execution against the session/backend contract.

One event-loop owner serializes input methods. ``emit`` must apply transport
backpressure: it is awaited within the running reservation, not scheduled as
an untracked task. No model, WebSocket, or metrics-export dependency lives here.
"""

import asyncio
import builtins
import logging
import math
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from time import monotonic
from uuid import uuid4

from vllm_omni.entrypoints.hy_simulmt import (
    Admission,
    Hypothesis,
    InferenceBackend,
    InferenceRequest,
    SessionPhase,
    StreamingConfig,
    StreamingSession,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ControllerEvent:
    request: InferenceRequest
    hypothesis: Hypothesis | None
    error: str | None
    queue_delay: float
    inference_time: float
    total_latency: float


@dataclass
class ControllerCounters:
    accepted: int = 0
    backpressured: int = 0
    coalesced: int = 0
    cancelled: int = 0
    stale_results: int = 0
    completed: int = 0
    errors: int = 0
    cancellation_errors: int = 0
    pending_high_water: int = 0


class StreamingSessionController:
    """Own audio, bounded request snapshots, context, and engine cancellation.

    Append returns partial admission (or None when no partial is due). Audio
    is accepted even when that best-effort partial is backpressured. Commit
    returns ACCEPTED or BACKPRESSURE; the latter changes no session state.
    Invalid input/lifecycle operations raise ValueError without consuming audio.
    """

    def __init__(
        self,
        config: StreamingConfig,
        backend: InferenceBackend,
        emit: Callable[[ControllerEvent], Awaitable[None]],
        *,
        max_context_chars: int = 16_384,
        worker_join_timeout_s: float = 5.0,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        if type(max_context_chars) is not int or max_context_chars <= 0:
            raise ValueError("max_context_chars must be a positive integer")
        if not math.isfinite(worker_join_timeout_s) or worker_join_timeout_s < 0:
            raise ValueError("worker_join_timeout_s must be finite and nonnegative")
        self.session = StreamingSession(config)
        self.counters = ControllerCounters()
        self._backend = backend
        self._emit = emit
        self._clock = clock
        self._max_context = max_context_chars
        self._worker_join_timeout = worker_join_timeout_s
        self._prefix = uuid4().hex
        self._audio = bytearray()
        self._history = ""
        self._partial = ""
        self._pending: deque[tuple[InferenceRequest, float]] = deque()
        self._active: InferenceRequest | None = None
        self._worker: asyncio.Task[None] | None = None
        self._cleanup: asyncio.Task[None] | None = None
        self._engine_abort: asyncio.Task[None] | None = None
        self._resetting = False
        self._aborting = False
        self._cancelled = False

    @property
    def pending_depth(self) -> int:
        """Reservations, including running work and aborts awaiting release."""
        return len(self._pending) + (self._worker is not None or self._aborting)

    @property
    def audio_bytes(self) -> int:
        return len(self._audio)

    @property
    def context(self) -> str:
        return (self._history + self._partial)[-self._max_context :]

    def _check_open(self) -> None:
        if self._resetting or self.session.phase is not SessionPhase.OPEN:
            raise ValueError("session is not accepting input")

    def append_pcm(self, pcm16: bytes) -> Admission | None:
        self._check_open()
        if not isinstance(pcm16, builtins.bytes):
            raise ValueError("audio must be PCM16 bytes")
        if not pcm16 or len(pcm16) % 2:
            raise ValueError("audio must contain positive whole PCM16 samples")
        self.session.append_samples(len(pcm16) // 2)
        try:
            self._audio.extend(pcm16)
        except MemoryError:
            # The session has already counted these samples. Discard the
            # segment so missing audio can never reach the backend.
            self.counters.errors += 1
            self._start_cancel()
            raise
        if self.session.partial_due:
            return self._enqueue(final=False)
        return None

    def commit(self) -> Admission:
        return self._finalize(end_input=False)

    def end_input(self) -> Admission:
        if self.session.phase is SessionPhase.CLOSED:
            return Admission.ACCEPTED
        return self._finalize(end_input=True)

    def _finalize(self, *, end_input: bool) -> Admission:
        self._check_open()
        if not self.session.needs_finalization(end_input=end_input):
            self.session.commit(end_input=end_input)
            self._history = self._partial = ""
            return Admission.ACCEPTED
        return self._enqueue(final=True, end_input=end_input)

    def _enqueue(self, *, final: bool, end_input: bool = False) -> Admission:
        # A finalization barrier means every queued item belongs to this segment.
        replace = bool(self._pending)
        if not replace and self.pending_depth >= self.session.config.max_pending_requests:
            self.counters.backpressured += 1
            return Admission.BACKPRESSURE
        admission = Admission.COALESCED if replace and not final else Admission.ACCEPTED
        if replace:
            # Drop the old PCM before allocating its replacement.
            self._pending.clear()
        try:
            audio, context, queued_at = bytes(self._audio), self.context, self._clock()
            revision = self.session.commit(admission, end_input=end_input) if final else self.session.partial(admission)
            assert revision is not None
            request = InferenceRequest(
                f"{self._prefix}:{revision.epoch}:{revision.segment_id}:{revision.revision_id}",
                revision,
                audio,
                self.session.config.language,
                context,
            )
            self._pending.append((request, queued_at))
        except MemoryError:
            self.counters.errors += 1
            self._start_cancel()
            raise
        if admission is Admission.COALESCED:
            self.counters.coalesced += 1
        self.counters.accepted += 1
        self.counters.pending_high_water = max(self.counters.pending_high_water, self.pending_depth)
        self._kick()
        return admission

    def _kick(self) -> None:
        if self._worker is None and self._pending and not self._resetting and not self._aborting:
            request, queued_at = self._pending.popleft()
            self._engine_abort = None
            self._active = request
            self._worker = asyncio.create_task(self._run(request, queued_at))
            self._worker.add_done_callback(self._worker_done)

    def _worker_done(self, task: asyncio.Task[None]) -> None:
        self._worker = None
        self._active = None
        if task.cancelled() and not self._aborting and not self._cancelled:
            self.counters.errors += 1
            self.session.cancel()
            self._clear_buffers()
        if not task.cancelled() and (error := task.exception()) is not None:
            # Includes an output consumer failure: terminate instead of silently
            # dropping a final and continuing to accept more work.
            logger.error("Hy-SimulMT session worker failed", exc_info=error)
            self.counters.errors += 1
            self.session.cancel()
            self._clear_buffers()
        self._kick()

    async def _run(self, request: InferenceRequest, queued_at: float) -> None:
        # A final may have superseded this partial before its task first ran.
        if not self.session.is_current(request.revision):
            self.counters.stale_results += 1
            return
        started = self._clock()
        error = None
        text = ""
        try:
            text = await self._backend.infer(request)
            if len(text) > self._max_context:
                raise ValueError("backend output exceeds context limit")
        except asyncio.CancelledError:
            if self._aborting or self._cancelled:
                raise
            error = "backend inference was cancelled"
        except Exception as exc:
            error = str(exc)[: self._max_context]
            text = ""
        ended = self._clock()
        cleanup_failed = False
        if error is not None:
            # An exception from infer does not acknowledge engine resource
            # release. Retain a shared abort task even after this worker exits,
            # so concurrent/later close observes the same cleanup outcome.
            try:
                await asyncio.shield(self._engine_abort_for(request.request_id))
            except asyncio.CancelledError:
                if self._aborting or self._cancelled:
                    raise
                cleanup_failed = True
                error = f"{error}; engine cleanup was cancelled"[: self._max_context]
            except Exception as exc:
                cleanup_failed = True
                error = f"{error}; engine cleanup failed: {exc}"[: self._max_context]
        # The metadata machine is the sole revision validity authority. Errors
        # from an obsolete request must not cancel a newer accepted final.
        if self._cancelled or self._resetting or (not self.session.is_current(request.revision) and not cleanup_failed):
            self.counters.stale_results += 1
            return
        old_epoch = self.session.epoch
        hypothesis = None
        if error is not None:
            self.counters.errors += 1
            self.session.cancel()
            self._clear_buffers()
            hypothesis = None
        else:
            hypothesis = Hypothesis(request.revision, text)
            # Leave the revision current while emit waits on transport capacity.
            # The adapter rechecks is_current after acquiring its write lock.
        await self._emit(
            ControllerEvent(
                request,
                hypothesis,
                error,
                started - queued_at,
                ended - started,
                ended - queued_at,
            )
        )
        if error is None:
            if self.session.complete(request.revision, text) is None:
                self.counters.stale_results += 1
                return
            self.counters.completed += 1
            if request.revision.status == "final":
                self._audio.clear()
                self._partial = ""
                self._history = (self._history + text)[-self._max_context :]
                if self.session.epoch != old_epoch or self.session.phase is SessionPhase.CLOSED:
                    self._history = ""
            else:
                self._partial = text
                history_budget = self._max_context - len(text)
                self._history = self._history[-history_budget:] if history_budget else ""

    def _clear_buffers(self) -> None:
        self.counters.cancelled += len(self._pending)
        self._pending.clear()
        self._audio.clear()
        self._history = self._partial = ""

    async def _abort(self) -> None:
        worker, request = self._worker, self._active
        abort = self._engine_abort
        if request is not None:
            abort = self._engine_abort_for(request.request_id)
        self._aborting = True
        if worker is not None:
            worker.cancel()
        try:
            if abort is not None:
                await asyncio.shield(abort)
            # Do not hide an abort exception behind a worker that ignores task
            # cancellation. Even a successful abort gets only a bounded join.
            if worker is not None:
                done, _ = await asyncio.wait({worker}, timeout=self._worker_join_timeout)
                if not done:
                    raise TimeoutError("Hy-SimulMT worker did not stop after engine abort")
        finally:
            self._aborting = False

    def _engine_abort_for(self, request_id: str) -> asyncio.Task[None]:
        if self._engine_abort is None:
            self.counters.cancelled += 1
            self._engine_abort = asyncio.create_task(self._cancel_engine(request_id))
        return self._engine_abort

    async def _cancel_engine(self, request_id: str) -> None:
        try:
            await self._backend.cancel(request_id)
        except (Exception, asyncio.CancelledError):
            self.counters.cancellation_errors += 1
            raise

    def _cleanup_done(self, task: asyncio.Task[None]) -> None:
        self._resetting = False
        if task.cancelled() or task.exception() is not None:
            self.session.cancel()
            self._clear_buffers()

    async def reset(self) -> None:
        self._check_open()
        self.session.reset_context()
        self._resetting = True
        self._clear_buffers()
        self._cleanup = asyncio.create_task(self._abort())
        self._cleanup.add_done_callback(self._cleanup_done)
        await asyncio.shield(self._cleanup)

    def _start_cancel(self) -> None:
        self.session.cancel()
        self._clear_buffers()
        if not self._cancelled:
            self._cancelled = True
            if self._cleanup is None or self._cleanup.done():
                self._cleanup = asyncio.create_task(self._abort())
                self._cleanup.add_done_callback(self._cleanup_done)

    async def cancel(self) -> None:
        self._start_cancel()
        assert self._cleanup is not None
        await asyncio.shield(self._cleanup)

    async def close(self) -> None:
        """Disconnect cleanup; this does not synthesize successful final output."""
        await self.cancel()

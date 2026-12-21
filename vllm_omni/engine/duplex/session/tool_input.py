# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Ordered, admission-charged audio while a native model awaits a tool reply."""

from __future__ import annotations

import asyncio
from collections import deque
from typing import TYPE_CHECKING

from vllm.logger import init_logger

from vllm_omni.engine.duplex.commands import AppendAudio, Commit, CreateResponse, DuplexCommand
from vllm_omni.engine.duplex.config import DuplexSessionState

if TYPE_CHECKING:
    from vllm_omni.engine.duplex.session.append_task import AppendAttempt
    from vllm_omni.engine.duplex.session.context import StageOutput
    from vllm_omni.engine.duplex.session.runner import DuplexSessionRunner

logger = init_logger(__name__)
_NATIVE_FRAME_TIMEOUT_S = 60.0
_MAX_GENERATED_FRAMES = 512


class NativeToolInput:
    """Keep client audio in wire order; only the mailbox advances the model.

    The admission charge stays with each queued command until ordinary command
    dispatch transfers it to PCM. Tool results and cancellation bypass this
    queue. No task waits for a result while owning the session mailbox.
    """

    def __init__(self, runner: DuplexSessionRunner) -> None:
        self.runner = runner
        self.commands: deque[DuplexCommand] = deque()
        self.inflight = False
        self.inflight_started_at = 0.0
        self.started = False
        self.generation = 0
        self.wake_pending = False
        self.timer: asyncio.TimerHandle | None = None
        self.retrying = False
        self.deadline = 0.0
        self.idle_units = 0
        self.tool_units = 0
        self.injection_baseline = 0
        self.previous_mode = "input"
        self.last_input_at = 0.0
        self.failed = False
        self.units_started = 0

    @property
    def enabled(self) -> bool:
        hook = getattr(self.runner.plugin, "buffers_native_tool_input", None)
        return self.runner._input_clock is None and callable(hook) and hook(self.runner.session.config)

    def enqueue(self, command: DuplexCommand) -> bool:
        if not self.enabled or not isinstance(command, (AppendAudio, Commit, CreateResponse)):
            return False
        self.commands.append(command)
        self.failed = False  # fresh client input can retry a refused append
        if isinstance(command, AppendAudio):
            self.runner.session.mark_user_input_activity()
            self.last_input_at = self.runner.session._clock()
        self.started = True
        self.wake()
        return True

    def wake(self) -> None:
        if not self.wake_pending:
            self.wake_pending = True
            self.runner._enqueue_tool_input_tick(self.generation)

    def _timer(self, delay: float) -> asyncio.TimerHandle:
        return asyncio.get_running_loop().call_later(delay, self.wake)

    def cancel_timer(self) -> None:
        if self.timer is not None:
            self.timer.cancel()
            self.timer = None

    def clear(self) -> None:
        self.generation += 1
        self.started = False
        self.inflight = False
        self.wake_pending = False
        self.deadline = 0.0
        self.idle_units = self.tool_units = 0
        self.injection_baseline = self.runner.plugin.native_tool_input_injection_units(
            self.runner.session.runtime_config
        )
        self.failed = False
        self.previous_mode = "input"
        self.retrying = False
        self.cancel_timer()
        self.discard()

    def discard(self) -> None:
        while self.commands:
            self.runner._release_admission(self.commands.popleft())
        if self.previous_mode == "input" and not self.inflight:
            self.retrying = False

    def output(self, item: StageOutput) -> None:
        if not self.enabled:
            return
        session = self.runner.session
        if item.context.identity.fence.epoch != session.epoch:
            return
        metadata = dict(item.context.segment_output_metadata)
        if item.decision is not None:
            metadata.update(item.decision.metadata)
        if item.stage_id == 0 and self.runner.plugin.native_tool_input_step_finished(metadata):
            self.inflight = False
            self.retrying = False
            # Observe a drained result before the mailbox can accept the next
            # one. Two consecutive ticks can both see reply and miss the wait.
            if self.started and self.previous_mode == "reply":
                self._refresh_mode()
        if self.started:
            self.wake()

    def _watch_append(self, task: asyncio.Task[bool], attempt: AppendAttempt) -> None:
        self.units_started += 1
        self.inflight = True
        self.inflight_started_at = self.runner.session._clock()
        generation = self.generation

        def done(result: asyncio.Task[bool]) -> None:
            if result.cancelled() or result.exception() is not None or result.result() is False:
                self.runner._enqueue_tool_input_tick(generation, failed=attempt)

        task.add_done_callback(done)

    def _close_stalled(self, message: str) -> None:
        runner = self.runner
        runner._emit_error("tool_reply_stalled", message)
        runner._begin_close("tool_reply_stalled")
        runner.manager.close_from_runner(runner, "tool_reply_stalled")

    def _frame_time_left(self) -> float:
        return _NATIVE_FRAME_TIMEOUT_S - (self.runner.session._clock() - self.inflight_started_at)

    def _frame_timeout(self) -> None:
        self._close_stalled(f"The native Stage-0 frame did not finish within {_NATIVE_FRAME_TIMEOUT_S:g} seconds")

    async def wait_for_submission(self, task: asyncio.Task[bool]) -> bool:
        """Bound a mailbox wait that prevents the regular frame timer from running."""
        if not task.done():
            await asyncio.wait({task}, timeout=max(0.0, self._frame_time_left()))
        if task.done():
            return True
        self._frame_timeout()
        return False

    def _refresh_mode(self) -> tuple[str, int]:
        runner = self.runner
        session = runner.session
        pending = any(
            (call := runner.tool_calls.record(origin.call_id)) is not None
            and (
                call.is_pending
                or (call.reason is not None and origin.call_id not in runner._applied_tool_call_settlements)
            )
            for origin in runner.tool_calls.origins()
        )
        mode = runner.plugin.native_tool_input_mode(
            session.active_request_id, session.runtime_config, pending_calls=pending
        )
        injection_units = runner.plugin.native_tool_input_injection_units(session.runtime_config)
        if mode in {"input", "wait"}:
            self.injection_baseline = injection_units
        if mode != self.previous_mode:
            logger.info(
                "Duplex session %s: native tool input %s -> %s; queued_commands=%d pending_input_bytes=%d",
                session.session_id,
                self.previous_mode,
                mode,
                len(self.commands),
                session.pending_input_bytes,
            )
            if mode in {"call", "reply"}:
                self.tool_units = 0
            self.previous_mode = mode
        return mode, injection_units

    async def tick(self, generation: int, *, failed: AppendAttempt | None = None) -> None:
        if generation != self.generation:
            return
        self.wake_pending = False
        self.cancel_timer()
        runner = self.runner
        session = runner.session
        if not self.started or runner.run.closing or session.state != DuplexSessionState.OPEN:
            return
        period_s = float(session.capabilities.chunk_period_ms or 1000) / 1000
        if failed is not None:
            if failed.epoch != session.epoch:
                return
            self.inflight = False
            if self.previous_mode not in {"call", "reply"} and not self.commands and not self.retrying:
                self.failed = True
                return
            if not failed.capacity_refused or self.retrying:
                self._close_stalled("The native tool frame could not be submitted")
                return
            self.retrying = True
            if self.previous_mode in {"call", "reply"}:
                self.tool_units -= 1
            self.deadline = session._clock() + period_s
        if self.failed:
            return
        if self.inflight:
            remaining = self._frame_time_left()
            if remaining <= 0:
                self._frame_timeout()
            else:
                self.timer = self._timer(remaining)
            return
        delay = self.deadline - session._clock()
        if delay > 0:
            self.timer = self._timer(delay)
            return
        mode, injection_units = self._refresh_mode()
        # Freeze the native timeline at EOTC, like the reference's two-phase
        # tool path. Later microphone frames stay admitted but unheard.
        if mode == "wait":
            return
        if mode == "input" and self.commands:
            before = self.units_started
            try:
                await runner._on_command(self.commands.popleft(), tool_input_replay=True)
            except BaseException:
                self.inflight = False
                raise
            if self.units_started == before:
                self.inflight = False  # partial PCM or an empty commit
                self.wake()
                return
            self.idle_units = 0
        else:
            jitter_delay = self.last_input_at + 2 * period_s - session._clock()
            if mode == "input" and jitter_delay > 0:
                # A continuously captured microphone is its own clock. Allow
                # transport jitter instead of inserting silence into speech.
                self.timer = self._timer(jitter_delay)
                return
            if session.active_request_id is None or (mode == "input" and runner.model_state.audio_buffer.has_pending()):
                return
            if mode in {"call", "reply"}:
                # A malformed call or a model that never finishes its reply
                # must not hold admitted input indefinitely while decoding.
                # Forced result tokens consume frames too. Reserve their exact
                # accepted count separately from the generated reply allowance;
                # retiring a worker-owned batch must not remove this credit.
                injection_budget = max(0, injection_units - self.injection_baseline) if mode == "reply" else 0
                if self.tool_units >= _MAX_GENERATED_FRAMES + injection_budget:
                    self._close_stalled("The native tool reply did not finish within its frame budget")
                    return
                self.tool_units += 1
            else:
                limit = runner.model._response_continuation_limit(auto_response=True)
                if self.idle_units >= limit:
                    if session.active_response_id is not None:
                        await runner.model._finish_response_at_continuation_limit(
                            expected_epoch=session.epoch, model_turn_id=session.turn_id
                        )
                    return
                self.idle_units += 1
            payload = runner.model.silence_unit_payload()
            payload["duplex_turn_id"] = session.turn_id
            if mode == "call":
                payload["fast_path"] = True
            self.inflight = True
            await runner._start_append(payload, final=False, silence_continuation=True)
        now = session._clock()
        if self.inflight:
            self.timer = self._timer(max(0.0, self._frame_time_left()))
        # Call JSON may decode back-to-back. Speech and microphone replay keep
        # the native clock; the buffered audio is never compressed or dropped.
        if mode == "call":
            self.deadline = now
        elif self.deadline == 0 or now - self.deadline > 2 * period_s:
            self.deadline = now + period_s
        else:
            self.deadline += period_s

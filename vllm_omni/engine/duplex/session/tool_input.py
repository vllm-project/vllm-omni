# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Ordered, admission-charged audio while a native model awaits a tool reply."""

from __future__ import annotations

import asyncio
import uuid
from collections import deque
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from vllm.logger import init_logger

from vllm_omni.engine.duplex.commands import AppendAudio, Commit, CreateItem, CreateResponse, DuplexCommand
from vllm_omni.engine.duplex.config import DuplexSessionState
from vllm_omni.engine.duplex.realtime_events import register_user_item, resolve_create_item
from vllm_omni.engine.duplex.session.helpers import audio_payload_size_bytes

if TYPE_CHECKING:
    from vllm_omni.engine.duplex.session.append_task import AppendAttempt
    from vllm_omni.engine.duplex.session.context import StageOutput
    from vllm_omni.engine.duplex.session.runner import DuplexSessionRunner

logger = init_logger(__name__)
_NATIVE_FRAME_TIMEOUT_S = 60.0
_MAX_GENERATED_FRAMES = 512


@dataclass(frozen=True, kw_only=True)
class BufferedAudioItem(DuplexCommand):
    """One admitted user item. Only the mailbox consumes its parts, ending in a commit."""

    source: CreateItem
    parts: deque[dict[str, object]]
    replaying: bool = False

    @property
    def pending_bytes(self) -> int:
        return sum(audio_payload_size_bytes(part) for part in self.parts)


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
        self.playback_paused = False
        self.weight_blocked = False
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
        self.replaying_item = False
        self._paused_item: AppendAttempt | None = None
        self._item_tail_bytes = 0

    @property
    def enabled(self) -> bool:
        hook = getattr(self.runner.plugin, "buffers_native_tool_input", None)
        return self.runner._input_clock is None and callable(hook) and hook(self.runner.session.config)

    def prepare_item(self, command: CreateItem) -> DuplexCommand:
        """Reserve wire bytes before the mailbox, without guessing the session audio format."""
        item = command.item
        content = item.get("content")
        if (
            not self.enabled
            or item.get("type") != "message"
            or item.get("role") != "user"
            or not isinstance(content, list)
        ):
            return command
        parts = deque(
            part
            for part in content
            if isinstance(part, dict)
            and part.get("type") in {"audio", "input_audio"}
            and (part.get("audio") or part.get("data"))
        )
        return BufferedAudioItem(source=command, event_id=command.event_id, parts=parts) if parts else command

    def resolve_item(self, command: BufferedAudioItem) -> DuplexCommand | None:
        """Apply preceding session updates before swapping wire bytes for decoded PCM."""
        runner = self.runner
        session = runner.session
        control = resolve_create_item(runner._require_projector(), command.source, project=False)
        if not control.payloads or control.payloads[-1]["type"] != "input_audio_buffer.commit":
            runner._release_admission(command)
            return command.source
        session.release_input_bytes(command.pending_bytes, queued=True)
        command.parts.clear()
        command.parts.extend(control.payloads)
        limit = int(runner.manager.runtime_config.max_pending_input_bytes_per_session)
        if not session.reserve_input_bytes(command.pending_bytes, limit=limit, queued=True):
            session.release_pending_turn()
            runner._emit_error(
                "input_backpressure", "Duplex session has too many pending input bytes", event_id=command.event_id
            )
            return None
        return command

    def enqueue(self, command: DuplexCommand) -> bool:
        if not self.enabled or not isinstance(command, (AppendAudio, BufferedAudioItem, Commit, CreateResponse)):
            return False
        self.commands.append(command)
        self.failed = False
        if isinstance(command, BufferedAudioItem):
            source = command.source
            self.runner._emit_events(
                register_user_item(
                    self.runner._require_projector(), source.item, previous_item_id=source.previous_item_id
                )
            )
        if isinstance(command, AppendAudio | BufferedAudioItem):
            self.runner.session.mark_user_input_activity()
            self.last_input_at = self.runner.session._clock()
        self.started = True
        self.wake()
        return True

    async def replay_item_part(self, command: BufferedAudioItem) -> None:
        runner = self.runner
        session = runner.session
        payload = command.parts.popleft()
        if command.parts:
            self.commands.appendleft(command if command.replaying else replace(command, replaying=True))
        if payload["type"] == "input_audio_buffer.append":
            projector = runner._require_projector()
            projector.input_speech_started = projector.input_audio_buffer_has_audio = True
            with ExitStack() as reservation:
                reservation.callback(session.release_input_bytes, audio_payload_size_bytes(payload), queued=True)
                await runner._on_append_audio(payload, release_queued_input=reservation.close)
            return
        if payload["type"] == "input_audio_buffer.commit":
            self._item_tail_bytes = 0
            session.release_pending_turn()
        before = session.unanswered_user_items()
        await runner._run_internal_payload(payload)
        if session.unanswered_user_items() > before:
            source = command.source
            runner.memory.note_user_item(source.payload(), str(source.item["id"]))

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
        self.playback_paused = False
        self.weight_blocked = False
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

    def allow_delete_item(self, item_id: str) -> bool:
        """Once playback starts, the implicit commit must seal any partial PCM."""
        if self._paused_item is not None and self._paused_item.payload.get("realtime_item_id") == item_id:
            return False
        for command in self.commands:
            if isinstance(command, BufferedAudioItem) and command.source.item["id"] == item_id:
                if command.replaying:
                    return False
                self.commands.remove(command)
                self.runner._release_admission(command)
                break
        return True

    def item_refusal_handler(self) -> Callable[[AppendAttempt], None]:
        """Transfer ownership before a cancel or clear can overtake the failure tick."""
        generation = self.generation

        def pause(attempt: AppendAttempt) -> None:
            if (
                generation != self.generation
                or attempt.epoch != self.runner.session.epoch
                or self.runner.closing
                or not attempt.still_owns_audio()
            ):
                attempt.abandon(reason="input_cleared", discard_pcm=True)
                return
            self._paused_item = attempt

        return pause

    def record_item_audio(self, added_bytes: int) -> None:
        self._item_tail_bytes = min(
            self._item_tail_bytes + added_bytes, self.runner.model_state.audio_buffer.pending_byte_count
        )

    def discard(self) -> None:
        if self._item_tail_bytes:
            removed = self.runner.model_state.audio_buffer.discard_item_tail(self._item_tail_bytes)
            self.runner.session.release_input_bytes(removed)
            self._item_tail_bytes = 0
        if self._paused_item is not None:
            self._paused_item.abandon(reason="input_cleared", discard_pcm=True)
            self._paused_item = None
        while self.commands:
            command = self.commands.popleft()
            self.runner._release_admission(command)
            if isinstance(command, BufferedAudioItem) and not self.runner.closing:
                self.runner.emit(
                    {"type": "conversation.item.deleted", "item_id": command.source.item["id"], "deleted": True}
                )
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

    async def _replay_next(self) -> None:
        runner = self.runner
        if self._paused_item is not None:
            attempt, self._paused_item = self._paused_item, None
            if attempt.epoch == runner.session.epoch and attempt.still_owns_audio():
                runner._reset_failed_append_tail()
                await runner._launch_append(attempt)
            else:
                attempt.abandon(reason="input_cleared", discard_pcm=True)
            return
        command = self.commands[0]
        buffer = runner.model_state.audio_buffer
        if isinstance(command, AppendAudio | BufferedAudioItem) and buffer.has_pending():
            retry = buffer.prepare_retry(
                operation_id=uuid.uuid4().hex, chunk_period_ms=runner.session.capabilities.chunk_period_ms or 1000
            )
            if retry is not None:
                if retry.payload is not None:
                    self.replaying_item = isinstance(command, BufferedAudioItem) and command.replaying
                    await runner._start_append(retry.payload, final=False, pcm_reservation=retry)
                    return
                retry.rollback()
        self.replaying_item = isinstance(command, BufferedAudioItem)
        await runner._on_command(self.commands.popleft(), tool_input_replay=True)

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
                if self._paused_item is failed:
                    self._paused_item = None
                    failed.abandon(reason="input_cleared", discard_pcm=True)
                    self.inflight = False
                    self.wake()
                return
            self.inflight = False
            if failed.item_retry_pending:
                if self._paused_item is not failed:
                    self.wake()
                elif failed.item_capacity_refusals > 1:
                    self._close_stalled("The acknowledged audio frame exceeded input capacity on retry")
                else:
                    self.deadline = session._clock() + period_s
                    self.timer = self._timer(period_s)
                return
            if (
                failed.capacity_refused
                and failed.pcm_reservation is not None
                and (failed.weight_sync_refused or runner.model_state.audio_buffer.has_pending())
                and self.previous_mode == "input"
                and not self.commands
                and not self.retrying
            ):
                self.failed = True
                return
            if not failed.capacity_refused or (self.retrying and not failed.weight_sync_refused):
                self._close_stalled("The native tool frame could not be submitted")
                return
            self.weight_blocked = failed.weight_sync_refused
            if not self.weight_blocked:
                self.retrying = True
            if self.previous_mode in {"call", "reply"}:
                self.tool_units -= 1
            elif self.idle_units and failed.pcm_reservation is None:
                self.idle_units -= 1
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
        if self.weight_blocked:
            if runner.manager.weight_sync_fence.refusal() is not None:
                self.timer = self._timer(period_s)
                return
            self.weight_blocked = False
        self.playback_paused = False
        mode, injection_units = self._refresh_mode()
        if mode == "wait":
            return
        if mode == "input" and (self._paused_item is not None or self.commands):
            item_pending = self._paused_item is not None or isinstance(self.commands[0], BufferedAudioItem)
            if item_pending and runner.manager.weight_sync_fence.refusal() is not None:
                self.timer = self._timer(period_s)
                return
            before = self.units_started
            try:
                await self._replay_next()
            except BaseException:
                self.inflight = False
                raise
            finally:
                self.replaying_item = False
            if self.units_started == before:
                self.inflight = False
                self.wake()
                return
            self.idle_units = 0
        else:
            jitter_delay = self.last_input_at + 2 * period_s - session._clock()
            if mode == "input" and jitter_delay > 0:
                self.timer = self._timer(jitter_delay)
                return
            if session.active_request_id is None or (mode == "input" and runner.model_state.audio_buffer.has_pending()):
                return
            if mode != "call" and runner.model.silence_continuation_playback_backpressured():
                self.playback_paused = True
                return
            if mode in {"call", "reply"}:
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
        if mode == "call":
            self.deadline = now
        elif self.deadline == 0 or now - self.deadline > 2 * period_s:
            self.deadline = now + period_s
        else:
            self.deadline += period_s

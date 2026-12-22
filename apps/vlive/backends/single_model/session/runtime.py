# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Session ownership, prefix scheduling, interruption and receipt lifecycle."""

import asyncio
import uuid
from collections import deque
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

from apps.vlive.core.audio.pcm import BYTES_PER_SECOND, END_QUIET, PACKET_BYTES, signal
from apps.vlive.core.audio.speech import Activity, ClientTurns
from apps.vlive.core.context import TaskContext
from apps.vlive.core.desktop.evidence import Effect
from apps.vlive.core.desktop.state import DesktopState
from apps.vlive.core.tool_protocol import AwaitFrame, AwaitReceipt

from ..adapters.base import ModelError, SessionModel
from ..adapters.protocol import ModelAdapter, ModelInput
from ..agent import dispatch, loop, review
from .audio_input import PREFIX_QUIET, AdjacentSpeech, SileroInput, Utterance, decode_append
from .interruption import Execution, TaskOwner
from .journal import Journal, model_scope

if TYPE_CHECKING:
    from ..agent.tools import DesktopTools


class AgentSession:
    FRAME_TIMEOUT = 2.5
    SETTLE = 0.14
    CHANGE_TIMEOUT = 1.1
    MAX_STEPS = 32
    MAX_DECISIONS = 48
    EXECUTION_SECONDS = 180.0

    @property
    def action_limit(self) -> bool:
        attempt = self.execution
        return attempt.steps >= self.MAX_STEPS or (
            attempt.deadline is not None and asyncio.get_running_loop().time() >= attempt.deadline
        )

    @property
    def exhausted(self) -> bool:
        return self.action_limit or self.execution.decisions >= self.MAX_DECISIONS

    AUDIO_WINDOW = 30 * BYTES_PER_SECOND

    def __init__(
        self,
        send: Callable[[dict], Awaitable[None]],
        model: ModelAdapter,
        tools: list[dict],
        *,
        desktop: "DesktopTools | None" = None,
        journal: Journal | None = None,
        vad: SileroInput | None = None,
        client_vad: bool = False,
        transcribe: bool = False,
        task_memory: TaskContext | list | None = None,
    ) -> None:
        self.send, self.model, self.tools = send, SessionModel(model), tools
        if client_vad and vad is not None:
            raise ValueError("select only one VAD source")
        self.client_turns = ClientTurns() if client_vad else None
        self.vad = vad
        self.pending_pcm: deque[tuple[int, bytes, int]] = deque()
        self.vad_job: asyncio.Task | None = None
        self.preview: asyncio.Task | None = None
        self.preview_packet = 0
        self.grant_packet = 0
        self.last_voice = self.packet = 0
        self.tasks = TaskOwner()

        self.direct_ids: set[str] = set()
        self.utterance = Utterance()
        self.execution = Execution()
        self.image = self.job = self.result = None
        self.frame_index = 0
        self.linked_frames = False
        self.frame_actions: dict[str, str] = {}
        self.frame_ready = asyncio.Event()
        self.source: tuple[str, str] | None = None
        self.observer: asyncio.Task | None = None
        self.declarations = {t["function"]["name"]: t["function"] for t in tools}
        if len(self.declarations) != len(tools):
            raise ValueError("duplicate desktop tool")
        self.jobs: set[asyncio.Task] = set()
        self.desktop = desktop
        self.journal = journal
        self.snapshot = None
        self.decision_span = None
        self.memory = None
        if transcribe:
            if isinstance(task_memory, TaskContext):
                self.memory = task_memory
            elif isinstance(task_memory, list):
                self.memory = TaskContext(task_memory)
        self.ui: DesktopState | None = None
        self.source_ui: DesktopState | None = None
        self.transcribe = transcribe
        self.transcripts: set[asyncio.Task] = set()
        self.transcribed_through = 0
        self.recognition: asyncio.Task | None = None
        self.committed_asr: asyncio.Task | None = None

        self.adjacent: AdjacentSpeech | None = None

    @property
    def replanning(self) -> bool:
        return self.execution.action is not None and self.execution.replan_after == self.execution.action.response

    @property
    def waiting(self) -> str | None:
        return self.execution.exchange.call_id if isinstance(self.execution.exchange, AwaitReceipt) else None

    @property
    def follow(self) -> bool:
        return isinstance(self.execution.exchange, AwaitFrame)

    def recognize_turn(self):
        packet = self.last_voice
        turn = self.utterance
        if not self.memory or not turn.segments:
            return self.recognize(packet, bytes(turn.audio[turn.transcript_offset :]))
        clips = turn.clips()
        if len(clips) == 1:
            return self.recognize(packet, clips[0])
        return self.recognize_segments(packet, clips)

    async def recognize_segments(self, packet: int, clips: tuple[bytes, ...]) -> dict:
        event = dict(item_id=f"a{packet}", voice_packet=packet, content_index=0)
        try:
            async with asyncio.timeout(25):
                with model_scope("transcribe", packet):
                    words = [(await self.model.transcribe(clip, False, "")).text for clip in clips]
                    text = " ".join(words)
                    if not words or not all(word.strip() for word in words) or len(text) > 4096:
                        raise ModelError("Incomplete utterance")
                    result = await self.model.classify_segments(text)
            event.update(
                type="conversation.item.input_audio_transcription.completed",
                transcript=text,
                input_kind=result.kind,
                intent=result.intent,
                needs_plan=result.needs_plan,
            )
        except (ModelError, TimeoutError):
            event.update(type="conversation.item.input_audio_transcription.failed")
        return event

    async def recognize(self, packet: int, audio: bytes) -> dict:
        event = dict(item_id=f"a{packet}", voice_packet=packet, content_index=0)
        try:
            async with asyncio.timeout(7):
                adjacent = self.adjacent if self.memory else None
                previous = adjacent.words(packet) if adjacent else ""
                with model_scope("transcribe", packet):
                    result = await self.model.transcribe(
                        audio,
                        self.memory is not None,
                        previous,
                        has_task=bool(self.tasks.current or self.tasks.pending_words),
                    )

                if result.kind == "fragment" and adjacent and not previous and adjacent is self.adjacent:
                    if words := adjacent.words(packet):
                        with model_scope("transcribe", packet):
                            result = await self.model.transcribe(audio, True, words)
            event.update(
                type="conversation.item.input_audio_transcription.completed",
                transcript=result.text,
                input_kind=result.kind,
                intent=result.intent,
                needs_plan=result.needs_plan,
            )
        except (ModelError, TimeoutError):
            event.update(type="conversation.item.input_audio_transcription.failed")
        return event

    async def transcribe_turn(self, packet: int, request: asyncio.Task, epoch: int, wire_packet: int) -> None:
        event = await request
        if self.memory and "transcript" in event:
            self.memory.record(
                packet, text=event["transcript"], kind=event["input_kind"], intent=event.get("intent", "")
            )
        if (
            epoch == self.tasks.epoch
            and self.memory
            and packet == self.last_voice
            and self.utterance.ended
            and event.get("input_kind") == "request"
        ):
            await self.tasks.recover_words(event["intent"])
            self.tasks.commit(epoch, packet, event["transcript"], event["intent"], event.get("needs_plan", False))
            self.trace_task("turn_committed")
        try:
            # Capture the source packet before ASR starts. A delayed transcript
            # must never inherit a newer turn's local desktop grant.
            wire = dict(event, voice_packet=wire_packet, item_id=f"a{wire_packet}")
            wire.pop("needs_plan", None)
            await self.send(wire)
        except ConnectionError:
            pass

    async def capture_turn(self) -> None:
        if not self.transcribe or not self.utterance.confirmed or self.last_voice <= self.transcribed_through:
            return
        self.transcribed_through = self.last_voice
        start = self.utterance.transcript_offset
        if not self.memory:
            self.utterance.transcript_offset = len(self.utterance.audio)
        if len(self.transcripts) >= 3:
            await self.send(
                dict(type="conversation.item.input_audio_transcription.failed", voice_packet=self.last_voice)
            )
            return
        request, self.utterance.asr_prefix = self.utterance.asr_prefix, None
        if request is None:
            request = asyncio.create_task(
                self.recognize_turn()
                if self.memory
                else self.recognize(self.last_voice, bytes(self.utterance.audio[start:]))
            )
        self.committed_asr = request
        job = asyncio.create_task(
            self.transcribe_turn(self.last_voice, request, self.tasks.epoch, self.grant_packet or self.last_voice)
        )
        self.recognition = job
        self.transcripts.add(job)
        job.add_done_callback(self.transcripts.discard)

    async def close(self, *, drain: bool = False) -> None:
        self.cancel()
        self.pending_pcm.clear()
        if self.vad_job:
            await asyncio.gather(self.vad_job, return_exceptions=True)
            self.vad_job = None
        if drain:
            await self.capture_turn()
        else:
            for job in self.transcripts:
                job.cancel()
        self.reset(discard=True)
        if self.transcripts:
            await asyncio.gather(*self.transcripts, return_exceptions=True)
        if self.jobs:
            await asyncio.gather(*self.jobs, return_exceptions=True)

        self.jobs.clear()
        self.transcripts.clear()

    def cancel(self) -> None:
        if self.preview:
            self.preview.cancel()
            self.preview = None
        if self.desktop:
            self.desktop.interrupt()
        for job in (self.observer, self.job):
            if job and job is not asyncio.current_task():
                job.cancel()
        self.observer = None
        self.snapshot = None
        self.decision_span = None
        self.job = self.result = self.execution.exchange = None
        self.utterance.prefix = 0

    def schedule(self, coroutine) -> asyncio.Task:
        job = asyncio.create_task(coroutine)
        self.jobs.add(job)
        job.add_done_callback(self.jobs.discard)
        return job

    async def wait_for_turn_frame(self) -> None:
        """The Mac revoked pre-onset frames. Never rebind one to the new grant."""
        try:
            async with asyncio.timeout(self.FRAME_TIMEOUT):
                while not self.image:
                    self.frame_ready.clear()
                    await self.frame_ready.wait()
        except TimeoutError:
            if self.job is asyncio.current_task() and not self.image:
                await self.blocked(None, " No current screen received for this command.", "missing_frame")
                return
        if self.job is asyncio.current_task():
            self.start()

    def start(self) -> None:
        if not self.image or self.waiting:
            return
        if isinstance(self.execution.exchange, AwaitFrame) and self.frame_index <= self.execution.exchange.after:
            return
        self.cancel()
        self.source = self.image
        self.source_ui = self.ui
        self.utterance.prefix = len(self.utterance.audio)
        self.utterance.prefix_voice = self.last_voice
        frame, _ = self.image
        recognition = self.utterance.asr_prefix
        if self.memory and self.utterance.ended and self.transcribed_through == self.last_voice:
            recognition = self.committed_asr
        self.job = self.schedule(loop.generate(self, self.model_input(), frame, recognition))

    def model_input(self) -> ModelInput:
        return ModelInput(
            bytes(self.utterance.audio),
            self.source[1],
            self.source_ui,
            self.memory.prior(self.last_voice) if self.memory else [],
            tuple(self.execution.history),
            self.tools,
            self.memory.current_text(self.last_voice) if self.memory else "",
            self.execution.validation_error,
            self.execution.intent,
            self.tasks.active(self.last_voice),
            self.execution.waits,
            self.execution.progress,
        )

    async def publish(self):
        if self.vad_job and self.vad_job is not asyncio.current_task() and self.pending_pcm:
            # A queued onset may cancel this job. Never cancel the scorer with it.
            await asyncio.shield(self.vad_job)
            if not self.result:
                return
        await loop.publish(self)

    async def verify(self, *, allow_next: bool = False):
        await review.verify(self, allow_next=allow_next)

    async def blocked(self, frame: str | None, message: str, reason: str) -> None:
        if self.execution.action:
            await self.finish("blocked", "Further actions paused." + message)
            return
        meta = dict(
            task_state="blocked",
            steps=0,
            feedback_consumed=0,
            device_phase="not_started",
            effect=reason,
            structured_observation=self.source_ui is not None,
        )
        if self.memory:
            self.memory.record(self.last_voice, state="not_started")
        self.reset()
        await self.emit_text(uuid.uuid4().hex, frame, "No action taken." + message, meta)

    def linked(self, frame: str | None) -> bool:
        # Legacy screenshot clients lack this extension. Once negotiated, never downgrade.
        return not self.linked_frames or bool(
            frame and self.execution.action and self.frame_actions.get(frame) == self.execution.action.response
        )

    async def finish(self, state: str, text: str) -> None:
        """Emit a terminal task result separately from the model's draft."""
        rid = uuid.uuid4().hex
        frame = self.source[0] if self.source else None

        if self.follow and frame == self.execution.action.frame:
            frame = self.image[0] if self.image and self.frame_index > self.execution.exchange.after else None
        if state == "matched" and not self.linked(frame):
            state, text = "unconfirmed", "Missing the device observation for this action. Outcome unconfirmed."
        metadata = dict(
            task_state=state,
            action_response=self.execution.action.response,
            before_frame=self.execution.action.frame,
            review_frame=frame,
            effect=self.execution.effect.value if self.execution.effect else None,
            steps=self.execution.steps,
            budget_exhausted=self.exhausted,
            feedback_consumed=self.execution.consumed,
            device_phase=self.execution.history[-1].receipt.phase.value if self.execution.history else None,
            structured_observation=self.source_ui is not None,
        )
        if self.memory:
            self.memory.record(self.last_voice, state=state)
            if (
                state in ("matched", "blocked")
                and self.source
                and self.source[0] == frame
                and self.execution.effect in (Effect.CHANGED, Effect.SPACE, Effect.FRONTMOST)
            ):
                self.schedule(self.memory.remember(self.last_voice, *self.source, text))
        self.reset(discard=state == "matched")
        await self.emit_text(rid, frame, text, metadata)

    async def create_response(self, rid: str, frame: str | None) -> None:
        packet = self.grant_packet if self.vad else self.last_voice
        await self.send(dict(type="response.created", response_id=rid, frame_id=frame, voice_packet=packet))

    async def emit_text(self, rid: str, frame: str | None, text: str, metadata: dict | None = None) -> None:
        item = dict(type="message", role="assistant", status="completed", content=[dict(type="output_text", text=text)])
        response = dict(id=rid, status="completed", output=[item])
        if metadata is not None:
            response["metadata"] = metadata
        await self.create_response(rid, frame)
        await self.send(dict(type="response.output_text.delta", response_id=rid, delta=text))
        await self.send(dict(type="response.done", response=response))

    def trace_task(self, reason):
        if self.journal:
            task = self.tasks.current
            self.journal.record(
                "task_state",
                reason=reason,
                epoch=self.tasks.epoch,
                voice_packet=self.last_voice,
                task=task.describe() if task else None,
            )

    def consume_feedback(self) -> None:
        if self.execution.history:
            self.execution.consumed = len(self.execution.history)
            if self.journal:
                self.journal.record("feedback_consumed")

    def reset(self, *, discard=False, carry_words=False) -> None:
        self.adjacent = None
        if (
            carry_words
            and not discard
            and self.committed_asr
            and not self.execution.action
            and not self.execution.history
            and not self.waiting
            and not self.execution.call
        ):
            self.adjacent = AdjacentSpeech(self.last_voice, self.committed_asr)
        if not discard and self.tasks.current:
            self.tasks.remember_effects(self.execution)
        self.tasks.interrupt(discard=discard, pending=bool(self.waiting))
        if self.desktop and self.waiting:
            self.desktop.ledger.invalidate_epoch(self.tasks.epoch)
        self.trace_task("discard" if discard else "pause")

        self.cancel()
        if self.utterance.asr_prefix:
            self.utterance.asr_prefix.cancel()
            self.utterance.asr_prefix = None
        self.source = self.source_ui = None
        self.execution = Execution()
        self.utterance = Utterance()
        self.recognition = self.committed_asr = None

    async def clear_input(self) -> None:
        """Discard incomplete audio, including any partial Silero frame."""
        self.reset(discard=True)
        self.image = self.ui = None
        self.grant_packet = 0
        self.pending_pcm.clear()
        if self.client_turns:
            self.client_turns = ClientTurns()
        self.preview_packet = 0
        if self.vad_job:
            await self.vad_job
            self.vad_job = None
        if self.vad:
            self.vad.reset()

    async def receive(self, event: dict) -> None:
        """External receipts must pass through the runner before entering history."""
        if event["type"] == "conversation.item.create":
            item = event["item"]
            if item.get("type") == "function_call_output" and item.get("call_id") != self.waiting:
                if fact := self.tasks.settle_late(item):
                    self.trace_task("late_receipt")
                    if self.journal:
                        self.journal.record("late_receipt", call_id=item["call_id"], result=fact)
                return
        if event["type"] == "conversation.item.create" and self.desktop:
            await self.desktop.receive(event)
        else:
            await self.accept(event)

    async def accept(self, event: dict) -> None:
        kind = event["type"]
        if kind in ("function_call.cancel", "conversation.item.create"):
            await dispatch.receive_result(self, event)
            return
        if kind == "input.clear":
            await self.capture_turn()
            await self.clear_input()
            return
        if kind != "input_audio_buffer.append":
            return
        first, pcm = decode_append(event, self.packet)
        if "vlive_vad" in event and (not self.client_turns or not pcm):
            raise ValueError("unexpected VAD markers")
        if pcm and first != self.packet:
            await self.clear_input()
            self.packet = first
        scores = None
        if self.client_turns and pcm:
            scores = self.client_turns.decode(event.get("vlive_vad"), first, len(pcm) // PACKET_BYTES)
        previous_frame = self.frame_index
        if event.get("video_frames"):
            frame = event["frame_id"]
            if not isinstance(frame, str) or not frame.startswith("v") or not frame[1:].isdecimal():
                raise ValueError("bad frame id")
            index = int(frame[1:])

            if index > self.frame_index:
                link = event.get("vlive_after_action", "")
                if not isinstance(link, str) or len(link) > 128:
                    raise ValueError("invalid action link")
                self.linked_frames |= "vlive_after_action" in event
                if self.linked_frames:
                    self.frame_actions[frame] = link
                    if len(self.frame_actions) > 48:
                        del self.frame_actions[next(iter(self.frame_actions))]
                self.frame_index = index
                self.image = (frame, event["video_frames"][0])
                self.ui = DesktopState.read(event.get("desktop_state"), frame=frame)
                self.frame_ready.set()
                if (
                    not self.follow
                    and self.utterance.ended
                    and not self.waiting
                    and not self.job
                    and self.utterance.confirmed
                ):
                    self.start()
        if not pcm:
            return
        self.packet = first + len(pcm) // PACKET_BYTES
        if not self.vad:
            await self.advance_turn(first, pcm, previous_frame, scores)
            return
        if self.vad_job and self.vad_job.done():
            self.vad_job.result()
            self.vad_job = None
        self.pending_pcm.append((first, pcm, previous_frame))
        # Never lose an audio edge or run an unbounded stale detector.
        if (self.packet - self.pending_pcm[0][0]) * PACKET_BYTES > 2 * BYTES_PER_SECOND:
            raise ValueError("VAD backlog exceeded two seconds")
        self.preview_audio()
        if not self.vad_job:
            self.vad_job = asyncio.create_task(self.score_audio())

    def preview_audio(self) -> None:
        """Offer raw prefixes to the model independently of the Silero worker."""
        if not self.image or (self.packet - self.preview_packet) * PACKET_BYTES < BYTES_PER_SECOND:
            return
        turn = self.utterance
        buffered = len(turn.audio) if turn.audio and not turn.ended else len(turn.pre) * PACKET_BYTES
        pending = (self.packet - self.pending_pcm[0][0]) * PACKET_BYTES
        if buffered + pending < BYTES_PER_SECOND:
            return
        prefix = bytes(turn.audio) if turn.audio and not turn.ended else b"".join(turn.pre)
        audio = (prefix + b"".join(chunk for _, chunk, _ in self.pending_pcm))[-self.AUDIO_WINDOW :]
        frame, jpeg = self.image
        request = ModelInput(audio, jpeg, self.ui, [], (), self.tools)
        if self.preview:
            self.preview.cancel()
        self.preview_packet = self.packet
        self.preview = self.schedule(self.predict_prefix(request, frame, self.packet))

    async def predict_prefix(self, request: ModelInput, frame: str, packet: int) -> None:
        # Speculation never writes a decision, publishes a call or consumes a receipt.
        try:
            with model_scope("decide", packet, frame, speculative=True):
                decision = await self.model.decide(request)
            if self.preview is asyncio.current_task():
                await self.send(dict(type="solo.preview", tool=decision.call is not None))
        except (ModelError, ConnectionError):
            pass

    async def score_audio(self) -> None:
        """Only one worker advances the recurrent state, in capture order."""
        assert self.vad is not None
        while self.pending_pcm:
            first, pcm, previous_frame = self.pending_pcm[0]
            scores = await asyncio.to_thread(self.vad.score, pcm, first)
            if not self.pending_pcm:
                return  # Cleared or detached while the CPU was scoring.
            self.pending_pcm.popleft()
            await self.advance_turn(first, pcm, previous_frame, scores)

    async def advance_turn(self, first: int, pcm: bytes, previous_frame: int, scores: list[Activity] | None) -> None:
        for i in range(0, len(pcm), PACKET_BYTES):
            packet = first + i // PACKET_BYTES + 1
            chunk = pcm[i : i + PACKET_BYTES]
            activity = scores[i // PACKET_BYTES] if scores else None
            active = activity.active if activity else signal(chunk)[1]
            if activity and (activity.started or activity.stopped) and self.journal:
                self.journal.record("vad_start" if activity.started else "vad_stop", packet=packet)
            if active:
                # finish()/blocked() may already have reset the utterance. The
                # client still clears Gate.sent at every new speech boundary.
                if self.client_turns and self.tools and activity.started and self.frame_index == previous_frame:
                    self.image = self.ui = None
                if self.utterance.ended:
                    if self.committed_asr and self.recognition and not self.recognition.done():
                        self.tasks.pending_words = (*self.tasks.pending_words[-2:], self.committed_asr)

                    recoverable = bool(
                        self.tasks.active(self.last_voice)
                        and self.job
                        and not self.execution.action
                        and not self.execution.interrupted_before_action
                        and not self.tasks.pending_words
                    )
                    pre = self.utterance.pre
                    self.reset(carry_words=True)
                    self.utterance.pre = pre
                    self.execution.interrupted_before_action = recoverable
                    if self.frame_index == previous_frame:
                        self.image = self.ui = None
                if self.utterance.quiet >= PREFIX_QUIET:
                    if self.utterance.asr_prefix:
                        self.utterance.asr_prefix.cancel()
                        self.utterance.asr_prefix = None
                    if not self.execution.history:
                        self.execution.deadline = None
                        self.execution.decisions = 0
                    self.execution.intent = ""
                    self.cancel()
                if not self.utterance.voice and self.adjacent and not self.adjacent.accepts_start(packet):
                    self.adjacent = None
                self.last_voice = packet
            if not self.utterance.consume(chunk, active, self.AUDIO_WINDOW, activity):
                continue
            if activity and self.vad:
                # During the trailing pause a new local speech epoch cannot
                # authorize the previous command, even if Silero is still quiet.
                if active or (self.grant_packet and 0 < activity.grant_packet - self.grant_packet <= END_QUIET):
                    self.grant_packet = activity.grant_packet
            if self.memory:
                self.utterance.segment(active, self.AUDIO_WINDOW)
            elif self.transcribe and len(self.utterance.audio) - self.utterance.transcript_offset >= self.AUDIO_WINDOW:
                await self.capture_turn()
            if not self.utterance.confirmed:
                if self.utterance.ended:
                    self.reset()
                continue
            if self.memory and self.utterance.quiet == PREFIX_QUIET and len(self.transcripts) < 3:
                self.utterance.asr_prefix = self.schedule(self.recognize_turn())
            if self.utterance.needs_prefix(active and not self.vad, bool(self.memory), bool(self.job), self.last_voice):
                self.start()
            if self.utterance.quiet == END_QUIET:
                if self.memory and self.ui:
                    self.memory.record(self.last_voice, app=self.ui.app)
                await self.capture_turn()
                if self.result:
                    if self.vad:
                        self.job = self.schedule(self.publish())
                    else:
                        await self.publish()
                elif not self.job:
                    if self.client_turns and self.tools and not self.image:
                        self.job = self.schedule(self.wait_for_turn_frame())
                    else:
                        self.start()

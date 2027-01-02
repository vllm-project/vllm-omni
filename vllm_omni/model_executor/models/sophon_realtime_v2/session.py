# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""A Sophon-Realtime v2 session: the turn policy listens to every 20 ms of the user's side, the model answers the
turn question at pauses, and each reply thinks while it speaks.

The session sends OpenAI Realtime server events through ``send``; the connection owns the socket and the client
events.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pybase64 as base64

from vllm_omni.model_executor.models.sophon_realtime_v2.brain import (
    INPUT_SAMPLE_RATE_HZ,
    Brain,
    Conversation,
    Exchange,
)
from vllm_omni.model_executor.models.sophon_realtime_v2.options import SophonV2Options, engine_options
from vllm_omni.model_executor.models.sophon_realtime_v2.prompts import SophonV2Prompts
from vllm_omni.model_executor.models.sophon_realtime_v2.reply import (
    CJK,
    Reply,
    ReplyResult,
    SilentVoice,
    Voice,
    language_of,
    sentences,
)
from vllm_omni.model_executor.models.sophon_realtime_v2.tools import (
    DIRECT_TOOLS,
    TOOL_WAIT_S,
    chat_tools,
)
from vllm_omni.model_executor.models.sophon_realtime_v2.turn import Action, Record, TurnPolicy
from vllm_omni.model_executor.models.sophon_realtime_v2.turn_question import (
    BACKCHANNEL,
    FINISHED,
    SIDE_TALK,
)

logger = logging.getLogger(__name__)

Send = Callable[[dict[str, Any]], Awaitable[None]]

# The turn policy listens in 20 ms frames
FRAME_SAMPLES = INPUT_SAMPLE_RATE_HZ // 50
# Past exchanges kept for the next replies
MAX_HISTORY = 8
# A camera frame or picture is shown with what the user says within this many seconds of it
IMAGE_TTL_S = 10.0
# An utterance this long gets the session's long_hold before the reply's first sound
LONG_UTTERANCE_S = 6.0
# The longest a verbatim text waits for the reply that is speaking
SAY_WAIT_S = 30.0
# A call the thinker decided on takes the turn once the user has been quiet this long. A call that takes no arguments
# (a command such as "stop", which the turn question may take for a pause) takes it whatever the turn question says;
# any other call only if the turn question gave this quiet at least CALL_MIN_FINISHED, so a pause in the middle of a
# sentence does not send half a task.
CALL_QUIET_MS = 300.0
CALL_MIN_FINISHED = 0.2
CALL_QUIET_POLL_S = 0.02


@dataclass
class Response:
    """One response of a reply: a reply that calls a tool goes on in a new response after the call."""

    response_id: str
    text_start: int = 0
    is_started: bool = False
    has_audio: bool = False
    calls: int = 0

    @property
    def item_id(self) -> str:
        return self.response_id + "-item"


def question_language(language: str, said: str, fixed: str = "auto") -> str:
    """The turn question is asked in the fixed language when one is set, else in the conversation's: that of what
    the assistant said last, else the session's."""
    if fixed in ("en", "zh"):
        return fixed
    if said:
        return "zh" if CJK.search(said) else "en"
    if language in ("en", "zh"):
        return language
    return "en"


class SophonV2Session:
    """One full-duplex session: turn-taking by the model's own turn question, replies that think while they speak,
    barge-in and a multi-turn history."""

    def __init__(self, brain: Brain, options: SophonV2Options, prompts: SophonV2Prompts, send: Send) -> None:
        self.brain = brain
        self.options = options
        self.prompts = prompts
        self.send = send
        self.session_id = uuid.uuid4().hex[:12]
        self.instructions = prompts.speaker_with("")
        self.thinker_instructions = prompts.thinker_with("")
        self.voice = options.voice
        # Text deltas name the reply text output_text, or output_audio_transcript for an audio-only session
        self.text_name = "output_text"
        self.is_text_only = False
        self.policy = TurnPolicy(options.turn_config())
        self.history: list[Exchange] = []
        self.last_said = ""
        self.replies = 0
        self.tasks: set[asyncio.Task[None]] = set()
        self.pending = np.zeros(0, np.float32)
        self.input_ms = 0.0
        # The newest picture and the input time it came at
        self.image: bytes | None = None
        self.image_ms = 0.0
        self.tools: list[dict[str, object]] = []
        # This session's engine options
        self.engine: dict[str, object] = {}
        # Calls waiting for the client's result, by call id
        self.calls: dict[str, asyncio.Future[str]] = {}
        # The lead-ins the session has heard (fill_once)
        self.fillers_heard: set[str] = set()
        # Verbatim texts are said one at a time; the user's voice stops the one being said and those queued
        self.say_lock = asyncio.Lock()
        self.say_generation = 0
        self.saying: asyncio.Task[None] | None = None
        # The response of the verbatim text being said, and why it was stopped
        self.say_response: str | None = None
        self.say_why = "barge_in"
        # When the audio sent so far ends at the listener
        self.audio_end = 0.0
        # Close does not wait for the reply tasks to notice; once closed, nothing starts.
        self.is_closed = False

    def configure(
        self,
        *,
        instructions: str | None = None,
        voice: str | None = None,
        tools: list[dict[str, object]] | None = None,
        engine: object = None,
        output_modalities: list[str] | None = None,
    ) -> None:
        """Settings from session.update; None leaves a setting as it is."""
        if instructions is not None:
            self.instructions = self.prompts.speaker_with(instructions)
            self.thinker_instructions = self.prompts.thinker_with(instructions)
        if voice:
            self.voice = voice
        if tools is not None:
            self.tools = [dict(tool) for tool in tools]
        if output_modalities is not None:
            self.text_name = "output_text" if "text" in output_modalities else "output_audio_transcript"
            # A session that asks for text alone gets no speech: nothing is synthesised and no audio event is sent.
            self.is_text_only = bool(output_modalities) and "audio" not in output_modalities
        self.engine = engine_options(engine, self.engine)
        self.policy.c.fallback = float(self.engine.get("fallback", self.options.fallback))
        self.policy.c.vad_k = float(self.engine.get("vad_k", self.policy.c.vad_k))

    def spawn(self, coroutine) -> asyncio.Task[None]:
        task = asyncio.create_task(coroutine)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return task

    def show(self, image: bytes) -> None:
        """A picture or camera frame: shown with what the user says within IMAGE_TTL_S of it."""
        self.image = image
        self.image_ms = self.input_ms

    async def hear(self, samples: np.ndarray) -> None:
        """16 kHz mono float32 audio of the user's side, in any length; the policy hears it in 20 ms frames."""
        self.pending = np.concatenate([self.pending, samples.astype(np.float32)])
        while len(self.pending) >= FRAME_SAMPLES and not self.is_closed:
            frame, self.pending = self.pending[:FRAME_SAMPLES], self.pending[FRAME_SAMPLES:]
            self.input_ms += FRAME_SAMPLES * 1000 / INPUT_SAMPLE_RATE_HZ
            await self.carry_out(self.policy.feed(frame))

    async def carry_out(self, actions: list[Action]) -> None:
        for action in actions:
            kind = action[0]
            if kind in ("start", "stop", "release", "resume"):
                record = action[1]
                logger.debug(
                    "%s: %s %s at %.2f s (%s)",
                    self.session_id,
                    kind,
                    record.get("response_id", "-"),
                    self.input_ms / 1000,
                    action[2] if len(action) > 2 else "",
                )
            if kind == "speech_started":
                await self.send(
                    {
                        "type": "input_audio_buffer.speech_started",
                        "item_id": f"item-{self.session_id}-user-{uuid.uuid4().hex[:8]}",
                        "audio_start_ms": int(self.input_ms),
                    }
                )
            elif kind == "long_voice":
                # The user has spoken over a verbatim say for barge_ms: it stops, and those queued are dropped.
                self.stop_saying()
            elif kind == "start":
                record = action[1]
                frames = record.pop("frames0")
                user = np.concatenate(frames) if frames else np.zeros(0, np.float32)
                self.begin(record, user, said="")
            elif kind == "stop":
                record, why = action[1], action[2]
                task = record.get("task")
                if isinstance(task, asyncio.Task) and not task.done():
                    record["why"] = why
                    task.cancel()
            elif kind == "ask":
                threshold, gen, frames = action[1], action[2], action[3]
                self.spawn(self.ask(threshold, gen, frames))
            elif kind == "release":
                event = action[1].get("released_event")
                if isinstance(event, asyncio.Event):
                    event.set()
            elif kind == "ask_side":
                gen, frames, said = action[1], action[2], action[3]
                self.spawn(self.ask_side(gen, frames, said))
            elif kind == "resume":
                record, cut = action[1], action[2]
                cut_record = cut["r"]
                if self.history and self.history[-1].user is cut_record.get("user"):
                    self.history.pop()
                self.begin(record, cut_record.get("user"), said=record["resume_said"])
                logger.info("%s: side talk over a reply -> it goes on", self.session_id)
            # drop_short only matters to the log.

    async def ask(self, threshold: float, gen: int, frames: list[np.ndarray]) -> None:
        probabilities = await self.turn_probabilities(frames, self.last_said)
        if probabilities is None:
            actions = self.policy.answer(None, 0.0, threshold, gen)
        else:
            actions = self.policy.answer(
                probabilities[FINISHED],
                probabilities[BACKCHANNEL],
                threshold,
                gen,
                ps=probabilities[SIDE_TALK] if len(probabilities) > SIDE_TALK else 0.0,
                answered_before=bool(self.history),
            )
        if not self.is_closed:
            await self.carry_out(actions)

    async def ask_side(self, gen: int, frames: list[np.ndarray], said: str) -> None:
        probabilities = await self.turn_probabilities(frames, said or self.last_said)
        if probabilities is None or len(probabilities) <= SIDE_TALK:
            actions = self.policy.answer_side(None, 0.0, gen)
        else:
            actions = self.policy.answer_side(probabilities[FINISHED], probabilities[SIDE_TALK], gen)
        if not self.is_closed:
            await self.carry_out(actions)

    async def turn_probabilities(self, frames: list[np.ndarray], said: str) -> list[float] | None:
        """P(option) in option order; None when the question failed, which the policy takes as no answer."""
        samples = np.concatenate(frames) if frames else np.zeros(0, np.float32)
        try:
            return await self.brain.turn_probabilities(
                samples,
                question_language(self.options.language, said, self.options.turn_question_language),
                said,
                self.options.turn_question_version,
            )
        except (RuntimeError, ValueError) as error:
            logger.warning("%s: the turn question failed: %r", self.session_id, error)
            return None

    def begin(self, record: Record, user: np.ndarray | None, said: str) -> None:
        if self.is_closed:
            return
        record["user"] = user
        if self.image is not None and self.input_ms - self.image_ms < IMAGE_TTL_S * 1000:
            record["image"] = self.image
        released = asyncio.Event()
        if record.get("released"):
            released.set()
        record["released_event"] = released
        record["task"] = self.spawn(self.run_reply(record, released, said))

    async def response_created(self, response: Response) -> None:
        await self.send(
            {
                "type": "response.created",
                "response": {"id": response.response_id, "object": "realtime.response", "status": "in_progress"},
            }
        )

    async def text_delta(self, response: Response, delta: str) -> None:
        await self.send(
            {
                "type": f"response.{self.text_name}.delta",
                "response_id": response.response_id,
                "item_id": response.item_id,
                "output_index": 0,
                "content_index": 0,
                "delta": delta,
            }
        )

    async def audio_delta(self, response: Response, samples: np.ndarray) -> None:
        response.has_audio = True
        pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
        await self.send(
            {
                "type": "response.output_audio.delta",
                "response_id": response.response_id,
                "item_id": response.item_id,
                "output_index": 0,
                "content_index": 0,
                "delta": base64.b64encode(pcm.tobytes()).decode("ascii"),
            }
        )

    async def response_done(self, response: Response, text: str, status: str, reason: str) -> None:
        """The text and audio parts end, then the response."""
        part = {
            "response_id": response.response_id,
            "item_id": response.item_id,
            "output_index": 0,
            "content_index": 0,
        }
        text_key = "text" if self.text_name == "output_text" else "transcript"
        await self.send({"type": f"response.{self.text_name}.done", **part, text_key: text})
        content: list[dict[str, Any]] = (
            [{"type": "output_text", "text": text}] if self.text_name == "output_text" else []
        )
        if response.has_audio:
            await self.send({"type": "response.output_audio.done", **part})
            content.append({"type": "output_audio", "transcript": text})
        await self.send(
            {
                "type": "response.done",
                "response": {
                    "id": response.response_id,
                    "object": "realtime.response",
                    "status": status,
                    "status_details": {"reason": reason},
                    "output": [
                        {
                            "id": response.item_id,
                            "object": "realtime.item",
                            "type": "message",
                            "role": "assistant",
                            "content": content,
                        }
                    ],
                },
            }
        )

    async def run_reply(self, record: Record, released: asyncio.Event, said: str) -> None:
        self.replies += 1
        user = record.get("user")
        conversation = Conversation(
            instructions=self.instructions,
            thinker_instructions=self.thinker_instructions,
            history=list(self.history),
            user=user if user is not None else np.zeros(0, np.float32),
            image=record.get("image"),
            language=self.options.language,
            tools=chat_tools(self.tools),
        )
        response = Response(f"resp-{self.session_id}-{self.replies}")
        record["response_id"] = response.response_id
        said_before = len(said)
        logger.debug(
            "%s: reply %d hears %.1f s, %d past exchanges (%s)",
            self.session_id,
            self.replies,
            len(user) / INPUT_SAMPLE_RATE_HZ if isinstance(user, np.ndarray) else 0.0,
            len(self.history),
            ", ".join(
                f"{len(e.user) / INPUT_SAMPLE_RATE_HZ:.1f}s" for e in self.history if isinstance(e.user, np.ndarray)
            ),
        )

        async def start() -> None:
            await released.wait()
            # The turn was taken while a verbatim text is being said (a word too short to stop it): this reply opens
            # once the say's response has ended, so two responses are never open at once.
            while self.say_response is not None and not self.is_closed:
                await asyncio.sleep(CALL_QUIET_POLL_S)
            long_hold = float(self.engine.get("long_hold", self.options.long_hold))
            user_seconds = len(user) / INPUT_SAMPLE_RATE_HZ if user is not None else 0.0
            if long_hold > 0 and not response.is_started and user_seconds >= LONG_UTTERANCE_S:
                # After a long utterance the first sound waits: if the user goes on, the reply is withdrawn unheard.
                await asyncio.sleep(long_hold)
            if not response.is_started:
                response.is_started = True
                record["is_started"] = True
                await self.response_created(response)

        async def finish(status: str, reason: str) -> None:
            await self.response_done(response, reply.result.said[response.text_start :], status, reason)

        async def split() -> None:
            """A call closes the response; the answer comes as a new one."""
            nonlocal response
            if not response.is_started:
                return
            await finish("completed", "function_call")
            self.replies += 1
            response = Response(f"resp-{self.session_id}-{self.replies}", text_start=len(reply.result.said))
            record["response_id"] = response.response_id
            record["is_started"] = False

        async def text(delta: str) -> None:
            record["said"] = reply.result.said
            await self.text_delta(response, delta)

        async def audio(samples: np.ndarray) -> None:
            record["sent"] = voice.sent_s
            self.audio_end = max(self.audio_end, voice.playback_end or 0.0)
            await self.audio_delta(response, samples)

        async def call(name: str, arguments: dict[str, object]) -> str:
            await start()
            response.calls += 1
            call_id = f"call_{uuid.uuid4().hex[:12]}"
            future: asyncio.Future[str] = asyncio.get_running_loop().create_future()
            self.calls[call_id] = future
            # Sending, closing the response and waiting for the result end together: however the call ends, nothing is
            # left waiting for it.
            try:
                await self.send(
                    {
                        "type": "response.function_call_arguments.done",
                        "response_id": response.response_id,
                        "item_id": f"{response.item_id}-call-{response.calls}",
                        "output_index": response.calls,
                        "call_id": call_id,
                        "name": name,
                        "arguments": json.dumps(arguments, ensure_ascii=False),
                    }
                )
                reply.call_sent()
                # The call closes its response now, whatever the speaker is doing (it may be holding a clause for the
                # thought): a client that waits for response.done before it answers the call is not kept waiting. A
                # talker that fails while the response plays out ends the call here: its result is not waited for,
                # and the reply's own loop, which checks the talker at every step, ends the response as failed.
                await reply.split_after_calls()
                return await asyncio.wait_for(asyncio.shield(future), reply_options.tool_wait)
            except asyncio.TimeoutError:
                return "error: the tool did not answer in time"
            finally:
                self.calls.pop(call_id, None)

        async def take_turn(is_command: bool) -> None:
            while not released.is_set() and not self.is_closed and self.policy.reply is record:
                finished = self.policy.finished_now()
                is_finished = finished is not None and finished >= CALL_MIN_FINISHED
                if (is_command or is_finished) and self.policy.in_utt and self.policy.sil_ms >= CALL_QUIET_MS:
                    if not is_finished:
                        # Only the command is due: the model has not said that the user is finished. The calls after
                        # it wait for the silence that ends a turn whatever the model says.
                        record["calls_wait_until"] = self.policy.t_sil + self.policy.c.fallback
                    await self.carry_out(self.policy.release_now("call"))
                    return
                else:
                    await asyncio.sleep(CALL_QUIET_POLL_S)
            wait_until = record.get("calls_wait_until")
            while (
                not is_command
                and isinstance(wait_until, float)
                and self.policy.now() < wait_until
                and not self.is_closed
                and self.policy.reply is record
            ):
                await asyncio.sleep(CALL_QUIET_POLL_S)

        async def hold_call() -> None:
            # The user has begun to speak over this reply and may be barging in: the call waits until that voice
            # stops the reply or falls quiet.
            while not self.is_closed and self.policy.pend is record and self.policy.in_utt and self.policy.sil_ms == 0:
                await asyncio.sleep(CALL_QUIET_POLL_S)

        voice = self.voice_class()(self.brain, self.voice, self.options.language, audio)
        reply_options = replace(
            self.options.reply_options(),
            tool_wait=float(self.engine.get("twait", TOOL_WAIT_S)),
            direct_tools=self.engine.get("direct_tools", DIRECT_TOOLS),
            silent_tools=self.engine.get("silent_tools", frozenset()),
            fill_once=bool(self.engine.get("fill_once", False)),
        )
        reply = Reply(
            brain=self.brain,
            conversation=conversation,
            voice=voice,
            options=reply_options,
            start=start,
            released=released,
            text=text,
            said=said,
            call=call,
            split=split,
            take_turn=take_turn,
            hold_call=hold_call,
            fillers_heard=self.fillers_heard,
        )
        response.text_start = said_before
        status, reason = "completed", "stop"
        try:
            await reply.run()
        except asyncio.CancelledError:
            status, reason = "cancelled", str(record.get("why") or "cancelled")
        except Exception as error:  # noqa: BLE001
            # Whatever failed (the thinker, the speaker or the talker), the response gets its terminal event.
            logger.warning("%s: reply %d failed: %r", self.session_id, self.replies, error)
            status, reason = "failed", "error"
        finally:
            await voice.cancel()
            self.end_reply(record, reply.result)
        if response.is_started and not self.is_closed:
            await finish(status, reason)

    async def answer_call(self, call_id: str, output: str) -> None:
        """The client's result of a call: the thinker goes on with it."""
        future = self.calls.get(call_id)
        if future is not None and not future.done():
            future.set_result(output)
        else:
            logger.info("%s: result of %s ignored: no call waits for it", self.session_id, call_id)

    def end_reply(self, record: Record, result: ReplyResult) -> None:
        """A reply the user heard goes into the history (unless it was merged back into the user's utterance)."""
        user = record.get("user")
        if record.get("released") and result.said.strip() and not record.get("merged") and user is not None:
            said = result.said
            if not self.engine.get("fill_hist", True):
                # Fillers the engine started are spoken but not kept, so later replies do not copy them.
                for filler in result.fillers:
                    said = said.replace(filler, "", 1)
            self.history.append(Exchange(user=user, assistant=said.strip()))
            self.history = self.history[-MAX_HISTORY:]
            self.last_said = result.said.strip()
        tail = self.audio_end - time.monotonic()
        if tail > 0 and not self.is_closed:
            # Audio sent but not yet played: the user can still barge into this reply until it has played.
            self.spawn(self.reply_done_after(record, tail))
        else:
            self.policy.reply_done(record)

    async def reply_done_after(self, record: Record, seconds: float) -> None:
        await asyncio.sleep(seconds)
        self.policy.reply_done(record)

    async def say(self, text: str) -> None:
        """Speak the text verbatim, as its own response, after the reply that is speaking now."""
        if not self.is_closed and text.strip():
            self.spawn(self.say_verbatim(text.strip(), self.say_generation))

    def voice_class(self) -> type[Voice]:
        return SilentVoice if self.is_text_only else Voice

    def stop_saying(self, why: str = "barge_in") -> None:
        """The user speaks, or the client cancels: the verbatim text being said stops, and those queued are
        dropped."""
        self.say_generation += 1
        self.say_why = why
        if self.saying is not None and not self.saying.done():
            self.saying.cancel()

    async def say_verbatim(self, text: str, generation: int) -> None:
        async with self.say_lock:
            if generation != self.say_generation or self.is_closed:
                return
            start = time.monotonic()
            while time.monotonic() - start < SAY_WAIT_S and (
                self.audio_end - time.monotonic() > 0.05 or self.is_replying()
            ):
                await asyncio.sleep(0.05)
            if generation != self.say_generation or self.is_closed:
                # The user spoke while this text waited for the reply before it.
                return
            self.replies += 1
            response = Response(f"resp-{self.session_id}-{self.replies}")

            async def audio(samples: np.ndarray) -> None:
                self.audio_end = max(self.audio_end, voice.playback_end or 0.0)
                await self.audio_delta(response, samples)

            voice = self.voice_class()(self.brain, self.voice, language_of(text, self.options.language), audio)
            await self.response_created(response)
            await self.text_delta(response, text)
            status, reason = "completed", "stop"
            self.saying = asyncio.current_task()
            self.say_response = response.response_id
            self.say_why = "barge_in"
            try:
                for sentence in sentences(text):
                    voice.add(sentence, is_first=True)
                await voice.finish()
                # Until its audio has played, the user or the client can still stop it.
                await voice.drain()
            except asyncio.CancelledError:
                status, reason = "cancelled", self.say_why
                await voice.cancel()
            except Exception as error:  # noqa: BLE001
                logger.warning("%s: a say failed: %r", self.session_id, error)
                status, reason = "failed", "error"
                await voice.cancel()
            finally:
                self.saying = None
            try:
                if self.is_closed:
                    return
                await self.response_done(response, text, status, reason)
            finally:
                # Only now may a reply open its own response.
                self.say_response = None
            if status == "completed" and self.history:
                # What the session said goes after the last reply, so later replies know it was said.
                last = self.history[-1]
                self.history[-1] = Exchange(user=last.user, assistant=(last.assistant + " " + text).strip())
                self.last_said = text

    def is_replying(self) -> bool:
        """A released reply that is still being said."""
        record = self.policy.reply
        if record is None or not record.get("released"):
            return False
        task = record.get("task")
        return isinstance(task, asyncio.Task) and not task.done()

    def reply_response(self) -> str | None:
        """The response of the reply that is running, if any."""
        record = self.policy.reply
        task = record.get("task") if record is not None else None
        if record is not None and isinstance(task, asyncio.Task) and not task.done():
            return str(record.get("response_id") or "") or None
        else:
            return None

    async def cancel(self, response_id: str | None = None) -> None:
        """response.cancel: without an id, whatever is active stops (a reply, a verbatim text); with one, only the
        response it names, and an id that names no active response is the client's mistake."""
        reply_id, say_id = self.reply_response(), self.say_response
        if response_id is not None and response_id not in (reply_id, say_id):
            raise ValueError(f"response.cancel: {response_id!r} is not an active response")
        if say_id is not None and response_id in (None, say_id):
            self.stop_saying("client_cancelled")
        if response_id is None or response_id == reply_id:
            for action in self.policy.cancel("client_cancelled"):
                await self.carry_out([action])

    async def clear(self) -> None:
        """input_audio_buffer.clear: the audio not yet in a taken turn is discarded (the part of a frame not yet
        heard, the utterance and its pre-roll), with the reply begun on it."""
        self.pending = np.zeros(0, np.float32)
        await self.carry_out(self.policy.clear())

    async def close(self) -> None:
        self.is_closed = True
        tasks = list(self.tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

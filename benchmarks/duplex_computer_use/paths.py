# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The compared paths: how each served model sees the screen and how its clicks come back.

A session's instructions replace the model's default ones, so every path starts with its default,
if the model has one. Every executed call gets the result ``ok``, which never says whether the
click was right.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Coroutine, Mapping
from dataclasses import dataclass, field
from typing import Literal

import pybase64 as base64

from benchmarks.duplex_computer_use.episode import HIT, Episode
from benchmarks.duplex_computer_use.screen import is_unreadable_click, parse_click_arguments, parse_clicks
from vllm_omni.benchmarks.duplex_session_inputs import SERVER_VAD_FRAME_MS, session_turn_detection
from vllm_omni.clients.duplex import (
    AudioFormat,
    DuplexClient,
    DuplexClientError,
    DuplexEvent,
    ErrorEvent,
    SessionConfig,
)
from vllm_omni.model_executor.models.sage_interaction.duplex.delegation import SAGE_INTERACTION_DEFAULT_INSTRUCTIONS

ToolTrace = Literal["calls", "ordered"]

SAMPLE_RATE = 16_000
LEAD_IN_S = 2.0
_SESSION_MARGIN_S = 60.0
_TOOL_REPLY_TIMEOUT_S = 5.0
CALL_RESULT = "ok"

_TASK = (
    "You operate a computer screen for the user. You see the screen as images and you hear the user. "
    "When the user asks for a square, click the centre of that square. The squares move after a click. "
    "When they have moved, click the requested square at its new place without waiting to be asked again. "
    "When the user asks for another square, switch to it. "
)
_COORDINATES = "x and y run from 0 to 1000, from the top left corner of the screen."

CLICK_TOOL = {
    "type": "function",
    "name": "click",
    "description": f"Click the screen at x, y. {_COORDINATES}",
    "parameters": {
        "type": "object",
        "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
        "required": ["x", "y"],
    },
}


@dataclass(frozen=True)
class PathOptions:
    """How to reach the server, and what a path may send it. ``reprompt_s`` and ``planner_*`` serve one path each."""

    url: str
    model: str
    frame_mode: str = "paired"
    frame_interval_ms: int = 1000
    unit_receipts: bool = True
    ref_audio: str | None = None
    temperature: float = 0.0
    reprompt_s: float = 1.0
    planner_url: str | None = None
    planner_model: str | None = None


@dataclass
class World:
    """The task, the frames shown and a trace of everything that happened."""

    episode: Episode
    trace: list[dict[str, object]] = field(default_factory=list)
    frames: int = 0
    recording: bool = field(default=False, init=False, repr=False)
    _moved_by: dict[str, object] | None = field(default=None, init=False, repr=False)

    def note(self, kind: str, at: float | None = None, **fields: object) -> dict[str, object]:
        """Add a row to the trace and return it."""
        row = {"at_s": time.monotonic() if at is None else at, "kind": kind, **fields}
        self.trace.append(row)
        return row

    def capture(self, source: str) -> tuple[bytes, dict[str, object]] | None:
        """Capture a frame only if a target remains after expiring elapsed deadlines."""
        now = time.monotonic()
        self.episode.tick(now)
        if self.episode.done:
            return None
        self.episode.frame_sent(now)
        self.frames += 1
        frame = self.note("frame", now, id=f"frame-{self.frames}", source=source, layout=self.episode.screen.layout)
        jpeg = self.episode.screen.jpeg()
        if self._moved_by is not None:
            # The screen may already have advanced again (another hit or a timeout).
            if self._moved_by["moved_to_layout"] == frame["layout"]:
                self._moved_by.update(first_frame_id=frame["id"], first_frame_at_s=now)
            self._moved_by = None
        return jpeg, frame

    def click(self, point: tuple[float, float], source: str, *, call_id: str | None = None) -> dict[str, object]:
        """Apply a click to the screen and note its outcome."""
        now = time.monotonic()
        self.episode.tick(now)
        layout = self.episode.screen.layout
        outcome = self.episode.click(*point, now)
        row = self.note("click", now, source=source, x=point[0], y=point[1], layout=layout, outcome=outcome)
        if call_id is not None:
            row["call_id"] = call_id
            if outcome == HIT:
                row["moved_to_layout"] = self.episode.screen.layout
                self._moved_by = None if self.episode.done else row
        return row


class Microphone:
    """Real-time PCM: queued speech, silence otherwise."""

    def __init__(self) -> None:
        self._pending = b""

    def say(self, pcm: bytes) -> float:
        self._pending += pcm
        return len(pcm) / 2 / SAMPLE_RATE

    def read(self, samples: int) -> bytes:
        chunk, self._pending = self._pending[: samples * 2], self._pending[samples * 2 :]
        return chunk.ljust(samples * 2, b"\0")


class _TrialClient(DuplexClient):
    """Mark tool arrival at subscriber dispatch, before the reader can run."""

    def __init__(self, options: PathOptions, config: SessionConfig, world: World, connect: object) -> None:
        super().__init__(
            options.url,
            model=options.model,
            config=config,
            reconnect=None,
            heartbeat_interval_s=None,
            connect=connect,
        )
        self._world = world
        self._received_calls: set[str] = set()
        self.vad_error: ErrorEvent | None = None

    async def _after_dispatch(self, event: DuplexEvent, data: dict[str, object]) -> None:
        if isinstance(event, ErrorEvent) and event.code == "server_vad_unavailable" and self.vad_error is None:
            self.vad_error = event
        if self._world.recording:
            self._world.note("server_event", event=_loggable(event))
            call_id = _complete_call_id(event)
            if call_id and call_id not in self._received_calls:
                self._received_calls.add(call_id)
                self._world.note("tool_call_received", for_call_id=call_id)
        await super()._after_dispatch(event, data)


class DuplexPath:
    """One session of a full-duplex model that writes its clicks as text (MiniCPM-o).

    The microphone never stops, so the server is told not to add silence units of its own. Speech
    output is acknowledged as played, because nobody listens and it would hold back the next turn.
    """

    tool_trace: ToolTrace | None = None
    follow_up_trigger = "the model"
    audio_chunk_ms = 200
    instructions = (
        f"Streaming Omni Conversation.\n\n{_TASK}"
        f"To click, reply with exactly click(x, y) and nothing else. {_COORDINATES} "
        "Stay silent when there is nothing to click."
    )

    def __init__(self, options: PathOptions, world: World, *, connect: object = None) -> None:
        self.options = options
        self.world = world
        self.client = _TrialClient(options, self.session_config(), world, connect)
        self._background_error: asyncio.Future[None] | None = None
        self._reply_done = asyncio.Event()
        self._reply_done.set()
        self._text: dict[str, str] = {}
        self._text_clicks: dict[str, int] = {}
        self._audio_bytes: dict[str, int] = {}
        self._frames: dict[object, dict[str, object]] = {}
        self._consumed: dict[str, object] | None = None
        self._unattributed: dict[str, list[dict[str, object]]] = {"speak": [], "delegate": []}

    def session_config(self) -> SessionConfig:
        return SessionConfig(
            modalities=("text",),
            instructions=self.instructions,
            temperature=self.options.temperature,
            overlap_policy="listen_only",
            extra_body=self.native_extra_body(),
        )

    def native_extra_body(self) -> dict[str, object]:
        body: dict[str, object] = {"force_listen_count": 0, "silence_continuation": False}
        if self.options.unit_receipts:
            body["unit_receipts"] = True
        return body

    async def run(self, voice: Mapping[str, Mapping[str, bytes]]) -> None:
        """Play one trial.

        Targets time out on the microphone's clock, which stops if an append never returns, so the
        whole session has a limit too. A click can close the episode before its reply reaches
        the server. Finish that reply and read errors and receipts through session close.
        """
        async with asyncio.timeout(self.world.episode.longest_s + _SESSION_MARGIN_S), self.client:
            self.world.note("session_started", session_id=self.client.session_id)
            self.world.recording = True
            self._background_error = asyncio.get_running_loop().create_future()
            reader = asyncio.create_task(self._read())
            speaker = asyncio.create_task(self._stream(voice))
            stopping = False
            try:
                done, _ = await asyncio.wait(
                    {reader, speaker, self._background_error}, return_when=asyncio.FIRST_COMPLETED
                )
                for task in done:
                    task.result()
                if not self.world.episode.done:
                    raise RuntimeError("the session ended before the task did")
                async with asyncio.timeout(_TOOL_REPLY_TIMEOUT_S):
                    await self._reply_done.wait()
                self.world.note("session_stopping")
                stopping = True
                await self.client.close()
                await reader
            finally:
                self.world.recording = False
                if not stopping:
                    self.world.note("session_stopping")
                await self.stop()
                self._background_error.cancel()
                for task in (reader, speaker):
                    task.cancel()
                await asyncio.gather(reader, speaker, return_exceptions=True)

    async def stop(self) -> None:
        """Cancel whatever the path itself started."""

    async def _answer(self, call: Mapping[str, object]) -> None:
        self._reply_done.clear()
        try:
            await self.client.send_function_call_output(str(call["call_id"]), CALL_RESULT)
        finally:
            self._reply_done.set()

    def _spawn(self, work: Coroutine[object, object, None]) -> asyncio.Task[None]:
        """Start work beside the session; its failure fails the trial instead of looking like a silent model."""

        def finished(task: asyncio.Task[None]) -> None:
            if task.cancelled():
                if task.cancelling():
                    return
                error: BaseException | None = RuntimeError("background operation was cancelled")
            else:
                error = task.exception()
            failed = self._background_error
            if error is not None and failed is not None and not failed.done():
                failed.set_exception(error)

        task = asyncio.create_task(work)
        task.add_done_callback(finished)
        return task

    async def _stream(self, voice: Mapping[str, Mapping[str, bytes]]) -> None:
        episode, microphone = self.world.episode, Microphone()
        chunk_s = self.audio_chunk_ms / 1000
        chunks_per_frame = max(1, round(self.options.frame_interval_ms / self.audio_chunk_ms))
        started = time.monotonic()
        self.world.note("microphone_started", started)
        chunk = 0
        next_chunk_at = started
        while not episode.done:
            chunk += 1
            next_chunk_at += chunk_s
            await asyncio.sleep(max(0.0, next_chunk_at - time.monotonic()))
            if episode.done:
                break
            pcm = microphone.read(round(SAMPLE_RATE * chunk_s))
            await self.send_input(pcm, end_us=chunk * self.audio_chunk_ms * 1000, frame=chunk % chunks_per_frame == 0)
            now = time.monotonic()
            episode.tick(now)
            colour = episode.wants_speech
            if colour is not None and now - started >= LEAD_IN_S:
                utterance = "first" if episode.target is None else "correction"
                next_chunk_at = now
                ends_at = now + microphone.say(voice[utterance][colour])
                episode.speak(ends_at=ends_at)
                self.world.note("speech", now, utterance=utterance, colour=colour, ends_at_s=ends_at)

    async def send_input(self, pcm: bytes, *, end_us: int, frame: bool) -> None:
        """Send one audio chunk; ``frame`` is set on the chunk that completes a frame interval."""
        if not frame:
            await self.client.append_audio(pcm)
            return
        paired = self.options.frame_mode == "paired"
        if not paired:
            await self.client.append_audio(pcm)
        capture = self.world.capture("camera")
        if capture is None:
            return
        jpeg, row = capture
        if paired:
            self._frames[end_us] = row
            await self.client.append_audio(pcm, video_frames=[base64.b64encode(jpeg).decode("ascii")])
            self.world.note("frame_sent", frame_id=row["id"], layout=row["layout"])
            return
        self._frames[row["id"]] = row
        await self.client.send(
            {
                "type": "input_audio_buffer.append",
                "event_id": row["id"],
                "video_frames": [base64.b64encode(jpeg).decode("ascii")],
            }
        )
        self.world.note("frame_sent", frame_id=row["id"], layout=row["layout"])

    async def _read(self) -> None:
        async for event in self.client.events():
            if not self.world.recording:
                return
            self.world.episode.tick(time.monotonic())
            if self.world.episode.done and event.type not in ("error", "input_audio_buffer.unit_done"):
                continue
            await self.on_event(event)

    async def on_event(self, event: DuplexEvent) -> None:
        response_id = event.response_id or ""
        if event.type in {"response.output_text.delta", "response.output_audio_transcript.delta"}:
            self._on_text(response_id, str(event.raw.get("delta") or ""))
        elif event.type in {"response.output_audio.delta", "response.audio.delta"}:
            self._audio_bytes[response_id] = self._audio_bytes.get(response_id, 0) + len(event.audio or b"")
        elif event.type == "response.done":
            self._end_text(response_id)
            if audio := self._audio_bytes.pop(response_id, 0):
                await self.client.ack_playback(
                    AudioFormat("pcm16", 24_000).duration_ms(audio),
                    response_id=response_id,
                    item_id=f"item_{response_id}",
                )
        elif event.type == "input_audio_buffer.unit_done":
            self._on_receipt(event.raw)

    def _on_text(self, response_id: str, delta: str) -> None:
        text = self._text[response_id] = self._text.get(response_id, "") + delta
        clicks = parse_clicks(text)
        for point in clicks[self._text_clicks.get(response_id, 0) :]:
            self.on_text_click(point)
        self._text_clicks[response_id] = len(clicks)

    def _end_text(self, response_id: str) -> None:
        text = self._text.get(response_id, "")
        if is_unreadable_click(text):
            self.world.note("unusable_action", text=text)

    def on_text_click(self, point: tuple[float, float]) -> None:
        self._unattributed["speak"].append(self.world.click(point, "text"))

    def _on_receipt(self, receipt: Mapping[str, object]) -> None:
        """Tie clicks to the newest frame the model had finished when their unit completed.

        A unit's text and calls are sent before its receipt, so a click belongs
        to the next receipt with its kind of decision. A unit makes at most one
        call, but its text can hold several clicks.
        """
        key = receipt.get("request_event_id") if receipt.get("modality") == "vision" else receipt.get("audio_end_us")
        self._consumed = self._frames.get(key, self._consumed)
        waiting = self._unattributed.get(str(receipt.get("decision")))
        if not waiting:
            return
        for click in waiting:
            if self._consumed is not None and self._consumed["at_s"] <= click["at_s"]:
                click["unit_frame"] = self._consumed["id"]
                click["unit_frame_layout"] = self._consumed["layout"]
                click["unit_frame_age_s"] = click["at_s"] - self._consumed["at_s"]
        waiting.clear()


class SagePath(DuplexPath):
    """Sage-Interaction alone: its ``delegate`` query is the click.

    Its default instructions are what teach it to listen, speak and delegate. A click it says
    aloud instead of delegating is noted as unusable, not applied.
    """

    instructions = (
        f"{SAGE_INTERACTION_DEFAULT_INSTRUCTIONS}\n\n{_TASK}"
        'Every click is a backend task: use <|delegate|> with the query "click(x, y)", '
        f'for example {{"query": "click(10, 990)"}}. {_COORDINATES} '
        "Do not speak. Use <|listen|> when there is nothing to click."
    )

    def session_config(self) -> SessionConfig:
        config = super().session_config()
        config.modalities = ("audio", "text")
        config.ref_audio = self.options.ref_audio
        config.playback_commit_policy = "ack_only"
        config.extra_body["realtime_tools"] = [{"type": "function", "name": "delegate"}]
        return config

    async def on_event(self, event: DuplexEvent) -> None:
        call = _function_call(event)
        if call is None:
            await super().on_event(event)
            return
        arguments = call.get("arguments")
        try:
            decoded = json.loads(arguments) if isinstance(arguments, str) else arguments
        except ValueError:
            decoded = None
        query = decoded.get("query") if isinstance(decoded, dict) else None
        click = self.on_delegate(str(query or ""))
        self._unattributed["delegate"] = [click] if click is not None else []
        await self._answer(call)

    def on_text_click(self, point: tuple[float, float]) -> None:
        self.world.note("unusable_action", text=f"spoken click at {point}")

    def on_delegate(self, query: str) -> dict[str, object] | None:
        points = parse_clicks(query)
        if not points:
            self.world.note("unusable_action", text=query)
            return None
        return self.world.click(points[0], "delegate")


class SagePlannerPath(SagePath):
    """Sage-Interaction hears the user and delegates; a second model looks and clicks on its own.

    The clicks are the planner's, so a delegate unit has none to attribute. A planner that never
    answers is a broken setup, not a slow model, so repeated errors end the trial.
    """

    follow_up_trigger = "the planner loop"
    instructions = (
        f"{SAGE_INTERACTION_DEFAULT_INSTRUCTIONS}\n\n"
        "You are the voice front end of a computer operator. You hear the user and see the screen as images. "
        "The operator is a backend that sees the same screen and does the clicking. When the user asks for something "
        "on the screen, use <|delegate|> once with the whole request, in plain words, as the query. When the user "
        "changes the request, delegate the new one. Do not speak. Use <|listen|> when the user has asked for nothing "
        "new."
    )
    planner_prompt = (
        "The user asked: {query}\nThis is the screen now. If the request needs a click now, reply with exactly "
        f"click(x, y) and nothing else. {_COORDINATES} Otherwise reply wait."
    )
    idle_s = 0.5
    max_errors_in_a_row = 5

    def __init__(self, options: PathOptions, world: World, *, connect: object = None, planner: object = None) -> None:
        super().__init__(options, world, connect=connect)
        if planner is None:
            from openai import AsyncOpenAI

            planner = AsyncOpenAI(base_url=options.planner_url, api_key="EMPTY", max_retries=0, timeout=10.0)
        self._planner = planner
        self._query: str | None = None
        self._loop: asyncio.Task[None] | None = None

    def on_delegate(self, query: str) -> None:
        self.world.note("delegated_task", text=query)
        if not query or query == self._query:
            return
        self._query = query
        if self._loop is not None:
            self._loop.cancel()
        self._loop = self._spawn(self._plan(query))

    async def _plan(self, query: str) -> None:
        errors = 0
        while (capture := self.world.capture("planner")) is not None:
            jpeg, frame = capture
            try:
                reply = await self._ask(query, jpeg)
            except Exception as exc:
                self.world.note("planner_error", error=repr(exc))
                errors += 1
                if errors == self.max_errors_in_a_row:
                    raise
                await asyncio.sleep(self.idle_s)
                continue
            errors = 0
            self.world.note("planner_reply", text=reply, frame=frame["id"])
            if self.world.episode.done:
                return
            points = parse_clicks(reply)
            if not points:
                if is_unreadable_click(reply):
                    self.world.note("unusable_action", text=reply)
                await asyncio.sleep(self.idle_s)
                continue
            click = self.world.click(points[0], "planner")
            click["unit_frame"], click["unit_frame_layout"] = frame["id"], frame["layout"]
            click["unit_frame_age_s"] = click["at_s"] - frame["at_s"]

    async def _ask(self, query: str, jpeg: bytes) -> str:
        image = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
        completion = await self._planner.chat.completions.create(
            model=self.options.planner_model,
            temperature=0.0,
            max_tokens=32,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": image}},
                        {"type": "text", "text": self.planner_prompt.format(query=query)},
                    ],
                }
            ],
        )
        return completion.choices[0].message.content or ""

    async def stop(self) -> None:
        if self._loop is not None:
            self._loop.cancel()
            await asyncio.gather(self._loop, return_exceptions=True)


class _ClickToolPath(DuplexPath):
    """Only a published call to the declared click tool can change the screen."""

    def on_text_click(self, point: tuple[float, float]) -> None:
        self.world.note("unusable_action", text=f"click at {point} in text")

    async def _on_click_call(self, call: Mapping[str, object]) -> None:
        """Apply a call of the declared ``click`` tool and answer it."""
        call_id = str(call["call_id"])
        point = parse_click_arguments(call.get("arguments")) if call.get("name") == "click" else None
        if point is None:
            row = self.world.note("unusable_action", call_id=call_id, text=str(call.get("arguments")))
        else:
            row = self.world.click(point, "tool", call_id=call_id)
        await self._answer(call)
        sent = self.world.note("tool_result_sent", for_call_id=call_id, moved_to_layout=row.get("moved_to_layout"))
        row["result_sent_at_s"] = sent["at_s"]


class NativeToolPath(_ClickToolPath):
    """A full-duplex model that calls the declared ``click`` tool while audio and frames keep coming.

    No model served here takes continuous audio and video, supports declared tools and goes on by
    itself after a call result, so everything assumed about such a model belongs in this class. It
    gets the session settings of :class:`DuplexPath`, and the client never sends ``response.create``.
    Left open: its default instructions, and which unit receipt a call belongs to, so a click gets
    no frame.
    """

    tool_trace: ToolTrace = "ordered"
    instructions = (
        _TASK + f"Always click with the click tool. {_COORDINATES} Stay silent when there is nothing to click."
    )

    def session_config(self) -> SessionConfig:
        config = super().session_config()
        config.extra_body["realtime_tools"] = [CLICK_TOOL]
        return config

    async def on_event(self, event: DuplexEvent) -> None:
        if (call := _function_call(event)) is not None:
            await self._on_click_call(call)
        else:
            await super().on_event(event)


class QwenVadPath(_ClickToolPath):
    """Qwen3-Omni behind server VAD: turns from speech, then a client-driven tool loop.

    The server answers a detected turn itself, but it can leave a turn or a request unanswered, for
    example while audio is still being applied. The client then asks again. Screenshots are only
    added while no response runs, because one made during a response would land between a call and
    its result.
    """

    tool_trace: ToolTrace = "calls"
    follow_up_trigger = "the client's tool loop"
    audio_chunk_ms = SERVER_VAD_FRAME_MS
    instructions = _TASK + f"Always click with the click tool. {_COORDINATES} Do not describe what you do."

    def __init__(self, options: PathOptions, world: World, *, connect: object = None) -> None:
        super().__init__(options, world, connect=connect)
        self._shown_layout: int | None = None
        self._speaking = False
        self._requested = False
        self._busy = False
        self._called = False
        self._next: asyncio.Task[None] | None = None

    async def run(self, voice: Mapping[str, Mapping[str, bytes]]) -> None:
        await super().run(voice)
        if error := self.client.vad_error:
            raise error.to_exception()

    def session_config(self) -> SessionConfig:
        return SessionConfig(
            modalities=("text",),
            instructions=self.instructions,
            temperature=self.options.temperature,
            overlap_policy="barge_in_on_speech",
            turn_detection=session_turn_detection("server_vad"),
            auto_response=False,
            extra_body={"realtime_tools": [CLICK_TOOL]},
        )

    async def send_input(self, pcm: bytes, *, end_us: int, frame: bool) -> None:
        await self.client.append_audio(pcm)
        idle = not self._busy and not self._requested
        if frame and idle and not self.world.episode.done and self._shown_layout != self.world.episode.screen.layout:
            await self._show_screen()

    async def _show_screen(self) -> None:
        """Add a fresh screenshot to the conversation.

        Old ones stay. Deleting an item moves later items in front of earlier
        tool calls in the prompt, because those calls are placed by position.
        """
        capture = self.world.capture("camera")
        if capture is None:
            return
        jpeg, frame = capture
        self._shown_layout = self.world.episode.screen.layout
        url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
        content = [{"type": "input_image", "image_url": url}]
        item = {"id": f"screen_{frame['id']}", "type": "message", "role": "user", "content": content}
        await self.client.send({"type": "conversation.item.create", "item": item})

    async def on_event(self, event: DuplexEvent) -> None:
        if event.type == "input_audio_buffer.speech_started":
            self._speaking = True
            self._disarm()
        elif event.type == "input_audio_buffer.speech_stopped":
            self._speaking = False
            self._arm(2 * self.options.reprompt_s)
        elif event.type == "response.created":
            self._busy, self._requested, self._called = True, False, False
            self._disarm()
        elif event.type == "response.done":
            self._end_text(event.response_id or "")
            self._busy = False
            if not self._speaking:
                self._arm(0.0 if self._called else self.options.reprompt_s)
        elif isinstance(event, ErrorEvent) and event.code == "server_vad_unavailable":
            raise event.to_exception()
        elif event.type == "error" and self._requested:
            self._requested = False
            if not self._busy and not self._speaking:
                self._arm(self.options.reprompt_s)
        elif (call := _function_call(event)) is not None:
            self._called = True
            await self._on_click_call(call)
        else:
            await super().on_event(event)

    def _disarm(self) -> None:
        """Retire both the planned request and its timeout when a turn supersedes it."""
        if self._next is not None:
            self._next.cancel()
        self._next = None
        self._requested = False

    def _arm(self, delay_s: float) -> None:
        self._disarm()
        self._next = self._spawn(self._continue(delay_s))

    async def _continue(self, delay_s: float) -> None:
        """Ask for the next action on a fresh frame: at once after a call, later when there was none."""
        while True:
            await asyncio.sleep(delay_s)
            if self.world.episode.done:
                return
            if delay_s:
                self.world.note("reprompt")
            self._requested = True
            try:
                await self._show_screen()
                self.world.episode.tick(time.monotonic())
                if self.world.episode.done:
                    self._requested = False
                    return
                await self.client.send({"type": "response.create"})
            except DuplexClientError as exc:
                self._requested = False
                self.world.note("client_error", error=repr(exc))
                return
            await asyncio.sleep(3 * self.options.reprompt_s)
            if not self._requested:
                return
            self._requested = False
            self.world.note("request_unanswered")
            delay_s = self.options.reprompt_s

    async def stop(self) -> None:
        if self._next is not None:
            self._next.cancel()
            await asyncio.gather(self._next, return_exceptions=True)


PATHS: dict[str, type[DuplexPath]] = {
    "minicpmo": DuplexPath,
    "sage": SagePath,
    "sage-planner": SagePlannerPath,
    "native-tools": NativeToolPath,
    "qwen-vad": QwenVadPath,
}


def _complete_call_id(event: DuplexEvent) -> str | None:
    """First complete payload is evidence for scoring, not permission to click."""
    if event.type == "response.function_call_arguments.done":
        payload = event.raw
    elif event.type in (
        "conversation.item.added",
        "conversation.item.created",
        "conversation.item.done",
        "response.output_item.added",
        "response.output_item.done",
    ):
        payload = event.raw.get("item")
        if not isinstance(payload, dict) or payload.get("type") != "function_call":
            return None
        if event.type != "response.output_item.done" and payload.get("status") != "completed":
            return None
    else:
        return None
    if event.type != "response.output_item.done" and not payload.get("arguments"):
        return None
    call_id = payload.get("call_id")
    return call_id if isinstance(call_id, str) else None


def _function_call(event: DuplexEvent) -> dict[str, object] | None:
    """The call the server published in an event. A repeat it held back is only in the trace."""
    if event.type != "response.output_item.done":
        return None
    item = event.raw.get("item")
    return item if isinstance(item, dict) and item.get("type") == "function_call" else None


def _loggable(event: DuplexEvent) -> dict[str, object]:
    raw = {key: value for key, value in event.raw.items() if key != "session"}
    if event.type in {"response.output_audio.delta", "response.audio.delta"}:
        raw["delta"] = f"<{len(event.audio or b'')} bytes>"
    return raw

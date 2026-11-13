# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""WebSocket handler for streaming text input TTS.

Accepts text incrementally via WebSocket. By default (split_granularity=none)
it buffers until input.done and generates audio once for the buffered input.
Opting into split_granularity=sentence or clause emits a TTS request at each
detected boundary so incremental STT/LLM clients can hear audio before flush.

Commitment mode withholds unresolved lexical and special-text suffixes. Complete
model input aggregates releases at confirmed boundaries into independent
requests; incremental model input forwards releases without segment aggregation.

Incremental model input delivers frontend text units to one continuous request.
It requires commitment text delivery. input.done closes the request's text
input; audio continues until the model drains. Clients must wait for session.done
before starting the next utterance.

input.done is a flush, not a close: it ends the current utterance and the
connection stays open, so the next utterance reuses the same connection
instead of paying another WebSocket handshake. A connection ends on
session.close, on the idle timeout, or when the client closes the socket.
The session config is sticky across flushes and can be replaced when the
current utterance has finished.

"Utterance" names one input.done cycle. sentence_index counts independent
TTS requests inside that cycle, whether produced by the optional linguistic
splitter or the commitment policy.

Protocol:
    Client -> Server:
        {"type": "session.config", ...}   # Session config (first message; repeatable)
        {"type": "session.ping"}          # Send optional keep alive ping message
        {"type": "input.text", "text": "..."} # Text chunks
        {"type": "input.done"}            # End of utterance, flush and keep connection open
        {"type": "session.close"}         # End of connection

    Server -> Client (default, word_timestamps=false):
        {"type": "audio.start", "utterance_index": 0, "sentence_index": 0,
         "sentence_text": "...", "format": "wav"}
        # With stream_audio=true, audio.start is sent with the first audio
        # chunk; for formats "pcm" and "wav" it also carries that audio's
        # "sample_rate" and "channels". PCM frames are s16le, interleaved.
        # Binary frames form one continuous byte stream. For WAV, that stream
        # begins with one 44-byte placeholder header before the PCM samples.
        <binary frame: audio bytes>
        ...
        {"type": "audio.done", "utterance_index": 0, "sentence_index": 0}
        {"type": "session.done", "utterance_index": 0, "total_sentences": N}
        {"type": "session.pong"} # Response to ping message
        {"type": "error", "message": "..."}
        # session.done ends the flushed utterance, not the connection.
        # utterance_index counts input.done flushes. sentence_index counts
        # TTS requests inside one flush (always 0 of 1 when split_granularity
        # is none; 0..N-1 when sentence/clause splitting is enabled).

    Server -> Client (when word_timestamps=true):
        {"type": "audio.start", "utterance_index": 0, "sentence_index": 0,
         "sentence_text": "...", "format": "pcm"}
        {"type": "audio.chunk", "utterance_index": 0, "sentence_index": 0, "chunk_id": 0,
         "audio_b64": "<base64 PCM>", "timestamps": null}
        ...
        {"type": "audio.chunk", "audio_b64": "", "timestamps": [{"word", "start_ms", "end_ms"}, ...]}
        {"type": "audio.done", "utterance_index": 0, "sentence_index": 0}
        # Audio is JSON base64 PCM (not binary). A trailing empty-audio chunk carries the
        # full sentence-relative alignment. timestamps: list = aligned, [] = silence, null = failed.
"""

import asyncio
import base64
import json
import time
from collections.abc import Awaitable, Callable
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import cast

import anyio
from fastapi import WebSocket, WebSocketDisconnect
from pydantic import ValidationError
from vllm.exceptions import VLLMValidationError
from vllm.logger import init_logger
from vllm.utils import random_uuid

from vllm_omni.entrypoints.openai.protocol.audio import (
    OpenAICreateSpeechRequest,
    StreamingSpeechSessionConfig,
)
from vllm_omni.entrypoints.openai.serving_speech import OmniOpenAIServingSpeech, _create_wav_header
from vllm_omni.entrypoints.openai.speech_text_splitter import SpeechTextSplitter
from vllm_omni.entrypoints.openai.speech_usage import SpeechOutputTokenCounter
from vllm_omni.entrypoints.openai.tts_adapters.base import IncrementalInputNotReadyError, IncrementalTTSInput
from vllm_omni.model_executor.stage_input_processors.streaming_text_frontend import (
    StreamingTextFrontend,
    StreamingTextFrontendConfig,
    get_streaming_text_frontend_factory,
)
from vllm_omni.utils.forced_aligner import extract_word_timestamps

logger = init_logger(__name__)

_DEFAULT_IDLE_TIMEOUT = 30.0  # seconds
_DEFAULT_CONFIG_TIMEOUT = 10.0  # seconds
_PCM_SAMPLE_RATE = 24000
_BYTES_PER_SAMPLE = 2  # 16-bit PCM, per channel
_MAX_CONFIG_MESSAGE_SIZE = 4 * 1024 * 1024  # allow large ref_audio payloads
_MAX_INPUT_TEXT_MESSAGE_SIZE = 128 * 1024
_MAX_COMMITMENT_UTTERANCE_CHARS = 128 * 1024
_MAX_COMMITMENT_PENDING_CHARS = 4096
_MAX_COMMITMENT_QUEUE_SIZE = 8
_MAX_INCREMENTAL_UTTERANCE_SECONDS = 300.0
_SEND_TIMEOUT_SECONDS = 10.0

_UTTERANCE_EOF = object()


class _SerializedWebSocket:
    """Serialize ASGI writes with bounded waits for the send lock and transport."""

    def __init__(self, websocket: WebSocket) -> None:
        self._websocket = websocket
        self._send_lock = asyncio.Lock()

    async def receive_text(self) -> str:
        return await self._websocket.receive_text()

    async def send_json(self, data: object) -> None:
        with anyio.fail_after(_SEND_TIMEOUT_SECONDS):
            async with self._send_lock:
                await self._websocket.send_json(data)

    async def send_bytes(self, data: bytes) -> None:
        with anyio.fail_after(_SEND_TIMEOUT_SECONDS):
            async with self._send_lock:
                await self._websocket.send_bytes(data)

    async def close(self) -> None:
        with anyio.fail_after(_SEND_TIMEOUT_SECONDS):
            async with self._send_lock:
                await self._websocket.close()


@dataclass
class _CommitmentUtterance:
    """Connection-local state for one incrementally committed utterance."""

    index: int
    config: StreamingSpeechSessionConfig
    frontend: StreamingTextFrontend
    # Frontend segments are staged here without awaiting so bounded synthesis
    # backpressure never blocks the sole WebSocket receive loop. The existing
    # utterance character limit bounds the total memory retained by this
    # otherwise unbounded ingress queue.
    ingress: asyncio.Queue[str | object] = field(default_factory=asyncio.Queue)
    queue: asyncio.Queue[str | object] = field(
        default_factory=lambda: asyncio.Queue(maxsize=_MAX_COMMITMENT_QUEUE_SIZE)
    )
    input_chars: int = 0
    started_sentences: int = 0
    failed: bool = False
    eof: bool = False
    producer_forwarded_eof: bool = False
    consumer_observed_eof: bool = False
    cancellation_event: asyncio.Event = field(default_factory=asyncio.Event, repr=False)
    producer: asyncio.Task[None] | None = None
    consumer: asyncio.Task[None] | None = None
    # ``worker`` owns the complete producer/consumer lifecycle and is the
    # authoritative completion signal observed by the receive loop.
    worker: asyncio.Task[None] | None = None
    active_request_ids: set[str] = field(default_factory=set)
    aborted_request_ids: set[str] = field(default_factory=set)


@dataclass
class _IncrementalUtterance:
    """Connection-local lifecycle for one incrementally fed model request."""

    index: int
    config: StreamingSpeechSessionConfig
    frontend: StreamingTextFrontend
    text: str = ""
    inputs: asyncio.Queue[str | None] = field(default_factory=asyncio.Queue)
    closed: asyncio.Future[None] = field(default_factory=lambda: asyncio.get_running_loop().create_future())
    failure: asyncio.Future[Exception] = field(default_factory=lambda: asyncio.get_running_loop().create_future())
    input_chars: int = 0
    worker: asyncio.Task[None] | None = None
    request_id: str | None = None
    start_sent: bool = False
    total_bytes: int = 0


class OmniStreamingSpeechHandler:
    """Handles WebSocket sessions for streaming text-input TTS.

    A connection carries one or more utterances. Text arrives incrementally.
    With split_granularity=none it is buffered until input.done and synthesized
    as one request. sentence/clause modes emit a request at each boundary,
    including before input.done. The connection outlives each utterance.
    Commitment mode uses semantic-readiness boundaries instead of the splitter.

    Args:
        speech_service: The existing TTS serving instance (reused for
            validation and audio generation).
        idle_timeout: Max seconds to wait for a message before closing.
        config_timeout: Max seconds to wait for the initial session.config.
    """

    def __init__(
        self,
        speech_service: OmniOpenAIServingSpeech,
        idle_timeout: float = _DEFAULT_IDLE_TIMEOUT,
        config_timeout: float = _DEFAULT_CONFIG_TIMEOUT,
    ) -> None:
        self._speech_service = speech_service
        self._idle_timeout = idle_timeout
        self._config_timeout = config_timeout

    async def handle_session(self, websocket: WebSocket) -> None:
        """Main loop for a single WebSocket connection.

        Serves any number of utterances. ``input.done`` flushes the current
        input utterance and leaves the connection open for the next one.
        Clients must wait for ``session.done`` before starting another utterance.
        Invalid messages after configuration are recoverable.
        """
        await websocket.accept()
        websocket = _SerializedWebSocket(websocket)  # type: ignore[assignment]

        config: StreamingSpeechSessionConfig | None = None
        splitter = SpeechTextSplitter("none")
        utterance_index = 0
        commitment: _CommitmentUtterance | None = None
        incremental: _IncrementalUtterance | None = None
        sentence_index = 0
        # An utterance is in progress from the first input.text until the next
        # input.done. Buffered text is not enough to detect it: sentence/clause
        # splitting can leave the buffer empty after emitting a unit.
        utterance_open = False

        try:
            while True:
                # A commitment worker owns all audio/session events for its
                # utterance. Reap it before accepting the next utterance.
                if commitment is not None and commitment.worker is not None and commitment.worker.done():
                    await commitment.worker
                    commitment = None
                if incremental is not None and incremental.worker is not None and incremental.worker.done():
                    await incremental.worker
                    await self._cleanup_incremental_utterance(incremental)
                    incremental = None

                try:
                    if config is not None and config.model_input_mode == "incremental":
                        raw, worker_finished = await self._receive_incremental_text(websocket, incremental)
                    else:
                        raw, worker_finished = await self._receive_text(
                            websocket,
                            timeout=self._config_timeout if config is None else self._idle_timeout,
                            commitment=commitment,
                        )
                    if worker_finished:
                        if incremental is not None:
                            await self._cleanup_incremental_utterance(incremental)
                            incremental = None
                        else:
                            commitment = None
                except asyncio.TimeoutError:
                    if config is None:
                        await self._send_error(websocket, "Timeout waiting for session.config")
                    else:
                        await self._send_error(
                            websocket, f"Idle timeout: no message received for the last {self._idle_timeout} seconds"
                        )
                    return

                msg = await self._parse_message(websocket, raw)
                if msg is None:
                    if config is None:
                        return  # Malformed handshake, connection closing
                    continue

                msg_type = msg.get("type")

                if msg_type == "session.config":
                    if utterance_open or commitment is not None or incremental is not None:
                        message = (
                            "session.config cannot be applied while an utterance is in progress; send input.done first"
                            if utterance_open
                            else "session.config cannot be applied while an utterance is active; "
                            "wait for session.done first"
                        )
                        await self._send_error(
                            websocket,
                            message,
                        )
                        continue
                    new_config = await self._build_config(websocket, msg)
                    if new_config is None:
                        if config is None:
                            return  # Error already sent, connection closing
                        continue  # Keep serving with the previous config
                    else:
                        logger.info("Streaming speech session configured: ")
                        if self._speech_service.request_logger is not None:
                            logger.debug("Debug mode entered")
                            max_log_len = self._speech_service.request_logger.max_log_len
                            debug_message = new_config.debug()
                            if max_log_len is not None and len(debug_message) > max_log_len:
                                index = 0
                                while index < len(debug_message):
                                    end = min(index + max_log_len, len(debug_message))
                                    msg = debug_message[index:end]
                                    logger.debug(msg)
                                    index = end
                            else:
                                logger.debug(debug_message)
                        else:
                            logger.info(new_config)

                    config = new_config
                    splitter = SpeechTextSplitter(config.split_granularity)

                elif msg_type == "session.ping":
                    await websocket.send_json({"type": "session.pong"})

                elif config is None:
                    await self._send_error(
                        websocket,
                        f"Expected session.config, got: {msg_type}",
                    )
                    return

                elif msg_type in ("input.text", "input.done") and config.model_input_mode == "incremental":
                    text = msg.get("text", "") if msg_type == "input.text" else ""
                    if not isinstance(text, str):
                        await self._send_error(websocket, "input.text requires a string value")
                        continue
                    if incremental is not None and incremental.closed.done():
                        await self._send_error(
                            websocket,
                            "Previous utterance is still active; wait for session.done",
                        )
                        continue
                    if msg_type == "input.text" and not text:
                        continue
                    if incremental is None:
                        if msg_type == "input.done":
                            await websocket.send_json(
                                {"type": "session.done", "utterance_index": utterance_index, "total_sentences": 0}
                            )
                            utterance_index += 1
                            continue
                        incremental = _IncrementalUtterance(
                            index=utterance_index,
                            config=config,
                            frontend=self._create_commitment_frontend(config),
                        )
                    if msg_type == "input.text":
                        await self._feed_incremental_text(websocket, incremental, text)
                    else:
                        await self._feed_incremental_text(websocket, incremental, "", final=True)
                        utterance_index += 1

                elif msg_type == "input.text":
                    text = msg.get("text", "")
                    if not isinstance(text, str):
                        await self._send_error(websocket, "input.text requires a string value")
                        continue
                    if config.text_input_mode == "commitment":
                        if commitment is not None and commitment.eof:
                            await self._send_error(
                                websocket,
                                "Previous utterance is still active; wait for session.done",
                            )
                            continue
                        if commitment is None:
                            commitment = self._start_commitment_utterance(
                                websocket,
                                config,
                                utterance_index,
                            )
                        await self._feed_commitment_text(websocket, commitment, text)
                        continue
                    if text:
                        utterance_open = True
                    for unit in splitter.feed(text):
                        await self._generate_and_send(
                            websocket,
                            config,
                            unit,
                            utterance_index=utterance_index,
                            sentence_index=sentence_index,
                        )
                        sentence_index += int(self._generation_precondition_error(config) is None)

                elif msg_type == "input.done":
                    if config.text_input_mode == "commitment":
                        if commitment is not None and commitment.eof:
                            await self._send_error(
                                websocket,
                                "input.done overlaps an utterance that is still active; wait for session.done",
                            )
                            continue
                        if commitment is None:
                            await websocket.send_json(
                                {
                                    "type": "session.done",
                                    "utterance_index": utterance_index,
                                    "total_sentences": 0,
                                }
                            )
                        else:
                            await self._finish_commitment_utterance(websocket, commitment)
                        utterance_index += 1
                        continue

                    for unit in splitter.flush():
                        await self._generate_and_send(
                            websocket,
                            config,
                            unit,
                            utterance_index=utterance_index,
                            sentence_index=sentence_index,
                        )
                        sentence_index += int(self._generation_precondition_error(config) is None)

                    await websocket.send_json(
                        {
                            "type": "session.done",
                            "utterance_index": utterance_index,
                            "total_sentences": sentence_index,
                        }
                    )
                    utterance_index += 1
                    sentence_index = 0
                    utterance_open = False

                elif msg_type == "session.close":
                    await self._cleanup_incremental_utterance(incremental)
                    incremental = None
                    await self._cleanup_commitment_utterance(commitment)
                    commitment = None
                    await websocket.close()
                    logger.info("Streaming speech session closed")
                    return

                else:
                    await self._send_error(
                        websocket,
                        f"Unknown message type: {msg_type}",
                    )

        except WebSocketDisconnect:
            logger.info("Streaming speech: client disconnected")
        except Exception as e:
            logger.exception("Streaming speech session error: %s", e)
            try:
                await self._send_error(websocket, f"Internal error: {e}")
            except Exception:
                logger.debug("Failed to send error to streaming speech client", exc_info=True)
        finally:
            await self._cleanup_incremental_utterance(incremental)
            await self._cleanup_commitment_utterance(commitment)

    async def _receive_incremental_text(
        self,
        websocket: WebSocket,
        state: _IncrementalUtterance | None,
    ) -> tuple[str, bool]:
        """Read control messages during drain without treating it as input idle."""
        if state is None or state.worker is None:
            return await asyncio.wait_for(websocket.receive_text(), self._idle_timeout), False
        worker = state.worker
        receive = asyncio.create_task(websocket.receive_text())
        try:
            done, _ = await asyncio.wait(
                {receive, worker},
                timeout=None if state.closed.done() else self._idle_timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not done:
                raise asyncio.TimeoutError
            if worker in done:
                await worker
            if receive in done:
                return receive.result(), worker.done()
            return await asyncio.wait_for(receive, self._idle_timeout), True
        finally:
            if not receive.done():
                receive.cancel()
            await asyncio.gather(receive, return_exceptions=True)

    async def _receive_text(
        self,
        websocket: WebSocket,
        *,
        timeout: float,
        commitment: _CommitmentUtterance | None,
    ) -> tuple[str, bool]:
        """Receive input while accounting for committed server work.

        Committed synthesis time is server work, not client idle time. Before
        EOF, both queue joins cover every staged, queued, or in-flight segment.
        After EOF, the worker itself is authoritative because it emits
        ``session.done``. The same receive task survives both transitions so a
        message arriving exactly as work settles cannot be lost.
        """
        if commitment is None or commitment.worker is None:
            return await asyncio.wait_for(websocket.receive_text(), timeout=timeout), False

        receive_task = asyncio.create_task(websocket.receive_text())
        join_task: asyncio.Task[None] | None = None
        try:
            if commitment.eof:
                server_work: asyncio.Task[None] = commitment.worker
            else:
                join_task = asyncio.create_task(self._wait_for_commitment_work(commitment))
                server_work = join_task

            # Always notice an unexpectedly terminated worker as well as the
            # normal EOF completion. Never cancel the worker from this helper.
            done, _ = await asyncio.wait(
                {receive_task, server_work, commitment.worker},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if receive_task in done:
                worker_finished = commitment.worker.done()
                if worker_finished:
                    await commitment.worker
                return receive_task.result(), worker_finished

            if commitment.worker in done:
                await commitment.worker
                worker_finished = True
            else:
                await server_work
                worker_finished = False

            # Server work has settled. Start a fresh, full idle window while
            # retaining the receive already in progress.
            raw = await asyncio.wait_for(receive_task, timeout=timeout)
            return raw, worker_finished
        finally:
            helper_tasks: list[asyncio.Task[str] | asyncio.Task[None]] = [receive_task]
            if join_task is not None:
                helper_tasks.append(join_task)
            for task in helper_tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*helper_tasks, return_exceptions=True)

    @staticmethod
    def _incremental_request(config: StreamingSpeechSessionConfig, text: str) -> OpenAICreateSpeechRequest:
        fields = config.model_dump(exclude={"text_input_mode", "model_input_mode", "split_granularity", "stream_audio"})
        return OpenAICreateSpeechRequest(**{**fields, "input": text, "stream": True})

    @staticmethod
    def _record_incremental_failure(state: _IncrementalUtterance, error: Exception) -> None:
        """Record the first failure without waiting for client I/O."""
        if state.failure.done():
            return
        state.failure.set_result(error)
        state.text = ""

    async def _feed_incremental_text(
        self, websocket: WebSocket, state: _IncrementalUtterance, text: str, *, final: bool = False
    ) -> None:
        if state.failure.done() and not final:
            await self._send_error(
                websocket,
                "input.text rejected: the current utterance has failed; send input.done",
            )
            return
        if not state.failure.done():
            try:
                if state.input_chars + len(text) > _MAX_COMMITMENT_UTTERANCE_CHARS:
                    raise ValueError(f"Incremental utterance exceeds {_MAX_COMMITMENT_UTTERANCE_CHARS} characters")
                state.input_chars += len(text)
                released = state.frontend.feed(text)
                if final:
                    released += state.frontend.finish()
                text = "".join(released)
                if state.worker is None:
                    state.text += text
                elif text:
                    state.inputs.put_nowait(text)
            except ValueError as exc:
                self._record_incremental_failure(state, exc)
        if final:
            state.closed.set_result(None)
        if state.worker is None:
            if state.text.strip() or final or state.failure.done():
                initial_text = state.text
                state.text = ""
                state.worker = asyncio.create_task(self._incremental_worker(websocket, state, initial_text, final))
        elif final:
            state.inputs.put_nowait(None)

    async def _take_incremental_input(self, state: _IncrementalUtterance) -> tuple[str, bool]:
        texts = []
        text = await state.inputs.get()
        while text is not None:
            texts.append(text)
            if state.inputs.empty():
                return "".join(texts), False
            text = state.inputs.get_nowait()
        return "".join(texts), True

    async def _incremental_input_pump(
        self,
        state: _IncrementalUtterance,
        model_input: IncrementalTTSInput,
        submitted: asyncio.Future[None],
        initial_final: bool,
    ) -> None:
        await submitted
        if initial_final:
            return
        while True:
            text, final = await self._take_incremental_input(state)
            if text or final:
                assert state.request_id is not None
                await model_input.append(state.request_id, text, final=final)
            if final:
                return

    async def _send_incremental_start(
        self, websocket: WebSocket, state: _IncrementalUtterance, audio_format: dict[str, int] | None = None
    ) -> None:
        if state.start_sent:
            return
        await websocket.send_json(
            {
                "type": "audio.start",
                "utterance_index": state.index,
                "sentence_index": 0,
                "format": "pcm",
                **(audio_format or {}),
            }
        )
        state.start_sent = True

    async def _incremental_audio_worker(
        self, websocket: WebSocket, state: _IncrementalUtterance, generator, tts_params
    ) -> str | None:
        assert state.request_id is not None
        audio_format: dict[str, int] = {}
        usage_acc = SpeechOutputTokenCounter()
        async with aclosing(
            self._speech_service._generate_pcm_chunks(
                generator,
                state.request_id,
                tts_params=tts_params,
                target_sample_rate=state.config.sample_rate,
                audio_format=audio_format,
                usage_acc=usage_acc,
            )
        ) as chunks:
            async for chunk in chunks:
                if chunk:
                    await self._send_incremental_start(websocket, state, audio_format)
                    await websocket.send_bytes(chunk)
                    state.total_bytes += len(chunk)
        return usage_acc.stage0_finish_reason

    async def _run_incremental_utterance(
        self,
        websocket: WebSocket,
        state: _IncrementalUtterance,
        initial_text: str,
        final: bool,
        ready: asyncio.Future[None],
    ) -> None:
        if not initial_text.strip():
            return
        adapter = self._speech_service._get_tts_adapter()
        assert adapter is not None
        request = self._incremental_request(state.config, initial_text)
        model_input = await adapter.create_incremental_input(request)
        request_id = f"speech-stream-{random_uuid()}"
        submitted = asyncio.get_running_loop().create_future()
        while True:
            try:
                request_id, generator, tts_params = await self._speech_service._prepare_speech_generation(
                    request,
                    request_id=request_id,
                    arrival_time=time.time(),
                    incremental_input=model_input,
                    input_complete=final,
                    submitted=submitted,
                )
                break
            except IncrementalInputNotReadyError:
                if final:
                    raise
                text, final = await self._take_incremental_input(state)
                request.input += text
        state.request_id = request_id
        ready.set_result(None)
        async with aclosing(generator):
            producer = asyncio.create_task(self._incremental_input_pump(state, model_input, submitted, final))
            consumer = asyncio.create_task(self._incremental_audio_worker(websocket, state, generator, tts_params))
            try:
                done, _ = await asyncio.wait({producer, consumer}, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    await task
                if consumer in done and not producer.done():
                    message = "Incremental generation ended before closing its text input"
                    finish_reason = consumer.result()
                    if finish_reason is not None:
                        message += f" (finish_reason={finish_reason})"
                    raise RuntimeError(message)
                await producer
                await consumer
                if not state.total_bytes:
                    raise RuntimeError("Incremental generation produced no audio")
            finally:
                for task in (producer, consumer):
                    if not task.done():
                        task.cancel()
                await asyncio.gather(producer, consumer, return_exceptions=True)

    async def _incremental_worker(
        self, websocket: WebSocket, state: _IncrementalUtterance, initial_text: str, final: bool
    ) -> None:
        if not state.failure.done():
            ready = asyncio.get_running_loop().create_future()
            operation = asyncio.create_task(
                self._run_incremental_utterance(websocket, state, initial_text, final, ready)
            )
            try:
                done, _ = await asyncio.wait(
                    (operation, state.failure, ready),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if ready in done:
                    done, _ = await asyncio.wait(
                        (operation, state.failure),
                        timeout=_MAX_INCREMENTAL_UTTERANCE_SECONDS,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                if state.failure in done:
                    raise state.failure.result()
                if not done:
                    raise asyncio.TimeoutError(
                        f"Incremental utterance exceeded {_MAX_INCREMENTAL_UTTERANCE_SECONDS:g} seconds"
                    )
                await operation
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                message = str(exc) or "Incremental streaming operation timed out"
                self._record_incremental_failure(state, RuntimeError(f"Incremental generation failed: {message}"))
            finally:
                if not ready.done():
                    ready.cancel()
                if not operation.done():
                    operation.cancel()
                await asyncio.gather(operation, return_exceptions=True)
        if state.request_id is not None:
            await self._send_incremental_start(websocket, state)
        if state.failure.done():
            await self._send_error(
                websocket,
                str(state.failure.result()),
                partial_audio=state.total_bytes > 0,
            )
        if state.request_id is not None:
            await websocket.send_json(
                {
                    "type": "audio.done",
                    "utterance_index": state.index,
                    "sentence_index": 0,
                    "total_bytes": state.total_bytes,
                    "error": state.failure.done(),
                }
            )
        await asyncio.shield(state.closed)
        await websocket.send_json(
            {"type": "session.done", "utterance_index": state.index, "total_sentences": int(state.start_sent)}
        )

    @staticmethod
    async def _cleanup_incremental_utterance(state: _IncrementalUtterance | None) -> None:
        if state is None:
            return
        if state.worker is not None:
            with anyio.CancelScope(shield=True):
                if not state.worker.done():
                    state.worker.cancel()
                await asyncio.gather(state.worker, return_exceptions=True)
        while not state.inputs.empty():
            state.inputs.get_nowait()
        for future in (state.closed, state.failure):
            if not future.done():
                future.cancel()
        state.text = ""

    @staticmethod
    async def _wait_for_commitment_work(state: _CommitmentUtterance) -> None:
        """Wait until all staged and accepted synthesis work has settled.

        The producer accounts for an ingress item only after either staging it
        in the bounded synthesis queue or intentionally skipping it after an
        utterance failure. Consequently, waiting ingress first and synthesis
        second has no transient gap in which active work looks idle.
        """
        await state.ingress.join()
        await state.queue.join()

    def _create_commitment_frontend(self, config: StreamingSpeechSessionConfig) -> StreamingTextFrontend:
        adapter = self._speech_service._get_tts_adapter()
        assert adapter is not None and adapter.text_commitment is not None
        assert config.language is not None
        factory = get_streaming_text_frontend_factory(adapter.text_commitment.profile)
        return factory(
            StreamingTextFrontendConfig(
                language=config.language,
                max_pending_chars=_MAX_COMMITMENT_PENDING_CHARS,
                aggregate_segments=config.model_input_mode == "complete",
            )
        )

    def _start_commitment_utterance(
        self,
        websocket: WebSocket,
        config: StreamingSpeechSessionConfig,
        utterance_index: int,
    ) -> _CommitmentUtterance:
        state = _CommitmentUtterance(
            index=utterance_index,
            config=config,
            frontend=self._create_commitment_frontend(config),
        )
        state.producer = asyncio.create_task(self._commitment_segment_producer(state))
        state.consumer = asyncio.create_task(self._commitment_worker(websocket, state))
        state.worker = asyncio.create_task(self._commitment_lifecycle(websocket, state))
        return state

    async def _feed_commitment_text(
        self,
        websocket: WebSocket,
        state: _CommitmentUtterance,
        text: str,
    ) -> None:
        if state.failed:
            await self._send_error(
                websocket,
                "input.text rejected: the current utterance has failed; send input.done",
            )
            return

        state.input_chars += len(text)
        if state.input_chars > _MAX_COMMITMENT_UTTERANCE_CHARS:
            await self._fail_commitment_input(
                websocket,
                state,
                f"Commitment utterance exceeds {_MAX_COMMITMENT_UTTERANCE_CHARS} characters",
            )
            return

        try:
            segments = state.frontend.feed(text)
        except ValueError as exc:
            await self._fail_commitment_input(websocket, state, str(exc))
            return
        self._enqueue_commitment_segments(state, segments)

    async def _finish_commitment_utterance(self, websocket: WebSocket, state: _CommitmentUtterance) -> None:
        if state.eof:
            return
        state.eof = True
        if not state.failed:
            try:
                self._enqueue_commitment_segments(state, state.frontend.finish())
            except ValueError as exc:
                # A composed frontend may discover invalid input during its
                # EOF flush. Report it before forwarding EOF/session.done.
                await self._fail_commitment_input(websocket, state, str(exc))
        state.ingress.put_nowait(_UTTERANCE_EOF)

    @staticmethod
    def _enqueue_commitment_segments(
        state: _CommitmentUtterance,
        segments: tuple[str, ...],
    ) -> None:
        """Stage complete frontend segments without interpreting their text."""
        if not state.failed:
            for segment in segments:
                # The independent producer absorbs bounded-queue backpressure
                # so control frames remain readable by the receive loop.
                state.ingress.put_nowait(segment)

    async def _fail_commitment_input(
        self,
        websocket: WebSocket,
        state: _CommitmentUtterance,
        message: str,
    ) -> None:
        if state.failed:
            return
        state.failed = True
        self._drop_queued_segments(state)
        await self._send_error(websocket, message)

    @staticmethod
    def _drain_commitment_queue(
        queue: asyncio.Queue[str | object],
        *,
        preserve_eof: bool,
    ) -> None:
        saw_eof = False
        while True:
            try:
                item = queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            else:
                # Every successful put contributes to queue.join(), including
                # an EOF marker removed and restored on a failure path.
                saw_eof = saw_eof or item is _UTTERANCE_EOF
                queue.task_done()
        if preserve_eof and saw_eof:
            queue.put_nowait(_UTTERANCE_EOF)

    @classmethod
    def _drop_queued_segments(
        cls,
        state: _CommitmentUtterance,
        *,
        preserve_eof: bool = True,
    ) -> None:
        # Keep a discovered EOF in its original queue. The producer may have
        # already finished after forwarding it to the bounded queue.
        cls._drain_commitment_queue(state.ingress, preserve_eof=preserve_eof)
        cls._drain_commitment_queue(state.queue, preserve_eof=preserve_eof)

    @staticmethod
    async def _commitment_segment_producer(state: _CommitmentUtterance) -> None:
        """Transfer committed segments into the bounded synthesis queue."""
        while True:
            item = await state.ingress.get()
            try:
                if item is _UTTERANCE_EOF:
                    await state.queue.put(item)
                    state.producer_forwarded_eof = True
                    return
                if not state.failed:
                    await state.queue.put(item)
            finally:
                # For ordinary work this happens only after the target put has
                # incremented its unfinished count, preserving idle accounting.
                state.ingress.task_done()

    async def _commitment_lifecycle(
        self,
        websocket: WebSocket,
        state: _CommitmentUtterance,
    ) -> None:
        """Observe both commitment tasks and emit terminal success once."""
        assert state.producer is not None
        assert state.consumer is not None
        children = {state.producer, state.consumer}
        try:
            done, pending = await asyncio.wait(children, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                await task  # Propagate child exceptions immediately.

            if state.consumer in done and not state.consumer_observed_eof:
                raise RuntimeError("Commitment synthesis consumer exited before observing EOF")
            if state.producer in done and not state.producer_forwarded_eof:
                role = "segment producer"
                raise RuntimeError(f"Commitment {role} exited before input.done")

            # Normal EOF lets either child finish first: the producer has
            # forwarded EOF, and the consumer exits only after receiving it.
            if pending:
                await asyncio.gather(*pending)
            if not state.producer_forwarded_eof or not state.consumer_observed_eof:
                raise RuntimeError("Commitment tasks exited without completing the EOF handoff")
        except Exception:
            # For an internal child failure, snapshot request IDs before
            # cancelling its sibling so generation cleanup cannot erase the
            # IDs needed for an engine abort. External cancellation is owned
            # by _cleanup_commitment_utterance and bypasses this block.
            state.cancellation_event.set()
            request_ids = tuple(state.active_request_ids)
            for task in children:
                if not task.done():
                    task.cancel()
            for request_id in request_ids:
                await self._abort_request_once(request_id, state.aborted_request_ids)
            await asyncio.gather(*children, return_exceptions=True)
            raise

        if state.eof and not state.cancellation_event.is_set():
            try:
                await websocket.send_json(
                    {
                        "type": "session.done",
                        "utterance_index": state.index,
                        "total_sentences": state.started_sentences,
                    }
                )
            except Exception:
                logger.debug(
                    "Failed to send session.done for utterance %d",
                    state.index,
                    exc_info=True,
                )

    async def _commitment_worker(
        self,
        websocket: WebSocket,
        state: _CommitmentUtterance,
    ) -> None:
        sentence_index = 0
        while True:
            item = await state.queue.get()
            try:
                if item is _UTTERANCE_EOF:
                    state.consumer_observed_eof = True
                    return
                if state.failed:
                    continue

                sentence_text = str(item)
                # Every count corresponds to an audio.start. Preconditions
                # which reject before audio.start therefore do not increment.
                precondition_error = self._generation_precondition_error(state.config)
                if precondition_error is not None:
                    await self._send_error(websocket, precondition_error)
                    state.failed = True
                    self._drop_queued_segments(state)
                    continue

                state.started_sentences += 1
                succeeded = await self._generate_and_send(
                    websocket,
                    state.config,
                    sentence_text,
                    utterance_index=state.index,
                    sentence_index=sentence_index,
                    active_request_ids=state.active_request_ids,
                    aborted_request_ids=state.aborted_request_ids,
                    suppress_done_on_cancel=True,
                    cancellation_event=state.cancellation_event,
                )
                sentence_index += 1
                if not succeeded:
                    state.failed = True
                    self._drop_queued_segments(state)
            finally:
                state.queue.task_done()

    async def _cleanup_commitment_utterance(
        self,
        state: _CommitmentUtterance | None,
    ) -> None:
        if state is None:
            return
        state.cancellation_event.set()
        request_ids = tuple(state.active_request_ids)
        tasks = tuple(task for task in (state.worker, state.producer, state.consumer) if task is not None)
        for task in tasks:
            if not task.done():
                # Mark and cancel first so an abort-induced generator
                # exception cannot race out terminal events after close.
                task.cancel()
        for request_id in request_ids:
            await self._abort_request_once(request_id, state.aborted_request_ids)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        # The producer and consumer account for items they already own in
        # their finally blocks. Drain leftovers only after both have stopped.
        self._drop_queued_segments(state, preserve_eof=False)

    async def _abort_request_once(self, request_id: str, aborted: set[str]) -> None:
        if request_id in aborted:
            return
        aborted.add(request_id)
        try:
            await self._speech_service.engine_client.abort(request_id)
        except Exception:
            logger.debug("Failed to abort streaming speech request %s", request_id, exc_info=True)

    async def _parse_message(self, websocket: WebSocket, raw: str) -> dict | None:
        """Decode one client message, or report why it was rejected.

        Size limits are per message type: session.config carries ref_audio
        payloads and gets the larger budget.
        """
        if len(raw) > max(_MAX_CONFIG_MESSAGE_SIZE, _MAX_INPUT_TEXT_MESSAGE_SIZE):
            await self._send_error(websocket, "WebSocket message too large")
            return None

        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            await self._send_error(websocket, "Invalid JSON message")
            return None

        if not isinstance(msg, dict):
            await self._send_error(websocket, "WebSocket messages must be JSON objects")
            return None

        if msg.get("type") == "session.config":
            if len(raw) > _MAX_CONFIG_MESSAGE_SIZE:
                await self._send_error(websocket, "session.config message too large")
                return None
        elif len(raw) > _MAX_INPUT_TEXT_MESSAGE_SIZE:
            await self._send_error(websocket, "input.text message too large")
            return None

        return msg

    async def _build_config(self, websocket: WebSocket, msg: dict) -> StreamingSpeechSessionConfig | None:
        """Validate a session.config message and its model."""
        try:
            config = StreamingSpeechSessionConfig(**{k: v for k, v in msg.items() if k != "type"})
            # Apply the /v1/audio/speech request rules (e.g. cache_salt format,
            # mutually exclusive references) before any text arrives.
            probe = self._speech_request(config, "ping")
        except (ValidationError, VLLMValidationError) as e:
            await self._send_error(websocket, f"Invalid session config: {e}")
            return None

        if config.model and hasattr(self._speech_service, "_check_model"):
            error = await self._speech_service._check_model(probe)
            if error is not None:
                await self._send_error(websocket, str(error))
                return None

        if config.sample_rate is not None:
            error = self._speech_service._validate_speech_sample_rate(probe)
            if error is not None:
                await self._send_error(websocket, error)
                return None

        if config.model_input_mode == "incremental":
            adapter = self._speech_service._get_tts_adapter()
            if adapter is None or not adapter.supports_incremental_input:
                await self._send_error(
                    websocket, "Incremental model input is not supported by the configured TTS model"
                )
                return None

        if config.text_input_mode == "commitment":
            adapter = self._speech_service._get_tts_adapter()
            capability = adapter.text_commitment if adapter is not None else None
            if capability is None:
                await self._send_error(
                    websocket,
                    "text_input_mode='commitment' is not supported by the configured TTS model",
                )
                return None
            if not isinstance(config.language, str) or config.language.casefold() not in {
                language.casefold() for language in capability.languages
            }:
                await self._send_error(
                    websocket,
                    "text_input_mode='commitment' requires "
                    + " or ".join(f"language={language!r}" for language in sorted(capability.languages)),
                )
                return None
            unsupported = None
            if config.split_granularity != "none":
                unsupported = "split_granularity must be 'none' in commitment mode"
            elif config.model_input_mode == "complete" and (
                not capability.independent_segments or capability.preserves_cross_segment_context
            ):
                unsupported = "M1 supports independent segments without cross-segment state only"
            elif capability.retry_failed_segments:
                unsupported = "M1 does not support retrying failed segments"
            elif config.stream_audio and not capability.streaming_audio:
                unsupported = "the commitment adapter does not support streaming audio"
            elif config.word_timestamps and not capability.word_timestamps:
                unsupported = "the commitment adapter does not support word timestamps"
            if unsupported is not None:
                await self._send_error(websocket, unsupported)
                return None
            try:
                get_streaming_text_frontend_factory(capability.profile)
            except ValueError as exc:
                await self._send_error(websocket, str(exc))
                return None

        return config

    @staticmethod
    def _speech_request(config: StreamingSpeechSessionConfig, text: str) -> OpenAICreateSpeechRequest:
        """Forward session options through the REST request's validation and merge rules."""
        return OpenAICreateSpeechRequest(
            input=text,
            stream=config.stream_audio,
            **config.model_dump(exclude={"text_input_mode", "split_granularity", "stream_audio"}),
        )

    def _generation_precondition_error(self, config: StreamingSpeechSessionConfig) -> str | None:
        if not config.word_timestamps:
            return None
        if not self._speech_service.forced_aligner_enabled:
            return (
                "word_timestamps=true but the server was launched without "
                "--forced-aligner; either restart the server with that flag "
                "or set word_timestamps=false in session.config."
            )
        response_format = config.response_format or "wav"
        if not (config.stream_audio and response_format == "pcm"):
            return (
                "word_timestamps=true requires stream_audio=true and "
                "response_format='pcm' (timestamps ride the per-sentence "
                "PCM audio.chunk stream)."
            )
        return None

    async def _generate_and_send(
        self,
        websocket: WebSocket,
        config: StreamingSpeechSessionConfig,
        sentence_text: str,
        *,
        utterance_index: int,
        sentence_index: int,
        active_request_ids: set[str] | None = None,
        aborted_request_ids: set[str] | None = None,
        suppress_done_on_cancel: bool = False,
        cancellation_event: asyncio.Event | None = None,
    ) -> bool:
        """Generate audio for a single sentence and send it over WebSocket.

        ``utterance_index`` identifies the flush this sentence belongs to and
        ``sentence_index`` its position inside that flush.
        """
        request_arrival_ts = time.time()
        request_start_s = time.perf_counter()
        response_format = config.response_format or "wav"

        # Reject unmet word-timestamps preconditions early with a clear reason.
        precondition_error = self._generation_precondition_error(config)
        if precondition_error is not None:
            await self._send_error(websocket, precondition_error)
            return False

        request = self._speech_request(config, sentence_text)

        start_payload = {
            "type": "audio.start",
            "utterance_index": utterance_index,
            "sentence_index": sentence_index,
            "sentence_text": sentence_text,
            "format": response_format,
        }
        if config.word_timestamps:
            start_payload["word_timestamps"] = True
        # Streamed PCM/WAV uses the model-native format, or sample_rate when
        # set. Its rate and channel count are known once the first chunk is
        # encoded, so audio.start is deferred to that point and states them; it
        # is sent bare if no audio arrives. Non-streamed responses still send it
        # before generation.
        describe_streamed_audio = config.stream_audio and response_format in ("pcm", "wav")
        audio_format: dict[str, int] = {}
        start_sent = False

        async def send_start() -> None:
            nonlocal start_sent
            if start_sent:
                return
            start_sent = True
            if describe_streamed_audio and audio_format:
                start_payload["sample_rate"] = audio_format["sample_rate"]
                start_payload["channels"] = audio_format["channels"]
            await websocket.send_json(start_payload)

        if not describe_streamed_audio:
            await send_start()

        total_bytes = 0
        generation_failed = False
        generation_cancelled = False
        request_id = f"speech-stream-{random_uuid()}"
        if active_request_ids is not None:
            active_request_ids.add(request_id)
        try:
            if config.stream_audio:
                prepared_request_id, generator, tts_params = await self._speech_service._prepare_speech_generation(
                    request,
                    request_id=request_id,
                    arrival_time=request_arrival_ts,
                )
                if prepared_request_id != request_id:
                    if active_request_ids is not None:
                        active_request_ids.discard(request_id)
                        active_request_ids.add(prepared_request_id)
                    request_id = prepared_request_id
                if config.word_timestamps:
                    total_bytes = await self._stream_audio_with_alignments(
                        websocket=websocket,
                        request_id=request_id,
                        generator=generator,
                        sentence_text=sentence_text,
                        utterance_index=utterance_index,
                        sentence_index=sentence_index,
                        language=config.language,
                        request_start_s=request_start_s,
                        request_arrival_ts=request_arrival_ts,
                        tts_params=tts_params,
                        target_sample_rate=config.sample_rate,
                        audio_format=audio_format,
                        send_start=send_start,
                    )
                else:
                    wav_header_pending = response_format == "wav"
                    async with aclosing(
                        self._speech_service._generate_pcm_chunks(
                            generator,
                            request_id,
                            request_start_s=request_start_s,
                            request_arrival_ts=request_arrival_ts,
                            tts_params=tts_params,
                            target_sample_rate=config.sample_rate,
                            audio_format=audio_format,
                        )
                    ) as stream:
                        async for chunk in stream:
                            await send_start()
                            if wav_header_pending:
                                sample_rate = audio_format.get("sample_rate")
                                channels = audio_format.get("channels")
                                if sample_rate is None or channels is None:
                                    raise ValueError(
                                        "First audio output must include sample rate and channel metadata "
                                        "for WAV streaming"
                                    )
                                chunk = (
                                    _create_wav_header(
                                        sample_rate=sample_rate,
                                        num_channels=channels,
                                        bits_per_sample=16,
                                    )
                                    + chunk
                                )
                                wav_header_pending = False
                            total_bytes += len(chunk)
                            await websocket.send_bytes(chunk)
            else:
                audio_bytes, _ = await self._speech_service._generate_audio_bytes(
                    request,
                    request_id=request_id,
                    request_arrival_ts=request_arrival_ts,
                )
                # This call leaves base64_encode=False, so the serving helper
                # returns bytes rather than its optional base64 string form.
                audio_bytes = cast(bytes, audio_bytes)
                total_bytes = len(audio_bytes)
                await websocket.send_bytes(audio_bytes)
        except WebSocketDisconnect:
            if request_id is not None:
                await self._abort_request_once(
                    request_id,
                    aborted_request_ids if aborted_request_ids is not None else set(),
                )
            raise
        except asyncio.CancelledError:
            generation_cancelled = True
            raise
        except Exception as e:
            if cancellation_event is not None and cancellation_event.is_set():
                generation_cancelled = True
            else:
                generation_failed = True
                logger.error(
                    "Generation failed for utterance %d, sentence %d: %s",
                    utterance_index,
                    sentence_index,
                    e,
                )
                try:
                    await send_start()
                except Exception:
                    logger.debug("Failed to send audio.start for sentence %d", sentence_index, exc_info=True)
                await self._send_error(
                    websocket,
                    f"Generation failed for utterance {utterance_index}, sentence {sentence_index}: {e}",
                    partial_audio=total_bytes > 0,
                )
        finally:
            if request_id is not None and active_request_ids is not None:
                active_request_ids.discard(request_id)
            try:
                cancellation_requested = cancellation_event is not None and cancellation_event.is_set()
                if not (suppress_done_on_cancel and (generation_cancelled or cancellation_requested)):
                    if not start_sent:
                        # Keep audio.start/audio.done paired when no audio was produced.
                        await send_start()
                    await websocket.send_json(
                        {
                            "type": "audio.done",
                            "utterance_index": utterance_index,
                            "sentence_index": sentence_index,
                            "total_bytes": total_bytes,
                            "error": generation_failed,
                        }
                    )
            except Exception:
                logger.debug("Failed to send audio.done for sentence %d", sentence_index, exc_info=True)
        return not generation_failed and not generation_cancelled

    async def _stream_audio_with_alignments(
        self,
        *,
        websocket: WebSocket,
        request_id: str,
        generator,
        sentence_text: str,
        utterance_index: int,
        sentence_index: int,
        request_start_s: float,
        request_arrival_ts: float,
        language: str | None = None,
        tts_params: dict | None = None,
        target_sample_rate: int | None = None,
        audio_format: dict[str, int] | None = None,
        send_start: Callable[[], Awaitable[None]] | None = None,
    ) -> int:
        """Stream PCM as JSON ``audio.chunk`` frames, aligned per sentence.

        Forward each PCM chunk live (``timestamps: null``). The forced-aligner
        pipeline stage (appended when the server is launched with
        ``--forced-aligner``) consumes the synthesized audio internally and its
        pooling output rides the same generator, so once the audio finishes we
        pull the word timestamps straight off that aligner output and emit a
        final empty-audio ``audio.chunk`` carrying them. Timestamps is ``null``
        when the aligner produced none; audio always flows regardless.
        """
        audio_bytes_seen = 0
        total_bytes = 0
        sample_rate = _PCM_SAMPLE_RATE
        chunk_id = 0
        # Receives the aligner stage's pooling output from the generator.
        collect: dict = {}
        audio_format = audio_format if audio_format is not None else {}

        def frame_bytes() -> int:
            return _BYTES_PER_SAMPLE * int(audio_format.get("channels", 1))

        async def send_chunk(
            chunk: bytes,
            chunk_sample_rate: int,
            timestamps_payload: list[dict] | None,
            chunk_start_ms: int,
            chunk_end_ms: int,
        ) -> None:
            nonlocal chunk_id
            if send_start is not None:
                await send_start()
            await websocket.send_json(
                {
                    "type": "audio.chunk",
                    "utterance_index": utterance_index,
                    "sentence_index": sentence_index,
                    "chunk_id": chunk_id,
                    "chunk_start_ms": chunk_start_ms,
                    "chunk_end_ms": chunk_end_ms,
                    "sample_rate": chunk_sample_rate,
                    "channels": int(audio_format.get("channels", 1)),
                    "audio_b64": base64.b64encode(chunk).decode("ascii"),
                    "timestamps": timestamps_payload,
                }
            )
            chunk_id += 1

        async with aclosing(
            self._speech_service._generate_pcm_chunks(
                generator,
                request_id,
                request_start_s=request_start_s,
                request_arrival_ts=request_arrival_ts,
                include_sample_rate=True,
                tts_params=tts_params,
                collect=collect,
                target_sample_rate=target_sample_rate,
                cumulative_audio=True,
                audio_format=audio_format,
            )
        ) as stream:
            async for chunk, chunk_sample_rate in stream:
                sample_rate = chunk_sample_rate
                chunk_start_ms = int(round((audio_bytes_seen / frame_bytes() / sample_rate) * 1000.0))
                audio_bytes_seen += len(chunk)
                chunk_end_ms = int(round((audio_bytes_seen / frame_bytes() / sample_rate) * 1000.0))
                total_bytes += len(chunk)
                # Audio first, timestamps after the whole sentence is aligned.
                await send_chunk(chunk, chunk_sample_rate, None, chunk_start_ms, chunk_end_ms)

        # Pull word timestamps off the aligner stage's pooling output (it rode
        # the same generator); extract_word_timestamps re-segments the sentence
        # text for the word strings when the aligner output doesn't carry them.
        aligner_res = collect.get("aligner_res")
        timestamps_payload = (
            extract_word_timestamps(aligner_res, sentence_text, language) if aligner_res is not None else None
        )
        sentence_end_ms = int(round((audio_bytes_seen / frame_bytes() / sample_rate) * 1000.0))
        await send_chunk(b"", sample_rate, timestamps_payload, 0, sentence_end_ms)

        return total_bytes

    @staticmethod
    async def _send_error(websocket: WebSocket, message: str, *, partial_audio: bool = False) -> None:
        """Send an error message to the client."""
        try:
            payload: dict[str, object] = {
                "type": "error",
                "message": message,
            }
            if partial_audio:
                payload.update(partial_audio=True, action="discard")
            await websocket.send_json(payload)
        except Exception:
            pass  # Connection may already be closed; safe to ignore

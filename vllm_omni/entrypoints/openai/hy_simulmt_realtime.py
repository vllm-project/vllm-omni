# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in replacement hypotheses on the Realtime WebSocket."""

import asyncio
import json
from collections.abc import Callable
from contextlib import suppress
from dataclasses import asdict
from time import monotonic
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

import pybase64
from anyio import CancelScope, ClosedResourceError
from fastapi import WebSocket
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.websockets import WebSocketDisconnect

from vllm_omni.entrypoints.hy_simulmt import Admission, InferenceBackend, SessionPhase, StreamingConfig
from vllm_omni.entrypoints.hy_simulmt_controller import ControllerEvent, StreamingSessionController
from vllm_omni.metrics.hy_simulmt import observe_delivery, observe_result, observe_session

if TYPE_CHECKING:
    from vllm.entrypoints.speech_to_text.base.serving import SpeechToTextBaseServing


class _Options(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class _Translation(_Options):
    language: Literal["zh", "en"]
    cadence_ms: int = 1600
    reset_ms: int = 30_000
    max_pending_requests: int = 2


class _Format(_Options):
    type: Literal["audio/pcm"] = "audio/pcm"
    rate: int = Field(default=16000, ge=16000, le=16000)
    channels: int = Field(default=1, ge=1, le=1)


class _Input(_Options):
    format: _Format = Field(default_factory=_Format)
    turn_detection: None = None


class _Audio(_Options):
    input: _Input = Field(default_factory=_Input)


class _Session(_Options):
    model: str
    translation: _Translation
    audio: _Audio = Field(default_factory=_Audio)
    output_modalities: list[str] = Field(default_factory=lambda: ["text"])


class HySimulMTRealtimeConnection:
    # One maximum PCM segment encoded as base64, plus bounded JSON metadata.
    MAX_MESSAGE_CHARS = 1_280_000 + 4096

    def __init__(
        self,
        websocket: WebSocket,
        backend: InferenceBackend,
        model_supported: Callable[[str], bool],
    ) -> None:
        self.websocket = websocket
        self._backend = backend
        self._model_supported = model_supported
        self._controller: StreamingSessionController | None = None
        self._audio_started = False
        self._last_final = ""
        self._completion_event_id: str | None = None
        self._terminal = asyncio.Event()
        # Serialize WebSocket writes and admission acknowledgements against
        # inference callbacks. This is transport backpressure, not an engine lock.
        self._writes = asyncio.Lock()
        self._connected = False

    async def handle_connection(self) -> None:
        await self.websocket.accept()
        self._connected = True
        reader = terminal = None
        try:
            await self._send({"type": "session.created", "id": f"sess_{uuid4().hex}"})
            reader = asyncio.create_task(self._read())
            terminal = asyncio.create_task(self._terminal.wait())
            done, _ = await asyncio.wait((reader, terminal), return_when=asyncio.FIRST_COMPLETED)
            if reader in done:
                await reader
        except (WebSocketDisconnect, OSError, ClosedResourceError):
            self._connected = False
        finally:
            # ASGI cancellation scopes can cancel every await after disconnect.
            # Cleanup must still reach the engine abort and await its release.
            with CancelScope(shield=True):
                for task in (reader, terminal):
                    if task is not None:
                        task.cancel()
                await asyncio.gather(*(t for t in (reader, terminal) if t is not None), return_exceptions=True)
                try:
                    if self._controller is not None:
                        try:
                            await self._controller.close()
                        finally:
                            observe_session(self._controller.counters)
                finally:
                    if self._connected:
                        # The peer can close as soon as it receives the terminal event.
                        with suppress(WebSocketDisconnect, OSError, ClosedResourceError):
                            await self.websocket.close()
                    self._connected = False

    async def _send(self, event: dict[str, object]) -> None:
        try:
            await self.websocket.send_json({"event_id": f"event_{uuid4().hex}", **event})
        except (WebSocketDisconnect, OSError, ClosedResourceError):
            self._connected = False
            self._terminal.set()
            raise

    async def _error(self, message: str, code: str, *, event_id: str | None = None) -> None:
        controller = self._controller
        await self._send(
            {
                "type": "error",
                "code": code,
                "error": message,
                "request_event_id": event_id,
                "retryable": code in ("backpressure", "audio_boundary"),
                "epoch": controller.session.epoch if controller else None,
                "segment_id": controller.session.segment_id if controller else None,
                "remaining_samples": controller.session.remaining_samples if controller else None,
            }
        )

    async def _read(self) -> None:
        while not self._terminal.is_set():
            incoming = await self.websocket.receive()
            if incoming["type"] == "websocket.disconnect":
                raise WebSocketDisconnect(incoming.get("code", 1000))
            message = incoming.get("text")
            async with self._writes:
                if self._terminal.is_set():
                    return
                event_id = None
                try:
                    if not isinstance(message, str):
                        raise ValueError("Send JSON text frames with base64 PCM audio")
                    if len(message) > self.MAX_MESSAGE_CHARS:
                        raise ValueError("message exceeds the maximum segment size")
                    event = json.loads(message)
                    if not isinstance(event, dict):
                        raise ValueError("event must be an object")
                    event_id = event.get("event_id")
                    if event_id is not None and (not isinstance(event_id, str) or not 1 <= len(event_id) <= 64):
                        event_id = None
                        raise ValueError("event_id must be a nonempty string of at most 64 characters")
                    if (
                        event.get("type") in ("input_audio_buffer.append", "input_audio_buffer.commit")
                        and event_id is None
                    ):
                        raise ValueError("audio commands require event_id")
                    await self._handle(event, event_id)
                except (ValueError, ValidationError) as exc:
                    # Do not echo validation input (which can contain PCM data).
                    message = "Invalid session configuration" if isinstance(exc, ValidationError) else str(exc)
                    await self._error(message, "invalid_request", event_id=event_id)

    async def _handle(self, event: dict[str, object], event_id: str | None) -> None:
        kind = event.get("type")
        if kind == "session.update":
            if self._audio_started:
                raise ValueError("session settings are frozen after audio starts")
            raw = event.get("session")
            if not isinstance(raw, dict):
                raise ValueError("session must be an object")
            raw = {"model": self.websocket.query_params.get("model"), **raw}
            settings = _Session.model_validate(raw)
            if settings.output_modalities != ["text"]:
                raise ValueError("output_modalities must be ['text']")
            if not self._model_supported(settings.model):
                raise ValueError("Unknown model")
            config = StreamingConfig(**settings.translation.model_dump())
            self._controller = StreamingSessionController(config, self._backend, self._emit)
            await self._send({"type": "session.updated", "session": settings.model_dump()})
            return
        controller = self._controller
        if controller is None:
            raise ValueError("Send session.update with session.translation.language first")
        if kind in ("input_audio_buffer.append", "input_audio_buffer.commit") and controller.session.phase in (
            SessionPhase.FINALIZING,
            SessionPhase.DRAINING,
        ):
            await self._error("Wait for final delivery before retrying", "backpressure", event_id=event_id)
            return
        if kind == "input_audio_buffer.append":
            encoded = event.get("audio")
            if not isinstance(encoded, str):
                raise ValueError("audio must be base64 PCM16")
            try:
                pcm = pybase64.b64decode(encoded, validate=True)
            except (ValueError, TypeError) as exc:
                raise ValueError("audio must be valid base64 PCM16") from exc
            if not pcm or len(pcm) % 2:
                raise ValueError("audio must contain positive whole PCM16 samples")
            if len(pcm) // 2 > controller.session.remaining_samples:
                await self._error("Append crosses reset boundary", "audio_boundary", event_id=event_id)
                return
            controller.append_pcm(pcm)
            self._audio_started = True
            await self._send(
                {
                    "type": "input_audio_buffer.appended",
                    "request_event_id": event_id,
                    "epoch": controller.session.epoch,
                    "segment_id": controller.session.segment_id,
                    "accepted_samples": len(pcm) // 2,
                    "remaining_samples": controller.session.remaining_samples,
                }
            )
        elif kind == "input_audio_buffer.commit":
            final = event.get("final", False)
            if type(final) is not bool:
                raise ValueError("commit.final must be a boolean")
            segment = controller.session.segment_id
            admission = controller.end_input() if final else controller.commit()
            if admission is Admission.BACKPRESSURE:
                await self._error("Finalization capacity exhausted; retry commit", "backpressure", event_id=event_id)
                return
            if final:
                self._completion_event_id = event_id
            if controller.session.phase is SessionPhase.CLOSED:
                await self._finish()
                return
            await self._send(
                {
                    "type": "input_audio_buffer.committed",
                    "request_event_id": event_id,
                    "epoch": controller.session.epoch,
                    "segment_id": segment,
                    "final": final,
                }
            )
        elif kind == "response.cancel":
            await controller.cancel()
            await self._send({"type": "response.done", "response": {"status": "cancelled"}})
            self._terminal.set()
        else:
            raise ValueError("Unsupported event type")

    async def _emit(self, event: ControllerEvent) -> None:
        ready_at = monotonic()
        observe_result(event)
        async with self._writes:
            if self._terminal.is_set():
                return
            if event.error is not None:
                await self._error("Translation inference failed", "processing_error")
                self._terminal.set()
                return
            hypothesis = event.hypothesis
            if hypothesis is None:
                return
            # A command can admit a newer revision while this callback waits
            # for a write. Revalidate with the sole revision authority.
            if self._controller is None or not self._controller.session.is_current(hypothesis.revision):
                return
            await self._send(
                {
                    "type": "transcription.segment",
                    **asdict(hypothesis.revision),
                    "text": hypothesis.text,
                    "text_mode": "replacement",
                }
            )
            observe_delivery(event, monotonic() - ready_at)
            if hypothesis.revision.status == "final":
                self._last_final = hypothesis.text
            # The controller holds the finalization barrier until this callback
            # returns, so graceful completion is still DRAINING during delivery.
            if (
                hypothesis.revision.status == "final"
                and self._controller is not None
                and self._controller.session.phase is SessionPhase.DRAINING
            ):
                await self._finish()

    async def _finish(self) -> None:
        await self._send(
            {
                "type": "transcription.done",
                "text": self._last_final,
                "request_event_id": self._completion_event_id,
            }
        )
        self._terminal.set()


async def handle_hy_simulmt_realtime(websocket: WebSocket, serving: "SpeechToTextBaseServing | None") -> bool:
    """Select only the Hy-SimulMT architecture; leave other routes unchanged."""
    if serving is None or "HYV3SpeechForCausalLM" not in (serving.model_config.hf_config.architectures or []):
        return False
    from vllm_omni.entrypoints.openai.hy_simulmt_backend import HySimulMTBackend

    connection = HySimulMTRealtimeConnection(websocket, HySimulMTBackend(serving), serving._is_model_supported)
    await connection.handle_connection()
    return True

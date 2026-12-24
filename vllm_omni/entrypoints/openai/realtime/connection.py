# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import asyncio
import json
from typing import Annotated, Any, get_args

import pybase64 as base64
from fastapi import WebSocketDisconnect
from openai.types import realtime as types
from openai.types.realtime.realtime_audio_input_turn_detection import SemanticVad, ServerVad
from opentelemetry import context
from pydantic import Field, StrictBool, TypeAdapter, ValidationError, ValidatorFunctionWrapHandler, WrapValidator
from vllm.logger import init_logger

from vllm_omni.engine.duplex.turn_detection import (
    SemanticVADUnavailableError,
    ServerVADUnavailableError,
    TurnDetectionConfig,
    TurnDetectionResult,
)
from vllm_omni.entrypoints.openai.realtime.turn.conversation import (
    MAX_INPUT_AUDIO_BUFFER_BYTES,
    SAMPLE_RATE_HZ,
    _RealtimeRequestError,
)
from vllm_omni.entrypoints.openai.realtime.turn.response import RESPONSE_CANCEL_NOT_ACTIVE as RESPONSE_CANCEL_NOT_ACTIVE
from vllm_omni.entrypoints.openai.realtime.turn.response import ResponseMixin
from vllm_omni.entrypoints.openai.realtime.turn.response import _ResolvedResponse as _ResolvedResponse
from vllm_omni.entrypoints.openai.realtime.turn.session import (
    HistoryLimitError,
    _gen_id,
    merge_session_config,
)
from vllm_omni.entrypoints.openai.realtime.turn.transcription import TranscriptionMixin
from vllm_omni.tracing import SessionTrace, capture_trace_headers

logger = init_logger(__name__)


class _RealtimeSessionCreateRequest(types.RealtimeSessionCreateRequest):
    """Realtime session request with the vLLM-Omni-only watermarking option."""

    watermarking: StrictBool = True


class _SessionUpdateEvent(types.SessionUpdateEvent):
    session: Annotated[
        _RealtimeSessionCreateRequest | types.RealtimeTranscriptionSessionCreateRequest,
        Field(discriminator="type"),
    ]


_SESSION_UPDATE_ADAPTER: TypeAdapter[_SessionUpdateEvent] = TypeAdapter(_SessionUpdateEvent)


def _route_client_event(value: Any, handler: ValidatorFunctionWrapHandler) -> Any:
    """Use the local SDK-derived event model for session.update frames."""
    if isinstance(value, dict) and value.get("type") == "session.update":
        return _SESSION_UPDATE_ADAPTER.validate_python(value, extra="ignore")
    return handler(value)


_CLIENT_EVENT_ADAPTER: TypeAdapter[types.RealtimeClientEvent] = TypeAdapter(
    Annotated[
        get_args(types.RealtimeClientEvent)[0],
        Field(discriminator="type"),
        WrapValidator(_route_client_event),
    ]
)


def _parse_client_event(text: str) -> types.RealtimeClientEvent:
    return _CLIENT_EVENT_ADAPTER.validate_json(text, extra="ignore")


def _client_event_id(text: str) -> str | None:
    """Recover a client event id from a frame that failed validation."""
    try:
        raw = json.loads(text)
    except (TypeError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None
    event_id = raw.get("event_id")
    return event_id if isinstance(event_id, str) else None


class TurnRealtimeConnection(ResponseMixin, TranscriptionMixin):
    """Own a turn-based Realtime socket and dispatch incoming client events."""

    async def handle_connection(self):
        provider = getattr(getattr(self.engine, "engine", None), "tracer_provider", None)
        token = None
        outcome = "disconnect"
        error_type = None
        if provider is not None:
            self._session_trace = SessionTrace(
                provider.get_tracer("vllm_omni"), self.session.session_id, capture_trace_headers(self.ws.headers)
            )
            token = context.attach(self._session_trace.context)
        try:
            await self.ws.accept()
            logger.info("[realtime] connection opened, session_id=%s", self.session.session_id)
            await self._send_session_created()

            while self._connected:
                try:
                    text = await self.ws.receive_text()
                except WebSocketDisconnect:
                    break
                try:
                    # #11074: a transcription session is requested through
                    # ``session.type: "transcription"``, which the client-event
                    # adapter rejects (``type`` is a ``Literal["realtime"]``).
                    # Absorb it — and the ``input_audio_transcription`` knobs —
                    # from the raw JSON before validating the rest.
                    text = self._absorb_transcription_session(text)
                    event = _parse_client_event(text)
                except ValidationError as exc:
                    error = exc.errors(include_url=False)[0]
                    await self._send_error(
                        error["msg"],
                        "invalid_event",
                        event_id=_client_event_id(text),
                        param=".".join(map(str, error["loc"])) or None,
                    )
                    continue
                except Exception:
                    await self._send_error(
                        "Invalid or unrecognized client event",
                        "invalid_event",
                        event_id=_client_event_id(text),
                    )
                    continue
                await self._dispatch_event(event)
        except asyncio.CancelledError:
            outcome = "cancelled"
            raise
        except Exception as exc:
            outcome, error_type = "error", type(exc).__name__
            logger.exception("Unhandled error in realtime connection")
            await self._send_error("Internal server error", "server_error", error_type="server_error")
        finally:
            try:
                await self._cleanup()
            finally:
                if self._session_trace is not None:
                    self._session_trace.end(outcome, error_type)
                if token is not None:
                    context.detach(token)

    async def _cleanup(self):
        self._connected = False
        await self._cancel_active_response()
        await self._cancel_active_transcription()
        logger.info("[realtime] connection closed, session_id=%s", self.session.session_id)

    async def _dispatch_event(self, event: types.RealtimeClientEvent):
        match event:
            case types.SessionUpdateEvent():
                handler = self._handle_session_update
            case types.InputAudioBufferAppendEvent():
                handler = self._handle_audio_append
            case types.InputAudioBufferCommitEvent():
                handler = self._handle_audio_commit
            case types.InputAudioBufferClearEvent():
                handler = self._handle_audio_clear
            case types.ResponseCreateEvent():
                handler = self._handle_response_create
            case types.ResponseCancelEvent():
                handler = self._handle_response_cancel
            case types.ConversationItemCreateEvent():
                handler = self._handle_item_create
            case types.ConversationItemDeleteEvent():
                handler = self._handle_item_delete
            case types.ConversationItemRetrieveEvent():
                handler = self._handle_item_retrieve
            case types.ConversationItemTruncateEvent():
                handler = self._handle_item_truncate
            case _:
                await self._send_error(
                    f"Unknown event type: {event.type}",
                    "invalid_event",
                    event_id=event.event_id,
                )
                return
        try:
            await handler(event)
        except Exception:
            logger.exception("Error handling event %s", event.type)
            await self._send_error(
                "Internal server error",
                "server_error",
                event_id=event.event_id,
                error_type="server_error",
            )

    async def _handle_session_update(self, event: types.SessionUpdateEvent):
        s = self.session
        candidate_config = merge_session_config(s.config, event.session)
        if (
            self._transcription_mode
            and self._pending_transcription_mode is False
            and isinstance(event.session, types.RealtimeSessionCreateRequest)
        ):
            # Switching from a transcription session back to realtime is a
            # mode change, not a partial audio update. Clear the old ASR
            # settings unless this update explicitly replaces them.
            update_audio = event.session.audio
            update_input = update_audio.input if update_audio is not None else None
            if update_input is None or "transcription" not in update_input.model_fields_set:
                audio = candidate_config.audio
                audio_input = audio.input if audio is not None else None
                if audio_input is not None:
                    audio_input.transcription = None
        try:
            candidate_config = self._sanitize_session_config(candidate_config)
        except _RealtimeRequestError as exc:
            await self._send_error(
                str(exc),
                exc.code,
                event_id=event.event_id if exc.client_event else None,
                param=exc.param,
            )
            return
        except ValueError as exc:
            await self._send_error(str(exc), "invalid_request_error", event_id=event.event_id)
            return
        try:
            turn_detection_config = self._build_turn_detection_config(candidate_config)
        except ValueError as exc:
            await self._send_error(str(exc), "unsupported_turn_detection", event_id=event.event_id)
            return

        turn_detector = self._turn_detector
        if turn_detection_config is None:
            # Keep buffered audio available for manual commit or clear, but
            # discard speech state owned by the detector being disabled.
            self._reset_turn_detection()
            turn_detector = None
        elif turn_detector is None:
            turn_detector = turn_detection_config.build_detector(
                self._vad_backend_provider,
                self._semantic_vad_backend_provider,
            )
        elif turn_detector.config != turn_detection_config:
            if turn_detector.config.type == turn_detection_config.type:
                turn_detector.reconfigure(turn_detection_config)
            else:
                # The replacement detector has not seen the current onset, so
                # drop the item id owned by the detector being replaced;
                # otherwise a later onset cannot report speech_started and the
                # buffered speech never commits.
                self._reset_turn_detection()
                turn_detector = turn_detection_config.build_detector(
                    self._vad_backend_provider,
                    self._semantic_vad_backend_provider,
                )

        s.config = candidate_config
        self._turn_detector = turn_detector
        self._commit_transcription_session()
        await self._send_session_updated()

    def _build_turn_detection_config(self, config: types.RealtimeSessionCreateRequest) -> TurnDetectionConfig | None:
        audio_input = config.audio.input if config.audio is not None else None
        turn_detection = audio_input.turn_detection if audio_input is not None else None
        if turn_detection is None:
            return None
        if isinstance(turn_detection, SemanticVad):
            if turn_detection.interrupt_response is False:
                raise ValueError("semantic_vad requires interrupt_response=true")
            return TurnDetectionConfig(
                type="semantic_vad",
                eagerness="auto" if turn_detection.eagerness is None else str(turn_detection.eagerness),
                create_response=True if turn_detection.create_response is None else turn_detection.create_response,
                interrupt_response=(
                    True if turn_detection.interrupt_response is None else turn_detection.interrupt_response
                ),
            )
        if not isinstance(turn_detection, ServerVad):
            raise ValueError("Only server_vad turn detection is supported")

        detector_config = TurnDetectionConfig(
            threshold=0.5 if turn_detection.threshold is None else float(turn_detection.threshold),
            prefix_padding_ms=(
                300 if turn_detection.prefix_padding_ms is None else int(turn_detection.prefix_padding_ms)
            ),
            silence_duration_ms=(
                500 if turn_detection.silence_duration_ms is None else int(turn_detection.silence_duration_ms)
            ),
            create_response=True if turn_detection.create_response is None else turn_detection.create_response,
            interrupt_response=(
                True if turn_detection.interrupt_response is None else turn_detection.interrupt_response
            ),
        )
        return detector_config

    def _reset_turn_detection(self) -> None:
        if self._turn_detector is not None:
            self._turn_detector.reset()
        self._speech_item_id = None

    async def _handle_audio_append(self, event: types.InputAudioBufferAppendEvent):
        if not event.audio:
            return
        try:
            audio_bytes = self._decode_pcm16(event.audio)
            if len(self.session.input_audio_buffer) + len(audio_bytes) > MAX_INPUT_AUDIO_BUFFER_BYTES:
                limit_mib = MAX_INPUT_AUDIO_BUFFER_BYTES // (1024 * 1024)
                raise ValueError(f"Input audio buffer exceeds the {limit_mib} MiB limit")
        except ValueError as exc:
            await self._send_error(str(exc), "invalid_request_error", event_id=event.event_id)
            return

        detector = self._turn_detector
        result: TurnDetectionResult | None = None
        if detector is not None:
            try:
                result = await asyncio.to_thread(
                    detector.process,
                    event.audio,
                    fmt="pcm16",
                    sample_rate_hz=SAMPLE_RATE_HZ,
                )
            except SemanticVADUnavailableError as exc:
                self._turn_detector = None
                self._speech_item_id = None
                await self._send_error(str(exc), "semantic_vad_unavailable", event_id=event.event_id)
                return
            except ServerVADUnavailableError as exc:
                self._turn_detector = None
                self._speech_item_id = None
                await self._send_error(str(exc), "server_vad_unavailable", event_id=event.event_id)
                return
            except ValueError as exc:
                await self._send_error(str(exc), "bad_audio", event_id=event.event_id)
                return

        # Limitation: this buffer retains all appended audio until commit.
        # prefix_padding_ms only adjusts speech_started.audio_start_ms; it does
        # not trim earlier silence from the audio item.
        self.session.input_audio_buffer.extend(audio_bytes)
        if result is not None:
            await self._handle_turn_detection_result(result)

    async def _handle_turn_detection_result(self, result: TurnDetectionResult) -> None:
        detector = self._turn_detector
        assert detector is not None, "turn detection results require an active detector"

        coalesced_stop_restart = result.speech_started and result.speech_stopped and result.speech_active
        if coalesced_stop_restart and self._speech_item_id is not None:
            # Keep the existing item open; a later standalone stop will close it.
            return

        if result.speech_started and self._speech_item_id is None:
            self._speech_item_id = _gen_id("item")
            await self._send_event(
                types.InputAudioBufferSpeechStartedEvent(
                    event_id=_gen_id("evt"),
                    type="input_audio_buffer.speech_started",
                    audio_start_ms=result.audio_start_ms or 0,
                    item_id=self._speech_item_id,
                )
            )
            if detector.config.interrupt_response:
                await self._cancel_active_response()

        if coalesced_stop_restart:
            # The normal start path above opened an item. Keep it open because
            # speech is active again; a later standalone stop will close it.
            return

        if not result.speech_stopped:
            return

        item_id = self._speech_item_id or _gen_id("item")
        await self._send_event(
            types.InputAudioBufferSpeechStoppedEvent(
                event_id=_gen_id("evt"),
                type="input_audio_buffer.speech_stopped",
                audio_end_ms=result.audio_end_ms or 0,
                item_id=item_id,
            )
        )
        if not result.should_commit:
            return

        item = await self._commit_audio_buffer(item_id=item_id)
        if item is None:
            return
        self._maybe_enqueue_transcription(item)
        if self._transcription_mode:
            # #11074: create_response only gates the conversation response a
            # transcription session never creates, so VAD turns committed
            # under create_response=false must still reach ASR.
            return
        if result.create_response:
            if self.session.active_response is not None and not detector.config.interrupt_response:
                await self._send_error(
                    "Cannot create an automatic response while another response is still in progress",
                    "invalid_request_error",
                )
                return
            await self._handle_response_create(
                types.ResponseCreateEvent(
                    type="response.create",
                    event_id=None,
                    response=None,
                )
            )

    async def _commit_audio_buffer(
        self,
        event_id: str | None = None,
        item_id: str | None = None,
    ) -> types.RealtimeConversationItemUserMessage | None:
        """Commit buffered audio and announce the conversation item."""
        try:
            s = self.session
            if len(s.input_audio_buffer) == 0:
                return None
            audio = base64.b64encode(s.input_audio_buffer).decode("ascii")
            item = types.RealtimeConversationItemUserMessage(
                type="message",
                role="user",
                status="completed",
                id=item_id,
                content=[{"type": "input_audio", "audio": audio}],
            )
            try:
                s.insert_item(item)
            except HistoryLimitError as exc:
                s.input_audio_buffer.clear()
                await self._send_error(str(exc), "invalid_request_error", event_id=event_id)
                return None
            s.input_audio_buffer.clear()
            idx = self.session.find_item_index(item.id)
            previous_item_id = self.session.items[idx - 1].id if idx else None
            await self._send_event(
                types.InputAudioBufferCommittedEvent(
                    event_id=_gen_id("evt"),
                    type="input_audio_buffer.committed",
                    item_id=item.id,
                    previous_item_id=previous_item_id,
                )
            )
            # Do not echo the client's potentially large audio payload.
            wire_item = item.model_copy(update={"content": []})
            await self._send_conversation_item_added_and_done(wire_item, previous_item_id)
            return item
        finally:
            self._reset_turn_detection()

    async def _handle_audio_commit(self, event: types.InputAudioBufferCommitEvent):
        s = self.session
        if len(s.input_audio_buffer) == 0:
            await self._send_error(
                "Input audio buffer is empty",
                "invalid_request_error",
                event_id=event.event_id,
            )
            return

        item = await self._commit_audio_buffer(event.event_id, item_id=self._speech_item_id)
        if item is not None:
            self._maybe_enqueue_transcription(item)

    async def _handle_audio_clear(self, event: types.InputAudioBufferClearEvent):
        self.session.input_audio_buffer.clear()
        self._reset_turn_detection()
        await self._send_event(
            types.InputAudioBufferClearedEvent(
                event_id=_gen_id("evt"),
                type="input_audio_buffer.cleared",
            )
        )


OpenAIFullDuplexConnection = TurnRealtimeConnection

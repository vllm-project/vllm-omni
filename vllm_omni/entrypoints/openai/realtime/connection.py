# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import asyncio
import binascii
import io
import json
import time
import warnings
import wave
from contextlib import aclosing
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, get_args

import numpy as np
import pybase64 as base64
from fastapi import WebSocket, WebSocketDisconnect
from openai.types import realtime as types
from openai.types.chat import (
    ChatCompletionContentPartImageParam,
    ChatCompletionContentPartInputAudioParam,
    ChatCompletionContentPartParam,
    ChatCompletionContentPartTextParam,
    ChatCompletionMessageParam,
    ChatCompletionUserMessageParam,
)
from openai.types.chat.chat_completion_content_part_image_param import ImageURL
from openai.types.chat.chat_completion_content_part_input_audio_param import InputAudio
from openai.types.realtime.realtime_audio_config_output import Voice
from openai.types.realtime.realtime_audio_input_turn_detection import SemanticVad, ServerVad
from openai.types.realtime.realtime_response_create_audio_output import OutputVoiceID
from openai.types.realtime.realtime_response_create_mcp_tool import RealtimeResponseCreateMcpTool
from openai.types.realtime.realtime_tools_config_union import Mcp
from openai.types.responses.tool_choice_mcp import ToolChoiceMcp
from opentelemetry import context, trace
from pydantic import Field, StrictBool, TypeAdapter, ValidationError, ValidatorFunctionWrapHandler, WrapValidator
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionNamedToolChoiceParam,
    ChatCompletionRequest,
    ChatCompletionToolsParam,
)
from vllm.exceptions import VLLMValidationError
from vllm.logger import init_logger
from vllm.sampling_params import RequestOutputKind, SamplingParams

if TYPE_CHECKING:
    from vllm.inputs import EngineInput

from vllm_omni.engine.duplex.turn_detection import (
    SemanticVADUnavailableError,
    ServerVADUnavailableError,
    SileroVADBackendProvider,
    SmartTurnBackendProvider,
    TurnDetectionConfig,
    TurnDetectionResult,
    TurnDetector,
)
from vllm_omni.entrypoints.async_omni import AsyncOmni
from vllm_omni.entrypoints.openai.audio_utils_mixin import AudioMixin
from vllm_omni.entrypoints.openai.realtime.session import (
    ActiveResponse,
    AudioFullDuplexSessionState,
    HistoryLimitError,
    ResponseUsage,
    _gen_id,
    merge_session_config,
)
from vllm_omni.entrypoints.transcription import SameModelTranscriber, TranscriptionSettings
from vllm_omni.protocol.realtime.session import (
    MAX_PENDING_TRANSCRIPTIONS,
    TRANSCRIPTION_TIMEOUT_S,
    TranscriptionEmptyError,
    transcription_update,
)
from vllm_omni.tracing import SessionTrace, capture_trace_headers
from vllm_omni.utils.audio import audio_chunk_sample_rate
from vllm_omni.utils.audio_resample import StreamingAudioResampler
from vllm_omni.utils.speakers import (
    get_supported_speakers,
    set_prompt_speaker,
    validate_requested_speaker,
)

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


_MCP_UNSUPPORTED_MESSAGE = "Remote MCP tools are not supported"

# The Realtime PCM contract is mono signed PCM16 at 24 kHz.
SAMPLE_RATE_HZ = 24000
BYTES_PER_SAMPLE_PCM16 = 2
# OpenAI's Realtime contract allows playback speed in this range.
MIN_OUTPUT_SPEED = 0.25
MAX_OUTPUT_SPEED = 1.5
# Application safety caps for one append and the complete pending input turn.
MAX_AUDIO_APPEND_BYTES = 15 * 1024 * 1024
MAX_INPUT_AUDIO_BUFFER_BYTES = 64 * 1024 * 1024

AUTO_TRUNCATION_TRIGGER_RATIO = 0.8
AUTO_TRUNCATION_TARGET_RATIO = 0.5

# OpenAI's error code for a cancel when no matching response is in progress.
RESPONSE_CANCEL_NOT_ACTIVE = "response_cancel_not_active"


def _is_prompt_limit_error(exc: VLLMValidationError) -> bool:
    return exc.parameter in {"input_text", "input_tokens"}


class _RealtimeRequestError(ValueError):
    """Realtime error carrying the OpenAI error-envelope fields."""

    def __init__(
        self,
        message: str,
        *,
        code: str | None,
        param: str | None = None,
        client_event: bool = True,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.param = param
        self.client_event = client_event


class _UnsupportedAudioFormatError(_RealtimeRequestError):
    """The Realtime endpoint only accepts mono PCM16 audio at 24 kHz."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="unsupported_audio_format")


class _RealtimeVoiceError(_RealtimeRequestError):
    """Voice selection rejected in the OpenAI Realtime error shape."""


class _InvalidOutputSpeedError(_RealtimeRequestError):
    """The requested playback speed is outside the supported range."""

    def __init__(self, speed: float) -> None:
        if speed > MAX_OUTPUT_SPEED:
            code = "decimal_above_max_value"
            detail = f"decimal above maximum value. Expected a value <= {MAX_OUTPUT_SPEED}, but got {speed} instead."
        else:
            code = "decimal_below_min_value"
            detail = f"decimal below minimum value. Expected a value >= {MIN_OUTPUT_SPEED}, but got {speed} instead."
        super().__init__(
            f"Invalid 'session.audio.output.speed': {detail}",
            code=code,
            param="session.audio.output.speed",
        )


@dataclass(slots=True)
class _ResolvedResponse:
    input: list[types.ConversationItem] | None
    instructions: str | None
    modalities: list[str]
    max_output_tokens: int | str
    tools: list[Any] | None
    tool_choice: Any
    metadata: Any
    reasoning_effort: str | None = None
    voice: str | None = None
    watermarking: bool | None = None
    output_speed: float = 1.0
    input_item_id: str | None = None
    source_token: object | None = None


class OpenAIFullDuplexConnection:
    """Handle one OpenAI Realtime WebSocket session."""

    def __init__(
        self,
        websocket: WebSocket,
        engine: AsyncOmni,
        model_name: str,
        chat_handler: Any,
        vad_backend_provider: SileroVADBackendProvider | None = None,
        semantic_vad_backend_provider: SmartTurnBackendProvider | None = None,
        transcriber: SameModelTranscriber | None = None,
    ):
        self.ws = websocket
        self.engine = engine
        self.model_name = model_name
        self.chat_handler = chat_handler
        self._tokenizer = chat_handler.renderer.get_tokenizer()
        self._vad_backend_provider = vad_backend_provider
        self._semantic_vad_backend_provider = semantic_vad_backend_provider
        self._turn_detector: TurnDetector | None = None
        self._speech_item_id: str | None = None
        self._supported_speakers = self._load_supported_speakers()

        self.session = AudioFullDuplexSessionState()
        self.session.config.model = model_name

        self._connected = True
        self._response_task: asyncio.Task | None = None
        self._transcriber = transcriber
        self._input_transcription: TranscriptionSettings | None = None
        self._transcription_tasks: dict[str, asyncio.Task[None]] = {}
        self._recognition_lock = asyncio.Lock()
        # #11074: transcription-mode sessions replace responses with
        # per-turn ASR; the committed audio is the only model input.
        self._transcription_mode = False
        # Staged by the raw absorber, committed only when the update is
        # accepted: a rejected session.update must not change the live mode.
        self._pending_transcription_mode: bool | None = None
        # ASR runs off the read loop so the connection keeps receiving frames
        # while a turn transcribes; the single worker drains the queue in
        # order, so turns serialize and item order is preserved.
        self._transcription_queue: asyncio.Queue[
            tuple[types.RealtimeConversationItemUserMessage, str | None, str | None]
        ] = asyncio.Queue()
        self._transcription_task: asyncio.Task | None = None
        self._active_transcription_item: types.RealtimeConversationItemUserMessage | None = None
        self._active_transcription_job: asyncio.Task[None] | None = None
        self._active_transcription_request_id: str | None = None
        self._response_cancel_event = asyncio.Event()
        self._send_lock = asyncio.Lock()
        self._session_trace: SessionTrace | None = None

    # ------------------------------------------------------------------ #
    #  Lifecycle                                                          #
    # ------------------------------------------------------------------ #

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
                    self._pending_transcription_mode = None
                    error = exc.errors(include_url=False)[0]
                    await self._send_error(
                        error["msg"],
                        "invalid_event",
                        event_id=_client_event_id(text),
                        param=".".join(map(str, error["loc"])) or None,
                    )
                    continue
                except Exception:
                    self._pending_transcription_mode = None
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
        jobs = tuple(self._transcription_tasks.values())
        for job in jobs:
            job.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)
        self._transcription_tasks.clear()
        await self._cancel_active_response()
        await self._cancel_active_transcription()
        self.session.items.clear()
        logger.info("[realtime] connection closed, session_id=%s", self.session.session_id)

    # ------------------------------------------------------------------ #
    #  Event dispatch                                                     #
    # ------------------------------------------------------------------ #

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

    # ------------------------------------------------------------------ #
    #  session.update                                                     #
    # ------------------------------------------------------------------ #

    async def _handle_session_update(self, event: types.SessionUpdateEvent):
        try:
            await self._apply_session_update(event)
        finally:
            # A rejected update must not leave a mode for another frame to apply.
            self._pending_transcription_mode = None

    async def _apply_session_update(self, event: types.SessionUpdateEvent):
        s = self.session
        candidate_config = merge_session_config(s.config, event.session)
        transcription_only = self._pending_transcription_mode
        if transcription_only is None:
            transcription_only = self._transcription_mode
        try:
            candidate_config = self._sanitize_session_config(candidate_config)
            settings = self._input_transcription
            audio_input = candidate_config.audio.input if candidate_config.audio else None
            update_input = event.session.audio.input if event.session.audio else None
            if audio_input is None:
                settings = None
            elif transcription_only or self._transcriber is None:
                settings = None
                transcription_updated = update_input is not None and "transcription" in update_input.model_fields_set
                # Leaving transcription-only mode must not implicitly enable conversation captions.
                if self._transcription_mode and not transcription_only and not transcription_updated:
                    audio_input.transcription = None
                # The streaming transcription worker honors only language and prompt.
                transcription = audio_input.transcription
                if transcription is not None:
                    transcription.model = self.model_name
                    transcription.delay = None
                    transcription.keywords = None
                    transcription.languages = None
            else:
                if update_input is not None and "transcription" in update_input.model_fields_set:
                    settings = None
                    if update_input.transcription is not None:
                        values = update_input.transcription.model_dump(exclude_none=True)
                        values.setdefault("model", self.model_name)
                        try:
                            settings = self._transcriber.validate_settings(values)
                        except ValueError as exc:
                            raise ValueError("Unsupported input transcription model, language or options") from exc
                # Conversation jobs replace the whole specification. A type-only
                # switch back to realtime must not inherit the streaming worker's knobs.
                audio_input.transcription = (
                    types.AudioTranscription.model_validate(settings.model_dump()) if settings else None
                )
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
        self._input_transcription = settings
        self._turn_detector = turn_detector
        self._commit_transcription_session()
        await self._send_session_updated()

    def _sanitize_session_config(
        self,
        config: types.RealtimeSessionCreateRequest,
    ) -> types.RealtimeSessionCreateRequest:
        """Normalize supported session settings while keeping Pydantic models intact."""
        sanitized = config.model_copy(deep=True)

        # session.update cannot change model; like OpenAI, echo the connection's model.
        sanitized.model = self.model_name

        # Input transcription logprobs are not implemented; do not echo a
        # request for them as if it took effect.
        sanitized.include = None

        self._reject_mcp(sanitized, prefix="session")

        audio = sanitized.audio
        if audio is None:
            return sanitized

        audio_input = audio.input
        if audio_input is not None:
            audio_input.noise_reduction = None
            if not self._is_pcm16_24khz_format(audio_input.format):
                raise _UnsupportedAudioFormatError("Only 24 kHz PCM16 input audio is supported")

        audio_output = audio.output
        if audio_output is not None:
            if audio_output.speed is not None:
                audio_output.speed = self._validate_output_speed(audio_output.speed)
            if not self._is_pcm16_24khz_format(audio_output.format):
                raise _UnsupportedAudioFormatError("Only 24 kHz PCM16 output audio is supported")
            if audio_output.voice is not None:
                audio_output.voice = self._validate_voice(audio_output.voice)

        return sanitized

    @staticmethod
    def _validate_output_speed(speed: float) -> float:
        """Reject playback speeds outside the Realtime API's supported range."""
        if not MIN_OUTPUT_SPEED <= speed <= MAX_OUTPUT_SPEED:
            raise _InvalidOutputSpeedError(speed)
        return speed

    def _validate_voice(self, voice: Voice | OutputVoiceID, *, prefix: str = "session") -> str | None:
        """Normalize a voice name, rejecting custom voice references."""
        if not isinstance(voice, str):
            raise _RealtimeVoiceError(
                f"No voice found with id '{voice.id}'.",
                code=None,
                param="voice_id",
                client_event=False,
            )
        try:
            return validate_requested_speaker(voice, self._supported_speakers)
        except ValueError as exc:
            raise _RealtimeVoiceError(
                str(exc),
                code="invalid_value",
                param=f"{prefix}.audio.output.voice",
            ) from exc

    def _load_supported_speakers(self) -> set[str]:
        """Read the checkpoint's speaker list, falling back to no validation."""
        try:
            return get_supported_speakers(self.engine.model_config)
        except Exception:
            logger.warning("Could not read the checkpoint's speaker list", exc_info=True)
            return set()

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

    @staticmethod
    def _unsupported_audio_option(audio: Any) -> str | None:
        if audio is None:
            return None
        audio_input = getattr(audio, "input", None)
        if audio_input is not None:
            fields: set[str] = getattr(audio_input, "model_fields_set", set())
            if "transcription" in fields and audio_input.transcription is not None:
                return "Input audio transcription"
            if "noise_reduction" in fields and audio_input.noise_reduction is not None:
                return "Input audio noise reduction"
        output = getattr(audio, "output", None)
        if output is not None:
            fields = getattr(output, "model_fields_set", set())
            if "speed" in fields and output.speed is not None and output.speed != 1:
                return "Output audio speed"
        return None

    @staticmethod
    def _is_pcm16_24khz_format(audio_format: Any) -> bool:
        if audio_format is None:
            return True
        if isinstance(audio_format, str):
            return audio_format in ("audio/pcm", "pcm16")
        format_type = getattr(audio_format, "type", None)
        rate = getattr(audio_format, "rate", SAMPLE_RATE_HZ)
        return format_type in ("audio/pcm", "pcm16") and rate == SAMPLE_RATE_HZ

    @staticmethod
    def _reject_mcp(
        config: types.RealtimeSessionCreateRequest | types.RealtimeResponseCreateParams,
        *,
        prefix: str,
    ) -> None:
        """Reject remote MCP tools, which require server-side support we lack."""
        if any(isinstance(tool, (Mcp, RealtimeResponseCreateMcpTool)) for tool in config.tools or ()):
            raise _RealtimeRequestError(
                _MCP_UNSUPPORTED_MESSAGE,
                code="unsupported_feature",
                param=f"{prefix}.tools",
            )
        if isinstance(config.tool_choice, ToolChoiceMcp):
            raise _RealtimeRequestError(
                _MCP_UNSUPPORTED_MESSAGE,
                code="unsupported_feature",
                param=f"{prefix}.tool_choice",
            )

    async def _send_unsupported_mcp(self, event_id: str | None) -> None:
        await self._send_error(
            _MCP_UNSUPPORTED_MESSAGE,
            "unsupported_feature",
            event_id=event_id,
        )

    # ------------------------------------------------------------------ #
    #  input_audio_buffer.append / .commit / .clear                       #
    # ------------------------------------------------------------------ #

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

    @staticmethod
    def _decode_pcm16(audio: str, max_bytes: int = MAX_AUDIO_APPEND_BYTES) -> bytes:
        if len(audio) > 4 * ((max_bytes + 2) // 3):
            raise ValueError("Audio payload is too large")
        try:
            decoded = base64.b64decode(audio, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise ValueError("Invalid base64 audio data") from exc
        if len(decoded) > max_bytes:
            raise ValueError("Audio payload is too large")
        if len(decoded) % BYTES_PER_SAMPLE_PCM16:
            raise ValueError("PCM audio data must contain complete 16-bit samples")
        return decoded

    @staticmethod
    def _pcm16_wav_b64(audio: bytes) -> str:
        with io.BytesIO() as buffer:
            with wave.open(buffer, "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(BYTES_PER_SAMPLE_PCM16)
                wav.setframerate(SAMPLE_RATE_HZ)
                wav.writeframes(audio)
            return base64.b64encode(buffer.getvalue()).decode("ascii")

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
            settings = None if self._transcription_mode else self._input_transcription
            recording = bytes(s.input_audio_buffer) if settings is not None else None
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
            await self._send_conversation_item_added_and_done(item, previous_item_id)
            if settings is not None and recording is not None:
                await self._schedule_recognition(item, recording, settings)
            elif self._transcription_mode or self._transcriber is None:
                await self._maybe_enqueue_transcription(item)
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

        await self._commit_audio_buffer(event.event_id, item_id=self._speech_item_id)

    def _absorb_transcription_session(self, text: str) -> str:
        """Normalize the #11074 transcription-session fields, then re-validate.

        ``session.type: "transcription"`` switches the session to
        transcription-only, but the client-event adapter rejects it — the
        session's ``type`` is a ``Literal["realtime"]``.
        Validate the update with the SDK's transcription-session model, then
        re-emit it as the realtime session shape the adapter accepts. The flat
        ``input_audio_transcription`` key that #11194 also accepts is folded
        onto the SDK's ``audio.input.transcription`` field, so the session
        config stays the single source of truth. The parsed mode is staged and
        committed only when the update is accepted, so a rejected update — at
        the adapter or at session-level validation — never changes the live
        mode.
        """
        try:
            raw = json.loads(text)
        except (ValueError, TypeError):
            return text
        if not isinstance(raw, dict) or raw.get("type") != "session.update":
            return text
        session = raw.get("session")
        if not isinstance(session, dict):
            return text
        session_type = session.get("type")
        present, values = transcription_update(session)
        if present:
            transcription_only = (
                session_type == "transcription" if session_type is not None else self._transcription_mode
            )
            if not transcription_only and self._transcriber is not None and values is not None:
                # Check before SDK parsing discards unknown conversation options.
                values = TranscriptionSettings.model_validate({"model": self.model_name, **values}).model_dump(
                    exclude_none=True
                )
            session.pop("input_audio_transcription", None)
            audio = session.setdefault("audio", {})
            if not isinstance(audio, dict) or not isinstance(audio.setdefault("input", {}), dict):
                raise ValueError("Input transcription requires an audio input object")
            audio["input"]["transcription"] = values
        if session_type != "transcription":
            self._pending_transcription_mode = False if isinstance(session_type, str) else None
            return json.dumps(raw) if present else text

        transcription_session = types.RealtimeTranscriptionSessionCreateRequest.model_validate(session)
        # Keep only fields the client set, including explicit nulls such as
        # ``turn_detection: null``; the merge applies them over the current
        # session config.
        normalized = transcription_session.model_dump(exclude_unset=True)
        normalized["type"] = "realtime"
        raw["session"] = normalized
        self._pending_transcription_mode = True
        return json.dumps(raw)

    def _commit_transcription_session(self) -> None:
        """Apply the staged transcription mode of an accepted update."""
        mode = self._pending_transcription_mode
        self._pending_transcription_mode = None
        if mode is not None:
            self._transcription_mode = mode

    async def _has_transcription_capacity(self, item_id: str) -> bool:
        # A session can switch modes while earlier recordings are still pending.
        pending = len(self._transcription_tasks) + self._transcription_queue.qsize()
        if self._active_transcription_job is not None:
            pending += 1
        if pending >= MAX_PENDING_TRANSCRIPTIONS:
            logger.warning(
                "ASR queue full item_id=%s pending=%d limit=%d", item_id, pending, MAX_PENDING_TRANSCRIPTIONS
            )
            await self._recognition_failed(item_id, "transcription_queue_full")
            return False
        return True

    async def _schedule_recognition(
        self, item: types.RealtimeConversationItemUserMessage, audio: bytes, settings: TranscriptionSettings
    ) -> None:
        # A buffered Turn commit creates one mono input_audio part. The item
        # retains the original recording regardless of what recognition does.
        if not await self._has_transcription_capacity(item.id):
            return
        task = asyncio.create_task(self._recognize_item(item, audio, settings))
        self._transcription_tasks[item.id] = task

    async def _recognition_failed(self, item_id: str, code: str) -> None:
        await self._send_json(
            {
                "event_id": _gen_id("evt"),
                "type": "conversation.item.input_audio_transcription.failed",
                "item_id": item_id,
                "content_index": 0,
                "error": {"type": "transcription_error", "code": code, "message": "Input transcription failed"},
            }
        )

    async def _recognize_item(
        self, item: types.RealtimeConversationItemUserMessage, audio: bytes, settings: TranscriptionSettings
    ) -> None:
        session_id = self.session.session_id
        request_id = f"asr-{session_id}-{item.id}-{_gen_id('job')}"
        queued = time.monotonic()
        try:
            async with self._recognition_lock:
                assert self._transcriber is not None
                started = time.monotonic()
                logger.info(
                    "ASR submit request_id=%s item_id=%s queue_ms=%.1f", request_id, item.id, (started - queued) * 1000
                )
                text = await asyncio.wait_for(
                    self._transcriber.transcribe_pcm(audio, SAMPLE_RATE_HZ, settings, request_id),
                    TRANSCRIPTION_TIMEOUT_S,
                )
            if self.session.find_item(item.id) is not item or not self._connected:
                return
            text = text.strip()
            if not text:
                await self._recognition_failed(item.id, "transcription_empty")
                return
            updated = item.model_copy(deep=True)
            updated.content[0].transcript = text
            self.session.replace_item(updated)
            await self._send_json(
                {
                    "event_id": _gen_id("evt"),
                    "type": "conversation.item.input_audio_transcription.completed",
                    "item_id": item.id,
                    "content_index": 0,
                    "transcript": text,
                    "usage": {"type": "duration", "seconds": len(audio) / (SAMPLE_RATE_HZ * BYTES_PER_SAMPLE_PCM16)},
                }
            )
            logger.info(
                "ASR completed request_id=%s item_id=%s elapsed_ms=%.1f",
                request_id,
                item.id,
                (time.monotonic() - started) * 1000,
            )
        except asyncio.CancelledError:
            logger.info("ASR cancelled request_id=%s item_id=%s", request_id, item.id)
            # Deletion and disconnect retire the source before cancelling us.
            # Backend cancellation of a live recording still needs an outcome.
            if self._connected and self.session.find_item(item.id) is item:
                await self._recognition_failed(item.id, "transcription_error")
            raise
        except TranscriptionEmptyError:
            if self._connected and self.session.find_item(item.id) is item:
                await self._recognition_failed(item.id, "transcription_empty")
        except Exception as exc:
            if isinstance(exc, (asyncio.TimeoutError, HistoryLimitError)):
                logger.warning("ASR limit item_id=%s reason=%s", item.id, type(exc).__name__)
            else:
                logger.exception("ASR failed request_id=%s session_id=%s item_id=%s", request_id, session_id, item.id)
            if self._connected and self.session.find_item(item.id) is item:
                await self._recognition_failed(item.id, "transcription_error")
        finally:
            if self._transcription_tasks.get(item.id) is asyncio.current_task():
                del self._transcription_tasks[item.id]

    async def _maybe_enqueue_transcription(self, item: types.RealtimeConversationItemUserMessage) -> None:
        """Transcribe a committed turn when the session requested it."""
        audio = self.session.config.audio
        audio_input = audio.input if audio is not None else None
        transcription = audio_input.transcription if audio_input is not None else None
        if self._transcription_mode or transcription is not None:
            if not await self._has_transcription_capacity(item.id):
                return
            self._enqueue_transcription(
                item,
                transcription.language if transcription is not None else None,
                transcription.prompt if transcription is not None else None,
            )

    def _enqueue_transcription(
        self,
        item: types.RealtimeConversationItemUserMessage,
        language: str | None,
        prompt: str | None,
    ) -> None:
        """Queue one committed turn for ASR and make sure the worker runs.

        The transcription runs off the read loop so the connection keeps
        receiving frames while a turn transcribes; the single worker drains
        the queue in order, so turns serialize and item order is preserved.
        The effective ASR options are snapshotted with the item: a
        ``session.update`` accepted after the commit must not change how an
        already-committed turn transcribes.
        """
        self._transcription_queue.put_nowait((item, language, prompt))
        if self._transcription_task is None or self._transcription_task.done():
            self._transcription_task = asyncio.create_task(self._transcription_worker())

    async def _transcription_worker(self) -> None:
        while self._connected:
            item, language, prompt = await self._transcription_queue.get()
            try:
                # Deleting one recording must not stop the queue. An ID can be
                # reused while another turn is still transcribing.
                if self.session.find_item(item.id) is not item:
                    continue
                self._active_transcription_item = item
                self._active_transcription_job = asyncio.create_task(self._run_transcription(item, language, prompt))
                await self._active_transcription_job
            except asyncio.CancelledError:
                worker = asyncio.current_task()
                if worker is not None and worker.cancelling():
                    raise
                if self._connected and self.session.find_item(item.id) is item:
                    await self._recognition_failed(item.id, "transcription_error")
            except Exception:
                logger.exception("[realtime] transcription worker failed")
            finally:
                self._active_transcription_item = None
                self._active_transcription_job = None
                self._transcription_queue.task_done()

    async def _run_transcription(
        self,
        item: types.RealtimeConversationItemUserMessage,
        language: str | None,
        prompt: str | None,
    ) -> None:
        """Transcribe one committed audio turn (#11074).

        The committed item's audio is the only model input: no conversation
        history, no audio output. The text streams back as
        ``conversation.item.input_audio_transcription.delta`` chunks and a
        final ``conversation.item.input_audio_transcription.completed`` or
        ``.failed`` if recognition fails or returns no words. The
        ``language`` / ``prompt`` options are the ones snapshotted when the
        turn was committed, not the connection's current values.
        """
        audio_content = next(
            (part for part in item.content if getattr(part, "type", None) == "input_audio"),
            None,
        )
        # The SDK coerces content parts to models (``.type`` / ``.audio``);
        # tolerate raw dicts from other construction paths too.
        if isinstance(audio_content, dict):
            audio = audio_content.get("audio")
        else:
            audio = getattr(audio_content, "audio", None)
        if not audio:
            return

        # Base64 stores three bytes per four characters; derive the duration
        # without decoding the payload a second time.
        padding = 2 if audio.endswith("==") else int(audio.endswith("="))
        audio_size = len(audio) // 4 * 3 - padding
        usage = {
            "type": "duration",
            "seconds": audio_size / (BYTES_PER_SAMPLE_PCM16 * SAMPLE_RATE_HZ),
        }

        # Build the transcription system prompt from the snapshotted knobs.
        parts = ["Transcribe the spoken audio exactly."]
        if language:
            parts.append(f"The language is {language}.")
        if prompt:
            parts.append(f"Context: {prompt}")
        parts.append("Output only the transcript text, with no commentary.")
        instructions = " ".join(parts)

        item_id = item.id or _gen_id("item")

        def retired() -> bool:
            # A backend may finish even after cancellation. Do not send its
            # result to a replacement item with the same public id.
            return not self._connected or (
                self._active_transcription_item is item and self.session.find_item(item_id) is not item
            )

        # Single-turn engine input: system prompt + the committed audio. The
        # item is already announced and turns run asynchronously, so any
        # preparation failure must be a per-item terminal event — otherwise
        # the client cannot tell which committed item failed.
        try:
            engine_input = await self._build_full_prompt(
                instructions=instructions,
                items=[item],
                # Deletion can retire this recording before the engine sees it.
                skip_mm_cache=True,
            )
        except Exception as exc:
            if retired():
                return
            logger.warning("[realtime] transcription prompt preparation failed for %s: %s", item_id, exc)
            await self._send_event(
                {
                    "type": "conversation.item.input_audio_transcription.failed",
                    "event_id": _gen_id("evt"),
                    "item_id": item_id,
                    "content_index": 0,
                    "error": {"code": "transcription_error", "message": str(exc)},
                }
            )
            return

        if retired():
            return
        request_id = _gen_id("transcription")
        self._active_transcription_request_id = request_id
        full_transcript = ""
        finish_reason = None
        # Same parameter plumbing as a plain response: one entry per stage
        # from the engine defaults, delta outputs, and greedy decoding on the
        # thinker — the transcript is deterministic ASR output.
        sampling_params_list = [
            sp.clone() if isinstance(sp, SamplingParams) else sp for sp in self.engine.default_sampling_params_list
        ]
        thinker_params_configured = False
        for sp in sampling_params_list:
            if isinstance(sp, SamplingParams):
                sp.output_kind = RequestOutputKind.DELTA
                if not thinker_params_configured:
                    sp.temperature = 0.0
                    sp.max_tokens = 4096
                    thinker_params_configured = True
        try:
            gen = self.engine.generate(
                prompt=engine_input,
                request_id=request_id,
                sampling_params_list=sampling_params_list,
                output_modalities=["text"],
            )
            # Deletion can cancel the socket send while generate is suspended
            # at yield. Closing it triggers AsyncOmni's request-specific abort.
            async with aclosing(gen):
                async for output in gen:
                    if retired():
                        return
                    outputs = getattr(output, "outputs", None) or ()
                    if not outputs:
                        continue
                    finish_reason = outputs[0].finish_reason
                    delta = outputs[0].text or ""
                    if delta:
                        full_transcript += delta
                        await self._send_event(
                            {
                                "type": "conversation.item.input_audio_transcription.delta",
                                "event_id": _gen_id("evt"),
                                "item_id": item_id,
                                "content_index": 0,
                                "delta": delta,
                            }
                        )
        except Exception as exc:
            if retired():
                return
            logger.warning("[realtime] transcription failed for %s: %s", item_id, exc)
            await self._send_event(
                {
                    "type": "conversation.item.input_audio_transcription.failed",
                    "event_id": _gen_id("evt"),
                    "item_id": item_id,
                    "content_index": 0,
                    "error": {"code": "transcription_error", "message": str(exc)},
                }
            )
            return
        finally:
            if self._active_transcription_request_id == request_id:
                self._active_transcription_request_id = None

        if retired():
            return
        if finish_reason in (None, "stop") and not full_transcript.strip():
            await self._recognition_failed(item_id, "transcription_empty")
            return
        # An abort or token limit can end the stream normally after partial deltas.
        if finish_reason != "stop":
            await self._recognition_failed(item_id, "transcription_error")
            return
        await self._send_event(
            {
                "type": "conversation.item.input_audio_transcription.completed",
                "event_id": _gen_id("evt"),
                "item_id": item_id,
                "content_index": 0,
                "transcript": full_transcript,
                "usage": usage,
            }
        )

    async def _handle_audio_clear(self, event: types.InputAudioBufferClearEvent):
        discarded = len(self.session.input_audio_buffer)
        speech_active = self._speech_item_id is not None
        if discarded or speech_active:
            logger.info(
                "[realtime] Audio buffer cleared by client session_id=%s discarded_bytes=%d speech_active=%s",
                self.session.session_id,
                discarded,
                speech_active,
            )
        self.session.input_audio_buffer.clear()
        self._reset_turn_detection()
        await self._send_event(
            types.InputAudioBufferClearedEvent(
                event_id=_gen_id("evt"),
                type="input_audio_buffer.cleared",
            )
        )

    # ------------------------------------------------------------------ #
    #  response.create                                                    #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _resolve_tools_and_choice(
        s: AudioFullDuplexSessionState,
        response_cfg: types.RealtimeResponseCreateParams | None,
    ):
        """Per-response overrides win over session.config, same pattern as
        output_modalities/max_output_tokens below."""
        tools = s.config.tools
        if response_cfg is not None and response_cfg.tools is not None:
            tools = response_cfg.tools
        tool_choice = s.config.tool_choice
        if response_cfg is not None and response_cfg.tool_choice is not None:
            tool_choice = response_cfg.tool_choice
        return tools, tool_choice

    def _resolve_response(self, response_cfg: types.RealtimeResponseCreateParams | None) -> _ResolvedResponse:
        s = self.session
        if response_cfg is not None:
            self._reject_mcp(response_cfg, prefix="response")
        tools, tool_choice = self._resolve_tools_and_choice(s, response_cfg)
        modalities = s.config.output_modalities
        max_output_tokens = s.config.max_output_tokens
        response_input = None
        instructions = None
        metadata = None
        response_voice = None
        if response_cfg is not None:
            if response_cfg.output_modalities is not None:
                modalities = response_cfg.output_modalities
            if response_cfg.max_output_tokens is not None:
                max_output_tokens = response_cfg.max_output_tokens
            response_input = response_cfg.input
            instructions = response_cfg.instructions
            if response_cfg.conversation == "none":
                raise ValueError("Out-of-band responses are not supported")
            metadata = response_cfg.metadata
            audio = response_cfg.audio
            unsupported = self._unsupported_audio_option(audio)
            if unsupported is not None:
                raise ValueError(f"{unsupported} is not supported")
            output = audio.output if audio is not None else None
            if output is not None and not self._is_pcm16_24khz_format(getattr(output, "format", None)):
                raise _UnsupportedAudioFormatError("Only 24 kHz PCM16 output audio is supported")
            if output is not None:
                voice = output.voice
                response_voice = self._validate_voice(voice, prefix="response") if voice is not None else None

        parser_cls = getattr(self.chat_handler, "parser_cls", None)
        if tools and tool_choice != "none" and (parser_cls is None or parser_cls.tool_parser_cls is None):
            raise ValueError("Function tools require --enable-auto-tool-choice and --tool-call-parser")

        reasoning_effort = s.reasoning_effort
        if response_cfg is not None and response_cfg.reasoning is not None:
            reasoning_effort = response_cfg.reasoning.effort
        if reasoning_effort is not None and "audio" in modalities:
            # enable_thinking=False appends an empty think block to the rendered
            # prompt, and Qwen3-Omni's audio path then prefixes the transcript
            # with prompt-template text. Keep the template default; the
            # reasoning parser still strips think blocks from the transcript.
            reasoning_effort = None

        resolved_input = self._resolve_response_input(response_input) if response_input is not None else None
        target = None
        if isinstance(metadata, dict) and "input_item_id" in metadata:
            target = metadata["input_item_id"]
            if not isinstance(target, str) or resolved_input is not None:
                raise ValueError("input_item_id requires a retained audio item and no response.input override")
            resolved_input = s.targeted_context(target)
        context_items = resolved_input if resolved_input is not None else s.model_context_items()
        last_user = next((item for item in reversed(context_items) if getattr(item, "role", None) == "user"), None)
        return _ResolvedResponse(
            input=resolved_input,
            instructions=instructions,
            modalities=list(modalities),
            max_output_tokens=max_output_tokens,
            tools=tools,
            tool_choice=tool_choice,
            metadata=metadata,
            input_item_id=target,
            source_token=s.source_tokens.get(last_user.id) if last_user is not None and last_user.id else None,
            reasoning_effort=reasoning_effort,
            voice=response_voice,
            watermarking=s.watermarking,
            output_speed=s.output_speed,
        )

    async def _truncate_prompt_items(self, response: _ResolvedResponse) -> list[types.ConversationItem] | None:
        s = self.session
        max_model_len = self.engine.model_config.max_model_len
        if response.input is None:
            items = s.model_context_items()
        else:
            items = response.input

        async def probe_prompt(
            current_items: list[types.ConversationItem],
        ) -> tuple[EngineInput | None, int]:
            # Budget checks are speculative and may render repeatedly while
            # truncating, so keep them off the shared sender cache.
            try:
                prompt = await self._build_full_prompt(
                    tools=response.tools,
                    instructions=response.instructions,
                    items=current_items,
                    reasoning_effort=response.reasoning_effort,
                    voice=response.voice,
                    skip_mm_cache=True,
                )
            except VLLMValidationError as exc:
                if not _is_prompt_limit_error(exc):
                    raise
                return None, max_model_len + 1
            return prompt, len(prompt["prompt_token_ids"])

        truncation = s.config.truncation or "auto"
        ratio = 1.0
        custom_limit = None
        if isinstance(truncation, str):
            mode = "disabled" if truncation == "disabled" else "auto"
        else:
            mode = "retention_ratio"
            ratio = truncation.retention_ratio
            if truncation.token_limits is not None:
                custom_limit = truncation.token_limits.post_instructions

        reserved_output = response.max_output_tokens if isinstance(response.max_output_tokens, int) else 0
        limit = custom_limit if custom_limit is not None else max(0, max_model_len - reserved_output)

        if mode == "auto":
            trigger = int(limit * AUTO_TRUNCATION_TRIGGER_RATIO)
            target = int(limit * AUTO_TRUNCATION_TARGET_RATIO)
        elif mode == "retention_ratio":
            trigger = limit
            target = int(limit * ratio)
        else:  # disabled
            trigger = limit
            target = limit

        engine_input, total = await probe_prompt(items)
        if total <= trigger:
            return items
        if mode == "disabled":
            logger.warning(
                "[realtime] token budget exceeded (%d/%d) and truncation is disabled -- rejecting response.create",
                total,
                limit,
            )
            return None

        all_items = items
        if not all_items:
            return None if total > limit else all_items

        low = 1
        high = len(all_items)
        if response.input_item_id is not None:
            # Only the prefix before the recording is expendable. Never drop
            # the selected audio just to meet a soft truncation ratio.
            high = next(i for i, item in enumerate(all_items) if item.id == response.input_item_id)
            low = min(low, high)
        feasible_index: int | None = None
        while low < high:
            middle = (low + high) // 2
            items = all_items[middle:]
            engine_input, total = await probe_prompt(items)
            if total <= target:
                high = middle
                feasible_index = middle
            else:
                low = middle + 1

        if feasible_index != low:
            items = all_items[low:]
            engine_input, total = await probe_prompt(items)

        if total > limit:
            return None
        return items

    async def _handle_response_create(self, event: types.ResponseCreateEvent):
        if self._transcription_mode:
            # #11074: a transcription session replaces responses with
            # per-turn ASR; committed audio is already transcribed.
            await self._send_error(
                "response.create is not available in a transcription session",
                "invalid_request_error",
                event_id=event.event_id,
            )
            return
        s = self.session
        response_cfg = event.response

        try:
            response = self._resolve_response(response_cfg)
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

        had_active_response = s.active_response is not None
        try:
            preflight_items = await self._truncate_prompt_items(response)
        except VLLMValidationError as exc:
            await self._send_error(str(exc), "invalid_request_error", event_id=event.event_id)
            return
        if preflight_items is None:
            await self._send_error(
                "The response input exceeds the model's input token limit",
                "invalid_request_error",
                event_id=event.event_id,
            )
            return

        if had_active_response:
            if s.active_response is not None:
                await self._cancel_active_response()
            try:
                preflight_items = await self._truncate_prompt_items(response)
            except VLLMValidationError as exc:
                await self._send_error(str(exc), "invalid_request_error", event_id=event.event_id)
                return
            if preflight_items is None:
                await self._send_error(
                    "The response input exceeds the model's input token limit",
                    "invalid_request_error",
                    event_id=event.event_id,
                )
                return

        try:
            engine_input = await self._build_full_prompt(
                tools=response.tools,
                instructions=response.instructions,
                items=preflight_items,
                reasoning_effort=response.reasoning_effort,
                voice=response.voice,
            )
        except VLLMValidationError as exc:
            await self._send_error(str(exc), "invalid_request_error", event_id=event.event_id)
            return
        if response.input is None:
            s.commit_model_context_items(preflight_items)

        response_id = _gen_id("resp")
        await self._send_event(
            types.ResponseCreatedEvent(
                event_id=_gen_id("evt"),
                type="response.created",
                response=self._response_object(response_id, response, "in_progress"),
            )
        )

        s.active_response = ActiveResponse(response_id=response_id, request_id=f"rt-{response_id}")

        self._response_cancel_event.clear()
        self._response_task = asyncio.create_task(self._run_response(response_id, response, engine_input))

    def _response_object(
        self,
        response_id: str,
        response: _ResolvedResponse,
        status: str,
        *,
        output: list[Any] | None = None,
        status_details: Any = None,
        usage: Any = None,
    ) -> types.RealtimeResponse:
        return types.RealtimeResponse(
            id=response_id,
            object="realtime.response",
            status=status,
            status_details=status_details,
            output=output or [],
            conversation_id=self.session.conversation_id,
            output_modalities=response.modalities,
            max_output_tokens=response.max_output_tokens,
            metadata=response.metadata,
            usage=usage,
        )

    async def _run_response(
        self,
        response_id: str,
        response: _ResolvedResponse,
        engine_input: EngineInput,
    ):
        s = self.session
        active = s.active_response
        if active is None:
            return

        completed = False
        token = None
        outcome = "failed"
        if self._session_trace is not None:
            self._session_trace.start_turn(response_id)
            token = context.attach(
                trace.set_span_in_context(self._session_trace.turns[response_id], self._session_trace.context)
            )
        try:
            await self._run_response_inner(response_id, response, s, active, engine_input)
            completed = True
            outcome = "completed"
        except asyncio.CancelledError:
            outcome = "cancelled"
            if self._response_cancel_event.is_set():
                await self._finish_cancelled_response(s, response_id, response, active)
                completed = True
            else:
                raise
        except Exception:
            logger.exception("_run_response failed for %s", response_id)
        finally:
            try:
                if not completed:
                    await self._fail_response(s, response_id, response, active.item_id)
                s.active_response = None
            finally:
                if self._session_trace is not None:
                    self._session_trace.finish_turn(response_id, outcome)
                if token is not None:
                    context.detach(token)

    def _mark_terminal_response(self, response_id: str) -> bool:
        active = self.session.active_response
        if active is None or active.response_id != response_id or active.terminal_event_sent:
            return False
        active.terminal_event_sent = True
        return True

    async def _finish_cancelled_response(
        self,
        s: AudioFullDuplexSessionState,
        response_id: str,
        response: _ResolvedResponse,
        active: ActiveResponse,
    ) -> None:
        if active.item_id is not None and s.item_in_progress.pop(active.item_id, False):
            s.pending_truncations_ms.pop(active.item_id, None)
            s.remove_item(active.item_id)
        if not self._mark_terminal_response(response_id):
            return
        await self._send_event(
            types.ResponseDoneEvent(
                event_id=_gen_id("evt"),
                type="response.done",
                response=self._response_object(
                    response_id,
                    response,
                    "cancelled",
                    status_details={"type": "cancelled", "reason": "client_cancelled"},
                ),
            )
        )

    async def _fail_response(
        self,
        s: AudioFullDuplexSessionState,
        response_id: str,
        response: _ResolvedResponse,
        item_id: str | None,
    ) -> None:
        if item_id is not None and s.item_in_progress.pop(item_id, False):
            s.pending_truncations_ms.pop(item_id, None)
            s.remove_item(item_id)
        if not self._mark_terminal_response(response_id):
            return
        try:
            await self._send_event(
                types.ResponseDoneEvent(
                    event_id=_gen_id("evt"),
                    type="response.done",
                    response=self._response_object(
                        response_id,
                        response,
                        "failed",
                        status_details={
                            "type": "failed",
                            "error": {"type": "server_error", "code": None},
                        },
                    ),
                )
            )
        except Exception:
            logger.debug("Failed to send failure response.done for %s", response_id, exc_info=True)

    @staticmethod
    def _build_generate_opt_kwargs(response: _ResolvedResponse) -> dict[str, Any]:
        """Build optional engine.generate kwargs from a resolved response."""
        if response.watermarking is None:
            return {}
        return {"watermarking": response.watermarking}

    def _build_response_parser(self, request: ChatCompletionRequest):
        """Build one combined reasoning/tool parser for this response.

        Mirrors ``OpenAIServingChat._make_parser`` so that response parsing
        matches the chat-completions path.
        """
        parser_cls = getattr(self.chat_handler, "parser_cls", None)
        if parser_cls is None:
            return None
        return parser_cls(
            self._tokenizer,
            request.tools,
            chat_template_kwargs=self.chat_handler._effective_chat_template_kwargs(request),
            model_config=self.engine.model_config,
        )

    async def _run_response_inner(self, response_id, response, s, active, engine_input: EngineInput):
        targeted = response.input_item_id is not None
        if targeted:
            previous_item_id = s.targeted_turn_end(response.input_item_id, response.source_token)
        else:
            previous_item_id = s.items[-1].id if s.items else None
        modalities = response.modalities
        is_audio = "audio" in modalities
        tools, tool_choice = response.tools, response.tool_choice
        item_id = _gen_id("item")
        active.item_id = item_id
        output_index = 0

        parser_tools = [ChatCompletionToolsParam(**tool) for tool in self._convert_tools(tools)] if tools else None
        prompt_token_ids = engine_input.get("prompt_token_ids") or []
        parser_request = ChatCompletionRequest(
            messages=[],
            tools=parser_tools,
            # Chat completions rejects tool_choice without tools, but a session
            # can still carry "auto" after the client clears its tool list.
            tool_choice=self._convert_tool_choice(tool_choice) if parser_tools else None,
            reasoning_effort=response.reasoning_effort,
            include_reasoning=False,
            skip_special_tokens=True,
        )
        parser = self._build_response_parser(parser_request)
        if parser is not None:
            # Let the parsers apply their own request adjustments: engine-based
            # parsers need special tokens preserved, and the tool parser builds
            # the structural tag for the configured tool choice.
            parser_request = parser.adjust_request(parser_request)
            parser.set_prompt_token_ids(prompt_token_ids)

        item_obj = types.RealtimeConversationItemAssistantMessage(
            type="message",
            role="assistant",
            id=item_id,
            status="in_progress",
            content=[],
        )

        s.insert_item(item_obj, previous_item_id=previous_item_id)
        if response.source_token is not None:
            s.response_sources[item_id] = response.source_token
        s.item_in_progress[item_id] = True

        await self._send_event(
            types.ResponseOutputItemAddedEvent(
                event_id=_gen_id("evt"),
                type="response.output_item.added",
                response_id=response_id,
                output_index=output_index,
                item=item_obj,  # type: ignore[arg-type]
            )
        )

        content_index = 0
        part_type = "audio" if is_audio else "text"
        part_obj = {"type": part_type, "text": "", "audio": "", "transcript": ""}

        await self._send_event(
            types.ResponseContentPartAddedEvent(
                event_id=_gen_id("evt"),
                type="response.content_part.added",
                response_id=response_id,
                item_id=item_id,
                output_index=output_index,
                content_index=content_index,
                part=part_obj,  # type: ignore[arg-type]
            )
        )

        full_text = ""
        full_transcript = ""
        full_token_ids: list[int] = []
        cancelled = False
        limit_reached = False
        usage = ResponseUsage()
        total_audio_samples = 0
        audio_resampler: StreamingAudioResampler | None = None

        stream_finished = False
        pending_tool_calls: dict[int, dict[str, Any]] = {}
        next_output_index = 1  # 0 is the message item, reserved above
        # Tool-call markup is control output, so suppress its audio after detection.
        tool_call_seen = False

        async def emit_content_delta(piece: str) -> None:
            nonlocal full_text, full_transcript
            if not piece:
                return
            full_transcript += piece
            if is_audio:
                await self._send_event(
                    types.ResponseAudioTranscriptDeltaEvent(
                        event_id=_gen_id("evt"),
                        type="response.output_audio_transcript.delta",
                        response_id=response_id,
                        item_id=item_id,
                        output_index=output_index,
                        content_index=content_index,
                        delta=piece,
                    )
                )
            else:
                full_text += piece
                await self._send_event(
                    types.ResponseTextDeltaEvent(
                        event_id=_gen_id("evt"),
                        type="response.output_text.delta",
                        response_id=response_id,
                        item_id=item_id,
                        output_index=output_index,
                        content_index=content_index,
                        delta=piece,
                    )
                )

        async def emit_audio_delta(chunk: np.ndarray) -> None:
            nonlocal total_audio_samples
            if not chunk.size:
                return
            # Honor the requested modality and suppress audio after a tool call.
            if not is_audio or tool_call_seen:
                return
            total_audio_samples += chunk.shape[0]
            await self._send_event(
                types.ResponseAudioDeltaEvent(
                    event_id=_gen_id("evt"),
                    type="response.output_audio.delta",
                    response_id=response_id,
                    item_id=item_id,
                    output_index=output_index,
                    content_index=content_index,
                    delta=self._pcm16_b64(chunk),
                )
            )

        async def handle_parser_delta(delta_msg) -> None:
            nonlocal next_output_index, tool_call_seen
            if delta_msg is None:
                return
            if delta_msg.content:
                await emit_content_delta(delta_msg.content)
            for tc in delta_msg.tool_calls:
                entry = pending_tool_calls.get(tc.index)
                if entry is None:
                    tool_call_seen = True
                    entry = {
                        "item_id": _gen_id("item"),
                        "call_id": tc.id or _gen_id("call"),
                        "name": tc.function.name if tc.function else None,
                        "arguments": "",
                        "output_index": next_output_index,
                    }
                    pending_tool_calls[tc.index] = entry
                    next_output_index += 1
                    await self._send_event(
                        types.ResponseOutputItemAddedEvent(
                            event_id=_gen_id("evt"),
                            type="response.output_item.added",
                            response_id=response_id,
                            output_index=entry["output_index"],
                            item=types.RealtimeConversationItemFunctionCall(
                                type="function_call",
                                id=entry["item_id"],
                                call_id=entry["call_id"],
                                name=entry["name"] or "",
                                arguments="",
                                status="in_progress",
                            ),  # type: ignore[arg-type]
                        )
                    )
                elif not entry["name"] and tc.function and tc.function.name:
                    entry["name"] = tc.function.name

                if tc.function and tc.function.arguments:
                    entry["arguments"] += tc.function.arguments
                    await self._send_event(
                        types.ResponseFunctionCallArgumentsDeltaEvent(
                            event_id=_gen_id("evt"),
                            type="response.function_call_arguments.delta",
                            response_id=response_id,
                            item_id=entry["item_id"],
                            output_index=entry["output_index"],
                            call_id=entry["call_id"],
                            delta=tc.function.arguments,
                        )
                    )

        # Defaults are process-wide mutable objects.
        sampling_params_list = [
            sp.clone() if isinstance(sp, SamplingParams) else sp for sp in self.engine.default_sampling_params_list
        ]
        max_output_tokens = response.max_output_tokens
        thinker_params_configured = False
        for sp in sampling_params_list:
            if isinstance(sp, SamplingParams):
                sp.output_kind = RequestOutputKind.DELTA
                if parser is not None and not parser_request.skip_special_tokens:
                    sp.skip_special_tokens = False
                if not thinker_params_configured:
                    if isinstance(max_output_tokens, int):
                        sp.max_tokens = max_output_tokens
                    if parser_request.structured_outputs is not None:
                        sp.structured_outputs = parser_request.structured_outputs
                    thinker_params_configured = True

        sampling_params_list = self.chat_handler._fix_audio_stream_output_kinds(sampling_params_list, modalities)
        opt_kwargs = self._build_generate_opt_kwargs(response)
        gen = self.engine.generate(
            prompt=engine_input,
            request_id=active.request_id,
            sampling_params_list=sampling_params_list,
            output_modalities=modalities,
            **opt_kwargs,
        )

        try:
            async for output in gen:
                if not self._connected:
                    cancelled = True
                    break

                output_type = getattr(output, "final_output_type", "text")
                if output_type == "audio":
                    audio_chunks = self._extract_audio_deltas(output)
                    if audio_chunks:
                        sample_rate = audio_chunk_sample_rate(output)
                        if audio_resampler is None:
                            audio_resampler = StreamingAudioResampler(
                                sample_rate,
                                SAMPLE_RATE_HZ,
                            )
                        for chunk in audio_chunks:
                            stretched = self._stretch_audio_delta(chunk, response.output_speed)
                            await emit_audio_delta(audio_resampler.process(stretched))
                    continue

                if output.outputs:
                    first_out = output.outputs[0]
                    finish_reason = getattr(first_out, "finish_reason", None)
                    finish_reason_value = getattr(finish_reason, "value", finish_reason)
                    if finish_reason_value == "length" or str(finish_reason_value).lower() in {
                        "finishreason.length",
                        "length",
                    }:
                        limit_reached = True
                    delta_text = first_out.text or ""
                    delta_token_ids = list(first_out.token_ids)
                    usage.output_tokens += len(delta_token_ids)
                    # Keep the raw token stream for approximate transcript
                    # truncation, independent of any tool-parser stripping.
                    full_token_ids.extend(delta_token_ids)

                    if output.prompt_token_ids:
                        usage.input_tokens = max(usage.input_tokens, len(output.prompt_token_ids))

                    if parser is not None:
                        stream_finished = first_out.finish_reason is not None
                        delta_msg = parser.parse_delta(
                            delta_text=delta_text,
                            delta_token_ids=delta_token_ids,
                            request=parser_request,
                            prompt_token_ids=prompt_token_ids,
                            finished=stream_finished,
                        )
                        await handle_parser_delta(delta_msg)
                    elif delta_text:
                        await emit_content_delta(delta_text)

        except asyncio.CancelledError:
            cancelled = True
        finally:
            aclose = getattr(gen, "aclose", None)
            if aclose is not None:
                try:
                    await aclose()
                except Exception:
                    logger.debug("Error closing generator for %s", active.request_id, exc_info=True)

        if self._response_cancel_event.is_set():
            cancelled = True

        if parser is not None and not stream_finished and not cancelled:
            # Engine-based parsers hold back trailing content until the stream
            # ends; flush it when the engine never reported a finish reason.
            delta_msg = parser.parse_delta(
                delta_text="",
                delta_token_ids=[],
                request=parser_request,
                prompt_token_ids=prompt_token_ids,
                finished=True,
            )
            await handle_parser_delta(delta_msg)

        if audio_resampler is not None and not cancelled:
            tail = audio_resampler.process(np.empty(0, dtype=np.float32), final=True)
            await emit_audio_delta(tail)

        status = "cancelled" if cancelled else "incomplete" if limit_reached else "completed"

        if is_audio:
            await self._send_event(
                types.ResponseAudioDoneEvent(
                    event_id=_gen_id("evt"),
                    type="response.output_audio.done",
                    response_id=response_id,
                    item_id=item_id,
                    output_index=output_index,
                    content_index=content_index,
                )
            )
            await self._send_event(
                types.ResponseAudioTranscriptDoneEvent(
                    event_id=_gen_id("evt"),
                    type="response.output_audio_transcript.done",
                    response_id=response_id,
                    item_id=item_id,
                    output_index=output_index,
                    content_index=content_index,
                    transcript=full_transcript,
                )
            )
        else:
            await self._send_event(
                types.ResponseTextDoneEvent(
                    event_id=_gen_id("evt"),
                    type="response.output_text.done",
                    response_id=response_id,
                    item_id=item_id,
                    output_index=output_index,
                    content_index=content_index,
                    text=full_text,
                )
            )

        # Reconstruct rather than mutate item_obj.status/.content in place:
        # pydantic does not validate/coerce plain attribute assignment after
        # construction, so `item_obj.content = [{...}]` would silently leave
        # item_obj.content holding raw dicts instead of Content objects --
        # _assistant_item_text's attribute-based access (part.transcript)
        # then always returns None for those, so no assistant turn's text
        # ever actually made it into a later response's prompt.
        item_obj = types.RealtimeConversationItemAssistantMessage(
            type="message",
            role="assistant",
            id=item_id,
            status="completed" if not cancelled and not limit_reached else "incomplete",
            content=(
                [{"type": "output_audio", "transcript": full_transcript}]  # type: ignore[list-item]
                if is_audio
                else [{"type": "output_text", "text": full_text}]  # type: ignore[list-item]
            ),
        )

        done_part = {"type": part_type, "text": full_text, "transcript": full_transcript}
        await self._send_event(
            types.ResponseContentPartDoneEvent(
                event_id=_gen_id("evt"),
                type="response.content_part.done",
                response_id=response_id,
                item_id=item_id,
                output_index=output_index,
                content_index=content_index,
                part=done_part,  # type: ignore[arg-type]
            )
        )

        await self._send_event(
            types.ResponseOutputItemDoneEvent(
                event_id=_gen_id("evt"),
                type="response.output_item.done",
                response_id=response_id,
                output_index=output_index,
                item=item_obj,  # type: ignore[arg-type]
            )
        )

        # Per spec, response.done always includes every output item that was
        # generated, regardless of final status -- so the item exists in
        # history either way. For a cancelled response we can't know how
        # much of it the user actually heard (no alignment between audio
        # timing and text/token position -- see conversation.item.truncate),
        # so rather than guess, the history copy gets empty content; the
        # wire events above already carried the real accumulated content.
        history_item = item_obj
        if cancelled:
            history_item = types.RealtimeConversationItemAssistantMessage(
                type="message",
                role="assistant",
                id=item_obj.id,
                status="incomplete",
                content=(
                    [{"type": "output_audio", "transcript": ""}]  # type: ignore[list-item]
                    if is_audio
                    else [{"type": "output_text", "text": ""}]  # type: ignore[list-item]
                ),
            )

        # A response that only called tools has no message item in `output`
        # (matches real OpenAI behavior) -- drop the placeholder rather than
        # keep an empty message. Scoped to a response that actually
        # completed: a cancelled response keeps today's empty-incomplete
        # message-item behavior regardless of any in-flight tool call, since
        # cancellation-mid-tool-call isn't handled specially here.
        #
        # total_audio_samples == 0 is required, not just empty text: the
        # tool parser classifies raw <tool_call>...</tool_call> text as
        # "not content", but the talker has no concept of that span and
        # synthesizes audio for the whole segment regardless (nothing in
        # _thinker_to_talker_prefill special-cases tool-call text) -- so a
        # "no content" tool-call response can still have real audio that was
        # actually streamed to and played by the client. Dropping the
        # message item in that case orphans that audio: a later
        # conversation.item.truncate against it fails with "not found"
        # (confirmed in production logs, audio_end_ms=6201 on an item that
        # had already been dropped here).
        drop_message_item = (
            not cancelled
            and total_audio_samples == 0
            and not (full_text or full_transcript)
            and bool(pending_tool_calls)
        )

        position = s.find_item_index(item_id)
        if targeted and (position is None or s.response_sources.get(item_id) is not response.source_token):
            if cancelled:
                await self._finish_cancelled_response(s, response_id, response, active)
                return
            raise ValueError("Targeted response placeholder was deleted")

        chain_after = previous_item_id
        dropped_truncation = None
        if position is not None:
            # A commit or deletion can change the predecessor during streaming.
            previous_item_id = s.items[position - 1].id if position else None
            if drop_message_item:
                # Save the request before removal clears metadata. Don't yield
                # between removing the placeholder and inserting its first call.
                dropped_truncation = s.pending_truncations_ms.get(item_id)
                chain_after = previous_item_id
                s.remove_item(item_id)
            else:
                s.replace_item(history_item)
                if item_obj.id:
                    s.item_duration_ms[item_obj.id] = total_audio_samples / SAMPLE_RATE_HZ * 1000
                    # Skip storing for tool-call responses: full_token_ids is
                    # the raw thinker stream (tool-call tags included), but
                    # this item's transcript/text is tool-parser-stripped,
                    # so truncation falls back to a blank transcript rather
                    # than splice raw tool markup into it.
                    if not pending_tool_calls:
                        s.item_token_ids[item_obj.id] = full_token_ids
                await self._send_conversation_item_added_and_done(history_item, previous_item_id)
                chain_after = history_item.id

            # Only now -- after item_duration_ms/item_token_ids are finally
            # populated (or the item is gone, for drop_message_item) -- is
            # it safe to resolve a conversation.item.truncate that arrived
            # while this response was still item_in_progress (see
            # _handle_item_truncate). Clearing item_in_progress first means
            # a truncate arriving from here on goes straight through
            # _handle_item_truncate's normal, non-deferred path.
            s.item_in_progress.pop(item_id, None)
            pending_event = s.pending_truncations_ms.get(item_id)
            if pending_event is not None:
                await self._do_item_truncate(pending_event)

        function_call_items: list[types.RealtimeConversationItemFunctionCall] = []
        for entry in pending_tool_calls.values():
            fc_item = types.RealtimeConversationItemFunctionCall(
                type="function_call",
                id=entry["item_id"],
                call_id=entry["call_id"],
                name=entry["name"] or "",
                arguments=entry["arguments"],
                status="completed" if not cancelled and not limit_reached else "incomplete",
            )
            # Link the first call synchronously when dropping the placeholder.
            # Across awaits, a deleted chain item must not be replaced by an ID reuse.
            follows_generated_item = not drop_message_item or bool(function_call_items)
            if targeted and follows_generated_item and s.response_sources.get(chain_after) is not response.source_token:
                raise ValueError("Targeted response chain was deleted")
            try:
                pos = s.insert_item(fc_item, previous_item_id=chain_after or "root")
                call_previous_id = s.items[pos - 1].id if pos else None
                if response.source_token is not None:
                    s.response_sources[fc_item.id] = response.source_token
                if targeted:
                    # Clients can return a result as soon as arguments.done is sent.
                    s.targeted_call_item_ids.add(fc_item.id)
            finally:
                # The truncate still needs a reply if the call exceeds capacity.
                if dropped_truncation is not None:
                    await self._send_error(
                        f"Item '{item_id}' produced no message content to truncate",
                        "invalid_request_error",
                        event_id=dropped_truncation.event_id,
                    )
                    dropped_truncation = None
            await self._send_event(
                types.ResponseFunctionCallArgumentsDoneEvent(
                    event_id=_gen_id("evt"),
                    type="response.function_call_arguments.done",
                    response_id=response_id,
                    item_id=entry["item_id"],
                    output_index=entry["output_index"],
                    call_id=entry["call_id"],
                    name=entry["name"] or "",
                    arguments=entry["arguments"],
                )
            )
            await self._send_event(
                types.ResponseOutputItemDoneEvent(
                    event_id=_gen_id("evt"),
                    type="response.output_item.done",
                    response_id=response_id,
                    output_index=entry["output_index"],
                    item=fc_item,  # type: ignore[arg-type]
                )
            )
            await self._send_conversation_item_added_and_done(fc_item, call_previous_id)
            chain_after = fc_item.id
            function_call_items.append(fc_item)

        usage.total_tokens = usage.input_tokens + usage.output_tokens

        status_details = None
        if cancelled:
            status_details = {
                "type": "cancelled",
                "reason": "client_cancelled",
            }
        elif limit_reached:
            status_details = {
                "type": "incomplete",
                "reason": "max_output_tokens",
            }

        output_items: list[Any] = [] if drop_message_item else [item_obj]
        output_items.extend(function_call_items)

        done_response = self._response_object(
            response_id,
            response,
            status,
            status_details=status_details,
            output=output_items,
            usage={
                "total_tokens": usage.total_tokens,
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
            },
        )

        if not self._mark_terminal_response(response_id):
            return
        await self._send_event(
            types.ResponseDoneEvent(
                event_id=_gen_id("evt"),
                type="response.done",
                response=done_response,
            )
        )

    # ------------------------------------------------------------------ #
    #  response.cancel                                                    #
    # ------------------------------------------------------------------ #

    async def _handle_response_cancel(self, event: types.ResponseCancelEvent):
        active = self.session.active_response
        if active is None:
            await self._send_error(
                "No response is in progress",
                RESPONSE_CANCEL_NOT_ACTIVE,
                event_id=event.event_id,
            )
            return
        response_id = getattr(event, "response_id", None)
        if response_id is not None and response_id != active.response_id:
            await self._send_error(
                f"Response '{response_id}' is not in progress",
                RESPONSE_CANCEL_NOT_ACTIVE,
                event_id=event.event_id,
            )
            return
        await self._cancel_active_response()

    async def _cancel_active_response(self) -> None:
        active = self.session.active_response
        if active is None:
            return
        self._response_cancel_event.set()
        # AsyncOmni enqueues a terminal abort output, but the response may
        # be awaiting a socket send instead. Cancel the task at its current
        # await; _run_response_inner catches cancellation to emit response.done.
        try:
            await self.engine.abort(active.request_id)
        except Exception:
            logger.exception("Failed to abort request %s", active.request_id)
        if self._response_task and not self._response_task.done():
            self._response_task.cancel()
            try:
                await self._response_task
            except asyncio.CancelledError:
                pass

    async def _cancel_active_transcription(self) -> None:
        """Abort the in-flight ASR request and stop the transcription worker.

        As in ``_cancel_active_response``, a terminal abort output cannot
        unblock a socket send. Cancel and await the active transcription job
        before stopping the worker. A disconnecting client will not read the
        queued transcripts.
        """
        request_id = self._active_transcription_request_id
        if request_id is not None:
            try:
                await self.engine.abort(request_id)
            except Exception:
                logger.exception("Failed to abort transcription request %s", request_id)
        job = self._active_transcription_job
        if job is not None and not job.done():
            job.cancel()
            await asyncio.gather(job, return_exceptions=True)
        if self._transcription_task is not None:
            task, self._transcription_task = self._transcription_task, None
            if not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

    # ------------------------------------------------------------------ #
    #  conversation.item.create                                           #
    # ------------------------------------------------------------------ #

    async def _handle_item_create(self, event: types.ConversationItemCreateEvent):
        item = event.item

        if (getattr(item, "type", None) or "").startswith("mcp_"):
            await self._send_unsupported_mcp(event.event_id)
            return

        try:
            self._validate_input_item(item)
            s = self.session
            previous_item_id = event.previous_item_id
            if previous_item_id is None and item.type == "function_call_output":
                previous_item_id = s.tool_result_predecessor(item.call_id)
            pos = s.insert_item(item, previous_item_id)
        except ValueError as e:
            await self._send_error(str(e), "invalid_request_error", event_id=event.event_id)
            return
        prev_id = s.items[pos - 1].id if pos > 0 else None

        await self._send_conversation_item_added_and_done(item, prev_id)

    def _validate_input_item(self, item: types.ConversationItem) -> None:
        if isinstance(item, types.RealtimeConversationItemUserMessage):
            for part in item.content:
                if part.type == "input_image" and not part.image_url:
                    raise ValueError("input_image requires an image_url")
                if part.type == "input_audio" and part.audio:
                    self._decode_pcm16(part.audio)
        elif isinstance(item, types.RealtimeConversationItemAssistantMessage):
            for part in item.content:
                if part.type == "output_audio" and part.audio:
                    raise ValueError("Client-provided assistant audio is not supported")

    # ------------------------------------------------------------------ #
    #  conversation.item.delete                                           #
    # ------------------------------------------------------------------ #

    async def _handle_item_delete(self, event: types.ConversationItemDeleteEvent):
        item_id = event.item_id

        # Per spec: "Send this event when you want to remove any item from
        # the conversation history" -- no positional restriction, the only
        # failure case is the item not existing.
        removed = self.session.remove_item(item_id)
        if removed is self._active_transcription_item and self._active_transcription_job is not None:
            self._active_transcription_job.cancel()
        job = self._transcription_tasks.pop(item_id, None)
        if job is not None:
            job.cancel()
            await asyncio.gather(job, return_exceptions=True)
        if removed is None:
            await self._send_error(
                f"Item '{item_id}' not found",
                "invalid_request_error",
                event_id=event.event_id,
            )
            return

        await self._send_event(
            types.ConversationItemDeletedEvent(
                event_id=_gen_id("evt"),
                type="conversation.item.deleted",
                item_id=item_id,
            )
        )

    # ------------------------------------------------------------------ #
    #  conversation.item.retrieve                                         #
    # ------------------------------------------------------------------ #

    async def _handle_item_retrieve(self, event: types.ConversationItemRetrieveEvent):
        item_id = event.item_id

        item = self.session.find_item(item_id)
        if item is None:
            await self._send_error(
                f"Item '{item_id}' not found",
                "invalid_request_error",
                event_id=event.event_id,
            )
            return

        await self._send_json(
            {
                "event_id": _gen_id("evt"),
                "type": "conversation.item.retrieved",
                "item": self._public_item(item),
            }
        )

    # ------------------------------------------------------------------ #
    #  conversation.item.truncate                                         #
    # ------------------------------------------------------------------ #

    async def _handle_item_truncate(self, event: types.ConversationItemTruncateEvent):
        item_id = event.item_id
        s = self.session

        item = s.find_item(item_id)
        if item is None:
            await self._send_error(
                f"Item '{item_id}' not found",
                "invalid_request_error",
                event_id=event.event_id,
            )
            return

        if not isinstance(item, types.RealtimeConversationItemAssistantMessage):
            await self._send_error(
                "Can only truncate assistant messages",
                "invalid_request_error",
                event_id=event.event_id,
            )
            return

        # Record intent unconditionally. If the item's own response is still
        # generating (item_in_progress), item_duration_ms/item_token_ids
        # don't exist yet and the placeholder's content is still empty --
        # applying the truncation now would be a silent no-op, and
        # _run_response_inner's own finalization write would clobber it
        # afterward regardless (blank-on-cancel, or the full untruncated
        # content if the response isn't cancelled and keeps generating past
        # this point). Deferring to finalization -- the one place
        # item_token_ids is finally complete -- closes that race regardless
        # of which order the two arrive in; see _run_response_inner's own
        # check of this dict at finalization time.
        s.pending_truncations_ms[item_id] = event

        if not s.item_in_progress.get(item_id, False):
            await self._do_item_truncate(event)

    async def _do_item_truncate(self, event: types.ConversationItemTruncateEvent) -> None:
        """Apply a conversation.item.truncate once the target item is no
        longer in progress -- called either directly from
        _handle_item_truncate (item already finalized) or from
        _run_response_inner's finalization (item was still in progress when
        the truncate first arrived)."""
        s = self.session
        item_id = event.item_id
        # A second truncate may have arrived (and overwritten
        # pending_truncations_ms) while the first was still waiting on this
        # same in-progress item -- always honor the latest recorded value
        # rather than the one on the event that happened to trigger this call.
        effective_event = s.pending_truncations_ms.pop(item_id, None) or event
        content_index = effective_event.content_index
        audio_end_ms = effective_event.audio_end_ms

        item = s.find_item(item_id)
        if item is None:
            # Deleted/removed between the truncate request and its
            # resolution (e.g. conversation.item.delete raced ahead, or
            # drop_message_item removed it in _run_response_inner) --
            # nothing left to truncate.
            return
        if not isinstance(item, types.RealtimeConversationItemAssistantMessage):
            return

        duration_ms = s.item_duration_ms.get(item_id)
        if duration_ms is not None and audio_end_ms > duration_ms:
            await self._send_error(
                f"audio_end_ms ({audio_end_ms}) is greater than the actual audio duration",
                "invalid_request_error",
                event_id=effective_event.event_id,
            )
            return

        new_content = list(item.content)
        if not 0 <= content_index < len(new_content):
            # Reject an invalid content index before changing the history.
            await self._send_error(
                f"content_index {content_index} is out of range for item '{item_id}'",
                "invalid_request_error",
                event_id=effective_event.event_id,
            )
            return

        # Preserve only the transcript prefix proportional to the audio heard.
        # Exact token/audio alignment is model-specific, so fall back to an
        # empty transcript when token IDs or duration are unavailable.
        truncated_text = self._truncate_transcript(item_id, audio_end_ms)
        part = new_content[content_index]
        if hasattr(part, "transcript"):
            new_content[content_index] = {
                "type": "output_audio",
                "transcript": truncated_text,
            }
        elif hasattr(part, "text"):
            new_content[content_index] = {"type": "output_text", "text": truncated_text}
        truncated_item = types.RealtimeConversationItemAssistantMessage(
            type="message",
            role="assistant",
            id=item_id,
            status=item.status,
            content=new_content,  # type: ignore[arg-type]
        )
        s.replace_item(truncated_item)

        await self._send_event(
            types.ConversationItemTruncatedEvent(
                event_id=_gen_id("evt"),
                type="conversation.item.truncated",
                item_id=item_id,
                content_index=content_index,
                audio_end_ms=audio_end_ms,
            )
        )

    # ------------------------------------------------------------------ #
    #  History -> prompt serialization                                    #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _convert_tools(tools: list) -> list[dict]:
        """RealtimeFunctionTool is flat (type/name/description/parameters);
        apply_chat_template(tools=...) and ChatCompletionToolsParam both
        expect the chat-completions nested shape. MCP tools
        (RealtimeResponseCreateMcpTool) are not handled -- skipped.
        """
        converted = []
        for tool in tools:
            if getattr(tool, "type", None) != "function":
                continue
            function: dict[str, Any] = {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            }
            converted.append({"type": "function", "function": function})
        return converted

    @staticmethod
    def _convert_tool_choice(
        tool_choice: Any,
    ) -> str | ChatCompletionNamedToolChoiceParam | None:
        if tool_choice is None:
            return None
        if isinstance(tool_choice, str):
            return tool_choice
        choice_type = getattr(tool_choice, "type", None)
        name = getattr(tool_choice, "name", None)
        if choice_type == "function" and name:
            return ChatCompletionNamedToolChoiceParam(
                type="function",
                function={"name": name},
            )
        return "auto"

    def _assistant_item_text(self, item: types.RealtimeConversationItemAssistantMessage) -> str:
        """Return the assistant item's stored transcript or text."""
        for part in item.content:
            text = getattr(part, "transcript", None) or getattr(part, "text", None)
            if text:
                return text
        return ""

    def _resolve_response_input(self, items: list[Any]) -> list[types.ConversationItem]:
        resolved: list[types.ConversationItem] = []
        for item in items:
            if getattr(item, "type", None) != "item_reference":
                self._validate_input_item(item)
                resolved.append(item)
                continue
            item_id = getattr(item, "id", None)
            referenced = self.session.find_item(item_id) if item_id else None
            if referenced is None:
                raise ValueError(f"Item '{item_id}' not found")
            self._validate_input_item(referenced)
            resolved.append(referenced)
        return resolved

    def _truncate_transcript(self, item_id: str, audio_end_ms: float) -> str:
        """Estimate the transcript prefix heard before ``audio_end_ms``."""
        token_ids = self.session.item_token_ids.get(item_id)
        duration_ms = self.session.item_duration_ms.get(item_id)
        if not token_ids or duration_ms is None or duration_ms <= 0:
            return ""
        tokens_heard = int(len(token_ids) * audio_end_ms / duration_ms)
        if tokens_heard <= 0:
            return ""
        raw_tok = getattr(self._tokenizer, "tokenizer", self._tokenizer)
        return raw_tok.decode(token_ids[:tokens_heard], skip_special_tokens=True)

    async def _build_full_prompt(
        self,
        tools: list | None = None,
        *,
        instructions: str | None = None,
        items: list[types.ConversationItem] | None = None,
        reasoning_effort: str | None = None,
        voice: str | None = None,
        skip_mm_cache: bool = False,
    ) -> EngineInput:
        """Render the effective conversation through normal chat preprocessing."""
        chat_handler = self.chat_handler

        s = self.session
        effective_instructions = instructions if instructions is not None else s.config.instructions
        effective_items = items if items is not None else s.items
        messages: list[ChatCompletionMessageParam] = []
        converted_tools = self._convert_tools(tools) if tools else None

        if effective_instructions:
            messages.append({"role": "system", "content": effective_instructions})

        for item in effective_items:
            if item.type == "function_call":
                # Some chat templates iterate message content unconditionally.
                messages.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": item.call_id,
                                "type": "function",
                                "function": {"name": item.name, "arguments": item.arguments},
                            }
                        ],
                    }
                )
                continue
            if item.type == "function_call_output":
                messages.append({"role": "tool", "tool_call_id": item.call_id, "content": item.output})
                continue

            role = getattr(item, "role", None)
            if role == "user":
                content: list[ChatCompletionContentPartParam] = []
                for part in item.content:
                    if part.type == "input_audio" and part.audio:
                        audio_bytes = self._decode_pcm16(part.audio, MAX_INPUT_AUDIO_BUFFER_BYTES)
                        content.append(
                            ChatCompletionContentPartInputAudioParam(
                                type="input_audio",
                                input_audio=InputAudio(
                                    data=self._pcm16_wav_b64(audio_bytes),
                                    format="wav",
                                ),
                            )
                        )
                    elif part.type == "input_text" and part.text:
                        content.append(ChatCompletionContentPartTextParam(type="text", text=part.text))
                    elif part.type == "input_image" and part.image_url:
                        image_url = ImageURL(url=part.image_url)
                        if part.detail is not None:
                            image_url["detail"] = part.detail
                        content.append(ChatCompletionContentPartImageParam(type="image_url", image_url=image_url))
                if content:
                    messages.append(ChatCompletionUserMessageParam(role="user", content=content))
            elif role == "assistant":
                text = self._assistant_item_text(item)
                if text:
                    messages.append({"role": "assistant", "content": text})
            elif role == "system":
                text = "".join(part.text for part in item.content if part.type == "input_text" and part.text)
                if text:
                    messages.append({"role": "system", "content": text})

        # Prompt-length probes reserve output tokens themselves. Pin
        # ChatCompletionRequest.build_tok_params leaves max_output_tokens
        # unset when max_tokens is omitted, so pass 0 to measure the prompt
        # against the full context window.
        request = ChatCompletionRequest(
            model=self.model_name,
            messages=messages,
            max_completion_tokens=0,
            reasoning_effort=reasoning_effort,
        )
        _, (engine_input,) = await chat_handler._preprocess_chat(
            request,
            messages,
            default_template=request.chat_template or chat_handler.chat_template,
            default_template_content_format=chat_handler.chat_template_content_format,
            default_template_kwargs=chat_handler._effective_chat_template_kwargs(request),
            tool_dicts=converted_tools,
            skip_mm_cache=skip_mm_cache,
        )
        if engine_input.get("prompt_token_ids") is None:
            raise RuntimeError("Realtime renderer did not return prompt token IDs")
        effective_voice = voice if voice is not None else s.output_voice
        if effective_voice:
            set_prompt_speaker(engine_input, effective_voice)
        return engine_input

    # ------------------------------------------------------------------ #
    #  Audio output processing                                            #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _tensor_to_numpy(value) -> np.ndarray | None:
        if value is None:
            return None
        if isinstance(value, np.ndarray):
            arr = value
        elif hasattr(value, "detach"):
            arr = value.detach().float().cpu().numpy()
        else:
            try:
                arr = np.asarray(value)
            except Exception:
                return None
        if arr.ndim > 1:
            arr = arr.reshape(-1)
        return arr.astype(np.float32, copy=False)

    def _extract_audio_deltas(self, output) -> list[np.ndarray]:
        """Return this engine step's new audio samples, as-is.

        Qwen3-Omni's code2wav already returns non-overlapping increments per
        step -- both chunked_decode and chunked_decode_streaming
        (qwen3_omni_code2wav.py) explicitly slice the left-context overlap
        *out* of their own output before returning it (see
        `wav_chunk[..., context_size * self.total_upsample:]` and the
        `start = left_context_size * total_upsample - tail` slice
        respectively), specifically so nothing downstream has to re-derive
        what's new. This used to also diff each array against a stored
        reference of the previous one (np.allclose with a loose tolerance)
        as a defensive guard -- removed because it was solving a problem
        the model already solves, and had a real failure mode: two
        independent (already-correct) increments landing within tolerance
        of each other by coincidence -- most likely on quiet/near-silent
        passages -- would make it wrongly treat the second one as
        "old prefix + new tail" and silently drop the portion it mistook
        for overlap, corrupting playback for the rest of that response.
        """
        from collections.abc import Mapping

        mm = getattr(output, "multimodal_output", None)
        if mm is None or not isinstance(mm, Mapping):
            return []

        key = "audio" if "audio" in mm else ("model_outputs" if "model_outputs" in mm else None)
        if key is None:
            return []

        raw_audio = mm.get(key)
        chunks: list[np.ndarray] = []

        if isinstance(raw_audio, (list, tuple)):
            if raw_audio:
                arr = self._tensor_to_numpy(raw_audio[-1])
                if arr is not None and arr.size > 0:
                    chunks.append(arr)
        else:
            arr = self._tensor_to_numpy(raw_audio)
            if arr is not None and arr.size > 0:
                chunks.append(arr)
        return chunks

    @staticmethod
    def _pcm16_b64(audio_f32: np.ndarray) -> str:
        clipped = np.clip(audio_f32, -1.0, 1.0)
        pcm16 = (clipped * 32767.0).astype(np.int16)
        return base64.b64encode(pcm16.tobytes()).decode()

    @staticmethod
    def _stretch_audio_delta(chunk: np.ndarray, speed: float) -> np.ndarray:
        """Time-stretch one audio delta with the shared speed helper.

        Each delta is stretched independently, so chunk boundaries are not
        phase-continuous. A stateful streaming stretcher is the proper fix.
        """
        if speed == 1.0:
            return chunk

        return AudioMixin.apply_speed_adjustment(np.asarray(chunk, dtype=np.float32), speed)

    # ------------------------------------------------------------------ #
    #  Server event emission                                              #
    # ------------------------------------------------------------------ #

    def _public_item(self, item: Any) -> dict[str, Any]:
        # Keep input PCM in model history, never in conversation-item events.
        data = self._dump_model(item)
        for part in data.get("content", ()):
            if isinstance(part, dict) and part.get("type") == "input_audio":
                part.pop("audio", None)
        return data

    async def _send_conversation_item_added_and_done(self, item: Any, previous_item_id: str | None) -> None:
        try:
            item_data = self._public_item(item)
        except Exception:
            logger.exception("[realtime] failed to serialize conversation item")
            self._connected = False
            return

        for event_type in ("conversation.item.added", "conversation.item.done"):
            await self._send_json(
                {
                    "event_id": _gen_id("evt"),
                    "type": event_type,
                    "previous_item_id": previous_item_id,
                    "item": item_data,
                }
            )

    async def _send_event(self, event) -> None:
        if self._session_trace is not None and isinstance(event, types.ResponseDoneEvent):
            self._session_trace.finish_turn(event.response.id, event.response.status)
        try:
            data = self._dump_model(event) if hasattr(event, "model_dump") else event
        except Exception:
            logger.exception("[realtime] failed to serialize %s", getattr(event, "type", None))
            self._connected = False
            return
        await self._send_payload(data, getattr(event, "type", None))

    @staticmethod
    def _dump_model(model: Any) -> dict[str, Any]:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Pydantic serializer warnings",
                category=UserWarning,
            )
            return model.model_dump(mode="json", exclude_none=True)

    async def _send_json(self, payload: dict) -> None:
        await self._send_payload(payload, payload.get("type"))

    async def _send_payload(self, payload: Any, event_type: str | None) -> None:
        if not self._connected:
            return
        try:
            async with self._send_lock:
                await self.ws.send_text(json.dumps(payload))
        except Exception:
            logger.warning("[realtime] send failed, marking connection dead: %s", event_type, exc_info=True)
            self._connected = False

    async def _send_error(
        self,
        message: str,
        code: str | None = "server_error",
        event_id: str | None = None,
        *,
        error_type: str = "invalid_request_error",
        param: str | None = None,
    ) -> None:
        error_data: dict[str, Any] = {
            "type": error_type,
            "code": code,
            "message": message,
            "param": param,
            "event_id": event_id,
        }
        await self._send_event(
            types.RealtimeErrorEvent(
                event_id=_gen_id("evt"),
                type="error",
                error=error_data,  # type: ignore[arg-type]
            )
        )

    async def _send_session_created(self) -> None:
        session_obj = self._build_session_object()
        await self._send_event(
            types.SessionCreatedEvent(
                event_id=_gen_id("evt"),
                type="session.created",
                session=session_obj,  # type: ignore[arg-type]
            )
        )

    async def _send_session_updated(self) -> None:
        session_obj = self._build_session_object()
        await self._send_event(
            types.SessionUpdatedEvent(
                event_id=_gen_id("evt"),
                type="session.updated",
                session=session_obj,  # type: ignore[arg-type]
            )
        )

    def _build_session_object(self) -> dict[str, Any]:
        s = self.session
        obj = s.config.model_dump(exclude_none=True)
        obj["object"] = "realtime.session"
        obj["id"] = s.session_id
        obj["expires_at"] = int(s.expires_at)
        if self._transcription_mode:
            # #11074: acknowledge the effective transcription session, so a
            # client echoing the acknowledged settings back keeps the mode
            # instead of switching the session off. The GA session shape
            # carries the ASR options under audio.input.transcription.
            obj["type"] = "transcription"
            obj["object"] = "realtime.transcription_session"
        return obj

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import asyncio
import binascii
import io
import json
import warnings
import wave
from collections.abc import Callable, Coroutine
from typing import TYPE_CHECKING, Any

import pybase64 as base64
from fastapi import WebSocket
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
from openai.types.realtime.realtime_response_create_audio_output import OutputVoiceID
from openai.types.realtime.realtime_response_create_mcp_tool import RealtimeResponseCreateMcpTool
from openai.types.realtime.realtime_tools_config_union import Mcp
from openai.types.responses.tool_choice_mcp import ToolChoiceMcp
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionNamedToolChoiceParam,
    ChatCompletionRequest,
)
from vllm.exceptions import VLLMValidationError
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.inputs import EngineInput

    from vllm_omni.entrypoints.openai.realtime.turn.response import _ResolvedResponse

from vllm_omni.engine.duplex.turn_detection import (
    SileroVADBackendProvider,
    SmartTurnBackendProvider,
    TurnDetector,
)
from vllm_omni.entrypoints.async_omni import AsyncOmni, SubmissionSignal
from vllm_omni.entrypoints.openai.realtime.turn.session import (
    TurnSessionState,
    _gen_id,
)
from vllm_omni.tracing import SessionTrace
from vllm_omni.utils.speakers import (
    get_supported_speakers,
    set_prompt_speaker,
    validate_requested_speaker,
)

logger = init_logger(__name__)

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


def _new_mm_hashes(engine_input: EngineInput) -> list[str]:
    """Only payloads sent with data can leave new entries in the sender cache."""
    if "type" not in engine_input or engine_input["type"] != "multimodal" or engine_input.get("skip_mm_cache"):
        return []
    return [
        key
        for modality, items in engine_input["mm_kwargs"].items()
        for key, item in zip(engine_input["mm_hashes"][modality], items)
        if item is not None
    ]


class _UnmatchedToolResultsError(VLLMValidationError):
    """This input has no renderable messages after matching tool results."""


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


class TurnConversation:
    """Shared connection state, history operations and prompt conversion for one turn-based session."""

    def __init__(
        self,
        websocket: WebSocket,
        engine: AsyncOmni,
        model_name: str,
        chat_handler: Any,
        vad_backend_provider: SileroVADBackendProvider | None = None,
        semantic_vad_backend_provider: SmartTurnBackendProvider | None = None,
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

        self.session = TurnSessionState()
        self.session.config.model = model_name

        self._connected = True
        self._response_task: asyncio.Task | None = None
        self._active_resolved_response: _ResolvedResponse | None = None
        # A closing turn's events must finish before a replacement response
        # starts (see _cancel_active_response); a send stuck on a client
        # that stopped reading bounds how long the dispatcher waits for
        # them, so the receive loop is never blocked indefinitely.
        self._closing_drain_timeout: float = 60.0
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
        self._active_transcription_request_id: str | None = None
        self._transcription_submitted: asyncio.Future[None] | None = None
        self._abandoned_renders: set[asyncio.Task[EngineInput]] = set()
        self._response_cancel_event = asyncio.Event()
        self._send_lock = asyncio.Lock()
        self._session_trace: SessionTrace | None = None

    def _track_mm_submission(self, engine_input: EngineInput) -> tuple[asyncio.Future[None] | None, Callable[[], None]]:
        hashes = _new_mm_hashes(engine_input)
        submitted = SubmissionSignal() if hashes else None

        def invalidate_unsent() -> None:
            nonlocal hashes
            if (
                hashes
                and submitted is not None
                and (not submitted.done() or submitted.cancelled() or submitted.revoked)
            ):
                self.chat_handler.renderer.queue_mm_cache_invalidations(hashes)
                hashes = []

        return submitted, invalidate_unsent

    async def _await_cached_render(self, prompt: Coroutine[Any, Any, EngineInput]) -> EngineInput:
        render = asyncio.create_task(prompt)
        try:
            return await asyncio.shield(render)
        except asyncio.CancelledError:
            # Cancelling the caller cannot stop the renderer's executor thread.
            if render.done():
                self._discard_abandoned_render(render)
            else:
                self._abandoned_renders.add(render)
                render.add_done_callback(self._discard_abandoned_render)
            raise

    def _discard_abandoned_render(self, task: asyncio.Task[EngineInput]) -> None:
        self._abandoned_renders.discard(task)
        if task.cancelled() or task.exception() is not None:
            return
        hashes = _new_mm_hashes(task.result())
        if hashes:
            self.chat_handler.renderer.queue_mm_cache_invalidations(hashes)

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
            # Only language and prompt affect transcription; clear the
            # unsupported transcription options before echoing the session.
            transcription = audio_input.transcription
            if transcription is not None:
                transcription.model = self.model_name
                transcription.delay = None
                transcription.keywords = None
                transcription.languages = None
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

    async def _handle_item_create(self, event: types.ConversationItemCreateEvent):
        item = event.item

        if (getattr(item, "type", None) or "").startswith("mcp_"):
            await self._send_unsupported_mcp(event.event_id)
            return

        try:
            self._validate_input_item(item)
            s = self.session
            pos = s.insert_item(item, event.previous_item_id)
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

    async def _handle_item_delete(self, event: types.ConversationItemDeleteEvent):
        item_id = event.item_id

        # Per spec: "Send this event when you want to remove any item from
        # the conversation history" -- no positional restriction, the only
        # failure case is the item not existing.
        removed = self.session.remove_item(item_id)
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
                "item": item.model_dump(exclude_none=True),
            }
        )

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

        pending_call_ids: set[str] = set()
        for item in effective_items:
            if item.type == "function_call":
                if item.call_id:
                    pending_call_ids.add(item.call_id)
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
                if item.call_id not in pending_call_ids:
                    continue
                pending_call_ids.remove(item.call_id)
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

        if not messages and any(item.type == "function_call_output" for item in effective_items):
            raise _UnmatchedToolResultsError(
                "No matching function call for the supplied tool results. Include the call before its result.",
                parameter="input",
            )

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

    async def _send_conversation_item_added_and_done(self, item: Any, previous_item_id: str | None) -> None:
        try:
            item_data = self._dump_model(item)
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

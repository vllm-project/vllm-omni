# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pybase64 as base64
from openai.types import realtime as types
from opentelemetry import context, trace
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatCompletionToolsParam,
)
from vllm.exceptions import VLLMValidationError
from vllm.logger import init_logger
from vllm.sampling_params import RequestOutputKind, SamplingParams

if TYPE_CHECKING:
    from vllm.inputs import EngineInput

from vllm_omni.entrypoints.openai.audio_utils_mixin import AudioMixin
from vllm_omni.entrypoints.openai.realtime.turn.conversation import (
    SAMPLE_RATE_HZ,
    TurnConversation,
    _RealtimeRequestError,
    _UnmatchedToolResultsError,
    _UnsupportedAudioFormatError,
)
from vllm_omni.entrypoints.openai.realtime.turn.session import (
    ActiveResponse,
    ResponseUsage,
    TurnSessionState,
    _gen_id,
)
from vllm_omni.utils.audio import audio_chunk_sample_rate
from vllm_omni.utils.audio_resample import StreamingAudioResampler

logger = init_logger(__name__)


AUTO_TRUNCATION_TRIGGER_RATIO = 0.8
AUTO_TRUNCATION_TARGET_RATIO = 0.5

# OpenAI's error code for a cancel when no matching response is in progress.
RESPONSE_CANCEL_NOT_ACTIVE = "response_cancel_not_active"


def _is_prompt_limit_error(exc: VLLMValidationError) -> bool:
    return exc.parameter in {"input_text", "input_tokens"}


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


class ResponseMixin(TurnConversation):
    """Resolve, generate and cancel a conversation response."""

    @staticmethod
    def _resolve_tools_and_choice(
        s: TurnSessionState,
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
        return _ResolvedResponse(
            input=resolved_input,
            instructions=instructions,
            modalities=list(modalities),
            max_output_tokens=max_output_tokens,
            tools=tools,
            tool_choice=tool_choice,
            metadata=metadata,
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
        feasible: list[types.ConversationItem] | None = None
        while low < high:
            middle = (low + high) // 2
            candidate = all_items[middle:]
            try:
                engine_input, total = await probe_prompt(candidate)
            except _UnmatchedToolResultsError:
                high = middle
                continue
            items = candidate
            if total <= target:
                high = middle
                feasible = candidate
            else:
                low = middle + 1

        if feasible is not None:
            return feasible
        if low == len(all_items):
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

        active = s.active_response
        if active is not None:
            try:
                initial_items = await self._truncate_prompt_items(response)
            except VLLMValidationError as exc:
                # A closing turn can announce a call before inserting it into
                # history. Recheck its early result after the bounded wait below.
                if not (isinstance(exc, _UnmatchedToolResultsError) and response.input is None and active.closing):
                    await self._send_error(str(exc), "invalid_request_error", event_id=event.event_id)
                    return
            else:
                if initial_items is None:
                    await self._send_error(
                        "The response input exceeds the model's input token limit",
                        "invalid_request_error",
                        event_id=event.event_id,
                    )
                    return

            if s.active_response is not None:
                if not await self._cancel_active_response(wait_for_closing=True):
                    # The previous turn's closing events are stuck (a client
                    # that stopped reading): starting now would build the new
                    # prompt before the finished turn is committed, so reject
                    # without touching the closing task. The receive loop keeps
                    # reading, so a queued disconnect still reaches _cleanup,
                    # whose teardown cancels the stuck send. The error itself
                    # must not be awaited inline -- it would block on the same
                    # stuck send -- so it is delivered from a task.
                    async def _tell_client_still_finishing() -> None:
                        try:
                            await self._send_error(
                                "The previous response is still finishing; retry the request once it completes",
                                "server_error",
                                event_id=event.event_id,
                            )
                        except Exception:
                            logger.debug("[realtime] could not deliver still-finishing error", exc_info=True)

                    asyncio.create_task(_tell_client_still_finishing())
                    return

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
            prompt = self._build_full_prompt(
                tools=response.tools,
                instructions=response.instructions,
                items=preflight_items,
                reasoning_effort=response.reasoning_effort,
                voice=response.voice,
            )
            engine_input = await self._await_cached_render(prompt)
        except VLLMValidationError as exc:
            await self._send_error(str(exc), "invalid_request_error", event_id=event.event_id)
            return
        if response.input is None:
            s.commit_model_context_items(preflight_items)
        else:
            for item in response.input:
                s.reserve_item_call_id(item)

        response_id = _gen_id("resp")
        submitted, invalidate_unsent = self._track_mm_submission(engine_input)
        try:
            await self._send_event(
                types.ResponseCreatedEvent(
                    event_id=_gen_id("evt"),
                    type="response.created",
                    response=self._response_object(response_id, response, "in_progress"),
                )
            )
        except (asyncio.CancelledError, Exception):
            invalidate_unsent()
            raise

        s.active_response = ActiveResponse(response_id=response_id, request_id=f"rt-{response_id}")
        self._active_resolved_response = response

        self._response_cancel_event.clear()
        s.active_response.submitted = submitted

        async def run_response() -> None:
            try:
                await self._run_response(response_id, response, engine_input)
            finally:
                # A revoked submit may finish during abort(), before done callbacks run.
                invalidate_unsent()

        self._response_task = asyncio.create_task(run_response())
        if submitted is not None:
            # A task cancelled before its first step never enters the finally block.
            self._response_task.add_done_callback(lambda _: invalidate_unsent())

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
                self._active_resolved_response = None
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
        s: TurnSessionState,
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
        s: TurnSessionState,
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

        previous_item_id = s.items[-1].id if s.items else None
        s.insert_item(item_obj)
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
                        "call_id": s.new_function_call_id(tc.id),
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
        if active.submitted is not None:
            opt_kwargs["submitted"] = active.submitted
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
            # Generation is over; only generator cleanup and the closing
            # events remain. Mark the response as closing *before* awaiting
            # generator cleanup: aclose() may suspend, and a response.cancel
            # landing in that window must not cancel the task and drop the
            # finished item from the conversation (#12880). A genuine
            # mid-generation cancel has already raised (cancelled=True), so
            # it still takes the normal cancelled-response teardown.
            active.closing = True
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

        item_idx = s.find_item_index(item_id)
        if item_idx is not None:
            chain_after = s.items[item_idx - 1].id if item_idx > 0 else None
            # Captured before remove_item below, whose own cleanup pops
            # pending_truncations_ms as part of deleting the item -- reading
            # it only after (as the item_in_progress.pop block used to)
            # would silently lose a truncate that arrived while this
            # response was still in progress and later turned out to be
            # tool-call-only (drop_message_item), with no ack or error ever
            # sent back to the client.
            pending_event = s.pending_truncations_ms.get(item_id)
            if drop_message_item:
                s.remove_item(item_id)
                if pending_event is not None:
                    await self._send_error(
                        f"Item '{item_id}' produced no message content to truncate",
                        "invalid_request_error",
                        event_id=pending_event.event_id,
                    )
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
                await self._send_conversation_item_added_and_done(history_item, chain_after)
                chain_after = history_item.id

            # Only now -- after item_duration_ms/item_token_ids are finally
            # populated (or the item is gone, for drop_message_item) -- is
            # it safe to resolve a conversation.item.truncate that arrived
            # while this response was still item_in_progress (see
            # _handle_item_truncate). Clearing item_in_progress first means
            # a truncate arriving from here on goes straight through
            # _handle_item_truncate's normal, non-deferred path.
            s.item_in_progress.pop(item_id, None)
            if not drop_message_item and pending_event is not None:
                await self._do_item_truncate(pending_event)
        else:
            chain_after = previous_item_id

        function_call_items: list[types.RealtimeConversationItemFunctionCall] = []
        for entry in pending_tool_calls.values():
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
            fc_item = types.RealtimeConversationItemFunctionCall(
                type="function_call",
                id=entry["item_id"],
                call_id=entry["call_id"],
                name=entry["name"] or "",
                arguments=entry["arguments"],
                status="completed" if not cancelled and not limit_reached else "incomplete",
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
            chain_after = s.insert_function_call(fc_item, chain_after)
            await self._send_conversation_item_added_and_done(fc_item, chain_after)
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

    async def _cancel_active_response(self, *, wait_for_closing: bool = False) -> bool:
        """Tear down the active response, or step aside during its closing phase.

        Returns False only when ``wait_for_closing`` was requested and the
        closing events did not finish within ``_closing_drain_timeout`` (a
        send stuck on a client that stopped reading): the finished turn is
        not committed yet, so a replacement response must not start on top
        of it. Without ``wait_for_closing`` the call never parks the caller
        behind a closing send.
        """
        active = self.session.active_response
        if active is None:
            return True
        if not active.closing or not self._connected:
            self._response_cancel_event.set()
            if active.submitted is not None:
                active.submitted.cancel()
            try:
                await self.engine.abort(active.request_id)
            except Exception:
                logger.exception("Failed to abort request %s", active.request_id)

        if active.closing and self._connected:
            if not wait_for_closing:
                return True
            task = self._response_task
            if task is not None and not task.done() and task is not asyncio.current_task():
                try:
                    await asyncio.wait_for(asyncio.shield(task), timeout=self._closing_drain_timeout)
                except asyncio.TimeoutError:
                    return False
                except Exception:
                    # _run_response already logged its own failure; a
                    # failed closing task must not take the new response
                    # down with it.
                    pass
            return True
        if self._response_task and not self._response_task.done():
            self._response_task.cancel()
            try:
                await self._response_task
            except asyncio.CancelledError:
                pass
        resolved = self._active_resolved_response
        if not active.terminal_event_sent and resolved is not None:
            try:
                await self._finish_cancelled_response(self.session, active.response_id, resolved, active)
            finally:
                if self.session.active_response is active:
                    self.session.active_response = None
                if self._active_resolved_response is resolved:
                    self._active_resolved_response = None
        return True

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

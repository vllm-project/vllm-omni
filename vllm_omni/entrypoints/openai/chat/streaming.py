# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
import time
from collections.abc import AsyncGenerator, AsyncIterator
from typing import TYPE_CHECKING, Any, Final

from fastapi import Request
from vllm.entrypoints.generate.base.protocol import (
    DeltaFunctionCall,
    DeltaMessage,
    DeltaToolCall,
    RequestResponseMetadata,
)
from vllm.entrypoints.launchers.launcher import terminate_if_errored
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionNamedToolChoiceParam,
    ChatCompletionRequest,
    ChatCompletionResponseStreamChoice,
)
from vllm.entrypoints.openai.chat_completion.serving import _make_prompt_tokens_details
from vllm.entrypoints.openai.parser.harmony_utils import get_streamable_parser_for_assistant
from vllm.entrypoints.serve.engine.protocol import ErrorResponse, UsageInfo
from vllm.entrypoints.serve.utils.api_utils import should_include_usage
from vllm.entrypoints.serve.utils.tool_calls_utils import maybe_filter_parallel_tool_calls, resolve_finish_reason
from vllm.logger import init_logger
from vllm.outputs import RequestOutput
from vllm.parser.utils import count_chat_history_tool_calls as get_history_tool_calls_cnt
from vllm.reasoning import ReasoningParser
from vllm.renderers.chat_utils import ConversationMessage, make_tool_call_id
from vllm.tokenizers import TokenizerLike as AnyTokenizer
from vllm.tool_parsers import ToolParser
from vllm.tool_parsers.streaming import RequiredToolCallScanner, extract_required_tool_call_streaming
from vllm.utils.collection_utils import as_list
from vllm.v1.engine.exceptions import EngineDeadError

from vllm_omni.entrypoints.openai.protocol import OmniChatCompletionStreamResponse
from vllm_omni.metrics import definitions as _metric_defs
from vllm_omni.metrics.modality import observe_audio_first_packet, observe_audio_streaming_finalize
from vllm_omni.utils.audio import audio_chunk_pcm_bytes, audio_chunk_sample_rate

if TYPE_CHECKING:
    from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

logger = init_logger(__name__)


async def stream_chat_completion(
    serving: "OmniOpenAIServingChat",
    request: ChatCompletionRequest,
    result_generator: AsyncIterator[RequestOutput],
    request_id: str,
    model_name: str,
    conversation: list[ConversationMessage],
    tokenizer: AnyTokenizer,
    request_metadata: RequestResponseMetadata,
    reasoning_parser: ReasoningParser | None = None,
    mm_token_counts: dict[str, int] | None = None,
    raw_request: Request | None = None,
) -> AsyncGenerator[str, None]:
    created_time = int(time.time())
    chunk_object_type: Final = "chat.completion.chunk"
    first_iteration_dict = {}
    assert hasattr(request, "modalities") and request.modalities is not None, (
        "Streaming request must specify output modalities"
    )
    for modality in request.modalities:
        first_iteration_dict[modality] = True

    # Send response for each token for each request.n (index)
    num_choices = 1 if request.n is None else request.n
    previous_num_tokens = [0] * num_choices
    finish_reason_sent = [False] * num_choices
    modality_finished: list[set[str]] = [set() for _ in range(num_choices)]
    modality_seen: list[set[str]] = [set() for _ in range(num_choices)]
    stop_reason_emitted: list[bool] = [False] * num_choices
    wav_header_sent: set[int] = set()
    text_finish_reason: list[str | None] = [None] * num_choices
    num_prompt_tokens = 0
    num_cached_tokens = None
    num_cache_creation_tokens = None
    if serving.use_harmony:
        harmony_parsers = [get_streamable_parser_for_assistant() for _ in range(num_choices)]
        harmony_tools_streamed = [False] * num_choices
    tools_streamed = [False] * num_choices

    named_tool = (
        request.tool_choice.function.name
        if isinstance(request.tool_choice, ChatCompletionNamedToolChoiceParam)
        else None
    )
    tool_choice_function_name = named_tool if serving._tool_parser_supports_required_and_named() else None

    tool_choice_auto = not tool_choice_function_name and serving._should_use_tool_parser(request)
    streamed_contents = [""] * num_choices

    all_previous_token_ids: list[list[int]] | None
    function_name_returned = [False] * num_choices
    required_tool_call_scanners = (
        [RequiredToolCallScanner() for _ in range(num_choices)]
        if request.tool_choice == "required" and serving._tool_parser_supports_required_and_named()
        else None
    )
    base_tool_call_cnt = get_history_tool_calls_cnt(conversation) if serving.tool_call_id_type == "kimi_k2" else 0
    history_tool_call_cnts = [base_tool_call_cnt] * num_choices
    prompt_reasoning_checked = [False] * num_choices

    # Always track previous_texts for comprehensive output logging
    previous_texts = [""] * num_choices

    # Only one of these will be used, thus previous_texts and
    # all_previous_token_ids will not be used twice in the same iteration.
    if tool_choice_auto or reasoning_parser is not None:
        all_previous_token_ids = [[] for _ in range(num_choices)]
        # For reasoning parser and tool call all enabled
        added_content_delta_arr = [False] * num_choices
        reasoning_end_arr = [False] * num_choices
    else:
        all_previous_token_ids = None
    try:
        reasoning_parsers = serving._make_choice_reasoning_parsers(reasoning_parser, num_choices, tokenizer, request)
        tool_parser_cls = serving.parser_cls.tool_parser_cls if serving.parser_cls is not None else None
        if tool_choice_auto and tool_parser_cls is not None:
            tool_parsers: list[ToolParser | None] = [
                tool_parser_cls(tokenizer, request.tools) for _ in range(num_choices)
            ]
        else:
            tool_parsers = [None] * num_choices
    except Exception as e:
        logger.exception("Error creating streaming parsers.")
        data = serving.create_streaming_error_response(e)
        yield f"data: {data}\n\n"
        yield "data: [DONE]\n\n"
        return

    stream_options = request.stream_options
    include_usage, include_continuous_usage = should_include_usage(stream_options, serving.enable_force_include_usage)

    last_metrics: dict[str, Any] | None = None
    # Hold a strong reference to the audio request state so the
    # streaming-finalize hook below survives the inner generator's
    # _log_summary_and_cleanup, which pops request_states[request_id]
    # before this outer block runs.
    req_state_audio_ref: Any = None
    try:
        async for omni_res in result_generator:
            final_output_type = omni_res.final_output_type
            res = omni_res
            if final_output_type not in first_iteration_dict:
                logger.warning(f"final output type: {final_output_type} is not needed by the request")
                continue

            # Track which modalities have actually appeared in the stream.
            # This is used to determine when all *produced* modalities have
            # finished, which may be a subset of request.modalities when the
            # engine does not produce every requested modality.
            for output in res.outputs:
                modality_seen[output.index].add(final_output_type)

            if omni_res.metrics:
                last_metrics = omni_res.metrics

            # Initialize role before conditional blocks to avoid UnboundLocalError
            # when handling audio/image responses
            role = serving.get_chat_request_role(request)

            # Compute prompt_text once at first iteration (upstream #42052)
            prompt_text = getattr(res, "prompt", None) if getattr(request, "return_prompt_text", None) else None

            # We need to do it here, because if there are exceptions in
            # the result_generator, it needs to be sent as the FIRST
            # response (by the try...catch).
            if first_iteration_dict[final_output_type] and final_output_type == "text":
                # NOTE: prompt token IDs / cached tokens are based on the first iteration
                # of the stage that producing text output for consistency for current
                # non-stream behaviors.
                if res.prompt_token_ids is not None:
                    num_prompt_tokens = len(res.prompt_token_ids)
                    if res.encoder_prompt_token_ids is not None:
                        num_prompt_tokens += len(res.encoder_prompt_token_ids)

                num_cached_tokens = res.num_cached_tokens
                num_cache_creation_tokens = res.num_cache_creation_tokens
                # Send first response for each choice with role
                # NOTE: num_choices defaults to 1 so this usually executes once per request
                for i in range(num_choices):
                    choice_data = ChatCompletionResponseStreamChoice(
                        index=i,
                        delta=DeltaMessage(
                            role=role,
                            content="",
                        ),
                        logprobs=None,
                        finish_reason=None,
                    )

                    # return prompt_token_ids at the first chunk ever
                    chunk = OmniChatCompletionStreamResponse(
                        id=request_id,
                        object=chunk_object_type,
                        created=created_time,
                        choices=[choice_data],
                        model=model_name,
                        prompt_token_ids=(res.prompt_token_ids if request.return_token_ids else None),
                        prompt_text=prompt_text,
                        modality=final_output_type,
                    )

                    # if continuous usage stats are requested, add it
                    if include_continuous_usage:
                        chunk.usage = UsageInfo(
                            prompt_tokens=num_prompt_tokens,
                            completion_tokens=0,
                            total_tokens=num_prompt_tokens,
                        )

                    data = chunk.model_dump_json(exclude_unset=True)
                    yield f"data: {data}\n\n"

                # Send response to echo the input portion of the
                # last message
                if request.echo:
                    last_msg_content: str | list[dict[str, str]] = ""
                    if conversation and "content" in conversation[-1] and conversation[-1].get("role") == role:
                        last_msg_content = conversation[-1]["content"] or ""

                    if last_msg_content:
                        for i in range(num_choices):
                            choice_data = ChatCompletionResponseStreamChoice(
                                index=i,
                                delta=DeltaMessage(content=last_msg_content),
                                logprobs=None,
                                finish_reason=None,
                            )
                            chunk = OmniChatCompletionStreamResponse(
                                id=request_id,
                                object=chunk_object_type,
                                created=created_time,
                                choices=[choice_data],
                                model=model_name,
                                modality=final_output_type,
                            )
                            if include_continuous_usage:
                                chunk.usage = UsageInfo(
                                    prompt_tokens=num_prompt_tokens,
                                    completion_tokens=0,
                                    total_tokens=num_prompt_tokens,
                                )

                            data = chunk.model_dump_json(exclude_unset=True)
                            yield f"data: {data}\n\n"
                first_iteration_dict[final_output_type] = False

            if final_output_type == "text":
                for output in res.outputs:
                    i = output.index
                    tool_parser = tool_parsers[i]

                    if finish_reason_sent[i]:
                        continue

                    if request.logprobs:
                        assert output.logprobs is not None, "Did not output logprobs"
                        logprobs = serving._create_chat_logprobs(
                            token_ids=output.token_ids,
                            top_logprobs=output.logprobs,
                            tokenizer=tokenizer,
                            num_output_top_logprobs=request.top_logprobs,
                            logprob_token_ids=request.logprob_token_ids,
                            return_as_token_id=request.return_tokens_as_token_ids,
                        )
                    else:
                        logprobs = None

                    if serving.use_harmony:
                        harmony_parser = harmony_parsers[i]
                        prev_recipient = harmony_parser.current_recipient
                        delta_text = ""
                        for token_id in output.token_ids:
                            harmony_parser.process(token_id)
                            delta_text += harmony_parser.last_content_delta or ""
                        cur_channel = harmony_parser.current_channel
                        cur_recipient = harmony_parser.current_recipient
                    else:
                        delta_text = output.text or ""

                    if not delta_text and not output.token_ids and not previous_num_tokens[i]:
                        # Chunked prefill case, don't return empty chunks
                        continue

                    delta_message: DeltaMessage | None
                    choice_reasoning_parser = reasoning_parsers[i]

                    # just update previous_texts and previous_token_ids
                    if tool_choice_auto or choice_reasoning_parser is not None:
                        assert previous_texts is not None
                        assert all_previous_token_ids is not None
                        previous_text = previous_texts[i]
                        previous_token_ids = all_previous_token_ids[i]
                        current_text = previous_text + delta_text
                        # avoid the None + list error.
                        if previous_token_ids:
                            current_token_ids = previous_token_ids + as_list(output.token_ids)
                        else:
                            current_token_ids = as_list(output.token_ids)

                    if choice_reasoning_parser is not None and not prompt_reasoning_checked[i]:
                        if res.prompt_token_ids is not None:
                            prompt_reasoning_checked[i] = True
                            if hasattr(choice_reasoning_parser, "set_prompt_token_ids"):
                                choice_reasoning_parser.set_prompt_token_ids(res.prompt_token_ids)
                            if res.prompt_token_ids and choice_reasoning_parser.is_reasoning_end(res.prompt_token_ids):
                                reasoning_end_arr[i] = True
                            elif hasattr(choice_reasoning_parser, "adjust_initial_state_from_prompt"):
                                choice_reasoning_parser.adjust_initial_state_from_prompt(res.prompt_token_ids)

                    if serving.use_harmony:
                        if cur_channel == "final":
                            delta_message = DeltaMessage(content=delta_text)
                        elif cur_channel == "analysis":
                            if request.include_reasoning:
                                delta_message = DeltaMessage(reasoning=delta_text)
                            else:
                                delta_message = None
                        elif cur_channel == "commentary" and cur_recipient and cur_recipient.startswith("functions."):
                            # Count completed tool calls to determine index
                            base_index = 0
                            for msg in harmony_parser.messages:
                                if (
                                    msg.channel == "commentary"
                                    and msg.recipient
                                    and msg.recipient.startswith("functions.")
                                ):
                                    base_index += 1

                            if prev_recipient != cur_recipient:
                                tool_name = cur_recipient.split("functions.", 1)[1]
                                delta_message = DeltaMessage(
                                    tool_calls=[
                                        DeltaToolCall(
                                            id=make_tool_call_id(),
                                            type="function",
                                            function=DeltaFunctionCall(
                                                name=tool_name,
                                                arguments="",
                                            ),
                                            index=base_index,
                                        )
                                    ]
                                )
                            elif delta_text:
                                delta_message = DeltaMessage(
                                    tool_calls=[
                                        DeltaToolCall(
                                            index=base_index,
                                            function=DeltaFunctionCall(arguments=delta_text),
                                        )
                                    ]
                                )
                            else:
                                delta_message = None

                            if delta_message is not None:
                                harmony_tools_streamed[i] = True
                        else:
                            delta_message = None
                    # handle streaming deltas for tools with named tool_choice
                    elif tool_choice_function_name:
                        if (
                            choice_reasoning_parser is not None
                            and not reasoning_end_arr[i]
                            and not choice_reasoning_parser.is_reasoning_end(previous_token_ids)
                        ):
                            delta_message = choice_reasoning_parser.extract_reasoning_streaming(
                                previous_text,
                                current_text,
                                delta_text,
                                previous_token_ids,
                                current_token_ids,
                                output.token_ids,
                            )
                            # When encountering think end id in delta_token_ids
                            # or think end id in prompt_token_ids
                            # i.e {"enable_thinking": False},
                            # set reasoning status to end.
                            # Only keep 'content', remove 'reasoning'.
                            is_engine_rp = getattr(choice_reasoning_parser, "engine_based_streaming", False) is True
                            ended_now = (
                                choice_reasoning_parser.has_engine_confirmed_reasoning_end()
                                if is_engine_rp
                                and hasattr(choice_reasoning_parser, "has_engine_confirmed_reasoning_end")
                                else choice_reasoning_parser.is_reasoning_end(as_list(output.token_ids))
                            )
                            if ended_now or (
                                res.prompt_token_ids and choice_reasoning_parser.is_reasoning_end(res.prompt_token_ids)
                            ):
                                reasoning_end_arr[i] = True
                                flush_delta = (
                                    choice_reasoning_parser.finish_streaming()
                                    if ended_now
                                    and is_engine_rp
                                    and hasattr(choice_reasoning_parser, "finish_streaming")
                                    else None
                                )
                                carried = ((delta_message.content if delta_message else None) or "") + (
                                    (flush_delta.content if flush_delta else None) or ""
                                )
                                current_text = carried
                                if delta_message:
                                    delta_message.content = None
                        else:
                            # Just to add remaining `content`
                            if choice_reasoning_parser is not None:
                                delta_text = previous_text + delta_text
                                current_text = ""

                            if function_name_returned[i]:
                                delta_tool_call = DeltaToolCall(
                                    function=DeltaFunctionCall(arguments=delta_text),
                                    index=0,
                                )
                            else:
                                delta_tool_call = DeltaToolCall(
                                    id=make_tool_call_id(),
                                    type="function",
                                    function=DeltaFunctionCall(
                                        name=tool_choice_function_name,
                                        arguments=delta_text,
                                    ),
                                    index=0,
                                )
                                function_name_returned[i] = True

                            delta_message = DeltaMessage(
                                tool_calls=[
                                    delta_tool_call,
                                ]
                            )
                            tools_streamed[i] = True

                    elif required_tool_call_scanners is not None:
                        reasoning_from_this_batch: str | None = None
                        scanner_delta_text = delta_text
                        if choice_reasoning_parser is not None and not reasoning_end_arr[i]:
                            output_token_ids = as_list(output.token_ids)
                            delta_message = choice_reasoning_parser.extract_reasoning_streaming(
                                previous_text,
                                current_text,
                                delta_text,
                                previous_token_ids,
                                current_token_ids,
                                output_token_ids,
                            )
                            is_engine_rp = getattr(choice_reasoning_parser, "engine_based_streaming", False) is True
                            ended_now = (
                                choice_reasoning_parser.has_engine_confirmed_reasoning_end()
                                if is_engine_rp
                                and hasattr(choice_reasoning_parser, "has_engine_confirmed_reasoning_end")
                                else choice_reasoning_parser.is_reasoning_end(output_token_ids)
                            )
                            if ended_now:
                                reasoning_end_arr[i] = True
                                flush_delta = (
                                    choice_reasoning_parser.finish_streaming()
                                    if is_engine_rp and hasattr(choice_reasoning_parser, "finish_streaming")
                                    else None
                                )
                                combined_reasoning = ((delta_message.reasoning if delta_message else None) or "") + (
                                    (flush_delta.reasoning if flush_delta else None) or ""
                                )
                                if combined_reasoning:
                                    reasoning_from_this_batch = combined_reasoning
                                current_text = ((delta_message.content if delta_message else None) or "") + (
                                    (flush_delta.content if flush_delta else None) or ""
                                )
                                if delta_message:
                                    delta_message.content = None
                                scanner_delta_text = current_text

                        if choice_reasoning_parser is None or reasoning_end_arr[i]:
                            tool_delta, _ = extract_required_tool_call_streaming(
                                delta_text=scanner_delta_text,
                                scanner=required_tool_call_scanners[i],
                                tool_call_idx=history_tool_call_cnts[i],
                                tool_call_id_type=serving.tool_call_id_type,
                            )
                            if tool_delta and tool_delta.tool_calls:
                                started = sum(tc.id is not None for tc in tool_delta.tool_calls)
                                if started:
                                    history_tool_call_cnts[i] += started
                                    tools_streamed[i] = True

                            if reasoning_from_this_batch is not None:
                                if tool_delta is None:
                                    delta_message = DeltaMessage(reasoning=reasoning_from_this_batch)
                                else:
                                    if not tool_delta.reasoning:
                                        tool_delta.reasoning = reasoning_from_this_batch
                                    delta_message = tool_delta
                            else:
                                delta_message = tool_delta

                    elif tool_choice_auto and choice_reasoning_parser is not None:
                        assert tool_parser is not None
                        assert added_content_delta_arr is not None
                        assert reasoning_end_arr is not None
                        output_token_ids = as_list(output.token_ids)
                        reasoning_from_this_batch = None
                        if not reasoning_end_arr[i]:
                            delta_message = choice_reasoning_parser.extract_reasoning_streaming(
                                previous_text,
                                current_text,
                                delta_text,
                                previous_token_ids,
                                current_token_ids,
                                output_token_ids,
                            )
                            is_engine_rp = getattr(choice_reasoning_parser, "engine_based_streaming", False) is True
                            ended_now = (
                                choice_reasoning_parser.has_engine_confirmed_reasoning_end()
                                if is_engine_rp
                                and hasattr(choice_reasoning_parser, "has_engine_confirmed_reasoning_end")
                                else choice_reasoning_parser.is_reasoning_end(output_token_ids)
                            )
                            if ended_now:
                                reasoning_end_arr[i] = True
                                current_token_ids = (
                                    choice_reasoning_parser.extract_content_ids(output_token_ids)
                                    if hasattr(choice_reasoning_parser, "extract_content_ids")
                                    else output_token_ids
                                )
                                flush_delta = (
                                    choice_reasoning_parser.finish_streaming()
                                    if is_engine_rp and hasattr(choice_reasoning_parser, "finish_streaming")
                                    else None
                                )
                                combined_reasoning = ((delta_message.reasoning if delta_message else None) or "") + (
                                    (flush_delta.reasoning if flush_delta else None) or ""
                                )
                                if combined_reasoning:
                                    reasoning_from_this_batch = combined_reasoning
                                current_text = ((delta_message.content if delta_message else None) or "") + (
                                    (flush_delta.content if flush_delta else None) or ""
                                )
                                if delta_message:
                                    delta_message.content = None

                        if reasoning_end_arr[i]:
                            delta_token_ids = output_token_ids
                            # First time to tool call,
                            # add the remaining text and token ids
                            # to delta from previous
                            if not added_content_delta_arr[i]:
                                added_content_delta_arr[i] = True
                                previous_text = ""
                                previous_token_ids = []
                                delta_text = current_text
                                delta_token_ids = current_token_ids

                            tool_delta = tool_parser.extract_tool_calls_streaming(
                                previous_text=previous_text,
                                current_text=current_text,
                                delta_text=delta_text,
                                previous_token_ids=previous_token_ids,
                                current_token_ids=current_token_ids,
                                delta_token_ids=delta_token_ids,
                                request=request,
                            )
                            if tool_delta and tool_delta.tool_calls:
                                tools_streamed[i] = True

                            if reasoning_from_this_batch is not None:
                                if tool_delta is None:
                                    delta_message = DeltaMessage(reasoning=reasoning_from_this_batch)
                                else:
                                    if not tool_delta.reasoning:
                                        tool_delta.reasoning = reasoning_from_this_batch
                                    delta_message = tool_delta
                            else:
                                delta_message = tool_delta
                    # when only tool calls
                    elif tool_choice_auto:
                        assert tool_parser is not None
                        delta_message = tool_parser.extract_tool_calls_streaming(
                            previous_text=previous_text,
                            current_text=current_text,
                            delta_text=delta_text,
                            previous_token_ids=previous_token_ids,
                            current_token_ids=current_token_ids,
                            delta_token_ids=output.token_ids,
                            request=request,
                        )
                        if delta_message and delta_message.tool_calls:
                            tools_streamed[i] = True

                    # when only reasoning
                    elif choice_reasoning_parser is not None:
                        delta_message = choice_reasoning_parser.extract_reasoning_streaming(
                            previous_text,
                            current_text,
                            delta_text,
                            previous_token_ids,
                            current_token_ids,
                            output.token_ids,
                        )
                        if (
                            output.finish_reason is not None
                            and getattr(choice_reasoning_parser, "engine_based_streaming", False) is True
                            and hasattr(choice_reasoning_parser, "finish_streaming")
                        ):
                            flush_delta = choice_reasoning_parser.finish_streaming()
                            if flush_delta is not None:
                                if delta_message is None:
                                    delta_message = flush_delta
                                else:
                                    if flush_delta.reasoning:
                                        delta_message.reasoning = (
                                            delta_message.reasoning or ""
                                        ) + flush_delta.reasoning
                                    if flush_delta.content:
                                        delta_message.content = (delta_message.content or "") + flush_delta.content
                    # handle streaming just a content delta
                    else:
                        delta_message = DeltaMessage(content=delta_text)

                    # update the previous values for the next iteration
                    if (tool_choice_auto or choice_reasoning_parser is not None) and not serving.use_harmony:
                        assert previous_texts is not None
                        assert all_previous_token_ids is not None
                        previous_texts[i] = current_text
                        all_previous_token_ids[i] = current_token_ids
                    else:
                        # Update for comprehensive logging even in simple case
                        assert previous_texts is not None
                        previous_texts[i] += delta_text

                    # set the previous values for the next iteration
                    previous_num_tokens[i] += len(output.token_ids)

                    if delta_message is not None and not request.include_reasoning:
                        delta_message.reasoning = None
                        delta_message.model_fields_set.discard("reasoning")
                        if delta_message.content is None and not delta_message.tool_calls:
                            delta_message = None

                    # if the message delta is None (e.g. because it was a
                    # "control token" for tool calls or the parser otherwise
                    # wasn't ready to send a token, then
                    #   get the next token without streaming a chunk
                    if delta_message is None:
                        if output.finish_reason is None and not request.return_token_ids:
                            continue
                        delta_message = DeltaMessage()

                    # Log streaming delta if output logging is enabled
                    if serving.enable_log_outputs and serving.request_logger:
                        delta_content = ""
                        if delta_message.content:
                            delta_content = delta_message.content
                        elif delta_message.tool_calls:
                            delta_content = "".join(
                                tc.function.arguments
                                for tc in delta_message.tool_calls
                                if tc.function and tc.function.arguments
                            )

                        if delta_content:
                            serving.request_logger.log_outputs(
                                request_id=request_id,
                                outputs=delta_content,
                                output_token_ids=as_list(output.token_ids),
                                finish_reason=output.finish_reason,
                                is_streaming=True,
                                delta=True,
                            )

                    if output.finish_reason is None:
                        # Send token-by-token response for each request.n
                        choice_data = ChatCompletionResponseStreamChoice(
                            index=i,
                            delta=delta_message,
                            logprobs=logprobs,
                            finish_reason=None,
                            token_ids=(as_list(output.token_ids) if request.return_token_ids else None),
                        )

                    # if the model is finished generating
                    else:
                        # check to make sure we haven't "forgotten" to stream
                        #   any tokens that were generated but previously
                        #   matched by partial json parsing
                        # only happens if we are NOT using structured outputs
                        auto_tools_called = False
                        if tool_parser:
                            auto_tools_called = len(tool_parser.prev_tool_call_arr) > 0
                            index = len(tool_parser.prev_tool_call_arr) - 1 if auto_tools_called else 0
                        else:
                            index = 0

                        if serving._should_check_for_unstreamed_tool_arg_tokens(delta_message, output) and tool_parser:
                            get_remaining = getattr(tool_parser, "get_remaining_unstreamed_args", None)
                            if callable(get_remaining):
                                remaining_call = get_remaining()
                            else:
                                args = tool_parser.prev_tool_call_arr[index].get("arguments", {})
                                expected_call = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
                                actual_call = (
                                    tool_parser.streamed_args_for_tool[index]
                                    if index < len(tool_parser.streamed_args_for_tool)
                                    else ""
                                )
                                remaining_call = (
                                    expected_call[len(actual_call) :] if expected_call.startswith(actual_call) else ""
                                )
                            if remaining_call and delta_message.tool_calls:
                                last_tc = delta_message.tool_calls[-1]
                                if isinstance(last_tc.function, DeltaFunctionCall):
                                    last_tc.function.arguments = (last_tc.function.arguments or "") + remaining_call
                                elif isinstance(last_tc.function, dict):
                                    last_tc.function["arguments"] = (
                                        last_tc.function.get("arguments") or ""
                                    ) + remaining_call

                        tool_calls_made = bool(
                            auto_tools_called
                            or tools_streamed[i]
                            or (serving.use_harmony and harmony_tools_streamed[i])
                        )
                        finish_reason_: str | None = resolve_finish_reason(
                            output.finish_reason,
                            request,
                            tool_calls_made,
                        )
                        text_finish_reason[i] = finish_reason_
                        # Only emit finish_reason on the last modality to
                        # comply with OpenAI streaming spec: exactly one
                        # chunk per choice carries a terminal finish_reason.
                        modality_finished[i].add("text")
                        if modality_seen[i] < set(request.modalities) or not all(
                            m in modality_finished[i] for m in modality_seen[i]
                        ):
                            finish_reason_ = None
                        else:
                            stop_reason_emitted[i] = True
                        choice_data = ChatCompletionResponseStreamChoice(
                            index=i,
                            delta=delta_message,
                            logprobs=logprobs,
                            finish_reason=finish_reason_,
                            stop_reason=output.stop_reason,
                            token_ids=(as_list(output.token_ids) if request.return_token_ids else None),
                        )

                        finish_reason_sent[i] = True

                    if named_tool and tool_parser:
                        delta_message.tool_calls = []
                        streamed_contents[i] += delta_message.content or ""
                        if output.finish_reason is not None and (
                            choice_reasoning_parser is None or reasoning_end_arr[i]
                        ):
                            info = serving.parser_cls.tool_parser_cls(tokenizer, request.tools).extract_tool_calls(
                                previous_texts[i], request=request
                            )
                            calls = info.tool_calls if info.tools_called else []
                            call = serving._select_named_tool_call(calls, named_tool, output.finish_reason)
                            if call:
                                delta_message.tool_calls = [
                                    DeltaToolCall(
                                        index=0,
                                        id=call.id,
                                        type="function",
                                        function=DeltaFunctionCall(
                                            name=call.function.name, arguments=call.function.arguments
                                        ),
                                    )
                                ]
                            elif not info.tools_called:
                                content = info.content or previous_texts[i]
                                if content.startswith(streamed_contents[i]):
                                    unsent = content[len(streamed_contents[i]) :]
                                    if unsent:
                                        delta_message.content = (delta_message.content or "") + unsent
                    choice_data = maybe_filter_parallel_tool_calls(choice_data, request)
                    chunk = OmniChatCompletionStreamResponse(
                        id=request_id,
                        object=chunk_object_type,
                        created=created_time,
                        choices=[choice_data],
                        model=model_name,
                        modality=final_output_type,
                        metrics=serving._filter_stage_metrics_detail(omni_res.metrics, request),
                    )

                    # handle usage stats if requested & if continuous
                    if include_continuous_usage:
                        completion_tokens = previous_num_tokens[i]
                        chunk.usage = UsageInfo(
                            prompt_tokens=num_prompt_tokens,
                            completion_tokens=completion_tokens,
                            total_tokens=num_prompt_tokens + completion_tokens,
                        )

                    data = chunk.model_dump_json(exclude_unset=True)
                    yield f"data: {data}\n\n"

            elif final_output_type == "audio":
                # Observe audio_ttfp_s on first audio packet for this request_id
                # (once-per-request guard via first_audio_ts). The same hook
                # also captures (stage, replica) for the streaming-continuity
                # emit at request finalize. serving.engine_client.request_states
                # is keyed by the internal UUID-suffixed id (set by
                # AsyncOmni.generate via _get_unique_request_id), but the
                # `request_id` we have here is the external (user-visible) id,
                # so resolve via the external_request_id field.
                req_state = next(
                    (s for s in serving.engine_client.request_states.values() if s.external_request_id == request_id),
                    None,
                )
                if req_state is not None and req_state_audio_ref is None:
                    req_state_audio_ref = req_state
                now_ts = time.time()
                chunk_bytes = audio_chunk_pcm_bytes(omni_res) if req_state is not None else 0
                if req_state is not None and req_state.first_audio_ts is None and chunk_bytes > 0:
                    req_state.first_audio_ts = now_ts
                    replica_id = getattr(omni_res, "replica_id", None)
                    if replica_id is None:
                        stage_pools = getattr(serving.engine_client.engine, "stage_pools", None)
                        # Fallback for older outputs. The orchestrator binds
                        # requests by internal id, but can release that
                        # binding before the API sees the final audio chunk,
                        # so prefer the OutputMessage replica copied onto
                        # OmniRequestOutput above.
                        replica_id = (
                            stage_pools[omni_res.stage_id].get_bound_replica_id(req_state.request_id)
                            if stage_pools is not None and 0 <= omni_res.stage_id < len(stage_pools)
                            else None
                        )
                    req_state.audio_emit_stage_id = omni_res.stage_id
                    req_state.audio_emit_replica_id = replica_id
                    observe_audio_first_packet(
                        serving.engine_client.mod_metrics,
                        stage_id=omni_res.stage_id,
                        replica_id=replica_id,
                        arrival_ts=req_state.request_arrival_ts,
                        now_ts=now_ts,
                    )

                role = serving.get_chat_request_role(request)
                choices_data, header_emitted_indices = serving._create_audio_choice(
                    omni_res,
                    role,
                    request,
                    stream=True,
                    wav_header_sent=wav_header_sent,
                )
                if isinstance(choices_data, ErrorResponse):
                    logger.error(
                        "Skipping audio chunk for request %s: %s",
                        request_id,
                        choices_data.error.message,
                    )
                    continue
                wav_header_sent.update(header_emitted_indices)
                # Only emit finish_reason on the last modality to
                # comply with OpenAI streaming spec.
                for choice in choices_data:
                    if choice.finish_reason is not None:
                        modality_finished[choice.index].add("audio")
                    if modality_seen[choice.index] < set(request.modalities) or not all(
                        m in modality_finished[choice.index] for m in modality_seen[choice.index]
                    ):
                        choice.finish_reason = None
                    else:
                        stop_reason_emitted[choice.index] = True
                        if text_finish_reason[choice.index] == "length":
                            choice.finish_reason = "length"
                        elif text_finish_reason[choice.index] == "tool_calls" and choice.finish_reason in (
                            None,
                            "stop",
                        ):
                            choice.finish_reason = "tool_calls"
                # Record per-chunk PCM byte count + arrival timestamp for
                # audio_underrun_s / audio_continuity_ok_total at finalize.
                if req_state is not None and req_state.request_arrival_ts > 0 and chunk_bytes > 0:
                    req_state.audio_chunk_arrivals_s.append(max(now_ts - req_state.request_arrival_ts, 0.0))
                    req_state.audio_chunk_bytes.append(chunk_bytes)
                    if req_state.audio_sample_rate is None:
                        req_state.audio_sample_rate = audio_chunk_sample_rate(omni_res)
                chunk = OmniChatCompletionStreamResponse(
                    id=request_id,
                    object=chunk_object_type,
                    created=created_time,
                    choices=choices_data,
                    model=model_name,
                    modality=final_output_type,
                    metrics=serving._filter_stage_metrics_detail(omni_res.metrics, request),
                )
                chunk.usage = UsageInfo(
                    prompt_tokens=num_prompt_tokens,
                    completion_tokens=0,
                    total_tokens=num_prompt_tokens,
                )
                data = chunk.model_dump_json(exclude_unset=True)
                yield f"data: {data}\n\n"

            elif final_output_type == "image":
                role = serving.get_chat_request_role(request)
                choices_data = []
                for choice in serving._create_image_choice(omni_res, role, request, stream=True):
                    delta = DeltaMessage.model_construct(role=role)
                    object.__setattr__(delta, "content", choice.message.content)
                    if hasattr(delta, "__pydantic_fields_set__"):
                        delta.__pydantic_fields_set__.add("content")
                    stream_choice = ChatCompletionResponseStreamChoice(
                        index=choice.index,
                        delta=delta,
                        logprobs=None,
                        finish_reason=choice.finish_reason,
                        stop_reason=choice.stop_reason,
                    )
                    if stream_choice.finish_reason is not None:
                        modality_finished[stream_choice.index].add("image")
                    if modality_seen[stream_choice.index] < set(request.modalities) or not all(
                        m in modality_finished[stream_choice.index] for m in modality_seen[stream_choice.index]
                    ):
                        stream_choice.finish_reason = None
                    else:
                        stop_reason_emitted[stream_choice.index] = True
                        if text_finish_reason[stream_choice.index] == "length":
                            stream_choice.finish_reason = "length"
                        elif text_finish_reason[
                            stream_choice.index
                        ] == "tool_calls" and stream_choice.finish_reason in (None, "stop"):
                            stream_choice.finish_reason = "tool_calls"
                    choices_data.append(stream_choice)
                chunk = OmniChatCompletionStreamResponse(
                    id=request_id,
                    object=chunk_object_type,
                    created=created_time,
                    choices=choices_data,
                    model=model_name,
                    modality=final_output_type,
                    metrics=serving._filter_stage_metrics_detail(omni_res.metrics, request),
                )
                # NOTE: Currently usage is only set the text stages to align with the behavior
                # of the full generator. TODO (Alex): Add support for usage on all stages for
                # both streaming and non-streaming.
                data = chunk.model_dump_json(exclude_unset=True)
                yield f"data: {data}\n\n"

            else:
                logger.warning(f"Unsupported streaming final output type: {final_output_type}")
                continue

        # Fallback: if a choice had modalities finish but no terminal finish_reason
        # was emitted (e.g. request.modalities included a modality the engine
        # never produced), emit a final stop chunk for that choice.
        for i in range(num_choices):
            if modality_finished[i] and not stop_reason_emitted[i]:
                stop_choice = ChatCompletionResponseStreamChoice(
                    index=i,
                    delta=DeltaMessage(),
                    finish_reason=(
                        text_finish_reason[i] if text_finish_reason[i] in ("length", "tool_calls") else "stop"
                    ),
                )
                stop_chunk = OmniChatCompletionStreamResponse(
                    id=request_id,
                    object=chunk_object_type,
                    created=created_time,
                    choices=[stop_choice],
                    model=model_name,
                )
                data = stop_chunk.model_dump_json(exclude_unset=True)
                yield f"data: {data}\n\n"
        # Emit audio_underrun_s + audio_continuity_ok_total once per
        # request after the audio chunk stream is exhausted. The
        # captured reference (req_state_audio_ref) outlives the inner
        # _log_summary_and_cleanup that pops request_states[request_id].
        if (
            req_state_audio_ref is not None
            and req_state_audio_ref.audio_chunk_arrivals_s
            and req_state_audio_ref.audio_emit_replica_id is not None
        ):
            observe_audio_streaming_finalize(
                serving.engine_client.mod_metrics,
                stage_id=req_state_audio_ref.audio_emit_stage_id or 0,
                replica_id=req_state_audio_ref.audio_emit_replica_id,
                chunk_arrival_times_s=req_state_audio_ref.audio_chunk_arrivals_s,
                chunk_bytes=req_state_audio_ref.audio_chunk_bytes,
                sample_rate=(req_state_audio_ref.audio_sample_rate or _metric_defs.DEFAULT_AUDIO_SAMPLE_RATE),
            )

        # once the final token is handled, if stream_options.include_usage
        # is sent, send the usage
        if include_usage:
            completion_tokens = sum(previous_num_tokens)
            final_usage = UsageInfo(
                prompt_tokens=num_prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=num_prompt_tokens + completion_tokens,
            )
            final_usage.prompt_tokens_details = _make_prompt_tokens_details(
                serving.enable_prompt_tokens_details,
                num_cached_tokens,
                num_cache_creation_tokens,
                mm_token_counts,
            )

            final_usage_chunk = OmniChatCompletionStreamResponse(
                id=request_id,
                object=chunk_object_type,
                created=created_time,
                choices=[],
                model=model_name,
                usage=final_usage,
                metrics=serving._filter_stage_metrics_detail(last_metrics, request),
            )
            final_usage_data = final_usage_chunk.model_dump_json(exclude_unset=True, exclude_none=True)
            yield f"data: {final_usage_data}\n\n"

        # report to FastAPI middleware aggregate usage across all choices
        num_completion_tokens = sum(previous_num_tokens)
        request_metadata.final_usage_info = UsageInfo(
            prompt_tokens=num_prompt_tokens,
            completion_tokens=num_completion_tokens,
            total_tokens=num_prompt_tokens + num_completion_tokens,
        )

        # Log complete streaming response if output logging is enabled
        if serving.enable_log_outputs and serving.request_logger:
            # Log the complete response for each choice
            for i in range(num_choices):
                full_text = (
                    previous_texts[i]
                    if previous_texts and i < len(previous_texts)
                    else f"<streaming_complete: {previous_num_tokens[i]} tokens>"
                )
                serving.request_logger.log_outputs(
                    request_id=request_id,
                    outputs=full_text,
                    output_token_ids=None,  # Consider also logging all token IDs
                    finish_reason="streaming_complete",
                    is_streaming=True,
                    delta=False,
                )

    except EngineDeadError as e:
        logger.error(
            "EngineDeadError during streaming for request %s: %s",
            request_id,
            e,
        )
        data = serving.create_streaming_error_response(e)
        yield f"data: {data}\n\n"
        # Actively signal shutdown instead of waiting for the watchdog
        # (5s polling interval).
        if raw_request is not None:
            terminate_if_errored(
                server=raw_request.app.state.server,
                engine=serving.engine_client,
            )
    except Exception as e:
        logger.exception("Error in chat completion stream generator.")
        data = serving.create_streaming_error_response(e)
        yield f"data: {data}\n\n"
    # Send the final done message after all response.n are finished
    yield "data: [DONE]\n\n"

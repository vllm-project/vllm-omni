# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""How a Sophon-Realtime v2 session reaches its model.

One DuplexJev weight answers the turn question, thinks and speaks; the talker says each written segment. Every
call is a request to this server's own pipeline, in process: text requests end at the thinker (stage 0), speech
requests enter at the talker (stage 1).
"""

from __future__ import annotations

import io
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
from PIL import Image
from vllm.sampling_params import RequestOutputKind, SamplingParams

from vllm_omni.model_executor.models.sophon_realtime_v2.turn_question import (
    answer_probabilities,
    turn_question,
)

INPUT_SAMPLE_RATE_HZ = 16000
SPEECH_SAMPLE_RATE_HZ = 24000
THINK_END = "</think>"
THINK_OPEN = "<think>\n"
EMPTY_THOUGHT = "<think>\n\n</think>\n\n"
AUDIO_PLACEHOLDER = "<|audio|>"
IMAGE_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"
# Past exchanges a reply hears
HISTORY_TURNS = 4
# Option letters read from the first answer token of the turn question
TURN_LOGPROBS = 20
THINKER_STAGE, TALKER_STAGE = 0, 1


@dataclass(frozen=True)
class Piece:
    """Text a request wrote; is_end marks the model ending its text (not a token limit, not an abort)."""

    text: str = ""
    is_end: bool = False


@dataclass(kw_only=True)
class Exchange:
    """One past turn: what the user said (16 kHz speech, or typed text) and what the assistant said."""

    user: np.ndarray | str
    assistant: str


@dataclass(kw_only=True)
class Conversation:
    """What a reply hears: the instructions of its speaker and its thinker, the past exchanges and the user's turn."""

    instructions: str
    thinker_instructions: str
    history: list[Exchange] = field(default_factory=list)
    user: np.ndarray | str = ""
    # A picture shown with the user's turn (PNG or JPEG bytes)
    image: bytes | None = None
    language: str = "en"
    # The client's tools, in the chat template's form; the thinker may call them
    tools: list[dict[str, object]] = field(default_factory=list)


class Brain(Protocol):
    async def turn_probabilities(
        self, samples: np.ndarray, language: str, assistant_said: str, version: int
    ) -> list[float]: ...

    def think(self, conversation: Conversation, max_tokens: int) -> AsyncIterator[Piece]: ...

    async def close_thought(self, conversation: Conversation, thought: str) -> str: ...

    def think_with_tools(
        self,
        conversation: Conversation,
        instructions: str,
        rounds: list[dict[str, str]],
        max_tokens: int,
        thinking: bool = True,
    ) -> AsyncIterator[Piece]: ...

    def write(self, conversation: Conversation, reasoning: str, said: str, max_tokens: int) -> AsyncIterator[Piece]: ...

    def say(self, text: str, voice: str, language: str) -> AsyncIterator[np.ndarray]: ...


@dataclass
class Prompt:
    """A rendered chat: its text with one placeholder per clip and picture, and the media in that order."""

    text: str
    clips: list[np.ndarray] = field(default_factory=list)
    images: list[Image.Image] = field(default_factory=list)

    def add_user(self, user: np.ndarray | str, image: bytes | None = None) -> str:
        """The user's turn as message text: the picture first, then what they said or typed."""
        text = ""
        if image:
            self.images.append(Image.open(io.BytesIO(image)).convert("RGB"))
            text += IMAGE_PLACEHOLDER
        if isinstance(user, str):
            text += user
        else:
            self.clips.append(np.asarray(user, dtype=np.float32))
            text += AUDIO_PLACEHOLDER
        return text

    def engine_prompt(self) -> dict[str, Any]:
        media: dict[str, Any] = {}
        if self.clips:
            media["audio"] = [(clip, INPUT_SAMPLE_RATE_HZ) for clip in self.clips]
        if self.images:
            media["image"] = list(self.images)
        prompt: dict[str, Any] = {"prompt": self.text}
        if media:
            prompt["multi_modal_data"] = media
        return prompt


def with_reasoning(prompt: str, reasoning: str, is_closed: bool) -> str:
    """The generation prompt with this thought in its think block.

    Closed, the reply goes on after it (the speaker); open, the thought goes on.
    """
    if prompt.endswith(EMPTY_THOUGHT):
        head = prompt[: -len(EMPTY_THOUGHT)]
    elif prompt.endswith(THINK_OPEN):
        head = prompt[: -len(THINK_OPEN)]
    else:
        head = prompt
    if is_closed:
        return head + THINK_OPEN + reasoning.strip() + "\n</think>\n\n"
    return head + THINK_OPEN + reasoning


def audio_chunks(output: Any) -> tuple[list[Any], bool]:
    """The audio of one talker output, and whether it is a growing list (only its new tail is new) rather than a
    tensor per step."""
    media = getattr(output, "multimodal_output", None)
    if not media:
        for completion in getattr(output, "outputs", None) or ():
            media = getattr(completion, "multimodal_output", None)
            if media:
                break
    if not media:
        return [], False
    audio = media.get("audio", media.get("model_outputs"))
    if audio is None:
        return [], False
    return (audio, True) if isinstance(audio, list) else ([audio], False)


def delta_params(params: Any) -> Any:
    """Stage sampling params that send only what is new (a talker output is otherwise all the audio so far)."""
    if isinstance(params, SamplingParams) and params.output_kind != RequestOutputKind.DELTA:
        params = params.clone()
        params.output_kind = RequestOutputKind.DELTA
    return params


def as_samples(chunk: Any) -> np.ndarray:
    if hasattr(chunk, "float"):
        chunk = chunk.float().detach().cpu().numpy()
    return np.asarray(chunk, dtype=np.float32).reshape(-1)


class EngineBrain:
    """The Sophon-Realtime v2 pipeline of this server, through its in-process engine client."""

    def __init__(self, engine: Any, tokenizer: Any, talker: Any) -> None:
        self.engine = engine
        self.tokenizer = tokenizer
        # Lays out a talker prompt for a text (see talker_prompt)
        self.talker = talker

    def render(
        self,
        instructions: str,
        conversation: Conversation,
        *,
        enable_thinking: bool = False,
        tools: list[dict[str, object]] | None = None,
        rounds: list[dict[str, str]] | None = None,
    ) -> Prompt:
        """The system prompt, the last HISTORY_TURNS exchanges and the user's turn, through the chat template."""
        prompt = Prompt("")
        messages: list[dict[str, Any]] = [{"role": "system", "content": instructions}] if instructions else []
        for exchange in conversation.history[-HISTORY_TURNS:]:
            messages.append({"role": "user", "content": prompt.add_user(exchange.user)})
            messages.append({"role": "assistant", "content": exchange.assistant})
        messages.append({"role": "user", "content": prompt.add_user(conversation.user, conversation.image)})
        messages.extend(rounds or ())
        options: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True, "enable_thinking": enable_thinking}
        if tools:
            options["tools"] = tools
        prompt.text = self.tokenizer.apply_chat_template(messages, **options)
        return prompt

    def text_params(self, max_tokens: int, stop: list[str] | None = None, **extra: Any) -> list[Any]:
        params = SamplingParams(
            temperature=0.0,
            max_tokens=max_tokens,
            stop=stop or None,
            # The reply reads the stop text: a thought is complete once </think> is in it.
            include_stop_str_in_output=bool(stop),
            output_kind=RequestOutputKind.DELTA,
            skip_special_tokens=True,
            **extra,
        )
        defaults = list(self.engine.default_sampling_params_list)
        return [params] + defaults[1:]

    async def turn_probabilities(
        self, samples: np.ndarray, language: str, assistant_said: str, version: int
    ) -> list[float]:
        """P(option) in option order: finished, not finished, backchannel, hesitating (and, version 3, only
        conditions, side talk)."""
        question, order = turn_question(language, assistant_said, version)
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": question}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompt = Prompt(text, clips=[np.asarray(samples, dtype=np.float32)])
        params = self.text_params(1, logprobs=TURN_LOGPROBS)
        params[0].output_kind = RequestOutputKind.FINAL_ONLY
        top: dict[str, float] = {}
        async for output in self.engine.generate(
            prompt.engine_prompt(),
            request_id=f"sophon-turn-{uuid.uuid4().hex}",
            sampling_params_list=params,
            output_modalities=["text"],
        ):
            for completion in getattr(output, "outputs", None) or ():
                for position in completion.logprobs or ():
                    top = {
                        (entry.decoded_token or self.tokenizer.decode([token])): entry.logprob
                        for token, entry in position.items()
                    }
                    break
        return answer_probabilities(top, order)

    async def stream_text(self, prompt: Prompt, max_tokens: int, stop: list[str] | None = None) -> AsyncIterator[Piece]:
        """Text pieces of one greedy thinker request; the request is aborted when the caller stops reading."""
        request_id = f"sophon-text-{uuid.uuid4().hex}"
        is_finished = False
        try:
            async for output in self.engine.generate(
                prompt.engine_prompt(),
                request_id=request_id,
                sampling_params_list=self.text_params(max_tokens, stop),
                output_modalities=["text"],
            ):
                for completion in getattr(output, "outputs", None) or ():
                    if completion.text:
                        yield Piece(text=completion.text)
                    if completion.finish_reason is not None:
                        yield Piece(is_end=completion.finish_reason == "stop")
            is_finished = True
        finally:
            if not is_finished:
                await self.engine.abort(request_id)

    def think(self, conversation: Conversation, max_tokens: int) -> AsyncIterator[Piece]:
        """The thought, as it is written; it ends at </think>."""
        prompt = self.render(conversation.thinker_instructions, conversation, enable_thinking=True)
        return self.stream_text(prompt, max_tokens, [THINK_END])

    async def close_thought(self, conversation: Conversation, thought: str) -> str:
        """The thought ran out of budget: the line that commits to an answer, inside the still-open think block."""
        prompt = self.render(conversation.thinker_instructions, conversation, enable_thinking=True)
        prompt.text = with_reasoning(prompt.text, thought, is_closed=False)
        line = ""
        async for piece in self.stream_text(prompt, 24, ["\n", THINK_END]):
            line += piece.text
        return line.split(THINK_END)[0].strip()

    def think_with_tools(
        self,
        conversation: Conversation,
        instructions: str,
        rounds: list[dict[str, str]],
        max_tokens: int,
        thinking: bool = True,
    ) -> AsyncIterator[Piece]:
        """The thought and what follows it (a tool call or a conclusion), with the tools in the system prompt and the
        calls made so far after the user's turn; without thinking, the call or the conclusion at once."""
        prompt = self.render(
            instructions, conversation, enable_thinking=thinking, tools=conversation.tools, rounds=list(rounds)
        )
        return self.stream_text(prompt, max_tokens)

    def write(self, conversation: Conversation, reasoning: str, said: str, max_tokens: int) -> AsyncIterator[Piece]:
        """The speaker: the reply goes on from what was said, with the thought so far in its think block."""
        prompt = self.render(conversation.instructions, conversation)
        prompt.text = with_reasoning(prompt.text, reasoning, is_closed=True) + said
        return self.stream_text(prompt, max_tokens)

    async def say(self, text: str, voice: str, language: str) -> AsyncIterator[np.ndarray]:
        """24 kHz speech of this text in the voice."""
        request_id = f"sophon-say-{uuid.uuid4().hex}"
        # Each output carries only the new audio, as for a streaming speech request.
        defaults = [delta_params(params) for params in self.engine.default_sampling_params_list]
        is_finished = False
        seen = 0
        try:
            async for output in self.engine.generate(
                self.talker(text, voice, language),
                request_id=request_id,
                sampling_params_list=defaults,
                output_modalities=["audio"],
                entry_stage_id=TALKER_STAGE,
            ):
                chunks, is_growing = audio_chunks(output)
                if is_growing:
                    # A growing list (on the output or on its completion): only its tail is new.
                    chunks, seen = chunks[seen:], len(chunks)
                for chunk in chunks:
                    samples = as_samples(chunk)
                    if samples.size:
                        yield samples
            is_finished = True
        finally:
            if not is_finished:
                await self.engine.abort(request_id)

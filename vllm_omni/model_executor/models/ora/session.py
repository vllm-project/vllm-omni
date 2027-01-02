# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bounded Ora episodes: one resumable vLLM request per robot, one observation appended per control step.

The conversation is ``H_k = U_0 a_0 C U_1 a_1 C ... U_k``, where ``U_k`` is a rendered user turn, ``a_k`` its five
action tokens and ``C`` the tokens that close an assistant turn. Nothing is evicted, so an episode ends at the
engine's ``max_model_len``.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Callable, Sequence
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image
from vllm.engine.protocol import StreamingInput
from vllm.inputs import TokensPrompt
from vllm.outputs import RequestOutput
from vllm.sampling_params import RequestOutputKind, SamplingParams

from .action_logits import ACTION_TURN_ARG
from .processing import ACTION_TURN_TOKENS, OraPolicyIO

if TYPE_CHECKING:
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
    from vllm.tokenizers import TokenizerLike


class OraEpisodeFullError(RuntimeError):
    """The next observation does not fit in the engine's context; reset the episode."""


class OraEpisode:
    """Tokens of one episode: what each step sends, and how long the history has become."""

    def __init__(
        self,
        io: OraPolicyIO,
        tokenizer: TokenizerLike,
        image_processor: Qwen2VLImageProcessor,
        instruction: str,
        max_model_len: int,
    ) -> None:
        """Start an empty episode.

        Args:
            io: Prompt builder and action decoder of the checkpoint.
            tokenizer: The checkpoint's tokenizer.
            image_processor: The checkpoint's image processor. It supplies the number of tokens an image expands to,
                so that a full episode is detected before anything is submitted. Its settings must match the
                engine's, including any ``mm_processor_kwargs``.
            instruction: The task, sent with the first observation only.
            max_model_len: The engine's ``max_model_len``, which bounds the episode.
        """
        self.io = io
        self._tokenizer = tokenizer
        self._image_processor = image_processor
        self._instruction = instruction
        self._max_model_len = max_model_len
        self._close_ids = tokenizer.encode("<|im_end|>\n", add_special_tokens=False)
        self._carry: list[int] = []
        self._turn_open = False
        self.num_tokens = 0
        self.num_steps = 0

    def open_turn(self, images: Sequence[Image.Image], state: np.ndarray) -> TokensPrompt:
        """Return the chunk for the next step. An observation that is refused leaves the episode unchanged.

        Only the first turn carries the instruction, as in Ora's own server.

        Args:
            images: The camera images, in the order of ``CAMERA_KEYS``.
            state: The 20-dim robot state.

        Raises:
            OraEpisodeFullError: The turn and its action tokens do not fit in ``max_model_len``.
            RuntimeError: The previous turn is still open.
            ValueError: ``OraPolicyIO.build_prompt`` refuses the images or the state.
        """
        if self._turn_open:
            raise RuntimeError("the previous Ora turn has no action tokens yet")
        prompt = self.io.build_prompt(self._tokenizer, images, state, "" if self.num_steps else self._instruction)
        ids = self._carry + self._tokenizer.encode(prompt["prompt"], add_special_tokens=False)
        num_tokens = self.num_tokens + len(ids) + sum(self._num_image_tokens(image) - 1 for image in images)
        if num_tokens + ACTION_TURN_TOKENS > self._max_model_len:
            raise OraEpisodeFullError(
                f"step {self.num_steps} needs {num_tokens + ACTION_TURN_TOKENS} tokens, max_model_len is "
                f"{self._max_model_len}"
            )
        self.num_tokens = num_tokens
        self.num_steps += 1
        self._turn_open = True
        return TokensPrompt(prompt_token_ids=ids, multi_modal_data=prompt["multi_modal_data"])

    def close_turn(self, token_ids: Sequence[int]) -> None:
        """Record the action tokens that the engine sampled for the open turn.

        A resumed vLLM request keeps every sampled token but the last, so the next chunk starts with that token.

        Raises:
            ValueError: The turn does not have exactly ``ACTION_TURN_TOKENS`` tokens.
        """
        if len(token_ids) != ACTION_TURN_TOKENS:
            raise ValueError(f"expected {ACTION_TURN_TOKENS} action tokens, got {len(token_ids)}")
        self._carry = [token_ids[-1], *self._close_ids]
        self.num_tokens += ACTION_TURN_TOKENS - 1
        self._turn_open = False

    def _num_image_tokens(self, image: Image.Image) -> int:
        """Return the number of prompt tokens that the image placeholder expands to."""
        patches = self._image_processor.get_number_of_image_patches(image.height, image.width)
        return patches // self._image_processor.merge_size**2


class OraSession:
    """Runs an episode on one resumable request.

    The engine needs ``OraActionLogitsProcessor``, prefix caching off and speculative decoding off. A session that
    waits for its next observation is never preempted: it keeps its KV cache and one of ``max_num_seqs`` slots until
    ``close()``.

    Action turns only: they end by length. A turn that ends on a stop token can leave the recurrent state one token
    ahead under async scheduling (vllm-project/vllm#75149).

    Once an observation is submitted, a step that fails or is cancelled ends the session, because the engine may
    already have advanced its state. An observation that ``OraEpisode.open_turn`` refuses changes nothing.
    """

    def __init__(
        self,
        generate: Callable[
            [AsyncGenerator[StreamingInput, None], SamplingParams, str], AsyncGenerator[RequestOutput, None]
        ],
        episode: OraEpisode,
        request_id: str,
    ) -> None:
        """Prepare the request. Nothing is submitted before the first ``step``.

        Args:
            generate: ``AsyncLLM.generate``, or a callable with the same first three parameters.
            episode: A new episode. The session owns it from here on.
            request_id: The engine's request ID, unique among its open requests.
        """
        self.episode = episode
        self._chunks: asyncio.Queue[StreamingInput] = asyncio.Queue()
        params = SamplingParams(
            temperature=0.0,
            max_tokens=ACTION_TURN_TOKENS,
            extra_args={ACTION_TURN_ARG: True},
            output_kind=RequestOutputKind.DELTA,
        )
        self._outputs = generate(self._inputs(), params, request_id)
        self._running = False
        self._abort_task: asyncio.Task[None] | None = None

    async def step(self, images: Sequence[Image.Image], state: np.ndarray) -> np.ndarray:
        """Append one observation and return its ``(5, 20)`` action chunk.

        Args:
            images: The camera images, in the order of ``CAMERA_KEYS``.
            state: The 20-dim robot state.

        Raises:
            OraEpisodeFullError: The observation does not fit; the session stays open.
            RuntimeError: Another step is running, the session is closed, or the engine ended the request.
            ValueError: The observation is invalid; the session stays open.
        """
        self._check_idle()
        if self._abort_task is not None:
            raise RuntimeError("the Ora session is closed")
        self._chunks.put_nowait(StreamingInput(prompt=self.episode.open_turn(images, state)))
        self._running = True
        turn = asyncio.create_task(self._read_turn())
        try:
            token_ids = await asyncio.shield(turn)
            self.episode.close_turn(token_ids)
            return self.episode.io.decode_actions(token_ids)
        except BaseException:
            await self._abort(turn)
            raise
        finally:
            self._running = False

    async def close(self) -> None:
        """Abort the request and free its KV cache and recurrent state. Closing twice is allowed.

        Raises:
            RuntimeError: A step is running. Cancel and await it first.
        """
        self._check_idle()
        await self._abort()

    def _check_idle(self) -> None:
        """Raise ``RuntimeError`` while a step is running."""
        if self._running:
            raise RuntimeError("an Ora session runs one step at a time")

    async def _abort(self, turn: asyncio.Task[list[int]] | None = None) -> None:
        """Abort once, in a task of its own: cancelling vLLM's abort halfway would leave the request in the engine."""

        async def abort() -> None:
            """Stop the reader, then close the output stream, which aborts the request."""
            if turn is not None:
                turn.cancel()
                await asyncio.wait([turn])
            await self._outputs.aclose()

        if self._abort_task is None:
            self._abort_task = asyncio.create_task(abort())
        await asyncio.shield(self._abort_task)

    async def _inputs(self) -> AsyncGenerator[StreamingInput, None]:
        """Yield each observation as ``step`` submits it. It never ends, so the request stays resumable."""
        while True:
            yield await self._chunks.get()

    async def _read_turn(self) -> list[int]:
        """Return the turn's tokens, up to its finish reason. The request itself stays unfinished between turns.

        Raises:
            RuntimeError: The engine ended the request, or the turn ended for a reason other than length.
        """
        token_ids: list[int] = []
        async for output in self._outputs:
            completion = output.outputs[0]
            token_ids += completion.token_ids
            if completion.finish_reason == "length":
                return token_ids
            if completion.finish_reason is not None:
                raise RuntimeError(f"the engine ended the Ora session: {completion.finish_reason}")
        raise RuntimeError("the engine ended the Ora session")


__all__ = ["OraEpisode", "OraEpisodeFullError", "OraSession"]

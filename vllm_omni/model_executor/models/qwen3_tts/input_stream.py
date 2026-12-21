# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Scheduler-owned text input for the interleaved Qwen3-TTS Talker.

The prompt of a request with text lead ``k`` holds text ids ``[0, k]``; the
step that samples codec frame ``f`` reads text row ``k + f`` (frame 0 is
sampled at the end of the prefill). Once the input is final, row ``n`` (the
text's id count) is its END, and PAD rows follow. The scheduler's hold
(:meth:`Qwen3TTSTextInput.is_ready`) and the Talker's codec EOS check
(:class:`TextEndGate`) both read this one index (:func:`text_row`).
"""

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import torch

from vllm_omni.utils.device_copy import index_to_device

from .text_lead import text_lead


def text_row(lead: int | torch.Tensor, frame: int | torch.Tensor) -> int | torch.Tensor:
    """Index of the text row read by the step that samples codec ``frame`` (ints or tensors)."""
    return lead + frame


def text_ready(lead: int, frame: int, num_ids: int, final: bool) -> bool:
    """Whether the step that samples ``frame`` has every text row it reads."""
    return final or bool(text_row(lead, frame) < num_ids)


class Qwen3TTSTextInput:
    """Scheduler-owned text and the stock interleaved Talker's readiness rule."""

    def __init__(self, token_ids, capacity, vocab_size, *, final=False, lead=0):
        self.token_ids = []
        self.capacity = capacity
        self.vocab_size = vocab_size
        self.lead = lead
        self.final = False
        self.wait_started_at = None
        self.delivered_tokens = 0
        self.delivered_final = False
        self.append(token_ids, final=final)

    def append(self, tokens: list[int], *, final: bool = False) -> None:
        if type(final) is not bool:
            raise ValueError("Text input requires boolean final")
        if not isinstance(tokens, list) or any(type(token) is not int or token < 0 for token in tokens):
            raise ValueError("Text input requires nonnegative token IDs")
        if any(token >= self.vocab_size for token in tokens):
            raise ValueError("Input token ID exceeds the model's text vocabulary")
        if self.final and (tokens or not final):
            raise ValueError("Cannot append after input EOF")
        if not tokens and not final:
            raise ValueError("An empty text update must close the input")
        if len(self.token_ids) + len(tokens) > self.capacity:
            raise ValueError("Text input exceeds its token capacity")
        # k lead rows hold at least k - 1 ids and the END; a shorter text cannot fill its prompt.
        if final and len(self.token_ids) + len(tokens) < self.lead - 1:
            raise ValueError(f"Text input with text_lead {self.lead} needs at least {self.lead - 1} tokens before EOF")
        self.token_ids.extend(tokens)
        self.final = final

    def is_ready(self, request) -> bool:
        if request.num_computed_tokens < request.num_prompt_tokens:
            # A replay after preemption samples the frame after its last output.
            frame = request.num_output_tokens if request.num_preemptions else 0
        else:
            frame = request.num_computed_tokens - request.num_prompt_tokens + 1
        return text_ready(self.lead, frame, len(self.token_ids), self.final)

    def take_update(self, *, reset: bool) -> dict[str, object] | None:
        offset = 0 if reset else self.delivered_tokens
        if not reset and offset == len(self.token_ids) and self.delivered_final == self.final:
            return None
        update = {"token_ids": self.token_ids[offset:], "final": self.final}
        self.delivered_tokens = len(self.token_ids)
        self.delivered_final = self.final
        return update


class TextEndGate:
    """The Talker's codec EOS check for input-streamed requests (MRv2).

    Training never ends audio before the text, so a streamed request may not
    sample codec EOS before it has read its text END: its input is final and
    the row it reads is at or past the END (``text_row >= num_ids``). The
    Talker records each streamed request's lead, id count and whether its
    input is final as its text reaches the prompt or the trailing queue.
    """

    def __init__(self) -> None:
        self._texts: dict[str, tuple[int, int, bool]] = {}

    def __bool__(self) -> bool:
        return bool(self._texts)

    def __contains__(self, req_id: object) -> bool:
        return req_id in self._texts

    def record(self, info: Mapping[str, Any], stream: Mapping[str, Any]) -> None:
        """Record a request's input stream (``info["input_stream"]``) as its text reaches the prompt or queue."""
        req_id = info.get("req_id")
        if req_id is not None:
            self._texts[str(req_id)] = (text_lead(info), len(stream["token_ids"]), bool(stream["final"]))

    def release(self, req_ids: Iterable[str]) -> None:
        for req_id in req_ids:
            self._texts.pop(req_id, None)

    def forbid_early_eos(
        self, logits: torch.Tensor, req_ids: Sequence[str], frames: torch.Tensor, eos_token_id: int
    ) -> torch.Tensor:
        """Forbid codec EOS to each recorded row that has not read its text END.

        ``frames`` holds each row's count of sampled frames on the device
        (MRv2's per-row output counts); the comparison stays on the device.
        """
        if len(req_ids) != logits.shape[0] or frames.shape[0] != logits.shape[0]:
            raise ValueError("MRV2 codec EOS check batch must match the sampled logits rows")
        rows: list[int] = []
        spec: list[int] = []
        for row, req_id in enumerate(req_ids):
            text = self._texts.get(req_id)
            if text is not None:
                rows.append(row)
                spec.extend((text[0], text[1], int(text[2])))
        if not rows or not 0 <= eos_token_id < logits.shape[1]:
            return logits
        device = logits.device
        rows_t = index_to_device(rows, device)
        texts = index_to_device(spec, device).reshape(-1, 3)
        frame = frames.index_select(0, rows_t).to(torch.long)
        ban = (texts[:, 2] == 0) | (text_row(texts[:, 0], frame) < texts[:, 1])
        column = logits[rows_t, eos_token_id]
        logits[rows_t, eos_token_id] = torch.where(ban, torch.full_like(column, float("-inf")), column)
        return logits

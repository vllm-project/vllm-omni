# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Two-way turn decisions and within-unit text sampling."""

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F

from vllm_omni.utils.device_copy import index_to_device

from ..graphs import UnitGraphs
from .config import DuplexOptions

_CONTROL_TOKENS = (
    "<|listen|>",
    "<|speak|>",
    "<|tts_bos|>",
    "<|tts_eos|>",
    "<|tts_pad|>",
    "<|chunk_eos|>",
    "<|chunk_tts_eos|>",
    "<|turn_eos|>",
    "<|interrupt|>",
    "<|draft|>",
    "<|spk_bos|>",
    "<unit>",
    "</unit>",
    "<user_video_slot>",
    "</user_video_slot>",
    "<user_audio_slot>",
    "</user_audio_slot>",
    "<ai_spoken_slot>",
    "</ai_spoken_slot>",
)


def must_end_spoken(generated: list[int], turn_eos: int, options: DuplexOptions) -> bool:
    """The decision and the final chunk EOS both count toward the spoken limit."""
    return generated[-1] == turn_eos or len(generated) >= options.max_new_speak_tokens_per_chunk - 1


def _sampling_logits(logits: torch.Tensor, options: DuplexOptions) -> torch.Tensor:
    if options.sampling_dtype == "float32" or not logits.is_floating_point():
        return logits.to(torch.float32, copy=True)
    return logits.clone()


@lru_cache(maxsize=16)
def _control_index(ids: tuple[int, ...], device: torch.device) -> torch.Tensor:
    """Cache only immutable tokenizer masks, never session token histories."""
    return index_to_device(ids, device)


def _penalize(logits: torch.Tensor, history: list[int], options: DuplexOptions) -> None:
    if not history or not options.repetition_window_size or options.repetition_penalty == 1:
        return
    ids = index_to_device(sorted(set(history[-options.repetition_window_size :])), logits.device)
    values = logits.index_select(0, ids)
    factor = options.repetition_penalty
    logits.index_copy_(0, ids, torch.where(values > 0, values / factor, values * factor))


def _validate_logits(logits: torch.Tensor, phase: str) -> None:
    if not torch.isfinite(logits.max()):
        raise FloatingPointError(f"Invalid {phase} logits")


def _top_p_remove(sorted_values: torch.Tensor, top_p: float) -> torch.Tensor:
    return sorted_values.softmax(-1).cumsum(-1) > top_p


def _full_distribution(logits: torch.Tensor, options: DuplexOptions) -> torch.Tensor:
    values = logits / options.temperature
    if 0 < options.top_k < values.numel():
        cutoff = values.topk(options.top_k).values[-1]
        values.masked_fill_(values < cutoff, -torch.inf)
    if options.top_p < 1:
        sorted_values, indices = values.sort(descending=True)
        remove = _top_p_remove(sorted_values, options.top_p)
        sorted_values[1:].masked_fill_(remove[:-1], -torch.inf)
        values.scatter_(0, indices, sorted_values)
    return values.softmax(-1)


def _compact_distribution(logits: torch.Tensor, options: DuplexOptions) -> tuple[torch.Tensor, torch.Tensor]:
    values = logits / options.temperature
    # Reserve space for cutoff ties and one extra value to detect overflow.
    capacity = 2 * options.top_k
    candidates, indices = values.topk(capacity + 1, sorted=True)
    cutoff = candidates[options.top_k - 1]
    overflow = (candidates[-1] == cutoff) & torch.isfinite(cutoff)
    # ATen's large CUDA sort is stable even when stable=True is omitted.
    # Restore vocabulary order before sorting so top-p breaks ties the same way.
    token_ids, token_order = indices[:-1].sort()
    candidates = candidates[:-1][token_order]
    candidates.masked_fill_(candidates < cutoff, -torch.inf)
    sorted_values, sort_order = candidates.sort(descending=True, stable=True)

    # Preserve the baseline softmax and cumulative sum shape and rounding.
    padded = F.pad(sorted_values, (0, values.numel() - capacity), value=-torch.inf)
    remove = _top_p_remove(padded, options.top_p)
    sorted_values[1:].masked_fill_(remove[: capacity - 1], -torch.inf)
    probs = values.fill_(-torch.inf).scatter_(0, token_ids[sort_order], sorted_values).softmax(-1)
    return probs, overflow | ~torch.isfinite(probs.max())


def _distribution(logits: torch.Tensor, options: DuplexOptions, graphs: UnitGraphs | None = None) -> torch.Tensor:
    key = (options.temperature, options.top_k, options.top_p)
    # Small CUDA sorts and CPU sorts can use a different tie order.
    if (
        graphs is not None
        and logits.is_cuda
        and logits.numel() > 4096
        and options.top_p < 1
        and 0 < 4 * options.top_k < logits.numel()
    ):
        probs, retry = graphs.run(key, lambda x: _compact_distribution(x, options), logits)
        # Read the retry flag at the existing probability validation boundary.
        if not retry:
            return probs
        probs = _full_distribution(logits, options)
    elif graphs is None:
        probs = _full_distribution(logits, options)
    else:
        (probs,) = graphs.run(key, lambda x: (_full_distribution(x, options),), logits)
    _validate_logits(probs, "sampling")
    return probs


def _draw(
    logits: torch.Tensor,
    options: DuplexOptions,
    generator: torch.Generator | None,
    graphs: UnitGraphs | None = None,
) -> int:
    if not options.temperature or (options.sampling_dtype == "float32" and options.top_k == 1):
        _validate_logits(logits, "sampling")
        return int(logits.argmax())
    probs = _distribution(logits, options, graphs)
    return int(torch.multinomial(probs, 1, generator=generator))


@dataclass(frozen=True)
class UnitSampler:
    listen: int
    speak: int
    chunk_eos: int
    turn_eos: int
    forbidden: tuple[int, ...]
    controls: frozenset[int]
    private_tokens: tuple[int, ...] = ()

    @classmethod
    def from_tokenizer(cls, tokenizer) -> "UnitSampler":
        def token(name: str) -> int:
            value = tokenizer.convert_tokens_to_ids(f"<|{name}|>")
            if value is None or value == tokenizer.unk_token_id:
                raise ValueError(f"Missing duplex token {name}")
            return value

        controls = frozenset(
            token_id
            for name in _CONTROL_TOKENS
            if (token_id := tokenizer.convert_tokens_to_ids(name)) not in (None, tokenizer.unk_token_id)
        )
        return cls(
            token("listen"),
            token("speak"),
            token("chunk_eos"),
            token("turn_eos"),
            (token("tts_pad"), *(getattr(tokenizer, "bad_token_ids", None) or ())),
            controls,
            tuple(
                value
                for marker in ("<tool_call>", "</tool_call>", "<|non_spoken_hold|>")
                if (value := tokenizer.convert_tokens_to_ids(marker)) not in (None, tokenizer.unk_token_id)
            ),
        )

    def decision(
        self,
        logits: torch.Tensor,
        options: DuplexOptions,
        history: list[int],
        generator: torch.Generator | None,
    ) -> int:
        actions = (self.listen, self.speak)
        pair = torch.stack((logits[self.listen], logits[self.speak])).float()
        if options.ls_decision_mode == "binary":
            probability = pair.softmax(-1)[1].item()
            threshold = options.ls_speak_threshold
            if options.sampling_dtype == "float32":
                threshold = float(np.float32(threshold))
            if not math.isfinite(probability):
                raise FloatingPointError("Invalid listen/speak logits")
            return self.speak if probability > threshold else self.listen
        _validate_logits(pair, "listen/speak")
        _penalize(pair, history, options)
        action = int(pair.argmax()) if options.top_k == 1 else _draw(pair, options, generator)
        history.append(action)
        del history[: max(0, len(history) - options.repetition_window_size)]
        return actions[action]

    def text_logits(self, logits: torch.Tensor, options: DuplexOptions) -> torch.Tensor:
        values = _sampling_logits(logits, options)
        if options.length_penalty != 1:
            eos = values[self.turn_eos]
            values[self.turn_eos] = torch.where(eos > 0, eos / options.length_penalty, eos * options.length_penalty)
        return values

    def text(
        self,
        logits: torch.Tensor,
        options: DuplexOptions,
        history: list[int],
        slot_ids: tuple[int, ...],
        generator: torch.Generator | None,
        graphs: UnitGraphs | None = None,
    ) -> int:
        values = self.text_logits(logits, options)
        blocked = (self.listen, self.speak, *slot_ids, *self.private_tokens)
        values.index_fill_(0, _control_index(blocked, values.device), -torch.inf)
        _validate_logits(values, "chunk boundary")
        pre = (
            values.argmax()
            if not options.temperature
            else torch.multinomial(values.softmax(-1), 1, generator=generator)
        )
        if int(pre) == self.chunk_eos:
            return self.chunk_eos
        values.index_fill_(0, _control_index((self.chunk_eos, *self.forbidden), values.device), -torch.inf)
        _penalize(values, history, options)
        return _draw(values, options, generator, graphs)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Two-way turn decisions and within-unit text sampling."""

from dataclasses import dataclass

import torch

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


def _penalize(logits: torch.Tensor, history: list[int], options: DuplexOptions) -> None:
    if not history or not options.repetition_window_size or options.repetition_penalty == 1:
        return
    ids = sorted(set(history[-options.repetition_window_size :]))
    values = logits[ids]
    factor = options.repetition_penalty
    logits[ids] = torch.where(values > 0, values / factor, values * factor)


def _draw(logits: torch.Tensor, options: DuplexOptions, generator: torch.Generator | None) -> int:
    if not options.temperature or (options.sampling_dtype == "float32" and options.top_k == 1):
        return int(logits.argmax())
    values = logits / options.temperature
    if 0 < options.top_k < values.numel():
        cutoff = values.topk(options.top_k).values[-1]
        values.masked_fill_(values < cutoff, -torch.inf)
    if options.top_p < 1:
        sorted_values, indices = values.sort(descending=True)
        remove = sorted_values.softmax(-1).cumsum(-1) > options.top_p
        values[indices[1:][remove[:-1]]] = -torch.inf
    return int(torch.multinomial(values.softmax(-1), 1, generator=generator))


@dataclass(frozen=True)
class UnitSampler:
    listen: int
    speak: int
    chunk_eos: int
    turn_eos: int
    forbidden: tuple[int, ...]
    controls: frozenset[int]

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
        )

    def decision(
        self,
        logits: torch.Tensor,
        options: DuplexOptions,
        history: list[int],
        generator: torch.Generator | None,
    ) -> int:
        actions = (self.listen, self.speak)
        pair = logits[[*actions]].float()
        if not torch.isfinite(pair.max()):
            raise FloatingPointError("Invalid listen/speak logits")
        if options.ls_decision_mode == "binary":
            p_speak = pair.softmax(-1)[1]
            if options.sampling_dtype == "model":
                p_speak = p_speak.item()
            return self.speak if p_speak > options.ls_speak_threshold else self.listen
        _penalize(pair, history, options)
        action = int(pair.argmax()) if options.top_k == 1 else _draw(pair, options, generator)
        history.append(action)
        del history[: max(0, len(history) - options.repetition_window_size)]
        return actions[action]

    def text(
        self,
        logits: torch.Tensor,
        options: DuplexOptions,
        history: list[int],
        slot_ids: tuple[int, ...],
        generator: torch.Generator | None,
    ) -> int:
        values = logits.to(torch.float32, copy=True) if options.sampling_dtype == "float32" else logits.clone()
        if options.length_penalty != 1:
            eos = values[self.turn_eos]
            values[self.turn_eos] = torch.where(eos > 0, eos / options.length_penalty, eos * options.length_penalty)
        values[[self.listen, self.speak, *slot_ids]] = -torch.inf
        pre = (
            values.argmax()
            if not options.temperature
            else torch.multinomial(values.softmax(-1), 1, generator=generator)
        )
        if int(pre) == self.chunk_eos:
            return self.chunk_eos
        values[[self.chunk_eos, *self.forbidden]] = -torch.inf
        _penalize(values, history, options)
        return _draw(values, options, generator)

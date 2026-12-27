# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The two generation slots of a tool-enabled MiniCPM-o 5.5 unit."""

from dataclasses import dataclass

import torch

from .config import DuplexOptions
from .sampling import UnitSampler, _draw, _penalize, _sampling_logits, must_end_spoken


@dataclass(frozen=True)
class SlotDecoder:
    spoken_end: int
    non_spoken_start: int
    non_spoken_end: int
    budget_reached: int
    terminators: frozenset[int]
    abort: int

    @classmethod
    def from_tokenizer(cls, tokenizer):
        def token(name: str) -> int:
            value = tokenizer.convert_tokens_to_ids(name)
            if value is None or value == getattr(tokenizer, "unk_token_id", None):
                raise ValueError(f"Missing duplex token {name}")
            return int(value)

        return cls(
            token("</ai_spoken_slot>"),
            token("<ai_non_spoken_slot>"),
            token("</ai_non_spoken_slot>"),
            token("<|non_spoken_budget_reached|>"),
            frozenset(token(t) for t in ("<|no_action|>", "<|non_spoken_eos|>")),
            token("<|non_spoken_abort|>"),
        )

    def sample(
        self,
        logits: torch.Tensor,
        generated: list[int],
        sampler: UnitSampler,
        options: DuplexOptions,
        generator: torch.Generator | None,
        history: list[int] | None = None,
    ) -> int:
        last = generated[-1]
        spoken = self.non_spoken_start not in generated
        if spoken:
            if last == self.spoken_end:
                return self.non_spoken_start
            if last in (sampler.listen, sampler.chunk_eos):
                return self.spoken_end
            if must_end_spoken(generated, sampler.turn_eos, options):
                return sampler.chunk_eos
        else:
            if last in self.terminators or last in (self.abort, self.budget_reached):
                return self.non_spoken_end
            budget = options.listening_budget if generated[0] == sampler.listen else options.speaking_budget
            if len(generated) - generated.index(self.non_spoken_start) - 1 >= budget:
                return self.budget_reached

        # FC uses one draw per free token. Only the decoder emits slot boundaries.
        blocked = {self.spoken_end, self.non_spoken_start, self.non_spoken_end, self.budget_reached}
        blocked.update(getattr(sampler, "controls", ()))
        if spoken:
            blocked.difference_update((sampler.turn_eos, sampler.chunk_eos))
            blocked.update((sampler.listen, sampler.speak, self.abort, *self.terminators, *sampler.private_tokens))
            values = sampler.text_logits(logits, options)
            if history:
                _penalize(values, history, options)
        else:
            # Tool arguments must not inherit spoken repetition or length penalties.
            values = _sampling_logits(logits, options)
        blocked.update(getattr(sampler, "forbidden", ()))
        values[list(blocked)] = -torch.inf
        return _draw(values, options, generator)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The two generation slots of a tool-enabled MiniCPM-o 5.5 unit."""

from dataclasses import dataclass

import torch

from .config import DuplexOptions
from .sampling import UnitSampler, _draw


@dataclass(frozen=True)
class SlotDecoder:
    spoken_end: int
    non_spoken_start: int
    non_spoken_end: int
    budget_reached: int
    terminators: frozenset[int]

    @classmethod
    def from_tokenizer(cls, tokenizer):
        token = tokenizer.convert_tokens_to_ids
        return cls(
            token("</ai_spoken_slot>"),
            token("<ai_non_spoken_slot>"),
            token("</ai_non_spoken_slot>"),
            token("<|non_spoken_budget_reached|>"),
            frozenset(token(t) for t in ("<|no_action|>", "<|non_spoken_eos|>", "<|non_spoken_abort|>")),
        )

    def sample(
        self,
        logits: torch.Tensor,
        generated: list[int],
        sampler: UnitSampler,
        options: DuplexOptions,
        generator: torch.Generator | None,
    ) -> int:
        # The first listen/speak decision is shared with ordinary duplex.
        # Keep the slot cursor in the *accepted* segment, including forced
        # boundaries. A retried step must not advance a second mutable cursor.
        last = generated[-1]
        if self.non_spoken_start not in generated:
            if last == self.spoken_end:
                return self.non_spoken_start
            if last in (sampler.listen, sampler.chunk_eos):
                return self.spoken_end
            if last == sampler.turn_eos or len(generated) >= options.max_new_speak_tokens_per_chunk:
                return sampler.chunk_eos
        else:
            if last in self.terminators or last == self.budget_reached:
                return self.non_spoken_end
            budget = options.listening_budget if generated[0] == sampler.listen else options.speaking_budget
            if len(generated) - generated.index(self.non_spoken_start) - 1 >= budget:
                return self.budget_reached
        return _draw(logits.float(), options, generator)

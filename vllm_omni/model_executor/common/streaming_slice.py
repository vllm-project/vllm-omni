# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Zero-copy incremental prompt slicing for resumable streaming models.

Resumable requests carry a full logical prompt coordinate space
``[0, prompt_len)`` (matching upstream vLLM's ``num_computed_tokens`` contract),
while stateful streaming models typically build embeddings only for the newest
appended suffix ``[pad_len, prompt_len)``.

``VirtualPaddedPrompt`` maps logical slices directly onto that suffix without
materializing a ``(pad_len, hidden_size)`` GPU padding tensor on steady-state
incremental prefills. When a slice actually overlaps leading padding, it
expands a single 1-row pad embedding on demand.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import torch

from vllm_omni.utils.device_copy import index_to_device

PadEmbedFn = Callable[[], torch.Tensor]
EmbedTokensFn = Callable[[torch.Tensor], torch.Tensor]


def _parse_optional_int(value: object) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def resolve_preprocess_phase(
    kwargs: Mapping[str, Any],
) -> tuple[int | None, int, bool]:
    """Resolve ``(prompt_len, token_offset, is_decode)`` from runner phase metadata.

    Reads the stable MRv2 phase contract (``_omni_prompt_len``,
    ``_omni_num_computed_tokens``) with fallback to legacy ``duplex_*`` keys for
    direct unit-test / out-of-tree callers.
    """
    raw_prompt_len = kwargs.get("_omni_prompt_len")
    if raw_prompt_len is None:
        raw_prompt_len = kwargs.get("duplex_prompt_len")
    prompt_len = _parse_optional_int(raw_prompt_len)

    raw_offset = kwargs.get("_omni_num_computed_tokens")
    if raw_offset is None:
        raw_offset = kwargs.get("duplex_token_offset", 0)
    parsed_offset = _parse_optional_int(raw_offset)
    token_offset = max(0, parsed_offset) if parsed_offset is not None else 0

    is_decode = prompt_len is not None and token_offset >= prompt_len
    return prompt_len, token_offset, is_decode


@dataclass(frozen=True, slots=True)
class VirtualPaddedPrompt:
    """Logical prompt ``[0, prompt_len)`` backed by a right-aligned suffix tensor."""

    suffix_embeds: torch.Tensor
    suffix_token_ids: list[int]
    prompt_len: int
    pad_token_id: int

    @property
    def pad_len(self) -> int:
        return max(0, self.prompt_len - int(self.suffix_embeds.shape[0]))

    def slice_range(
        self,
        start: int,
        end: int,
        *,
        pad_embed_fn: PadEmbedFn,
    ) -> tuple[torch.Tensor, list[int]]:
        """Return ``(embeds, token_ids)`` for logical positions ``[start, end)``."""
        clamped_start = max(0, start)
        clamped_end = max(clamped_start, min(self.prompt_len, end))
        rows = clamped_end - clamped_start
        if rows == 0:
            return self.suffix_embeds[:0], []

        pad_len = self.pad_len
        if clamped_start >= pad_len:
            local_start = clamped_start - pad_len
            local_end = clamped_end - pad_len
            return self.suffix_embeds[local_start:local_end], list(self.suffix_token_ids[local_start:local_end])

        leading_pad = min(rows, pad_len - clamped_start)
        suffix_take = rows - leading_pad
        pad_vec = pad_embed_fn()
        if pad_vec.ndim == 1:
            pad_vec = pad_vec.unsqueeze(0)
        pad_block = pad_vec.expand(leading_pad, -1)
        if suffix_take == 0:
            return pad_block.contiguous(), [self.pad_token_id] * leading_pad
        embeds = torch.cat((pad_block, self.suffix_embeds[:suffix_take]), dim=0)
        token_ids = [self.pad_token_id] * leading_pad + list(self.suffix_token_ids[:suffix_take])
        return embeds, token_ids

    def materialize_token_ids(self) -> list[int]:
        """Return the full ``[pad_token_id] * pad_len + suffix_token_ids`` list."""
        pad_len = self.pad_len
        if pad_len > 0:
            return [self.pad_token_id] * pad_len + list(self.suffix_token_ids)
        return list(self.suffix_token_ids)


def slice_streaming_step_inputs(
    prompt: VirtualPaddedPrompt,
    *,
    input_ids: torch.Tensor,
    token_offset: int,
    pad_embed_fn: PadEmbedFn,
    embed_tokens: EmbedTokensFn,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Slice scheduled step ``[token_offset, token_offset + span)`` from a virtual prompt.

    Returns ``None`` when the scheduled span has no prompt rows remaining
    (``prompt_rows == 0``). When ``prompt_rows < span_len`` (a resumed request
    scheduling both prompt tail and already-generated tokens in one step), the
    trailing sampled token IDs from ``input_ids`` are preserved and embedded
    via ``embed_tokens``.
    """
    span_len = int(input_ids.shape[0])
    prompt_rows = min(span_len, max(0, prompt.prompt_len - token_offset))
    if prompt_rows == 0:
        return None

    req_embeds, slice_ids = prompt.slice_range(
        token_offset,
        token_offset + prompt_rows,
        pad_embed_fn=pad_embed_fn,
    )
    req_input_ids = index_to_device(slice_ids, input_ids.device, input_ids.dtype)
    if prompt_rows < span_len:
        # A resumed request can schedule both the end of its prompt and
        # already-generated tokens in a single prefill. Preserve the actual
        # sampled IDs from the runner for that suffix.
        suffix_ids = input_ids[prompt_rows:]
        req_input_ids = torch.cat((req_input_ids, suffix_ids))
        req_embeds = torch.cat((req_embeds, embed_tokens(suffix_ids).to(dtype=req_embeds.dtype)))
    return req_input_ids, req_embeds


__all__ = [
    "VirtualPaddedPrompt",
    "resolve_preprocess_phase",
    "slice_streaming_step_inputs",
]

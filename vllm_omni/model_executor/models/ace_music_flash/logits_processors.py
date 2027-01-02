# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""vLLM Model Runner V2 logits processors for ACE Music V1 Flash.

Import-light at module level because the vLLM frontend imports configured
logits processors during engine validation.

1. ``TextVocabLimitLogitsProcessor`` (``extra_args["ace_vocab_limit"]``):
   Masks token IDs ``>= limit`` to ``-inf`` during the ABC score stage so music
   tokens cannot be sampled while writing notation.
2. ``StageWindowPenaltyLogitsProcessor`` (``extra_args["ace_window"]``,
   ``ace_penalty``, ``ace_stage_history``):
   Applies ACE Music's frequency-powered sliding-window repetition penalty over
   the last ``window <= 100`` tokens of the current stage, fully aware of
   speculative draft rows (DSpark) and resumed stage prefixes.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from vllm.v1.worker.gpu.sample.logits_processor.interface import LogitsProcessor

from .constants import (
    EOS_TOKEN_ID,
    MAX_WINDOW_PENALTY_WIDTH,
    PENALTY_EXTRA_ARG,
    STAGE_HISTORY_EXTRA_ARG,
    VOCAB_LIMIT_EXTRA_ARG,
    WINDOW_EXTRA_ARG,
)


def _requested_vocab_limit(sampling_params: Any) -> int:
    value = (sampling_params.extra_args or {}).get(VOCAB_LIMIT_EXTRA_ARG, 0)
    return int(value or 0)


def _requested_min_token(sampling_params: Any) -> int:
    extra = sampling_params.extra_args or {}
    return int(EOS_TOKEN_ID) if extra.get("ace_stage") == "music" else 0


class TextVocabLimitLogitsProcessor(LogitsProcessor):
    """Enforce stage token bounds: ``>= ace_vocab_limit`` (ABC) and ``< EOS_TOKEN_ID`` (music)."""

    def __init__(self, vllm_config: Any, req_states: Any) -> None:
        import torch

        self.device = req_states.device
        self.max_num_reqs = req_states.max_num_reqs
        self._use_pinned = self.device.type == "cuda"
        self.host = np.zeros(self.max_num_reqs, dtype=np.int64)
        self.min_host = np.zeros(self.max_num_reqs, dtype=np.int64)
        self._pinned = [
            torch.zeros(self.max_num_reqs, dtype=torch.int64, pin_memory=self._use_pinned) for _ in range(2)
        ]
        self._pinned_min = [
            torch.zeros(self.max_num_reqs, dtype=torch.int64, pin_memory=self._use_pinned) for _ in range(2)
        ]
        self._pinned_slot = 0
        self.limits = torch.zeros(self.max_num_reqs, dtype=torch.int64, device=self.device)
        self.min_tokens = torch.zeros(self.max_num_reqs, dtype=torch.int64, device=self.device)
        self._columns: torch.Tensor | None = None
        self.dirty = False

    @classmethod
    def validate_params(cls, sampling_params: Any) -> None:
        if _requested_vocab_limit(sampling_params) < 0:
            raise ValueError(f"{VOCAB_LIMIT_EXTRA_ARG} must be non-negative")

    def add_request(self, req_idx: int, sampling_params: Any) -> bool:
        limit = _requested_vocab_limit(sampling_params)
        min_token = _requested_min_token(sampling_params)
        self.host[req_idx] = limit
        self.min_host[req_idx] = min_token
        self.dirty = True
        return limit > 0 or min_token > 0

    def apply_staged_writes(self) -> None:
        if not self.dirty:
            return
        self._pinned_slot ^= 1
        buf = self._pinned[self._pinned_slot]
        buf.numpy()[:] = self.host
        self.limits.copy_(buf, non_blocking=self._use_pinned)
        min_buf = self._pinned_min[self._pinned_slot]
        min_buf.numpy()[:] = self.min_host
        self.min_tokens.copy_(min_buf, non_blocking=self._use_pinned)
        self.dirty = False

    def apply(self, logits: Any, ctx: Any) -> Any:
        import torch

        active_limits = self.host[ctx.idx_mapping_np]
        active_mins = self.min_host[ctx.idx_mapping_np]
        has_limits = bool(active_limits.any())
        has_mins = bool(active_mins.any())
        if not has_limits and not has_mins:
            return logits

        vocab_size = logits.shape[-1]
        if has_limits:
            first_limit = int(active_limits[0])
            if first_limit > 0 and bool((active_limits == first_limit).all()):
                if first_limit < vocab_size:
                    logits[:, first_limit:].fill_(float("-inf"))
            else:
                pos_limits = active_limits[active_limits > 0]
                if bool((pos_limits == pos_limits[0]).all()):
                    lim = int(pos_limits[0])
                    if lim < vocab_size:
                        row_mask = self.limits[ctx.expanded_idx_mapping] > 0
                        logits[:, lim:].masked_fill_(row_mask[:, None], float("-inf"))
                else:
                    if self._columns is None or self._columns.shape[0] < vocab_size:
                        self._columns = torch.arange(vocab_size, device=logits.device, dtype=torch.int64)
                    limits = self.limits[ctx.expanded_idx_mapping]
                    mask = (limits[:, None] > 0) & (self._columns[:vocab_size][None, :] >= limits[:, None])
                    logits.masked_fill_(mask, float("-inf"))

        if has_mins:
            first_min = int(active_mins[0])
            if first_min > 0 and bool((active_mins == first_min).all()):
                bound = min(first_min, vocab_size)
                if bound > 0:
                    logits[:, :bound].fill_(float("-inf"))
            else:
                pos_mins = active_mins[active_mins > 0]
                bound = min(int(pos_mins[0]), vocab_size)
                if bool((pos_mins == pos_mins[0]).all()):
                    if bound > 0:
                        row_mask = self.min_tokens[ctx.expanded_idx_mapping] > 0
                        logits[:, :bound].masked_fill_(row_mask[:, None], float("-inf"))
                else:
                    if self._columns is None or self._columns.shape[0] < vocab_size:
                        self._columns = torch.arange(vocab_size, device=logits.device, dtype=torch.int64)
                    mins = self.min_tokens[ctx.expanded_idx_mapping]
                    mask = (mins[:, None] > 0) & (self._columns[:vocab_size][None, :] < mins[:, None])
                    logits.masked_fill_(mask, float("-inf"))
        return logits


def apply_window_penalty(
    logits: Any,
    token_ids: Any,
    valid: Any,
    penalties: Any,
) -> Any:
    """Apply frequency-powered repetition penalty matching ACE Music reference math.

    For each position in ``token_ids`` (width <= 100), count valid occurrences
    of that token ID in the window and scale negative logits by
    ``penalty ** count`` and non-negative logits by ``1 / (penalty ** count)``.
    Equal token IDs receive identical counts so repeated scatter indices write
    identical values.
    """
    import torch

    same_token = token_ids[:, :, None] == token_ids[:, None, :]
    count = (same_token & valid[:, None, :]).sum(dim=-1)
    values = torch.gather(logits, 1, token_ids).float()
    factor = torch.pow(penalties[:, None], count)
    adjusted = torch.where(values < 0, values * factor, values / factor)
    logits.scatter_(1, token_ids, adjusted.to(logits.dtype))
    return logits


class StageWindowPenaltyLogitsProcessor(LogitsProcessor):
    """Per-stage sliding-window repetition penalty compatible with DSpark speculation."""

    def __init__(self, vllm_config: Any, req_states: Any) -> None:
        import torch
        from vllm.triton_utils import HAS_TRITON

        from vllm_omni.platforms import current_omni_platform

        self.requests = req_states
        self.device = req_states.device
        self._use_cuda_kernel = self.device.type == "cuda" and HAS_TRITON and current_omni_platform.is_cuda()
        self._use_pinned = self.device.type == "cuda"
        self.width = MAX_WINDOW_PENALTY_WIDTH
        self.offsets = torch.arange(self.width, device=self.device, dtype=torch.int64)
        self.host = np.zeros((req_states.max_num_reqs, 3), dtype=np.int64)
        self.penalties = np.ones(req_states.max_num_reqs, dtype=np.float32)
        self._pinned_settings = [
            torch.zeros(self.host.shape, dtype=torch.int64, pin_memory=self._use_pinned) for _ in range(2)
        ]
        self._pinned_factors = [
            torch.ones(req_states.max_num_reqs, dtype=torch.float32, pin_memory=self._use_pinned) for _ in range(2)
        ]
        self._pinned_slot = 0
        self.pending: set[int] = set()
        self.settings = torch.zeros(self.host.shape, device=self.device, dtype=torch.int64)
        self.factors = torch.ones(req_states.max_num_reqs, device=self.device, dtype=torch.float32)
        self._batch_rows: torch.Tensor | None = None

    @classmethod
    def validate_params(cls, sampling_params: Any) -> None:
        extra = sampling_params.extra_args or {}
        window = int(extra.get(WINDOW_EXTRA_ARG, 0) or 0)
        if not 0 <= window <= MAX_WINDOW_PENALTY_WIDTH:
            raise ValueError(f"{WINDOW_EXTRA_ARG} must be in [0, {MAX_WINDOW_PENALTY_WIDTH}], got {window}")
        penalty = float(extra.get(PENALTY_EXTRA_ARG, 1.0))
        if penalty <= 0.0:
            raise ValueError(f"{PENALTY_EXTRA_ARG} must be positive, got {penalty}")

    def add_request(self, req_idx: int, sampling_params: Any) -> bool:
        extra = sampling_params.extra_args or {}
        window = int(extra.get(WINDOW_EXTRA_ARG, 0) or 0)
        history = int(extra.get(STAGE_HISTORY_EXTRA_ARG, 0) or 0)
        self.host[req_idx] = (window, history, 0)
        self.penalties[req_idx] = float(extra.get(PENALTY_EXTRA_ARG, 1.0))
        self.pending.add(req_idx)
        return window > 0

    def apply_staged_writes(self) -> None:
        if not self.pending:
            return
        indices = list(self.pending)
        # Resumed stages include already-emitted tokens at the end of prompt_len.
        self.host[indices, 2] = self.requests.prompt_len.np[indices] - self.host[indices, 1]
        self._pinned_slot ^= 1
        s_buf = self._pinned_settings[self._pinned_slot]
        f_buf = self._pinned_factors[self._pinned_slot]
        s_buf.numpy()[:] = self.host
        f_buf.numpy()[:] = self.penalties
        self.settings.copy_(s_buf, non_blocking=self._use_pinned)
        self.factors.copy_(f_buf, non_blocking=self._use_pinned)
        self.pending.clear()

    def apply(self, logits: Any, ctx: Any) -> Any:
        import torch

        active_windows = self.host[ctx.idx_mapping_np, 0]
        eff_width = int(active_windows.max()) if active_windows.size else 0
        if eff_width <= 0:
            return logits
        store = self.requests.all_token_ids.gpu
        if self._use_cuda_kernel and logits.is_contiguous():
            from .window_penalty import apply_cuda_window_penalty

            return apply_cuda_window_penalty(
                logits,
                ctx.expanded_idx_mapping,
                ctx.pos,
                ctx.expanded_local_pos,
                self.settings,
                self.factors,
                store,
                ctx.input_ids,
                eff_width,
            )
        slots = ctx.expanded_idx_mapping.long()
        position = ctx.pos.long()
        windows = self.settings[slots, 0]
        starts = self.settings[slots, 2]

        # Window spans [position + 1 - eff_width, position] (4x smaller pairwise matrix for music window=50).
        offsets = self.offsets[:eff_width]
        positions = position[:, None] + 1 - eff_width + offsets
        valid = positions >= torch.maximum(starts, position + 1 - windows)[:, None]

        previous = store[slots[:, None], positions.clamp(0, store.shape[1] - 1)]

        # Speculative draft tokens reside in ctx.input_ids until verified.
        local = ctx.expanded_local_pos.long()
        draft_start = position - local
        num_rows = slots.shape[0]
        if self._batch_rows is None or self._batch_rows.shape[0] < num_rows:
            self._batch_rows = torch.arange(num_rows, device=slots.device, dtype=torch.int64)
        batch_row = self._batch_rows[:num_rows]
        input_row = batch_row[:, None] + positions - position[:, None]
        current = ctx.input_ids[input_row.clamp(0, num_rows - 1)]

        tokens = torch.where(positions >= draft_start[:, None], current, previous).long()
        valid = valid & (tokens >= 0) & (tokens < logits.shape[-1])
        # Avoid indexing sentinel/padding IDs; invalid positions are masked out in count.
        tokens = torch.where(valid, tokens, 0)
        return apply_window_penalty(logits, tokens, valid, self.factors[slots])


# Short aliases matching upstream naming.
TextVocabLimit = TextVocabLimitLogitsProcessor
StageWindowPenalty = StageWindowPenaltyLogitsProcessor

__all__ = [
    "StageWindowPenalty",
    "StageWindowPenaltyLogitsProcessor",
    "TextVocabLimit",
    "TextVocabLimitLogitsProcessor",
    "apply_window_penalty",
]

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# ruff: noqa: N803
"""General GPU-resident batched DRY (Don't Repeat Yourself) repetition penalty in Triton.

Eliminates CPU-side token history scans, ``sampled_token_ids.tolist()`` GPU->CPU syncs,
and per-session pageable H2D tensor allocations during logit adjustment.

Mathematically identical to ``vllm_omni.model_executor.models.haru.sampling.DryState``:
for each active slot, finds the longest suffix match of length ``L >= allowed_length``
(capped at ``max_match_length``) within the last ``lookback`` tokens, takes the maximum
match length per distinct candidate extension token (excluding exempt tokens), and
subtracts ``min(max_penalty, multiplier * base ** (L - allowed_length))`` from ``logits``
in-place.
"""

from __future__ import annotations

import math

import torch

from vllm_omni.model_executor.models.haru.pdl import is_pdl_supported
from vllm_omni.model_executor.models.haru.sampling import DryConfig

try:
    from vllm.triton_utils import HAS_TRITON as _HAS_TRITON
    from vllm.triton_utils import tl, triton
except ImportError:
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _dry_update_kernel(
        history_ptr,
        length_ptr,
        cursor_ptr,
        enabled_ptr,
        slot_ids_ptr,
        tokens_ptr,
        exempt_ptr,
        stride_t,
        num_active,
        history_size: tl.constexpr,
        num_exempt: tl.constexpr,
        USE_PDL: tl.constexpr,
    ):
        """Append one newly sampled token per active slot into its GPU ring buffer."""
        idx = tl.program_id(0)
        if idx >= num_active:
            if USE_PDL:
                tl.extra.cuda.gdc_wait()
                tl.extra.cuda.gdc_launch_dependents()
            return
        slot = tl.load(slot_ids_ptr + idx).to(tl.int64)
        if slot < 0:
            if USE_PDL:
                tl.extra.cuda.gdc_wait()
                tl.extra.cuda.gdc_launch_dependents()
            return
        if tl.load(enabled_ptr + slot) == 0:
            if USE_PDL:
                tl.extra.cuda.gdc_wait()
                tl.extra.cuda.gdc_launch_dependents()
            return
        cur = tl.load(cursor_ptr + slot)
        length = tl.load(length_ptr + slot)
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        tok = tl.load(tokens_ptr + idx * stride_t).to(tl.int32)
        if tok < 0:
            if USE_PDL:
                tl.extra.cuda.gdc_launch_dependents()
            return
        # Skip exempt tokens (typically 2-3 IDs: PAD, EOP, EOS).
        is_exempt = 0
        for e in tl.static_range(num_exempt):
            if tok == tl.load(exempt_ptr + e):
                is_exempt = 1
        if is_exempt != 0:
            if USE_PDL:
                tl.extra.cuda.gdc_launch_dependents()
            return
        tl.store(history_ptr + slot * history_size + cur, tok)
        cur = cur + 1
        if cur >= history_size:
            cur = 0
        if length < history_size:
            length = length + 1
        tl.store(cursor_ptr + slot, cur)
        tl.store(length_ptr + slot, length)
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit
    def _dry_apply_kernel(
        logits_ptr,
        stride_lm,
        history_ptr,
        length_ptr,
        cursor_ptr,
        enabled_ptr,
        row_ids_ptr,
        slot_ids_ptr,
        exempt_ptr,
        num_active,
        vocab_size,
        multiplier,
        log_base,
        max_penalty,
        allowed_length: tl.constexpr,
        lookback: tl.constexpr,
        max_match_length: tl.constexpr,
        history_size: tl.constexpr,
        num_exempt: tl.constexpr,
        BLOCK_J: tl.constexpr,
        USE_PDL: tl.constexpr,
    ):
        """Apply exact DRY penalties in-place to ``logits[row_ids[i]]`` from GPU ring buffer.

        The entire history suffix-matching scan is independent of ``logits`` (lm_head output),
        so under PDL it runs completely overlapped with lm_head before ``gdc_wait()``.
        """
        idx = tl.program_id(0)
        if idx >= num_active:
            if USE_PDL:
                tl.extra.cuda.gdc_wait()
                tl.extra.cuda.gdc_launch_dependents()
            return
        slot = tl.load(slot_ids_ptr + idx).to(tl.int64)
        if slot < 0:
            if USE_PDL:
                tl.extra.cuda.gdc_wait()
                tl.extra.cuda.gdc_launch_dependents()
            return
        if tl.load(enabled_ptr + slot) == 0:
            if USE_PDL:
                tl.extra.cuda.gdc_wait()
                tl.extra.cuda.gdc_launch_dependents()
            return
        n = tl.load(length_ptr + slot)
        min_n = 1 if allowed_length < 1 else allowed_length
        if n < min_n or n < 2:
            if USE_PDL:
                tl.extra.cuda.gdc_wait()
                tl.extra.cuda.gdc_launch_dependents()
            return

        cur = tl.load(cursor_ptr + slot)
        start_pos = cur - n
        if start_pos < 0:
            start_pos += history_size

        row_base = history_ptr + slot * history_size
        last_pos = cur - 1
        if last_pos < 0:
            last_pos += history_size
        last_tok = tl.load(row_base + last_pos)

        j_lo = n - 1 - lookback
        if j_lo < 0:
            j_lo = 0
        d = tl.arange(0, BLOCK_J)
        j = (n - 2) - d
        in_range = (j >= j_lo) & (j >= 0) & (d < lookback)

        ring_j = start_pos + j
        ring_j = tl.where(ring_j >= history_size, ring_j - history_size, ring_j)
        tok_j = tl.load(row_base + ring_j, mask=in_range, other=-1)
        active = in_range & (tok_j == last_tok)

        if tl.max(active.to(tl.int32), axis=0) == 0:
            if USE_PDL:
                tl.extra.cuda.gdc_wait()
                tl.extra.cuda.gdc_launch_dependents()
            return

        match_len = tl.where(active, 1, 0)
        still_matching = active
        for step in range(1, max_match_length):
            if tl.max(still_matching.to(tl.int32), axis=0) != 0:
                jp = j - step
                np_idx = (n - 1) - step
                valid_step = still_matching & (jp >= 0) & (np_idx >= 0)
                r_jp = start_pos + jp
                r_jp = tl.where(r_jp >= history_size, r_jp - history_size, r_jp)
                r_np = start_pos + np_idx
                if r_np >= history_size:
                    r_np -= history_size
                t_jp = tl.load(row_base + r_jp, mask=valid_step, other=-2)
                t_np = tl.load(row_base + r_np)
                still_matching = valid_step & (t_jp == t_np)
                match_len = tl.where(still_matching, match_len + 1, match_len)

        qual = active & (match_len >= allowed_length)
        ring_cand = start_pos + (j + 1)
        ring_cand = tl.where(ring_cand >= history_size, ring_cand - history_size, ring_cand)
        cands = tl.load(row_base + ring_cand, mask=qual, other=-1)

        valid_cand = qual & (cands >= 0) & (cands < vocab_size)
        for e in tl.static_range(num_exempt):
            ex_tok = tl.load(exempt_ptr + e)
            valid_cand = valid_cand & (cands != ex_tok)
        lens = tl.where(valid_cand, match_len, 0)

        row_id = tl.load(row_ids_ptr + idx).to(tl.int64)
        logits_row = logits_ptr + row_id * stride_lm
        max_l, best_d = tl.max(lens, axis=0, return_indices=True)

        # Wait for lm_head / predecessor logits only right before reading/updating logits.
        if USE_PDL:
            tl.extra.cuda.gdc_wait()

        while max_l > 0:
            best_cand = tl.sum(tl.where(d == best_d, cands, 0), axis=0)
            exp_val = tl.exp((max_l - allowed_length).to(tl.float32) * log_base)
            pen = multiplier * exp_val
            pen = tl.minimum(pen, max_penalty)
            cur_logit = tl.load(logits_row + best_cand).to(tl.float32)
            tl.store(logits_row + best_cand, (cur_logit - pen).to(logits_ptr.dtype.element_ty))
            lens = tl.where(cands == best_cand, 0, lens)
            max_l, best_d = tl.max(lens, axis=0, return_indices=True)

        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()


class GpuDryPool:
    """GPU-resident per-slot DRY state pool with zero CPU↔GPU synchronization."""

    def __init__(self, max_slots: int, config: DryConfig, exempt_ids: list[int], device: torch.device) -> None:
        self.max_slots = max_slots
        self.config = config
        self.device = device
        self.history_size = config.history_size
        self.log_base = math.log(config.base)
        self.history = torch.zeros((max_slots, self.history_size), dtype=torch.int32, device=device)
        self.length = torch.zeros((max_slots,), dtype=torch.int32, device=device)
        self.cursor = torch.zeros((max_slots,), dtype=torch.int32, device=device)
        self.enabled = torch.zeros((max_slots,), dtype=torch.int8, device=device)
        exempt_list = sorted(set(exempt_ids)) if exempt_ids else [-1]
        self.exempt = torch.tensor(exempt_list, dtype=torch.int32, device=device)
        self.num_exempt = len(exempt_list)

    def reset_slot(self, slot_id: int, enabled: bool) -> None:
        self.length[slot_id] = 0
        self.cursor[slot_id] = 0
        self.enabled[slot_id] = 1 if enabled else 0

    def update(self, slot_ids: torch.Tensor, sampled_tokens: torch.Tensor) -> None:
        """Update DRY ring buffers on GPU for ``slot_ids [K]`` with ``sampled_tokens [K]``."""
        k = int(slot_ids.shape[0])
        if k == 0:
            return
        if _HAS_TRITON and self.device.type == "cuda":
            use_pdl = is_pdl_supported()
            launch_kw = {"launch_pdl": True} if use_pdl else {}
            _dry_update_kernel[(k,)](
                self.history,
                self.length,
                self.cursor,
                self.enabled,
                slot_ids,
                sampled_tokens,
                self.exempt,
                sampled_tokens.stride(0),
                k,
                history_size=self.history_size,
                num_exempt=self.num_exempt,
                USE_PDL=use_pdl,
                num_warps=1,
                **launch_kw,
            )
            return
        # CPU fallback
        exempt_set = set(self.exempt.tolist())
        for slot, tok in zip(slot_ids.tolist(), sampled_tokens.tolist(), strict=True):
            if slot < 0 or not int(self.enabled[slot]) or tok < 0 or tok in exempt_set:
                continue
            cur = int(self.cursor[slot])
            length = int(self.length[slot])
            self.history[slot, cur] = tok
            self.cursor[slot] = (cur + 1) % self.history_size
            self.length[slot] = min(length + 1, self.history_size)

    def apply(self, logits: torch.Tensor, row_ids: torch.Tensor, slot_ids: torch.Tensor) -> None:
        """Apply DRY penalties in-place to ``logits[row_ids]`` for ``slot_ids``."""
        k = int(slot_ids.shape[0])
        if k == 0:
            return
        if _HAS_TRITON and self.device.type == "cuda" and logits.stride(-1) == 1:
            block_j = triton.next_power_of_2(self.config.lookback)
            use_pdl = is_pdl_supported()
            launch_kw = {"launch_pdl": True} if use_pdl else {}
            _dry_apply_kernel[(k,)](
                logits,
                logits.stride(0),
                self.history,
                self.length,
                self.cursor,
                self.enabled,
                row_ids,
                slot_ids,
                self.exempt,
                k,
                logits.shape[-1],
                float(self.config.multiplier),
                float(self.log_base),
                float(self.config.max_penalty),
                allowed_length=self.config.allowed_length,
                lookback=self.config.lookback,
                max_match_length=self.config.max_match_length,
                history_size=self.history_size,
                num_exempt=self.num_exempt,
                BLOCK_J=block_j,
                USE_PDL=use_pdl,
                num_warps=4,
                **launch_kw,
            )
            return
        # CPU fallback using exact Python reference
        from vllm_omni.model_executor.models.haru.sampling import dry_penalties

        exempt_set = set(self.exempt.tolist())
        for row, slot in zip(row_ids.tolist(), slot_ids.tolist(), strict=True):
            if slot < 0 or not int(self.enabled[slot]):
                continue
            n = int(self.length[slot])
            if n == 0:
                continue
            cur = int(self.cursor[slot])
            start = (cur - n) % self.history_size
            raw = self.history[slot].tolist()
            hist = [raw[(start + i) % self.history_size] for i in range(n)]
            pens = {t: p for t, p in dry_penalties(hist, self.config).items() if t not in exempt_set}
            for tok, pen in pens.items():
                logits[row, tok] -= pen

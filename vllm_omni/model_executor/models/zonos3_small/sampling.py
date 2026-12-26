# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Zonos3-Small audio and text sampling."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from vllm_omni.model_executor.models.zonos3_small.constants import (
    AUDIO_EOS_TOKEN_ID,
    AUDIO_PAD_TOKEN_ID,
    AUDIO_VOCAB_SIZE,
    LOGIT_SOFTCAP,
    NUM_CODEBOOKS,
)


def softcap_logits(logits: torch.Tensor, cap: float = LOGIT_SOFTCAP) -> torch.Tensor:
    """Apply ``cap * tanh(logits / cap)`` in FP32."""
    return cap * torch.tanh(logits.float() / cap)


def _splitmix64_uniform(seeds: torch.Tensor, step_counters: torch.Tensor, width: int) -> torch.Tensor:
    """Deterministic uniform ``(0, 1)`` floats of shape ``[B, width]`` on device without host sync."""
    col = torch.arange(width, device=seeds.device, dtype=torch.int32)[None, :]
    s = (seeds & 0x7FFFFFFF).to(torch.int32)[:, None]
    t = (step_counters & 0x7FFFFFFF).to(torch.int32)[:, None]
    x = s ^ (t * 668265261) ^ (col * 374761393)
    x = x ^ ((x >> 16) & 0xFFFF)
    x = x * 73244475
    x = x ^ ((x >> 16) & 0xFFFF)
    x = x * 73244475
    x = x ^ ((x >> 16) & 0xFFFF)
    mantissa = (x & ((1 << 24) - 1)).to(torch.float32)
    return (mantissa + 0.5) / float(1 << 24)


def _sample_from_logits(
    logits: torch.Tensor,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    seeds: torch.Tensor,
    step_counters: torch.Tensor,
    use_gumbel: bool,
    num_codebooks: int = 1,
) -> torch.Tensor:
    if use_gumbel and logits.is_cuda:
        from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample

        rows = torch.arange(logits.shape[0], device=logits.device)
        req_idx = rows // num_codebooks
        pos = step_counters[req_idx] * num_codebooks + rows % num_codebooks
        return gumbel_sample(
            logits,
            req_idx,
            temperature.clamp_min(0),
            seeds.contiguous(),
            pos,
            apply_temperature=True,
            is_drafting=False,
        )

    uniform = _splitmix64_uniform(seeds, step_counters, num_codebooks).reshape(-1)
    if num_codebooks > 1:
        temperature = temperature.repeat_interleave(num_codebooks)
        top_k = top_k.repeat_interleave(num_codebooks)
        top_p = top_p.repeat_interleave(num_codebooks)
    vocab = logits.shape[-1]
    greedy = temperature <= 0.0
    safe_temp = torch.where(greedy, 1.0, temperature)
    scaled = logits / safe_temp[:, None]

    sorted_logits, sorted_indices = torch.sort(scaled, dim=-1, descending=True)
    ranks = torch.arange(vocab, device=logits.device)
    effective_k = torch.where(top_k > 0, top_k, vocab)
    sorted_logits.masked_fill_(ranks >= effective_k[:, None], float("-inf"))

    sorted_probs = torch.softmax(sorted_logits, dim=-1)
    cum_probs = torch.cumsum(sorted_probs, dim=-1)
    effective_p = torch.where((top_p > 0.0) & (top_p < 1.0), top_p, 1.0)
    sorted_logits.masked_fill_(cum_probs - sorted_probs > effective_p[:, None], float("-inf"))

    probs = torch.softmax(sorted_logits, dim=-1)
    cdf = torch.cumsum(probs, dim=-1)
    picked_pos = torch.searchsorted(cdf, uniform[:, None].clamp(max=1.0 - 1e-7)).clamp(max=vocab - 1)
    sampled = sorted_indices.gather(1, picked_pos).squeeze(-1)
    return torch.where(greedy, sorted_indices[:, 0], sampled)


def sample_audio_rows(
    hidden_states: torch.Tensor,
    audio_head_weight: torch.Tensor,
    *,
    force_codes: torch.Tensor,
    allow_eoa: torch.Tensor,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    seeds: torch.Tensor,
    step_counters: torch.Tensor,
    softcap: float = LOGIT_SOFTCAP,
    use_gumbel: bool = False,
) -> torch.Tensor:
    """Sample ``[B, 10]`` audio codes in parallel from ``hidden_states [B, D]``.

    - Always masks ``AUDIO_PAD_TOKEN_ID`` (4097).
    - Masks ``AUDIO_EOS_TOKEN_ID`` (4096) where ``allow_eoa[b, c]`` is False.
    - Overrides with ``force_codes[b, c]`` where ``force_codes[b, c] >= 0``.
    """
    bsz = hidden_states.shape[0]
    if bsz == 0:
        return torch.empty((0, NUM_CODEBOOKS), dtype=torch.long, device=hidden_states.device)

    raw_logits = F.linear(hidden_states, audio_head_weight).view(bsz * NUM_CODEBOOKS, AUDIO_VOCAB_SIZE)
    logits = softcap_logits(raw_logits, softcap)
    logits[:, AUDIO_PAD_TOKEN_ID] = float("-inf")
    logits[:, AUDIO_EOS_TOKEN_ID].masked_fill_(~allow_eoa.reshape(-1), float("-inf"))
    sampled = _sample_from_logits(logits, temperature, top_k, top_p, seeds, step_counters, use_gumbel, NUM_CODEBOOKS)
    return torch.where(force_codes >= 0, force_codes, sampled.view(bsz, NUM_CODEBOOKS))


def sample_text_tokens(
    hidden_states: torch.Tensor,
    text_head_weight: torch.Tensor,
    *,
    allowed_mask: torch.Tensor,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    seeds: torch.Tensor,
    step_counters: torch.Tensor,
    softcap: float = LOGIT_SOFTCAP,
    use_gumbel: bool = False,
) -> torch.Tensor:
    """Sample ``[B]`` text token IDs from ``hidden_states [B, D]`` with per-row ``allowed_mask [B, V]``."""
    bsz = hidden_states.shape[0]
    if bsz == 0:
        return torch.empty((0,), dtype=torch.long, device=hidden_states.device)

    logits = softcap_logits(F.linear(hidden_states, text_head_weight), softcap)
    logits.masked_fill_(~allowed_mask, float("-inf"))
    return _sample_from_logits(logits, temperature, top_k, top_p, seeds, step_counters, use_gumbel)


def build_prefix_force_table(prefix_codes: torch.Tensor) -> torch.Tensor:
    """Build the forced-code table for the staggered tail of a continuation prefix."""
    cb = torch.arange(NUM_CODEBOOKS, device=prefix_codes.device)
    n = prefix_codes.shape[0]
    frames = n + cb[:-1, None] - cb
    if n == 0:
        return torch.full_like(frames, -1)
    codes = prefix_codes[frames.clamp(0, n - 1), cb]
    return torch.where((frames >= 0) & (frames < n), codes.long(), -1)


def compute_audio_step_controls(
    cb_range: torch.Tensor,
    steps: torch.Tensor,
    cur_end: torch.Tensor,
    max_steps: torch.Tensor,
    has_prefix: torch.Tensor,
    prefix_force_slots: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ``(cb, force_codes, allow_eoa)`` for batched audio decoding with optional continuation prefix."""
    cb = cb_range[None, :]
    min_step_minus_cb = torch.where(has_prefix, 0, 1)[:, None]
    allow_eoa = (steps[:, None] - cb) >= min_step_minus_cb
    in_prefix_tail = steps < (NUM_CODEBOOKS - 1)
    tail_idx = steps.clamp(max=NUM_CODEBOOKS - 2)
    row_idx = torch.arange(steps.shape[0], device=steps.device, dtype=torch.int64)
    prefix_force = prefix_force_slots[row_idx, tail_idx]
    force_codes = torch.where(in_prefix_tail[:, None], prefix_force, -1)
    force_eoa_c0 = (cur_end < 0) & (steps == max_steps)
    force_codes[:, 0] = torch.where(force_eoa_c0, AUDIO_EOS_TOKEN_ID, force_codes[:, 0])
    return cb, force_codes, allow_eoa

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# ruff: noqa: N803 - Triton constexpr parameters use kernel-style capitals.
"""Fused GPU sampling for Zonos3-Small (10-codebook audio rows and masked text tokens)."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton

from vllm_omni.model_executor.models.zonos3_small.constants import (
    AUDIO_EOS_TOKEN_ID,
    AUDIO_PAD_TOKEN_ID,
    AUDIO_VOCAB_SIZE,
    LOGIT_SOFTCAP,
    NUM_CODEBOOKS,
)


@triton.jit
def _fused_softcap_gumbel_max_kernel(
    logits_ptr,
    mask_ptr,
    allow_eoa_ptr,
    temp_ptr,
    seed_ptr,
    step_ptr,
    out_ptr,
    stride_logits_row,
    stride_mask_row,
    vocab_size,
    cap,
    AUDIO_PAD_ID: tl.constexpr,
    AUDIO_EOS_ID: tl.constexpr,
    IS_AUDIO: tl.constexpr,
    NUM_CB: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0)
    if IS_AUDIO:
        req_idx = row // NUM_CB
        cb_idx = row - req_idx * NUM_CB
        allow_eoa = tl.load(allow_eoa_ptr + row) != 0
    else:
        req_idx = row
        cb_idx = 0
        allow_eoa = True

    temp = tl.load(temp_ptr + req_idx).to(tl.float32)
    greedy = temp <= 0.0
    inv_temp = tl.where(greedy, 1.0, 1.0 / tl.where(greedy, 1.0, temp))
    seed = (tl.load(seed_ptr + req_idx) & 0x7FFFFFFF).to(tl.int32)
    step = (tl.load(step_ptr + req_idx) & 0x7FFFFFFF).to(tl.int32)
    base_hash = seed ^ (step * 668265261) ^ (cb_idx * 374761393)

    best_val = -1e30
    best_idx = 0
    offs_base = tl.arange(0, BLOCK_V)
    inv_cap = 1.0 / cap
    for start in tl.range(0, vocab_size, BLOCK_V):
        offs = start + offs_base
        in_bounds = offs < vocab_size
        raw = tl.load(logits_ptr + row * stride_logits_row + offs, mask=in_bounds, other=0.0).to(tl.float32)
        z = tl.minimum(tl.maximum(raw * inv_cap, -10.0), 10.0)
        e2z = tl.exp(2.0 * z)
        val = cap * (e2z - 1.0) / (e2z + 1.0)

        if IS_AUDIO:
            valid = in_bounds & (offs != AUDIO_PAD_ID) & ((offs != AUDIO_EOS_ID) | allow_eoa)
        else:
            allowed = tl.load(mask_ptr + row * stride_mask_row + offs, mask=in_bounds, other=0) != 0
            valid = in_bounds & allowed

        if not greedy:
            h = base_hash ^ (offs.to(tl.int32) * 224682251)
            h = h ^ ((h >> 16) & 0xFFFF)
            h = h * 73244475
            h = h ^ ((h >> 16) & 0xFFFF)
            h = h * 73244475
            h = h ^ ((h >> 16) & 0xFFFF)
            u = ((h & 0xFFFFFF).to(tl.float32) + 0.5) * (1.0 / 16777216.0)
            gumbel = -tl.log(-tl.log(u))
            score = val * inv_temp + gumbel
        else:
            score = val

        score = tl.where(valid, score, -1e30)
        chunk_max = tl.max(score, axis=0)
        chunk_idx = tl.argmax(score, axis=0) + start
        better = chunk_max > best_val
        best_val = tl.where(better, chunk_max, best_val)
        best_idx = tl.where(better, chunk_idx, best_idx)

    tl.store(out_ptr + row, best_idx.to(tl.int64))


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
    uniform: torch.Tensor,
) -> torch.Tensor:
    """CUDA-graph-safe sampling from ``logits [M, V]`` (zero host sync / data-dependent branches)."""
    m, vocab = logits.shape
    if m == 0:
        return torch.empty((0,), dtype=torch.long, device=logits.device)

    greedy = temperature <= 0.0
    safe_temp = torch.where(greedy, torch.ones_like(temperature), temperature)
    scaled = logits / safe_temp[:, None]

    sorted_logits, sorted_indices = torch.sort(scaled, dim=-1, descending=True)
    ranks = torch.arange(vocab, device=logits.device, dtype=torch.long)[None, :]

    effective_k = torch.where((top_k > 0) & (top_k < vocab), top_k, torch.full_like(top_k, vocab))
    topk_remove = ranks >= effective_k[:, None]
    sorted_logits = sorted_logits.masked_fill(topk_remove, float("-inf"))

    sorted_probs = torch.softmax(sorted_logits, dim=-1)
    cum_probs = torch.cumsum(sorted_probs, dim=-1)
    effective_p = torch.where((top_p > 0.0) & (top_p < 1.0), top_p, torch.ones_like(top_p))
    topp_remove = (cum_probs - sorted_probs) > effective_p[:, None]
    topp_remove[:, 0] = False
    sorted_logits = sorted_logits.masked_fill(topp_remove, float("-inf"))

    probs = torch.softmax(sorted_logits, dim=-1)
    cdf = torch.cumsum(probs, dim=-1)
    picked_pos = torch.searchsorted(cdf, uniform[:, None].clamp(max=1.0 - 1e-7)).squeeze(-1).clamp(max=vocab - 1)
    row_idx = torch.arange(m, device=logits.device)
    sampled = sorted_indices[row_idx, picked_pos]
    argmax_ids = sorted_indices[:, 0]
    return torch.where(greedy, argmax_ids, sampled)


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
    - When ``use_gumbel=True`` (unfiltered ``top_k <= 0, top_p >= 1.0``) on CUDA, runs a single
      fused softcap + mask + Gumbel-max Triton kernel instead of ``torch.sort``.
    """
    bsz = hidden_states.shape[0]
    if bsz == 0:
        return torch.empty((0, NUM_CODEBOOKS), dtype=torch.long, device=hidden_states.device)

    raw_logits = torch.nn.functional.linear(hidden_states, audio_head_weight).view(
        bsz * NUM_CODEBOOKS, AUDIO_VOCAB_SIZE
    )
    if use_gumbel and raw_logits.is_cuda:
        out = torch.empty((bsz * NUM_CODEBOOKS,), dtype=torch.int64, device=raw_logits.device)
        dummy_mask = raw_logits.new_empty((1, 1), dtype=torch.bool)
        _fused_softcap_gumbel_max_kernel[(bsz * NUM_CODEBOOKS,)](
            raw_logits,
            dummy_mask,
            allow_eoa.reshape(-1).contiguous(),
            temperature.contiguous(),
            seeds.contiguous(),
            step_counters.contiguous(),
            out,
            raw_logits.stride(0),
            1,
            AUDIO_VOCAB_SIZE,
            float(softcap),
            AUDIO_PAD_ID=AUDIO_PAD_TOKEN_ID,
            AUDIO_EOS_ID=AUDIO_EOS_TOKEN_ID,
            IS_AUDIO=True,
            NUM_CB=NUM_CODEBOOKS,
            BLOCK_V=2048,
            num_warps=8,
        )
        sampled = out.view(bsz, NUM_CODEBOOKS)
        return torch.where(force_codes >= 0, force_codes, sampled)

    logits = softcap_logits(raw_logits.view(bsz, NUM_CODEBOOKS, AUDIO_VOCAB_SIZE), softcap)
    logits[:, :, AUDIO_PAD_TOKEN_ID] = float("-inf")
    eoa_col = logits[:, :, AUDIO_EOS_TOKEN_ID]
    logits[:, :, AUDIO_EOS_TOKEN_ID] = torch.where(allow_eoa, eoa_col, torch.full_like(eoa_col, float("-inf")))

    flat_logits = logits.reshape(bsz * NUM_CODEBOOKS, AUDIO_VOCAB_SIZE)
    flat_temp = temperature[:, None].expand(bsz, NUM_CODEBOOKS).reshape(-1)
    flat_topk = top_k[:, None].expand(bsz, NUM_CODEBOOKS).reshape(-1)
    flat_topp = top_p[:, None].expand(bsz, NUM_CODEBOOKS).reshape(-1)
    uniform = _splitmix64_uniform(seeds, step_counters, NUM_CODEBOOKS).reshape(-1)
    sampled = _sample_from_logits(flat_logits, flat_temp, flat_topk, flat_topp, uniform).view(bsz, NUM_CODEBOOKS)
    return torch.where(force_codes >= 0, force_codes, sampled)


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

    raw_logits = torch.nn.functional.linear(hidden_states, text_head_weight)
    if use_gumbel and raw_logits.is_cuda:
        out = torch.empty((bsz,), dtype=torch.int64, device=raw_logits.device)
        dummy_eoa = raw_logits.new_empty((1,), dtype=torch.bool)
        mask_c = allowed_mask.contiguous()
        _fused_softcap_gumbel_max_kernel[(bsz,)](
            raw_logits,
            mask_c,
            dummy_eoa,
            temperature.contiguous(),
            seeds.contiguous(),
            step_counters.contiguous(),
            out,
            raw_logits.stride(0),
            mask_c.stride(0),
            raw_logits.shape[1],
            float(softcap),
            AUDIO_PAD_ID=AUDIO_PAD_TOKEN_ID,
            AUDIO_EOS_ID=AUDIO_EOS_TOKEN_ID,
            IS_AUDIO=False,
            NUM_CB=1,
            BLOCK_V=2048,
            num_warps=8,
        )
        return out

    logits = softcap_logits(raw_logits, softcap)
    logits = logits.masked_fill(~allowed_mask, float("-inf"))
    uniform = _splitmix64_uniform(seeds, step_counters, 1).squeeze(-1)
    return _sample_from_logits(logits, temperature, top_k, top_p, uniform)


def build_prefix_force_table(prefix_codes: torch.Tensor) -> torch.Tensor:
    """Build the ``(NUM_CODEBOOKS - 1, NUM_CODEBOOKS)`` forced-code table matching ``AudioSpan.controls``."""
    table = torch.full((NUM_CODEBOOKS - 1, NUM_CODEBOOKS), -1, dtype=torch.int64)
    f0 = int(prefix_codes.shape[0])
    for step in range(NUM_CODEBOOKS - 1):
        for c in range(NUM_CODEBOOKS):
            frame = f0 + step - c
            if 0 <= frame < f0:
                table[step, c] = int(prefix_codes[frame, c].item())
    return table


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

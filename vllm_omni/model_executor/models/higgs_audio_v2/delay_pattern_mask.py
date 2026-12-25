# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Apply the Higgs v2 bos/eos delay-pattern mask in one GPU launch."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _mask(
    logits_ptr,
    state_ptr,
    stride_row: tl.constexpr,
    stride_cb: tl.constexpr,
    stride_vocab: tl.constexpr,
    num_codebooks: tl.constexpr,
    vocab_size: tl.constexpr,
    bos: tl.constexpr,
    eos: tl.constexpr,
    block: tl.constexpr,
):
    row, q = tl.program_id(0), tl.program_id(1)
    v = tl.arange(0, block)
    nd = tl.load(state_ptr + row * 2)
    rem = tl.load(state_ptr + row * 2 + 1)
    ramp = rem >= 0
    force_eos = ramp & (q < num_codebooks - rem)
    force_bos = ~ramp & (q > nd)
    content = (v != bos) & ((v != eos) | (~ramp & (q == 0)))
    allowed = tl.where(force_eos, v == eos, tl.where(force_bos, v == bos, content))
    ptr = logits_ptr + row * stride_row + q * stride_cb + v * stride_vocab
    tl.store(ptr, -float("inf"), (v < vocab_size) & ~allowed)


def mask_audio_logits_(
    logits: torch.Tensor, delay_states: list[tuple[int, int]] | torch.Tensor, bos: int, eos: int
) -> None:
    """Mask [requests, codebooks, vocab] in place without touching sampling.

    Each state is (leading delay, remaining delays), with -1 meaning no
    trailing eos ramp. Metadata is copied once, replacing per-codebook
    indexing launches. The caller retains the existing non-CUDA path.
    """
    n, q, v = logits.shape
    if not n:
        return
    state = torch.as_tensor(delay_states, device=logits.device, dtype=torch.int32).contiguous()
    if state.shape != (n, 2):
        raise ValueError(f"Expected delay state shape {(n, 2)}, got {state.shape}")
    _mask[(n, q)](
        logits,
        state,
        *logits.stride(),
        q,
        v,
        bos,
        eos,
        triton.next_power_of_2(v),
        num_warps=4,
    )


@triton.jit
def _advance_delay(
    codes, state, updated, num_codebooks: tl.constexpr, bos: tl.constexpr, eos: tl.constexpr, block: tl.constexpr
):
    row = tl.program_id(0)
    q = tl.arange(0, block)
    delay = tl.load(state + 2 * row)
    remaining = tl.load(state + 2 * row + 1)
    ptr = codes + row * num_codebooks + q
    frame = tl.load(ptr, q < num_codebooks, other=bos)
    frame = tl.where(q > delay, bos, frame)
    last_eos = tl.max(tl.where((frame == eos) & (q < num_codebooks), q, -1), axis=0)
    prefix = tl.where(remaining >= 0, num_codebooks - remaining, last_eos + 1)
    tl.store(ptr, tl.where(q < prefix, eos, frame), mask=q < num_codebooks)
    next_remaining = tl.where(remaining >= 0, remaining - 1, tl.where(last_eos >= 0, num_codebooks - last_eos - 1, -1))
    tl.store(updated + 2 * row, tl.minimum(delay + 1, num_codebooks - 1))
    tl.store(updated + 2 * row + 1, next_remaining)


def advance_delay_(codes: torch.Tensor, state: torch.Tensor, bos: int, eos: int) -> torch.Tensor:
    """Apply delay padding in place and return fresh counters. Zero remaining selects LM EOS next step."""
    rows, q = codes.shape
    if (
        state.shape != (rows, 2)
        or not state.is_contiguous()
        or not codes.is_contiguous()
        or state.device != codes.device
    ):
        raise ValueError("Expected contiguous codes and matching [rows, 2] delay counters on the same device")
    updated = torch.empty_like(state)
    if rows:
        _advance_delay[(rows,)](codes, state, updated, q, bos, eos, triton.next_power_of_2(q), num_warps=1)
    return updated

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Exact tensor moves for device-selected single-frame Talker graph replay."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from vllm.triton_utils import tl, triton

if TYPE_CHECKING:
    from vllm_omni.model_executor.models.minicpmo_4_5.talker_codec_sample import TalkerCudaKStepState
    from vllm_omni.worker.talker_cuda_graph import CUDANarrowStep


@triton.jit(do_not_specialize=["ns0"])
def _upload_frame(
    cursor,
    positions,
    slots,
    lengths,
    out_positions,
    out_slots,
    out_lengths,
    noise,
    out_noise,
    ps0: tl.constexpr,
    ps1: tl.constexpr,
    ss0: tl.constexpr,
    ss1: tl.constexpr,
    ls0: tl.constexpr,
    ls1: tl.constexpr,
    op0: tl.constexpr,
    os0: tl.constexpr,
    ol0: tl.constexpr,
    ns0,
    ns1: tl.constexpr,
    ns2: tl.constexpr,
    on1: tl.constexpr,
    on2: tl.constexpr,
    vocab: tl.constexpr,
    write_noise: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    frame = tl.load(cursor)
    if write_noise:
        col = tile * block + tl.arange(0, block)
        values = tl.load(noise + frame * ns0 + row * ns1 + col * ns2, col < vocab, other=0)
        tl.store(out_noise + row * on1 + col * on2, values, col < vocab)
    if tile == 0:
        tl.store(out_positions + row * op0, tl.load(positions + row * ps0 + frame * ps1))
        tl.store(out_slots + row * os0, tl.load(slots + row * ss0 + frame * ss1))
        tl.store(out_lengths + row * ol0, tl.load(lengths + row * ls0 + frame * ls1))


def _upload_group(cursor, step_inputs, step_outputs, source, target, *, write_noise):
    positions, slots, lengths = step_inputs
    out_positions, out_slots, out_lengths = step_outputs
    _upload_frame[(positions.size(0), triton.cdiv(source.shape[-1], 256) if write_noise else 1)](
        cursor,
        positions,
        slots,
        lengths,
        out_positions,
        out_slots,
        out_lengths,
        source,
        target,
        *positions.stride(),
        *slots.stride(),
        *lengths.stride(),
        out_positions.stride(0),
        out_slots.stride(0),
        out_lengths.stride(0),
        *source.stride(),
        target.stride(1),
        target.stride(2),
        vocab=source.shape[-1],
        write_noise=write_noise,
        block=256,
        num_warps=4,
    )


def upload_frame(
    cursor: torch.Tensor,
    narrow: CUDANarrowStep,
    workspace: TalkerCudaKStepState,
    mini: TalkerCudaKStepState,
) -> None:
    """Select the current frame without host-side slicing or device reads."""
    source, target = workspace.exponential_noise, mini.exponential_noise
    copied = set()
    first = True
    for name, metadata in narrow.metadata.items():
        slots, lengths = narrow.layer_steps.get(name, (narrow.step_slots, narrow.step_seq_lens))
        key = (id(metadata.slot_mapping), id(metadata.seq_lens), id(slots), id(lengths))
        if key in copied:
            continue
        copied.add(key)
        _upload_group(
            cursor,
            (narrow.step_positions, slots, lengths),
            (narrow.positions, metadata.slot_mapping, metadata.seq_lens),
            source,
            target,
            write_noise=first,
        )
        first = False


@triton.jit(do_not_specialize=["token_frame_stride", "emit_frame_stride", "stop_frame_stride"])
def _collect_frame(
    cursor,
    hidden,
    stop,
    tokens,
    emits,
    stops,
    out_hidden,
    out_stop,
    out_tokens,
    out_emits,
    out_stops,
    hs0: tl.constexpr,
    hs1: tl.constexpr,
    ss0: tl.constexpr,
    ss1: tl.constexpr,
    ts1: tl.constexpr,
    es1: tl.constexpr,
    zs1: tl.constexpr,
    token_frame_stride,
    token_row_stride: tl.constexpr,
    emit_frame_stride,
    emit_row_stride: tl.constexpr,
    stop_frame_stride,
    stop_row_stride: tl.constexpr,
    frames: tl.constexpr,
    width: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    frame = tl.load(cursor)
    col = tile * block + tl.arange(0, block)
    value = tl.load(hidden + row * hs0 + col * hs1, col < width, other=0)
    tl.store(out_hidden + (row * frames + frame) * width + col, value, col < width)
    if tile == 0:
        tl.store(out_stop + (row * frames + frame) * 2, tl.load(stop + row * ss0))
        tl.store(out_stop + (row * frames + frame) * 2 + 1, tl.load(stop + row * ss0 + ss1))
        tl.store(out_tokens + frame * token_frame_stride + row * token_row_stride, tl.load(tokens + row * ts1))
        tl.store(out_emits + frame * emit_frame_stride + row * emit_row_stride, tl.load(emits + row * es1))
        tl.store(out_stops + frame * stop_frame_stride + row * stop_row_stride, tl.load(stops + row * zs1))


def collect_frame(
    cursor: torch.Tensor,
    hidden: torch.Tensor,
    stop: torch.Tensor,
    mini: TalkerCudaKStepState,
    workspace: TalkerCudaKStepState,
    hidden_frames: torch.Tensor,
    stop_frames: torch.Tensor,
) -> None:
    """Store one frame in the original row/frame order; the cursor is unchanged."""
    if hidden.shape != hidden_frames[:, 0].shape or hidden.dtype != hidden_frames.dtype:
        raise ValueError("Talker hidden layout does not match the replay output buffer")
    _collect_frame[(hidden.shape[0], triton.cdiv(hidden.shape[1], 256))](
        cursor,
        hidden,
        stop,
        mini.tokens,
        mini.emits,
        mini.stops,
        hidden_frames,
        stop_frames,
        workspace.tokens,
        workspace.emits,
        workspace.stops,
        *hidden.stride(),
        *stop.stride(),
        mini.tokens.stride(1),
        mini.emits.stride(1),
        mini.stops.stride(1),
        *workspace.tokens.stride(),
        *workspace.emits.stride(),
        *workspace.stops.stride(),
        frames=hidden_frames.shape[1],
        width=hidden.shape[1],
        block=256,
        num_warps=4,
    )


def warmup_frame_io(
    device: torch.device, dtype: torch.dtype, frames: int, hidden_size: int, eos: int, fused: bool, max_rows: int
) -> None:
    """Compile packet input, state advancement and output kernels on private buffers."""
    from vllm_omni.model_executor.models.minicpmo_4_5.talker_codec_sample import VOCAB_SIZE, TalkerCudaKStepState

    cursor = torch.zeros((), dtype=torch.long, device=device)
    for rows in (1, 2, 16):
        if rows > max_rows:
            break
        state = TalkerCudaKStepState.allocate(rows, frames, device)
        state.warmup_native_prelude(eos, enabled=fused)
        noise = torch.zeros((frames, rows, VOCAB_SIZE), dtype=torch.float32, device=device)
        positions = torch.zeros((rows, frames), dtype=torch.long, device=device)
        lengths = torch.ones_like(positions, dtype=torch.int32)
        outputs = tuple(value.new_empty((rows,)) for value in (positions, positions, lengths))
        _upload_group(
            cursor, (positions, positions, lengths), outputs, noise, torch.empty_like(noise[:1]), write_noise=True
        )
        state.advance(state.last_tokens.clone(), 0, eos)
        hidden = torch.zeros((rows, hidden_size), dtype=dtype, device=device)
        stop = hidden.new_zeros((rows, 2))
        collect_frame(
            cursor,
            hidden,
            stop,
            state,
            state,
            hidden.new_empty((rows, frames, hidden_size)),
            stop.new_empty((rows, frames, 2)),
        )

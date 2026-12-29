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


@triton.jit
def _select_frame_meta_kernel(
    cursor,
    positions,
    slots,
    lengths,
    out_positions,
    out_slots,
    out_lengths,
    tokens_ptr,
    emb_w_ptr,
    out_emb_ptr,
    frame_val,
    ps0: tl.constexpr,
    ps1: tl.constexpr,
    ss0: tl.constexpr,
    ss1: tl.constexpr,
    ls0: tl.constexpr,
    ls1: tl.constexpr,
    op0: tl.constexpr,
    os0: tl.constexpr,
    ol0: tl.constexpr,
    emb_stride: tl.constexpr = 0,
    out_emb_stride: tl.constexpr = 0,
    hidden_size: tl.constexpr = 0,
    block_d: tl.constexpr = 256,
    use_cursor: tl.constexpr = False,
    do_embed: tl.constexpr = False,
):
    row = tl.program_id(0)
    tile = tl.program_id(1) if do_embed else 0
    if tile == 0:
        frame = tl.load(cursor) if use_cursor else frame_val
        tl.store(out_positions + row * op0, tl.load(positions + row * ps0 + frame * ps1))
        tl.store(out_slots + row * os0, tl.load(slots + row * ss0 + frame * ss1))
        tl.store(out_lengths + row * ol0, tl.load(lengths + row * ls0 + frame * ls1))
    if do_embed:
        tok = tl.load(tokens_ptr + row).to(tl.int64)
        cols = tile * block_d + tl.arange(0, block_d)
        mask = cols < hidden_size
        vals = tl.load(emb_w_ptr + tok * emb_stride + cols, mask=mask)
        tl.store(out_emb_ptr + row * out_emb_stride + cols, vals, mask=mask)


def _upload_group(cursor, step_inputs, step_outputs):
    positions, slots, lengths = step_inputs
    out_positions, out_slots, out_lengths = step_outputs
    with torch.accelerator.device_index(positions.device.index):
        _select_frame_meta_kernel[(positions.size(0),)](
            cursor,
            positions,
            slots,
            lengths,
            out_positions,
            out_slots,
            out_lengths,
            cursor,
            cursor,
            cursor,
            0,
            *positions.stride(),
            *slots.stride(),
            *lengths.stride(),
            out_positions.stride(0),
            out_slots.stride(0),
            out_lengths.stride(0),
            use_cursor=True,
            do_embed=False,
            num_warps=4,
        )


def upload_frame(cursor: torch.Tensor, narrow: CUDANarrowStep) -> None:
    """Select the current frame without host-side slicing or device reads."""
    copied = set()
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
        )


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
    with torch.accelerator.device_index(hidden.device.index):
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
    from vllm_omni.model_executor.models.minicpmo_4_5.talker_codec_sample import TalkerCudaKStepState

    cursor = torch.zeros((), dtype=torch.long, device=device)
    for rows in (1, 2, 16):
        if rows > max_rows:
            break
        state = TalkerCudaKStepState.allocate(rows, frames, device)
        state.warmup_native_prelude(eos, enabled=fused)
        positions = torch.zeros((rows, frames), dtype=torch.long, device=device)
        lengths = torch.ones_like(positions, dtype=torch.int32)
        outputs = tuple(value.new_empty((rows,)) for value in (positions, positions, lengths))
        _upload_group(cursor, (positions, positions, lengths), outputs)
        emb_w = torch.zeros((4, hidden_size), dtype=dtype, device=device)
        out_emb = torch.empty((rows, hidden_size), dtype=dtype, device=device)
        tok_ids = torch.zeros((rows,), dtype=torch.long, device=device)
        _select_frame_and_embed_group(0, (positions, positions, lengths), outputs, tok_ids, emb_w, out_emb)
        if state.rng_state is not None and torch.version.hip is None:
            from vllm_omni.model_executor.models.minicpmo_4_5.ops.codec_nucleus import fused_softmax_philox_draw

            fused_softmax_philox_draw(state.prelude_scores, state.rng_state, frame=0)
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


def _select_frame_and_embed_group(
    frame: int,
    step_inputs,
    step_outputs,
    tokens: torch.Tensor,
    emb_weight: torch.Tensor,
    out_embeds: torch.Tensor,
) -> None:
    positions, slots, lengths = step_inputs
    out_positions, out_slots, out_lengths = step_outputs
    rows = int(positions.size(0))
    hidden_size = int(out_embeds.shape[1])
    block_d = 256
    with torch.accelerator.device_index(positions.device.index):
        _select_frame_meta_kernel[(rows, triton.cdiv(hidden_size, block_d))](
            positions,
            positions,
            slots,
            lengths,
            out_positions,
            out_slots,
            out_lengths,
            tokens,
            emb_weight,
            out_embeds,
            int(frame),
            *positions.stride(),
            *slots.stride(),
            *lengths.stride(),
            out_positions.stride(0),
            out_slots.stride(0),
            out_lengths.stride(0),
            emb_stride=emb_weight.stride(0),
            out_emb_stride=out_embeds.stride(0),
            hidden_size=hidden_size,
            block_d=block_d,
            use_cursor=False,
            do_embed=True,
            num_warps=4,
        )


def select_frame_and_embed(
    narrow: CUDANarrowStep,
    frame: int,
    tokens: torch.Tensor,
    emb_weight: torch.Tensor,
) -> bool:
    """Fuse select(frame) + emb_code0(tokens) -> inputs_embeds into 1 Triton kernel (0-ULP)."""
    if (
        not narrow.positions.is_cuda
        or torch.version.hip is not None
        or not tokens.is_cuda
        or not tokens.is_contiguous()
        or tokens.ndim != 1
        or int(tokens.shape[0]) != narrow.rows
        or not emb_weight.is_cuda
        or emb_weight.ndim != 2
        or emb_weight.stride(1) != 1
        or emb_weight.dtype != narrow.inputs_embeds.dtype
        or int(emb_weight.shape[1]) != int(narrow.inputs_embeds.shape[1])
        or narrow.inputs_embeds.stride(1) != 1
    ):
        return False
    bindings = narrow._unique_step_bindings
    if bindings is not None and len(bindings) == 1:
        _, metadata, slots, lengths = bindings[0]
        _select_frame_and_embed_group(
            frame,
            (narrow.step_positions, slots, lengths),
            (narrow.positions, metadata.slot_mapping, metadata.seq_lens),
            tokens,
            emb_weight,
            narrow.inputs_embeds,
        )
        return True
    return False

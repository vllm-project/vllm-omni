# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted from Vidu S3 (transformer/triton_ops/rope.py).
# ruff: noqa: N803  # Triton kernel arguments keep the math names X, M, K, BLOCK_*
"""GPU RoPE tables and split-half rotations for video, audio and segment IDs."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple

import torch
from torch import Tensor
from vllm.triton_utils import tl, triton
from vllm.triton_utils import tldevice as libdevice

from vllm_omni.platforms import current_omni_platform

from ..utils import ascend_stage_parallel, is_gpu_device, is_gpu_tensor


class RotaryPhases(NamedTuple):
    cos: Tensor
    sin: Tensor
    widths: tuple[int, ...]


@triton.jit
def _build_phases(
    COS,
    SIN,
    START,
    GRID_F,
    GRID_H,
    GRID_W,
    TOKENS: tl.constexpr,
    NUM_GRIDS: tl.constexpr,
    NUM_WIDTHS: tl.constexpr,
    W0: tl.constexpr,
    W1: tl.constexpr,
    W2: tl.constexpr,
    MODE: tl.constexpr,
    PINNED: tl.constexpr,
    INVERSE_TIME: tl.constexpr,
    LOG_BASE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tl.static_assert((MODE == "exp2") or ((MODE == "pow") or (MODE == "exp")))
    rotary_width: tl.constexpr = W0 if NUM_WIDTHS == 1 else (W0 + W1 + W2)
    half_width: tl.constexpr = rotary_width // 2
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    token, pair = offsets // half_width, offsets % half_width
    if NUM_WIDTHS == 3:
        first = pair < W0 // 2
        second = pair < (W0 + W1) // 2
        local_pair = tl.where(
            first,
            pair,
            tl.where(second, pair - W0 // 2, pair - (W0 + W1) // 2),
        )
        inverse_width = tl.where(first, 1.0 / W0, tl.where(second, 1.0 / W1, 1.0 / W2))
    else:
        local_pair = pair
        inverse_width = 1.0 / W0

    if NUM_GRIDS > 0:
        time = tl.full((BLOCK,), 0, tl.int64)
        y = tl.full((BLOCK,), 0, tl.int64)
        x = tl.full((BLOCK,), 0, tl.int64)
        offset = tl.full((BLOCK,), 0, tl.int64)
        frame_start = tl.full((BLOCK,), START, tl.int64)
        for i in tl.static_range(NUM_GRIDS):
            frames = tl.load(GRID_F + i).to(tl.int64)
            height = tl.load(GRID_H + i).to(tl.int64)
            width = tl.load(GRID_W + i).to(tl.int64)
            hw = height * width
            span = frames * hw
            local = token - offset
            inside = (local >= 0) & (local < span)
            if not PINNED:
                time = tl.where(inside, local // hw + frame_start, time)
            y = tl.where(inside, (local // width) % height, y)
            x = tl.where(inside, local % width, x)
            offset += span
            frame_start += frames
        position = tl.where(first, time, tl.where(second, y, x)).to(tl.float32)
    else:
        position = (token + START).to(tl.float32) * INVERSE_TIME

    index = local_pair.to(tl.float32)
    if MODE == "exp2":
        frequency = libdevice.exp2((-16.0 * index) * inverse_width)
    elif MODE == "pow":
        exponent = (2.0 * index) * inverse_width
        frequency = tl.div_rn(1.0, libdevice.pow(256.0, exponent))
    else:
        exponent = (-2.0 * index) * inverse_width
        frequency = libdevice.exp(exponent * LOG_BASE)
    angle = position * frequency
    tl.store(COS + offsets, libdevice.cos(angle), offsets < TOKENS * half_width)
    tl.store(SIN + offsets, libdevice.sin(angle), offsets < TOKENS * half_width)


@triton.jit
def _rotate(
    X,
    COS,
    SIN,
    OUTPUT,
    BIAS,
    NUMEL: tl.constexpr,
    TOKENS: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    XS0,
    XS1,
    XS2,
    XSL,
    CS0,
    CS1,
    SS0,
    SS1,
    NUM_WIDTHS: tl.constexpr,
    W0: tl.constexpr,
    W1: tl.constexpr,
    W2: tl.constexpr,
    TOKEN_MAJOR: tl.constexpr,
    BROADCAST: tl.constexpr,
    FUSED: tl.constexpr,
    LOW_PRECISION: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    channel, row = offsets % DIM, offsets // DIM
    if TOKEN_MAJOR:
        token, head = row // HEADS, row % HEADS
        base = token.to(tl.int64) * XS0 + head.to(tl.int64) * XS1
    else:
        token = row % TOKENS
        head = (row // TOKENS) % HEADS
        batch = row // (TOKENS * HEADS)
        base = batch.to(tl.int64) * XS0 + head.to(tl.int64) * XS1 + token.to(tl.int64) * XS2

    if NUM_WIDTHS == 3:
        first_axis = channel < W0
        second_axis = channel < W0 + W1
        axis_start = tl.where(first_axis, 0, tl.where(second_axis, W0, W0 + W1))
        width = tl.where(first_axis, W0, tl.where(second_axis, W1, W2))
    else:
        axis_start = 0
        width = W0
    local = channel - axis_start
    first_half = local < width // 2
    rotary_width: tl.constexpr = W0 if NUM_WIDTHS == 1 else (W0 + W1 + W2)
    rotating = channel < rotary_width
    partner = tl.where(first_half, channel + width // 2, channel - width // 2)
    partner = tl.where(rotating, partner, channel)
    valid = offsets < NUMEL
    own = tl.load(X + base + channel * XSL, valid, other=0).to(tl.float32)
    other = tl.load(X + base + partner * XSL, valid & rotating, other=0).to(tl.float32)
    table_row = tl.full((BLOCK,), 0, tl.int32) if BROADCAST else token
    table_column = axis_start // 2 + local % (width // 2)
    cosine = tl.load(
        COS + table_row.to(tl.int64) * CS0 + table_column * CS1,
        valid & rotating,
        other=1,
    ).to(tl.float32)
    sine = tl.load(
        SIN + table_row.to(tl.int64) * SS0 + table_column * SS1,
        valid & rotating,
        other=0,
    ).to(tl.float32)
    signed_other = tl.where(first_half, -other, other)
    if LOW_PRECISION:
        cosine_term, sine_term = own * cosine, signed_other * sine
        if X.dtype.element_ty != tl.float32:
            cosine_term = cosine_term.to(X.dtype.element_ty).to(tl.float32)
            sine_term = sine_term.to(X.dtype.element_ty).to(tl.float32)
        value = cosine_term + sine_term
        if X.dtype.element_ty != tl.float32:
            value = value.to(X.dtype.element_ty).to(tl.float32)
    elif FUSED:
        value = tl.fma(own, cosine, signed_other * sine)
    else:
        value = own * cosine + signed_other * sine
    result = tl.where(rotating, value, own).to(OUTPUT.dtype.element_ty)
    if HAS_BIAS:
        result = result + tl.load(BIAS + channel, valid, other=0).to(OUTPUT.dtype.element_ty)
    tl.store(OUTPUT + offsets, result, valid)


def video_rotary(
    grids: Sequence[tuple[int, int, int]],
    start: int,
    head_dim: int,
    device: torch.device,
    *,
    mode: str,
    pinned: bool = False,
) -> RotaryPhases:
    """Build all T/H/W tables in one launch, in frame/row/column raster order."""
    if device.type != "npu" and not is_gpu_device(device):
        raise ValueError("RoPE requires a GPU device or an Ascend NPU device")
    if head_dim <= 0 or head_dim % 16:
        raise ValueError("Video RoPE requires a positive head dimension divisible by 16")
    grids = tuple(tuple(g) for g in grids)
    tokens = sum(f * h * w for f, h, w in grids)
    widths = (head_dim // 4, 3 * head_dim // 8, 3 * head_dim // 8)
    if device.type == "npu":
        cosine, sine = _video_rotary_torch(grids, start, widths, device, mode=mode, pinned=pinned)
        return RotaryPhases(cosine, sine, widths)
    cosine = torch.empty((tokens, head_dim // 2), device=device, dtype=torch.float32)
    sine = torch.empty_like(cosine)
    if tokens:
        grid_tensor = torch.tensor(grids, device=device, dtype=torch.int64)
        grid_f = grid_tensor[:, 0].contiguous()
        grid_h = grid_tensor[:, 1].contiguous()
        grid_w = grid_tensor[:, 2].contiguous()
        with current_omni_platform.device(device):
            _build_phases[(triton.cdiv(cosine.numel(), 256),)](
                cosine,
                sine,
                start,
                grid_f,
                grid_h,
                grid_w,
                tokens,
                len(grids),
                3,
                widths[0],
                widths[1],
                widths[2],
                mode,
                pinned,
                1.0,
                math.log(256),
                256,
                num_warps=4,
                enable_fp_fusion=False,
            )
    return RotaryPhases(cosine, sine, widths)


def temporal_rotary(
    start: int,
    length: int,
    dim: int,
    device: torch.device,
    *,
    mode: str,
    interpolation: float = 1.0,
    dtype: torch.dtype = torch.float32,
) -> RotaryPhases:
    """Build an audio interval or a one-row full-head segment table."""
    if device.type != "npu" and not is_gpu_device(device):
        raise ValueError("RoPE requires a GPU device or an Ascend NPU device")
    if dim <= 0 or dim % 2:
        raise ValueError("Temporal RoPE requires a positive even width")
    if device.type == "npu":
        position = torch.arange(start, start + length, device=device, dtype=torch.float32) / interpolation
        angle = position[:, None] * _rotary_frequency(dim, device, mode)[None, :]
        return RotaryPhases(angle.cos().to(dtype), angle.sin().to(dtype), (dim,))
    cosine = torch.empty((length, dim // 2), device=device, dtype=dtype)
    sine = torch.empty_like(cosine)
    if length:
        with current_omni_platform.device(device):
            _build_phases[(triton.cdiv(cosine.numel(), 256),)](
                cosine,
                sine,
                start,
                cosine,
                cosine,
                cosine,
                length,
                0,
                1,
                dim,
                0,
                0,
                mode,
                False,
                1.0 / interpolation,
                math.log(256),
                256,
                num_warps=4,
                enable_fp_fusion=False,
            )
    return RotaryPhases(cosine, sine, (dim,))


def apply_rotary(
    x: Tensor,
    phases: RotaryPhases,
    *,
    fused: bool = False,
    low_precision: bool = False,
    output_dtype: torch.dtype | None = None,
    add_bias: Tensor | None = None,
    out: Tensor | None = None,
) -> Tensor:
    """Rotate [T,H,D] or [B,H,T,D], retaining arbitrary input strides and tail channels.

    When *add_bias* is supplied (1D ``[D]`` on the same device), it is added in the
    output dtype after rotation. When *out* is supplied (contiguous buffer matching
    shape, device, and output dtype), results are written into it; aliasing *x* is
    executed directly in-place only when ``x`` is contiguous and each row fits within
    one Triton block (``BLOCK % D == 0``), falling back to a temporary buffer otherwise.
    """
    if (x.device.type != "npu" and not is_gpu_tensor(x)) or x.ndim not in (3, 4):
        raise ValueError("RoPE requires an accelerator tensor shaped [T,H,D] or [B,H,T,D]")
    tokens = x.shape[0] if x.ndim == 3 else x.shape[2]
    cosine, sine, widths = phases
    if (
        cosine.ndim != 2
        or cosine.shape != sine.shape
        or cosine.shape[0] not in (1, tokens)
        or cosine.shape[1] != sum(widths) // 2
        or sum(widths) > x.shape[-1]
    ):
        raise ValueError("RoPE table shape does not match the token and head dimensions")
    if cosine.device != x.device or sine.device != x.device:
        raise ValueError("RoPE tables and input must share a device")
    target_dtype = output_dtype or x.dtype
    if add_bias is not None:
        if add_bias.ndim != 1 or add_bias.shape[0] != x.shape[-1] or add_bias.device != x.device:
            raise ValueError("add_bias must be a 1D tensor matching head_dim on the same device")
        add_bias = add_bias.contiguous()
    if out is not None:
        if out.shape != x.shape or out.device != x.device or out.dtype != target_dtype or not out.is_contiguous():
            raise ValueError("out must be a contiguous tensor matching x shape, device, and output dtype")
    if x.device.type == "npu":
        from vllm_omni.platforms.npu.models import vidu_s3

        if (
            ascend_stage_parallel(x.device)
            and not fused
            and not low_precision
            and target_dtype == torch.bfloat16
            and x.dtype in (torch.float32, torch.bfloat16)
            and x.shape[-1] == 128
            and x.stride(-1) == cosine.stride(-1) == sine.stride(-1) == 1
            and widths == (32, 48, 48)
            and cosine.shape[0] == tokens
            and tokens > 0
            and (x.ndim == 3 or x.shape[0] == 1)
        ):
            from vllm_omni.platforms.npu.models.vidu_s3_rotary import video_rotary_bf16

            if x.ndim == 3:
                result = video_rotary_bf16(x.transpose(0, 1).unsqueeze(0), cosine, sine)[0].transpose(0, 1)
            else:
                result = video_rotary_bf16(x, cosine, sine)
        else:
            result = vidu_s3.apply_grouped_rotary(
                x, cosine, sine, widths, fused=fused, low_precision=low_precision, dtype=target_dtype
            )
        if add_bias is not None:
            result = result + add_bias.to(target_dtype)
        if out is not None:
            out.copy_(result)
            return out
        return result
    block_size = 256
    aliases_input = out is not None and out.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
    safe_inplace = (
        aliases_input
        and out.data_ptr() == x.data_ptr()
        and x.element_size() == out.element_size()
        and x.is_contiguous()
        and x.shape[-1] > 0
        and x.shape[-1] <= block_size
        and block_size % x.shape[-1] == 0
    )
    if out is not None and (not aliases_input or safe_inplace):
        output = out
    else:
        output = torch.empty(x.shape, device=x.device, dtype=target_dtype)
    if x.numel():
        xs = x.stride()
        cs = cosine.stride()
        ss = sine.stride()
        w0 = widths[0]
        w1 = widths[1] if len(widths) == 3 else 0
        w2 = widths[2] if len(widths) == 3 else 0
        bias_ptr = add_bias if add_bias is not None else output
        with current_omni_platform.device(x.device):
            _rotate[(triton.cdiv(x.numel(), block_size),)](
                x,
                cosine,
                sine,
                output,
                bias_ptr,
                x.numel(),
                tokens,
                x.shape[1],
                x.shape[-1],
                xs[0],
                xs[1],
                xs[2] if x.ndim == 4 else 0,
                xs[-1],
                cs[0],
                cs[1],
                ss[0],
                ss[1],
                len(widths),
                w0,
                w1,
                w2,
                x.ndim == 3,
                cosine.shape[0] == 1,
                fused,
                low_precision,
                add_bias is not None,
                block_size,
                num_warps=4,
                enable_fp_fusion=False,
            )
    if out is not None and output is not out:
        out.copy_(output)
        return out
    return output


def _rotary_frequency(width: int, device: torch.device, mode: str) -> Tensor:
    exponent = torch.arange(width // 2, device=device, dtype=torch.float32) * (-2.0 / width)
    if mode == "exp2":
        return torch.exp2(exponent * 8.0)
    if mode == "pow":
        return torch.pow(256.0, -exponent).reciprocal()
    if mode == "exp":
        return torch.exp(exponent * math.log(256.0))
    raise ValueError(f"Unknown rotary frequency mode: {mode}")


def _video_rotary_torch(
    grids: Sequence[tuple[int, int, int]],
    start: int,
    widths: tuple[int, ...],
    device: torch.device,
    *,
    mode: str,
    pinned: bool,
) -> tuple[Tensor, Tensor]:
    tables = []
    frequencies = [_rotary_frequency(width, device, mode) for width in widths]
    for frames, height, width in grids:
        time = torch.arange(start, start + frames, dtype=torch.float32, device=device)
        if pinned:
            time.zero_()
        y = torch.arange(height, dtype=torch.float32, device=device)
        x = torch.arange(width, dtype=torch.float32, device=device)
        time_angle = (time[:, None] * frequencies[0])[..., None, None, :]
        y_angle = (y[:, None] * frequencies[1])[None, :, None, :]
        x_angle = (x[:, None] * frequencies[2])[None, None, :, :]
        axes = (time_angle, y_angle, x_angle)
        tables.append(torch.cat([axis.expand(frames, height, width, -1) for axis in axes], dim=-1).flatten(0, 2))
        start += frames
    angle = torch.cat(tables) if tables else torch.empty((0, sum(widths) // 2), device=device)
    return angle.cos(), angle.sin()

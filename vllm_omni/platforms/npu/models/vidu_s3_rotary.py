# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Video RoPE for Vidu's 128-channel Ascend attention heads."""

from functools import cache

import torch
from vllm.triton_utils import tl, triton

from vllm_omni.platforms import current_omni_platform

_DEFAULT_TOKEN_BLOCK = 32
_DEFAULT_MAX_PROGRAMS = 40


@cache
def _device_vector_cores(device_index: int) -> int:
    try:
        props = triton.runtime.driver.active.utils.get_device_properties(device_index)
        if isinstance(props, dict):
            vector_cores = props.get("num_vectorcore")
            if isinstance(vector_cores, int) and vector_cores > 0:
                return vector_cores
            ai_cores = props.get("num_aicore")
            if isinstance(ai_cores, int) and ai_cores > 0:
                return ai_cores * 2
    except (AttributeError, KeyError, OSError, RuntimeError, TypeError, ValueError):
        pass
    try:
        npu_props = torch.npu.get_device_properties(device_index)
        cube_cores = getattr(npu_props, "cube_core_num", None)
        if isinstance(cube_cores, int) and cube_cores > 0:
            return cube_cores * 2
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        pass
    return _DEFAULT_MAX_PROGRAMS


def _max_video_rotary_programs(device: torch.device) -> int:
    index = device.index
    if index is None:
        try:
            index = int(torch.npu.current_device())
        except (AttributeError, RuntimeError, TypeError, ValueError):
            return _DEFAULT_MAX_PROGRAMS
    return _device_vector_cores(index)


@triton.jit
def _rotate_band(
    x,
    cos,
    sin,
    output,
    token,
    batch_head,
    tokens,
    xh,
    xt,
    cos_stride,
    sin_stride,
    start: tl.constexpr,
    half: tl.constexpr,
    padded_half: tl.constexpr,
):
    token = token.to(tl.int64)
    batch_head = batch_head.to(tl.int64)
    d = tl.arange(0, padded_half).to(tl.int64)
    mask = (token[:, None] < tokens) & (d[None, :] < half)
    source = batch_head * xh + token[:, None] * xt + start + d[None, :]
    target = (batch_head * tokens + token[:, None]) * 128 + start + d[None, :]
    phase = start // 2 + d[None, :]
    left = tl.load(x + source, mask, 0).to(tl.float32)
    right = tl.load(x + source + half, mask, 0).to(tl.float32)
    c = tl.load(cos + token[:, None] * cos_stride + phase, mask, 0).to(tl.float32)
    s = tl.load(sin + token[:, None] * sin_stride + phase, mask, 0).to(tl.float32)
    tl.store(output + target, left * c - right * s, mask)
    tl.store(output + target + half, right * c + left * s, mask)


@triton.jit
def _video_rotary(
    x,
    cos,
    sin,
    output,
    tokens,
    heads,
    xh,
    xt,
    cs,
    ss,
    block: tl.constexpr,
    tiles,
):
    for tile in range(tl.program_id(0), heads * tiles, tl.num_programs(0)):
        head = tile // tiles
        token = (tile % tiles).to(tl.int64) * block + tl.arange(0, block)
        _rotate_band(x, cos, sin, output, token, head, tokens, xh, xt, cs, ss, 0, 16, 16)
        _rotate_band(x, cos, sin, output, token, head, tokens, xh, xt, cs, ss, 32, 24, 32)
        _rotate_band(x, cos, sin, output, token, head, tokens, xh, xt, cs, ss, 80, 24, 32)


def video_rotary_bf16(x: torch.Tensor, cosine: torch.Tensor, sine: torch.Tensor) -> torch.Tensor:
    """Rotate independent 32/48/48 bands into the kernel's contiguous BNSD layout."""
    if (
        x.ndim != 4
        or x.shape[0] != 1
        or x.shape[-1] != 128
        or x.dtype not in (torch.float32, torch.bfloat16)
        or x.stride(-1) != 1
    ):
        raise ValueError("Expected a single FP32 or BF16 BNSD batch with 128 channels per head")
    _, heads, tokens, _ = x.shape
    if cosine.shape != (tokens, 64) or sine.shape != cosine.shape:
        raise ValueError("Expected two [tokens, 64] RoPE tables")
    if cosine.device != x.device or sine.device != x.device:
        raise ValueError("RoPE tables and input must share a device")
    if cosine.stride(-1) != 1 or sine.stride(-1) != 1:
        raise ValueError("Expected contiguous RoPE phase channels")
    out = torch.empty(x.shape, device=x.device, dtype=torch.bfloat16)
    if not tokens or not heads:
        return out
    block = _DEFAULT_TOKEN_BLOCK
    tiles = triton.cdiv(tokens, block)
    max_programs = _max_video_rotary_programs(x.device)
    with current_omni_platform.device(x.device):
        _video_rotary[(min(heads * tiles, max_programs),)](
            x,
            cosine,
            sine,
            out,
            tokens,
            heads,
            x.stride(1),
            x.stride(2),
            cosine.stride(0),
            sine.stride(0),
            block,
            tiles,
            enable_fp_fusion=False,
        )
    return out

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""MindIE-SD and Triton-Ascend dispatch for MAGI-2 TurboVAE."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch.utils._python_dispatch import _get_current_dispatch_mode
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_omni.platforms.npu import is_a5

_ACT_CODES = {type(None): 0, nn.SiLU: 1, nn.ReLU: 2}
_PLAIN_NPU_FORMATS = frozenset({0, 2, 30})
_MAX_GRID = 65535

_HAS_ASCEND_TRITON: bool | None = None
_VECTOR_CORES_CACHE: dict[int, int] = {}
_WARMED_SPECS: set[tuple] = set()


def _has_ascend_triton() -> bool:
    global _HAS_ASCEND_TRITON
    if _HAS_ASCEND_TRITON is not None:
        return _HAS_ASCEND_TRITON
    if not HAS_TRITON:
        _HAS_ASCEND_TRITON = False
        return False
    backends = getattr(getattr(triton, "backends", None), "backends", {})
    if "ascend" in backends or "npu" in backends:
        _HAS_ASCEND_TRITON = True
        return True
    try:
        _HAS_ASCEND_TRITON = triton.runtime.driver.active.get_current_target().backend in ("npu", "ascend")
    except Exception:
        _HAS_ASCEND_TRITON = False
    return _HAS_ASCEND_TRITON


def _npu_device_index(device: torch.device) -> int:
    if device.index is not None:
        return device.index
    return torch.accelerator.current_device_index()


def _get_vector_cores(device: torch.device) -> int:
    dev_idx = _npu_device_index(device)
    cached = _VECTOR_CORES_CACHE.get(dev_idx)
    if cached is not None:
        return cached
    n_vc = 0
    try:
        props = triton.runtime.driver.active.utils.get_device_properties(dev_idx)
        val = int(props.get("num_vectorcore", 0))
        if val > 0:
            n_vc = val
    except Exception:
        n_vc = 0
    if n_vc > 0:
        _VECTOR_CORES_CACHE[dev_idx] = n_vc
        return n_vc
    return 48


def _is_stream_capturing(device: torch.device) -> bool:
    if not hasattr(torch, "npu"):
        return False
    fn = getattr(torch.npu, "is_current_stream_capturing", None)
    if fn is None:
        return False
    with torch.npu.device(_npu_device_index(device)):
        return bool(fn())


def _spec_key(x: torch.Tensor, c: int, block_p: int, act_code: int) -> tuple:
    return (
        _npu_device_index(x.device),
        c,
        block_p,
        act_code,
        x.is_contiguous(),
        x.data_ptr() % 16 == 0,
    )


@triton.jit(do_not_specialize=["num_slices", "stride_slice", "stride_c", "pixels"])
def _npu_channel_rmsnorm_act_kernel(
    x_ptr,
    y_ptr,
    num_slices,
    stride_slice,
    stride_c,
    pixels,
    eps,
    channels: tl.constexpr,
    block_p: tl.constexpr,
    act: tl.constexpr,
):
    """Fused channel RMSNorm + optional activation with UB-bounded [channels, block_p] tiles."""
    pid = tl.program_id(0).to(tl.int64)
    nprogs = tl.num_programs(0).to(tl.int64)
    zero64 = tl.full((), 0, tl.int64)
    num_slices = zero64 + num_slices
    stride_slice = zero64 + stride_slice
    stride_c = zero64 + stride_c
    pixels = zero64 + pixels
    p_blocks = tl.cdiv(pixels, block_p)
    total_tasks = num_slices * p_blocks
    offs_c = tl.arange(0, channels).to(tl.int64)
    offs_p = tl.arange(0, block_p).to(tl.int64)

    task = pid
    while task < total_tasks:
        s = task // p_blocks
        pb = task % p_blocks
        p_idx = pb * block_p + offs_p
        p_mask = p_idx < pixels
        base = s * stride_slice + offs_c[:, None] * stride_c + p_idx[None, :]
        x = tl.load(x_ptr + base, mask=p_mask[None, :], other=0.0).to(tl.float32)
        mean_sq = tl.sum(x * x, axis=0) / channels
        inv = tl.rsqrt(mean_sq + eps)
        out = (x * inv[None, :]).to(tl.bfloat16)
        if act == 1:
            z = out.to(tl.float32)
            out = (z / (1.0 + tl.exp(-z))).to(tl.bfloat16)
        elif act == 2:
            out = tl.where(out < 0.0, 0.0, out).to(tl.bfloat16)
        tl.store(y_ptr + base, out, mask=p_mask[None, :])
        task += nprogs


def _try_triton_rmsnorm_activation(x: torch.Tensor, eps: float, act_code: int) -> torch.Tensor | None:
    if (
        not _has_ascend_triton()
        or not isinstance(eps, (int, float))
        or isinstance(eps, bool)
        or not math.isfinite(eps)
        or eps <= 0
        or type(x) not in (torch.Tensor, torch.nn.Parameter)
        or x.layout != torch.strided
        or x.is_nested
        or x.device.type != "npu"
        or x.dtype != torch.bfloat16
        or x.ndim != 5
        or x.size(1) not in (64, 128, 256, 512)
        or x.numel() == 0
        or x.is_neg()
        or x.is_conj()
        or (torch.is_grad_enabled() and x.requires_grad)
        or torch.compiler.is_compiling()
        or _get_current_dispatch_mode() is not None
        or not (x.is_contiguous() or x.transpose(1, 2).is_contiguous())
    ):
        return None

    import torch_npu

    if int(torch_npu.get_npu_format(x)) not in _PLAIN_NPU_FORMATS:
        return None

    b, c, t, h, w = x.shape
    block_p = max(16, min(128, 8192 // c))
    spec_key = _spec_key(x, c, block_p, act_code)
    capturing = _is_stream_capturing(x.device)
    if capturing and spec_key not in _WARMED_SPECS:
        return None

    if x.is_contiguous():
        out = torch.empty((b, c, t, h, w), dtype=x.dtype, device=x.device)
        num_slices = b
        pixels = t * h * w
        stride_slice = c * pixels
        stride_c = pixels
    else:
        out = torch.empty((b, t, c, h, w), dtype=x.dtype, device=x.device).transpose(1, 2)
        num_slices = b * t
        pixels = h * w
        stride_slice = c * pixels
        stride_c = pixels

    total_tasks = num_slices * triton.cdiv(pixels, block_p)
    grid = (min(_get_vector_cores(x.device), total_tasks, _MAX_GRID),)
    with torch.npu.device(_npu_device_index(x.device)):
        _npu_channel_rmsnorm_act_kernel[grid](
            x,
            out,
            num_slices,
            stride_slice,
            stride_c,
            pixels,
            float(eps),
            channels=c,
            block_p=block_p,
            act=act_code,
        )
    if not capturing:
        _WARMED_SPECS.add(spec_key)
    return out


def try_rmsnorm_activation(x: torch.Tensor, eps: float, activation: nn.Module | None) -> torch.Tensor | None:
    if not is_a5(x.device):
        return None

    act_code = _ACT_CODES.get(type(activation))
    if act_code is None:
        return None

    act = {nn.SiLU: "silu", nn.ReLU: "relu"}.get(type(activation))
    try:
        from mindiesd import channel_rms_norm_act
    except ImportError:
        return _try_triton_rmsnorm_activation(x, eps, act_code)
    result = channel_rms_norm_act(x, eps, act, fused=None)
    return result if result is not None else _try_triton_rmsnorm_activation(x, eps, act_code)

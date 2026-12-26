# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in deepklox conv for the Wan VAE fast path on XPU (``VLLM_OMNI_XPU_DEEPKLOX_CONV3D=1``).

``conv3d`` / ``conv2d`` take ``F.conv3d`` / ``F.conv2d`` arguments. A bf16 call with stride 1, dilation 1, groups 1,
no temporal padding, spatial padding 0 or 1 and a 3x3 spatial kernel (temporal size 3 or 1) that the op supports
goes to ``deepklox.conv3d_cl`` for channels-last inputs, or to ``deepklox.conv3d_cf`` for channels-first inputs
(oneDNN's channels-first summation order). oneDNN picks another order for some small problems (16x32 / 32x32
tiles, Cout 3), and a non-channels-last input to ``conv3d_cl`` (a strided view, or batch > 1) runs oneDNN's
channels-first conv without deepklox. So the first call of each shape and layout on either kernel also runs the
oneDNN conv, and the shape stays on deepklox only if the two are bitwise equal: the lossless level keeps its
bytes, tiled decode included. Only the fused residual epilogue of ``causal_conv3d`` is not checked; the
``channels_last`` level alone uses it, and that level is tolerance-based.
``causal_conv3d`` runs a cached causal conv without assembling ``[zeros | cache | x]``. Every other call runs
``F.conv3d`` / ``F.conv2d`` unchanged. Packed weights are cached on the weight tensor and rebuilt when it changes.
"""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn.functional as F
from vllm.logger import init_logger

logger = init_logger(__name__)

_ENABLED = os.environ.get("VLLM_OMNI_XPU_DEEPKLOX_CONV3D", "0") == "1"
_dk: Any = None
_dkci: Any = None
if _ENABLED:
    try:
        import deepklox
        import deepklox.conv3d_interface

        _dk, _dkci = deepklox, deepklox.conv3d_interface
        if not hasattr(_dk, "conv3d_cl"):
            logger.warning("VLLM_OMNI_XPU_DEEPKLOX_CONV3D=1 but deepklox has no conv3d_cl; using F.conv3d")
            _dk = _dkci = None
    except ImportError:
        logger.warning("VLLM_OMNI_XPU_DEEPKLOX_CONV3D=1 but deepklox is not importable; using F.conv3d")
_PACKED_ATTR = "_deepklox_conv3d_cl_packed"
_PACKED_CF_ATTR = "_deepklox_conv3d_cf_packed"
_SEEN: dict = {}
# Route, shape and layout key -> whether deepklox matched the oneDNN conv bitwise on its first call.
_EXACT: dict = {}


def enabled() -> bool:
    """Whether the dispatcher may route convolutions to deepklox."""
    return _ENABLED and _dk is not None


def _all(v, value) -> bool:
    return all(e == value for e in v) if isinstance(v, (tuple, list)) else v == value


def _packed(weight: torch.Tensor, cf: bool = False) -> torch.Tensor:
    # Cached on the weight tensor itself, so it lives and dies with it.
    # Inference tensors have no version counter and cannot be modified in place outside inference mode.
    key = (weight.data_ptr(), None if weight.is_inference() else weight._version)
    attr = _PACKED_CF_ATTR if cf else _PACKED_ATTR
    hit = getattr(weight, attr, None)
    if hit is None or hit[0] != key:
        w = weight.detach()
        hit = (
            key,
            (_dkci.conv3d_cf_prepare_weight if cf else _dk.conv3d_cl_prepare_weight)(
                w if w.dim() == 5 else w.unsqueeze(2)
            ),
        )
        setattr(weight, attr, hit)
    return hit[1]


def _cf_input(x: torch.Tensor) -> bool:
    """A channels-first activation (contiguous NCDHW with N == 1, or NCHW), routed to the channels-first kernel."""
    return x.is_contiguous() and (x.dim() == 4 or (x.dim() == 5 and x.shape[0] == 1))


def _checked(key, run, reference) -> torch.Tensor | None:
    """``run()`` if deepklox is known (or now verified) bitwise equal to ``reference()`` for ``key``.

    Returns None for a shape that mismatched (the caller falls back). The first call of a shape returns the
    reference output when they differ, so no call ever returns non-oneDNN bytes.
    """
    exact = _EXACT.get(key)
    if exact is False:
        return None
    out = run()
    if exact is None:
        ref = reference()
        exact = _EXACT[key] = torch.equal(out, ref)
        if not exact:
            logger.info("deepklox differs from oneDNN for %s; that shape stays on oneDNN", key)
            return ref
    return out


def _note(x: torch.Tensor, weight: torch.Tensor, used: bool, bias=None, stride=1, padding=0) -> None:
    k = (tuple(x.shape), tuple(weight.shape), used)
    if k not in _SEEN:
        _SEEN[k] = True
        logger.info(
            "deepklox conv3d_cl %s: x %s w %s stride_x %s wdtype %s bias %s padding %s stride %s",
            "used" if used else "fallback",
            tuple(x.shape),
            tuple(weight.shape),
            tuple(x.stride()),
            weight.dtype,
            None if bias is None else bias.dtype,
            padding,
            stride,
        )


def _spatial_pad(padding, dims: int) -> int | None:
    """The op's spatial padding for an ``F.conv{dims}d`` padding argument, or None if it has none."""
    if isinstance(padding, int):
        p = (padding,) * dims
    elif isinstance(padding, (tuple, list)) and len(padding) == dims and all(isinstance(e, int) for e in padding):
        p = tuple(padding)
    else:
        return None
    if dims == 3 and p[0] != 0:
        return None
    if p[-1] != p[-2] or p[-1] not in (0, 1):
        return None
    return p[-1]


def _eligible_cf(x, weight, p, x_prev=None, zero_frames=0) -> bool:
    return (
        _dkci is not None
        and hasattr(_dkci, "conv3d_cf")
        and _dkci.conv3d_cf_supported(x, weight, p, x_prev=x_prev, zero_frames=zero_frames)
    )


def _eligible(x, weight, bias, stride, padding, dilation, groups, dims) -> int | None:
    """The spatial padding to run the call with on deepklox, or None to fall back."""
    if not (
        _dk is not None
        and x.is_xpu
        and x.dtype == torch.bfloat16
        and (bias is None or bias.dtype == torch.bfloat16)
        and groups == 1
        and _all(stride, 1)
        and _all(dilation, 1)
    ):
        return None
    p = _spatial_pad(padding, dims)
    if p is None:
        return None
    if _cf_input(x):
        return p if _eligible_cf(x, weight, p) else None
    if not _dk.conv3d_cl_supported(x, weight, p):
        return None
    return p


def conv3d(x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    if _ENABLED:
        p = _eligible(x, weight, bias, stride, padding, dilation, groups, 3)
        _note(x, weight, p is not None, bias, stride, padding)
        if p is not None:
            cf = _cf_input(x)
            out = _checked(
                ("conv3d", cf, tuple(x.shape), x.stride(), tuple(weight.shape), p, bias is not None),
                (lambda: _dkci.conv3d_cf(x, _packed(weight, cf=True), bias, kd=weight.shape[2], padding=p))
                if cf
                else lambda: _dk.conv3d_cl(
                    x, _packed(weight), bias, kd=weight.shape[2], padding=p, cout=weight.shape[0]
                ),
                lambda: F.conv3d(x, weight, bias, stride, padding, dilation, groups),
            )
            if out is not None:
                return out
    return F.conv3d(x, weight, bias, stride, padding, dilation, groups)


def conv2d(x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    if _ENABLED:
        p = _eligible(x, weight, bias, stride, padding, dilation, groups, 2)
        _note(x, weight, p is not None, bias, stride, padding)
        if p is not None:
            cf = _cf_input(x)
            out = _checked(
                ("conv2d", cf, tuple(x.shape), x.stride(), tuple(weight.shape), p, bias is not None),
                (lambda: _dkci.conv3d_cf(x, _packed(weight, cf=True), bias, kd=1, padding=p))
                if cf
                else lambda: _dk.conv3d_cl(x, _packed(weight), bias, kd=1, padding=p, cout=weight.shape[0]),
                lambda: F.conv2d(x, weight, bias, stride, padding, dilation, groups),
            )
            if out is not None:
                return out
    return F.conv2d(x, weight, bias, stride, padding, dilation, groups)


def module_conv3d(conv: torch.nn.Conv3d, x: torch.Tensor) -> torch.Tensor:
    """``nn.Conv3d.forward(conv, x)`` for a zero-padding-mode conv."""
    if conv.padding_mode != "zeros":
        return torch.nn.Conv3d.forward(conv, x)
    return conv3d(x, conv.weight, conv.bias, conv.stride, conv.padding, conv.dilation, conv.groups)


def _fp32_bias(bias: torch.Tensor | None, extra: torch.Tensor | None) -> torch.Tensor | None:
    if extra is None:
        return bias
    return extra.float() if bias is None else bias.float() + extra.float()


def causal_conv3d(
    conv: torch.nn.Conv3d,
    x: torch.Tensor,
    cache: torch.Tensor | None,
    bias: torch.Tensor | None,
    keep_frames: int,
    residual: torch.Tensor | None = None,
    residual_bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """A zero-padded causal conv on ``[zeros | cache | x]`` without assembling that input, or None to decline.

    ``conv`` pads ``conv._padding = (p, p, p, p, kd - 1, 0)`` itself (Wan ``CausalConv3d``); the cached frames are read
    in place and the missing ones are zeros. With ``residual`` the output is ``conv(x) + bias + residual +
    residual_bias`` rounded once. Returns the output and the next cache (the last ``keep_frames`` frames of
    ``[cache | x]``, a copy).
    """
    if not _ENABLED or _dk is None or not x.is_xpu or x.dtype != torch.bfloat16 or x.dim() != 5:
        return None
    w, pad = conv.weight, tuple(conv._padding)
    kd = w.shape[2]
    if (
        conv.stride != (1, 1, 1)
        or conv.dilation != (1, 1, 1)
        or conv.groups != 1
        or conv.padding != (0, 0, 0)
        or conv.padding_mode != "zeros"
        or len(pad) != 6
        or not (pad[0] == pad[1] == pad[2] == pad[3] and pad[0] in (0, 1))
        or pad[4] != kd - 1
        or pad[5] != 0
    ):
        return None
    tc = 0 if cache is None else cache.shape[2]
    if tc > pad[4] or (cache is not None and cache.dtype != x.dtype):
        return None
    for b in (bias, residual_bias):
        if b is not None and b.dtype not in (torch.bfloat16, torch.float32):
            return None
    cf = _cf_input(x)
    if residual is not None and (
        cf or residual.dtype != x.dtype or not residual.is_contiguous(memory_format=torch.channels_last_3d)
    ):
        return None
    if cf:
        ok = _eligible_cf(x, w, pad[0], x_prev=cache, zero_frames=pad[4] - tc)
    else:
        ok = _dk.conv3d_cl_supported(x, w, pad[0], x_prev=cache, zero_frames=pad[4] - tc)
    _note(x, w, ok, bias, conv.stride, ("causal", pad, tc, residual is not None))
    if not ok:
        return None
    zf = pad[4] - tc
    if residual is not None or residual_bias is not None:  # channels_last level only: tolerance-based, unchecked
        out = _dk.conv3d_cl(
            x,
            _packed(w),
            _fp32_bias(bias, residual_bias),
            kd=kd,
            padding=pad[0],
            cout=w.shape[0],
            x_prev=cache,
            zero_frames=zf,
            residual=residual,
        )
    else:

        def reference() -> torch.Tensor:  # the Wan CausalConv3d formulation: pad [cache | x], then an unpadded conv
            full = x if cache is None else torch.cat([cache, x], dim=2)
            return F.conv3d(F.pad(full, (pad[0], pad[1], pad[2], pad[3], zf, 0)), w, bias)

        out = _checked(
            ("causal", cf, tuple(x.shape), x.stride(), tuple(w.shape), pad[0], tc, zf, bias is not None),
            (lambda: _dkci.conv3d_cf(x, _packed(w, cf=True), bias, kd=kd, padding=pad[0], x_prev=cache, zero_frames=zf))
            if cf
            else lambda: _dk.conv3d_cl(
                x, _packed(w), bias, kd=kd, padding=pad[0], cout=w.shape[0], x_prev=cache, zero_frames=zf
            ),
            reference,
        )
        if out is None:
            return None
    fmt = torch.contiguous_format if cf else torch.channels_last_3d
    keep = min(keep_frames, tc + x.shape[2])
    if keep <= x.shape[2]:
        next_cache = x[:, :, x.shape[2] - keep :].clone(memory_format=fmt)
    else:
        assert cache is not None  # keep > x.shape[2] only with cached frames
        next_cache = torch.cat([cache[:, :, tc - (keep - x.shape[2]) :], x], dim=2).contiguous(memory_format=fmt)
    return out, next_cache

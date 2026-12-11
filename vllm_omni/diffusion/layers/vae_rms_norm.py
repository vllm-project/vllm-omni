# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exact channel-first VAE normalization shared by supported diffusion models.

The reduction stays in ATen. The common epilogue preserves activation-dtype
roundings after divide, scale, gamma and scalar zero bias. Model-specific
channels-last/approximation policy belongs to the caller, not this module.
"""

from collections.abc import Callable

import torch
from torch import nn
from torch.nn import functional as F

from vllm_omni.diffusion.layers import vae_norm_epilogue as rn

_NORM_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

# Process-global, written without a lock: a VAE is driven by one thread per process, and a race would at worst
# repeat a probe or drop a cached verdict, never change a result.
# {(device, dtype, shape, strides): the norm reduction read from the input dtype is bitwise the one over its fp32
# copy}. The reduction kernel depends on device, dtype and layout, never on values, so one probe on random data
# per key decides it.
_FP32_NORM_VERDICTS: dict[tuple, bool] = {}
_MAX_FP32_NORM_VERDICTS = 256
_FP32_NORM_PROBE_SEED = 0


def _fp32_norm_probe(x: torch.Tensor) -> bool | None:
    """Compare both reductions on seeded random data shaped like ``x``; ``None`` if that does not fit in memory."""
    need = 2 * (x.nbytes + 2 * x.numel() * 4)  # random input and its fp32 copy, twice over
    try:
        device_module = torch.get_device_module(x.device)
        free, _ = device_module.mem_get_info(x.device)
        free += device_module.memory_reserved(x.device) - device_module.memory_allocated(x.device)
    except Exception:  # CPU or a backend without memory queries
        free = None
    if free is not None and need > free:
        return None
    try:
        generator = torch.Generator(device=x.device).manual_seed(_FP32_NORM_PROBE_SEED)
        probe = torch.empty_like(x).normal_(generator=generator)
        direct = torch.linalg.vector_norm(probe, dim=1, keepdim=True, dtype=torch.float32)
        upcast = probe.float().norm(2, 1, keepdim=True)  # what F.normalize(x.float(), dim=1) reduces
        return bool(torch.equal(direct.view(torch.int32), upcast.view(torch.int32)))
    except (torch.OutOfMemoryError, RuntimeError) as exc:
        # XPU reports some out-of-memory failures as a Level Zero RuntimeError.
        message = str(exc)
        if isinstance(exc, torch.OutOfMemoryError) or "UR_RESULT_ERROR_OUT_OF" in message:
            return None
        raise


def fp32_channel_norm(x: torch.Tensor, *, probe: bool = False) -> torch.Tensor:
    """The channel norm of ``x`` in fp32, read from ``x`` itself rather than from an fp32 copy.

    Without ``probe`` this is ``vector_norm(x, dim=1, dtype=float32)``, the reduction every caller used before
    the fast path existed; reference forwards keep it so their output does not depend on this module.

    ``probe`` is for the fast-path bindings, whose contract is to be bitwise ``off``: reading the input
    tensor directly is only exact if the backend runs the same reduction as ``F.normalize(x.float(), dim=1)``,
    so the first call per (device, dtype, shape, layout) checks that on random data and otherwise keeps the
    upcast. Under ``torch.compile`` it is always the upcast (the probe cannot be traced).
    """
    if not probe:
        return torch.linalg.vector_norm(x, dim=1, keepdim=True, dtype=torch.float32)
    if torch.compiler.is_compiling():
        # The probe (generator, memory query, host sync) cannot be traced; the reference expression can.
        return x.float().norm(2, 1, keepdim=True)
    key = (x.device, x.dtype, tuple(x.shape), x.stride())
    verdict = _FP32_NORM_VERDICTS.get(key)
    if verdict is None:
        verdict = _fp32_norm_probe(x)
        if verdict is not None:
            _FP32_NORM_VERDICTS[key] = verdict
            if len(_FP32_NORM_VERDICTS) > _MAX_FP32_NORM_VERDICTS:
                del _FP32_NORM_VERDICTS[next(iter(_FP32_NORM_VERDICTS))]
    if verdict:
        return torch.linalg.vector_norm(x, dim=1, keepdim=True, dtype=torch.float32)
    return x.float().norm(2, 1, keepdim=True)


def kernels_allowed(x: torch.Tensor) -> bool:
    """Allow eager CUDA/XPU/MUSA kernels only when autograd and compilation are inactive."""
    return rn.on_kernel_device(x) and not torch.is_grad_enabled() and not torch.compiler.is_compiling()


def _add_channel_bias(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    return x + bias.view(1, -1, *([1] * (x.dim() - 2)))


def _as_rows_x(
    x: torch.Tensor,
) -> tuple[torch.Tensor, Callable[[torch.Tensor], torch.Tensor]] | None:
    """View dense 4D/5D ``x`` as contiguous ``(N, C, S)`` without copying, plus an output restorer."""
    if x.dim() == 5:
        b, c, t, h, w = x.shape
        if x.is_contiguous():
            spatial = t * h * w
            return x.view(b, c, spatial), lambda out: out.view(b, c, t, h, w)
        frame_major = x.permute(0, 2, 1, 3, 4)
        if frame_major.is_contiguous():
            spatial = h * w
            return (
                frame_major.view(b * t, c, spatial),
                lambda out: out.view(b, t, c, h, w).permute(0, 2, 1, 3, 4),
            )
        return None
    if x.dim() == 4 and x.is_contiguous():
        n, c, h, w = x.shape
        spatial = h * w
        return x.view(n, c, spatial), lambda out: out.view(n, c, h, w)
    return None


def _as_rows(
    x: torch.Tensor, denom: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, Callable[[torch.Tensor], torch.Tensor]] | None:
    """View ``x``/``denom`` as contiguous ``(N, C, S)`` / ``(N, 1, S)`` without copying.

    Handles the dense layouts the decoder produces: plain contiguous 4D/5D
    tensors and the frame-major 5D view ``WanResample`` emits
    (``permute(0, 2, 1, 3, 4)`` of a contiguous ``(b, t, c, h, w)`` buffer).
    Returns the two views and a function mapping a kernel output back to
    ``x``'s shape and strides, or ``None`` for any other layout.
    """
    if x.dim() == 5:
        b, c, t, h, w = x.shape
        if x.is_contiguous():
            spatial = t * h * w
            return x.view(b, c, spatial), denom.view(b, 1, spatial), lambda out: out.view(b, c, t, h, w)
        frame_major = x.permute(0, 2, 1, 3, 4)
        denom_frame_major = denom.permute(0, 2, 1, 3, 4)
        if frame_major.is_contiguous() and denom_frame_major.is_contiguous():
            spatial = h * w
            return (
                frame_major.view(b * t, c, spatial),
                denom_frame_major.view(b * t, 1, spatial),
                lambda out: out.view(b, t, c, h, w).permute(0, 2, 1, 3, 4),
            )
        return None
    if x.dim() == 4 and x.is_contiguous():
        n, c, h, w = x.shape
        spatial = h * w
        return x.view(n, c, spatial), denom.view(n, 1, spatial), lambda out: out.view(n, c, h, w)
    return None


def rms_norm_fastpath(
    norm: nn.Module,
    x: torch.Tensor,
    *,
    silu: bool = False,
    bias: torch.Tensor | None = None,
    probe_reduction: bool = False,
) -> torch.Tensor | None:
    """``WanRMS_norm(x + bias)`` (optionally followed by SiLU) with fewer passes, or ``None``.

    ``bias`` is the un-added per-channel bias of the convolution that produced
    ``x``; only the channels-last kernel absorbs it, every other path adds it
    first with ATen's rounding. ``None`` means the caller must run the reference
    forward (autograd, tensor bias, channel-last norm, unsupported dtype,
    gamma/activation dtype mismatch) and is responsible for adding ``bias`` itself.

    ``probe_reduction`` is set by the Wan fast-path bindings, whose output must be bitwise ``off``; see
    :func:`fp32_channel_norm`. A model's own forward leaves it off and keeps the reduction it always used.
    """
    if torch.is_grad_enabled():
        return None
    if not getattr(norm, "channel_first", False):
        return None
    norm_bias = norm.bias
    if not (isinstance(norm_bias, float) and norm_bias == 0.0):
        return None
    gamma = norm.gamma
    if x.dtype not in _NORM_DTYPES or gamma.dtype is not x.dtype:
        return None
    if x.dim() not in (4, 5) or gamma.dim() != x.dim() - 1 or x.numel() == 0:
        return None

    if bias is not None:
        x = _add_channel_bias(x, bias)

    if kernels_allowed(x):
        x_rows_restore = _as_rows_x(x)
        if x_rows_restore is not None:
            x_rows, restore = x_rows_restore
            out = rn.rms_norm_fused(
                x_rows,
                gamma.reshape(-1),
                norm.scale,
                silu=silu,
                probe_upcast=probe_reduction,
            )
            if out is not None:
                return restore(out)

    denom = fp32_channel_norm(x, probe=probe_reduction).clamp_min_(1e-12)

    if kernels_allowed(x):
        rows = _as_rows(x, denom)
        if rows is not None:
            x_rows, denom_rows, restore = rows
            out = rn.rms_norm_scale(x_rows, denom_rows, gamma.reshape(-1), norm.scale, silu=silu)
            if out is not None:
                return restore(out)

    # Exact PyTorch restructuring: the divide computes in fp32 opmath and rounds
    # once on store, exactly like ``(x.float() / denom).to(x.dtype)``; the
    # epilogue is upstream's own expression.
    normalized = torch.empty_like(x)
    torch.div(x, denom, out=normalized)
    out = normalized * norm.scale * gamma + norm_bias
    return F.silu(out) if silu else out

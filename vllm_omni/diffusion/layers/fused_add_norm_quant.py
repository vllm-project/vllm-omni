# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Gated residual add + LayerNorm (+ modulation) + MXFP8 quantization in one pass.

A DiT block runs ``residual = x + y * gate``, then ``LayerNorm(residual) * w + b``
(``w = 1 + scale``, ``b = shift`` for adaptive norms) into an MXFP8 linear, which
quantizes its input. Unfused that is three passes over the [tokens, hidden]
activation (gated add, normalization, quantization); ``fused_add_layernorm_quant``
does it in one kernel (deepklox ``fused_add_layer_norm_quant``) and hands the
linear a ``QuantizedActivation``.
"""

from collections.abc import Callable

import torch
from vllm.logger import init_logger

from vllm_omni.platforms import current_omni_platform

logger = init_logger(__name__)

try:
    from vllm.model_executor.layers.fusion.quant_activation import (
        QuantizedActivation,
        get_input_quant_key,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
except ImportError:  # older vLLM without the fusion contract
    QuantizedActivation = None  # type: ignore[assignment]
    get_input_quant_key = None  # type: ignore[assignment]
    kMxfp8Dynamic = None  # noqa: N816

_MX_GROUP = 32
_K_ALIGN = 128  # the deepklox kernel's row-width requirement


@torch.library.custom_op("vllm_omni::fused_add_layer_norm_mxfp8", mutates_args=("x",))
def _fused_add_layer_norm_mxfp8(
    x: torch.Tensor,
    y: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert _KERNEL is not None
    hidden = x.shape[-1]
    q, s, _ = _KERNEL(x.view(-1, hidden), y.reshape(-1, hidden), gate, weight, bias, eps)
    return q, s


@_fused_add_layer_norm_mxfp8.register_fake
def _(x, y, gate, weight, bias, eps):
    rows = x.numel() // x.shape[-1]
    return (
        x.new_empty((rows, x.shape[-1]), dtype=torch.float8_e4m3fn),
        x.new_empty((rows, x.shape[-1] // _MX_GROUP), dtype=torch.float8_e8m0fnu),
    )


@torch.library.custom_op("vllm_omni::fused_add_layer_norm_mxfp8_2seg", mutates_args=("x",))
def _fused_add_layer_norm_mxfp8_2seg(
    x: torch.Tensor,
    y: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    seg: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run ``_KERNEL`` per non-empty ``[0, seg)`` / ``[seg, rows)`` slice with row 0 / 1 modulation."""
    assert _KERNEL is not None
    hidden = x.shape[-1]
    x2 = x.view(-1, hidden)
    y2 = y.reshape(-1, hidden)
    rows = x2.shape[0]
    qs, ss = [], []
    for i, (lo, hi) in enumerate(((0, seg), (seg, rows))):
        if hi > lo:
            q, s, _ = _KERNEL(x2[lo:hi], y2[lo:hi], gate[i], weight[i], bias[i], eps)
            qs.append(q)
            ss.append(s)
    if len(qs) == 1:
        return qs[0], ss[0]
    return torch.cat(qs), torch.cat(ss)


@_fused_add_layer_norm_mxfp8_2seg.register_fake
def _(x, y, gate, weight, bias, seg, eps):
    rows = x.numel() // x.shape[-1]
    return (
        x.new_empty((rows, x.shape[-1]), dtype=torch.float8_e4m3fn),
        x.new_empty((rows, x.shape[-1] // _MX_GROUP), dtype=torch.float8_e8m0fnu),
    )


def _probe_outputs_ok(
    x: torch.Tensor,
    ref_x: torch.Tensor,
    q: torch.Tensor,
    s: torch.Tensor,
    ref_out: torch.Tensor,
) -> bool:
    rows, hidden = ref_out.shape
    if (
        q.shape != (rows, hidden)
        or q.dtype != torch.float8_e4m3fn
        or not q.is_contiguous()
        or s.shape != (rows, hidden // _MX_GROUP)
        or s.dtype != torch.float8_e8m0fnu
        or not s.is_contiguous()
        or not torch.allclose(x.float(), ref_x.float(), atol=1 / 16, rtol=1 / 64)
    ):
        logger.warning("Disabling fused_add_layer_norm_quant: kernel output or in-place residual contract mismatch")
        return False
    deq = (q.float().view(rows, -1, _MX_GROUP) * s.to(torch.float32).unsqueeze(-1)).view(rows, hidden)
    if not torch.allclose(deq, ref_out, atol=0.5, rtol=0.125):
        logger.warning("Disabling fused_add_layer_norm_quant: quantized activation mismatch")
        return False
    return True


def _probe_add_ln_kernel(
    kernel: Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    device: torch.device | str,
) -> bool:
    """Verify the in-place residual, row-major MXFP8 scale, and two-segment contract of ``kernel``."""
    global _KERNEL
    prev = _KERNEL
    _KERNEL = kernel
    try:
        with torch.no_grad():
            half = _K_ALIGN // 2
            y_row = torch.cat(
                (
                    torch.full((half,), -1.0, dtype=torch.bfloat16, device=device),
                    torch.ones(half, dtype=torch.bfloat16, device=device),
                )
            )
            x1 = torch.ones((1, 2, _K_ALIGN), dtype=torch.bfloat16, device=device)
            y1 = torch.stack((torch.zeros_like(y_row), y_row)).unsqueeze(0).contiguous()
            g1 = torch.full((_K_ALIGN,), 2.0, dtype=torch.bfloat16, device=device)
            w1 = torch.full((_K_ALIGN,), 4.0, dtype=torch.bfloat16, device=device)
            b1 = torch.ones(_K_ALIGN, dtype=torch.bfloat16, device=device)
            q1, s1 = torch.ops.vllm_omni.fused_add_layer_norm_mxfp8(x1, y1, g1, w1, b1, 1e-6)
            ref_x1 = (1.0 + y1 * g1).to(torch.bfloat16)
            ref_o1 = torch.nn.functional.layer_norm(ref_x1.float(), (_K_ALIGN,), w1.float(), b1.float(), 1e-6).view(
                2, _K_ALIGN
            )
            if not _probe_outputs_ok(x1, ref_x1, q1, s1, ref_o1):
                return False

            x2 = torch.ones((1, 3, _K_ALIGN), dtype=torch.bfloat16, device=device)
            y2 = y_row.expand(1, 3, _K_ALIGN).contiguous()
            g2 = torch.tensor([[2.0], [4.0]], dtype=torch.bfloat16, device=device).expand(2, _K_ALIGN).contiguous()
            w2 = torch.tensor([[1.0], [8.0]], dtype=torch.bfloat16, device=device).expand(2, _K_ALIGN).contiguous()
            b2 = torch.tensor([[0.0], [4.0]], dtype=torch.bfloat16, device=device).expand(2, _K_ALIGN).contiguous()
            q2, s2 = torch.ops.vllm_omni.fused_add_layer_norm_mxfp8_2seg(x2, y2, g2, w2, b2, 1, 1e-6)
            row_idx = torch.tensor([0, 1, 1], device=device)
            ref_x2 = (1.0 + y2 * g2[row_idx].unsqueeze(0)).to(torch.bfloat16)
            norm2 = torch.nn.functional.layer_norm(ref_x2.float(), (_K_ALIGN,), None, None, 1e-6)
            ref_o2 = (norm2 * w2[row_idx].float().unsqueeze(0) + b2[row_idx].float().unsqueeze(0)).view(3, _K_ALIGN)
            return _probe_outputs_ok(x2, ref_x2, q2, s2, ref_o2)
    except (RuntimeError, TypeError, ValueError, IndexError) as exc:
        logger.warning("Disabling fused_add_layer_norm_quant after probe failure: %s", exc)
        return False
    finally:
        _KERNEL = prev


def _deepklox_kernel() -> Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None:
    if not current_omni_platform.is_xpu():
        return None
    try:
        import deepklox._C as _DK
    except ImportError:
        return None
    fn = getattr(_DK, "fused_add_layer_norm_quant", None)
    if fn is None or not torch.xpu.is_available():
        return None
    return fn


_KERNEL = _deepklox_kernel()
_FUSED_ADD_LN_MXFP8 = _KERNEL is not None
_ADD_LN_PROBED = False
_PROBE_DEVICE = "xpu" if current_omni_platform.is_xpu() else "cpu"


def _ensure_add_ln_mxfp8() -> bool:
    global _FUSED_ADD_LN_MXFP8, _ADD_LN_PROBED
    if not _FUSED_ADD_LN_MXFP8 or _KERNEL is None:
        return False
    if not _ADD_LN_PROBED:
        if torch.compiler.is_compiling():
            return False
        _ADD_LN_PROBED = True
        if not _probe_add_ln_kernel(_KERNEL, _PROBE_DEVICE):
            _FUSED_ADD_LN_MXFP8 = False
    return _FUSED_ADD_LN_MXFP8


def _as_row_vector(t: torch.Tensor | None, hidden: int, like: torch.Tensor, fill: float) -> torch.Tensor | None:
    """[hidden] view of a broadcast modulation vector; None if it is not one."""
    if t is None:
        return torch.full((hidden,), fill, dtype=like.dtype, device=like.device)
    if t.numel() != hidden:
        return None
    t = t.reshape(hidden)
    if t.dtype != like.dtype:
        t = t.to(like.dtype)
    return t.contiguous()


def has_fused_add_layernorm_consumer(next_linear: torch.nn.Module) -> bool:
    """Whether the fused add + LayerNorm + MXFP8 kernel is installed and ``next_linear`` takes MXFP8 input."""
    return (
        get_input_quant_key is not None and get_input_quant_key(next_linear) == kMxfp8Dynamic and _ensure_add_ln_mxfp8()
    )


def can_fuse_add_layernorm_quant(
    next_linear: torch.nn.Module,
    x: torch.Tensor,
    *modulation: torch.Tensor | None,
) -> bool:
    """Whether ``fused_add_layernorm_quant`` will take the fused path.

    Callers that must copy ``x`` before the in-place residual update check this
    first so the unfused path pays no copy.
    """
    if (
        not has_fused_add_layernorm_consumer(next_linear)
        or x.device.type != _PROBE_DEVICE
        or x.dtype not in (torch.bfloat16, torch.float16)
        or x.dim() < 2
        or x.shape[-1] % _K_ALIGN != 0
        or not x.is_contiguous()
    ):
        return False
    hidden = x.shape[-1]
    # Per-batch modulation (batch > 1 with distinct vectors) is not a [hidden]
    # row vector; the kernel takes one weight/bias/gate vector per call.
    return all(m is None or m.numel() == hidden for m in modulation)


_logged_active: set[str] = set()


def _log_active_once(what: str, next_linear: torch.nn.Module) -> None:
    """Log the first eager use of a fused path; a no-op while Dynamo traces the block."""
    if torch.compiler.is_compiling() or what in _logged_active:
        return
    _logged_active.add(what)
    logger.info("%s active for %s", what, type(next_linear).__name__)


def fused_add_layernorm_quant(
    next_linear: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    gate: torch.Tensor | None,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    eps: float,
) -> "tuple[torch.Tensor, QuantizedActivation]":
    """``x += y * gate``; return ``(x, LayerNorm(x) * weight + bias)`` quantized for ``next_linear``.

    ``x`` is updated in place and returned as the residual stream, so pass a
    tensor the caller owns. ``gate``/``weight``/``bias`` are [hidden] vectors
    (or broadcastable to one); None means 1, 1 and 0. Only valid when
    ``can_fuse_add_layernorm_quant`` returned True for the same arguments.
    """
    hidden = x.shape[-1]
    if not y.is_contiguous():
        y = y.contiguous()
    gate_v = _as_row_vector(gate, hidden, x, 1.0)
    weight_v = _as_row_vector(weight, hidden, x, 1.0)
    bias_v = _as_row_vector(bias, hidden, x, 0.0)
    _log_active_once("fused residual add + LayerNorm + MXFP8 activation quantization", next_linear)
    q, scales = torch.ops.vllm_omni.fused_add_layer_norm_mxfp8(x, y, gate_v, weight_v, bias_v, eps)
    if getattr(next_linear, "mxfp8_block_major_a_scale", False):
        # The SYCL-TLA GEMM reads [K/32, M] storage directly and would otherwise
        # transpose-copy the row-major scales itself.
        scales = scales.t().contiguous().t()
    return x, QuantizedActivation(
        data=q,
        scale=scales,
        orig_dtype=x.dtype,
        orig_shape=x.shape,
        quant_key=kMxfp8Dynamic,
    )


def _as_segment_rows(t: torch.Tensor | None, hidden: int, like: torch.Tensor, fill: float) -> torch.Tensor | None:
    """[2, hidden] per-segment rows of a modulation tensor; None if it is neither one shared
    [hidden] vector nor one [hidden] vector per segment."""
    if t is None:
        return torch.full((2, hidden), fill, dtype=like.dtype, device=like.device)
    if t.numel() == hidden:
        t = t.reshape(1, hidden).expand(2, hidden)
    elif t.numel() == 2 * hidden:
        t = t.reshape(2, hidden)
    else:
        return None
    if t.dtype != like.dtype:
        t = t.to(like.dtype)
    return t.contiguous()


def can_fuse_add_layernorm_quant_2seg(
    next_linear: torch.nn.Module,
    x: torch.Tensor,
    *modulation: torch.Tensor | None,
) -> bool:
    """Whether ``fused_add_layernorm_quant_2seg`` will take the fused path.

    ``x`` is one sequence ([1, tokens, hidden]); each modulation tensor is one [hidden]
    vector or one per segment ([..., 2, hidden] with 2 * hidden elements).
    """
    if not can_fuse_add_layernorm_quant(next_linear, x) or x.dim() != 3 or x.shape[0] != 1:
        return False
    hidden = x.shape[-1]
    return all(m is None or m.numel() in (hidden, 2 * hidden) for m in modulation)


def fused_add_layernorm_quant_2seg(
    next_linear: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    gate: torch.Tensor | None,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    seg: int,
    eps: float,
) -> "tuple[torch.Tensor, QuantizedActivation]":
    """``fused_add_layernorm_quant`` with separate modulation for tokens ``[0, seg)`` and ``[seg, end)``.

    ``gate``/``weight``/``bias`` hold the two segments' vectors ([..., 2, hidden]) or one
    vector shared by both; None means 1, 1 and 0. ``x`` is updated in place. Only valid when
    ``can_fuse_add_layernorm_quant_2seg`` returned True for the same arguments.
    """
    hidden = x.shape[-1]
    if not y.is_contiguous():
        y = y.contiguous()
    gate_v = _as_segment_rows(gate, hidden, x, 1.0)
    weight_v = _as_segment_rows(weight, hidden, x, 1.0)
    bias_v = _as_segment_rows(bias, hidden, x, 0.0)
    _log_active_once("fused two-segment residual add + LayerNorm + MXFP8 activation quantization", next_linear)
    q, scales = torch.ops.vllm_omni.fused_add_layer_norm_mxfp8_2seg(x, y, gate_v, weight_v, bias_v, seg, eps)
    if getattr(next_linear, "mxfp8_block_major_a_scale", False):
        scales = scales.t().contiguous().t()
    return x, QuantizedActivation(
        data=q,
        scale=scales,
        orig_dtype=x.dtype,
        orig_shape=x.shape,
        quant_key=kMxfp8Dynamic,
    )


def _xpu_layernorm_quant_available() -> bool:
    if not current_omni_platform.is_xpu():
        return False
    try:
        import vllm_xpu_kernels._C  # noqa: F401
    except ImportError:
        return False
    # layer_norm(Tensor! result, Tensor input, Tensor? weight, Tensor? bias, float epsilon), in _C.
    return hasattr(torch.ops._C, "layer_norm") and hasattr(torch.ops._C, "per_token_group_fp8_quant")


_LN_MXFP8 = _xpu_layernorm_quant_available()


def can_fuse_layernorm_quant(
    next_linear: torch.nn.Module,
    x: torch.Tensor,
    *modulation: torch.Tensor | None,
) -> bool:
    """Whether ``fused_layernorm_quant`` will take the kernel path."""
    if (
        not _LN_MXFP8
        or x.device.type != "xpu"
        or get_input_quant_key is None
        or get_input_quant_key(next_linear) != kMxfp8Dynamic
        or x.dtype not in (torch.bfloat16, torch.float16)
        or x.dim() < 2
        or x.shape[-1] % _MX_GROUP != 0
    ):
        return False
    hidden = x.shape[-1]
    return all(m is None or m.numel() == hidden for m in modulation)


def fused_layernorm_quant(
    next_linear: torch.nn.Module,
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    eps: float,
) -> "QuantizedActivation":
    """``LayerNorm(x) * weight + bias`` quantized for ``next_linear``, without touching ``x``.

    For the norm at the block entry, whose input is not the block's to update:
    the vllm-xpu-kernels LayerNorm writes the modulated bf16 row and the
    per-token-group quantizer consumes it, in the scale layout the consumer's
    GEMM reads directly. Two kernels instead of the normalize / modulate /
    quantize chain, and no residual copy.
    """
    hidden = x.shape[-1]
    x2 = x.reshape(-1, hidden)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    weight_v = _as_row_vector(weight, hidden, x, 1.0)
    bias_v = _as_row_vector(bias, hidden, x, 0.0)
    _log_active_once("LayerNorm + MXFP8 activation quantization", next_linear)
    normed = torch.empty_like(x2)
    torch.ops._C.layer_norm(normed, x2, weight_v, bias_v, eps)
    num_tokens = x2.shape[0]
    q = torch.empty_like(x2, dtype=torch.float8_e4m3fn)
    if getattr(next_linear, "mxfp8_block_major_a_scale", False):
        scales = torch.empty((hidden // _MX_GROUP, num_tokens), dtype=torch.float8_e8m0fnu, device=x.device).t()
    else:
        scales = torch.empty((num_tokens, hidden // _MX_GROUP), dtype=torch.float8_e8m0fnu, device=x.device)
    finfo = torch.finfo(torch.float8_e4m3fn)
    # The quantizer infers the scale layout from the strides of `scales`.
    torch.ops._C.per_token_group_fp8_quant(
        normed, q, scales, _MX_GROUP, 1e-10, finfo.min, finfo.max, True, False, False
    )
    return QuantizedActivation(
        data=q,
        scale=scales,
        orig_dtype=x.dtype,
        orig_shape=x.shape,
        quant_key=kMxfp8Dynamic,
    )

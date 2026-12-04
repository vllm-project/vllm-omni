# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""AscendC QKV RMSNorm + RoPE for the MiniMax-H3 video VAE decoder.

The operator lives in MindIE-SD and consumes the packed ``[B,S,32,192]``
projection output before it is split. It returns BNSD-backed buffers, so the
fused-infer attention wrapper's ``transpose(1, 2).contiguous()`` is a view
instead of a copy.
"""

from __future__ import annotations

import math

import torch

from vllm_omni.platforms.npu import is_a5

_HEADS = 32
_HEAD_DIM = 64
_ROTARY_DIM = 48
_QKV_WIDTH = 3 * _HEAD_DIM
_MAX_TOKENS = 262144

_operator = None
_load_attempted = False
_load_error = None


def _load_operator():
    """Import the MindIE-SD entry point once; return None when unavailable."""

    global _operator, _load_attempted, _load_error
    if not _load_attempted:
        _load_attempted = True
        try:
            from mindiesd.layers.h3_vae_qkv_norm_rope import _execute_h3_vae_qkv_norm_rope as h3_vae_qkv_norm_rope
        except (ImportError, OSError, RuntimeError, AttributeError) as exc:
            _load_error = f"{type(exc).__name__}: {exc}"
            h3_vae_qkv_norm_rope = None
        _operator = h3_vae_qkv_norm_rope
    return _operator


def h3_vae_npu_qkv_unavailable_reason(device: torch.device) -> str | None:
    """Return why the AscendC operator cannot run here, or None when it can."""

    if device.type != "npu":
        return f"device {device.type} is not NPU"
    if is_a5(device):
        return "AscendC QKV operator is not registered for A5"
    if _load_operator() is not None:
        return None
    if _load_error is not None:
        return f"MindIE-SD operator failed to import ({_load_error})"
    return "MindIE-SD operator is not installed"


def supports_h3_vae_npu_qkv(device: torch.device) -> bool:
    """Return whether the AscendC operator applies to this device type."""

    return h3_vae_npu_qkv_unavailable_reason(device) is None


def _supported_inputs(
    qkv: torch.Tensor,
    rotary_pos_emb: tuple[torch.Tensor, torch.Tensor],
    eps: float,
) -> bool:
    if not isinstance(rotary_pos_emb, tuple) or len(rotary_pos_emb) != 2:
        return False
    cos, sin = rotary_pos_emb
    if not (isinstance(qkv, torch.Tensor) and isinstance(cos, torch.Tensor) and isinstance(sin, torch.Tensor)):
        return False
    device = qkv.device
    dtype = qkv.dtype
    shape, cos_shape, sin_shape = qkv.shape, cos.shape, sin.shape
    if device.type != "npu" or cos.device != device or sin.device != device:
        return False
    if dtype != torch.float16 or cos.dtype != dtype or sin.dtype != dtype:
        return False
    if len(shape) != 4 or shape[2:] != (_HEADS, _QKV_WIDTH) or 0 in shape:
        return False
    batch, sequence = shape[:2]
    if batch * sequence > _MAX_TOKENS or not qkv.is_contiguous():
        return False
    if cos_shape != sin_shape or len(cos_shape) != 4:
        return False
    if cos_shape[0] not in (1, batch) or cos_shape[1:] != (sequence, 1, _ROTARY_DIM):
        return False
    if not cos.is_contiguous() or not sin.is_contiguous():
        return False
    if torch.is_grad_enabled() or torch.compiler.is_compiling():
        return False
    if (
        isinstance(eps, bool)
        or not isinstance(eps, (int, float))
        or not math.isfinite(eps)
        or not 2**-149 <= eps <= torch.finfo(torch.float32).max
    ):
        return False
    return True


def _run(qkv, rotary_pos_emb, eps, *, copy_value):
    operator = _load_operator()
    if operator is None or not _supported_inputs(qkv, rotary_pos_emb, eps):
        return None
    cos, sin = rotary_pos_emb
    out = operator(qkv, cos, sin, float(eps), copy_value)
    return tuple(out.transpose(2, 3).unbind(0))


def try_qkv_norm_rope_npu(
    qkv: torch.Tensor,
    rotary_pos_emb: tuple[torch.Tensor, torch.Tensor],
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Return fused Q/K/V logical BSND views, or ``None`` outside the contract."""

    return _run(qkv, rotary_pos_emb, eps, copy_value=True)


def try_qk_norm_rope_npu(
    qkv: torch.Tensor,
    rotary_pos_emb: tuple[torch.Tensor, torch.Tensor],
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return fused Q/K logical BSND views and leave V to the caller."""

    return _run(qkv, rotary_pos_emb, eps, copy_value=False)


def try_fused_qkv_norm_rope_npu(
    qkv: torch.Tensor,
    rotary_pos_emb: tuple[torch.Tensor, torch.Tensor],
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Return deep Q/K/V fusion, or ``None`` outside the shared input contract."""

    return try_qkv_norm_rope_npu(qkv, rotary_pos_emb, eps)


__all__ = [
    "h3_vae_npu_qkv_unavailable_reason",
    "supports_h3_vae_npu_qkv",
    "try_fused_qkv_norm_rope_npu",
    "try_qk_norm_rope_npu",
    "try_qkv_norm_rope_npu",
]

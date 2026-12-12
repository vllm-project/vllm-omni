# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Optional Ascend A5 quantized GEMM, SwiGLU, and activation requantization."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from types import ModuleType

import torch
from vllm.logger import init_logger

from vllm_omni.platforms.npu import is_a5

logger = init_logger(__name__)
_OPERATOR = "quant_matmul_activation_quant"
_FRACTAL_NZ = 29
_runtime_unavailable = False


@cache
def _runtime() -> tuple[Callable[..., tuple[torch.Tensor, torch.Tensor]], ModuleType] | None:
    if not is_a5():
        return None
    try:
        import cann_ops_nn
        import torch_npu
    except (ImportError, OSError):
        return None

    op = getattr(cann_ops_nn, _OPERATOR, None)
    if not callable(op) or not all(hasattr(torch_npu, dtype) for dtype in ("float8_e4m3fn", "float8_e8m0fnu")):
        return None
    return op, torch_npu


def prepare_quantmm_swiglu_nz(weight: torch.Tensor) -> torch.Tensor | None:
    """Return a DiT gate weight in the layout that makes fusion faster."""
    if weight.device.type != "npu" or weight.dtype != torch.float8_e4m3fn:
        return None
    runtime = _runtime()
    if runtime is None:
        return None
    _, npu = runtime
    try:
        if int(npu.get_npu_format(weight)) != _FRACTAL_NZ:
            weight = npu.npu_format_cast(weight, _FRACTAL_NZ, customize_dtype=weight.dtype)
        if int(npu.get_npu_format(weight)) == _FRACTAL_NZ:
            return weight
    except (AttributeError, ImportError, OSError, NotImplementedError) as error:
        logger.warning_once("Ascend quantmm SwiGLU could not prepare NZ weights: %s", error)
    except RuntimeError as error:
        message = str(error).lower()
        if not any(detail in message for detail in ("unsupported", "not support", "only support", "not enabled")):
            raise
        logger.warning_once("Ascend quantmm SwiGLU could not prepare NZ weights: %s", error)
    return None


def _missing_swiglu_support(error: Exception) -> bool:
    message = str(error).lower()
    activation = any(name in message for name in ("activationtype", "activation_type", "activation type"))
    unsupported = any(text in message for text in ("unsupported", "not support", "only support", "must be one of"))
    old_wrapper = any(text in message for text in ("unknown keyword", "unexpected keyword", "invalid keyword")) and any(
        name in message for name in ("activation_type", "x1scale_dtype", "x2scale_dtype")
    )
    missing_symbol = "aclnnquantmatmulactivationquant" in message and any(
        text in message for text in ("undefined symbol", "not found", "does not exist", "failed to get")
    )
    jit_unavailable = message.startswith(
        (f"ninja is required to jit compile operator '{_OPERATOR}'", f"failed to jit compile operator '{_OPERATOR}'")
    )
    return jit_unavailable or missing_symbol or old_wrapper or (activation and unsupported)


def _warn_unavailable(message: str) -> None:
    global _runtime_unavailable
    _runtime_unavailable = True
    logger.warning("Ascend quantmm SwiGLU is unavailable. Falling back to the original MLP: %s", message)


def try_quantmm_swiglu(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    quantize: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    bias: torch.Tensor | None = None,
    *,
    activation_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return FP8 gate output and E8M0 scales for the down projection."""
    if activation_dtype is None:
        activation_dtype = x.dtype
    if (
        _runtime_unavailable
        or x.device.type != "npu"
        or activation_dtype not in (torch.float16, torch.bfloat16)
        or x.ndim == 0
        or x.numel() == 0
        or weight.device != x.device
        or weight_scale.device != x.device
        or weight.ndim != 2
        or weight.shape[0] != x.shape[-1]
        or weight.shape[0] % 64
        or weight.shape[1] % 128
    ):
        return None
    runtime = _runtime()
    if runtime is None:
        return None
    op, npu = runtime
    if (
        weight.dtype != torch.float8_e4m3fn
        or weight_scale.dtype not in (torch.uint8, torch.float8_e8m0fnu)
        or weight_scale.shape != (weight.shape[0] // 64, weight.shape[1], 2)
    ):
        return None
    if x.dtype != activation_dtype:
        x = x.to(activation_dtype)
    q, scale = quantize(x.reshape(-1, x.shape[-1]))
    try:
        result = op(
            q,
            weight,
            weight_scale,
            x1_scale=scale,
            bias=bias.to(torch.float32) if bias is not None else None,
            activation_type="swiglu",
            x1scale_dtype=npu.float8_e8m0fnu,
            x2scale_dtype=npu.float8_e8m0fnu,
        )
    except (ImportError, OSError, NotImplementedError) as error:
        _warn_unavailable(str(error))
        return None
    except (RuntimeError, TypeError) as error:
        if not _missing_swiglu_support(error):
            raise
        _warn_unavailable(str(error))
        return None
    logger.info_once("Using Ascend A5 quantized matmul with SwiGLU and activation requantization.")
    return result

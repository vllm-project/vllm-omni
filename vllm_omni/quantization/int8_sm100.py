# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""INT8 W8A8 GEMM fallback for SM100 (Blackwell) built on ``torch._int_mm``.

vLLM's CUTLASS INT8 kernel refuses SM100. This kernel keeps the CUTLASS weight
layout (``[K, N]`` view of a contiguous ``[N, K]`` tensor, which is the
column-major operand ``torch._int_mm`` needs), so ``process_weights_after_loading``
and the Cosmos3 MAPS strategy work unchanged. Only ``apply_weights`` differs.
"""

import torch
import torch.nn.functional as F
from vllm import _custom_ops as ops
from vllm.model_executor.kernels.linear.scaled_mm.cutlass import (
    CutlassInt8ScaledMMLinearKernel,
)

from vllm_omni.quantization.int8_sm100_triton import (
    dynamic_per_token_quant,
    int8_scale_epilogue,
)

_INT_MM_MIN_M = 17
_TRITON_MAX_K = 16384


def sm100_int8_fallback_needed() -> bool:
    """True when the current CUDA device is SM100 or newer."""
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability()[0] >= 10


class Int8Sm100ScaledMMLinearKernel(CutlassInt8ScaledMMLinearKernel):
    """``torch._int_mm`` INT8 kernel for SM100+. CUTLASS INT8 is not available there."""

    @classmethod
    def is_supported(cls, compute_capability: int | None = None) -> tuple[bool, str | None]:
        if not sm100_int8_fallback_needed():
            return False, "requires an SM100 or newer CUDA device."
        return True, None

    @classmethod
    def can_implement(cls, c) -> tuple[bool, str | None]:
        if not c.input_symmetric:
            return False, "SM100 INT8 fallback supports only symmetric activations."
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        super().process_weights_after_loading(layer)
        w_q_name = self.layer_param_names[0]
        k, n = getattr(layer, w_q_name).shape
        if k % 8 or n % 8:
            raise ValueError(f"torch._int_mm needs K and N divisible by 8, got K={k}, N={n}")

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
        pre_quant_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute ``(x * pre_quant_scale) @ W``; dynamic quantization fuses the multiply."""
        w_q, w_s, i_s, _, _ = self._get_layer_params(layer)
        x = x.contiguous()
        if i_s is None and x.shape[-1] <= _TRITON_MAX_K:
            x_q, x_s = dynamic_per_token_quant(x, pre_quant_scale)
        else:
            x_in = x if pre_quant_scale is None else x * pre_quant_scale.to(x.dtype)
            x_q, x_s, _ = ops.scaled_int8_quant(x_in, i_s, None, symmetric=True)
        m = x_q.shape[0]
        if m < _INT_MM_MIN_M:
            x_q = F.pad(x_q, (0, 0, 0, _INT_MM_MIN_M - m))
        acc = torch._int_mm(x_q, w_q)[:m]
        return int8_scale_epilogue(acc, x_s, w_s, bias, x.dtype)

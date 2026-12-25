# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Independent BF16 and symmetric INT8 projections on Ascend 910B."""

from pathlib import Path

import torch

from .runtime import MegaKernelPlan


class LinearPlan(MegaKernelPlan):
    """Apply a packed [N,K] weight to [M,K] rows. Output is BF16."""

    def __init__(self, library: str | Path, device: torch.device, *, precision: str = "bf16"):
        if precision == "mxfp8":
            raise NotImplementedError("this Atlas A2 build has no MXFP8 block-scaled GEMM")
        if precision not in ("bf16", "w8a8"):
            raise ValueError("expected bf16 or w8a8")
        super().__init__(library, device)
        self.precision = precision
        self._linear = self._bind("omni_linear", 3)

    def __call__(
        self,
        x: torch.Tensor,
        packed: torch.Tensor,
        *,
        weight_scale: torch.Tensor | None = None,
        input_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Use [N] channel and [M] token dequantization scales for W8A8.

        When input_scale is omitted in W8A8 mode, quantize BF16 activations
        dynamically. A supplied input_scale requires prequantized INT8 rows.
        """
        self._check_stream()
        if x.ndim != 2 or packed.ndim != 3:
            raise ValueError("expected 2-D activations and a 3-D zN weight")
        m, k = x.shape
        quantized = self.precision == "w8a8"
        lanes = 32 if quantized else 16
        n = packed.shape[0] * lanes
        if min(m, k, n) <= 0 or k % 256 or n % 256 or max(m * k, n * k, m * n) >= 2**32:
            raise ValueError("expected positive M,K,N, aligned K,N (256), and 32-bit element offsets")
        self._check(packed, (n // lanes, k, lanes), torch.int8 if quantized else torch.bfloat16)
        acc = None
        if quantized:
            if weight_scale is None or k > 131071:
                raise ValueError("W8A8 requires FP32 weight_scale and K <= 131071 for INT32 accumulation")
            self._check(weight_scale, (n,), torch.float32)
            if input_scale is None:
                import torch_npu

                self._check(x, (m, k))
                x, input_scale = torch_npu.npu_dynamic_quant(x, dst_type=torch.int8)
            self._check(x, (m, k), torch.int8)
            self._check(input_scale, (m,), torch.float32)
            acc = self.reserve(4 * m * n)
        else:
            if weight_scale is not None or input_scale is not None:
                raise ValueError("BF16 does not take quantization scales")
            self._check(x, (m, k))
        y = torch.empty((m, n), dtype=torch.bfloat16, device=self.device)
        self._submit(self._linear, (m, k, n), (x, packed, y, acc, input_scale, weight_scale))
        return y

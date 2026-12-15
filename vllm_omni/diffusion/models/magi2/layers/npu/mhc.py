# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""MAGI-2 NPU mHC handler using the fused add+RMSNorm kernel."""

from __future__ import annotations

import torch
import torch_npu

from ...common_layers import MHCTensorTuple
from ..native.mhc import MHCHandler as NativeMHCHandler


class MHCHandler(NativeMHCHandler):
    """Use ``npu_add_rms_norm_cast`` when the operands live on NPU."""

    def compute_logits_fused(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
        phi_scaled: torch.Tensor,
        eps: float,
        ones: torch.Tensor,
    ) -> tuple[MHCTensorTuple, torch.Tensor]:
        if x1.device.type != "npu":
            return super().compute_logits_fused(x1, x2, phi_scaled, eps, ones)
        self._check_fused_operands(x1, x2, phi_scaled)
        flat1 = x1.reshape(x1.shape[0], -1)
        flat2 = x2.reshape(x2.shape[0], -1)
        y1, _, _, x_sum = torch_npu.npu_add_rms_norm_cast(flat1, flat2, ones, eps)
        fused = y1.to(self.dtype) @ phi_scaled
        return self._split_logits(fused), x_sum.view(x1.shape)


__all__ = ["MHCHandler"]
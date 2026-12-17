# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""MAGI-2 modality adapter for the NPU RMSNorm primitive."""

from __future__ import annotations

import os

import torch
import torch_npu

from ...common_layers import ModalityDispatcher
from ..native.normalization import MultiModalityRMSNorm as NativeMultiModalityRMSNorm


class MultiModalityRMSNorm(NativeMultiModalityRMSNorm):
    """Adapt zero-delta modality weights without adding checkpoint state."""

    def forward(
        self,
        tensor: torch.Tensor,
        modality_dispatcher: ModalityDispatcher | None = None,
    ) -> torch.Tensor:
        if tensor.device.type != "npu" or self.num_patterns != 1 or tensor.shape[-1] != self.dim:
            return super().forward(tensor, modality_dispatcher)

        out_dtype = self.out_dtype or tensor.dtype
        # For a bf16 input with an fp32 gamma, ``npu_rms_norm`` reproduces the
        # explicit fp32 pipeline bit-for-bit while skipping the large input cast.
        # Opt-in via ``MAGI2_NPU_RMS_NORM_BF16``: the default keeps the fp32
        # input so the flag-off pipeline matches the eager path exactly.
        fused_bf16 = (
            os.environ.get("MAGI2_NPU_RMS_NORM_BF16", "0").strip().lower() in ("1", "true", "yes", "on")
            and tensor.dtype == torch.bfloat16
            and out_dtype == torch.bfloat16
        )
        compute = tensor if fused_bf16 else tensor.float()
        weights = (self.weight.view(self.num_modality, self.dim) + 1.0).float()
        if self.num_modality == 1:
            result = torch_npu.npu_rms_norm(compute, gamma=weights[0], epsilon=self.eps)[0]
        else:
            if modality_dispatcher is None:
                raise ValueError("modality_dispatcher is required for multimodal RMSNorm")
            inputs = modality_dispatcher.dispatch(compute)
            outputs = [
                part if part.shape[0] == 0 else torch_npu.npu_rms_norm(part, gamma=weights[index], epsilon=self.eps)[0]
                for index, part in enumerate(inputs)
            ]
            result = modality_dispatcher.undispatch(*outputs)
        return result.to(out_dtype)


__all__ = ["MultiModalityRMSNorm"]

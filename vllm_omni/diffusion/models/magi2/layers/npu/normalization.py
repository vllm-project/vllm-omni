# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""MAGI-2 modality adapter for the NPU RMSNorm primitive."""

from __future__ import annotations

import torch

from ...common_layers import ModalityDispatcher
from ..native.normalization import MultiModalityRMSNorm as NativeMultiModalityRMSNorm


class MultiModalityRMSNorm(NativeMultiModalityRMSNorm):
    """Adapt zero-delta modality weights without adding checkpoint state."""

    use_bf16_input = False

    def forward(
        self,
        tensor: torch.Tensor,
        modality_dispatcher: ModalityDispatcher | None = None,
    ) -> torch.Tensor:
        if tensor.device.type != "npu" or self.num_patterns != 1 or tensor.shape[-1] != self.dim:
            return super().forward(tensor, modality_dispatcher)

        import torch_npu

        out_dtype = self.out_dtype or tensor.dtype
        fused_bf16 = self.use_bf16_input and tensor.dtype == torch.bfloat16 and out_dtype == torch.bfloat16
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

    @staticmethod
    def forward_sorted(
        x: torch.Tensor,
        weight: torch.Tensor,
        sizes: list[int],
        eps: float,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Apply the supplied scales to sorted rows without expanding weights per token."""
        import torch_npu

        weights = weight.view(-1, x.shape[-1]).float()
        if not x.shape[0]:
            return x.to(out_dtype)
        if len(weights) == 1:
            return torch_npu.npu_rms_norm(x.float(), gamma=weights[0], epsilon=eps)[0].to(out_dtype)
        out = torch.empty(x.shape, dtype=out_dtype, device=x.device)
        for rows, target, gamma in zip(x.split(sizes), out.split(sizes), weights, strict=True):
            if rows.shape[0]:
                target.copy_(torch_npu.npu_rms_norm(rows.float(), gamma=gamma, epsilon=eps)[0])
        return out


__all__ = ["MultiModalityRMSNorm"]

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""MAGI-2 modality adapter for the NPU RMSNorm primitive."""

from __future__ import annotations

import math

import torch
import torch_npu

from ...common_layers import ModalityDispatcher
from ..native.normalization import MultiModalityRMSNorm as NativeMultiModalityRMSNorm

_RMS_NORM_WORKSPACE_BYTES = 64 << 20


def _rms_norm_chunk_rows(x: torch.Tensor, max_workspace_bytes: int | None = None) -> int:
    rows = x.shape[0]
    if rows <= 1 or torch.compiler.is_compiling():
        return max(1, rows)
    cap = _RMS_NORM_WORKSPACE_BYTES if max_workspace_bytes is None else max_workspace_bytes
    row_elems = math.prod(x.shape[1:])
    rstd_bytes = math.prod(x.shape[1:-1]) * 4
    row_workspace_bytes = row_elems * (4 if x.dtype == torch.float32 and x.is_contiguous() else 8) + rstd_bytes
    if cap <= 0 or row_workspace_bytes <= 0:
        return rows
    return max(1, cap // row_workspace_bytes)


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
        weights = weight.view(-1, x.shape[-1]).float()
        if not x.shape[0]:
            return x.to(out_dtype)
        chunk = _rms_norm_chunk_rows(x)
        if len(weights) == 1 and x.shape[0] <= chunk:
            return torch_npu.npu_rms_norm(x.float(), gamma=weights[0], epsilon=eps)[0].to(out_dtype)
        out = torch.empty(x.shape, dtype=out_dtype, device=x.device)
        parts = (
            ((x, out, weights[0]),)
            if len(weights) == 1
            else zip(x.split(sizes), out.split(sizes), weights, strict=True)
        )
        for rows, target, gamma in parts:
            n = rows.shape[0]
            for start in range(0, n, chunk):
                stop = min(n, start + chunk)
                part_fp32 = rows[start:stop].float()
                normed = torch_npu.npu_rms_norm(part_fp32, gamma=gamma, epsilon=eps)[0]
                del part_fp32
                target[start:stop].copy_(normed)
                del normed
        return out


__all__ = ["MultiModalityRMSNorm"]

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import torch
from vllm.lora.layers.column_parallel_linear import (
    ColumnParallelLinearWithLoRA,
    MergedColumnParallelLinearWithLoRA,
    MergedQKVParallelLinearWithLoRA,
    QKVParallelLinearWithLoRA,
)
from vllm.platforms import current_platform

from .base_linear import OmniBaseLinearLayerWithLoRA


class OmniColumnParallelLinearWithLoRA(
    OmniBaseLinearLayerWithLoRA,
    ColumnParallelLinearWithLoRA,
):
    """
    ColumnParallelLinear with the shared Omni LoRA merge binding.
    """

    pass


class OmniMergedColumnParallelLinearWithLoRA(
    OmniBaseLinearLayerWithLoRA,
    MergedColumnParallelLinearWithLoRA,
):
    """
    MergedColumnParallelLinear (gate_up_proj) with the shared Omni LoRA merge binding.
    """

    _shared_lora_a: bool = False

    def set_lora(
        self,
        index: int,
        lora_a: torch.Tensor | list[torch.Tensor | None],
        lora_b: torch.Tensor | list[torch.Tensor | None],
    ) -> None:
        self._shared_lora_a = False
        super().set_lora(index, lora_a, lora_b)
        self._shared_lora_a = (
            current_platform.device_type == "npu"
            and self.tp_size == 1
            and index == 0
            and self.n_slices == 2
            and self.output_slices[0] == self.output_slices[1]
            and isinstance(lora_a, list)
            and len(lora_a) == 2
            and lora_a[0] is not None
            and lora_a[0] is lora_a[1]
        )

    def _add_lora_delta(self, x: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        if (
            self._shared_lora_a
            and getattr(self, "_omni_lora_expand", None) is None
            and self._diffusion_lora_active_slices == (True, True)
            and self._diffusion_lora_epilogue_scale is None
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and x.ndim == output.ndim == 2
            and output.is_contiguous()
            and x.dtype == output.dtype == self.lora_a_stacked[0].dtype == torch.bfloat16
        ):
            shrink = x @ self.lora_a_stacked[0][0, 0].t()
            b = torch.cat([weight[0, 0] for weight in self.lora_b_stacked], dim=0)
            return torch.addmm(output, shrink, b.t(), out=output)
        return super()._add_lora_delta(x, output)


class OmniQKVParallelLinearWithLoRA(
    OmniBaseLinearLayerWithLoRA,
    QKVParallelLinearWithLoRA,
):
    """
    QKVParallelLinear with one LoRA slice.
    """

    pass


class OmniMergedQKVParallelLinearWithLoRA(
    OmniBaseLinearLayerWithLoRA,
    MergedQKVParallelLinearWithLoRA,
):
    """
    MergedQKVParallelLinear (to_qkv) with three LoRA slices.
    """

    pass


DiffusionColumnParallelLinearWithLoRA = OmniColumnParallelLinearWithLoRA
DiffusionMergedColumnParallelLinearWithLoRA = OmniMergedColumnParallelLinearWithLoRA
DiffusionQKVParallelLinearWithLoRA = OmniQKVParallelLinearWithLoRA
DiffusionMergedQKVParallelLinearWithLoRA = OmniMergedQKVParallelLinearWithLoRA

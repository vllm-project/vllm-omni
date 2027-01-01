# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""MUSA offline FP8 and W8A8 override for MAGI-2 grouped projections."""

from __future__ import annotations

import torch

from ...common_layers import ModalityDispatcher
from ...modeling import Magi2GroupedLinear as GenericGroupedLinear
from ...parallel import Magi2ParallelGroup
from .offline_fp8 import grouped_projection_offline_fp8, register_grouped_scale


class Magi2GroupedLinear(GenericGroupedLinear):
    """Use MATE for supported offline FP8 projections, then fall back to the reference."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_modality: int = 1,
        dtype: torch.dtype = torch.bfloat16,
        *,
        tp_group: Magi2ParallelGroup | None = None,
        parallel_mode: str | None = None,
        splits: tuple[int, ...] | None = None,
        w8a8: bool = True,
    ) -> None:
        super().__init__(
            in_features,
            out_features,
            num_modality,
            dtype,
            tp_group=tp_group,
            parallel_mode=parallel_mode,
            splits=splits,
        )
        self.w8a8 = w8a8
        self.offline_fp8_block128 = dtype == torch.float8_e4m3fn
        if self.offline_fp8_block128:
            register_grouped_scale(self)

    def forward(
        self,
        tensor: torch.Tensor,
        modality_dispatcher: ModalityDispatcher | list[int] | None = None,
    ) -> torch.Tensor:
        if not self.offline_fp8_block128:
            return super().forward(tensor, modality_dispatcher)
        reduce = self.parallel_mode == "row" and self.tp_group.world_size > 1
        if self.w8a8 and not reduce:
            from .fp8_ops import musa_w8a8_grouped_linear

            optimized = musa_w8a8_grouped_linear(
                tensor,
                self.weight,
                self.weight_scale_inv,
                num_modality=self.num_modality,
                modality_dispatcher=modality_dispatcher,
            )
            if optimized is not None:
                return optimized
        return grouped_projection_offline_fp8(
            tensor,
            self.weight,
            self.weight_scale_inv,
            self.num_modality,
            modality_dispatcher,
            reduce,
            self.tp_group,
        )


__all__ = ["Magi2GroupedLinear"]

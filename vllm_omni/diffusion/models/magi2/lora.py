# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Expose native grouped projection matrices to the shared merged LoRA manager."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from vllm.model_executor.layers.linear import ReplicatedLinear

from vllm_omni.lora.layers.replicated_linear import OmniReplicatedLinearWithLoRA

from .modeling import Magi2GroupedLinear, grouped_projection

if TYPE_CHECKING:
    from vllm.config import LoRAConfig

    from .common_layers import ModalityDispatcher
    from .modeling import Magi2Transformer


class Magi2MergedProjection(ReplicatedLinear):
    """Adapter factors cover complete native rows, including all modalities.

    The manager merges into the existing flat matrix. Keep modality dispatch
    in the forward pass, since only one group's output applies to each token.
    """

    def __init__(self, source: Magi2GroupedLinear, prefix: str) -> None:
        with torch.device("meta"):
            super().__init__(
                source.in_features,
                source.num_modality * source.out_features,
                bias=False,
                params_dtype=source.weight.dtype,
                prefix=prefix,
                return_bias=False,
                disable_tp=True,
            )
        self.weight = source.weight
        self.num_modality = source.num_modality
        self.parallel_mode = source.parallel_mode
        self.tp_group = source.tp_group
        self.column_slices = source._column_slices() if source.parallel_mode == "column" else ()

    def forward(
        self, tensor: torch.Tensor, modality_dispatcher: ModalityDispatcher | list[int] | None = None
    ) -> torch.Tensor:
        return grouped_projection(
            tensor, self.weight, self.num_modality, modality_dispatcher, self.parallel_mode, self.tp_group
        )

    def _create_omni_lora_layer(
        self, *, max_loras: int, lora_config: LoRAConfig, packed_modules_list: list[str], model_config: object
    ) -> OmniReplicatedLinearWithLoRA:
        layer = _Magi2ProjectionWithLoRA(self)
        layer.create_lora_weights(max_loras, lora_config, model_config)
        return layer


class _Magi2ProjectionWithLoRA(OmniReplicatedLinearWithLoRA):
    """Slice the factors just as the checkpoint loader would slice B @ A."""

    def __init__(self, base_layer: Magi2MergedProjection) -> None:
        super().__init__(base_layer)
        self.output_size, self.input_size = base_layer.weight.shape
        self.tp_size = base_layer.tp_group.world_size
        self.tp_rank = base_layer.tp_group.rank

    def slice_lora_a(self, lora_a: torch.Tensor | list[torch.Tensor | None]) -> torch.Tensor:
        if not isinstance(lora_a, torch.Tensor):
            raise ValueError("MAGI-2 requires a single native LoRA A matrix")
        if self.base_layer.parallel_mode != "row":
            return lora_a
        start = self.tp_rank * self.input_size
        return lora_a[:, start : start + self.input_size]

    def slice_lora_b(self, lora_b: torch.Tensor | list[torch.Tensor | None]) -> torch.Tensor:
        if not isinstance(lora_b, torch.Tensor):
            raise ValueError("MAGI-2 requires a single native LoRA B matrix")
        layer = self.base_layer
        if layer.parallel_mode != "column":
            return lora_b
        grouped = lora_b.reshape(layer.num_modality, -1, lora_b.shape[1])
        parts = [grouped[:, first:last] for first, last in layer.column_slices]
        return torch.cat(parts, dim=1).reshape(self.output_size, -1)


def enable_merged_projections(model: Magi2Transformer) -> None:
    """Bind dense BF16 weights only, leaving FP32 gates, routers and expert banks untouched."""
    for name, layer in model.named_modules():
        if isinstance(layer, Magi2GroupedLinear) and layer.weight.dtype == torch.bfloat16:
            path, _, attr = name.rpartition(".")
            setattr(model.get_submodule(path), attr, Magi2MergedProjection(layer, f"transformer.{name}"))

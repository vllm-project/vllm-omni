# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exact checkpoint-format drivers, separate from adapter delta fusion."""

from __future__ import annotations

import copy
from collections.abc import Iterable
from typing import Any

import torch

from ..errors import PreflightError


def adapt_checkpoint(adapter: object, values: Iterable[tuple[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Reject unknown drivers before allocation and validate transformed keys."""
    from vllm_omni.diffusion.model_loader.checkpoint_adapters import ModelOptFp8CheckpointAdapter

    if type(adapter) is not ModelOptFp8CheckpointAdapter:
        raise PreflightError(
            f"unsupported native checkpoint format driver: {type(adapter).__module__}.{type(adapter).__qualname__}"
        )
    result = {}
    for name, tensor in _fp8(adapter, values):
        if not isinstance(name, str) or not isinstance(tensor, torch.Tensor) or name in result:
            raise PreflightError("invalid or duplicate transformed checkpoint key", where=str(name))
        result[name] = tensor
    return result


def _fp8(adapter: Any, values: Iterable[tuple[str, torch.Tensor]]) -> Iterable[tuple[str, torch.Tensor]]:
    """Reuse ModelOpt FP8 mapping/dequantization, deferring each output's values."""
    from vllm_omni.diffusion.model_loader.checkpoint_adapters.modelopt import _AdaptState

    from .reader import lazy_transform

    adapter = copy.copy(adapter)
    original = adapter._dequantize_weight

    def dequantize(name: str, weight: torch.Tensor, state: _AdaptState, dtype: torch.dtype) -> torch.Tensor:
        """Defer an FP8 output with its captured scale; reject missing scale metadata."""
        scale_name = adapter._get_weight_scale_name(name)
        if scale_name not in state.scale_tensors:
            raise PreflightError("missing checkpoint weight scale", where=name)

        def operation(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
            """Dequantize selected values using the captured output name and dtype."""
            return original(name, weight, _AdaptState(scale_tensors={scale_name: scale}), dtype)

        return lazy_transform(operation, (weight, state.scale_tensors[scale_name]))

    adapter._dequantize_weight = dequantize
    return adapter.adapt(values)

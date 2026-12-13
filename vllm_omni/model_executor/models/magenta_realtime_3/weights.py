# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bind the released Flax arrays to native operators, once, before capture."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import torch
from torch import Tensor, nn

CHECKPOINT = "checkpoints/mrt3_base.safetensors"
Targets = dict[str, tuple[tuple[int, ...], str, int, str]]


def resource(model: str, name: str, revision: str | None, cache_dir: str | None = None) -> Path:
    if Path(model).is_dir():
        path = Path(model) / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing MRT3 resource: {path}")
        return path
    from vllm_omni.transformers_utils.repo_utils import hf_api

    return Path(hf_api().hf_hub_download(repo_id=model, filename=name, revision=revision, cache_dir=cache_dir))


class Weights(nn.Module):
    """Exact source shapes and destinations. Pack QKV/KV directly into the destination slices."""

    def __init__(self, dtype: torch.dtype) -> None:
        super().__init__()
        self.dtype = dtype
        self.targets: Targets = {}

    def bind(self, name: str, shape: tuple[int, ...], layout: str = "identity", *, fp32: bool = False) -> nn.Parameter:
        return self.pack([name], shape, layout, fp32=fp32)

    def pack(self, names: list[str], shape: tuple[int, ...], layout: str, *, fp32: bool = False) -> nn.Parameter:
        if layout == "identity":
            size = shape
        elif layout == "linear":
            size = (shape[-1], shape[0])
        elif layout == "projection":
            size = (shape[1] * shape[2], shape[0])
        elif layout == "output":
            size = (shape[0], shape[1] * shape[2])
        elif layout == "conv":
            size = (shape[3], shape[2], shape[0], shape[1])
        elif layout == "transpose":
            size = (*shape[2:], *shape[:2])
        else:
            raise ValueError(f"Unknown MRT3 weight layout: {layout}")
        weight = nn.Parameter(
            torch.empty((len(names) * size[0], *size[1:]), dtype=torch.float32 if fp32 else self.dtype),
            requires_grad=False,
        )
        key = names[0].replace("/", "_")
        self.register_parameter(key, weight)
        for i, name in enumerate(names):
            self.targets["params/" + name] = shape, key, i * size[0], layout
        return weight

    def resolve(self, model: nn.Module) -> Targets:
        """Keep operator paths, not parameter references invalidated by device moves."""
        paths = {id(param): name for name, param in model.named_parameters()}
        return {
            name: (shape, paths[id(self.get_parameter(key))], offset, layout)
            for name, (shape, key, offset, layout) in self.targets.items()
        }

    def load(self, weights: Iterable[tuple[str, Tensor]]) -> None:
        self.load_into(self, self.targets, weights)

    @staticmethod
    @torch.no_grad()
    def load_into(model: nn.Module, targets: Targets, weights: Iterable[tuple[str, Tensor]]) -> None:
        remaining = set(targets)
        for name, source in weights:
            if name not in remaining:
                raise ValueError(f"Unexpected or duplicate MRT3 tensor {name}")
            shape, key, offset, layout = targets[name]
            if source.shape != shape or source.dtype != torch.float32:
                raise ValueError(f"Expected {name} FP32 {shape}, got {source.dtype} {source.shape}")
            target = model.get_parameter(key)
            if layout == "linear":
                source = source.t()
            elif layout == "projection":
                source = source.flatten(1).t()
            elif layout == "output":
                source = source.flatten(1)
            elif layout == "conv":
                source = source.permute(3, 2, 0, 1)
            elif layout == "transpose":
                # Sequence Layers uses dilated-input cross-correlation (HWIO).
                source = source.permute(2, 3, 0, 1).flip(2, 3)
            target.narrow(0, offset, source.shape[0]).copy_(source)
            remaining.remove(name)
        if remaining:
            raise ValueError(f"Missing {len(remaining)} MRT3 tensors including {min(remaining)}")

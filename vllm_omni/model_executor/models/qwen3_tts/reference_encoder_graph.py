# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from vllm_omni.platforms import current_omni_platform


@dataclass
class CapturedBucket:
    graph: torch.cuda.CUDAGraph
    static_in: torch.Tensor
    static_len: torch.Tensor
    static_out: torch.Tensor


class CUDAEncoderGraphRunner:
    def __init__(self, encoder: nn.Module, device: torch.device, dtype: torch.dtype) -> None:
        self.encoder = encoder
        self.params = tuple(encoder.parameters())
        # Keep every binding, including tied weights and the parents of replaced layers.
        self.bindings = tuple(
            (module, module._modules.copy(), tuple(module._parameters.items())) for module in encoder.modules()
        )
        self.device = self.params[0].device if self.params else device
        self.dtype = dtype
        self.param_ptrs: tuple[int, ...] = ()

    def can_replay(self, inputs: torch.Tensor) -> bool:
        if (
            self.encoder is not self.bindings[0][0]
            or self.encoder.training
            or torch.is_grad_enabled()
            or inputs.ndim != 3
            or inputs.device != self.device
            or inputs.dtype != self.dtype
            or (self.device.type == "cuda" and current_omni_platform.is_graph_capturing())
        ):
            return False

        if not self.param_ptrs or len(self.params) != len(self.param_ptrs):
            return False
        for module, children, parameters in self.bindings:
            if module._modules != children or len(module._parameters) != len(parameters):
                return False
            for name, param in parameters:
                if module._parameters.get(name) is not param:
                    return False
        return all(p.data_ptr() == ptr for p, ptr in zip(self.params, self.param_ptrs, strict=True))

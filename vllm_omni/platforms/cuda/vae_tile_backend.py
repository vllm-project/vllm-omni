# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CUDA device context and private graph-pool accounting for shared VAE execution."""

from typing import Any

import torch

from vllm_omni.platforms.vae_tile_backend import TorchVaeTileBackend


class CudaVaeTileBackend(TorchVaeTileBackend):
    device_type = "cuda"
    graph_name = "CUDAGraph"

    @property
    def _memory(self) -> Any:
        return torch.accelerator

    def _device_context(self) -> Any:
        return self.api.device(self.device)

    @classmethod
    def graph_supported(cls) -> bool:
        if not super().graph_supported():
            return False
        try:
            return torch.get_device_module(cls.device_type).memory.get_allocator_backend() == "native"
        except (AttributeError, RuntimeError):
            return False

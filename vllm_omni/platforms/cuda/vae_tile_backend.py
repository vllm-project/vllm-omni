# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CUDA device context and private graph-pool accounting for shared VAE execution."""

from typing import Any

import torch

from vllm_omni.platforms.vae_tile_backend import TorchVaeTileBackend


class CudaVaeTileBackend(TorchVaeTileBackend):
    device_type = "cuda"
    graph_name = "CUDAGraph"
    allow_batch_and_streams = True

    @property
    def _memory(self) -> Any:
        return torch.accelerator

    def _device_context(self) -> Any:
        return self.api.device(self.device)

    def _resident_bytes(
        self, graph: torch.cuda.CUDAGraph, static_input: torch.Tensor, static_output: torch.Tensor
    ) -> int:
        pool_id = graph.pool()
        pool_bytes = sum(
            segment["total_size"]
            for segment in self.api.memory_snapshot()
            if tuple(segment["segment_pool_id"]) == pool_id
        )
        return pool_bytes + static_input.untyped_storage().nbytes()

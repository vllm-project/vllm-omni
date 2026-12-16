# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Lazy platform selection for ``VaeTileRunner`` backends (RFC #10537 PR3).

Imports stay inside the branches so a CUDA-only install never pulls ``torch_npu``
and an NPU-only install never requires a CUDA backend module.
"""

from __future__ import annotations

from typing import Any

import torch

from vllm_omni.diffusion.vae_tile_admission import DEFAULT_QUALIFIED_STREAM_CAP
from vllm_omni.diffusion.vae_tile_runner import EagerTileBackend, VaeTileBackend


def create_vae_tile_backend(
    device: torch.device | str,
    *,
    max_streams: int = DEFAULT_QUALIFIED_STREAM_CAP,
    enable_graph: bool = False,
    **kwargs: Any,
) -> VaeTileBackend:
    """Return the platform backend for ``device``, or the serial eager fallback."""
    device = torch.device(device)
    if device.type == "cuda" and torch.version.hip is None:
        from vllm_omni.platforms.cuda.vae_tile_backend import CudaVaeTileBackend

        return CudaVaeTileBackend(device, max_streams=max_streams, enable_graph=enable_graph, **kwargs)
    if device.type == "npu":
        from vllm_omni.platforms.npu.vae_tile_backend import NpuVaeTileBackend

        return NpuVaeTileBackend(device, max_streams=max_streams, enable_graph=enable_graph, **kwargs)
    return EagerTileBackend(device)

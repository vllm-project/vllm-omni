# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Select the active Omni platform's tile backend without importing other accelerators."""

from __future__ import annotations

from typing import Any

import torch

from vllm_omni.diffusion.vae_tile_admission import DEFAULT_QUALIFIED_STREAM_CAP
from vllm_omni.diffusion.vae_tile_runner import EagerTileBackend, VaeTileBackend
from vllm_omni.platforms import current_omni_platform


def create_vae_tile_backend(
    device: torch.device | str,
    *,
    max_streams: int = DEFAULT_QUALIFIED_STREAM_CAP,
    enable_graph: bool = False,
    **kwargs: Any,
) -> VaeTileBackend:
    """Return the platform backend for ``device``, or the serial eager fallback."""
    device = torch.device(device)
    if device.type != current_omni_platform.device_type:
        return EagerTileBackend(device)
    backend_cls = current_omni_platform.get_vae_tile_backend_cls()
    if backend_cls is None:
        return EagerTileBackend(device)
    graph_supported = getattr(backend_cls, "graph_supported", None)
    if enable_graph and graph_supported is not None and not graph_supported():
        enable_graph = False
    return backend_cls(device, max_streams=max_streams, enable_graph=enable_graph, **kwargs)

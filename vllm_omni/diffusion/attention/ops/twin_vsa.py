# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Adapt a model-owned block map to MATE's MP31 TwinVSA forward."""

import torch

from vllm_omni.platforms import current_omni_platform


def require_twin_vsa(device: torch.device) -> None:
    if device.type != "musa" or current_omni_platform.get_device_capability(device.index) != (3, 1):
        raise ValueError("TwinVSA requires an MP31 MUSA device")
    try:
        from mate.twin_vsa import twin_vsa  # noqa: F401
    except ImportError as exc:
        raise ImportError("Install MATE with mate.twin_vsa.twin_vsa for the S5000") from exc


def twin_vsa_bshd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_map: torch.Tensor,
    block_sizes: torch.Tensor,
) -> torch.Tensor:
    """Run a single tiled sequence. Only the current call's routing is valid."""
    from mate.twin_vsa import twin_vsa

    if query.ndim != 4 or query.size(0) != 1 or query.shape != key.shape or query.shape != value.shape:
        raise ValueError("TwinVSA requires matching BSHD inputs with batch size one")
    if block_map.ndim != 4 or block_map.size(0) != 1:
        raise ValueError("TwinVSA requires a single [1,H,N,N] block map")
    q, k, v = (x[0].transpose(0, 1).contiguous() for x in (query, key, value))
    output = twin_vsa(q, k, v, block_map[0].contiguous(), block_sizes.contiguous())
    return output.transpose(0, 1).unsqueeze(0).contiguous()

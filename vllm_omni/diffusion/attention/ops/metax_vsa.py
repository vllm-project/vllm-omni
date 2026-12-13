# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Explicit FastH3 adapter for the optional C550 source extension."""

import torch

from .block_sparse import block_map_to_indices, validate_sparse_inputs


class MetaXVSA:
    supports_partial_tiles = False

    def validate_device(self, device: torch.device) -> None:
        if device.type != "cuda":
            raise ValueError("MetaX VSA requires a C550 device")
        try:
            from vllm_metax import vsa
        except ImportError as exc:
            raise ImportError("Install a vllm-metax source build with vllm_metax.vsa") from exc
        if not vsa.is_available(device):
            raise RuntimeError("MetaX VSA requires C550 and a source build with USE_PRECOMPILED_KERNEL=0")

    def __call__(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        block_map: torch.Tensor,
        block_sizes: torch.Tensor,
        softmax_scale: float,
    ) -> torch.Tensor:
        from vllm_metax import vsa

        if torch.compiler.is_compiling():
            raise RuntimeError("MetaX VSA requires eager execution")
        device_module = torch.get_device_module(query.device)
        with device_module.device(query.device):
            if device_module.is_current_stream_capturing():
                raise RuntimeError("MetaX VSA does not support graph capture")
            indices, counts = block_map_to_indices(block_map)
            validate_sparse_inputs(query, key, value, indices, counts, block_sizes, 64)
            batch, rows, heads, _ = query.shape
            if query.shape != key.shape or rows % 64 or block_map.shape != (batch, heads, rows // 64, rows // 64):
                raise ValueError("MetaX VSA requires matching self-attention inputs and a square tile64 map")
            if not torch.all(block_sizes == 64).item():
                raise ValueError("MetaX VSA requires complete tiles")
            q, k, v = (x.transpose(1, 2).contiguous() for x in (query, key, value))
            output, _ = vsa.vsa_forward(q, k, v, indices, counts, 64, scale=softmax_scale, check=False)
            return output.transpose(1, 2).contiguous()


metax_vsa = MetaXVSA()

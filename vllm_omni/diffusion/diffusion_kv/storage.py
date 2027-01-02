# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Worker-local diffusion KV pages and their zero-copy layer views."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_omni.diffusion.diffusion_kv.layout import DiffusionKVBlockLayout


@dataclass(frozen=True)
class DiffusionKVBlockStorage:
    """One layer's K and V pages in [block, token, head, channel] order."""

    keys: torch.Tensor
    values: torch.Tensor
    native_cache: torch.Tensor | None = None

    @classmethod
    def from_native_cache(
        cls,
        cache: torch.Tensor,
        *,
        block_size: int,
        num_heads: int,
        head_size: int,
        layout: KVCacheLayout,
    ) -> DiffusionKVBlockStorage:
        if cache.ndim == 4 and cache.shape[-1] == 2 * head_size:
            keys, values = cache.transpose(1, 2).split(head_size, dim=-1)
        elif cache.ndim == 5 and cache.shape[0] == 2:
            keys, values = cache.unbind(0)
            axes = layout.layer_view_order
            if axes.index(1) < axes.index(2):
                keys, values = keys.transpose(1, 2), values.transpose(1, 2)
        else:
            raise ValueError(f"Unsupported native diffusion KV shape {tuple(cache.shape)}")
        if keys.shape[1:] != (block_size, num_heads, head_size):
            raise ValueError(f"Native KV pages {tuple(keys.shape)} do not match the local attention geometry")
        return cls(keys, values, cache)


class DiffusionKVBlockCache:
    """One worker's contiguous AR pages and stable slot-write inputs."""

    def __init__(self) -> None:
        self.layers: list[DiffusionKVBlockStorage] = []
        self.key_slots: list[torch.Tensor] = []
        self.value_slots: list[torch.Tensor] = []

    def initialize(self, layout: DiffusionKVBlockLayout, dtype: torch.dtype, device: torch.device) -> None:
        keys = torch.empty(layout.shape, dtype=dtype, device=device)
        values = torch.empty_like(keys)
        keys[:, :, 0].zero_()
        values[:, :, 0].zero_()
        for layer in range(layout.num_layers):
            pages = DiffusionKVBlockStorage(keys[0, layer], values[0, layer])
            self.layers.append(pages)
            for tensor, slots in ((pages.keys, self.key_slots), (pages.values, self.value_slots)):
                flat = tensor.view(-1, layout.num_heads, layout.head_dim).detach()
                torch._dynamo.mark_static_address(flat)
                slots.append(flat)

    def clear(self) -> None:
        self.layers.clear()
        self.key_slots.clear()
        self.value_slots.clear()

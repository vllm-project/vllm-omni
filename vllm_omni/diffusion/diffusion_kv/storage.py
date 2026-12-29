# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Shared layer-local KV storage and zero-copy physical block views."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class DiffusionKVBlockStorage:
    """A layer's K/V pages with one canonical block-axis view.

    K and V pages have shape ``[blocks, tokens_per_block, heads, head_dim]``.
    Native caches can use a different physical stride order and keep only the
    canonical block view. Backend-specific slot writers derive any needed flat
    views from these page tensors and own their write-layout constraints.
    """

    keys: torch.Tensor
    values: torch.Tensor
    native_cache: torch.Tensor | None = None

    @classmethod
    def from_native_cache(
        cls,
        cache: torch.Tensor,
        *,
        tokens_per_block: int,
        num_heads: int,
        native_heads_first: bool,
    ) -> DiffusionKVBlockStorage:
        """Adopt packed CUDA or split-K/V native paged-cache layouts."""
        if tokens_per_block <= 0:
            raise ValueError(f"tokens_per_block must be positive, got {tokens_per_block}")
        if cache.ndim == 4:
            if cache.shape[-1] <= 0 or cache.shape[-1] % 2:
                raise ValueError(
                    f"Packed native diffusion KV cache last dimension must split evenly into K/V, got {cache.shape[-1]}"
                )
            key_values = cache.transpose(1, 2).split(cache.shape[-1] // 2, dim=-1)
        elif cache.ndim == 5 and cache.shape[0] == 2:
            key_cache, value_cache = cache.unbind(0)
            key_values = (
                (key_cache.transpose(1, 2), value_cache.transpose(1, 2))
                if native_heads_first
                else (key_cache, value_cache)
            )
        else:
            raise ValueError(
                "Native diffusion KV cache must be a packed four-dimensional tensor or a split five-dimensional "
                f"K/V tensor, got shape={tuple(cache.shape)}"
            )
        if key_values[0].shape[1:3] != (tokens_per_block, num_heads):
            raise ValueError(
                f"Native diffusion KV axes {tuple(key_values[0].shape)} do not match "
                f"tokens_per_block={tokens_per_block}, num_heads={num_heads}"
            )
        return cls(key_values[0], key_values[1], cache)

    def slot_views(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Borrow static, zero-copy flat views for separate K/V slot writes."""
        if self.native_cache is not None:
            raise ValueError("Native diffusion KV storage cannot be used as an AR-Diffusion slot-write pool")
        try:
            keys = self.keys.view(-1, *self.keys.shape[-2:])
            values = self.values.view(-1, *self.values.shape[-2:])
        except RuntimeError as exc:
            raise ValueError("AR-Diffusion KV pages cannot be flattened without a copy") from exc
        torch._dynamo.mark_static_address(keys)
        torch._dynamo.mark_static_address(values)
        return keys, values

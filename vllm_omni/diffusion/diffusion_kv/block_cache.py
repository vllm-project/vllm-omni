# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Worker-owned K/V tensors and zero-copy views over Scheduler block IDs."""

from __future__ import annotations

import torch
from vllm.v1.kv_cache_interface import KVCacheConfig

from vllm_omni.diffusion.diffusion_kv.layout import DiffusionKVBlockLayout
from vllm_omni.diffusion.diffusion_kv.metadata import DiffusionKVMetadata
from vllm_omni.diffusion.diffusion_kv.storage import DiffusionKVBlockStorage


class DiffusionKVBlockCache:
    """Plane-major zero-copy views over one separate K and V backing tensor."""

    def __init__(
        self,
        layout: DiffusionKVBlockLayout,
        kv_cache_config: KVCacheConfig,
        key_backing: torch.Tensor | None,
        value_backing: torch.Tensor | None,
    ) -> None:
        self.layout = layout
        self.kv_cache_config = kv_cache_config
        self.key_backing = key_backing
        self.value_backing = value_backing
        self.planes: list[list[DiffusionKVBlockStorage]] = []
        self.key_pools: list[torch.Tensor] = []
        self.value_pools: list[torch.Tensor] = []
        self._flat: list[list[tuple[torch.Tensor, torch.Tensor]]] = []
        if key_backing is None and value_backing is None:
            return
        if key_backing is None or value_backing is None:
            raise ValueError("K and V backing tensors must either both be present or both be absent")
        self._build_views()

    def _build_views(self) -> None:
        layout = self.layout
        config = self.kv_cache_config
        if config.num_blocks > layout.num_blocks:
            raise ValueError(
                "Scheduler KV block count exceeds the Worker physical pool: "
                f"managed={config.num_blocks}, physical={layout.num_blocks}"
            )
        if len(config.kv_cache_tensors) != 1 or len(config.kv_cache_groups) != 1:
            raise ValueError("AR-Diffusion KV storage requires one tensor and one shared block-table group")

        tensor = config.kv_cache_tensors[0]
        group = config.kv_cache_groups[0]
        layer_names = tensor.layers
        expected_layer_count = layout.num_planes * layout.num_layers
        if len(layer_names) != expected_layer_count or len(set(layer_names)) != expected_layer_count:
            raise ValueError(
                "KVCacheTensor must list every plane-layer pair exactly once: "
                f"expected={expected_layer_count}, configured={len(layer_names)}"
            )
        if set(group.kv_cache_specs) != set(layer_names):
            raise ValueError("KVCacheTensor layers must match the shared KV cache group")
        if group.block_size != layout.tokens_per_block:
            raise ValueError(
                f"KVCacheConfig block size {group.block_size} does not match physical layout {layout.tokens_per_block}"
            )

        assert self.key_backing is not None and self.value_backing is not None
        expected_size = layout.nbytes(self.key_backing.element_size())
        if tensor.size != expected_size:
            raise ValueError(
                f"KVCacheTensor size {tensor.size} does not match physical Worker layout size {expected_size}"
            )
        dtype = self.key_backing.dtype
        for spec in group.kv_cache_specs.values():
            if (
                spec.dtype != dtype
                or spec.block_size != layout.tokens_per_block
                or spec.num_kv_heads != layout.num_heads
                or spec.head_size != layout.head_dim
            ):
                raise ValueError("KVCacheConfig layer spec does not match the physical Worker KV layout")

        if self.value_backing.dtype != dtype or self.value_backing.numel() != self.key_backing.numel():
            raise ValueError("K and V backing tensors must have the same dtype and capacity")
        bytes_per_kv_element = 2 * self.key_backing.element_size()
        if any(value % bytes_per_kv_element for value in (tensor.offset, tensor.layer_stride, tensor.block_stride)):
            raise ValueError("KVCacheTensor offsets and strides must align to separate K/V storage")
        expected_backing_elements = expected_size // bytes_per_kv_element
        if self.key_backing.numel() != expected_backing_elements:
            raise ValueError(
                "K/V backing tensor capacity does not match KVCacheTensor: "
                f"expected={expected_backing_elements}, actual={self.key_backing.numel()}"
            )

        layer_stride = tensor.layer_stride // bytes_per_kv_element
        block_stride = tensor.block_stride // bytes_per_kv_element
        offset = tensor.offset // bytes_per_kv_element
        page_elements = layout.tokens_per_block * layout.num_heads * layout.head_dim
        page_shape = (layout.num_blocks, layout.tokens_per_block, layout.num_heads, layout.head_dim)
        page_strides = (block_stride, layout.num_heads * layout.head_dim, layout.head_dim, 1)
        planes: list[list[DiffusionKVBlockStorage]] = [[] for _ in range(layout.num_planes)]
        for layer_index in range(expected_layer_count):
            storage_offset = offset + layer_index * layer_stride
            storage_end = storage_offset + (layout.num_blocks - 1) * block_stride + page_elements
            if storage_end > expected_backing_elements:
                raise ValueError("KVCacheTensor layer strides exceed the Worker backing tensor")
            keys = self.key_backing.as_strided(page_shape, page_strides, storage_offset)
            values = self.value_backing.as_strided(page_shape, page_strides, storage_offset)
            plane = layer_index // layout.num_layers
            planes[plane].append(DiffusionKVBlockStorage(keys, values))

        flat = [[layer.slot_views() for layer in layers] for layers in planes]
        self.planes = planes
        self._flat = flat
        self.key_pools = [keys for keys, _ in flat[0]]
        self.value_pools = [values for _, values in flat[0]]

    def layer_storage(self, layer_idx: int, plane: int = 0) -> DiffusionKVBlockStorage:
        return self.planes[plane][layer_idx]

    def slot_views(self, layer_idx: int, plane: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        return self._flat[plane][layer_idx]


class DiffusionKVBlockBackend:
    """Own the model's layer/plane storage, including during standalone execution."""

    def __init__(self) -> None:
        self.block_cache: DiffusionKVBlockCache | None = None

    def initialize_block_cache(
        self,
        layout: DiffusionKVBlockLayout,
        *,
        kv_cache_config: KVCacheConfig,
        dtype: torch.dtype,
        device: torch.device | None,
    ) -> None:
        if self.block_cache is not None:
            raise RuntimeError("Diffusion KV block cache is already initialized")
        if len(kv_cache_config.kv_cache_tensors) != 1:
            raise ValueError("Streaming diffusion KV storage requires one KVCacheTensor")
        tensor = kv_cache_config.kv_cache_tensors[0]
        bytes_per_kv_element = 2 * dtype.itemsize
        if tensor.size % bytes_per_kv_element:
            raise ValueError("KVCacheTensor size cannot be split into separate K and V backing tensors")
        backing_elements = tensor.size // bytes_per_kv_element
        key_backing = None if device is None else torch.empty(backing_elements, dtype=dtype, device=device)
        value_backing = None if device is None else torch.empty(backing_elements, dtype=dtype, device=device)
        cache = DiffusionKVBlockCache(layout, kv_cache_config, key_backing, value_backing)
        for plane in cache.planes:
            for layer in plane:
                layer.keys[0].zero_()
                layer.values[0].zero_()
        self.block_cache = cache
        self._last_generation = 0

    def layer_storage(self, layer: int | str, plane: int = 0) -> DiffusionKVBlockStorage:
        if self.block_cache is None or not isinstance(layer, int):
            raise ValueError("Streaming KV requires a local layer index and initialized storage")
        return self.block_cache.layer_storage(layer, plane)

    def install_block_tables(self, metadata: dict[str, DiffusionKVMetadata]) -> dict[str, tuple[int, ...]]:
        """Validate a complete dispatch before advancing its replay watermark."""
        if self.block_cache is None:
            raise RuntimeError("Diffusion KV storage is not initialized")
        config = self.block_cache.kv_cache_config
        tables = {}
        for rid, item in metadata.items():
            if rid != item.request_id or len(item.sequences) != 1 or len(item.sequences[0].block_ids) != 1:
                raise ValueError("Invalid Scheduler KV metadata")
            if item.allocation_generation <= self._last_generation:
                raise ValueError("Stale Scheduler KV allocation generation")
            seq = item.sequences[0]
            ids = tuple(seq.block_ids[0])
            if any(type(i) is not int or not 0 < i < config.num_blocks for i in ids) or len(set(ids)) != len(ids):
                raise ValueError("Invalid Scheduler KV page IDs")
            if seq.seq_len != len(ids) * config.kv_cache_groups[0].block_size:
                raise ValueError("Invalid Scheduler KV table length")
            tables[rid] = ids
        self._last_generation = max(item.allocation_generation for item in metadata.values())
        return tables

    def release_block_cache(self) -> None:
        self.block_cache = None

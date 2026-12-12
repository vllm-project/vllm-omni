# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Post-Ulysses reference-KV cache with layerwise host-to-device prefetch."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.profiler import record_function
from vllm.logger import init_logger

from vllm_omni.diffusion.kv_offload_config import ReferenceKVConfig
from vllm_omni.diffusion.offloader.layerwise_kv_offloader import LayerwiseKVOffloader

_log = init_logger(__name__)


@dataclass
class MiniMaxH3ReferenceKVStats:
    block_cached_layers: int = 0
    refresh_steps: int = 0
    h2d_steps: int = 0
    captured_layers: int = 0
    substituted_layers: int = 0
    h2d_bytes: int = 0
    projection_skipped_layers: int = 0
    projection_skipped_rows: int = 0
    projection_total_rows: int = 0
    prefetched_layers: int = 0
    ready_wait_layers: int = 0
    max_device_staging_bytes: int = 0
    dequantized_layers: int = 0
    quantization_fallbacks: int = 0


class _MiniMaxH3ReferenceKVBase:
    """Request-local refresh schedule and reference-row bookkeeping."""

    stats: MiniMaxH3ReferenceKVStats

    def __init__(
        self,
        *,
        num_layers: int,
        global_reference_rows: int,
        device: torch.device,
        refresh_interval: int,
        pin_memory: bool = True,
        host_quantization: str = "none",
    ) -> None:
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}")
        if global_reference_rows <= 0:
            raise ValueError(f"global_reference_rows must be positive, got {global_reference_rows}")
        if refresh_interval < 0:
            raise ValueError(f"refresh_interval must be >= 0, got {refresh_interval}")
        self.num_layers = int(num_layers)
        self.global_reference_rows = int(global_reference_rows)
        self.device = torch.device(device)
        self.refresh_interval = int(refresh_interval)
        self.pin_memory = bool(pin_memory)
        if host_quantization not in {"none", "fp8", "int8"}:
            raise ValueError(f"host_quantization must be one of none, fp8, int8, got {host_quantization!r}")
        self.host_quantization = host_quantization
        self.stats = MiniMaxH3ReferenceKVStats()

        self._local_sequence_rows: int | None = None
        self._global_sequence_rows: int | None = None
        self._global_non_reference_positions: torch.Tensor | None = None
        self._global_reference_positions: torch.Tensor | None = None
        self._compact_rope_table: torch.Tensor | None = None
        self._step: int | None = None
        self._refresh = False
        self._global_refresh = False
        self._layers_seen: set[int] = set()

    @property
    def _has_host_pool(self) -> bool:
        return False

    @property
    def current_step(self) -> int | None:
        return self._step

    @property
    def reference_epoch(self) -> int:
        if self._step is None:
            raise RuntimeError("no active reference-KV step")
        return self._step // self.refresh_interval if self.refresh_interval > 0 else 0

    @property
    def is_reference_refresh_step(self) -> bool:
        return self._step is not None and self._global_refresh

    @property
    def supports_block_cache_reuse(self) -> bool:
        return True

    def mark_block_cache_skipped(self, layer_indices: list[int]) -> None:
        """Account for a Cache-DiT middle span without reading its reference KV."""
        if self._step is None or self._global_refresh or not self.supports_block_cache_reuse:
            raise RuntimeError("block cache skips are only allowed on reference-KV reuse steps")
        next_layer = len(self._layers_seen)
        if layer_indices != list(range(next_layer, next_layer + len(layer_indices))):
            raise RuntimeError("block cache skips must follow the executed layers in order")
        if any(index >= self.num_layers for index in layer_indices):
            raise IndexError("block cache skip exceeds reference-KV layer count")
        self._layers_seen.update(layer_indices)
        self.stats.block_cached_layers += len(layer_indices)

    def set_global_reference_mask(self, reference_mask: torch.Tensor) -> None:
        """Cache the request-wide target row indices once, before SP sharding."""
        if reference_mask.ndim != 1 or reference_mask.dtype != torch.bool:
            raise ValueError("global reference mask must be a 1-D bool tensor")
        sequence_rows = int(reference_mask.numel())
        if self._global_non_reference_positions is None:
            target_positions = torch.nonzero(~reference_mask, as_tuple=False).view(-1)
            reference_rows = sequence_rows - target_positions.numel()
            if reference_rows != self.global_reference_rows:
                raise ValueError(
                    f"global reference row count mismatch: {reference_rows} != {self.global_reference_rows}"
                )
            self._global_sequence_rows = sequence_rows
            self._global_reference_positions = torch.nonzero(reference_mask, as_tuple=False).view(-1)
            self._global_non_reference_positions = target_positions
        elif sequence_rows != self._global_sequence_rows:
            raise ValueError(
                "global sequence row count changed within one denoise run: "
                f"{sequence_rows} != {self._global_sequence_rows}"
            )

    @property
    def global_non_reference_positions(self) -> torch.Tensor:
        if self._global_non_reference_positions is None:
            raise RuntimeError("global reference mask was not initialized")
        return self._global_non_reference_positions

    @property
    def global_reference_positions(self) -> torch.Tensor:
        if self._global_reference_positions is None:
            raise RuntimeError("global reference mask was not initialized")
        return self._global_reference_positions

    @property
    def compact_rope_table(self) -> torch.Tensor | None:
        return self._compact_rope_table

    def cache_compact_rope_table(self, rope_table: torch.Tensor) -> torch.Tensor:
        if self._compact_rope_table is None:
            self._compact_rope_table = rope_table
        elif (
            self._compact_rope_table.shape != rope_table.shape
            or self._compact_rope_table.dtype != rope_table.dtype
            or self._compact_rope_table.device != rope_table.device
        ):
            raise RuntimeError("compact reference RoPE layout changed within one run")
        return self._compact_rope_table

    @property
    def local_sequence_rows(self) -> int:
        if self._local_sequence_rows is None:
            raise RuntimeError("local sequence size was not initialized")
        return self._local_sequence_rows

    def set_local_sequence_rows(self, rows: int) -> None:
        if rows <= 0:
            raise ValueError("local sequence size must be positive")
        if self._local_sequence_rows is None:
            self._local_sequence_rows = rows
        elif self._local_sequence_rows != rows:
            raise RuntimeError("local sequence size changed within one denoise request")

    @property
    def should_skip_reference_projection(self) -> bool:
        """Whether this global reuse step may compact reference query rows.

        Every rank must compact the same target sequence on reuse steps.
        """
        return self._step is not None and not self._global_refresh

    def record_projection_skip(
        self,
        layer_index: int,
        total_rows: int,
        *,
        projected_rows: int,
    ) -> None:
        if not self.should_skip_reference_projection:
            raise RuntimeError("reference projection skip recorded outside reuse step")
        if not 0 <= layer_index < self.num_layers:
            raise IndexError(f"layer_index {layer_index} outside [0, {self.num_layers})")
        if not 0 <= projected_rows <= total_rows:
            raise ValueError(f"projected_rows must be within [0, {total_rows}], got {projected_rows}")
        self.stats.projection_skipped_layers += 1
        self.stats.projection_skipped_rows += total_rows - projected_rows
        self.stats.projection_total_rows += total_rows

    def _is_refresh_step(self, step: int) -> bool:
        if not self._has_host_pool:
            return True
        return self.refresh_interval > 0 and step % self.refresh_interval == 0


class MiniMaxH3ReferenceKVTier2State(_MiniMaxH3ReferenceKVBase):
    """Layerwise asynchronous H2D staging backed by :class:`LayerwiseKVOffloader`.

    Refresh steps capture the balanced K/V head shard after Ulysses All-to-All.
    Reuse steps prefetch one layer at a time from the pinned host pool. Layer
    ``i + 1`` is submitted immediately after layer ``i`` consumes its slot, so
    its H2D can overlap the current layer's attention and MLP work.
    """

    tier_name = "Tier2"
    stats: MiniMaxH3ReferenceKVStats

    @classmethod
    def from_config(
        cls,
        *,
        config: ReferenceKVConfig | None,
        num_layers: int,
        global_reference_rows: int,
        device: torch.device,
    ) -> MiniMaxH3ReferenceKVTier2State | None:
        if config is None:
            return None
        if config.mode != "on":
            raise ValueError(f"unsupported MiniMax-H3 reference-KV mode: {config.mode!r}")
        if global_reference_rows <= 0:
            _log.info("MiniMax-H3 reference-KV skipped: request has no visual condition rows")
            return None
        if config.kv_refresh_interval == 0:
            _log.warning("MiniMax-H3 reference-KV populate-once mode is lossy with bidirectional attention")
        state = cls(
            num_layers=num_layers,
            global_reference_rows=global_reference_rows,
            device=device,
            refresh_interval=config.kv_refresh_interval,
            ring_size=config.ring_size,
            pin_memory=config.pin_memory,
            host_quantization=config.kv_host_quantization,
        )
        _log.info(
            "MiniMax-H3 reference-KV enabled: layers=%d, global_ref_rows=%d, "
            "refresh_interval=%d, device=%s, ring_size=%d, "
            "host_quantization=%s, skip_reference_projection=True, cache_layout=post_ulysses",
            num_layers,
            global_reference_rows,
            config.kv_refresh_interval,
            device,
            state.ring_size,
            state.host_quantization,
        )
        return state

    def __init__(
        self,
        *,
        num_layers: int,
        global_reference_rows: int,
        device: torch.device,
        refresh_interval: int,
        ring_size: int = 2,
        pin_memory: bool = True,
        host_quantization: str = "none",
    ) -> None:
        if not 2 <= ring_size <= 3:
            raise ValueError(f"ring_size must be 2 or 3, got {ring_size}")
        super().__init__(
            num_layers=num_layers,
            global_reference_rows=global_reference_rows,
            device=device,
            refresh_interval=refresh_interval,
            pin_memory=pin_memory,
            host_quantization=host_quantization,
        )
        self.ring_size = int(ring_size)
        self._offloader = LayerwiseKVOffloader(
            num_layers=self.num_layers,
            device=self.device,
            ring_size=self.ring_size,
            pin_memory=self.pin_memory,
            host_quantization=self.host_quantization,
            head_axis=-2,
            profile_prefix="minimax_h3.ref_kv_tier2",
            log_prefix="MiniMax-H3 reference-KV Tier2",
        )

    @property
    def _has_host_pool(self) -> bool:
        return self._offloader.has_host_pool

    @property
    def effective_host_quantization(self) -> str:
        return self._offloader.effective_host_quantization

    @property
    def host_bytes(self) -> int:
        return self._offloader.host_bytes

    @property
    def device_staging_bytes(self) -> int:
        return self._offloader.device_staging_bytes

    def _sync_offloader_stats(self) -> None:
        off = self._offloader.stats
        self.stats.h2d_bytes = off.h2d_bytes
        self.stats.prefetched_layers = off.prefetched_layers
        self.stats.ready_wait_layers = off.ready_wait_layers
        self.stats.max_device_staging_bytes = off.max_device_staging_bytes
        self.stats.dequantized_layers = off.dequantized_layers
        self.stats.quantization_fallbacks = off.quantization_fallbacks

    def _capture_post_ulysses_layer(
        self,
        layer_index: int,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> None:
        if key.shape != value.shape or key.ndim != 4 or key.shape[0] != 1:
            raise ValueError(
                f"post-Ulysses reference K/V must be matching [1, S, H, D] tensors, got {key.shape} and {value.shape}"
            )
        if self._global_sequence_rows != int(key.shape[1]):
            raise ValueError(f"post-Ulysses sequence length mismatch: {key.shape[1]} != {self._global_sequence_rows}")
        positions = self.global_reference_positions
        reference_k = key[0].index_select(0, positions)
        reference_v = value[0].index_select(0, positions)
        with record_function("minimax_h3.ref_kv_tier2.populate_post_ulysses"):
            self._offloader.write_layer(layer_index, reference_k, reference_v)
        self._sync_offloader_stats()
        self.stats.captured_layers += 1
        self._layers_seen.add(layer_index)

    def process_post_parallel_layer(
        self,
        layer_index: int,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        compact: bool,
        parallel_strategy: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if parallel_strategy not in {"ulysses", "none"}:
            raise NotImplementedError(
                "post-Ulysses MiniMax-H3 reference KV supports pure Ulysses "
                f"or no sequence parallelism, got {parallel_strategy!r}"
            )
        if self._step is None:
            raise RuntimeError("begin_step must be called before processing KV")
        if not 0 <= layer_index < self.num_layers:
            raise IndexError(f"layer_index {layer_index} outside [0, {self.num_layers})")
        if layer_index in self._layers_seen:
            raise RuntimeError(f"MiniMax-H3 layer {layer_index} processed twice in step {self._step}")
        if self._refresh:
            if compact:
                raise RuntimeError("refresh steps must retain reference rows")
            self._capture_post_ulysses_layer(layer_index, key, value)
            return key, value
        if not compact:
            raise RuntimeError("reference-KV reuse must skip reference projection")

        cached_k, cached_v = self.take_cached_reference_layer(layer_index, key)
        if cached_k.shape[0] != self.global_reference_rows:
            raise ValueError(
                f"cached post-Ulysses reference row mismatch: {cached_k.shape[0]} != {self.global_reference_rows}"
            )
        if cached_k.shape[1:] != key.shape[2:]:
            raise ValueError(
                f"cached post-Ulysses reference head layout mismatch: {cached_k.shape[1:]} != {key.shape[2:]}"
            )
        return (
            torch.cat((cached_k.unsqueeze(0), key), dim=1),
            torch.cat((cached_v.unsqueeze(0), value), dim=1),
        )

    def begin_step(self, step: int, *, sigma: float | None = None) -> None:
        del sigma
        if self._step is not None:
            raise RuntimeError(f"reference-KV Tier2 step {self._step} is still active")
        self._step = int(step)
        self._layers_seen.clear()
        self._global_refresh = step == 0 or (self.refresh_interval > 0 and step % self.refresh_interval == 0)
        self._refresh = self._is_refresh_step(step)
        if self._refresh:
            self.stats.refresh_steps += 1
            return
        if not self._offloader.has_host_pool:
            raise RuntimeError("reference-KV Tier2 reuse requested before populate")

        self._offloader.begin_pass()
        self._sync_offloader_stats()
        self.stats.h2d_steps += 1
        _log.info(
            "MiniMax-H3 reference-KV Tier2 layerwise H2D: step=%d, layer_bytes=%d, layers=%d, ring_size=%d",
            step,
            self._offloader.layer_bytes,
            self.num_layers,
            self.ring_size,
        )

    def mark_block_cache_skipped(self, layer_indices: list[int]) -> None:
        super().mark_block_cache_skipped(layer_indices)
        self._offloader.skip_layers(layer_indices)
        self._sync_offloader_stats()

    def take_cached_reference_layer(
        self,
        layer_index: int,
        like: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._step is None or self._global_refresh:
            raise RuntimeError("cached reference K/V requested outside a reuse step")
        if not 0 <= layer_index < self.num_layers:
            raise IndexError(f"layer_index {layer_index} outside [0, {self.num_layers})")
        if layer_index in self._layers_seen:
            raise RuntimeError(f"MiniMax-H3 layer {layer_index} processed twice in step {self._step}")
        if layer_index != len(self._layers_seen):
            raise RuntimeError(
                "Tier2 layerwise prefetch requires sequential layer execution: "
                f"expected {len(self._layers_seen)}, got {layer_index}"
            )
        cached_k, cached_v = self._offloader.read_layer(layer_index, dtype=like.dtype)
        self._sync_offloader_stats()
        self.stats.substituted_layers += 1
        self._layers_seen.add(layer_index)
        return cached_k, cached_v

    def end_step(self) -> None:
        if self._step is None:
            raise RuntimeError("no active reference-KV Tier2 step")
        if len(self._layers_seen) != self.num_layers:
            raise RuntimeError(
                "MiniMax-H3 reference-KV Tier2 saw "
                f"{len(self._layers_seen)}/{self.num_layers} layers in step {self._step}"
            )
        if not self._refresh and self._offloader.is_pass_active:
            self._offloader.end_pass()
        self._step = None
        self._layers_seen.clear()

    def abort_step(self) -> None:
        self._offloader.abort_pass()
        self._sync_offloader_stats()
        self._step = None
        self._layers_seen.clear()

    def close(self) -> None:
        if self._step is not None:
            self.abort_step()
        self._sync_offloader_stats()
        _log.info(
            "MiniMax-H3 reference-KV Tier2 summary: host_bytes=%d, "
            "device_staging_bytes=%d, refresh_steps=%d, h2d_steps=%d, "
            "captured_layers=%d, substituted_layers=%d, block_cached_layers=%d, "
            "prefetched_layers=%d, ready_wait_layers=%d, h2d_bytes=%d, "
            "projection_skipped_layers=%d, projection_skipped_rows=%d, "
            "projection_total_rows=%d, cache_layout=post_ulysses, "
            "host_quantization=%s, effective_host_quantization=%s, "
            "dequantized_layers=%d, quantization_fallbacks=%d",
            self.host_bytes,
            self.device_staging_bytes,
            self.stats.refresh_steps,
            self.stats.h2d_steps,
            self.stats.captured_layers,
            self.stats.substituted_layers,
            self.stats.block_cached_layers,
            self.stats.prefetched_layers,
            self.stats.ready_wait_layers,
            self.stats.h2d_bytes,
            self.stats.projection_skipped_layers,
            self.stats.projection_skipped_rows,
            self.stats.projection_total_rows,
            self.host_quantization,
            self.effective_host_quantization,
            self.stats.dequantized_layers,
            self.stats.quantization_fallbacks,
        )
        self._offloader.close()
        self._local_sequence_rows = None
        self._global_non_reference_positions = None
        self._global_reference_positions = None
        self._global_sequence_rows = None
        self._compact_rope_table = None

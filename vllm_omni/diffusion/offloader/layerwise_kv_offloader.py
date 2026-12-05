# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Model-agnostic layerwise KV cache offloader for diffusion attention.

Owns pinned-host KV pool residency, optional FP8/INT8 host quantization with
probe/fallback, bounded 2- or 3-slot device staging rings, and asynchronous
host-to-device prefetch synchronized by stream events. Model-specific token
masking, sequence-parallel compaction, and refresh policies stay in model
adapters outside this module.

Primary exports:
- :class:`LayerwiseKVOffloader`
- :class:`LayerwiseKVOffloadStats`
"""

from __future__ import annotations

from collections.abc import Collection, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Protocol

import torch
from torch.profiler import record_function
from vllm.logger import init_logger

from vllm_omni.diffusion.kv_offload_config import ReferenceKVConfig
from vllm_omni.platforms import current_omni_platform

_log = init_logger(__name__)

_SUPPORTED_HOST_QUANTIZATIONS = ("none", "fp8", "int8")


class _StreamEvent(Protocol):
    def record(self, stream: object = ...) -> object: ...


class _AsyncStream(Protocol):
    def wait_event(self, event: object) -> object: ...

    def synchronize(self) -> object: ...


@dataclass
class LayerwiseKVOffloadStats:
    """Memory and transfer counters for :class:`LayerwiseKVOffloader`."""

    host_bytes: int = 0
    device_staging_bytes: int = 0
    max_device_staging_bytes: int = 0
    captured_layers: int = 0
    read_passes: int = 0
    read_layers: int = 0
    skipped_layers: int = 0
    prefetched_layers: int = 0
    ready_wait_layers: int = 0
    h2d_bytes: int = 0
    dequantized_layers: int = 0
    quantization_fallbacks: int = 0


class LayerwiseKVOffloader:
    """Layerwise pinned-host KV pool with bounded async H2D staging ring.

    Supports both execution patterns from RFC #7121:

    1. **Populate-once with multi-pass reads** (e.g., isolated reference KV,
       CFG cond/uncond passes, and static/dynamic layer skipping): populate
       layers ``0..L-1`` via :meth:`write_layer`, then run one or more read
       passes delimited by :meth:`begin_pass` / :meth:`end_pass` using either
       :meth:`borrow_layer` (zero-copy scoped lease when unquantized or matching
       storage dtype) or :meth:`read_layer` (caller-owned copy).
    2. **Periodic refresh** (e.g., MiniMax-H3): overwrite layers via
       :meth:`write_layer` on refresh steps and stream them back on reuse
       steps with the same bounded ``ring_size`` GPU staging ring.

    INT8 host quantization stores one symmetric ``float32`` scale per
    ``(K/V, head)`` along ``head_axis``, keeping scale metadata tiny while
    preserving independent dynamic ranges across attention heads. Each layer's
    K/V pair is stored contiguously on host so prefetch executes as one H2D
    copy per layer.
    """

    def __init__(
        self,
        *,
        num_layers: int,
        device: torch.device,
        ring_size: int = 2,
        pin_memory: bool = True,
        host_quantization: str = "none",
        head_axis: int = -2,
        profile_prefix: str = "diffusion.layerwise_kv",
        log_prefix: str = "LayerwiseKVOffloader",
    ) -> None:
        if isinstance(num_layers, bool) or num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}")
        if isinstance(ring_size, bool) or not 2 <= ring_size <= 3:
            raise ValueError(f"ring_size must be 2 or 3, got {ring_size}")
        if host_quantization not in _SUPPORTED_HOST_QUANTIZATIONS:
            raise ValueError(f"host_quantization must be one of none, fp8, int8, got {host_quantization!r}")
        if isinstance(head_axis, bool):
            raise ValueError(f"head_axis must be an integer, got {head_axis!r}")

        self.num_layers = int(num_layers)
        self.device = torch.device(device)
        self.ring_size = int(ring_size)
        self.pin_memory = bool(pin_memory)
        self.host_quantization = host_quantization
        self.effective_host_quantization = host_quantization
        self.head_axis = int(head_axis)
        self._profile_prefix = profile_prefix
        self._log_prefix = log_prefix
        self.stats = LayerwiseKVOffloadStats()

        self._source_dtype: torch.dtype | None = None
        self._kv_shape: tuple[int, ...] | None = None
        self._resolved_head_axis: int | None = None
        self._int8_reduce_dims: tuple[int, ...] = ()
        self._int8_broadcast_shape: tuple[int, ...] = ()

        self._host_pool: torch.Tensor | None = None
        self._host_scale_pool: torch.Tensor | None = None
        self._populated_layers: list[bool] = [False] * self.num_layers
        self._device_ring: torch.Tensor | None = None
        self._device_scale_ring: torch.Tensor | None = None
        self._copy_stream: _AsyncStream | None = None
        self._slot_layers: list[int | None] = [None] * self.ring_size
        self._ready_events: list[_StreamEvent | None] = [None] * self.ring_size
        self._consumed_events: list[_StreamEvent | None] = [None] * self.ring_size
        self._next_slot: int = 0
        self._has_pending_async_reads: bool = False

        self._pass_active: bool = False
        self._cursor: int = 0
        self._predeclared_skips: frozenset[int] = frozenset()
        self._active_borrow_layer: int | None = None

    @classmethod
    def from_config(
        cls,
        *,
        config: ReferenceKVConfig | None,
        num_layers: int,
        device: torch.device,
        head_axis: int = -2,
        profile_prefix: str = "diffusion.layerwise_kv",
        log_prefix: str = "LayerwiseKVOffloader",
    ) -> LayerwiseKVOffloader | None:
        """Build a :class:`LayerwiseKVOffloader` from a validated :class:`ReferenceKVConfig`."""
        if config is None:
            return None
        if config.mode != "on":
            raise ValueError(f"unsupported reference-KV mode: {config.mode!r}")
        return cls(
            num_layers=num_layers,
            device=device,
            ring_size=config.ring_size,
            pin_memory=config.pin_memory,
            host_quantization=config.kv_host_quantization,
            head_axis=head_axis,
            profile_prefix=profile_prefix,
            log_prefix=log_prefix,
        )

    @property
    def has_host_pool(self) -> bool:
        return self._host_pool is not None

    @property
    def is_pass_active(self) -> bool:
        return self._pass_active

    @property
    def kv_shape(self) -> tuple[int, ...] | None:
        return self._kv_shape

    @property
    def host_bytes(self) -> int:
        total = 0
        if self._host_pool is not None:
            total += self._host_pool.numel() * self._host_pool.element_size()
        if self._host_scale_pool is not None:
            total += self._host_scale_pool.numel() * self._host_scale_pool.element_size()
        return total

    @property
    def device_staging_bytes(self) -> int:
        total = 0
        if self._device_ring is not None:
            total += self._device_ring.numel() * self._device_ring.element_size()
        if self._device_scale_ring is not None:
            total += self._device_scale_ring.numel() * self._device_scale_ring.element_size()
        return total

    @property
    def layer_bytes(self) -> int:
        return self.host_bytes // self.num_layers if self._host_pool is not None else 0

    @staticmethod
    def _min_int8_scale(dtype: torch.dtype) -> float:
        fp32_tiny = float(torch.finfo(torch.float32).tiny)
        if dtype.is_floating_point:
            return max(fp32_tiny, float(torch.finfo(dtype).tiny))
        return fp32_tiny

    def _fall_back_to_int8(self, reason: Exception | str) -> None:
        if self.effective_host_quantization == "int8":
            return
        requested = self.effective_host_quantization
        self.effective_host_quantization = "int8"
        self.stats.quantization_fallbacks += 1
        _log.warning(
            "%s %s host quantization is unavailable; falling back to INT8: %s",
            self._log_prefix,
            requested,
            reason,
        )

    def _fall_back_to_none(self, reason: Exception | str) -> None:
        if self.effective_host_quantization == "none":
            return
        requested = self.effective_host_quantization
        self.effective_host_quantization = "none"
        self.stats.quantization_fallbacks += 1
        _log.warning(
            "%s %s host quantization is unavailable; falling back to unquantized host storage: %s",
            self._log_prefix,
            requested,
            reason,
        )

    def _configure_axes(self, like: torch.Tensor) -> None:
        if like.ndim < 2:
            raise ValueError(f"K/V tensors must have at least 2 dimensions, got shape {tuple(like.shape)}")
        axis = self.head_axis if self.head_axis >= 0 else like.ndim + self.head_axis
        if not 0 <= axis < like.ndim:
            raise ValueError(f"head_axis {self.head_axis} is out of bounds for K/V tensor of shape {tuple(like.shape)}")
        self._resolved_head_axis = axis
        pair_ndim = like.ndim + 1
        pair_head_axis = axis + 1
        self._int8_reduce_dims = tuple(d for d in range(1, pair_ndim) if d != pair_head_axis)
        broadcast = [1] * pair_ndim
        broadcast[0] = 2
        broadcast[pair_head_axis] = int(like.shape[axis])
        self._int8_broadcast_shape = tuple(broadcast)

    def _probe_quantization(self, like: torch.Tensor) -> None:
        if self.effective_host_quantization == "fp8":
            fp8_dtype = getattr(torch, "float8_e4m3fn", None)
            if fp8_dtype is None:
                self._fall_back_to_int8("torch.float8_e4m3fn is unavailable")
            else:
                try:
                    probe = like.reshape(-1)[: min(16, like.numel())].to(fp8_dtype)
                    host_probe = probe.to(device="cpu")
                    device_probe = torch.empty(
                        host_probe.shape,
                        dtype=fp8_dtype,
                        device=self.device,
                    )
                    device_probe.copy_(host_probe, non_blocking=False)
                    device_probe.to(dtype=like.dtype)
                except (RuntimeError, NotImplementedError, TypeError) as exc:
                    self._fall_back_to_int8(exc)

        if self.effective_host_quantization != "int8":
            return
        assert self._resolved_head_axis is not None
        try:
            slices = tuple(
                slice(None) if axis in (self._resolved_head_axis, like.ndim - 1) else slice(0, min(2, size))
                for axis, size in enumerate(like.shape)
            )
            sample = like[slices]
            pair = torch.stack((sample, sample), dim=0)
            absmax = pair.abs().amax(dim=self._int8_reduce_dims).to(dtype=torch.float32)
            scales = (absmax / 127.0).clamp_min(self._min_int8_scale(pair.dtype))
            broadcast_scales = scales.to(dtype=pair.dtype).reshape(self._int8_broadcast_shape)
            encoded = pair.div(broadcast_scales).round_().clamp_(-127, 127).to(dtype=torch.int8)
            host_probe = encoded.to(device="cpu")
            device_probe = torch.empty(
                host_probe.shape,
                dtype=torch.int8,
                device=self.device,
            )
            device_probe.copy_(host_probe, non_blocking=False)
            device_scales = scales.to(device=self.device, dtype=like.dtype).reshape(self._int8_broadcast_shape)
            device_probe.to(dtype=like.dtype).mul_(device_scales)
        except (RuntimeError, NotImplementedError, TypeError) as exc:
            self._fall_back_to_none(exc)

    @staticmethod
    def _empty_host_tensor(
        shape: tuple[int, ...],
        *,
        dtype: torch.dtype,
        pin_memory: bool,
        device_type: str,
    ) -> torch.Tensor:
        try:
            return torch.empty(shape, dtype=dtype, device="cpu", pin_memory=pin_memory)
        except RuntimeError:
            if device_type != "cpu" or not pin_memory:
                raise
            return torch.empty(shape, dtype=dtype, device="cpu")

    def _allocate_host_pool(self, sample_k: torch.Tensor) -> None:
        self._configure_axes(sample_k)
        self._probe_quantization(sample_k)
        mode = self.effective_host_quantization
        if mode == "none":
            storage_dtype = sample_k.dtype
        elif mode == "int8":
            storage_dtype = torch.int8
        else:
            storage_dtype = torch.float8_e4m3fn

        shape = (self.num_layers, 2, *sample_k.shape)
        self._host_pool = self._empty_host_tensor(
            shape,
            dtype=storage_dtype,
            pin_memory=self.pin_memory,
            device_type=self.device.type,
        )
        if mode == "int8":
            assert self._resolved_head_axis is not None
            scale_shape = (self.num_layers, 2, int(sample_k.shape[self._resolved_head_axis]))
            self._host_scale_pool = self._empty_host_tensor(
                scale_shape,
                dtype=torch.float32,
                pin_memory=self.pin_memory,
                device_type=self.device.type,
            )
        self._source_dtype = sample_k.dtype
        self._kv_shape = tuple(sample_k.shape)
        self.stats.host_bytes = self.host_bytes
        _log.info(
            "%s host pool allocated: shape=%s, source_dtype=%s, storage_dtype=%s, quantization=%s, pinned=%s, bytes=%d",
            self._log_prefix,
            tuple(self._host_pool.shape),
            sample_k.dtype,
            self._host_pool.dtype,
            mode,
            self._host_pool.is_pinned(),
            self.host_bytes,
        )

    def _encode_pair(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        pair = torch.stack((key, value), dim=0)
        mode = self.effective_host_quantization
        if mode == "none":
            return pair, None
        if mode == "fp8":
            fp8_limit = torch.finfo(torch.float8_e4m3fn).max
            return pair.clamp(-fp8_limit, fp8_limit).to(dtype=torch.float8_e4m3fn), None

        absmax = pair.abs().amax(dim=self._int8_reduce_dims).to(dtype=torch.float32)
        scales = (absmax / 127.0).clamp_min(self._min_int8_scale(pair.dtype))
        broadcast_scales = scales.to(dtype=pair.dtype).reshape(self._int8_broadcast_shape)
        encoded = pair.div(broadcast_scales).round_().clamp_(-127, 127).to(dtype=torch.int8)
        return encoded, scales

    def write_layer(self, layer_index: int, key: torch.Tensor, value: torch.Tensor) -> None:
        """Encode and store a single layer's K/V pair into the host pool.

        Synchronizes the asynchronous copy stream once before overwriting the
        host pool if any async H2D prefetch was submitted since the last sync,
        preventing host-to-host copies from racing with in-flight DMA reads.
        """
        if self._pass_active:
            raise RuntimeError("cannot write layer while a read pass is active")
        if self._active_borrow_layer is not None:
            raise RuntimeError(f"layer {self._active_borrow_layer} borrow is still active")
        if not 0 <= layer_index < self.num_layers:
            raise IndexError(f"layer_index {layer_index} outside [0, {self.num_layers})")
        if key.shape != value.shape or key.dtype != value.dtype:
            raise ValueError(
                "K/V tensors must have matching shape and dtype, "
                f"got {tuple(key.shape)} ({key.dtype}) and {tuple(value.shape)} ({value.dtype})"
            )

        if self._has_pending_async_reads and self._copy_stream is not None:
            self._copy_stream.synchronize()
            self._has_pending_async_reads = False

        if self._host_pool is None:
            self._allocate_host_pool(key)
        assert self._host_pool is not None
        assert self._kv_shape is not None
        if tuple(key.shape) != self._kv_shape:
            raise ValueError(f"K/V shape changed: expected {self._kv_shape}, got {tuple(key.shape)}")
        if key.dtype != self._source_dtype:
            raise ValueError(f"K/V dtype changed: expected {self._source_dtype}, got {key.dtype}")

        encoded, scales = self._encode_pair(key, value)
        with record_function(f"{self._profile_prefix}.write_layer"):
            self._host_pool[layer_index].copy_(encoded, non_blocking=False)
            if scales is not None:
                if self._host_scale_pool is None:
                    raise RuntimeError("INT8 host scale pool is missing")
                self._host_scale_pool[layer_index].copy_(scales, non_blocking=False)
        self._populated_layers[layer_index] = True
        self.stats.captured_layers += 1

    def _ensure_device_ring(self) -> None:
        if self._device_ring is not None:
            return
        if self._host_pool is None:
            raise RuntimeError("device ring allocation requested before host pool population")
        shape = (self.ring_size, 2, *self._host_pool.shape[2:])
        self._device_ring = torch.empty(
            shape,
            dtype=self._host_pool.dtype,
            device=self.device,
        )
        if self._host_scale_pool is not None:
            scale_shape = (
                self.ring_size,
                self._host_scale_pool.shape[1],
                *self._host_scale_pool.shape[2:],
            )
            self._device_scale_ring = torch.empty(
                scale_shape,
                dtype=self._host_scale_pool.dtype,
                device=self.device,
            )
        if self.device.type != "cpu":
            try:
                self._copy_stream = current_omni_platform.Stream()
            except (RuntimeError, NotImplementedError, AttributeError) as exc:
                _log.warning(
                    "%s could not create an asynchronous copy stream; falling back to synchronous layerwise H2D: %s",
                    self._log_prefix,
                    exc,
                )
                self._copy_stream = None
        staging_bytes = self.device_staging_bytes
        self.stats.device_staging_bytes = staging_bytes
        self.stats.max_device_staging_bytes = max(
            self.stats.max_device_staging_bytes,
            staging_bytes,
        )
        _log.info(
            "%s device ring allocated: shape=%s, bytes=%d, ring_size=%d, quantization=%s",
            self._log_prefix,
            tuple(self._device_ring.shape),
            staging_bytes,
            self.ring_size,
            self.effective_host_quantization,
        )

    def _find_staged_slot(self, layer_index: int) -> int | None:
        for slot, staged_layer in enumerate(self._slot_layers):
            if staged_layer == layer_index:
                return slot
        return None

    def _prefetch_layer(self, layer_index: int) -> None:
        if self._host_pool is None or self._device_ring is None:
            raise RuntimeError("prefetch requested before pool and device ring allocation")
        if not self._populated_layers[layer_index]:
            raise RuntimeError(f"layer {layer_index} was not populated before read pass")
        if self._find_staged_slot(layer_index) is not None:
            return

        slot = self._next_slot
        self._next_slot = (self._next_slot + 1) % self.ring_size
        consumed = self._consumed_events[slot]
        host_layer = self._host_pool[layer_index]
        device_slot = self._device_ring[slot]
        host_scales = self._host_scale_pool[layer_index] if self._host_scale_pool is not None else None
        device_scales = self._device_scale_ring[slot] if self._device_scale_ring is not None else None

        with record_function(f"{self._profile_prefix}.prefetch"):
            if self._copy_stream is None:
                device_slot.copy_(host_layer, non_blocking=False)
                if host_scales is not None:
                    assert device_scales is not None
                    device_scales.copy_(host_scales, non_blocking=False)
                ready: _StreamEvent | None = None
            else:
                try:
                    if consumed is not None:
                        self._copy_stream.wait_event(consumed)
                    async_ready: _StreamEvent = current_omni_platform.Event()
                    with current_omni_platform.stream(self._copy_stream):
                        device_slot.copy_(
                            host_layer,
                            non_blocking=host_layer.is_pinned(),
                        )
                        if host_scales is not None:
                            assert device_scales is not None
                            device_scales.copy_(
                                host_scales,
                                non_blocking=host_scales.is_pinned(),
                            )
                        async_ready.record(self._copy_stream)
                    ready = async_ready
                    self._has_pending_async_reads = True
                except (RuntimeError, NotImplementedError, AttributeError) as exc:
                    _log.warning(
                        "%s asynchronous prefetch failed at layer %d; falling back to synchronous layerwise H2D: %s",
                        self._log_prefix,
                        layer_index,
                        exc,
                    )
                    try:
                        self._copy_stream.synchronize()
                    except Exception as sync_exc:
                        raise RuntimeError(
                            "async prefetch failed and the copy stream could not be synchronized safely"
                        ) from sync_exc
                    self._copy_stream = None
                    self._has_pending_async_reads = False
                    device_slot.copy_(host_layer, non_blocking=False)
                    if host_scales is not None:
                        assert device_scales is not None
                        device_scales.copy_(host_scales, non_blocking=False)
                    ready = None

        self._slot_layers[slot] = layer_index
        self._ready_events[slot] = ready
        self._consumed_events[slot] = None
        self.stats.prefetched_layers += 1
        copied = host_layer.numel() * host_layer.element_size()
        if host_scales is not None:
            copied += host_scales.numel() * host_scales.element_size()
        self.stats.h2d_bytes += copied

    def _advance_past_predeclared_skips(self) -> None:
        while self._cursor < self.num_layers and self._cursor in self._predeclared_skips:
            self._cursor += 1
            self.stats.skipped_layers += 1

    def begin_pass(self, *, skip_layers: Collection[int] = ()) -> None:
        """Start a sequential read pass over layers ``0..num_layers-1``.

        ``skip_layers`` may pre-declare layers that will not be read in this
        pass (for example, Wan-Animate-2 SLG skipped layers), avoiding
        unnecessary H2D transfers for those layers.
        """
        if self._pass_active:
            raise RuntimeError("a layerwise KV read pass is already active")
        if self._host_pool is None:
            raise RuntimeError("layerwise KV read pass requested before populate")

        validated_skips: set[int] = set()
        for raw_idx in skip_layers:
            if isinstance(raw_idx, bool) or not isinstance(raw_idx, int):
                raise ValueError(f"skip_layers entries must be integers, got {raw_idx!r}")
            if not 0 <= raw_idx < self.num_layers:
                raise IndexError(f"skip layer index {raw_idx} outside [0, {self.num_layers})")
            validated_skips.add(raw_idx)

        self._ensure_device_ring()
        self._pass_active = True
        self._cursor = 0
        self._predeclared_skips = frozenset(validated_skips)
        self._slot_layers = [None] * self.ring_size
        self._ready_events = [None] * self.ring_size
        self._next_slot = 0
        self.stats.read_passes += 1

        self._advance_past_predeclared_skips()
        if self._cursor < self.num_layers:
            self._prefetch_layer(self._cursor)

    def skip_layers(self, layer_indices: Sequence[int]) -> None:
        """Dynamically skip a contiguous span starting at the current cursor.

        Used when skipping is decided mid-pass (e.g., Cache-DiT middle-block
        reuse) and could not be pre-declared in :meth:`begin_pass`.
        """
        if not self._pass_active:
            raise RuntimeError("skip_layers is only allowed during an active read pass")
        if self._active_borrow_layer is not None:
            raise RuntimeError(f"cannot skip layers while layer {self._active_borrow_layer} is borrowed")
        indices = list(layer_indices)
        if not indices:
            return
        expected = list(range(self._cursor, self._cursor + len(indices)))
        if indices != expected:
            raise RuntimeError(
                f"skip_layers must match sequential layers starting at {self._cursor}: "
                f"expected {expected}, got {indices}"
            )
        if indices[-1] >= self.num_layers:
            raise IndexError(f"skip layer index {indices[-1]} exceeds layer count {self.num_layers}")

        for idx in indices:
            staged_slot = self._find_staged_slot(idx)
            if staged_slot is not None:
                self._slot_layers[staged_slot] = None
                self._ready_events[staged_slot] = None

        self._cursor += len(indices)
        self.stats.skipped_layers += len(indices)
        self._advance_past_predeclared_skips()
        if self._cursor < self.num_layers:
            self._prefetch_layer(self._cursor)

    def _prepare_layer_slot(
        self,
        layer_index: int,
        *,
        dtype: torch.dtype | None,
    ) -> tuple[int, torch.dtype, _AsyncStream | None]:
        if not self._pass_active:
            raise RuntimeError("layerwise KV read requested outside an active pass")
        if self._active_borrow_layer is not None:
            raise RuntimeError(f"layer {self._active_borrow_layer} borrow is still active")
        if not 0 <= layer_index < self.num_layers:
            raise IndexError(f"layer_index {layer_index} outside [0, {self.num_layers})")
        if layer_index != self._cursor:
            if layer_index in self._predeclared_skips:
                raise RuntimeError(f"layer {layer_index} was declared skipped in begin_pass (expected {self._cursor})")
            raise RuntimeError(
                f"layerwise prefetch requires sequential layer execution: expected {self._cursor}, got {layer_index}"
            )
        if self._device_ring is None:
            raise RuntimeError("device staging ring is missing on an active read pass")

        slot = self._find_staged_slot(layer_index)
        if slot is None:
            raise RuntimeError(f"layer {layer_index} is not staged in the device ring")

        target_dtype = self._source_dtype if dtype is None else dtype
        assert target_dtype is not None

        ready = self._ready_events[slot]
        compute_stream: _AsyncStream | None = None
        if ready is not None:
            stream: _AsyncStream = current_omni_platform.current_stream()
            with record_function(f"{self._profile_prefix}.wait"):
                stream.wait_event(ready)
            compute_stream = stream
            self.stats.ready_wait_layers += 1
            self._ready_events[slot] = None
        return slot, target_dtype, compute_stream

    def _materialize_slot(
        self,
        slot: int,
        *,
        target_dtype: torch.dtype,
        allow_zero_copy: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self._device_ring is not None
        mode = self.effective_host_quantization
        slot_view = self._device_ring[slot]
        if mode == "none":
            if slot_view.dtype == target_dtype:
                payload = slot_view if allow_zero_copy else slot_view.clone()
            else:
                payload = slot_view.to(dtype=target_dtype)
            return payload[0], payload[1]
        if mode == "fp8":
            if slot_view.dtype == target_dtype:
                payload = slot_view if allow_zero_copy else slot_view.clone()
            else:
                payload = slot_view.to(dtype=target_dtype)
                self.stats.dequantized_layers += 1
            return payload[0], payload[1]

        if self._device_scale_ring is None:
            raise RuntimeError("INT8 device scale ring is missing")
        scales = self._device_scale_ring[slot].to(dtype=target_dtype).reshape(self._int8_broadcast_shape)
        payload = slot_view.to(dtype=target_dtype, copy=True)
        payload.mul_(scales)
        self.stats.dequantized_layers += 1
        return payload[0], payload[1]

    def _record_consumed(self, slot: int, compute_stream: _AsyncStream | None) -> None:
        if compute_stream is not None:
            consumed: _StreamEvent = current_omni_platform.Event()
            consumed.record(compute_stream)
            self._consumed_events[slot] = consumed
        elif self._copy_stream is not None:
            stream = current_omni_platform.current_stream()
            consumed = current_omni_platform.Event()
            consumed.record(stream)
            self._consumed_events[slot] = consumed
        else:
            self._consumed_events[slot] = None

    def _next_active_layer(self, start: int) -> int | None:
        idx = start
        while idx < self.num_layers and idx in self._predeclared_skips:
            idx += 1
        return idx if idx < self.num_layers else None

    def _finish_layer(self, slot: int, compute_stream: _AsyncStream | None) -> None:
        self._record_consumed(slot, compute_stream)
        self._slot_layers[slot] = None
        self.stats.read_layers += 1
        self._cursor += 1
        self._advance_past_predeclared_skips()
        if self._cursor < self.num_layers:
            self._prefetch_layer(self._cursor)

    def read_layer(
        self,
        layer_index: int,
        *,
        dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Wait for ``layer_index`` and return caller-owned ``(k, v)`` tensors.

        When the staging ring already matches ``dtype`` (unquantized storage or
        FP8 read as FP8), this clones the slot before advancing the ring so
        callers may hold the returned tensors beyond the current layer. Use
        :meth:`borrow_layer` to avoid that copy on hot paths.
        """
        slot, target_dtype, compute_stream = self._prepare_layer_slot(layer_index, dtype=dtype)
        with record_function(f"{self._profile_prefix}.read_layer"):
            key, value = self._materialize_slot(slot, target_dtype=target_dtype, allow_zero_copy=False)
        self._finish_layer(slot, compute_stream)
        return key, value

    @contextmanager
    def borrow_layer(
        self,
        layer_index: int,
        *,
        dtype: torch.dtype | None = None,
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Yield a scoped ``(k, v)`` view guarded until the context exits.

        When the staging ring already matches ``dtype``, this avoids an extra
        GPU ``.clone()``. Because ``ring_size >= 2``, the next non-skipped
        layer is prefetched into a distinct staging slot before yielding so its
        H2D transfer overlaps both the current layer's attention and MLP work.
        The borrowed slot's ``consumed`` event is recorded on context exit so
        no future prefetch can overwrite it while caller kernels are in flight.
        """
        slot, target_dtype, compute_stream = self._prepare_layer_slot(layer_index, dtype=dtype)
        with record_function(f"{self._profile_prefix}.borrow_layer"):
            key, value = self._materialize_slot(slot, target_dtype=target_dtype, allow_zero_copy=True)
        next_layer = self._next_active_layer(layer_index + 1)
        if next_layer is not None and self._find_staged_slot(next_layer) is None:
            if self._next_slot == slot:
                raise RuntimeError(
                    f"layerwise prefetch slot collision between borrowed layer {layer_index} and layer {next_layer}"
                )
            self._prefetch_layer(next_layer)
        self._active_borrow_layer = layer_index
        completed = False
        try:
            yield key, value
            completed = True
        finally:
            self._active_borrow_layer = None
            if completed:
                self._finish_layer(slot, compute_stream)
            else:
                self._record_consumed(slot, compute_stream)

    def end_pass(self) -> None:
        """Finish the active read pass after all layers have been read or skipped."""
        if not self._pass_active:
            raise RuntimeError("no active layerwise KV read pass")
        if self._active_borrow_layer is not None:
            raise RuntimeError(f"cannot end pass while layer {self._active_borrow_layer} is still borrowed")
        if self._cursor != self.num_layers:
            raise RuntimeError(f"layerwise KV read pass saw {self._cursor}/{self.num_layers} layers")
        self._pass_active = False
        self._cursor = 0
        self._predeclared_skips = frozenset()

    def abort_pass(self) -> None:
        """Synchronize the copy stream and release transient device staging state.

        Retains the populated host pool so subsequent requests or retries can
        re-allocate the device staging ring without repopulating from scratch.
        """
        if self._copy_stream is not None:
            try:
                self._copy_stream.synchronize()
            except RuntimeError:
                _log.debug("%s copy-stream cleanup failed", self._log_prefix, exc_info=True)
        self._device_ring = None
        self._device_scale_ring = None
        self._copy_stream = None
        self._slot_layers = [None] * self.ring_size
        self._ready_events = [None] * self.ring_size
        self._consumed_events = [None] * self.ring_size
        self._next_slot = 0
        self._has_pending_async_reads = False
        self._pass_active = False
        self._cursor = 0
        self._predeclared_skips = frozenset()
        self._active_borrow_layer = None
        self.stats.device_staging_bytes = 0

    def close(self) -> None:
        """Synchronize in-flight transfers and release both device and host pools."""
        self.abort_pass()
        self._host_pool = None
        self._host_scale_pool = None
        self._populated_layers = [False] * self.num_layers
        self._source_dtype = None
        self._kv_shape = None
        self._resolved_head_axis = None
        self._int8_reduce_dims = ()
        self._int8_broadcast_shape = ()
        self.stats.host_bytes = 0

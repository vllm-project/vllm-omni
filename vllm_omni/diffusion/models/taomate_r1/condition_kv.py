# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Phase-keyed condition K/V of the TaoMate-R1 continuation bank.

Condition (text + reference) rows attend only to condition rows, and their
timesteps depend only on the forward phase: every chunk runs the same three
student sigmas and the sigma-zero clean commit. With one LoRA bank, a phase's
condition K/V are therefore the same in every chunk that uses the bank. The
first warm chunk stores them from its full forwards; later warm chunks run the
media rows only and restore the condition rows into the segmented staging.

The storage lives in GPU memory, or in pinned host memory (``host_quantization``
set). The host tier copies on a side stream: a store waits for the forward that
filled the staging, and the next forward waits for the store. A restore issues
every layer's host-to-device copy up front, and each layer's attention waits
only for its own layer (``wait_layer``), so the copies overlap the earlier
layers' compute. FP8 and INT8 host storage are dequantized on the copy stream
into the staging rows.
"""

from __future__ import annotations

import weakref

import torch
from vllm.logger import init_logger

from vllm_omni.experimental.ar_diffusion.kv_cache.segmented import ARDiffusionSegmentedKVState
from vllm_omni.platforms import current_omni_platform

logger = init_logger(__name__)

HOST_QUANTIZATIONS = ("none", "fp8", "int8")
_RING_SLOTS = 2


def _storage_dtype(dtype: torch.dtype, host_quantization: str | None) -> torch.dtype:
    if host_quantization == "fp8":
        return torch.float8_e4m3fn
    if host_quantization == "int8":
        return torch.int8
    return dtype


def _encode(pair: torch.Tensor, host_quantization: str) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Quantize a ``[2, rows, heads, dim]`` K/V pair for host storage."""
    if host_quantization == "none":
        return pair, None
    if host_quantization == "fp8":
        limit = torch.finfo(torch.float8_e4m3fn).max
        return pair.clamp(-limit, limit).to(torch.float8_e4m3fn), None
    # One symmetric scale per (K/V, head), as in the MiniMax-H3 reference-KV tier.
    absmax = pair.abs().amax(dim=(1, 3)).to(torch.float32)
    scales = (absmax / 127.0).clamp_min(torch.finfo(torch.float32).tiny)
    encoded = torch.round(pair / scales.to(pair.dtype)[:, None, :, None]).clamp_(-127, 127).to(torch.int8)
    return encoded, scales


def _unregister_host_memory(storage: torch.Tensor) -> None:
    torch.cuda.cudart().cudaHostUnregister(storage.data_ptr())


def _register_host_memory(storage: torch.Tensor) -> None:
    """Page-lock ``storage`` at its exact size.

    ``pin_memory=True`` goes through PyTorch's pinned allocator, which rounds
    every block up to a power of two: a 34 GiB pool would lock 64 GiB.
    """
    nbytes = storage.numel() * storage.element_size()
    error = int(torch.cuda.cudart().cudaHostRegister(storage.data_ptr(), nbytes, 0))
    if error != 0:
        raise RuntimeError(f"cudaHostRegister of {nbytes} bytes failed with cudaError {error}")


class R1ConditionKVCache:
    """Worker-wide storage for one session's condition K/V, one entry per forward phase.

    The storage holds ``capacity_rows`` rows of this rank's head shard for every
    layer and phase. A session whose condition rows exceed it runs uncached.
    ``host_quantization`` None keeps the storage on the device; "none", "fp8"
    or "int8" keep it in pinned host memory in that format.
    """

    def __init__(
        self,
        *,
        phases: int,
        num_layers: int,
        capacity_rows: int,
        heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
        host_quantization: str | None = None,
    ) -> None:
        if phases <= 0 or num_layers <= 0 or capacity_rows <= 0:
            raise ValueError("Condition K/V cache needs positive phases, layers and capacity")
        if host_quantization is not None and host_quantization not in HOST_QUANTIZATIONS:
            raise ValueError(f"host_quantization must be one of {HOST_QUANTIZATIONS}, got {host_quantization!r}")
        self.phases = int(phases)
        self.num_layers = int(num_layers)
        self.capacity_rows = int(capacity_rows)
        self.heads = int(heads)
        self.head_dim = int(head_dim)
        self.dtype = dtype
        self.device = torch.device(device)
        self.host_quantization = host_quantization
        self._storage: torch.Tensor | None = None
        self._scales: torch.Tensor | None = None
        self._ring: torch.Tensor | None = None
        self._copy_stream = None
        self._layer_ready: list | None = None
        self._owner: str | None = None
        self._rows = 0
        self._ready = [False] * self.phases

    @staticmethod
    def storage_bytes(
        *,
        phases: int,
        num_layers: int,
        capacity_rows: int,
        heads: int,
        head_dim: int,
        dtype: torch.dtype,
        host_quantization: str | None = None,
    ) -> int:
        """Bytes of the K/V storage, on the device or in host memory."""
        element = torch.empty((), dtype=_storage_dtype(dtype, host_quantization)).element_size()
        return phases * num_layers * 2 * capacity_rows * heads * head_dim * element

    @staticmethod
    def device_bytes(
        *,
        phases: int,
        num_layers: int,
        capacity_rows: int,
        heads: int,
        head_dim: int,
        dtype: torch.dtype,
        host_quantization: str | None = None,
    ) -> int:
        """GPU memory the cache holds per session."""
        if host_quantization is None:
            return R1ConditionKVCache.storage_bytes(
                phases=phases,
                num_layers=num_layers,
                capacity_rows=capacity_rows,
                heads=heads,
                head_dim=head_dim,
                dtype=dtype,
            )
        element = torch.empty((), dtype=dtype).element_size()
        layer_pair = 2 * capacity_rows * heads * head_dim
        if host_quantization == "none":
            return 0
        # Restore ring plus one layer's quantization/dequantization temporaries.
        return _RING_SLOTS * layer_pair + 2 * layer_pair * element

    @property
    def offloaded(self) -> bool:
        return self.host_quantization is not None

    def claim(self, session_id: str, rows: int) -> bool:
        """Hand the cache to ``session_id``; False when its condition rows do not fit."""
        self._sync_copies()
        self._owner = None
        self._ready = [False] * self.phases
        if rows > self.capacity_rows:
            return False
        if self._storage is None:
            self._allocate()
        self._owner = session_id
        self._rows = int(rows)
        return True

    def release(self, session_id: str) -> None:
        if self._owner == session_id:
            self._sync_copies()
            self._owner = None
            self._ready = [False] * self.phases

    def owns(self, session_id: str) -> bool:
        return self._owner == session_id

    def ready(self, session_id: str, phase: int) -> bool:
        return self._owner == session_id and self._ready[phase]

    def store(self, session_id: str, phase: int, segmented: ARDiffusionSegmentedKVState) -> None:
        """Copy the condition rows a full forward left in the staging."""
        self._check_owner(session_id)
        assert self._storage is not None
        if self._copy_stream is None:
            self._store_layers(phase, segmented)
        else:
            compute = current_omni_platform.current_stream()
            filled = current_omni_platform.Event()
            filled.record(compute)
            self._copy_stream.wait_event(filled)
            with current_omni_platform.stream(self._copy_stream):
                self._store_layers(phase, segmented)
            stored = current_omni_platform.Event()
            stored.record(self._copy_stream)
            # The next forward overwrites the staging rows the copies read.
            compute.wait_event(stored)
        self._ready[phase] = True

    def restore(self, session_id: str, phase: int, segmented: ARDiffusionSegmentedKVState) -> None:
        """Write a stored phase into the staging before a media-only forward.

        With the host tier on a GPU the copies run asynchronously; call
        ``wait_layer`` before a layer reads its condition rows.
        """
        if not self.ready(session_id, phase):
            raise RuntimeError(f"Condition K/V phase {phase} is not stored for session {session_id!r}")
        assert self._storage is not None
        if self._copy_stream is None:
            for layer in range(self.num_layers):
                self._restore_layer(phase, layer, segmented)
            return
        compute = current_omni_platform.current_stream()
        free = current_omni_platform.Event()
        free.record(compute)
        # The previous forward may still read the staging rows.
        self._copy_stream.wait_event(free)
        events = []
        with current_omni_platform.stream(self._copy_stream):
            for layer in range(self.num_layers):
                self._restore_layer(phase, layer, segmented)
                event = current_omni_platform.Event()
                event.record(self._copy_stream)
                events.append(event)
        self._layer_ready = events

    def wait_layer(self, layer: int) -> None:
        """Make the compute stream wait for ``layer``'s restored condition rows."""
        if self._layer_ready is not None:
            current_omni_platform.current_stream().wait_event(self._layer_ready[layer])

    def _allocate(self) -> None:
        shape = (self.phases, self.num_layers, 2, self.capacity_rows, self.heads, self.head_dim)
        if not self.offloaded:
            self._storage = torch.empty(shape, dtype=self.dtype, device=self.device)
            return
        pin = self.device.type != "cpu"
        storage_dtype = _storage_dtype(self.dtype, self.host_quantization)
        register = self.device.type == "cuda"
        storage = torch.empty(shape, dtype=storage_dtype, device="cpu", pin_memory=pin and not register)
        if register:
            _register_host_memory(storage)
        scales = ring = copy_stream = None
        try:
            if self.host_quantization == "int8":
                scales = torch.empty(
                    (self.phases, self.num_layers, 2, self.heads), dtype=torch.float32, device="cpu", pin_memory=pin
                )
            if self.host_quantization != "none":
                ring = torch.empty(
                    (_RING_SLOTS, 2, self.capacity_rows, self.heads, self.head_dim),
                    dtype=storage_dtype,
                    device=self.device,
                )
            if self.device.type != "cpu":
                copy_stream = current_omni_platform.Stream()
            if register:
                weakref.finalize(self, _unregister_host_memory, storage)
        except BaseException:
            if register:
                _unregister_host_memory(storage)
            raise

        # claim() treats non-null storage as a fully initialized pool.
        self._scales = scales
        self._ring = ring
        self._copy_stream = copy_stream
        self._storage = storage
        logger.info(
            "TaoMate-R1 condition K/V host tier: %.2f GiB pinned (%s), device ring %.2f GiB",
            self._storage.numel() * self._storage.element_size() / 2**30,
            self.host_quantization,
            0 if self._ring is None else self._ring.numel() * self._ring.element_size() / 2**30,
        )

    def _store_layers(self, phase: int, segmented: ARDiffusionSegmentedKVState) -> None:
        assert self._storage is not None
        rows = self._rows
        for layer in range(self.num_layers):
            key, value = segmented.condition_views(layer)
            self._check_rows(key)
            # K and V separately: each is one contiguous block of the storage.
            target_key = self._storage[phase, layer, 0, :rows]
            target_value = self._storage[phase, layer, 1, :rows]
            if not self.offloaded or self.host_quantization == "none":
                target_key.copy_(key, non_blocking=True)
                target_value.copy_(value, non_blocking=True)
                continue
            encoded, scales = _encode(torch.stack((key, value)), self.host_quantization)
            target_key.copy_(encoded[0], non_blocking=True)
            target_value.copy_(encoded[1], non_blocking=True)
            if scales is not None:
                assert self._scales is not None
                self._scales[phase, layer].copy_(scales, non_blocking=True)

    def _restore_layer(self, phase: int, layer: int, segmented: ARDiffusionSegmentedKVState) -> None:
        assert self._storage is not None
        rows = self._rows
        key, value = segmented.condition_views(layer)
        self._check_rows(key)
        source_key = self._storage[phase, layer, 0, :rows]
        source_value = self._storage[phase, layer, 1, :rows]
        if self._ring is None:
            key.copy_(source_key, non_blocking=True)
            value.copy_(source_value, non_blocking=True)
            return
        # Same-stream order keeps a slot's dequantization ahead of its next fill.
        staged = self._ring[layer % _RING_SLOTS, :, :rows]
        staged[0].copy_(source_key, non_blocking=True)
        staged[1].copy_(source_value, non_blocking=True)
        if self.host_quantization == "fp8":
            key.copy_(staged[0])
            value.copy_(staged[1])
            return
        assert self._scales is not None
        scales = self._scales[phase, layer].to(self.device, non_blocking=True).to(self.dtype)
        key.copy_(staged[0].to(self.dtype) * scales[0][None, :, None])
        value.copy_(staged[1].to(self.dtype) * scales[1][None, :, None])

    def _sync_copies(self) -> None:
        self._layer_ready = None
        if self._copy_stream is not None:
            self._copy_stream.synchronize()

    def _check_owner(self, session_id: str) -> None:
        if self._owner != session_id:
            raise RuntimeError(f"Condition K/V cache is not held by session {session_id!r}")

    def _check_rows(self, key: torch.Tensor) -> None:
        if int(key.shape[0]) != self._rows:
            raise RuntimeError(f"Staged condition rows {int(key.shape[0])} != cached rows {self._rows}")


__all__ = ["HOST_QUANTIZATIONS", "R1ConditionKVCache"]

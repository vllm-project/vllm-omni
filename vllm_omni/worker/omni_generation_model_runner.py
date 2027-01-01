# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""OmniGenerationModelRunner — non-autoregressive stage runner on MR V2.

Used for stages like Code2Wav that convert codec codes to audio waveforms.
The runner publishes audio through ``multimodal_outputs`` without sampling
tokens. It inherits intermediate buffers and lifecycle hooks from
``OmniGPUModelRunner``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from contextlib import nullcontext
from dataclasses import replace
from threading import Lock, RLock
from typing import Any

import numpy as np
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.all2all_utils import (
    get_ep_all2all_manager,
)
from vllm.utils.torch_utils import PIN_MEMORY
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.outputs import AsyncModelRunnerOutput, KVConnectorOutput, ModelRunnerOutput
from vllm.v1.worker.gpu.model_runner import (
    BatchDescriptor,
    ExecuteModelState,
    IntermediateTensors,
)

from vllm_omni.core.sched.output import OmniCachedRequestData, OmniNewRequestData
from vllm_omni.data_entry_keys import flatten_payload
from vllm_omni.model_executor.models.output_templates import OmniOutput
from vllm_omni.outputs import OmniModelRunnerOutput
from vllm_omni.worker.omni_ar_model_runner import (
    _async_copy_mm,
    _async_copy_tensor,
    _ensure_tensor_values,
    _OwnedTensorTracker,
)
from vllm_omni.worker.omni_model_runner import (
    OmniGPUModelRunner,
)

logger = init_logger(__name__)


def _contains_cuda_tensor(value: Any) -> bool:
    """Return whether a nested output payload still owns CUDA storage."""
    if isinstance(value, torch.Tensor):
        return value.is_cuda
    if isinstance(value, dict):
        return any(_contains_cuda_tensor(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_cuda_tensor(v) for v in value)
    return False


def check_exact_input_shape(model: Any, input_ids: torch.Tensor | None, num_tokens: int) -> None:
    """Enforce ``requires_exact_input_shape`` (#6712).

    Such models split the flat ``input_ids`` by per-request
    ``seq_token_counts``, so padding rows would misalign every request.
    Dispatch eagerly and require the exact batch size.
    """
    if input_ids is None or not getattr(model, "requires_exact_input_shape", False):
        return
    if int(input_ids.shape[0]) != int(num_tokens):
        raise RuntimeError(
            f"{type(model).__name__} requires an exact input shape: got {int(input_ids.shape[0])} "
            f"input ids for {int(num_tokens)} scheduled tokens"
        )


_MISALIGNED_GENERATION_VALUE = object()


def _materialize_generation_value(
    value: Any,
    req_index: int,
    num_reqs: int,
    *,
    top_level: bool = True,
    copy_cpu: bool = True,
    payload_key: str | None = None,
    owned_tensors: _OwnedTensorTracker | None = None,
) -> Any:
    """Recursively select and own one request's generation payload."""
    if isinstance(value, torch.Tensor):
        if value.ndim > 0 and value.shape[0] == num_reqs:
            value = value[req_index]
        need_copy = copy_cpu and value.device.type == "cpu"
        reused_storage = not need_copy and value.device.type == "cpu" and value.is_contiguous()
        result = value.detach().to(device="cpu", copy=need_copy).contiguous()
        if owned_tensors is not None and reused_storage:
            result = owned_tensors.claim(result, source_id=id(value))
        return result
    if isinstance(value, dict):
        out: dict[Any, Any] = {}
        for key, item in value.items():
            sub_key = f"{payload_key}.{key}" if payload_key else str(key)
            materialized = _materialize_generation_value(
                item,
                req_index,
                num_reqs,
                top_level=False,
                copy_cpu=copy_cpu,
                payload_key=sub_key,
                owned_tensors=owned_tensors,
            )
            if materialized is not _MISALIGNED_GENERATION_VALUE:
                out[key] = materialized
        if value and not out:
            return _MISALIGNED_GENERATION_VALUE
        return out
    if isinstance(value, list):
        # Top-level lists and nested tensor lists (e.g. variable-length
        # waveforms) carry one item per request. Nested scalar, empty, or
        # all-None lists remain payload metadata.
        per_request = top_level or (
            any(isinstance(item, torch.Tensor) for item in value)
            and all(item is None or isinstance(item, torch.Tensor) for item in value)
        )
        if per_request and num_reqs > 0:
            if len(value) == num_reqs:
                # The selected item no longer has a batch axis.
                return _materialize_generation_value(
                    value[req_index],
                    0,
                    -1,
                    top_level=False,
                    copy_cpu=copy_cpu,
                    payload_key=payload_key,
                    owned_tensors=owned_tensors,
                )
            # Fail closed when a per-request list does not align with the batch
            # instead of slicing req 0's tensor across rows or broadcasting index 0.
            if req_index == 0:
                logger.error(
                    "Generation multimodal payload list misaligned for %s: expected %d entries, got %d; dropping key.",
                    payload_key or "<unknown>",
                    num_reqs,
                    len(value),
                )
            return _MISALIGNED_GENERATION_VALUE
        if not value:
            return []
        copied_items = [
            _materialize_generation_value(
                item,
                req_index,
                num_reqs,
                top_level=False,
                copy_cpu=copy_cpu,
                payload_key=payload_key,
                owned_tensors=owned_tensors,
            )
            for item in value
        ]
        if any(item is _MISALIGNED_GENERATION_VALUE for item in copied_items):
            return _MISALIGNED_GENERATION_VALUE
        return copied_items
    if isinstance(value, tuple):
        copied_tuple = tuple(
            _materialize_generation_value(
                item,
                req_index,
                num_reqs,
                top_level=False,
                copy_cpu=copy_cpu,
                payload_key=payload_key,
                owned_tensors=owned_tensors,
            )
            for item in value
        )
        if any(item is _MISALIGNED_GENERATION_VALUE for item in copied_tuple):
            return _MISALIGNED_GENERATION_VALUE
        return copied_tuple
    return value


def _materialize_generation_payload_list(
    multimodal_outputs: Mapping[str, Any],
    num_reqs: int,
    *,
    copy_cpu: bool,
) -> list[dict[str, Any] | None]:
    """Extract and flatten owned per-request generation payloads."""
    owned_tensors = _OwnedTensorTracker() if (not copy_cpu and num_reqs > 1) else None
    pooler: list[dict[str, Any] | None] = []
    for i in range(num_reqs):
        payload: dict[str, Any] = {}
        for key, value in multimodal_outputs.items():
            materialized = _materialize_generation_value(
                value,
                i,
                num_reqs,
                copy_cpu=copy_cpu,
                payload_key=str(key),
                owned_tensors=owned_tensors,
            )
            if materialized is not _MISALIGNED_GENERATION_VALUE:
                payload[key] = materialized
        pooler.append(flatten_payload(payload))
    return pooler


class _PinnedD2HSlabRing:
    """Reusable pinned 1D host slabs for async generation D2H copies.

    Avoids per-step ``cudaHostAlloc``/``cudaFreeHost`` on multi-MB audio slabs
    and keeps pinned memory out of downstream output queues by copying into a
    plain pageable CPU buffer once ``copy_event.synchronize()`` completes on
    the background materialization thread.
    """

    _PAGEABLE_SLAB_BYTES = 16 * 1024 * 1024
    _PAGEABLE_ALIGN_BYTES = 64
    _MAX_PINNED_SLAB_BYTES = 64 * 1024 * 1024

    def __init__(self, num_slots: int = 4) -> None:
        # GC can discard an abandoned lease during another allocation.
        self._lock = RLock()
        self._slabs: list[torch.Tensor | None] = [None] * num_slots
        self._in_use: list[bool] = [False] * num_slots
        self._cursor = 0
        self._pageable_slabs: dict[torch.dtype, tuple[torch.Tensor, int]] = {}

    def _new_prefaulted_pageable_slab(self, dtype: torch.dtype) -> torch.Tensor:
        itemsize = max(1, int(dtype.itemsize))
        elems = max(1, self._PAGEABLE_SLAB_BYTES // itemsize)
        with torch.inference_mode(False):
            slab = torch.empty(elems, dtype=dtype, device="cpu")
            if dtype.is_complex:
                step = max(1, 4096 // itemsize)
                slab[::step] = 0
            else:
                slab.view(torch.uint8)[::4096] = 0
            return slab

    def alloc_pageable(self, numel: int, dtype: torch.dtype) -> torch.Tensor:
        """Return a 64B-aligned disjoint slice from a pre-faulted 16 MiB CPU bump slab."""
        if numel <= 0:
            with torch.inference_mode(False):
                return torch.empty(0, dtype=dtype, device="cpu")
        itemsize = int(dtype.itemsize)
        if itemsize <= 0 or (self._PAGEABLE_ALIGN_BYTES % itemsize) != 0:
            with torch.inference_mode(False):
                return torch.empty(numel, dtype=dtype, device="cpu")
        slab_elems = self._PAGEABLE_SLAB_BYTES // itemsize
        if numel > (slab_elems // 2):
            with torch.inference_mode(False):
                return torch.empty(numel, dtype=dtype, device="cpu")
        align_elems = self._PAGEABLE_ALIGN_BYTES // itemsize
        align_mask = align_elems - 1
        with self._lock:
            cur = self._pageable_slabs.get(dtype)
            if cur is None or cur[1] + numel > int(cur[0].numel()):
                slab = self._new_prefaulted_pageable_slab(dtype)
                off = 0
            else:
                slab, off = cur
            next_off = (off + numel + align_mask) & ~align_mask
            self._pageable_slabs[dtype] = (slab, next_off)
        with torch.inference_mode(False):
            return slab[off : off + numel]

    def acquire(self, numel: int, dtype: torch.dtype) -> tuple[int, torch.Tensor] | None:
        with self._lock:
            n = len(self._slabs)
            slot = -1
            fallback = -1
            # Prefer an already-allocated free slot large enough to avoid live cudaHostAlloc.
            for offset in range(n):
                idx = (self._cursor + offset) % n
                if self._in_use[idx]:
                    continue
                if fallback < 0:
                    fallback = idx
                cand = self._slabs[idx]
                if cand is not None and cand.dtype == dtype and cand.numel() >= numel:
                    slot = idx
                    break
            if slot < 0:
                slot = fallback
            if slot < 0:
                return None
            self._in_use[slot] = True
            self._cursor = (slot + 1) % n
            slab = self._slabs[slot]
        try:
            if slab is None or slab.dtype != dtype or slab.numel() < numel:
                itemsize = max(1, int(dtype.itemsize))
                max_elems = self._MAX_PINNED_SLAB_BYTES // itemsize
                if numel > max_elems:
                    self.release(slot)
                    return None
                floor = 1048576 if itemsize == 4 else 1024
                alloc = max(numel, floor)
                if slab is not None and slab.dtype == dtype and slab.numel() < alloc:
                    alloc = max(alloc, min(slab.numel() * 2, max_elems))
                with torch.inference_mode(False):
                    slab = torch.empty(alloc, dtype=dtype, device="cpu", pin_memory=True)
                with self._lock:
                    self._slabs[slot] = slab
            return slot, slab[:numel]
        except Exception:
            logger.debug("Pinned D2H slab allocation failed for numel=%d dtype=%s", numel, dtype, exc_info=True)
            self.release(slot)
            return None
        except BaseException:
            self.release(slot)
            raise

    def prewarm(self, numel: int, dtype: torch.dtype) -> None:
        """Pre-allocate all pinned slab slots at startup to avoid live cudaHostAlloc."""
        if not PIN_MEMORY or not torch.cuda.is_available() or torch.version.hip is not None:
            return
        itemsize = max(1, int(dtype.itemsize))
        if numel > self._MAX_PINNED_SLAB_BYTES // itemsize:
            return
        with self._lock:
            n = len(self._slabs)
            for idx in range(n):
                if self._in_use[idx]:
                    continue
                slab = self._slabs[idx]
                if slab is not None and slab.dtype == dtype and slab.numel() >= numel:
                    continue
                try:
                    with torch.inference_mode(False):
                        self._slabs[idx] = torch.empty(numel, dtype=dtype, device="cpu", pin_memory=True)
                except Exception:
                    break
            if int(dtype.itemsize) == 4 and dtype not in self._pageable_slabs:
                try:
                    self._pageable_slabs[dtype] = (self._new_prefaulted_pageable_slab(dtype), 0)
                except Exception:
                    pass

    def release(self, slot: int, *, discard: bool = False) -> None:
        with self._lock:
            if 0 <= slot < len(self._in_use):
                if discard:
                    # Without a completed fence, leave reuse to PyTorch's
                    # stream-aware pinned allocator, never the ring.
                    self._slabs[slot] = None
                self._in_use[slot] = False


class _StagedSlab:
    """One slot lease, including during partial construction or abandoned output."""

    __slots__ = ("ring", "slot", "view")

    def __init__(self, ring: _PinnedD2HSlabRing, slot: int, view: torch.Tensor) -> None:
        self.ring = ring
        self.slot = slot
        self.view = view

    def release(self, *, discard: bool = False) -> None:
        # A failed sibling can revisit already materialized slots after wraparound.
        if self.slot >= 0:
            slot, self.slot = self.slot, -1
            self.ring.release(slot, discard=discard)

    def __del__(self) -> None:
        if self.slot >= 0:
            self.release(discard=True)


class _StagedSlabSliceList(_StagedSlab):
    """Marker holding a reusable pinned slab view to materialize into pageable CPU memory."""

    __slots__ = ("lengths",)

    def __init__(
        self,
        ring: _PinnedD2HSlabRing,
        slot: int,
        view: torch.Tensor,
        lengths: list[int],
    ) -> None:
        super().__init__(ring, slot, view)
        self.lengths = lengths

    def materialize(self) -> list[torch.Tensor]:
        try:
            # Copy the entire batch once into a pre-faulted 16 MiB pageable CPU
            # bump slab and return disjoint contiguous views. Downstream
            # _OwnedTensorTracker tracks [start, end) byte intervals so disjoint
            # views stay zero-copy while eliminating per-request Linux mmap() +
            # page-fault storms on large C=32 audio chunks.
            dtype = self.view.dtype
            total = int(self.view.numel())
            if total == 0:
                return [torch.empty(0, dtype=dtype, device="cpu") for _ in self.lengths]
            packed = self.ring.alloc_pageable(total, dtype)
            packed.copy_(self.view)
            out: list[torch.Tensor] = []
            offset = 0
            for n in self.lengths:
                if n == 0:
                    out.append(torch.empty(0, dtype=dtype, device="cpu"))
                else:
                    out.append(packed[offset : offset + n])
                    offset += n
            return out
        finally:
            self.release()


def _materialize_staged_slabs(value: Any) -> Any:
    if isinstance(value, _StagedSlabSliceList):
        return value.materialize()
    if isinstance(value, dict):
        return {k: _materialize_staged_slabs(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_materialize_staged_slabs(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_materialize_staged_slabs(v) for v in value)
    return value


def _release_staged_slabs(value: Any, *, discard: bool = False) -> None:
    if isinstance(value, _StagedSlabSliceList):
        value.release(discard=discard)
    elif isinstance(value, dict):
        for v in value.values():
            _release_staged_slabs(v, discard=discard)
    elif isinstance(value, (list, tuple)):
        for v in value:
            _release_staged_slabs(v, discard=discard)


def _try_coalesced_cuda_slice_copy(
    items: list[Any],
    *,
    copy_stream: torch.cuda.Stream | None,
    pin_memory: bool | None,
    slab_ring: _PinnedD2HSlabRing | None = None,
) -> list[torch.Tensor] | _StagedSlabSliceList | None:
    """Copy 1D contiguous CUDA slices into one reusable pinned slab with minimal DMAs."""
    if not items:
        return None
    dtype: torch.dtype | None = None
    device: torch.device | None = None
    lengths: list[int] = []
    # Coalesce adjacent slices sharing one storage into contiguous DMA spans
    # (handles single-storage, multi-subbatch, and mixed empty-sentinel lists).
    spans: list[tuple[torch.Tensor, int, int]] = []
    run_first: torch.Tensor | None = None
    run_base_ptr = 0
    run_off0 = 0
    run_len = 0
    total = 0
    for item in items:
        if (
            not isinstance(item, torch.Tensor)
            or item.layout != torch.strided
            or item.is_quantized
            or item.is_conj()
            or item.is_neg()
            or item.ndim != 1
            or not item.is_contiguous()
        ):
            return None
        n = int(item.numel())
        if dtype is None:
            dtype = item.dtype
        elif item.dtype != dtype:
            return None
        lengths.append(n)
        if n == 0:
            if item.device.type not in ("cuda", "cpu"):
                return None
            if item.is_cuda:
                if device is None:
                    device = item.device
                elif item.device != device:
                    return None
            if run_first is not None:
                spans.append((run_first, run_off0, run_len))
                run_first = None
                run_len = 0
            continue
        if not item.is_cuda:
            return None
        if device is None:
            device = item.device
        elif item.device != device:
            return None
        storage = item.untyped_storage()
        ptr = storage.data_ptr()
        off = item.storage_offset()
        if off + n > storage.nbytes() // item.element_size():
            return None
        if run_first is not None and ptr == run_base_ptr and off == run_off0 + run_len:
            run_len += n
        else:
            if run_first is not None:
                spans.append((run_first, run_off0, run_len))
            run_first = item
            run_base_ptr = ptr
            run_off0 = off
            run_len = n
        total += n
    if run_first is not None:
        spans.append((run_first, run_off0, run_len))
    if device is None or dtype is None or total == 0 or not spans:
        return None
    use_pin = PIN_MEMORY if pin_memory is None else pin_memory
    if use_pin and slab_ring is not None:
        acquired = slab_ring.acquire(total, dtype)
        if acquired is not None:
            slot, staged_view = acquired
            try:
                stream = copy_stream if copy_stream is not None else torch.accelerator.current_stream(device)
                dst_off = 0
                for span_first, span_off0, span_len in spans:
                    flat = torch.as_strided(span_first, (span_len,), (1,), span_off0)
                    staged_view[dst_off : dst_off + span_len].copy_(flat.detach(), non_blocking=True)
                    flat.record_stream(stream)
                    dst_off += span_len
            except BaseException:
                slab_ring.release(slot, discard=True)
                raise
            return _StagedSlabSliceList(slab_ring, slot, staged_view, lengths)
    if len(items) <= 1 or len(spans) != 1 or any(n == 0 for n in lengths):
        return None
    span_first, span_off0, span_len = spans[0]
    flat = torch.as_strided(span_first, (span_len,), (1,), span_off0)
    cpu_flat = _async_copy_tensor(flat, copy_stream=copy_stream, pin_memory=pin_memory)
    return list(cpu_flat.split(lengths))


def _async_copy_generation_value(
    value: Any,
    *,
    copy_stream: torch.cuda.Stream | None,
    pin_memory: bool | None,
    slab_ring: _PinnedD2HSlabRing | None = None,
) -> Any:
    if isinstance(value, torch.Tensor):
        if value.device.type == "cpu":
            return value.detach() if value.requires_grad else value
        return _async_copy_tensor(value, copy_stream=copy_stream, pin_memory=pin_memory)
    if isinstance(value, Mapping):
        return {
            key: _async_copy_generation_value(val, copy_stream=copy_stream, pin_memory=pin_memory, slab_ring=slab_ring)
            for key, val in value.items()
        }
    if isinstance(value, list):
        coalesced = _try_coalesced_cuda_slice_copy(
            value, copy_stream=copy_stream, pin_memory=pin_memory, slab_ring=slab_ring
        )
        if coalesced is not None:
            return coalesced
        return [
            _async_copy_generation_value(val, copy_stream=copy_stream, pin_memory=pin_memory, slab_ring=slab_ring)
            for val in value
        ]
    if isinstance(value, tuple):
        return tuple(
            _async_copy_generation_value(val, copy_stream=copy_stream, pin_memory=pin_memory, slab_ring=slab_ring)
            for val in value
        )
    return value


def _async_copy_generation_mm(
    mm_outputs: dict[str, Any] | None,
    *,
    copy_stream: torch.cuda.Stream | None = None,
    pin_memory: bool | None = None,
    clone_cpu: bool = True,
    slab_ring: _PinnedD2HSlabRing | None = None,
) -> dict[str, Any]:
    if not mm_outputs:
        return {}
    if clone_cpu:
        return _async_copy_mm(mm_outputs, copy_stream=copy_stream, pin_memory=pin_memory)
    return {
        key: _async_copy_generation_value(val, copy_stream=copy_stream, pin_memory=pin_memory, slab_ring=slab_ring)
        for key, val in mm_outputs.items()
    }


class OmniGenerationAsyncOutput(AsyncModelRunnerOutput):
    """Overlap generation-stage D2H copies with the next model step."""

    def __init__(
        self,
        *,
        model_runner_output: OmniModelRunnerOutput,
        multimodal_outputs: dict[str, Any] | None,
        num_reqs: int,
        main_stream: torch.cuda.Stream,
        copy_stream: torch.cuda.Stream,
        finalize_output: Any | None = None,
        check_ep_fault: bool = False,
        pending_aux_output: Any | None = None,
        clone_cpu: bool = True,
        finite_check: (
            torch.Tensor | tuple[list[int], torch.Tensor] | tuple[list[int], torch.Tensor, str] | None
        ) = None,
        slab_ring: _PinnedD2HSlabRing | None = None,
        finite_ring: _PinnedD2HSlabRing | None = None,
        copy_event: torch.cuda.Event | None = None,
        event_pool: list[torch.cuda.Event] | None = None,
        event_pool_lock: Lock | None = None,
    ) -> None:
        self.model_runner_output = model_runner_output
        self.num_reqs = num_reqs
        self.finalize_output = finalize_output
        self.pending_aux_output = pending_aux_output
        self.copy_event = copy_event if copy_event is not None else torch.cuda.Event(blocking=True)
        self._event_pool = event_pool
        self._event_pool_lock = event_pool_lock
        self._output_lock = Lock()
        self._consumed = False
        self._result: OmniModelRunnerOutput | None = None
        self._has_fault: torch.Tensor | None = None
        self._finite_check_cpu: torch.Tensor | None = None
        self._finite_req_indices: list[int] | None = None
        self._finite_error_reason: str = "Generation model returned non-finite output"
        self._finite_slab: _StagedSlab | None = None

        with torch.cuda.stream(copy_stream):
            copy_stream.wait_stream(main_stream)
            self.multimodal_outputs_cpu = _async_copy_generation_mm(
                multimodal_outputs,
                copy_stream=copy_stream,
                pin_memory=PIN_MEMORY,
                clone_cpu=clone_cpu,
                slab_ring=slab_ring,
            )
            if finite_check is not None:
                if isinstance(finite_check, tuple):
                    if len(finite_check) == 3:
                        req_indices, finite_tensor, reason = finite_check
                        self._finite_error_reason = str(reason)
                    else:
                        req_indices, finite_tensor = finite_check
                    self._finite_req_indices = list(req_indices)
                else:
                    finite_tensor = finite_check
                n_flags = int(finite_tensor.numel())
                acquired = (
                    finite_ring.acquire(n_flags, finite_tensor.dtype)
                    if (finite_tensor.is_cuda and PIN_MEMORY and finite_ring is not None and n_flags > 0)
                    else None
                )
                if acquired is not None and finite_ring is not None:
                    slot, staged_view = acquired
                    self._finite_slab = _StagedSlab(finite_ring, slot, staged_view)
                    staged_view.copy_(finite_tensor.detach().reshape(n_flags), non_blocking=True)
                    finite_tensor.record_stream(copy_stream)
                    self._finite_check_cpu = staged_view
                elif finite_tensor.is_cuda:
                    self._finite_check_cpu = _async_copy_tensor(
                        finite_tensor, copy_stream=copy_stream, pin_memory=PIN_MEMORY
                    )
                else:
                    self._finite_check_cpu = finite_tensor
            if pending_aux_output is not None:
                # Generation stages emit no sampled/rejected token IDs.
                counts = np.zeros(num_reqs, dtype=np.int32)
                pending_aux_output.enqueue_cpu_copy(num_sampled=counts, num_rejected=counts)
            if check_ep_fault:
                has_fault = get_ep_all2all_manager().query_fault()
                self._has_fault = has_fault.to("cpu", non_blocking=True)
            self.copy_event.record(copy_stream)

    def _recycle_copy_event(self) -> None:
        pool = self._event_pool
        ev = self.copy_event
        if pool is None or ev is None:
            return
        self._event_pool = None
        lock = self._event_pool_lock
        if lock is not None:
            with lock:
                if len(pool) < 16:
                    pool.append(ev)
        elif len(pool) < 16:
            pool.append(ev)

    def get_output(self) -> OmniModelRunnerOutput:
        # Both the event and finite-check slot can belong to a later step as
        # soon as materialization starts. Never wait, read or publish twice.
        with self._output_lock:
            if self._consumed:
                if self._result is None:
                    raise RuntimeError("Generation output materialization previously failed")
                return self._result
            self._consumed = True
            self._result = self._materialize_output()
            return self._result

    def _materialize_output(self) -> OmniModelRunnerOutput:
        synced = False
        try:
            self.copy_event.synchronize()
            synced = True
            self._recycle_copy_event()
            non_finite_req_indices: set[int] = set()
            if self._finite_check_cpu is not None:
                raw_flags = self._finite_check_cpu.reshape(-1).tolist()
                if self._finite_slab is not None:
                    self._finite_slab.release()
                if self._finite_req_indices is not None:
                    for req_idx, ok in zip(self._finite_req_indices, raw_flags, strict=True):
                        if not ok:
                            non_finite_req_indices.add(req_idx)
                elif not all(raw_flags):
                    raise RuntimeError("Generation model returned non-finite output")
            if self.pending_aux_output is not None:
                self.model_runner_output.aux_output_connector_output = self.pending_aux_output.process_output()
            if self._has_fault is not None and self._has_fault.item():
                mask = get_ep_all2all_manager().query_active_mask()
                raise RuntimeError(
                    "Fault detected in EP all2all communication: one or more ranks "
                    f"timed out during dispatch/combine. Mask: {mask.cpu().tolist()}"
                )
            materialized_cpu = _materialize_staged_slabs(self.multimodal_outputs_cpu)
            self.multimodal_outputs_cpu = materialized_cpu
            payloads = OmniGenerationModelRunner._build_pooler_output_from_cpu(
                materialized_cpu,
                self.num_reqs,
            )
            mm_outputs = [_ensure_tensor_values(payload) if payload else {} for payload in payloads]
            if non_finite_req_indices:
                req_errors = dict(self.model_runner_output.request_errors or {})
                req_ids = self.model_runner_output.req_ids
                pending_gen = self.model_runner_output.pending_generation_req_ids
                for req_idx in sorted(non_finite_req_indices):
                    if 0 <= req_idx < len(mm_outputs):
                        mm_outputs[req_idx] = {}
                    if 0 <= req_idx < len(req_ids):
                        bad_req_id = req_ids[req_idx]
                        req_errors[bad_req_id] = self._finite_error_reason
                        pending_gen.discard(bad_req_id)
                self.model_runner_output.request_errors = req_errors
            self.model_runner_output.multimodal_outputs = mm_outputs
            if self.finalize_output is not None:
                return self.finalize_output(self.model_runner_output)
            return self.model_runner_output
        except BaseException:
            if self._finite_slab is not None:
                self._finite_slab.release(discard=not synced)
            _release_staged_slabs(self.multimodal_outputs_cpu, discard=not synced)
            raise

    def get_kv_connector_output(self) -> KVConnectorOutput | None:
        return self.model_runner_output.kv_connector_output


class OmniGenerationModelRunner(OmniGPUModelRunner):
    """Non-autoregressive generation runner (e.g. Code2Wav).

    Overrides ``execute_model`` to skip the tensor-only assertion and
    ``sample_tokens`` to publish multimodal outputs through
    ``multimodal_outputs`` without performing token sampling.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._prev_step_idle = False
        self._failed_optional_model_hooks: set[str] = set()
        self._gen_model_output: Any = None
        self._gen_input_batch: Any = None
        # Placeholder for ExecuteModelState.hidden_states — allocated
        # once and reused every step to avoid per-forward allocation.
        self._dummy_hidden = torch.zeros(1, dtype=self.dtype, device=self.device)
        self._retains_state_across_chunks = bool(getattr(self.model_config, "retains_state_across_chunks", False))
        self._d2h_slab_ring = _PinnedD2HSlabRing(num_slots=8)
        self._d2h_finite_ring = _PinnedD2HSlabRing(num_slots=8)
        self._copy_event_pool: list[torch.cuda.Event] = []
        self._copy_event_pool_lock = Lock()

    def _call_optional_model_hook(self, name: str, *args: object) -> None:
        """Keep optional cache warmup failures from terminating the engine."""
        hook = getattr(self.model, name, None)
        if not callable(hook):
            return
        try:
            hook(*args)
        except Exception:
            # Idle polling is frequent; retain diagnostics without log flooding.
            log = logger.debug if name in self._failed_optional_model_hooks else logger.warning
            self._failed_optional_model_hooks.add(name)
            log("Optional model hook %s failed; continuing without it.", name, exc_info=True)

    # ------------------------------------------------------------------
    # Async-chunk support: replace prompt_token_ids for cached requests
    # ------------------------------------------------------------------

    def _handle_async_chunk_updates(self, scheduler_output: SchedulerOutput) -> None:
        """In-place update cached requests whose prompt_token_ids changed.

        In async_chunk mode, the ``OmniSchedulingCoordinator`` replaces
        ``Request.prompt_token_ids`` with new codec frames for each
        chunk and resets ``num_computed_tokens`` to 0.  The scheduler
        propagates the new ``prompt_token_ids`` via
        ``OmniCachedRequestData``.

        Instead of remove + re-add (which involves free_indices churn
        and redundant model_state init), we update the existing slot
        in-place.  This is safe for Code2Wav because:
        - No KV cache / rope state to reinitialize
        - staged writes are applied once at the end

        The old intermediate buffer for this slot is cleared here; the
        inherited ``OmniGPUModelRunner.update_requests`` (called right after
        this method in ``execute_model``) writes the current chunk state.
        """
        cached = scheduler_output.scheduled_cached_reqs
        if not cached.req_ids:
            return

        if not isinstance(cached, OmniCachedRequestData):
            return

        new_prompt_ids = cached.prompt_token_ids
        if not new_prompt_ids:
            return

        updated = False
        released_chunks: list[OmniNewRequestData] = []

        for i, req_id in enumerate(cached.req_ids):
            new_ids = new_prompt_ids.get(req_id)
            if new_ids is None:
                continue

            block_ids = cached.new_block_ids[i]
            chunk_data = OmniNewRequestData(
                req_id=req_id,
                prompt_token_ids=new_ids,
                mm_features=[],
                sampling_params=None,
                pooling_params=None,
                block_ids=block_ids if block_ids is not None else tuple(),
                num_computed_tokens=0,
                lora_request=None,
                prompt_embeds=None,
                prefill_token_ids=new_ids,
                additional_information=cached.additional_information.get(req_id),
            )
            req_idx = self.req_states.req_id_to_index.get(req_id)
            if req_idx is None:
                released_chunks.append(chunk_data)
                continue

            # Reset chunk-local model inputs using the same initialization as
            # re-adding a released chunk, without recycling the runner slot.
            self.model_state.remove_request(req_idx)
            self.model_state.add_request(req_idx, chunk_data)

            # In-place update token state — same slot, no remove/re-add.
            # .np[] = direct write (no GPU buffer); stage_write = GPU-synced.
            n = len(new_ids)
            # Match add_request's max_tokens=1 fallback for chunk_data above.
            self.req_states.max_seq_len[req_idx] = n + 1
            if getattr(self, "num_speculative_steps", None) != 0:
                self.req_states.draft_tokens[req_idx].zero_()
            self.req_states.prompt_len.np[req_idx] = n
            self.req_states.prefill_len.np[req_idx] = n
            self.req_states.total_len.stage_write_elem(req_idx, n)
            self.req_states.all_token_ids.stage_write(req_idx, 0, new_ids)
            self.req_states.num_computed_tokens.stage_write_elem(req_idx, 0)
            self.req_states.num_computed_prefill_tokens[req_idx] = 0

            updated = True

        if released_chunks:
            self.add_requests(
                replace(
                    scheduler_output,
                    scheduled_new_reqs=released_chunks,
                )
            )
        if updated:
            # Match add_requests: collect request and model-state writes, then
            # flush them together before subsequent input preparation.
            with self._staged_writes.deferred():
                self.req_states.apply_staged_writes()
                self.model_state.apply_staged_writes()

    def _release_generation_slots(self, input_batch: Any, keep: set[str] | frozenset[str] = frozenset()) -> None:
        if not getattr(self.model_config, "async_chunk", False):
            return
        for req_id in input_batch.req_ids:
            if req_id not in keep:
                self._remove_request(req_id)

    def _pending_generation_req_ids(self, req_ids: list[str]) -> set[str]:
        """Requests whose model-owned generation continues past this step.

        The scheduler re-runs their current
        input unit instead of finishing it.
        """
        get_pending = getattr(getattr(self, "model", None), "get_pending_generation_request_ids", None)
        if get_pending is None:
            return set()
        return set(req_ids).intersection(get_pending())

    # ------------------------------------------------------------------
    # profile / warmup — skip sampler since there are no logits
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def profile_run(self, randomize_inputs: bool = False) -> None:
        """Generation models have no KV cache — skip profiling.

        Code2Wav shares GPU memory with the Talker stage (same device);
        its memory footprint is managed via ``gpu_memory_utilization``
        config, not profiled dynamically.  Running the real model with
        random input_ids causes out-of-bounds indexing in codec lookup
        tables.
        """
        if getattr(getattr(self, "device", None), "type", "cpu") == "cuda":
            model = getattr(self, "model", None)
            prewarm_audio_slabs = model is None or bool(getattr(model, "supports_async_cuda_audio_output", False))
            if prewarm_audio_slabs:
                self._d2h_slab_ring.prewarm(2097152, torch.float32)
                self._d2h_finite_ring.prewarm(64, torch.bool)
            with torch.accelerator.device_index(self.device.index), self._copy_event_pool_lock:
                while len(self._copy_event_pool) < 8:
                    self._copy_event_pool.append(torch.cuda.Event(blocking=True))
        torch.accelerator.synchronize()

    # ------------------------------------------------------------------
    # execute_model — run the generation model, store raw output
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def execute_model(
        self,
        scheduler_output: SchedulerOutput,
        intermediate_tensors: IntermediateTensors | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        is_profile: bool = False,
        context_len: int = 0,
        valid_dummy_state_slots: bool = False,
        randomize_inputs: bool = False,
    ) -> ModelRunnerOutput | IntermediateTensors | None:
        prev_step_idle = self._prev_step_idle
        # Dummy forwards also break consecutive idle polls: their device work
        # may still be in flight when the next real idle step arrives.
        self._prev_step_idle = scheduler_output.total_num_scheduled_tokens == 0
        if not dummy_run:
            self._prepare_native_data_plane(scheduler_output)
            self.finish_requests(scheduler_output)
            self.free_states(scheduler_output)
            # Finish old state before queuing a prewarm for a reused request id.
            if prewarms := getattr(scheduler_output, "pending_request_prewarms", None):
                self._call_optional_model_hook("on_requests_added", prewarms)
            if (
                scheduler_output.total_num_scheduled_tokens == 0
                and not scheduler_output.scheduled_new_reqs
                and not scheduler_output.scheduled_cached_reqs.req_ids
            ):
                # Registration/terminal/abort work has been applied above.
                # There is no new or cached request state to add or update.
                self._apply_block_table_staged_writes_if_available()
                if self.aux_output_connector is not None:
                    self.aux_output_connector.begin_step(scheduler_output.aux_output_connector_metadata)
                # The first idle step may still overlap the previous output.
                # Warm only on a subsequent idle poll, in the same inference
                # mode and stream as the model forward.
                if prev_step_idle:
                    self._call_optional_model_hook("run_idle_prefetch")
                empty_output = self.kv_connector.no_forward(scheduler_output)
                return self._attach_native_data_plane_signals(
                    self._merge_ec_connector_no_forward(scheduler_output, empty_output)
                )
            # Handle async_chunk prompt_token_ids replacement for cached
            # requests BEFORE add/update — update the existing slot
            # in-place with the new chunk's tokens, coalescing staged GPU
            # writes across chunk update, add_requests, and update_requests.
            staged = getattr(self, "_staged_writes", None)
            with staged.deferred() if staged is not None else nullcontext():
                self._handle_async_chunk_updates(scheduler_output)
                self.add_requests(scheduler_output)
                self.update_requests(scheduler_output)
            self._apply_encoder_input_updates(scheduler_output)
            self._sync_native_data_plane_payloads(scheduler_output)
            self._apply_block_table_staged_writes_if_available()
            if self.aux_output_connector is not None:
                self.aux_output_connector.begin_step(scheduler_output.aux_output_connector_metadata)
            if scheduler_output.total_num_scheduled_tokens == 0:
                self._update_pending_generation_recv_hold(
                    getattr(scheduler_output, "num_scheduled_tokens", ()),
                    set(),
                )
                if prev_step_idle:
                    self._call_optional_model_hook("run_idle_prefetch")
                empty_output = self.kv_connector.no_forward(scheduler_output)
                return self._attach_native_data_plane_signals(
                    self._merge_ec_connector_no_forward(scheduler_output, empty_output)
                )

        num_reqs = len(scheduler_output.num_scheduled_tokens)
        num_toks = scheduler_output.total_num_scheduled_tokens
        max_query_len = max(scheduler_output.num_scheduled_tokens.values())
        batch_req_state, uniform_tok_count = self.gather_batch_req_state(scheduler_output, dummy_run)
        num_toks, max_query_len = self._adjust_dispatch_token_count(batch_req_state, num_toks, max_query_len)
        batch_desc, dp_sync = self._dispatch_batch_descriptor(
            num_reqs=num_reqs,
            num_toks=num_toks,
            uniform_tok_count=uniform_tok_count,
            num_active_loras=0,
            # Generation stages return structured OmniOutput payloads and do
            # not expose the tensor-only outer graph contract. Their model may
            # still use an internal decoder graph, but the vLLM outer runner
            # always uses eager dispatch here.
            use_eager=True,
            max_query_len=max_query_len,
            allow_skip_drafts=scheduler_output.skip_drafts,
        )

        if batch_desc.num_tokens == 0:
            self._update_pending_generation_recv_hold(
                getattr(scheduler_output, "num_scheduled_tokens", ()),
                set(),
            )
            empty_output = self.kv_connector.no_forward(scheduler_output)
            return self._attach_native_data_plane_signals(
                self._merge_ec_connector_no_forward(scheduler_output, empty_output)
            )

        if not dummy_run:
            assert batch_req_state is not None
            input_batch = self.prepare_inputs(scheduler_output, batch_req_state, batch_desc, 0)
        else:
            input_batch = self._make_dummy_input_batch(
                batch_desc.num_reqs or num_reqs,
                batch_desc.num_tokens,
                max_query_len=batch_desc.max_query_len,
                is_padding=not is_profile,
            )
            if self.pcp_manager is not None:
                input_batch = self.pcp_manager.prepare_inputs_for_capture_or_profile(input_batch)
            # Codec IDs have model-specific bounds; keep valid dummy tokens
            # even when upstream requests randomized language-model inputs.

        attn_metadata = None
        slot_mappings_by_layer = None

        input_ids, inputs_embeds, ec_connector_output = self._prepare_mm_inputs(
            scheduler_output,
            input_batch,
            dummy_run=dummy_run,
        )
        if not dummy_run:
            check_exact_input_shape(self.model, input_ids, input_batch.num_tokens)

        model_inputs = {
            "input_ids": input_ids,
            "positions": input_batch.positions,
            "inputs_embeds": inputs_embeds,
            "intermediate_tensors": intermediate_tensors,
            **self.model_state.prepare_inputs(input_batch, self.req_states),
        }
        if getattr(self.model, "requires_request_ids", False):
            # Request-owned model state (e.g. MiniCPM-o's vocoder caches) is
            # keyed by the scheduler request id, in batch order.
            model_inputs["request_ids"] = list(input_batch.req_ids)
        self._add_legacy_forward_inputs(model_inputs, input_batch)

        eplb = getattr(self, "eplb", None)
        if eplb is not None:
            eplb.prepare_forward(self.model_config, input_batch.num_tokens)

        batch_descriptor = BatchDescriptor(
            num_tokens=input_batch.num_tokens_after_padding,
            # vLLM 0.34 dropped BatchDescriptor.has_lora; num_active_loras
            # carries the lora state.
            num_active_loras=batch_desc.num_active_loras,
        )
        emit_cuda_audio_async = (
            not dummy_run
            and getattr(getattr(self, "device", None), "type", "cpu") == "cuda"
            and bool(getattr(self.model, "supports_async_cuda_audio_output", False))
        )
        if emit_cuda_audio_async:
            self.model._emit_cuda_audio_async = True
            self.model._pending_async_finite_check = None
        try:
            with self._forward_context(
                attn_metadata,
                self.vllm_config,
                num_tokens=input_batch.num_tokens_after_padding,
                cudagraph_runtime_mode=batch_desc.cg_mode,
                batch_descriptor=batch_descriptor,
                slot_mapping=slot_mappings_by_layer,
                is_padding=input_batch.is_padding,
            ):
                self.kv_connector.pre_forward(scheduler_output)
                if batch_desc.cg_mode == CUDAGraphMode.PIECEWISE:
                    assert self.cudagraph_manager is not None
                    model_output = self.cudagraph_manager.run_pw_graph(
                        self.model,
                        model_inputs,
                    )
                else:
                    model_output = self.model(**model_inputs)
        except BaseException:
            if emit_cuda_audio_async:
                self.model._pending_async_finite_check = None
            raise
        finally:
            if emit_cuda_audio_async:
                self.model._emit_cuda_audio_async = False

        # Convert raw model output to OmniOutput.
        if not isinstance(model_output, OmniOutput):
            buffer_list = self.model_state.intermediate_buffer.gather(input_batch)
            make_output_kwargs = {"model_intermediate_buffer": buffer_list}
            make_output_kwargs["runtime_additional_information"] = buffer_list
            model_output = self.model.make_omni_output(model_output, **make_output_kwargs)

        self._gen_model_output = model_output
        self._gen_input_batch = input_batch

        # ExecuteModelState is required by the upstream engine loop
        # (EngineCore checks execute_model_state is not None before
        # calling sample_tokens).
        self.execute_model_state = ExecuteModelState(
            input_batch=input_batch,
            attn_metadata=None,
            slot_mappings_by_layer=None,
            hidden_states=self._dummy_hidden,
            aux_hidden_states=None,
            dp_sync_state=dp_sync,
            finished_req_ids=scheduler_output.finished_req_ids,
            ec_connector_output=ec_connector_output,
            cudagraph_stats=None,
            num_spec_tokens_to_schedule=self._num_spec_tokens_to_schedule(scheduler_output, dp_sync),
        )
        return None

    # ------------------------------------------------------------------
    # sample_tokens — build pooler_output, no actual sampling
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def sample_tokens(
        self,
        grammar_output: GrammarOutput | None = None,
    ) -> OmniModelRunnerOutput | AsyncModelRunnerOutput | None:
        model_output = self._gen_model_output
        input_batch = self._gen_input_batch
        execute_model_state = self.execute_model_state
        self._gen_model_output = None
        self._gen_input_batch = None
        self.execute_model_state = None

        if model_output is None or input_batch is None or execute_model_state is None:
            return None

        num_reqs = input_batch.num_reqs
        pending_aux_output = None
        if self.aux_output_connector is not None:
            pending_aux_output = self.aux_output_connector.prepare_output(input_batch)

        # Async finalization can run after the input batch is reused for the
        # next scheduler step, so output metadata must not alias the batch.
        req_ids = list(input_batch.req_ids)
        pending = self._pending_generation_req_ids(req_ids)
        self._update_pending_generation_recv_hold(req_ids, pending)

        # Mark all scheduled tokens as computed so the scheduler does
        # not re-schedule them.  Unlike AR stages we do NOT call
        # self.postprocess() — that kernel advances num_computed_tokens
        # by 1 and emits sampled tokens, which would cause check_stop
        # to fire.  Instead, set num_computed_tokens = prompt_len
        # directly.  Pending generations keep their count: the scheduler
        # rolls it back to re-run the unit.
        for i in range(num_reqs):
            if req_ids[i] in pending:
                continue
            req_idx = int(input_batch.idx_mapping_np[i])
            prompt_len = int(self.req_states.prompt_len.np[req_idx])
            self.req_states.num_computed_tokens.stage_write_elem(req_idx, prompt_len)
        self.req_states.num_computed_tokens.apply_write()
        kv_connector_output = self.kv_connector.post_forward(execute_model_state.finished_req_ids)

        sampled_token_ids: list[list[int]] = [[] for _ in range(len(req_ids))]
        output = OmniModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=sampled_token_ids,
            # Final generation stages publish audio only through
            # multimodal_outputs.  If the same payload is also exposed as
            # pooling_output, OutputProcessor routes it through the pooling
            # path and can duplicate accumulated audio.
            pooler_output=None,
            multimodal_outputs=None,
            kv_connector_output=kv_connector_output,
            ec_connector_output=execute_model_state.ec_connector_output,
            sampled_token_ids_materialized=True,
        )
        output.pending_generation_req_ids = pending

        raw_multimodal_outputs = model_output.multimodal_outputs
        model = getattr(self, "model", None)
        finite_check = getattr(model, "_pending_async_finite_check", None)
        if finite_check is not None and model is not None:
            model._pending_async_finite_check = None
        can_copy_async = getattr(getattr(self, "device", None), "type", "cpu") == "cuda" and (
            self.check_ep_fault
            or pending_aux_output is not None
            or finite_check is not None
            or _contains_cuda_tensor(raw_multimodal_outputs)
        )
        if can_copy_async:
            materialize_native = self._uses_native_output_materializer()
            copy_event: torch.cuda.Event | None = None
            event_pool = getattr(self, "_copy_event_pool", None)
            event_pool_lock = getattr(self, "_copy_event_pool_lock", None)
            if event_pool is not None and event_pool_lock is not None:
                with event_pool_lock:
                    if event_pool:
                        copy_event = event_pool.pop()
            immutable_spec = getattr(model, "mm_cpu_outputs_immutable", False)
            clone_cpu = not bool(immutable_spec(raw_multimodal_outputs) if callable(immutable_spec) else immutable_spec)
            async_output = OmniGenerationAsyncOutput(
                model_runner_output=output,
                multimodal_outputs=raw_multimodal_outputs,
                num_reqs=num_reqs,
                main_stream=self.main_stream,
                copy_stream=self.output_copy_stream,
                finalize_output=None if materialize_native else self._finalize_native_data_plane_output,
                check_ep_fault=self.check_ep_fault,
                pending_aux_output=pending_aux_output,
                clone_cpu=clone_cpu,
                finite_check=finite_check,
                slab_ring=getattr(self, "_d2h_slab_ring", None),
                finite_ring=getattr(self, "_d2h_finite_ring", None),
                copy_event=copy_event,
                event_pool=event_pool,
                event_pool_lock=event_pool_lock,
            )
            self._reserve_native_data_plane_outputs(output)
            if not self._retains_state_across_chunks:
                self._release_generation_slots(input_batch, keep=pending)
            return self._materialize_native_output(async_output) if materialize_native else async_output

        # Non-CUDA execution keeps the synchronous materialization path. Final
        # generation stages publish audio only through multimodal_outputs.
        self._reserve_native_data_plane_outputs(output)
        multimodal_outputs = self._build_pooler_output(model_output, num_reqs)
        output.multimodal_outputs = [
            _ensure_tensor_values(payload) if payload else {} for payload in multimodal_outputs
        ]
        if not self._retains_state_across_chunks:
            self._release_generation_slots(input_batch, keep=pending)
        return self._finalize_native_data_plane_output(output)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _update_pending_generation_recv_hold(
        self,
        req_ids: Iterable[str],
        pending_req_ids: set[str],
    ) -> None:
        plane = getattr(self, "_omni_data_plane", None)
        update = getattr(plane, "update_pending_generation_recv_hold", None)
        if callable(update):
            update(req_ids, pending_req_ids)

    def _apply_block_table_staged_writes_if_available(self) -> None:
        """Flush block-table writes only when this stage has a writer.

        Generation stages such as Code2Wav do not use KV cache or attention
        metadata. Newer vLLM BlockTable implementations assert that a fused
        writer exists before applying staged writes; no-KV generation stages
        legitimately do not have one.
        """
        block_tables = getattr(self, "block_tables", None)
        if block_tables is None:
            return
        if getattr(block_tables, "fused_writer", None) is None:
            return
        block_tables.apply_staged_writes()

    @staticmethod
    def _build_pooler_output(
        model_output: OmniOutput,
        num_reqs: int,
    ) -> list[dict[str, Any] | None]:
        """Extract per-request pooler payloads from model output.

        Code2Wav's ``make_omni_output`` returns
        ``{"model_outputs": [tensor_per_req, ...], "sr": [...]}``,
        so each value is a ``list`` with ``len == num_reqs``.
        """
        mm = model_output.multimodal_outputs
        if not isinstance(mm, dict):
            logger.warning(
                "Unexpected multimodal_outputs type: %s; returning empty pooler_output",
                type(mm).__name__ if mm is not None else "None",
            )
            return [None] * num_reqs

        return _materialize_generation_payload_list(mm, num_reqs, copy_cpu=True)

    @staticmethod
    def _build_pooler_output_from_cpu(
        multimodal_outputs: dict[str, Any] | None,
        num_reqs: int,
    ) -> list[dict[str, Any] | None]:
        """Build per-request payloads after an async whole-batch D2H copy."""
        if not isinstance(multimodal_outputs, dict):
            return [None] * num_reqs

        if multimodal_outputs and num_reqs > 1:
            columns: list[list[torch.Tensor] | tuple[torch.Tensor, ...]] = []
            for value in multimodal_outputs.values():
                if isinstance(value, torch.Tensor) and value.ndim and value.shape[0] == num_reqs:
                    if value.device.type != "cpu" or not value.is_contiguous() or value.requires_grad:
                        break
                    columns.append(value.unbind())
                elif (
                    isinstance(value, list)
                    and len(value) == num_reqs
                    and all(
                        isinstance(t, torch.Tensor)
                        and t.device.type == "cpu"
                        and t.is_contiguous()
                        and not t.requires_grad
                        for t in value
                    )
                ):
                    columns.append(value)
                else:
                    break
            else:
                owned_tensors = _OwnedTensorTracker()
                isolated_columns = [owned_tensors.claim_sequence(column) for column in columns]
                return [dict(zip(multimodal_outputs, row, strict=True)) for row in zip(*isolated_columns, strict=True)]

        return _materialize_generation_payload_list(multimodal_outputs, num_reqs, copy_cpu=False)

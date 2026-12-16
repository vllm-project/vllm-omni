# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Lock-free cross-die SDMA IPC runtime and double-buffered weight ring for Ascend NPU.

Provides a lightweight pure-Python ``ctypes`` binding over ``libascendcl.so``
for cross-die HBM memory sharing (``aclrtIpcMemGetExportKey`` /
``aclrtIpcMemImportByKey`` / ``aclrtIpcMemClose``) and one-sided asynchronous
SDMA pulls (``aclrtMemcpyAsync``), paired with a model-agnostic 2-slot
double-buffered weight prefetch ring that is safe under ``torch.npu.NPUGraph``
capture and gracefully falls back to ``torch.distributed.all_to_all_single``.
"""

from __future__ import annotations

import ctypes
import logging
import weakref
from collections.abc import Callable, Sequence
from contextlib import suppress
from typing import Any

import torch
import torch.distributed as dist

try:
    from vllm.logger import init_logger

    logger = init_logger(__name__)
except ImportError:  # pragma: no cover - fallback for minimal CPU test environments
    logger = logging.getLogger(__name__)

# CANN ``aclrtIpcMemGetExportKey`` requires 2 MiB alignment and 2 MiB-multiple
# export size on Ascend HBM allocations.
IPC_MEM_ALIGN_BYTES: int = 2 * 1024 * 1024

__all__ = [
    "IPC_MEM_ALIGN_BYTES",
    "AclSdmaIpcRuntime",
    "CrossDieSdmaIpcGroup",
    "DoubleBufferedSdmaWeightRing",
    "align_up_2m",
    "allocate_2m_aligned_tensor",
    "validate_2m_ipc_buffer",
]


def align_up_2m(nbytes: int) -> int:
    """Round ``nbytes`` up to the nearest 2 MiB boundary."""
    n = int(nbytes)
    if n < 0:
        raise ValueError(f"nbytes must be non-negative, got {n}")
    if n == 0:
        return 0
    return ((n + IPC_MEM_ALIGN_BYTES - 1) // IPC_MEM_ALIGN_BYTES) * IPC_MEM_ALIGN_BYTES


def allocate_2m_aligned_tensor(
    num_elems: int,
    *,
    dtype: torch.dtype,
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Allocate a 2 MiB-aligned contiguous 1D tensor suitable for CANN IPC export.

    Allocates ``align_up_2m(payload_bytes) + 2 MiB`` backing storage so the
    returned view starts on an exact 2 MiB address AND the entire rounded export
    region ``[aligned_ptr, aligned_ptr + export_bytes)`` lies strictly within
    the backing storage. Callers MUST keep the returned ``backing_tensor`` alive
    for as long as the view or its IPC handle is in use.

    Returns:
        ``(aligned_view, backing_tensor, export_bytes)``.
    """
    n_elems = int(num_elems)
    if n_elems <= 0:
        raise ValueError(f"num_elems must be positive, got {n_elems}")
    elem_size = int(torch.empty((), dtype=dtype).element_size())
    if IPC_MEM_ALIGN_BYTES % elem_size != 0:
        raise ValueError(f"dtype element size {elem_size} does not divide 2 MiB")

    payload_bytes = n_elems * elem_size
    export_bytes = align_up_2m(payload_bytes)
    raw_elems = (export_bytes + IPC_MEM_ALIGN_BYTES) // elem_size

    # Allocate outside inference_mode so the static buffer remains writable
    # across inference_mode / no_grad and NPUGraph replay boundaries.
    with torch.inference_mode(False), torch.no_grad():
        backing = torch.empty((raw_elems,), dtype=dtype, device=device)
        raw_ptr = int(backing.data_ptr())
        aligned_ptr = align_up_2m(raw_ptr)
        elem_off = (aligned_ptr - raw_ptr) // elem_size
        aligned_view = backing[elem_off : elem_off + n_elems]

    return aligned_view, backing, export_bytes


def validate_2m_ipc_buffer(tensor: torch.Tensor) -> int:
    """Validate that ``tensor`` satisfies CANN 2 MiB IPC alignment and bounds.

    Returns:
        The 2 MiB-rounded ``export_bytes`` size to pass to ``ipc_export_key``.

    Raises:
        ValueError: If the tensor is empty, non-contiguous, misaligned, or its
            backing storage cannot cover the 2 MiB-rounded export length.
    """
    if not tensor.is_contiguous():
        raise ValueError("IPC buffer must be contiguous")
    nbytes = int(tensor.numel()) * int(tensor.element_size())
    if nbytes <= 0:
        raise ValueError("IPC buffer must be non-empty")
    ptr = int(tensor.data_ptr())
    if (ptr % IPC_MEM_ALIGN_BYTES) != 0:
        raise ValueError(
            f"IPC buffer pointer 0x{ptr:x} is not 2 MiB aligned; allocate via allocate_2m_aligned_tensor()"
        )
    export_bytes = align_up_2m(nbytes)
    storage_offset_bytes = int(tensor.storage_offset()) * int(tensor.element_size())
    storage_bytes = int(tensor.untyped_storage().nbytes())
    if (storage_offset_bytes + export_bytes) > storage_bytes:
        raise ValueError(
            f"IPC buffer backing storage ({storage_bytes} B) cannot cover offset "
            f"{storage_offset_bytes} B + 2 MiB-rounded export size {export_bytes} B"
        )
    return export_bytes


def _stream_handle(stream: Any) -> int:
    if stream is None:
        return 0
    if isinstance(stream, int):
        return stream
    return int(getattr(stream, "npu_stream", getattr(stream, "cuda_stream", 0)))


def _default_allgather_object(out_list: list[Any], obj: Any, group: Any) -> None:
    dist.all_gather_object(out_list, obj, group=group)


def _default_allreduce_min(local_val: float, device: torch.device, group: Any) -> float:
    flag = torch.tensor([float(local_val)], dtype=torch.float32, device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
    return float(flag.item())


def _default_alltoall_exchange(
    send_buf: torch.Tensor,
    recv_buf: torch.Tensor,
    group: Any,
    rank: int,
) -> None:
    """NPUGraph-safe 2-rank peer buffer swap via ``all_to_all_single``."""
    send_flat = send_buf.reshape(-1)
    recv_flat = recv_buf.reshape(-1)
    n = int(send_flat.numel())
    splits = [0, n] if rank == 0 else [n, 0]
    dist.all_to_all_single(
        recv_flat,
        send_flat,
        output_split_sizes=splits,
        input_split_sizes=splits,
        group=group,
    )


def _finalize_ipc_keys(
    runtime: AclSdmaIpcRuntime,
    imported_keys: list[bytes],
    exported_keys: list[bytes],
) -> None:
    for key in imported_keys:
        with suppress(Exception):
            runtime.ipc_close(key)
    for key in exported_keys:
        with suppress(Exception):
            runtime.ipc_close(key)
    imported_keys.clear()
    exported_keys.clear()


class AclSdmaIpcRuntime:
    """Lazy ``ctypes`` binding over ``libascendcl.so`` for cross-die SDMA IPC.

    No NPU device context is initialized on import or construction; the shared
    library is resolved lazily on first use.
    """

    ACL_MEMCPY_DEVICE_TO_DEVICE: int = 3
    ACL_RT_IPC_MEM_EXPORT_FLAG_DISABLE_PID_VALIDATION: int = 1
    ACL_RT_IPC_MEM_IMPORT_FLAG_ENABLE_PEER_ACCESS: int = 1
    IPC_KEY_LEN: int = 65

    def __init__(
        self,
        *,
        lib_name: str = "libascendcl.so",
        lib_loader: Callable[[str], Any] | None = None,
    ) -> None:
        self._lib_name = lib_name
        self._lib_loader = lib_loader or ctypes.CDLL
        self._lib: Any = None
        self._load_attempted: bool = False
        self._available: bool = False
        self._fn_enable_peer: Any = None
        self._fn_export_key: Any = None
        self._fn_import_key: Any = None
        self._fn_close_key: Any = None
        self._fn_memcpy_async: Any = None
        self._fn_memcpy_sync: Any = None

    def _ensure_loaded(self) -> bool:
        if self._load_attempted:
            return self._available
        self._load_attempted = True
        try:
            lib = self._lib_loader(self._lib_name)
            fn_enable_peer = getattr(lib, "aclrtDeviceEnablePeerAccess", None)
            fn_export_key = getattr(lib, "aclrtIpcMemGetExportKey", None)
            fn_import_key = getattr(lib, "aclrtIpcMemImportByKey", None)
            fn_close_key = getattr(lib, "aclrtIpcMemClose", None)
            fn_memcpy_async = getattr(lib, "aclrtMemcpyAsync", None)
            fn_memcpy_sync = getattr(lib, "aclrtMemcpy", None)
            if any(
                fn is None
                for fn in (
                    fn_enable_peer,
                    fn_export_key,
                    fn_import_key,
                    fn_close_key,
                    fn_memcpy_async,
                    fn_memcpy_sync,
                )
            ):
                return False

            fn_enable_peer.argtypes = [ctypes.c_int32, ctypes.c_uint32]
            fn_enable_peer.restype = ctypes.c_int

            fn_export_key.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_char_p,
                ctypes.c_size_t,
                ctypes.c_uint64,
            ]
            fn_export_key.restype = ctypes.c_int

            fn_import_key.argtypes = [
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_char_p,
                ctypes.c_uint64,
            ]
            fn_import_key.restype = ctypes.c_int

            fn_close_key.argtypes = [ctypes.c_char_p]
            fn_close_key.restype = ctypes.c_int

            fn_memcpy_async.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            fn_memcpy_async.restype = ctypes.c_int

            fn_memcpy_sync.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int32,
            ]
            fn_memcpy_sync.restype = ctypes.c_int

            self._lib = lib
            self._fn_enable_peer = fn_enable_peer
            self._fn_export_key = fn_export_key
            self._fn_import_key = fn_import_key
            self._fn_close_key = fn_close_key
            self._fn_memcpy_async = fn_memcpy_async
            self._fn_memcpy_sync = fn_memcpy_sync
            self._available = True
        except Exception as exc:
            logger.debug("Ascend SDMA IPC runtime unavailable (%s: %s).", type(exc).__name__, exc)
            self._available = False
        return self._available

    def is_available(self) -> bool:
        """Return ``True`` if all required ``libascendcl.so`` IPC symbols loaded."""
        return self._ensure_loaded()

    def enable_peer_access(self, peer_device_id: int, flags: int = 0) -> int:
        if not self._ensure_loaded():
            return -1
        return int(self._fn_enable_peer(ctypes.c_int32(int(peer_device_id)), ctypes.c_uint32(int(flags))))

    def ipc_export_key(self, ptr: int, nbytes: int, *, flags: int | None = None) -> tuple[int, bytes]:
        if not self._ensure_loaded() or int(nbytes) <= 0:
            return -1, b""
        export_flags = self.ACL_RT_IPC_MEM_EXPORT_FLAG_DISABLE_PID_VALIDATION if flags is None else int(flags)
        buf = ctypes.create_string_buffer(128)
        rc = int(
            self._fn_export_key(
                ctypes.c_void_p(int(ptr)),
                ctypes.c_size_t(int(nbytes)),
                buf,
                ctypes.c_size_t(self.IPC_KEY_LEN),
                ctypes.c_uint64(export_flags),
            )
        )
        return rc, buf.value

    def ipc_import_by_key(self, key: bytes, *, flags: int | None = None) -> tuple[int, int]:
        if not self._ensure_loaded() or not key:
            return -1, 0
        import_flags = self.ACL_RT_IPC_MEM_IMPORT_FLAG_ENABLE_PEER_ACCESS if flags is None else int(flags)
        out_ptr = ctypes.c_void_p(0)
        rc = int(
            self._fn_import_key(
                ctypes.byref(out_ptr),
                key,
                ctypes.c_uint64(import_flags),
            )
        )
        return rc, int(out_ptr.value or 0)

    def ipc_close(self, key: bytes) -> int:
        if not self._ensure_loaded() or not key:
            return 0
        return int(self._fn_close_key(key))

    def memcpy_d2d_async(self, dst_ptr: int, src_ptr: int, nbytes: int, stream_ptr: int) -> None:
        if not self._ensure_loaded():
            raise RuntimeError("AclSdmaIpcRuntime.aclrtMemcpyAsync is unavailable")
        rc = int(
            self._fn_memcpy_async(
                ctypes.c_void_p(int(dst_ptr)),
                ctypes.c_size_t(int(nbytes)),
                ctypes.c_void_p(int(src_ptr)),
                ctypes.c_size_t(int(nbytes)),
                ctypes.c_int32(self.ACL_MEMCPY_DEVICE_TO_DEVICE),
                ctypes.c_void_p(int(stream_ptr)),
            )
        )
        if rc != 0:
            raise RuntimeError(f"aclrtMemcpyAsync D2D failed rc={rc} (nbytes={nbytes})")

    def memcpy_d2d_sync(self, dst_ptr: int, src_ptr: int, nbytes: int) -> None:
        if not self._ensure_loaded():
            raise RuntimeError("AclSdmaIpcRuntime.aclrtMemcpy is unavailable")
        rc = int(
            self._fn_memcpy_sync(
                ctypes.c_void_p(int(dst_ptr)),
                ctypes.c_size_t(int(nbytes)),
                ctypes.c_void_p(int(src_ptr)),
                ctypes.c_size_t(int(nbytes)),
                ctypes.c_int32(self.ACL_MEMCPY_DEVICE_TO_DEVICE),
            )
        )
        if rc != 0:
            raise RuntimeError(f"aclrtMemcpy D2D failed rc={rc} (nbytes={nbytes})")


class CrossDieSdmaIpcGroup:
    """Two-rank cross-die NPU IPC session with atomic consensus rollback.

    Exports a sequence of 2 MiB-aligned local buffers, exchanges keys in a
    single ``all_gather_object``, imports peer device pointers, and verifies
    both ranks succeeded via a ``float32 MIN`` consensus vote. Any single-rank
    failure cleanly closes all opened handles on both ranks with zero leaks.
    """

    def __init__(
        self,
        *,
        runtime: AclSdmaIpcRuntime | None = None,
        process_group: Any = None,
        rank: int | None = None,
        world_size: int | None = None,
        allgather_object_fn: Callable[[list[Any], Any, Any], None] | None = None,
        allreduce_min_fn: Callable[[float, torch.device, Any], float] | None = None,
    ) -> None:
        self._runtime = runtime if runtime is not None else AclSdmaIpcRuntime()
        self._process_group = process_group
        self._rank = rank
        self._world_size = world_size
        self._allgather_object_fn = allgather_object_fn or _default_allgather_object
        self._allreduce_min_fn = allreduce_min_fn or _default_allreduce_min

        self._peer_ptrs: tuple[int, ...] = ()
        self._peer_nbytes: tuple[int, ...] = ()
        self._exported_keys: list[bytes] = []
        self._imported_keys: list[bytes] = []
        self._finalizer: weakref.finalize | None = None

    @property
    def is_ready(self) -> bool:
        return bool(self._peer_ptrs)

    @property
    def peer_ptrs(self) -> tuple[int, ...]:
        return self._peer_ptrs

    @property
    def num_buffers(self) -> int:
        return len(self._peer_ptrs)

    def _resolve_rank_world(self) -> tuple[int, int]:
        rank = self._rank if self._rank is not None else int(dist.get_rank(self._process_group))
        world = self._world_size if self._world_size is not None else int(dist.get_world_size(self._process_group))
        return int(rank), int(world)

    def setup(
        self,
        local_buffers: Sequence[torch.Tensor],
        *,
        device: torch.device | None = None,
        local_device_id: int | None = None,
    ) -> bool:
        """Export ``local_buffers`` and import peer pointers across both ranks."""
        self.close()
        n_bufs = len(local_buffers)
        if n_bufs == 0:
            return False

        rank, world = self._resolve_rank_world()
        if world != 2 or rank not in (0, 1):
            return False

        dev = device if device is not None else local_buffers[0].device
        dev_id = (
            int(local_device_id) if local_device_id is not None else (int(dev.index) if dev.index is not None else rank)
        )

        local_keys: list[bytes] = []
        imported_keys: list[bytes] = []
        peer_ptrs: list[int] = []
        peer_nbytes: list[int] = []
        local_ok = 1.0
        err_msg = ""

        if not self._runtime.is_available():
            local_ok = 0.0
            err_msg = "libascendcl.so IPC symbols unavailable"
        else:
            for idx, buf in enumerate(local_buffers):
                try:
                    export_bytes = validate_2m_ipc_buffer(buf)
                except ValueError as exc:
                    local_ok = 0.0
                    err_msg = f"buffer {idx}: {exc}"
                    break
                rc, key = self._runtime.ipc_export_key(int(buf.data_ptr()), export_bytes)
                if rc != 0 or not key:
                    local_ok = 0.0
                    err_msg = f"ipc_export_key failed rc={rc} at idx={idx}"
                    break
                local_keys.append(key)
                peer_nbytes.append(int(buf.numel()) * int(buf.element_size()))

        gathered: list[Any] = [None, None]
        try:
            payload = (dev_id, local_keys, peer_nbytes) if local_ok > 0.5 else None
            self._allgather_object_fn(gathered, payload, self._process_group)
        except Exception as exc:
            local_ok = 0.0
            err_msg = f"all_gather_object failed ({type(exc).__name__}: {exc})"

        peer_entry = gathered[1 - rank] if len(gathered) == 2 else None
        resolved_peer_nbytes: list[int] = []
        if (
            local_ok > 0.5
            and isinstance(peer_entry, tuple)
            and len(peer_entry) == 3
            and isinstance(peer_entry[1], list)
            and isinstance(peer_entry[2], list)
            and len(peer_entry[1]) == n_bufs
            and len(peer_entry[2]) == n_bufs
        ):
            peer_dev_id, peer_keys, raw_peer_nbytes = int(peer_entry[0]), peer_entry[1], peer_entry[2]
            # Best-effort: HCCL may have already enabled peer access between the two dies.
            with suppress(Exception):
                self._runtime.enable_peer_access(peer_dev_id, 0)
            for idx, pkey in enumerate(peer_keys):
                rc, pptr = self._runtime.ipc_import_by_key(pkey)
                if rc != 0 or pptr == 0:
                    local_ok = 0.0
                    err_msg = f"ipc_import_by_key failed rc={rc} at idx={idx}"
                    break
                imported_keys.append(pkey)
                peer_ptrs.append(pptr)
                resolved_peer_nbytes.append(int(raw_peer_nbytes[idx]))
        elif local_ok > 0.5:
            local_ok = 0.0
            err_msg = "peer IPC export failed"

        global_ok = self._allreduce_min_fn(local_ok, dev, self._process_group)
        if global_ok < 0.5:
            _finalize_ipc_keys(self._runtime, imported_keys, local_keys)
            if rank == 0:
                logger.warning(
                    "Ascend SDMA IPC setup rolled back (%s); callers should fall back to collectives.",
                    err_msg or "peer rank failed",
                )
            return False

        self._exported_keys = local_keys
        self._imported_keys = imported_keys
        self._peer_ptrs = tuple(peer_ptrs)
        self._peer_nbytes = tuple(resolved_peer_nbytes)
        self._finalizer = weakref.finalize(
            self,
            _finalize_ipc_keys,
            self._runtime,
            self._imported_keys,
            self._exported_keys,
        )
        return True

    def pull_async(
        self,
        slot_idx: int,
        dst_ptr: int,
        nbytes: int,
        stream_ptr: int,
        *,
        capturing: bool = False,
        compute_stream: Any = None,
        comm_stream: Any = None,
    ) -> None:
        """Issue a one-sided asynchronous SDMA pull from peer buffer ``slot_idx``.

        Under ``TASK_QUEUE_ENABLE=1`` in eager mode (``capturing=False``),
        ``torch.npu.Event`` waits execute on PyTorch's async task queue while
        direct ``ctypes`` calls to ``aclrtMemcpyAsync`` submit immediately;
        synchronizing ``compute_stream`` before and ``comm_stream`` after the
        copy eliminates that race in eager mode while emitting zero host syncs
        during ``NPUGraph`` capture (``capturing=True``).
        """
        if not self._peer_ptrs:
            raise RuntimeError("CrossDieSdmaIpcGroup is not initialized")
        if not (0 <= slot_idx < len(self._peer_ptrs)):
            raise IndexError(f"slot_idx {slot_idx} out of range [0, {len(self._peer_ptrs)})")
        n = int(nbytes)
        if n <= 0 or n > self._peer_nbytes[slot_idx]:
            raise ValueError(f"nbytes={n} out of bounds for peer slot {slot_idx} ({self._peer_nbytes[slot_idx]} B)")

        if not capturing and compute_stream is not None:
            compute_stream.synchronize()
        self._runtime.memcpy_d2d_async(
            int(dst_ptr),
            self._peer_ptrs[slot_idx],
            n,
            int(stream_ptr),
        )
        if not capturing and comm_stream is not None:
            comm_stream.synchronize()

    def close(self) -> None:
        """Idempotently close all imported and exported IPC handles."""
        if self._finalizer is not None:
            self._finalizer.detach()
            self._finalizer = None
        _finalize_ipc_keys(self._runtime, self._imported_keys, self._exported_keys)
        self._peer_ptrs = ()
        self._peer_nbytes = ()

    def __enter__(self) -> CrossDieSdmaIpcGroup:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class DoubleBufferedSdmaWeightRing:
    """Model-agnostic 2-slot double-buffered peer weight prefetch ring.

    Prefetches peer layer shard ``layer_idx`` into ``peer_slots[layer_idx & 1]``
    on a dedicated communication stream while the compute stream processes the
    current layer. Uses lock-free one-sided SDMA pulls via
    :class:`CrossDieSdmaIpcGroup` when available and automatically falls back
    to NPUGraph-safe ``dist.all_to_all_single`` otherwise.

    Maintains a strict 1:1 per-layer event bijection (``ev_comm_start``,
    ``ev_comm_ready``, ``ev_slot_free``) with zero reused or dangling events so
    an entire multi-layer loop can be captured inside a single ``NPUGraph``.
    """

    def __init__(
        self,
        local_packs: Sequence[torch.Tensor],
        *,
        process_group: Any = None,
        rank: int | None = None,
        world_size: int | None = None,
        enable_sdma: bool = True,
        runtime: AclSdmaIpcRuntime | None = None,
        npu_ns: Any = None,
        alltoall_exchange_fn: Callable[[torch.Tensor, torch.Tensor, Any, int], None] | None = None,
        allgather_object_fn: Callable[[list[Any], Any, Any], None] | None = None,
        allreduce_min_fn: Callable[[float, torch.device, Any], float] | None = None,
    ) -> None:
        if not local_packs:
            raise ValueError("local_packs must contain at least one tensor")

        ref = local_packs[0]
        if not ref.is_contiguous() or ref.numel() <= 0:
            raise ValueError("local_packs[0] must be non-empty and contiguous")
        for idx, pack in enumerate(local_packs[1:], start=1):
            if (
                not pack.is_contiguous()
                or pack.shape != ref.shape
                or pack.dtype != ref.dtype
                or pack.device != ref.device
            ):
                raise ValueError(f"local_packs[{idx}] shape/dtype/device/contiguity mismatches local_packs[0]")

        self._local_packs: tuple[torch.Tensor, ...] = tuple(local_packs)
        self._num_layers: int = len(self._local_packs)
        self._pack_bytes: int = int(ref.numel()) * int(ref.element_size())
        self._device: torch.device = ref.device
        self._process_group = process_group
        self._rank: int = int(rank) if rank is not None else int(dist.get_rank(process_group))
        self._world_size: int = int(world_size) if world_size is not None else int(dist.get_world_size(process_group))
        if self._world_size != 2 or self._rank not in (0, 1):
            raise ValueError(
                f"DoubleBufferedSdmaWeightRing requires 2-rank group, got rank={self._rank} world={self._world_size}"
            )

        self._npu_ns = npu_ns if npu_ns is not None else getattr(torch, "npu", None)
        self._alltoall_exchange_fn = alltoall_exchange_fn or _default_alltoall_exchange

        with torch.inference_mode(False), torch.no_grad():
            self._peer_slots: list[torch.Tensor] = [torch.empty_like(ref), torch.empty_like(ref)]
        self._slot_ptrs: tuple[int, int] = (
            int(self._peer_slots[0].data_ptr()),
            int(self._peer_slots[1].data_ptr()),
        )

        if self._npu_ns is not None and hasattr(self._npu_ns, "Stream") and hasattr(self._npu_ns, "Event"):
            self._comm_stream: Any = self._npu_ns.Stream(device=self._device)
            self._ev_comm_start: list[Any] = [self._npu_ns.Event() for _ in range(self._num_layers)]
            self._ev_comm_ready: list[Any] = [self._npu_ns.Event() for _ in range(self._num_layers)]
            self._ev_slot_free: list[Any] = [self._npu_ns.Event() for _ in range(self._num_layers)]
        else:
            self._comm_stream = None
            self._ev_comm_start = []
            self._ev_comm_ready = []
            self._ev_slot_free = []

        self._ipc_group: CrossDieSdmaIpcGroup | None = None
        if enable_sdma:
            ipc_group = CrossDieSdmaIpcGroup(
                runtime=runtime,
                process_group=process_group,
                rank=self._rank,
                world_size=self._world_size,
                allgather_object_fn=allgather_object_fn,
                allreduce_min_fn=allreduce_min_fn,
            )
            if ipc_group.setup(self._local_packs, device=self._device):
                self._ipc_group = ipc_group

        self._closed: bool = False

    @property
    def uses_sdma(self) -> bool:
        return self._ipc_group is not None and self._ipc_group.is_ready

    @property
    def backend(self) -> str:
        return "sdma" if self.uses_sdma else "all_to_all_single"

    @property
    def num_layers(self) -> int:
        return self._num_layers

    @property
    def comm_stream(self) -> Any:
        return self._comm_stream

    def peer_slot(self, layer_idx: int) -> torch.Tensor:
        return self._peer_slots[int(layer_idx) & 1]

    def peer_slot_ptr(self, layer_idx: int) -> int:
        return self._slot_ptrs[int(layer_idx) & 1]

    def _resolve_compute_stream(self, compute_stream: Any) -> Any:
        if compute_stream is not None:
            return compute_stream
        if self._npu_ns is not None and hasattr(self._npu_ns, "current_stream"):
            return self._npu_ns.current_stream(self._device)
        return None

    def prefetch(
        self,
        layer_idx: int,
        *,
        compute_stream: Any = None,
        capturing: bool = False,
    ) -> None:
        """Schedule asynchronous prefetch of peer layer ``layer_idx`` into ``slot = layer_idx & 1``."""
        if self._closed:
            raise RuntimeError("DoubleBufferedSdmaWeightRing is closed")
        k = int(layer_idx)
        if not (0 <= k < self._num_layers):
            raise IndexError(f"layer_idx {k} out of range [0, {self._num_layers})")

        slot_idx = k & 1
        comp_stream = self._resolve_compute_stream(compute_stream)
        comm_stream = self._comm_stream

        if comm_stream is not None and self._npu_ns is not None:
            self._ev_comm_start[k].record(comp_stream)
            with self._npu_ns.stream(comm_stream):
                if k >= 2:
                    comm_stream.wait_event(self._ev_slot_free[k - 2])
                comm_stream.wait_event(self._ev_comm_start[k])
                if self.uses_sdma:
                    assert self._ipc_group is not None
                    self._ipc_group.pull_async(
                        k,
                        self._slot_ptrs[slot_idx],
                        self._pack_bytes,
                        _stream_handle(comm_stream),
                        capturing=capturing,
                        compute_stream=comp_stream,
                        comm_stream=comm_stream,
                    )
                else:
                    self._alltoall_exchange_fn(
                        self._local_packs[k],
                        self._peer_slots[slot_idx],
                        self._process_group,
                        self._rank,
                    )
                self._ev_comm_ready[k].record(comm_stream)
        else:
            if self.uses_sdma:
                assert self._ipc_group is not None
                self._ipc_group.pull_async(
                    k,
                    self._slot_ptrs[slot_idx],
                    self._pack_bytes,
                    0,
                    capturing=capturing,
                    compute_stream=comp_stream,
                    comm_stream=None,
                )
            else:
                self._alltoall_exchange_fn(
                    self._local_packs[k],
                    self._peer_slots[slot_idx],
                    self._process_group,
                    self._rank,
                )

    def wait_ready(self, layer_idx: int, *, compute_stream: Any = None) -> torch.Tensor:
        """Order ``compute_stream`` after peer layer ``layer_idx`` arrives and return its slot."""
        if self._closed:
            raise RuntimeError("DoubleBufferedSdmaWeightRing is closed")
        k = int(layer_idx)
        if not (0 <= k < self._num_layers):
            raise IndexError(f"layer_idx {k} out of range [0, {self._num_layers})")
        comp_stream = self._resolve_compute_stream(compute_stream)
        if self._comm_stream is not None and comp_stream is not None:
            comp_stream.wait_event(self._ev_comm_ready[k])
        return self._peer_slots[k & 1]

    def mark_slot_free(self, layer_idx: int, *, compute_stream: Any = None) -> None:
        """Signal that compute finished reading ``slot = layer_idx & 1``.

        Records ``ev_slot_free[layer_idx]`` only when ``layer_idx + 2 < num_layers``
        so every recorded event is paired 1:1 with ``prefetch(layer_idx + 2)``.
        """
        if self._closed:
            raise RuntimeError("DoubleBufferedSdmaWeightRing is closed")
        k = int(layer_idx)
        if not (0 <= k < self._num_layers):
            raise IndexError(f"layer_idx {k} out of range [0, {self._num_layers})")
        if self._comm_stream is not None and (k + 2) < self._num_layers:
            comp_stream = self._resolve_compute_stream(compute_stream)
            self._ev_slot_free[k].record(comp_stream)

    def close(self) -> None:
        """Idempotently release IPC handles and staging slot references."""
        if self._closed:
            return
        self._closed = True
        if self._ipc_group is not None:
            self._ipc_group.close()
            self._ipc_group = None
        self._peer_slots.clear()

    def __enter__(self) -> DoubleBufferedSdmaWeightRing:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

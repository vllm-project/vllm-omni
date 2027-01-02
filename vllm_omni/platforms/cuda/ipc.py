# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CUDA IPC slab pool and async cross-process CUDA event primitives."""

from __future__ import annotations

import ctypes
import functools
from contextlib import contextmanager
from typing import Any

import torch

_OK, _PEER_EXISTS, _EV_IPC, _EV_LOCAL = 0, 704, 0x06, 0x02
_LAZY_PEER, _D2D, _HANDLE_BYTES, _SLAB_ALIGN = 0x01, 3, 64, 256
_CAPTURE_NONE, _EV_RECORD_EXTERNAL = 0, 0x01


class _IpcHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_char * _HANDLE_BYTES)]


@functools.lru_cache(maxsize=1)
def _cudart() -> ctypes.CDLL:
    lib = None
    for name in ("libcudart.so", "libcudart.so.13", "libcudart.so.12", "libcudart.so.11.0", None):
        try:
            if hasattr((cand := ctypes.CDLL(name)), "cudaIpcOpenMemHandle"):
                lib = cand
                break
        except OSError:
            continue
    if lib is None:
        raise RuntimeError("CUDA runtime library with IPC symbols is unavailable")
    vp, ci = ctypes.c_void_p, ctypes.c_int
    t = dict(v=vp, i=ci, u=ctypes.c_uint, z=ctypes.c_size_t, V=ctypes.POINTER(vp), I=ctypes.POINTER(ci), h=_IpcHandle)
    t.update(H=ctypes.POINTER(_IpcHandle), s=ctypes.c_char_p)
    specs = (
        "cudaGetDevice=I:i cudaSetDevice=i:i cudaDeviceCanAccessPeer=Iii:i cudaDeviceEnablePeerAccess=iu:i "
        "cudaMalloc=Vz:i cudaFree=v:i cudaMemcpyAsync=vvziv:i cudaEventCreateWithFlags=Vu:i cudaEventDestroy=v:i "
        "cudaEventRecord=vv:i cudaStreamWaitEvent=vvu:i cudaStreamSynchronize=v:i cudaIpcGetMemHandle=Hv:i "
        "cudaIpcOpenMemHandle=Vhu:i cudaIpcCloseMemHandle=v:i cudaIpcGetEventHandle=Hv:i cudaIpcOpenEventHandle=Vh:i "
        "cudaGetLastError=:i cudaGetErrorString=i:s"
    )
    for name, sig in (item.split("=") for item in specs.split()):
        args, res = sig.split(":")
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = [t[c] for c in args], t[res]
    for name, sig in (("cudaStreamIsCapturing", "vI:i"), ("cudaEventRecordWithFlags", "vvu:i")):
        if (fn := getattr(lib, name, None)) is not None:
            args, res = sig.split(":")
            fn.argtypes, fn.restype = [t[c] for c in args], t[res]
    return lib


def _ck(rc: int, op: str) -> None:
    if rc != _OK:
        rt = _cudart()
        rt.cudaGetLastError()
        raw = rt.cudaGetErrorString(rc)
        raise RuntimeError(f"{op} failed: {raw.decode('utf-8', 'replace') if raw else rc} (cudaError={rc})")


def is_cuda_ipc_available() -> bool:
    try:
        return torch.cuda.is_available() and torch.version.hip is None and _cudart() is not None
    except RuntimeError:
        return False


def current_device_index() -> int:
    return int(torch.accelerator.current_device_index())


def get_device_uuid(device_index: int) -> bytes:
    raw = bytes(int(b) & 0xFF for b in torch.cuda.get_device_properties(device_index).uuid.bytes)
    if len(raw) != 16:
        raise RuntimeError(f"Unexpected CUDA UUID length {len(raw)} for device {device_index}")
    return raw


def _destroy_events(rt: ctypes.CDLL, evs: list[int]) -> None:
    for ptr in evs:
        if rt.cudaEventDestroy(ptr) != _OK:
            rt.cudaGetLastError()
    evs.clear()


@contextmanager
def _cuda_dev(rt: ctypes.CDLL, dev: int) -> Any:
    cur = ctypes.c_int(-1)
    rc = rt.cudaGetDevice(ctypes.byref(cur))
    if rc != _OK:
        rt.cudaGetLastError()
    elif cur.value == dev and torch.cuda.is_initialized() and current_device_index() == dev:
        yield
        return
    with torch.cuda.device(dev):
        cur_after = ctypes.c_int(-1)
        rc_after = rt.cudaGetDevice(ctypes.byref(cur_after))
        if rc_after != _OK:
            rt.cudaGetLastError()
        if rc_after != _OK or cur_after.value != dev:
            _ck(rt.cudaSetDevice(dev), "cudaSetDevice")
        yield


def _record_handoff_event(rt: ctypes.CDLL, event: int, stream_ptr: int) -> None:
    is_capturing = getattr(rt, "cudaStreamIsCapturing", None)
    record_with_flags = getattr(rt, "cudaEventRecordWithFlags", None)
    if is_capturing is not None and record_with_flags is not None:
        status = ctypes.c_int(_CAPTURE_NONE)
        rc = is_capturing(stream_ptr, ctypes.byref(status))
        if rc == _OK and status.value != _CAPTURE_NONE:
            _ck(record_with_flags(event, stream_ptr, _EV_RECORD_EXTERNAL), "cudaEventRecordWithFlags(handoff)")
            return
        if rc != _OK:
            rt.cudaGetLastError()
    _ck(rt.cudaEventRecord(event, stream_ptr), "cudaEventRecord(handoff)")


def _make_ipc_events(rt: ctypes.CDLL, count: int, handles: bytes | None = None) -> tuple[list[int], bytes]:
    if handles is not None and len(handles) != count * _HANDLE_BYTES:
        raise ValueError("IPC event handles length mismatch")
    evs, out = [], bytearray()
    try:
        for i in range(count):
            ev = ctypes.c_void_p(0)
            if handles is None:
                eh = _IpcHandle()
                _ck(rt.cudaEventCreateWithFlags(ctypes.byref(ev), _EV_IPC), "cudaEventCreateWithFlags")
                _ck(rt.cudaIpcGetEventHandle(ctypes.byref(eh), int(ev.value or 0)), "cudaIpcGetEventHandle")
                out.extend(bytes(eh))
            else:
                raw = _IpcHandle.from_buffer_copy(handles[i * 64 : (i + 1) * 64])
                _ck(rt.cudaIpcOpenEventHandle(ctypes.byref(ev), raw), "cudaIpcOpenEventHandle")
            evs.append(int(ev.value or 0))
        return evs, bytes(out)
    except Exception:
        _destroy_events(rt, evs)
        raise


class CudaIpcWriterSlab:
    def __init__(self, device_index: int, num_slots: int, slot_bytes: int) -> None:
        if num_slots <= 0 or slot_bytes <= 0:
            raise ValueError("num_slots and slot_bytes must be positive")
        self._rt, self.device_index, self.num_slots = _cudart(), int(device_index), int(num_slots)
        self.slot_bytes: int = ((int(slot_bytes) + _SLAB_ALIGN - 1) // _SLAB_ALIGN) * _SLAB_ALIGN
        self.slab_bytes: int = self.num_slots * self.slot_bytes
        self._closed, self._drained, self.quarantined = False, False, False
        self._slab_ptr, self._handoff = 0, 0
        self._ready_events, self._done_events, self.last_sg_span_count = [], {}, 0
        with _cuda_dev(self._rt, self.device_index):
            torch.cuda.init()
            self.device_uuid = get_device_uuid(self.device_index)
            self._producer_stream = torch.cuda.Stream(device=self.device_index)
            try:
                rt, ptr, mh, hev = self._rt, ctypes.c_void_p(0), _IpcHandle(), ctypes.c_void_p(0)
                _ck(rt.cudaMalloc(ctypes.byref(ptr), self.slab_bytes), "cudaMalloc")
                self._slab_ptr = int(ptr.value or 0)
                _ck(rt.cudaIpcGetMemHandle(ctypes.byref(mh), self._slab_ptr), "cudaIpcGetMemHandle")
                _ck(rt.cudaEventCreateWithFlags(ctypes.byref(hev), _EV_LOCAL), "cudaEventCreateWithFlags")
                self.mem_handle, self._handoff = bytes(mh), int(hev.value or 0)
                self._ready_events, self.ready_event_handles = _make_ipc_events(rt, self.num_slots)
            except Exception:
                self.close(poisoned=True)
                raise

    def has_reader_done_events(self, reader_id: int) -> bool:
        return reader_id in self._done_events

    def register_reader_done_events(self, reader_id: int, done_handles: bytes) -> None:
        if reader_id not in self._done_events:
            with _cuda_dev(self._rt, self.device_index):
                self._done_events[reader_id] = _make_ipc_events(self._rt, self.num_slots, done_handles)[0]

    def write_slot(
        self,
        slot_idx: int,
        prev_done_mask: int,
        tensors: list[torch.Tensor],
        copy_items: list[tuple[int, int, int]],
        *,
        wait_done_events: bool = True,
    ) -> None:
        if self._closed:
            raise RuntimeError("CudaIpcWriterSlab is closed")
        rt = self._rt
        self._drained = False
        with _cuda_dev(rt, self.device_index):
            c_ptr = int(torch.cuda.current_stream(self.device_index).cuda_stream)
            p_ptr = int(self._producer_stream.cuda_stream)
            if c_ptr != p_ptr:
                _record_handoff_event(rt, self._handoff, c_ptr)
                _ck(rt.cudaStreamWaitEvent(p_ptr, self._handoff, 0), "cudaStreamWaitEvent(handoff)")
            if wait_done_events and prev_done_mask:
                for rid in range(8):
                    if prev_done_mask & (1 << rid):
                        if (evs := self._done_events.get(rid)) is None:
                            raise RuntimeError(f"Missing done_event handles for reader_id={rid}")
                        _ck(rt.cudaStreamWaitEvent(p_ptr, evs[slot_idx], 0), "cudaStreamWaitEvent(done)")
            base = self._slab_ptr + slot_idx * self.slot_bytes
            for tensor, (src_ptr, offset, nbytes) in zip(tensors, copy_items, strict=True):
                if nbytes > 0:
                    _ck(rt.cudaMemcpyAsync(base + offset, src_ptr, nbytes, _D2D, p_ptr), "cudaMemcpyAsync")
                    tensor.record_stream(self._producer_stream)
            _ck(rt.cudaEventRecord(self._ready_events[slot_idx], p_ptr), "cudaEventRecord(ready)")

    def write_sg_slot(
        self,
        slot_idx: int,
        prev_done_mask: int,
        tensors: list[torch.Tensor],
        offsets: list[int],
        caller_stream: torch.cuda.Stream | None = None,
        *,
        wait_done_events: bool = True,
    ) -> int:
        if self._closed:
            raise RuntimeError("CudaIpcWriterSlab is closed")
        if not 0 <= slot_idx < self.num_slots:
            raise ValueError(f"slot_idx {slot_idx} out of range 0..{self.num_slots}")
        if len(tensors) != len(offsets):
            raise ValueError("tensors and offsets length mismatch")
        base = self._slab_ptr + slot_idx * self.slot_bytes
        spans: list[tuple[int, int, int]] = []
        unique_tensors: list[torch.Tensor] = []
        seen_storages: set[int] = set()
        prev_stor = prev_src = prev_dst = prev_len = -1
        for tensor, offset in zip(tensors, offsets, strict=True):
            if tensor.device.type != "cuda" or tensor.device.index != self.device_index:
                raise ValueError(f"Expected tensor on cuda:{self.device_index}, got {tensor.device}")
            if not tensor.is_contiguous():
                raise ValueError("write_sg_slot requires contiguous CUDA tensors")
            nbytes = tensor.numel() * tensor.element_size()
            if offset < 0 or offset + nbytes > self.slot_bytes:
                raise ValueError(f"Scatter-gather span [{offset}, {offset + nbytes}) exceeds slot_bytes")
            if nbytes == 0:
                continue
            src_ptr = int(tensor.data_ptr())
            dst_ptr = base + offset
            stor_ptr = int(tensor.untyped_storage().data_ptr())
            if stor_ptr not in seen_storages:
                seen_storages.add(stor_ptr)
                unique_tensors.append(tensor)
            if spans and prev_stor == stor_ptr and prev_src + prev_len == src_ptr and prev_dst + prev_len == dst_ptr:
                prev_len += nbytes
                spans[-1] = (prev_src, prev_dst, prev_len)
            else:
                spans.append((src_ptr, dst_ptr, nbytes))
                prev_stor, prev_src, prev_dst, prev_len = stor_ptr, src_ptr, dst_ptr, nbytes
        rt = self._rt
        self._drained = False
        with _cuda_dev(rt, self.device_index):
            c_stream = caller_stream if caller_stream is not None else torch.cuda.current_stream(self.device_index)
            c_ptr = int(c_stream.cuda_stream)
            p_ptr = int(self._producer_stream.cuda_stream)
            if c_ptr != p_ptr:
                _record_handoff_event(rt, self._handoff, c_ptr)
                _ck(rt.cudaStreamWaitEvent(p_ptr, self._handoff, 0), "cudaStreamWaitEvent(handoff)")
            if wait_done_events and prev_done_mask:
                for rid in range(8):
                    if prev_done_mask & (1 << rid):
                        if (evs := self._done_events.get(rid)) is None:
                            raise RuntimeError(f"Missing done_event handles for reader_id={rid}")
                        _ck(rt.cudaStreamWaitEvent(p_ptr, evs[slot_idx], 0), "cudaStreamWaitEvent(done)")
            copied = False
            try:
                for src_ptr, dst_ptr, nbytes in spans:
                    rc = rt.cudaMemcpyAsync(dst_ptr, src_ptr, nbytes, _D2D, p_ptr)
                    if rc == _OK:
                        copied = True
                    _ck(rc, "cudaMemcpyAsync")
            finally:
                if copied:
                    for tensor in unique_tensors:
                        tensor.record_stream(self._producer_stream)
            _ck(rt.cudaEventRecord(self._ready_events[slot_idx], p_ptr), "cudaEventRecord(ready)")
        self.last_sg_span_count = len(spans)
        return len(spans)

    def drain(self, *, poisoned: bool = False) -> None:
        if self._closed:
            return
        with _cuda_dev(self._rt, self.device_index):
            if not poisoned and not self._drained:
                _ck(self._rt.cudaStreamSynchronize(int(self._producer_stream.cuda_stream)), "cudaStreamSynchronize")
                self._drained = True
            for evs in self._done_events.values():
                _destroy_events(self._rt, evs)
            self._done_events.clear()

    def close(self, *, poisoned: bool = False, skip_exported_free: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            with _cuda_dev(self._rt, self.device_index):
                if not poisoned and not self._drained:
                    if self._rt.cudaStreamSynchronize(int(self._producer_stream.cuda_stream)) != _OK:
                        self._rt.cudaGetLastError()
                for evs in self._done_events.values():
                    _destroy_events(self._rt, evs)
                self._done_events.clear()
                if self._handoff:
                    if self._rt.cudaEventDestroy(self._handoff) != _OK:
                        self._rt.cudaGetLastError()
                    self._handoff = 0
                if skip_exported_free:
                    self.quarantined = True
                    self._ready_events.clear()
                    self._slab_ptr = 0
                else:
                    _destroy_events(self._rt, self._ready_events)
                    if self._slab_ptr:
                        if self._rt.cudaFree(self._slab_ptr) != _OK:
                            self._rt.cudaGetLastError()
                        self._slab_ptr = 0
        except Exception:
            pass


class CudaIpcReaderSlab:
    def __init__(
        self, dev: int, slots: int, slot_bytes: int, mem_handle: bytes, ready_handles: bytes, writer_uuid: bytes
    ) -> None:
        if slots <= 0 or slot_bytes <= 0 or len(mem_handle) != _HANDLE_BYTES:
            raise ValueError("Invalid CUDA IPC reader slab parameters")
        self._rt, self.device_index, self._device = _cudart(), int(dev), torch.device("cuda", int(dev))
        self.num_slots, self.slot_bytes, self._closed, self._remote_ptr = int(slots), int(slot_bytes), False, 0
        self._ready_events, self._done_events = [], []
        with _cuda_dev(self._rt, self.device_index):
            torch.cuda.init()
            self.device_uuid = get_device_uuid(self.device_index)
            for idx in range(torch.accelerator.device_count()):
                if idx != self.device_index and get_device_uuid(idx) == writer_uuid:
                    can = ctypes.c_int(0)
                    _ck(self._rt.cudaDeviceCanAccessPeer(ctypes.byref(can), self.device_index, idx), "CanAccessPeer")
                    if not can.value:
                        raise RuntimeError(f"CUDA P2P unsupported between {self.device_index} and {idx}")
                    rc = self._rt.cudaDeviceEnablePeerAccess(idx, 0)
                    self._rt.cudaGetLastError() if rc == _PEER_EXISTS else _ck(rc, "cudaDeviceEnablePeerAccess")
                    break
            self._consumer_stream = torch.cuda.Stream(device=self.device_index)
            try:
                rptr, mh = ctypes.c_void_p(0), _IpcHandle.from_buffer_copy(mem_handle)
                _ck(self._rt.cudaIpcOpenMemHandle(ctypes.byref(rptr), mh, _LAZY_PEER), "cudaIpcOpenMemHandle")
                self._remote_ptr = int(rptr.value or 0)
                self._ready_events = _make_ipc_events(self._rt, self.num_slots, ready_handles)[0]
                self._done_events, self.done_event_handles = _make_ipc_events(self._rt, self.num_slots)
            except Exception:
                self.close(poisoned=True)
                raise

    @property
    def consumer_stream(self) -> torch.cuda.Stream:
        return self._consumer_stream

    def read_slot(self, slot_idx: int, total_bytes: int, *, wait_ready_event: bool = True) -> torch.Tensor:
        if self._closed or total_bytes > self.slot_bytes:
            raise RuntimeError("CudaIpcReaderSlab closed or read size exceeds slot_bytes")
        rt = self._rt
        with _cuda_dev(rt, self.device_index):
            caller = torch.cuda.current_stream(self.device_index)
            c_ptr, caller_ptr = int(self._consumer_stream.cuda_stream), int(caller.cuda_stream)
            if wait_ready_event:
                _ck(rt.cudaStreamWaitEvent(c_ptr, self._ready_events[slot_idx], 0), "cudaStreamWaitEvent(ready)")
            with torch.cuda.stream(self._consumer_stream):
                packed = torch.empty(total_bytes, dtype=torch.uint8, device=self._device)
            if total_bytes > 0:
                src = self._remote_ptr + slot_idx * self.slot_bytes
                _ck(rt.cudaMemcpyAsync(int(packed.data_ptr()), src, total_bytes, _D2D, c_ptr), "cudaMemcpyAsync")
            _ck(rt.cudaEventRecord(self._done_events[slot_idx], c_ptr), "cudaEventRecord(done)")
            if caller_ptr != c_ptr:
                _ck(rt.cudaStreamWaitEvent(caller_ptr, self._done_events[slot_idx], 0), "cudaStreamWaitEvent(caller)")
                packed.record_stream(caller)
            return packed

    def close(self, *, poisoned: bool = False) -> bool:
        if self._closed:
            return self._remote_ptr == 0
        self._closed = True
        ok = True
        try:
            with _cuda_dev(self._rt, self.device_index):
                if not poisoned:
                    if self._rt.cudaStreamSynchronize(int(self._consumer_stream.cuda_stream)) != _OK:
                        self._rt.cudaGetLastError()
                        ok = False
                if self._remote_ptr:
                    if self._rt.cudaIpcCloseMemHandle(self._remote_ptr) != _OK:
                        self._rt.cudaGetLastError()
                        ok = False
                    self._remote_ptr = 0
                _destroy_events(self._rt, self._ready_events)
                _destroy_events(self._rt, self._done_events)
        except Exception:
            ok = False
        return ok

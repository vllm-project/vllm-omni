# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Opt-in Linux Rust pre-faulted SHM connector for stage-to-stage transport."""

from __future__ import annotations

import errno
import fcntl
import glob
import hashlib
import importlib
import math
import os
import stat
import struct
import threading
import time
import uuid
import warnings
from typing import Any

import msgspec
import torch

from ..utils.logging import get_connector_logger
from ..utils.serialization import OmniSerde
from .base import OmniConnectorBase

logger = get_connector_logger(__name__)

_CODEC_RAW_BYTES = 0
_CODEC_SINGLE_TENSOR = 1
_CODEC_TENSOR_DICT = 2
_CODEC_SERDE_BYTES = 3
_CODEC_STRUCTURED = 4
_CODEC_GPU_IPC = 5
_CODEC_KV_SG = 6
_KV_SG_FLAG_SHM = 0
_KV_SG_FLAG_IPC = 1
_KV_SG_KIND_KEY = 0
_KV_SG_KIND_VALUE = 1
_KV_SG_KIND_EXTRA = 2
_KV_SG_MAX_NDIM = 8
_IPC_READER_EMPTY = 0
_IPC_READER_READY = 1
_IPC_READER_PUBLISHING = 2
_IPC_READER_UNAVAILABLE = 3
_IPC_READER_CLOSED = 4
_TENSOR_ALIGN = 64
_ZERO_PAD = bytes(_TENSOR_ALIGN)
_TENSOR_EXT_CODE = 0x54
_EXT_CPU_TENSOR_INLINE = 0x55
_ROLE_MAP = {"writer": "writer", "sender": "writer", "reader": "reader", "receiver": "reader"}

_DTYPE_TO_ID: dict[torch.dtype, int] = {}
_ID_TO_DTYPE: dict[int, torch.dtype] = {}
for _code, _name in (
    (1, "bool"),
    (2, "uint8"),
    (3, "int8"),
    (4, "int16"),
    (5, "int32"),
    (6, "int64"),
    (7, "float16"),
    (8, "bfloat16"),
    (9, "float32"),
    (10, "float64"),
    (11, "float8_e4m3fn"),
    (12, "float8_e5m2"),
):
    _dt = getattr(torch, _name, None)
    if isinstance(_dt, torch.dtype):
        _DTYPE_TO_ID[_dt] = _code
        _ID_TO_DTYPE[_code] = _dt

_ENTRY_HDR = struct.Struct("<BBIQQ")
_CPU_TENSOR_HDR = struct.Struct("<BB")
_DIM_U64 = struct.Struct("<Q")
_U32 = struct.Struct("<I")


def _load_native_module() -> Any:
    try:
        return importlib.import_module("_vllm_omni_native")
    except ImportError as exc:
        raise ImportError(
            "RustShmConnector requires `_vllm_omni_native` "
            "(build with `cargo build --release --manifest-path rust/Cargo.toml -p rust-native`)."
        ) from exc


def _tensor_raw_view(tensor: torch.Tensor) -> tuple[memoryview, int, int, tuple[int, ...]]:
    if tensor.device.type != "cpu":
        raise ValueError(f"RustShmConnector requires CPU tensors; got device={tensor.device}")
    if not tensor.is_contiguous():
        raise ValueError("RustShmConnector requires contiguous CPU tensors; call .contiguous() first")
    dtype_id = _DTYPE_TO_ID.get(tensor.dtype)
    if dtype_id is None:
        raise ValueError(f"Unsupported tensor dtype for RustShmConnector: {tensor.dtype}")
    shape = tuple(int(d) for d in tensor.shape)
    nbytes = tensor.numel() * tensor.element_size()
    if nbytes == 0:
        return memoryview(b""), dtype_id, 0, shape
    return memoryview(tensor.detach().reshape(-1).view(torch.uint8).numpy()), dtype_id, nbytes, shape


def _encode_tensor_table(entries: list[tuple[bytes, int, tuple[int, ...], int, int]]) -> bytes:
    out = bytearray(_U32.pack(len(entries)))
    for name_bytes, dtype_id, shape, offset, nbytes in entries:
        if len(shape) > 16:
            raise ValueError(f"Tensor ndim={len(shape)} exceeds limit 16")
        out.extend(_ENTRY_HDR.pack(dtype_id, len(shape), len(name_bytes), offset, nbytes))
        out.extend(name_bytes)
        for dim in shape:
            out.extend(_DIM_U64.pack(dim))
    return bytes(out)


def _decode_tensor_table(meta: bytes, payload_len: int) -> list[tuple[str, torch.dtype, tuple[int, ...], int, int]]:
    if len(meta) < 4:
        raise ValueError("Corrupted tensor table: missing entry count")
    (count,) = _U32.unpack_from(meta, 0)
    pos = 4
    entries: list[tuple[str, torch.dtype, tuple[int, ...], int, int]] = []
    for _ in range(count):
        if pos + _ENTRY_HDR.size > len(meta):
            raise ValueError("Corrupted tensor table: truncated header")
        dtype_id, ndim, name_len, offset, nbytes = _ENTRY_HDR.unpack_from(meta, pos)
        pos += _ENTRY_HDR.size
        dtype = _ID_TO_DTYPE.get(dtype_id)
        if dtype is None or pos + name_len + ndim * 8 > len(meta):
            raise ValueError("Corrupted tensor table: invalid dtype or truncated entry")
        name = meta[pos : pos + name_len].decode("utf-8")
        pos += name_len
        shape = tuple(_DIM_U64.unpack_from(meta, pos + i * 8)[0] for i in range(ndim))
        pos += ndim * 8
        numel = math.prod(shape) if shape else 1
        if numel * torch.empty((), dtype=dtype).element_size() != nbytes or offset + nbytes > payload_len:
            raise ValueError("Corrupted tensor table: size or offset out of bounds")
        entries.append((name, dtype, shape, offset, nbytes))
    if pos != len(meta):
        raise ValueError("Corrupted tensor table: trailing bytes")
    return entries


def _materialize_tensor(
    lease: Any, dtype: torch.dtype, shape: tuple[int, ...], offset: int, nbytes: int, *, copy_on_read: bool
) -> torch.Tensor:
    if nbytes == 0:
        return torch.empty(shape, dtype=dtype)
    numel = math.prod(shape) if shape else 1
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The given buffer is not writable", category=UserWarning)
        tensor = torch.frombuffer(lease.slice_exporter(offset, nbytes), dtype=dtype, count=numel).reshape(shape)
    return tensor.clone() if copy_on_read else tensor


def _encode_structured(data: Any) -> tuple[bytes, list[Any], int] | None:
    entries: list[tuple[bytes, int, tuple[int, ...], int, int]] = []
    buffers: list[Any] = []
    offset = 0

    def _walk(obj: Any) -> Any:
        nonlocal offset
        if isinstance(obj, torch.Tensor):
            if _DTYPE_TO_ID.get(obj.dtype) is None:
                raise TypeError("unsupported tensor dtype")
            if obj.device.type != "cpu" or not obj.is_contiguous():
                obj = obj.detach().cpu().contiguous()
            mv, dtype_id, nbytes, shape = _tensor_raw_view(obj)
            pad = (-offset) % _TENSOR_ALIGN
            if pad:
                buffers.append(_ZERO_PAD[:pad])
                offset += pad
            idx = len(entries)
            entries.append((b"", dtype_id, shape, offset, nbytes))
            if nbytes:
                buffers.append(mv)
                offset += nbytes
            return msgspec.msgpack.Ext(_TENSOR_EXT_CODE, _U32.pack(idx))
        if isinstance(obj, dict):
            return {k: _walk(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_walk(v) for v in obj]
        if obj is None or isinstance(obj, (bool, int, float, str, bytes, bytearray)):
            return obj
        raise TypeError("unsupported structured leaf")

    try:
        skeleton = _walk(data)
    except TypeError:
        return None
    if not entries:
        return None
    try:
        skel_bytes = msgspec.msgpack.encode(skeleton)
    except TypeError:
        return None
    meta = _U32.pack(len(skel_bytes)) + skel_bytes + _encode_tensor_table(entries)
    return meta, buffers, offset


def _decode_structured(meta: bytes, lease: Any, payload_len: int, *, copy_on_read: bool) -> Any:
    if len(meta) < 4:
        raise ValueError("Corrupted structured payload: missing skeleton length")
    (skel_len,) = _U32.unpack_from(meta, 0)
    if 4 + skel_len > len(meta):
        raise ValueError("Corrupted structured payload: skeleton length out of bounds")
    skel_bytes = meta[4 : 4 + skel_len]
    entries = _decode_tensor_table(meta[4 + skel_len :], payload_len)
    seen: set[int] = set()

    def _ext_hook(code: int, data: memoryview) -> torch.Tensor:
        if code != _TENSOR_EXT_CODE:
            raise ValueError(f"Unsupported msgpack ext code in structured payload: {code}")
        if len(data) != 4:
            raise ValueError(f"Malformed tensor Ext length: {len(data)}")
        (idx,) = _U32.unpack(data)
        if idx >= len(entries):
            raise ValueError(f"Tensor index {idx} out of range (table len={len(entries)})")
        if idx in seen:
            raise ValueError(f"Duplicate tensor index {idx} in structured payload")
        seen.add(idx)
        _, dt, sh, off, nb = entries[idx]
        return _materialize_tensor(lease, dt, sh, off, nb, copy_on_read=copy_on_read)

    obj = msgspec.msgpack.decode(skel_bytes, ext_hook=_ext_hook)
    if len(seen) != len(entries):
        raise ValueError(f"Unreferenced tensor entries in structured payload: seen={len(seen)} expected={len(entries)}")
    return obj


def _load_cuda_ipc_module() -> Any:
    return importlib.import_module("vllm_omni.platforms.cuda.ipc")


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        with open(f"/proc/{pid}/status", encoding="utf-8") as f:
            return not any(ln.startswith("State:") and ln.split(":", 1)[1].lstrip().startswith("Z") for ln in f)
    except OSError:
        return False


def _encode_gpu_ipc(
    data: Any, device_index: int, max_payload_bytes: int, max_meta_bytes: int
) -> tuple[bytes, list[torch.Tensor], list[tuple[int, int, int]], int] | None:
    entries, tensors, copy_items, offset = [], [], [], 0

    def _walk(obj: Any) -> Any:
        nonlocal offset
        if isinstance(obj, torch.Tensor):
            if obj.dtype not in _DTYPE_TO_ID:
                raise TypeError
            obj = obj if obj.is_contiguous() else obj.detach().contiguous()
            if obj.device.type == "cpu":
                mv, dt_id, nb, sh = _tensor_raw_view(obj)
                if len(sh) > 16 or nb > max_meta_bytes:
                    raise ValueError
                hdr = _CPU_TENSOR_HDR.pack(dt_id, len(sh)) + b"".join(_DIM_U64.pack(d) for d in sh)
                return msgspec.msgpack.Ext(_EXT_CPU_TENSOR_INLINE, hdr + bytes(mv))
            if obj.device.type != "cuda" or obj.device.index != device_index:
                raise TypeError
            nb = obj.numel() * obj.element_size()
            offset += (-offset) % _TENSOR_ALIGN
            if offset + nb > max_payload_bytes:
                raise ValueError
            entries.append((b"", _DTYPE_TO_ID[obj.dtype], tuple(int(d) for d in obj.shape), offset, nb))
            if nb:
                tensors.append(obj)
                copy_items.append((int(obj.data_ptr()), offset, nb))
                offset += nb
            return msgspec.msgpack.Ext(_TENSOR_EXT_CODE, _U32.pack(len(entries) - 1))
        if isinstance(obj, dict):
            return {k: _walk(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_walk(v) for v in obj]
        if obj is None or isinstance(obj, (bool, int, float, str, bytes, bytearray)):
            return obj
        raise TypeError

    try:
        skel = _walk(data)
        skel_bytes = msgspec.msgpack.encode(skel) if entries else None
    except (TypeError, ValueError):
        return None
    if skel_bytes is None:
        return None
    meta = _U32.pack(len(skel_bytes)) + skel_bytes + _encode_tensor_table(entries)
    return (meta, tensors, copy_items, offset) if 256 + len(meta) <= max_meta_bytes else None


def _decode_gpu_ipc(meta: bytes, packed_gpu: torch.Tensor, payload_len: int) -> Any:
    if len(meta) < 4 or 4 + (skel_len := _U32.unpack_from(meta, 0)[0]) > len(meta):
        raise ValueError("Corrupted GPU IPC payload skeleton")
    entries, seen = _decode_tensor_table(meta[4 + skel_len :], payload_len), set()

    def _hook(code: int, data: memoryview) -> torch.Tensor:
        if code == _EXT_CPU_TENSOR_INLINE:
            if len(data) < _CPU_TENSOR_HDR.size:
                raise ValueError("Truncated inline CPU tensor")
            dt_id, nd = _CPU_TENSOR_HDR.unpack_from(data, 0)
            dt, hdr = _ID_TO_DTYPE.get(dt_id), _CPU_TENSOR_HDR.size + nd * 8
            if dt is None or nd > 16 or len(data) < hdr:
                raise ValueError("Invalid inline CPU tensor header")
            sh = tuple(_DIM_U64.unpack_from(data, _CPU_TENSOR_HDR.size + i * 8)[0] for i in range(nd))
            numel = math.prod(sh) if sh else 1
            nb = numel * torch.empty((), dtype=dt).element_size()
            if len(data) - hdr != nb:
                raise ValueError("Inline CPU tensor length mismatch")
            if nb == 0:
                return torch.empty(sh, dtype=dt)
            return torch.frombuffer(bytearray(data[hdr:]), dtype=dt, count=numel).reshape(sh)
        if code != _TENSOR_EXT_CODE or len(data) != 4:
            raise ValueError("Malformed GPU IPC tensor ext")
        (idx,) = _U32.unpack(data)
        if idx >= len(entries) or idx in seen:
            raise ValueError(f"Invalid or duplicate GPU IPC tensor index {idx}")
        seen.add(idx)
        _, dt, sh, off, nb = entries[idx]
        if nb == 0:
            return torch.empty(sh, dtype=dt, device=packed_gpu.device)
        return packed_gpu[off : off + nb].view(dt).reshape(sh)

    obj = msgspec.msgpack.decode(meta[4 : 4 + skel_len], ext_hook=_hook)
    if len(seen) != len(entries):
        raise ValueError("Unreferenced GPU IPC tensor entries")
    return obj


def _has_gpu_tensor(obj: Any) -> bool:
    if isinstance(obj, torch.Tensor):
        return obj.device.type != "cpu"
    seq = obj.values() if isinstance(obj, dict) else (obj if isinstance(obj, (list, tuple)) else ())
    return any(_has_gpu_tensor(v) for v in seq)


def _is_kv_transfer_data(data: Any) -> bool:
    return (
        not isinstance(data, (dict, list, tuple, torch.Tensor, bytes, bytearray, memoryview))
        and isinstance(getattr(data, "layer_blocks", None), dict)
        and hasattr(data, "request_id")
        and hasattr(data, "block_ids")
        and hasattr(data, "metadata")
    )


def _kv_data_to_dict(kv_data: Any) -> dict[str, Any]:
    lb = kv_data.layer_blocks
    return {
        "request_id": kv_data.request_id,
        "block_ids": list(kv_data.block_ids),
        "metadata": dict(kv_data.metadata) if isinstance(kv_data.metadata, dict) else kv_data.metadata,
        "layer_blocks": {k: (list(v) if isinstance(v, list) else v) for k, v in lb.items()},
    }


def _extract_kv_sg(
    kv_data: Any,
) -> tuple[int, list[tuple[int, int, int, tuple[int, ...]]], list[torch.Tensor], bytes] | None:
    lb = kv_data.layer_blocks
    key_cache = lb.get("key_cache", [])
    value_cache = lb.get("value_cache", [])
    if not isinstance(key_cache, list) or not isinstance(value_cache, list):
        return None
    num_layers = max(len(key_cache), len(value_cache))
    entries_meta: list[tuple[int, int, int, tuple[int, ...]]] = []
    tensors: list[torch.Tensor] = []

    def _add(layer_idx: int, kind: int, tensor: torch.Tensor) -> bool:
        dtype_id = _DTYPE_TO_ID.get(tensor.dtype)
        if dtype_id is None or tensor.ndim > _KV_SG_MAX_NDIM:
            return False
        entries_meta.append((layer_idx, kind, dtype_id, tuple(int(d) for d in tensor.shape)))
        tensors.append(tensor)
        return True

    for kind, cache in ((_KV_SG_KIND_KEY, key_cache), (_KV_SG_KIND_VALUE, value_cache)):
        for layer_idx, tensor in enumerate(cache):
            if tensor is None:
                continue
            if not isinstance(tensor, torch.Tensor) or not _add(layer_idx, kind, tensor):
                return None

    extra_entries: list[tuple[str, int | None]] = []
    extra_list_lens: dict[str, int] = {}
    extra_plain: dict[str, Any] = {}
    for ek, ev in lb.items():
        if ek in ("key_cache", "value_cache"):
            continue
        if isinstance(ev, torch.Tensor):
            if not _add(len(extra_entries), _KV_SG_KIND_EXTRA, ev):
                return None
            extra_entries.append((ek, None))
        elif isinstance(ev, list) and any(isinstance(v, torch.Tensor) for v in ev):
            extra_list_lens[ek] = len(ev)
            for idx, item in enumerate(ev):
                if item is None:
                    continue
                if not isinstance(item, torch.Tensor) or not _add(len(extra_entries), _KV_SG_KIND_EXTRA, item):
                    return None
                extra_entries.append((ek, idx))
        else:
            extra_plain[ek] = ev

    side_obj: dict[str, Any] = {
        "rid": kv_data.request_id,
        "bids": list(kv_data.block_ids),
        "meta": dict(kv_data.metadata) if isinstance(kv_data.metadata, dict) else kv_data.metadata,
    }
    if len(key_cache) != num_layers:
        side_obj["kl"] = len(key_cache)
    if len(value_cache) != num_layers:
        side_obj["vl"] = len(value_cache)
    if extra_entries:
        side_obj["ex"] = extra_entries
    if extra_list_lens:
        side_obj["el"] = extra_list_lens
    if extra_plain:
        side_obj["ep"] = extra_plain
    try:
        side_meta = msgspec.msgpack.encode(side_obj)
    except TypeError:
        return None
    return num_layers, entries_meta, tensors, side_meta


def _reconstruct_kv_sg(num_layers: int, entries: list[Any], side_bytes: bytes, make_tensor: Any) -> dict[str, Any]:
    side = msgspec.msgpack.decode(side_bytes)
    if not isinstance(side, dict) or not all(k in side for k in ("rid", "bids", "meta")):
        raise ValueError("Corrupted KV scatter-gather side metadata")
    k_len = int(side.get("kl", num_layers))
    v_len = int(side.get("vl", num_layers))
    if k_len < 0 or v_len < 0:
        raise ValueError(f"Negative KV scatter-gather layer length: kl={k_len}, vl={v_len}")
    key_cache: list[torch.Tensor | None] = [None] * k_len
    value_cache: list[torch.Tensor | None] = [None] * v_len
    layer_blocks: dict[str, Any] = {"key_cache": key_cache, "value_cache": value_cache}
    raw_el = side.get("el", {})
    raw_ep = side.get("ep", {})
    extra_entries = side.get("ex", [])
    if not isinstance(raw_el, dict) or not isinstance(raw_ep, dict) or not isinstance(extra_entries, list):
        raise ValueError("Corrupted KV scatter-gather extra metadata")
    for ek, elen in raw_el.items():
        if not isinstance(ek, str) or int(elen) < 0:
            raise ValueError(f"Invalid KV scatter-gather extra list spec: {ek!r}={elen!r}")
        layer_blocks[ek] = [None] * int(elen)
    for ek, ev in raw_ep.items():
        if not isinstance(ek, str):
            raise ValueError(f"Invalid KV scatter-gather extra key: {ek!r}")
        layer_blocks[ek] = ev
    for layer_idx, kind, dtype_id, dims, offset, nbytes in entries:
        dtype = _ID_TO_DTYPE.get(dtype_id)
        if dtype is None:
            raise ValueError(f"Unsupported KV scatter-gather dtype_id={dtype_id}")
        tensor = make_tensor(dtype, tuple(dims), offset, nbytes)
        if kind == _KV_SG_KIND_KEY:
            if layer_idx >= k_len:
                raise ValueError(f"KV scatter-gather key layer_idx={layer_idx} >= {k_len}")
            key_cache[layer_idx] = tensor
        elif kind == _KV_SG_KIND_VALUE:
            if layer_idx >= v_len:
                raise ValueError(f"KV scatter-gather value layer_idx={layer_idx} >= {v_len}")
            value_cache[layer_idx] = tensor
        elif kind == _KV_SG_KIND_EXTRA:
            if layer_idx >= len(extra_entries):
                raise ValueError(f"KV scatter-gather extra index={layer_idx} out of range")
            spec = extra_entries[layer_idx]
            if not isinstance(spec, (list, tuple)) or len(spec) != 2 or not isinstance(spec[0], str):
                raise ValueError(f"Malformed KV scatter-gather extra entry spec: {spec!r}")
            ek, list_idx = spec
            if list_idx is None:
                layer_blocks[ek] = tensor
            else:
                target_list = layer_blocks.get(ek)
                if (
                    not isinstance(target_list, list)
                    or not isinstance(list_idx, int)
                    or not 0 <= list_idx < len(target_list)
                ):
                    raise ValueError(f"KV scatter-gather extra list index out of range: {ek}[{list_idx}]")
                target_list[list_idx] = tensor
        else:
            raise ValueError(f"Unknown KV scatter-gather entry kind={kind}")
    return {
        "request_id": side["rid"],
        "block_ids": side["bids"],
        "metadata": side["meta"],
        "layer_blocks": layer_blocks,
    }


def _stage_cpu_for_l2(data: Any) -> Any:
    def _cpu(t: torch.Tensor) -> torch.Tensor:
        return t.detach().cpu().contiguous() if t.device.type != "cpu" or not t.is_contiguous() else t

    if isinstance(data, torch.Tensor):
        return _cpu(data)
    if (
        isinstance(data, dict)
        and data
        and all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in data.items())
    ):
        return {k: _cpu(v) for k, v in data.items()}
    return data


def _ensure_private_dir(path: str) -> None:
    os.makedirs(path, mode=0o700, exist_ok=True)
    info = os.lstat(path)
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or (info.st_mode & 0o077):
        raise PermissionError(f"Unsafe RustShmConnector visibility directory: {path}")


def _acquire_exclusive_marker(directory: str, path: str) -> int:
    for _ in range(16):
        _ensure_private_dir(directory)
        try:
            fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        except FileNotFoundError:
            continue
        try:
            info = os.fstat(fd)
            if info.st_uid != os.getuid() or not stat.S_ISREG(info.st_mode):
                raise PermissionError(f"Unsafe RustShmConnector marker file: {path}")
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            info = os.fstat(fd)
            try:
                path_info = os.lstat(path)
            except FileNotFoundError:
                os.close(fd)
                continue
            if info.st_nlink > 0 and info.st_ino == path_info.st_ino and info.st_dev == path_info.st_dev:
                return fd
            os.close(fd)
        except Exception:
            os.close(fd)
            raise
    raise RuntimeError(f"Failed to acquire live marker for {path}")


def _is_marker_live(path: str) -> bool:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError:
        return False
    try:
        info = os.fstat(fd)
        if info.st_uid != os.getuid() or not stat.S_ISREG(info.st_mode):
            return False
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    except OSError:
        return False
    finally:
        os.close(fd)


class RustShmConnector(OmniConnectorBase):
    """Opt-in Linux Rust single-writer/multi-reader pre-faulted SHM connector.

    Zero-copy reads pass a private `_ShmSliceExporter` to `torch.frombuffer()`
    so PyTorch storage retains the slot pin until every view drops. Callers
    mutating returned tensors (especially under 1-to-N fan-out) must set
    `copy_on_read=True` or `.clone()` explicitly.
    """

    shm_directory = "/dev/shm"
    supports_raw_data: bool = True
    supports_structured_kv: bool = True

    def __init__(self, config: dict[str, Any]):
        self._closed = False
        self._pool: Any = None
        self._attached_pool_id: bytes | None = None
        self._epoch_lost = False
        self._vis_dir: str | None = None
        self._marker_fd: int | None = None
        self._marker_path: str | None = None
        self._ipc_writer = self._ipc_reader = self._ipc_writer_pid = self._attach_thread = None
        self._ipc_reader_registered = False
        self._ipc_quarantined = False
        self._ipc_reader_pids, self._attach_lock, self._attach_stop = {}, threading.RLock(), threading.Event()
        self.config = dict(config)
        raw_role = str(self.config.get("role", "writer")).lower()
        if raw_role not in _ROLE_MAP:
            raise ValueError(f"role must be writer/sender or reader/receiver, got {raw_role!r}")
        self.role = _ROLE_MAP[raw_role]
        self.reader_id = int(self.config.get("reader_id", 0))
        if not 0 <= self.reader_id < 8:
            raise ValueError(f"reader_id must be in 0..7, got {self.reader_id}")
        raw_stage = self.config.get("stage_id", -1)
        try:
            self.stage_id = int(raw_stage) if raw_stage is not None else -1
        except (TypeError, ValueError):
            self.stage_id = -1
        req_vis = self.config.get("require_peer_visible")
        self.require_peer_visible: bool | None = None if req_vis is None else bool(req_vis)
        self._native = _load_native_module()
        raw_shm = str(self.config.get("shm_name") or f"/omni_rshm_{uuid.uuid4().hex[:16]}")
        self.shm_name = raw_shm if raw_shm.startswith("/") else f"/{raw_shm}"
        self._shm_tag = hashlib.sha256(self.shm_name.encode("utf-8")).hexdigest()[:24]
        self._has_scope = self.config.get("wakeup_scope") is not None
        self._vis_dir = self._visibility_directory()
        self._writer_marker_path = f"{self._vis_dir}/w_{self._shm_tag}.lock"
        self.num_slots = int(self.config.get("num_slots", 16))
        self.slot_payload_bytes = int(self.config.get("slot_payload_bytes", 256 * 1024))
        self.slot_meta_bytes = int(self.config.get("slot_meta_bytes", 16 * 1024))
        self.prefault = bool(self.config.get("prefault", True))
        self.copy_on_read = bool(self.config.get("copy_on_read", False))
        raw_extra = self.config.get("extra") if isinstance(self.config.get("extra"), dict) else {}
        self.kv_sg = bool(self.config.get("kv_sg", raw_extra.get("kv_sg", True)))
        self.gpu_ipc = bool(self.config.get("gpu_ipc", False))
        self.gpu_ipc_strict = bool(self.config.get("gpu_ipc_strict", False))
        self.gpu_slot_bytes = int(self.config.get("gpu_slot_bytes", self.slot_payload_bytes))
        self.gpu_ipc_handshake_timeout_s = float(self.config.get("gpu_ipc_handshake_timeout_s", 0.5))
        self.ipc_teardown_timeout_s = float(self.config.get("ipc_teardown_timeout_s", 1.0))
        raw_dev = self.config.get("gpu_device")
        self.gpu_device_index: int | None = None if raw_dev is None else int(raw_dev)
        if self.gpu_ipc and self.gpu_device_index is None and (ci := _load_cuda_ipc_module()).is_cuda_ipc_available():
            self.gpu_device_index = ci.current_device_index()
        self._serde = OmniSerde()
        self._metrics: dict[str, int] = {
            k: 0
            for k in (
                "puts",
                "gets",
                "bytes_transferred",
                "gpu_ipc_puts",
                "gpu_ipc_gets",
                "kv_sg_puts",
                "kv_sg_gets",
                "l2_fallback_puts",
                "descriptor_hits",
                "key_scan_hits",
            )
        }
        if self.role == "writer":
            pre_slab = self._create_ipc_writer_slab() if self.gpu_ipc else None
            try:
                pargs = (self.shm_name, self.num_slots, self.slot_payload_bytes, self.slot_meta_bytes, self.prefault)
                self._pool = self._native.RustShmPool.create(*pargs, pre_slab is not None)
                self._attached_pool_id = bytes(self._pool.pool_id)
                if pre_slab is not None:
                    self._pool.publish_ipc_writer(
                        os.getpid(),
                        pre_slab.device_index,
                        pre_slab.device_uuid,
                        pre_slab.slab_bytes,
                        pre_slab.slot_bytes,
                        pre_slab.mem_handle,
                        pre_slab.ready_event_handles,
                    )
                    self._ipc_writer = pre_slab
                self._publish_marker()
            except Exception:
                (slab := self._ipc_writer or pre_slab) is not None and slab.close(poisoned=True)
                self._pool is not None and self._pool.close()
                self._ipc_writer, self._pool, self._closed = None, None, True
                raise
        else:
            self._publish_marker()
            try:
                self._try_attach()
            except Exception:
                self._ipc_reader is not None and self._ipc_reader.close(poisoned=True)
                self._drop_marker()
                self._ipc_reader, self._closed = None, True
                raise
            if self._pool is None and self.gpu_ipc and _load_cuda_ipc_module().is_cuda_ipc_available():
                self._attach_thread = threading.Thread(target=self._attach_loop, daemon=True)
                self._attach_thread.start()

    @property
    def supports_kv_sg(self) -> bool:
        return self.kv_sg and self._native is not None and hasattr(self._native, "encode_kv_sg_manifest")

    @property
    def supports_gpu_ipc(self) -> bool:
        if not self.gpu_ipc:
            return False
        if self.role == "writer":
            return self._ipc_writer is not None
        return self._ipc_reader is not None if self._pool else _load_cuda_ipc_module().is_cuda_ipc_available()

    def prealloc_non_torch_gpu_bytes(self) -> int:
        return int(self._ipc_writer.slab_bytes) if self._ipc_writer is not None else 0

    def _create_ipc_writer_slab(self) -> Any:
        cuda_ipc = _load_cuda_ipc_module()
        if not cuda_ipc.is_cuda_ipc_available():
            if self.gpu_ipc_strict:
                raise RuntimeError("RustShmConnector gpu_ipc_strict=True requires CUDA IPC")
            return None
        dev = self.gpu_device_index if self.gpu_device_index is not None else cuda_ipc.current_device_index()
        return cuda_ipc.CudaIpcWriterSlab(dev, self.num_slots, self.gpu_slot_bytes)

    def _attach_loop(self) -> None:
        while not self._attach_stop.is_set() and not self._closed and not self._epoch_lost:
            try:
                if self._try_attach():
                    return
            except Exception as exc:
                logger.warning("RustShmConnector deferred reader attach failed (%s)", exc)
                return
            self._attach_stop.wait(0.02)

    def _init_ipc_reader(self, pool: Any) -> None:
        cuda_ipc = _load_cuda_ipc_module() if self.gpu_ipc else None
        if cuda_ipc is None or not cuda_ipc.is_cuda_ipc_available():
            return pool.publish_ipc_reader_unavailable(self.reader_id, os.getpid())
        info, dl = pool.ipc_writer_info(), time.monotonic() + max(0.0, self.gpu_ipc_handshake_timeout_s)
        while (
            info is None
            and not self._attach_stop.is_set()
            and not pool.is_closed()
            and not pool.is_ipc_stopping()
            and not pool.is_ipc_poisoned()
        ):
            gen, info, rem = int(pool.wakeup_generation()), pool.ipc_writer_info(), dl - time.monotonic()
            if info is not None or rem <= 0:
                break
            pool.wait_for_change(gen, min(0.01, rem))
        if self._attach_stop.is_set() or pool.is_closed() or pool.is_ipc_stopping() or pool.is_ipc_poisoned():
            return
        if info is None or int(info["writer_pid"]) == os.getpid():
            return pool.publish_ipc_reader_unavailable(self.reader_id, os.getpid())
        self._ipc_writer_pid = int(info["writer_pid"])
        dev = self.gpu_device_index if self.gpu_device_index is not None else cuda_ipc.current_device_index()
        try:
            pool.begin_ipc_reader_attach(self.reader_id, os.getpid())
        except Exception:
            return
        slab = None
        try:
            args = (dev, int(pool.num_slots()), int(info["slab_slot_bytes"]), bytes(info["mem_handle"]))
            slab = cuda_ipc.CudaIpcReaderSlab(*args, bytes(info["ready_event_handles"]), bytes(info["writer_uuid"]))
            pool.publish_ipc_reader(self.reader_id, os.getpid(), dev, slab.device_uuid, slab.done_event_handles)
            self._ipc_reader = slab
            self._ipc_reader_registered = True
        except Exception as exc:
            closed_ok = True
            if slab is not None:
                closed_ok = bool(slab.close(poisoned=True))
            if not closed_ok:
                pool.poison_ipc()
            elif pool.is_ipc_stopping() or pool.is_closed():
                pool.mark_ipc_reader_closed(self.reader_id)
            else:
                logger.warning("RustShmConnector GPU IPC reader init failed (%s); falling back to L2 SHM", exc)
                pool.publish_ipc_reader_unavailable(self.reader_id, os.getpid())

    def _check_ipc_readers_alive(self, expected_readers: int) -> None:
        for rid in range(expected_readers):
            if (pid := self._ipc_reader_pids.get(rid)) is not None and not _is_pid_alive(pid):
                self._pool.poison_ipc()
                raise RuntimeError(f"RustShmConnector IPC reader_id={rid} (pid={pid}) died; epoch poisoned")

    def _ensure_ipc_readers_ready(self, expected_readers: int) -> bool:
        if self._ipc_writer is None or self._pool is None:
            return False
        deadline = time.monotonic() + max(0.0, self.gpu_ipc_handshake_timeout_s)
        while True:
            if self._pool.is_ipc_poisoned():
                raise RuntimeError("RustShmConnector GPU IPC epoch is poisoned")
            gen, all_ready = int(self._pool.wakeup_generation()), True
            for rid in range(expected_readers):
                info = self._pool.ipc_reader_info(rid)
                st = int(info["state"])
                if st in (_IPC_READER_UNAVAILABLE, _IPC_READER_CLOSED):
                    return False
                if st != _IPC_READER_READY:
                    all_ready = False
                    break
                if (rpid := int(info["reader_pid"])) == os.getpid():
                    return False
                if not _is_pid_alive(rpid):
                    self._pool.poison_ipc()
                    raise RuntimeError(f"RustShmConnector IPC reader_id={rid} (pid={rpid}) died; epoch poisoned")
                self._ipc_reader_pids[rid] = rpid
                if not self._ipc_writer.has_reader_done_events(rid):
                    try:
                        self._ipc_writer.register_reader_done_events(rid, bytes(info["done_event_handles"]))
                    except Exception as exc:
                        if self.gpu_ipc_strict:
                            self._pool.poison_ipc()
                            raise
                        logger.warning("RustShmConnector done_event open failed (%s); falling back to L2 SHM", exc)
                        return False
            if all_ready:
                return True
            if (rem := deadline - time.monotonic()) <= 0:
                return False
            self._pool.wait_for_change(gen, min(0.02, rem))

    def _visibility_directory(self) -> str:
        scope = self.config.get("wakeup_scope")
        key = str(scope) if scope is not None else f"ppid_{os.getppid()}"
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
        return f"{self.shm_directory}/omni_rshm_vis_{os.getuid()}_{digest}"

    def _publish_marker(self) -> None:
        assert self._vis_dir is not None
        if self.role == "writer":
            path = self._writer_marker_path
        else:
            stage_part = str(self.stage_id) if self.stage_id >= 0 else "any"
            path = f"{self._vis_dir}/r_{self._shm_tag}_{stage_part}_{self.reader_id}_{uuid.uuid4().hex[:12]}.lock"
        try:
            fd = _acquire_exclusive_marker(self._vis_dir, path)
        except BlockingIOError as exc:
            raise RuntimeError(f"Duplicate live RustShmConnector marker for {self.shm_name}") from exc
        self._marker_fd = fd
        self._marker_path = path

    def _drop_marker(self) -> None:
        fd, path = self._marker_fd, self._marker_path
        self._marker_fd = None
        self._marker_path = None
        if path is not None:
            try:
                os.unlink(path)
            except OSError:
                pass
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        if self._vis_dir is not None:
            try:
                os.rmdir(self._vis_dir)
            except OSError:
                pass

    def _peer_visible(self, to_stage: str) -> bool:
        if self.require_peer_visible is False:
            return True
        try:
            stage = int(to_stage)
        except (TypeError, ValueError):
            stage = None
        if self.require_peer_visible is None and (self.stage_id < 0 or stage is None):
            return True
        pattern = (
            f"{self._vis_dir}/r_{self._shm_tag}_{stage}_*.lock"
            if stage is not None
            else f"{self._vis_dir}/r_{self._shm_tag}_*.lock"
        )
        return any(_is_marker_live(path) for path in glob.iglob(pattern))

    def _try_attach(self) -> bool:
        with self._attach_lock:
            return self._try_attach_locked()

    def _try_attach_locked(self) -> bool:
        if self._pool is not None:
            return True
        if self._closed or self._epoch_lost or self._attached_pool_id is not None or self._attach_stop.is_set():
            return False
        if self._has_scope:
            if not _is_marker_live(self._writer_marker_path):
                return False
        elif not os.path.exists(f"{self.shm_directory}{self.shm_name}"):
            return False
        try:
            pool = self._native.RustShmPool.attach(self.shm_name, self.prefault)
        except RuntimeError as exc:
            if not os.path.exists(f"{self.shm_directory}{self.shm_name}") or f"errno={errno.ENOENT}" in str(exc):
                return False
            raise
        if pool.has_ipc():
            try:
                self._init_ipc_reader(pool)
            except Exception:
                pool.close()
                raise
        self._attached_pool_id = bytes(pool.pool_id)
        self._pool = pool
        self._attach_stop.set()
        return True

    def _is_pool_closed(self) -> bool:
        if self._closed or self._epoch_lost:
            return True
        if self._pool is None:
            return False
        if self._pool.is_closed():
            self._epoch_lost = True
            return True
        if (
            self._pool.has_ipc()
            and self._pool.is_ipc_poisoned()
            and (self._ipc_reader is not None or self._ipc_writer is not None)
        ):
            self._epoch_lost = True
            return True
        if self._has_scope and not _is_marker_live(self._writer_marker_path):
            self._epoch_lost = True
            return True
        if self._ipc_writer_pid is not None and not _is_pid_alive(self._ipc_writer_pid):
            self._pool.poison_ipc()
            self._epoch_lost = True
            return True
        return False

    @property
    def pool_id(self) -> bytes:
        return bytes(self._pool.pool_id) if self._pool is not None else b""

    def _encode_payload(self, data: Any) -> tuple[int, bytes, list[Any], int]:
        if isinstance(data, torch.Tensor) and _DTYPE_TO_ID.get(data.dtype) is not None:
            mv, dtype_id, nbytes, shape = _tensor_raw_view(data)
            meta = _encode_tensor_table([(b"", dtype_id, shape, 0, nbytes)])
            return _CODEC_SINGLE_TENSOR, meta, ([mv] if nbytes else []), nbytes
        if (
            isinstance(data, dict)
            and data
            and all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in data.items())
            and all(_DTYPE_TO_ID.get(v.dtype) is not None for v in data.values())
        ):
            entries: list[tuple[bytes, int, tuple[int, ...], int, int]] = []
            buffers: list[Any] = []
            offset = 0
            for name, tensor in data.items():
                mv, dtype_id, nbytes, shape = _tensor_raw_view(tensor)
                pad = (-offset) % _TENSOR_ALIGN
                if pad:
                    buffers.append(_ZERO_PAD[:pad])
                    offset += pad
                entries.append((name.encode("utf-8"), dtype_id, shape, offset, nbytes))
                if nbytes:
                    buffers.append(mv)
                    offset += nbytes
            return _CODEC_TENSOR_DICT, _encode_tensor_table(entries), buffers, offset
        if isinstance(data, (bytes, bytearray, memoryview)):
            mv = memoryview(data)
            if not mv.c_contiguous:
                mv = memoryview(mv.tobytes())
            elif mv.format != "B":
                mv = mv.cast("B", shape=(mv.nbytes,))
            return _CODEC_RAW_BYTES, b"", ([mv] if mv.nbytes else []), mv.nbytes
        if isinstance(data, (dict, list, tuple)):
            structured = _encode_structured(data)
            if structured is not None:
                meta, buffers, payload_size = structured
                return _CODEC_STRUCTURED, meta, buffers, payload_size
        raw = self._serde.serialize(data)
        return _CODEC_SERDE_BYTES, b"", [raw], len(raw)

    def _decode_lease(self, lease: Any, *, copy_on_read: bool) -> tuple[Any, int]:
        codec, payload_len = int(lease.codec), int(lease.payload_len)
        if codec == _CODEC_SINGLE_TENSOR:
            entries = _decode_tensor_table(lease.metadata_bytes(), payload_len)
            if len(entries) != 1:
                raise ValueError(f"Expected 1 tensor entry, got {len(entries)}")
            _, dt, sh, off, nb = entries[0]
            return _materialize_tensor(lease, dt, sh, off, nb, copy_on_read=copy_on_read), payload_len
        if codec == _CODEC_TENSOR_DICT:
            entries = _decode_tensor_table(lease.metadata_bytes(), payload_len)
            return {
                n: _materialize_tensor(lease, dt, sh, off, nb, copy_on_read=copy_on_read)
                for n, dt, sh, off, nb in entries
            }, payload_len
        if codec == _CODEC_STRUCTURED:
            return _decode_structured(
                lease.metadata_bytes(), lease, payload_len, copy_on_read=copy_on_read
            ), payload_len
        if codec == _CODEC_GPU_IPC:
            if not lease.is_ipc or self._ipc_reader is None:
                self._pool.poison_ipc()
                raise RuntimeError("Received GPU IPC slot without active CUDA IPC reader slab")
            try:
                packed_gpu = self._ipc_reader.read_slot(int(lease.slot), payload_len)
                obj = _decode_gpu_ipc(lease.metadata_bytes(), packed_gpu, payload_len)
                lease.complete_ipc()
            except Exception:
                self._pool.poison_ipc()
                raise
            self._metrics["gpu_ipc_gets"] += 1
            return obj, payload_len
        if codec == _CODEC_KV_SG:
            if lease.is_ipc:
                if self._ipc_reader is None:
                    self._pool.poison_ipc()
                    raise RuntimeError("Received GPU IPC KV scatter-gather slot without active CUDA IPC reader slab")
                try:
                    packed_gpu = self._ipc_reader.read_slot(int(lease.slot), payload_len)
                    num_layers, sg_flags, _, entries, side_bytes = self._native.decode_kv_sg_manifest(
                        lease.metadata_bytes(), payload_len
                    )
                    if sg_flags != _KV_SG_FLAG_IPC:
                        raise ValueError(f"Expected IPC KV scatter-gather flag, got {sg_flags}")

                    def _gpu_view(dt: torch.dtype, sh: tuple[int, ...], off: int, nb: int) -> torch.Tensor:
                        if nb == 0:
                            return torch.empty(sh, dtype=dt, device=packed_gpu.device)
                        return packed_gpu[off : off + nb].view(dt).reshape(sh)

                    obj = _reconstruct_kv_sg(num_layers, entries, side_bytes, _gpu_view)
                    lease.complete_ipc()
                except Exception:
                    self._pool.poison_ipc()
                    raise
                self._metrics["gpu_ipc_gets"] += 1
                self._metrics["kv_sg_gets"] += 1
                return obj, payload_len
            num_layers, sg_flags, _, entries, side_bytes = self._native.decode_kv_sg_manifest(
                lease.metadata_bytes(), payload_len
            )
            if sg_flags != _KV_SG_FLAG_SHM:
                raise ValueError(f"Expected SHM KV scatter-gather flag, got {sg_flags}")
            obj = _reconstruct_kv_sg(
                num_layers,
                entries,
                side_bytes,
                lambda dt, sh, off, nb: _materialize_tensor(lease, dt, sh, off, nb, copy_on_read=copy_on_read),
            )
            self._metrics["kv_sg_gets"] += 1
            return obj, payload_len
        if codec == _CODEC_RAW_BYTES:
            return lease.copy_payload_bytes(), payload_len
        if codec == _CODEC_SERDE_BYTES:
            return self._serde.deserialize(lease.copy_payload_bytes()), payload_len
        raise ValueError(f"Unknown RustShmConnector payload codec={codec}")

    def _ipc_writer_put(
        self, put_key: str, data: Any, expected_readers: int
    ) -> tuple[bool, int, dict[str, Any] | None] | None:
        if self._pool.is_ipc_poisoned():
            raise RuntimeError("RustShmConnector GPU IPC epoch is poisoned")
        if not _has_gpu_tensor(data):
            return None
        w = self._ipc_writer
        if self._ensure_ipc_readers_ready(expected_readers) and (
            enc := _encode_gpu_ipc(data, w.device_index, w.slot_bytes, self.slot_meta_bytes)
        ):
            meta, tensors, copy_items, pay_sz = enc
            try:
                slot_idx, prev_mask = self._pool.reserve_ipc_slot()
            except MemoryError:
                self._check_ipc_readers_alive(expected_readers)
                raise
            try:
                w.write_slot(slot_idx, prev_mask, tensors, copy_items)
                mask = (1 << expected_readers) - 1
                desc = self._pool.commit_ipc_slot(slot_idx, put_key.encode(), meta, _CODEC_GPU_IPC, 0, mask, pay_sz)
            except Exception:
                try:
                    self._pool.abort_ipc_slot(slot_idx)
                finally:
                    self._pool.poison_ipc()
                raise
            self._metrics["puts"] += 1
            self._metrics["gpu_ipc_puts"] += 1
            self._metrics["bytes_transferred"] += pay_sz
            return (
                True,
                pay_sz,
                {
                    "descriptor": desc,
                    "pool_name": self.shm_name,
                    "reader_mask": mask,
                    "size": pay_sz,
                    "shm_name": self.shm_name,
                },
            )
        if self.gpu_ipc_strict:
            raise RuntimeError("RustShmConnector gpu_ipc_strict=True refused L2 SHM fallback")
        self._metrics["l2_fallback_puts"] += 1
        return None

    def _put_kv_sg(
        self, put_key: str, data: Any, expected_readers: int
    ) -> tuple[bool, int, dict[str, Any] | None] | None:
        prepared = _extract_kv_sg(data)
        if prepared is None:
            return None
        num_layers, entries_meta, tensors, side_meta = prepared
        mask = (1 << expected_readers) - 1
        key_bytes = put_key.encode("utf-8")
        if self._ipc_writer is not None:
            if self._pool.is_ipc_poisoned():
                raise RuntimeError("RustShmConnector GPU IPC epoch is poisoned")
            if any(t.device.type != "cpu" for t in tensors):
                w = self._ipc_writer
                all_on_dev = all(t.device.type == "cuda" and t.device.index == w.device_index for t in tensors)
                if all_on_dev and self._ensure_ipc_readers_ready(expected_readers):
                    meta_bytes, pay_sz, offsets = self._native.encode_kv_sg_manifest(
                        num_layers, entries_meta, side_meta, _KV_SG_FLAG_IPC
                    )
                    if pay_sz <= w.slot_bytes and 256 + len(meta_bytes) <= self.slot_meta_bytes:
                        gpu_tensors = [t if t.is_contiguous() else t.detach().contiguous() for t in tensors]
                        try:
                            slot_idx, prev_mask = self._pool.reserve_ipc_slot()
                        except MemoryError:
                            self._check_ipc_readers_alive(expected_readers)
                            raise
                        try:
                            w.write_sg_slot(slot_idx, prev_mask, gpu_tensors, offsets)
                            desc = self._pool.commit_ipc_slot(
                                slot_idx, key_bytes, meta_bytes, _CODEC_KV_SG, 0, mask, pay_sz
                            )
                        except Exception:
                            try:
                                self._pool.abort_ipc_slot(slot_idx)
                            finally:
                                self._pool.poison_ipc()
                            raise
                        self._metrics["puts"] += 1
                        self._metrics["gpu_ipc_puts"] += 1
                        self._metrics["kv_sg_puts"] += 1
                        self._metrics["bytes_transferred"] += pay_sz
                        return (
                            True,
                            pay_sz,
                            {
                                "descriptor": desc,
                                "pool_name": self.shm_name,
                                "reader_mask": mask,
                                "size": pay_sz,
                                "shm_name": self.shm_name,
                            },
                        )
                if self.gpu_ipc_strict:
                    raise RuntimeError("RustShmConnector gpu_ipc_strict=True refused L2 SHM fallback")
                self._metrics["l2_fallback_puts"] += 1
        buffers: list[memoryview] = []
        for tensor in tensors:
            cpu_t = (
                tensor
                if (tensor.device.type == "cpu" and tensor.is_contiguous())
                else tensor.detach().cpu().contiguous()
            )
            mv, _, _, _ = _tensor_raw_view(cpu_t)
            buffers.append(mv)
        desc = self._pool.put_kv_sg(key_bytes, buffers, num_layers, entries_meta, side_meta, mask, _CODEC_KV_SG)
        (pay_sz,) = _DIM_U64.unpack_from(desc, 48)
        self._metrics["puts"] += 1
        self._metrics["kv_sg_puts"] += 1
        self._metrics["bytes_transferred"] += pay_sz
        return (
            True,
            pay_sz,
            {
                "descriptor": desc,
                "pool_name": self.shm_name,
                "reader_mask": mask,
                "size": pay_sz,
                "shm_name": self.shm_name,
            },
        )

    def put(
        self, from_stage: str, to_stage: str, put_key: str, data: Any, *, expected_readers: int = 1
    ) -> tuple[bool, int, dict[str, Any] | None]:
        if self._closed or self._pool is None:
            raise RuntimeError("RustShmConnector writer pool is closed")
        if not 1 <= expected_readers <= 8:
            raise ValueError(f"expected_readers must be in 1..=8, got {expected_readers}")
        if not self._peer_visible(to_stage):
            logger.error(
                "RustShmConnector cannot see live stage %s marker for %s; refusing put for %s",
                to_stage,
                self.shm_name,
                put_key,
            )
            return False, 0, None
        if self.supports_kv_sg and _is_kv_transfer_data(data):
            sg_res = self._put_kv_sg(put_key, data, expected_readers)
            if sg_res is not None:
                return sg_res
            data = _kv_data_to_dict(data)
        if self._ipc_writer is not None:
            ipc_res = self._ipc_writer_put(put_key, data, expected_readers)
            if ipc_res is not None:
                return ipc_res
            data = _stage_cpu_for_l2(data)
        codec, meta, buffers, payload_size = self._encode_payload(data)
        mask = (1 << expected_readers) - 1
        desc = self._pool.put_buffers(put_key.encode("utf-8"), meta, buffers, codec, 0, mask)
        self._metrics["puts"] += 1
        self._metrics["bytes_transferred"] += payload_size
        return (
            True,
            payload_size,
            {
                "descriptor": desc,
                "pool_name": self.shm_name,
                "reader_mask": mask,
                "size": payload_size,
                "shm_name": self.shm_name,
            },
        )

    def get_lease(
        self,
        from_stage: str,
        to_stage: str,
        get_key: str,
        metadata: dict[str, Any] | None = None,
        *,
        reader_id: int | None = None,
        copy_on_read: bool | None = None,
    ) -> tuple[Any, int, Any] | None:
        if self._closed or self._epoch_lost:
            return None
        if self._pool is None and not self._try_attach():
            return None
        if self._is_pool_closed():
            return None
        rid = self.reader_id if reader_id is None else reader_id
        if not 0 <= rid < 8:
            raise ValueError(f"reader_id must be in 0..7, got {rid}")
        key_bytes = get_key.encode("utf-8")
        has_desc = isinstance(metadata, dict) and metadata.get("descriptor") is not None
        if has_desc:
            desc = metadata["descriptor"]
            if not isinstance(desc, (bytes, bytearray, memoryview)):
                return None
            try:
                lease = self._pool.claim_by_descriptor(bytes(desc), rid, key_bytes)
            except ValueError as exc:
                logger.warning("RustShmConnector rejected descriptor for %s: %s", get_key, exc)
                return None
        else:
            claimed = self._pool.claim_by_key(key_bytes, rid)
            lease = claimed[0] if claimed is not None else None
        if lease is None:
            return None
        use_copy = self.copy_on_read if copy_on_read is None else copy_on_read
        try:
            obj, size = self._decode_lease(lease, copy_on_read=use_copy)
        except Exception:
            lease.release()
            raise
        self._metrics["gets"] += 1
        if has_desc:
            self._metrics["descriptor_hits"] += 1
        else:
            self._metrics["key_scan_hits"] += 1
        return obj, size, lease

    def get(
        self,
        from_stage: str,
        to_stage: str,
        get_key: str,
        metadata: dict[str, Any] | None = None,
        *,
        reader_id: int | None = None,
    ) -> tuple[Any, int] | None:
        res = self.get_lease(from_stage, to_stage, get_key, metadata, reader_id=reader_id)
        if res is None:
            return None
        obj, size, lease = res
        lease.release()
        return obj, size

    def get_with_deadline(
        self,
        from_stage: str,
        to_stage: str,
        get_key: str,
        metadata: dict[str, Any] | None = None,
        *,
        deadline: float,
        reader_id: int | None = None,
    ) -> tuple[Any, int] | None:
        if time.monotonic() >= deadline:
            return None
        return self.get(from_stage, to_stage, get_key, metadata, reader_id=reader_id)

    def is_closed(self) -> bool:
        return self._is_pool_closed()

    def get_wakeup_generation(self) -> int | None:
        if self._closed or self._epoch_lost:
            return None
        if self._pool is None and not self._try_attach():
            return -1
        if self._is_pool_closed():
            return None
        return int(self._pool.wakeup_generation())

    def wait_for_change(self, generation: int, *, timeout: float) -> bool:
        rem_timeout = max(0.0, float(timeout))
        if self._closed or self._epoch_lost:
            return False
        if self._pool is None:
            deadline = time.monotonic() + rem_timeout
            while not self._closed and not self._epoch_lost:
                if self._try_attach():
                    return True
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return False
                time.sleep(min(0.005, rem))
            return False
        if generation < 0:
            return True
        if not self._has_scope and self._ipc_writer_pid is None:
            return bool(self._pool.wait_for_change(generation, rem_timeout))
        deadline = time.monotonic() + rem_timeout
        while not self._is_pool_closed():
            rem = deadline - time.monotonic()
            if rem <= 0:
                return False
            if self._pool.wait_for_change(generation, min(0.05, rem)):
                return not self._is_pool_closed()
        return False

    def cancel_slot(self, slot_idx: int, generation: int, reader_mask: int = 0xFF) -> bool:
        return bool(self._pool.cancel_slot(slot_idx, generation, reader_mask)) if self._pool is not None else False

    def cleanup(self, request_id: str) -> bool:
        return bool(self._pool.cancel_key(request_id.encode("utf-8"))) if self._pool is not None else False

    def cleanup_prefix(self, key_prefix: str) -> int:
        return int(self._pool.cancel_prefix(key_prefix.encode("utf-8"))) if self._pool is not None else 0

    def stats(self) -> dict[str, int]:
        return dict(self._pool.stats()) if self._pool is not None else {}

    def get_stats(self) -> dict[str, int]:
        return {**self._metrics, **self.stats()}

    def health(self) -> dict[str, Any]:
        status = "closed" if self._closed else ("epoch_lost" if self._epoch_lost else "healthy")
        return {
            "status": status,
            "role": self.role,
            "shm_name": self.shm_name,
            "attached": self._pool is not None,
            **self._metrics,
            **self.stats(),
        }

    def close(self) -> None:
        self._attach_stop.set()
        if self._attach_thread is not None and self._attach_thread is not threading.current_thread():
            self._attach_thread.join(timeout=1.0)
        with self._attach_lock:
            self._close_locked()

    def _has_live_unclosed_ipc_readers(self) -> list[tuple[int, int, int]]:
        if self._pool is None or not self._pool.has_ipc():
            return []
        pending: list[tuple[int, int, int]] = []
        for rid in range(8):
            info = self._pool.ipc_reader_info(rid)
            st = int(info["state"])
            rpid = int(info["reader_pid"])
            if st == _IPC_READER_PUBLISHING:
                if rpid == 0 or _is_pid_alive(rpid):
                    pending.append((rid, st, rpid))
            elif st == _IPC_READER_READY and _is_pid_alive(rpid):
                pending.append((rid, st, rpid))
        return pending

    def _close_ipc_writer_locked(self, poisoned: bool) -> None:
        assert self._ipc_writer is not None and self._pool is not None
        self._pool.mark_ipc_stopping()
        try:
            self._ipc_writer.drain(poisoned=poisoned)
        except Exception as exc:
            logger.warning("RustShmConnector writer stream drain failed during close (%s); poisoning IPC", exc)
            poisoned = True
            self._pool.poison_ipc()
        deadline = time.monotonic() + max(0.0, self.ipc_teardown_timeout_s)
        unclosed: list[tuple[int, int, int]] = []
        while True:
            gen = int(self._pool.wakeup_generation())
            unclosed = self._has_live_unclosed_ipc_readers()
            if not unclosed:
                break
            rem = deadline - time.monotonic()
            if rem <= 0:
                break
            if self._pool.is_ipc_poisoned():
                time.sleep(min(0.01, rem))
            else:
                self._pool.wait_for_change(gen, min(0.02, rem))
        if unclosed:
            logger.warning(
                "RustShmConnector IPC teardown timed out after %.3fs with live unclosed readers %s; "
                "poisoning IPC and quarantining exported CUDA slab",
                self.ipc_teardown_timeout_s,
                unclosed,
            )
            self._pool.poison_ipc()
            self._ipc_quarantined = True
            self._ipc_writer.close(poisoned=True, skip_exported_free=True)
        else:
            self._ipc_writer.close(poisoned=poisoned, skip_exported_free=False)
        self._ipc_writer = None

    def _close_locked(self) -> None:
        if not self._closed:
            poisoned = bool(self._pool is not None and self._pool.has_ipc() and self._pool.is_ipc_poisoned())
            try:
                if self.role == "writer":
                    try:
                        if self._ipc_writer is not None and self._pool is not None:
                            self._close_ipc_writer_locked(poisoned)
                    finally:
                        try:
                            self._drop_marker()
                        finally:
                            if self._pool is not None:
                                self._pool.close()
                            if self._ipc_writer is not None:
                                self._ipc_writer.close(poisoned=True, skip_exported_free=True)
                                self._ipc_writer = None
                else:
                    try:
                        reader_closed_ok = True
                        if self._ipc_reader is not None:
                            reader_closed_ok = bool(self._ipc_reader.close(poisoned=poisoned))
                            self._ipc_reader = None
                        if self._pool is not None:
                            if self._ipc_reader_registered and self._pool.has_ipc():
                                if reader_closed_ok:
                                    self._pool.mark_ipc_reader_closed(self.reader_id)
                                else:
                                    self._pool.poison_ipc()
                            self._pool.close()
                    finally:
                        self._drop_marker()
            finally:
                self._closed = True

    def __del__(self) -> None:
        try:
            if not getattr(self, "_closed", True):
                self.close()
        except Exception:
            pass

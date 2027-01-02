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
_TENSOR_ALIGN = 64
_ZERO_PAD = bytes(_TENSOR_ALIGN)
_TENSOR_EXT_CODE = 0x54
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
        self._serde = OmniSerde()
        self._metrics: dict[str, int] = {"puts": 0, "gets": 0, "bytes_transferred": 0}
        if self.role == "writer":
            self._pool = self._native.RustShmPool.create(
                self.shm_name, self.num_slots, self.slot_payload_bytes, self.slot_meta_bytes, self.prefault
            )
            self._attached_pool_id = bytes(self._pool.pool_id)
            try:
                self._publish_marker()
            except Exception:
                self._pool.close()
                self._pool = None
                self._closed = True
                raise
        else:
            self._publish_marker()
            try:
                self._try_attach()
            except Exception:
                self._drop_marker()
                self._closed = True
                raise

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
        if self._pool is not None:
            return True
        if self._closed or self._epoch_lost or self._attached_pool_id is not None:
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
        self._pool = pool
        self._attached_pool_id = bytes(pool.pool_id)
        return True

    def _is_pool_closed(self) -> bool:
        if self._closed or self._epoch_lost:
            return True
        if self._pool is None:
            return False
        if self._pool.is_closed():
            self._epoch_lost = True
            return True
        if self._has_scope and not _is_marker_live(self._writer_marker_path):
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
        if codec == _CODEC_RAW_BYTES:
            return lease.copy_payload_bytes(), payload_len
        if codec == _CODEC_SERDE_BYTES:
            return self._serde.deserialize(lease.copy_payload_bytes()), payload_len
        raise ValueError(f"Unknown RustShmConnector payload codec={codec}")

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
        codec, meta, buffers, payload_size = self._encode_payload(data)
        desc = self._pool.put_buffers(put_key.encode("utf-8"), meta, buffers, codec, 0, (1 << expected_readers) - 1)
        self._metrics["puts"] += 1
        self._metrics["bytes_transferred"] += payload_size
        return True, payload_size, {"descriptor": desc, "size": payload_size, "shm_name": self.shm_name}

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
        desc = metadata.get("descriptor") if isinstance(metadata, dict) else None
        if isinstance(desc, (bytes, bytearray, memoryview)):
            lease = self._pool.claim_by_descriptor(bytes(desc), rid)
        else:
            claimed = self._pool.claim_by_key(get_key.encode("utf-8"), rid)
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
        if not self._has_scope:
            return bool(self._pool.wait_for_change(generation, rem_timeout))
        deadline = time.monotonic() + rem_timeout
        while not self._is_pool_closed():
            rem = deadline - time.monotonic()
            if rem <= 0:
                return False
            if self._pool.wait_for_change(generation, min(0.05, rem)):
                return True
        return False

    def cleanup(self, request_id: str) -> bool:
        return bool(self._pool.cancel_key(request_id.encode("utf-8"))) if self._pool is not None else False

    def cleanup_prefix(self, key_prefix: str) -> int:
        return int(self._pool.cancel_prefix(key_prefix.encode("utf-8"))) if self._pool is not None else 0

    def stats(self) -> dict[str, int]:
        return dict(self._pool.stats()) if self._pool is not None else {}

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
        if not self._closed:
            try:
                if self.role == "writer":
                    try:
                        self._drop_marker()
                    finally:
                        if self._pool is not None:
                            self._pool.close()
                else:
                    try:
                        if self._pool is not None:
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

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Opt-in Linux Rust pre-faulted SHM connector for stage-to-stage transport."""

from __future__ import annotations

import importlib
import math
import struct
import time
import uuid
import warnings
from typing import Any

import torch

from ..utils.serialization import OmniSerde
from .base import OmniConnectorBase

_CODEC_RAW_BYTES = 0
_CODEC_SINGLE_TENSOR = 1
_CODEC_TENSOR_DICT = 2
_CODEC_SERDE_BYTES = 3
_TENSOR_ALIGN = 64
_ZERO_PAD = bytes(_TENSOR_ALIGN)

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
    out = bytearray(struct.pack("<I", len(entries)))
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
    (count,) = struct.unpack_from("<I", meta, 0)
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


class RustShmConnector(OmniConnectorBase):
    """Opt-in Linux Rust single-writer/multi-reader pre-faulted SHM connector.

    Zero-copy reads pass a private `_ShmSliceExporter` to `torch.frombuffer()`
    so PyTorch storage retains the slot pin until every view drops. Callers
    mutating returned tensors (especially under 1-to-N fan-out) must set
    `copy_on_read=True` or `.clone()` explicitly.
    """

    supports_raw_data: bool = True

    def __init__(self, config: dict[str, Any]):
        self._closed = False
        self._pool: Any = None
        self.config = dict(config)
        self.role = str(self.config.get("role", "writer")).lower()
        if self.role not in {"writer", "reader"}:
            raise ValueError(f"role must be 'writer' or 'reader', got {self.role!r}")
        self.reader_id = int(self.config.get("reader_id", 0))
        if not 0 <= self.reader_id < 8:
            raise ValueError(f"reader_id must be in 0..7, got {self.reader_id}")
        self._native = _load_native_module()
        self.shm_name = str(self.config.get("shm_name") or f"/omni_rshm_{uuid.uuid4().hex[:16]}")
        self.num_slots = int(self.config.get("num_slots", 16))
        self.slot_payload_bytes = int(self.config.get("slot_payload_bytes", 256 * 1024))
        self.slot_meta_bytes = int(self.config.get("slot_meta_bytes", 4096))
        self.prefault = bool(self.config.get("prefault", True))
        self.copy_on_read = bool(self.config.get("copy_on_read", False))
        self._serde = OmniSerde()
        self._metrics: dict[str, int] = {"puts": 0, "gets": 0, "bytes_transferred": 0}
        if self.role == "writer":
            self._pool = self._native.RustShmPool.create(
                self.shm_name, self.num_slots, self.slot_payload_bytes, self.slot_meta_bytes, self.prefault
            )
        else:
            self._pool = self._native.RustShmPool.attach(self.shm_name, self.prefault)

    @property
    def pool_id(self) -> bytes:
        return bytes(self._pool.pool_id)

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
        if codec == _CODEC_RAW_BYTES:
            return lease.copy_payload_bytes(), payload_len
        if codec == _CODEC_SERDE_BYTES:
            return self._serde.deserialize(lease.copy_payload_bytes()), payload_len
        raise ValueError(f"Unknown RustShmConnector payload codec={codec}")

    def put(
        self, from_stage: str, to_stage: str, put_key: str, data: Any, *, expected_readers: int = 1
    ) -> tuple[bool, int, dict[str, Any] | None]:
        if not 1 <= expected_readers <= 8:
            raise ValueError(f"expected_readers must be in 1..=8, got {expected_readers}")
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

    def get_wakeup_generation(self) -> int:
        return int(self._pool.wakeup_generation())

    def wait_for_change(self, generation: int, *, timeout: float) -> bool:
        return bool(self._pool.wait_for_change(generation, max(0.0, float(timeout))))

    def cleanup(self, request_id: str) -> bool:
        return bool(self._pool.cancel_key(request_id.encode("utf-8")))

    def cleanup_prefix(self, key_prefix: str) -> int:
        return int(self._pool.cancel_prefix(key_prefix.encode("utf-8")))

    def stats(self) -> dict[str, int]:
        return dict(self._pool.stats()) if self._pool is not None else {}

    def health(self) -> dict[str, Any]:
        return {
            "status": "closed" if self._closed else "healthy",
            "role": self.role,
            "shm_name": self.shm_name,
            **self._metrics,
            **self.stats(),
        }

    def close(self) -> None:
        if not self._closed:
            try:
                if self._pool is not None:
                    self._pool.close()
            finally:
                self._closed = True

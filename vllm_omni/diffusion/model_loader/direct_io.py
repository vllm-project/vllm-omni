# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Read safetensors entries through Linux O_DIRECT into bounded CPU storage."""

from __future__ import annotations

import json
import math
import mmap
import os
import stat
import struct
import threading
from contextlib import ExitStack
from dataclasses import dataclass

import torch

SAFETENSORS_DTYPES: dict[str, torch.dtype] = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
}
for _safe_name, _torch_name in (
    ("F8_E4M3", "float8_e4m3fn"),
    ("F8_E5M2", "float8_e5m2"),
):
    if (_dtype := getattr(torch, _torch_name, None)) is not None:
        SAFETENSORS_DTYPES[_safe_name] = _dtype

_MAX_HEADER_BYTES = 100_000_000
_DEFAULT_SCRATCH_BYTES = 32 * 1024**2


class UnsupportedCheckpointDtypeError(ValueError):
    """The checkpoint dtype is outside the direct binding plan's supported types."""


@dataclass(frozen=True)
class _TensorEntry:
    dtype_name: str
    shape: tuple[int, ...]
    offset: int
    nbytes: int


@dataclass(frozen=True)
class _CheckpointFile:
    fd: int
    entries: dict[str, _TensorEntry]


@dataclass(frozen=True)
class DirectTensorSource:
    """A checkpoint entry whose payload is read only when requested."""

    reader: DirectCheckpointReader
    path: str
    key: str
    shape: torch.Size
    dtype: torch.dtype
    offset: int
    nbytes: int

    def copy_to(self, destination: torch.Tensor) -> torch.Tensor:
        """Read directly into contiguous CPU storage of the same dtype and size."""
        if (
            destination.device.type != "cpu"
            or not destination.is_contiguous()
            or destination.dtype != self.dtype
            or destination.numel() * destination.element_size() != self.nbytes
        ):
            raise ValueError(
                f"O_DIRECT destination for {self.key!r} must be contiguous CPU "
                f"storage with dtype {self.dtype} and {self.nbytes} bytes"
            )
        self.reader._copy_to(self, destination)
        return destination

    def materialize(self) -> torch.Tensor:
        """Read the entry as a CPU tensor for a checkpoint layout transform."""
        return self.copy_to(torch.empty(self.shape, dtype=self.dtype, device="cpu"))


class DirectCheckpointReader:
    """Own checkpoint descriptors and one aligned, reusable direct-read buffer.

    Linux requires alignment of file offsets, lengths and userspace buffers
    for O_DIRECT. Safetensors entries need not be aligned, so each read covers
    the enclosing aligned range and copies only the requested payload bytes.
    """

    def __init__(self, *, scratch_bytes: int = _DEFAULT_SCRATCH_BYTES) -> None:
        if not hasattr(os, "O_DIRECT") or not hasattr(os, "preadv"):
            raise RuntimeError("Direct checkpoint loading requires Linux O_DIRECT and preadv")
        self._alignment = max(4096, mmap.PAGESIZE)
        if scratch_bytes <= 0 or scratch_bytes % self._alignment:
            raise ValueError(f"Direct-read scratch size must be a positive multiple of {self._alignment}")
        self._scratch_bytes = scratch_bytes
        self._lock = threading.Lock()
        self._files: dict[str, _CheckpointFile] = {}
        self._resources = ExitStack()
        self._scratch = self._resources.enter_context(
            mmap.mmap(-1, scratch_bytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        )
        self._closed = False

    def __enter__(self) -> DirectCheckpointReader:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._files.clear()
            self._resources.close()

    def keys(self, path: str) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._get_file(os.fspath(path)).entries)

    def source(self, path: str, key: str) -> DirectTensorSource:
        path = os.fspath(path)
        with self._lock:
            entry = self._get_file(path).entries[key]
        dtype = SAFETENSORS_DTYPES.get(entry.dtype_name)
        if dtype is None:
            raise UnsupportedCheckpointDtypeError(
                f"Unsupported safetensors dtype {entry.dtype_name!r} for {key!r} in {path}"
            )
        shape = torch.Size(entry.shape)
        expected_bytes = math.prod(entry.shape) * torch.empty((), dtype=dtype, device="meta").element_size()
        if expected_bytes != entry.nbytes:
            raise ValueError(
                f"Invalid safetensors byte size for {key!r} in {path}: expected {expected_bytes}, got {entry.nbytes}"
            )
        return DirectTensorSource(self, path, key, shape, dtype, entry.offset, entry.nbytes)

    def _get_file(self, path: str) -> _CheckpointFile:
        if self._closed:
            raise RuntimeError("Direct checkpoint reader is closed")
        if path in self._files:
            return self._files[path]
        try:
            fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
        except OSError as exc:
            raise OSError(exc.errno, "Unable to open checkpoint with O_DIRECT", path) from exc
        try:
            file_stat = os.fstat(fd)
            if not stat.S_ISREG(file_stat.st_mode):
                raise ValueError(f"Direct checkpoint is not a regular file: {path}")
            entries = self._read_header(fd, path, file_stat.st_size)
        except BaseException:
            os.close(fd)
            raise
        checkpoint_file = _CheckpointFile(fd, entries)
        self._resources.callback(os.close, fd)
        self._files[path] = checkpoint_file
        return checkpoint_file

    def _read_header(self, fd: int, path: str, file_size: int) -> dict[str, _TensorEntry]:
        if file_size < 8:
            raise ValueError(f"Truncated safetensors header in {path}")
        prefix = bytearray(8)
        with memoryview(prefix) as destination:
            self._read_into(fd, path, 0, destination)
        header_bytes = struct.unpack("<Q", prefix)[0]
        if not 0 < header_bytes <= _MAX_HEADER_BYTES or header_bytes > file_size - 8:
            raise ValueError(f"Invalid safetensors header size {header_bytes} in {path}")
        header = bytearray(header_bytes)
        with memoryview(header) as destination:
            self._read_into(fd, path, 8, destination)
        try:
            document = json.loads(header)
        except ValueError as exc:
            raise ValueError(f"Invalid safetensors header JSON in {path}") from exc
        if not isinstance(document, dict):
            raise ValueError(f"Invalid safetensors header in {path}")

        payload_start = 8 + header_bytes
        payload_size = file_size - payload_start
        entries: dict[str, _TensorEntry] = {}
        for key, metadata in document.items():
            if key == "__metadata__":
                continue
            if not isinstance(metadata, dict):
                raise ValueError(f"Invalid safetensors entry {key!r} in {path}")
            dtype_name = metadata.get("dtype")
            shape = metadata.get("shape")
            offsets = metadata.get("data_offsets")
            if (
                not isinstance(dtype_name, str)
                or not isinstance(shape, list)
                or any(type(dimension) is not int or dimension < 0 for dimension in shape)
                or not isinstance(offsets, list)
                or len(offsets) != 2
                or any(type(offset) is not int for offset in offsets)
                or not 0 <= offsets[0] <= offsets[1] <= payload_size
            ):
                raise ValueError(f"Invalid safetensors entry {key!r} in {path}")
            start, end = offsets
            entries[key] = _TensorEntry(dtype_name, tuple(shape), payload_start + start, end - start)

        expected_offset = payload_start
        for entry in sorted(entries.values(), key=lambda entry: (entry.offset, entry.nbytes)):
            if entry.offset != expected_offset:
                raise ValueError(f"Non-contiguous safetensors payload in {path}")
            expected_offset += entry.nbytes
        if expected_offset != file_size:
            raise ValueError(f"Unexpected safetensors payload size in {path}")
        return entries

    def _copy_to(self, source: DirectTensorSource, destination: torch.Tensor) -> None:
        with self._lock:
            checkpoint_file = self._get_file(source.path)
            bytes_view = destination.detach().reshape(-1).view(torch.uint8).numpy()
            with memoryview(bytes_view) as destination_view:
                self._read_into(checkpoint_file.fd, source.path, source.offset, destination_view)

    def _read_into(self, fd: int, path: str, offset: int, destination: memoryview) -> None:
        alignment = self._alignment
        copied = 0
        with memoryview(self._scratch) as scratch:
            while copied < len(destination):
                position = offset + copied
                prefix = position % alignment
                logical_bytes = min(len(destination) - copied, self._scratch_bytes - prefix)
                read_end = prefix + logical_bytes
                aligned_bytes = (read_end + alignment - 1) // alignment * alignment
                try:
                    with scratch[:aligned_bytes] as read_buffer:
                        count = os.preadv(fd, [read_buffer], position - prefix)
                except OSError as exc:
                    raise OSError(exc.errno, f"O_DIRECT read failed at offset {position - prefix}", path) from exc
                if count < read_end:
                    raise EOFError(f"Truncated direct checkpoint read at offset {position} in {path}")
                destination[copied : copied + logical_bytes] = scratch[prefix:read_end]
                copied += logical_bytes

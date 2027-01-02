# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Checkpoint container metadata shared by construction and native reading."""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import torch
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

from ..errors import PreflightError
from .manifest import metadata_digest
from .trap import ReadTrap


@dataclass(frozen=True)
class CheckpointTensor:
    """Tensor layout metadata, with no tensor or storage reference."""

    shape: tuple[int, ...]
    dtype: torch.dtype
    data_offset: int | None = None


@dataclass(frozen=True)
class CheckpointMetadata:
    """Immutable selected tensor and immediate child-mapping metadata."""

    path: str
    format: Literal["safetensors", "torch"]
    weights_only: bool
    nested_key: str | None
    tensors: Mapping[str, CheckpointTensor]
    mapping_keys: tuple[str, ...]
    is_tensor: bool
    stamp: tuple[int, int, int]
    digest: str


_DTYPES = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "U16": torch.uint16,
    "U32": torch.uint32,
    "U64": torch.uint64,
    "I8": torch.int8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
}


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject repeated safetensors header keys instead of silently losing entries."""
    result: dict[str, Any] = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"duplicate header key {name!r}")
        result[name] = value
    return result


def read_safetensors(path: Path) -> tuple[dict[str, CheckpointTensor], tuple[int, int, int], str, dict[str, str]]:
    """Read only the length prefix and JSON header, validating its complete extent."""
    try:
        with path.open("rb") as handle:
            stat = os.fstat(handle.fileno())
            length_bytes = handle.read(8)
            if len(length_bytes) != 8:
                raise ValueError("missing safetensors length prefix")
            length = int.from_bytes(length_bytes, "little")
            if length > 100_000_000 or length > stat.st_size - 8:
                raise ValueError("invalid safetensors header length")
            raw = handle.read(length)
        if len(raw) != length or not raw.startswith(b"{"):
            raise ValueError("invalid safetensors header")
        header = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object)
        if not isinstance(header, dict):
            raise ValueError("safetensors header must be an object")
        result = {}
        extents = []
        for key, info in header.items():
            if key == "__metadata__":
                if not isinstance(info, dict) or any(not isinstance(value, str) for value in info.values()):
                    raise ValueError("invalid safetensors metadata")
                continue
            if not isinstance(info, dict):
                raise ValueError(f"invalid tensor header {key!r}")
            shape, offsets = info.get("shape"), info.get("data_offsets")
            dtype_name = info.get("dtype")
            dtype = _DTYPES.get(dtype_name) if isinstance(dtype_name, str) else None
            if (
                dtype is None
                or not isinstance(shape, list)
                or any(type(size) is not int or size < 0 for size in shape)
                or not isinstance(offsets, list)
                or len(offsets) != 2
                or any(type(offset) is not int or offset < 0 for offset in offsets)
            ):
                raise ValueError(f"unsupported or malformed tensor header {key!r}")
            element_size = dtype.itemsize
            if offsets[1] - offsets[0] != math.prod(shape) * element_size:
                raise ValueError(f"invalid tensor byte extent {key!r}")
            extents.append(tuple(offsets))
            result[key] = CheckpointTensor(tuple(shape), dtype, 8 + length + offsets[0])
        cursor = 0
        for begin, end in sorted(extents):
            if begin != cursor:
                raise ValueError("overlapping or incomplete tensor payload extents")
            cursor = end
        if cursor != stat.st_size - 8 - length:
            raise ValueError("tensor payload size does not match file extent")
        after = path.stat()
        stamp = stat.st_ino, stat.st_mtime_ns, stat.st_size
        if (after.st_ino, after.st_mtime_ns, after.st_size) != stamp:
            raise ValueError("checkpoint changed while inspecting metadata")
        return (
            result,
            stamp,
            hashlib.sha256(raw).hexdigest(),
            header.get("__metadata__", {}),
        )
    except (OSError, ValueError, TypeError, RecursionError) as exc:
        raise PreflightError(f"cannot read safetensors header: {exc}", where=str(path)) from exc


def detect_format(path: Path) -> Literal["safetensors", "torch"]:
    """Distinguish Torch containers from safetensors by content, never suffix."""
    try:
        with path.open("rb") as handle:
            return "torch" if handle.read(4) == b"PK\x03\x04" else "safetensors"
    except OSError as exc:
        raise PreflightError(f"cannot inspect checkpoint container: {exc}", where=str(path)) from exc


def load_torch(path: Path) -> object:
    """Load a declared Torch container with mmap, retaining no file descriptor.

    Torch 2.14 dispatches the .safetensors suffix before inspecting archive bytes.
    An open descriptor path keeps Torch containers with that suffix on the Torch loader.
    """
    with ExitStack() as stack:
        filename = path
        if path.suffix == ".safetensors":
            handle = stack.enter_context(path.open("rb"))
            filename = Path(f"/proc/self/fd/{handle.fileno()}")
        return torch.load(filename, map_location="cpu", mmap=True, weights_only=True)


def select_torch(value: object, nested_key: str | None, *, where: str) -> object:
    """Select a declared state mapping without guessing container names."""
    if nested_key is not None:
        if not isinstance(value, Mapping) or nested_key not in value or not isinstance(value[nested_key], Mapping):
            raise PreflightError("nested_key must select a checkpoint mapping", where=f"{where}:{nested_key}")
        return value[nested_key]
    return value


def inspect_file(
    path: Path,
    *,
    format: Literal["safetensors", "torch"],
    weights_only: bool,
    nested_key: str | None,
    trap: ReadTrap,
) -> CheckpointMetadata:
    """Inspect headers or Torch fake tensors and return only immutable metadata."""
    try:
        if weights_only is not True:
            raise ValueError("checkpoint inspection requires weights_only=True")
        if format == "safetensors":
            if nested_key is not None:
                raise ValueError("nested_key requires a torch checkpoint")
            tensors, stamp, digest, _ = read_safetensors(path)
            mappings: tuple[str, ...] = ()
            is_tensor = False
        else:
            stat = path.stat()
            stamp = stat.st_ino, stat.st_mtime_ns, stat.st_size
            with FakeTensorMode(), trap.trusted():
                value = load_torch(path)
            value = select_torch(value, nested_key, where=str(path))
            is_tensor = isinstance(value, torch.Tensor)
            items: Mapping[str, object]
            if is_tensor:
                items = {"": value}
            elif isinstance(value, Mapping):
                items = value
            else:
                raise ValueError("checkpoint must contain a tensor or state mapping")
            if any(not isinstance(name, str) for name in items):
                raise ValueError("checkpoint mapping keys must be strings")
            tensors = {}
            for name, tensor in items.items():
                if isinstance(tensor, torch.Tensor):
                    if type(tensor) is not FakeTensor or tensor.layout != torch.strided:
                        raise ValueError(f"unsupported checkpoint tensor subclass/layout at {name!r}")
                    offset = getattr(tensor.untyped_storage(), "_checkpoint_offset", None)
                    tensors[name] = CheckpointTensor(tuple(tensor.shape), tensor.dtype, offset)
            mappings = tuple(sorted(name for name, child in items.items() if isinstance(child, Mapping)))
            digest = metadata_digest(
                {
                    "tensors": {name: (tensor.shape, str(tensor.dtype)) for name, tensor in tensors.items()},
                    "mappings": mappings,
                    "is_tensor": is_tensor,
                }
            )
            after = path.stat()
            if (after.st_ino, after.st_mtime_ns, after.st_size) != stamp:
                raise ValueError("checkpoint changed while inspecting metadata")
        return CheckpointMetadata(
            os.path.abspath(path),
            format,
            weights_only,
            nested_key,
            MappingProxyType(tensors),
            mappings,
            is_tensor,
            stamp,
            digest,
        )
    except PreflightError:
        raise
    except Exception as exc:
        raise PreflightError(
            f"cannot inspect {format} checkpoint metadata: {exc}",
            where=str(path),
            fix="use a ZIP torch.save checkpoint or --weight-backend legacy" if format == "torch" else None,
        ) from exc

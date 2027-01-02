# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Metadata shared by the checkpoint loader and host mappings. No open resources."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

from .errors import PreflightError


@dataclass(frozen=True)
class FileStamp:
    """Local device and inode with the version observed at checkpoint inspection."""

    identity: tuple[int, int]
    mtime_ns: int
    size: int

    @classmethod
    def from_stat(cls, state: os.stat_result) -> FileStamp:
        return cls((state.st_dev, state.st_ino), state.st_mtime_ns, state.st_size)


@dataclass(frozen=True)
class LogicalSlice:
    """A local slice with a byte offset from the start of the complete dense tensor."""

    shape: tuple[int, ...]
    offset: int

    def nbytes(self, dtype: torch.dtype) -> int:
        return math.prod(self.shape) * dtype.itemsize

    def validate(self, name: str, dtype: torch.dtype, nbytes: int) -> None:
        size = self.nbytes(dtype)
        if (
            any(dim <= 0 for dim in self.shape)
            or self.offset < 0
            or self.offset % dtype.itemsize
            or nbytes <= 0
            or self.offset + nbytes > size
            or size <= nbytes
        ):
            raise PreflightError("invalid logical tensor extent", where=name)

    def parent(self, local: torch.Tensor) -> torch.Tensor:
        """Recover the containing dense view in a validated host mapping."""
        start = local.storage_offset() - self.offset // local.element_size()
        return local.as_strided((math.prod(self.shape),), (1,), start).view(self.shape)


@dataclass(frozen=True)
class FileSource:
    """One final tensor's byte range in a local file inspected during preflight."""

    path: str
    offset: int
    length: int
    stamp: FileStamp
    logical: LogicalSlice | None = None

    @property
    def start(self) -> int:
        """First file byte visible to this host, including any peer rows."""
        return self.offset - (self.logical.offset if self.logical is not None else 0)

    def extent(self, dtype: torch.dtype) -> int:
        return self.length if self.logical is None else self.logical.nbytes(dtype)

    def validate(self, name: str, dtype: torch.dtype, nbytes: int) -> None:
        if self.logical is not None:
            self.logical.validate(name, dtype, nbytes)
        if (
            self.length != nbytes
            or self.length <= 0
            or self.offset % dtype.itemsize
            or self.start < 0
            or self.start + self.extent(dtype) > self.stamp.size
        ):
            raise PreflightError("invalid checkpoint-backed host layout", where=name)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""One host copy of offloaded block weights for several engines on a node.

Layerwise offload keeps every streamed block in host memory. Independent
single-GPU engines of the same model (data-parallel replicas started by a
serving layer) would each hold an identical copy. With a store directory they
share one: the first engine to reach a block writes its flattened runtime
layout into a file there, and every engine, the writer included, maps that
file and streams from the mapping.

The mappings are read-only unless the store is ``writable``. A writable store
exists for device runtimes that can only page-lock memory they may write to;
the engines still never write through an entry's mapping, and the offload
backend drops the write access again once the pages are locked.

The store holds the bytes that layerwise offload would have pinned privately,
taken after the loader has finished, so it is independent of the checkpoint
format and of quantization.

The directory must be on a memory-backed filesystem (tmpfs) that all engines
see, and its owner creates it empty per deployment and removes it afterwards:
entries are keyed by block and layout only, not by model, and nothing here
evicts or deletes them.

This module needs only PyTorch; registering the mappings with the device
runtime is the offload backend's job.
"""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import mmap
import os
import re
import tempfile
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch

#: Directory of the shared store. Unset or empty keeps private host copies.
SHARED_STORE_ENV = "VLLM_OMNI_LAYERWISE_SHARED_STORE"
#: "0" skips comparing an engine's own loaded weights with an existing entry.
SHARED_STORE_VERIFY_ENV = "VLLM_OMNI_LAYERWISE_SHARED_STORE_VERIFY"

_UNSAFE = re.compile(r"[^A-Za-z0-9_.-]+")


class SharedHostStoreError(RuntimeError):
    """The store cannot provide a usable entry for a block."""


@dataclass
class SharedHostBuffer:
    """A mapping of one store entry, as a flat tensor of its dtype."""

    tensor: torch.Tensor
    path: Path
    nbytes: int
    #: True when this process wrote the entry, False when it found it.
    created: bool
    #: False when the store maps its entries writable.
    read_only: bool = True

    @property
    def address(self) -> int:
        return self.tensor.data_ptr()

    def write_protect(self) -> None:
        """Drop this process's write access to the mapping.

        For a writable store, once the device runtime has locked the pages.
        The file and other processes' mappings are not affected.
        """
        libc = ctypes.CDLL(None, use_errno=True)
        libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        libc.mprotect.restype = ctypes.c_int
        if libc.mprotect(self.address, self.nbytes, mmap.PROT_READ) != 0:
            error = ctypes.get_errno()
            raise OSError(error, f"mprotect of {self.path} failed: {os.strerror(error)}")


def _reserve(fd: int, nbytes: int) -> None:
    """Size the file and reserve its pages, so a full tmpfs fails here and not as SIGBUS on write."""
    if hasattr(os, "posix_fallocate"):
        os.posix_fallocate(fd, 0, nbytes)
    else:  # macOS
        os.ftruncate(fd, nbytes)


def _map(fd: int, nbytes: int, dtype: torch.dtype, *, writable: bool) -> torch.Tensor:
    prot = mmap.PROT_READ | (mmap.PROT_WRITE if writable else 0)
    mapping = mmap.mmap(fd, nbytes, flags=mmap.MAP_SHARED, prot=prot)
    with warnings.catch_warnings():
        # A read-only mapping is the point; nothing writes through the tensor.
        warnings.filterwarnings("ignore", message="The given buffer is not writable")
        # The tensor keeps the mapping alive.
        return torch.frombuffer(mapping, dtype=torch.uint8, count=nbytes).view(dtype)


class SharedHostStore:
    """File-per-block store in a directory shared by the engines of one deployment."""

    def __init__(self, root: str | os.PathLike[str], *, verify: bool = True, writable: bool = False) -> None:
        self.root = Path(root)
        self.verify = verify
        #: Map entries with write access (see the module docstring).
        self.writable = writable
        if not self.root.is_dir():
            raise SharedHostStoreError(f"shared host store {self.root} is not a directory")

    @classmethod
    def from_env(cls) -> SharedHostStore | None:
        root = os.environ.get(SHARED_STORE_ENV, "")
        if not root:
            return None
        return cls(root, verify=os.environ.get(SHARED_STORE_VERIFY_ENV, "1") != "0")

    def _entry(self, name: str, dtype: torch.dtype, numel: int) -> Path:
        # The layout is part of the name: an engine with another dtype or size
        # for the same block gets its own entry instead of a wrong one.
        digest = hashlib.sha256(name.encode()).hexdigest()[:12]
        safe = _UNSAFE.sub("_", name)[:80]
        return self.root / f"{safe}.{digest}.{str(dtype).removeprefix('torch.')}.{numel}.bin"

    def acquire(
        self,
        name: str,
        dtype: torch.dtype,
        numel: int,
        *,
        fill: Callable[[torch.Tensor], None],
        matches: Callable[[torch.Tensor], bool] | None = None,
    ) -> SharedHostBuffer:
        """Map the entry for ``name``, writing it with ``fill`` if it does not exist.

        ``fill`` receives a writable flat tensor of ``numel`` elements. One
        process writes an entry; others wait for it. An existing entry is
        checked with ``matches`` when the store verifies.
        """
        if numel <= 0:
            raise ValueError(f"a shared host buffer needs elements, got {numel}")
        nbytes = numel * dtype.itemsize
        final = self._entry(name, dtype, numel)
        created = False
        with open(f"{final}.lock", "ab") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                if not final.exists():
                    # Only the lock holder writes, so a leftover is a crashed writer's.
                    for leftover in self.root.glob(f"{final.name}.*.tmp"):
                        leftover.unlink(missing_ok=True)
                    self._write(final, dtype, nbytes, fill)
                    created = True
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

        tensor = self._map_entry(final, dtype, nbytes)
        if not created and self.verify and matches is not None and not matches(tensor):
            raise SharedHostStoreError(
                f"{final} differs from the weights this engine loaded; "
                "the store directory is shared by engines of different models or configurations"
            )
        return SharedHostBuffer(tensor=tensor, path=final, nbytes=nbytes, created=created, read_only=not self.writable)

    def probe(self) -> SharedHostBuffer:
        """Map one page of a throwaway file exactly as entries are mapped.

        The offload backend registers it with the device runtime before any
        entry is written, to learn whether this store's mappings can be used.
        """
        fd, name = tempfile.mkstemp(prefix="probe.", suffix=".tmp", dir=self.root)
        path = Path(name)
        try:
            try:
                _reserve(fd, mmap.PAGESIZE)
            finally:
                os.close(fd)
            tensor = self._map_entry(path, torch.uint8, mmap.PAGESIZE)
        finally:
            path.unlink(missing_ok=True)
        return SharedHostBuffer(
            tensor=tensor, path=path, nbytes=mmap.PAGESIZE, created=True, read_only=not self.writable
        )

    def _map_entry(self, path: Path, dtype: torch.dtype, nbytes: int) -> torch.Tensor:
        fd = os.open(path, os.O_RDWR if self.writable else os.O_RDONLY)
        try:
            size = os.fstat(fd).st_size
            if size != nbytes:
                raise SharedHostStoreError(f"{path} holds {size} bytes, expected {nbytes}")
            return _map(fd, nbytes, dtype, writable=self.writable)
        finally:
            os.close(fd)

    def _write(self, final: Path, dtype: torch.dtype, nbytes: int, fill: Callable[[torch.Tensor], None]) -> None:
        # Readers only ever see complete entries: write beside it, then rename.
        temporary = final.with_name(f"{final.name}.{os.getpid()}.tmp")
        fd = os.open(temporary, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            try:
                _reserve(fd, nbytes)
                fill(_map(fd, nbytes, dtype, writable=True))
            finally:
                os.close(fd)
            os.rename(temporary, final)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise

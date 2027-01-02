# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bind immutable checkpoint byte ranges after Loader has verified semantic writes."""

from __future__ import annotations

import logging
import os
import stat
import warnings
from typing import TYPE_CHECKING

import torch

from ..backing import FileStamp
from ..errors import AllocationError, FinalizeError
from ..observability import record_host_mapping
from .layout import _round_page
from .local_storage import Mapping, MemoryRange, rebind_live, release_mapping, validate_bindings
from .sysapi import HostMapping

if TYPE_CHECKING:
    from ..loader import FinalManifest
    from .layout import HostLayout


class CheckpointStorage:
    """Share equal source pages via MAP_SHARED, independently of other rank-local tensors."""

    def __init__(self, layout: HostLayout) -> None:
        self._files: dict[str, tuple[HostMapping, FileStamp, Mapping]] = {}
        self._views: dict[str, torch.Tensor] = {}
        self._tensors = {t.name: t for t, _ in layout.checkpoint}
        self._written: set[str] = set()
        self.ranges: dict[str, MemoryRange] = {}
        self._targets: dict[str, torch.Tensor] = {}
        try:
            for tensor, source in layout.checkpoint:
                if source.path not in self._files:
                    with open(source.path, "rb", buffering=0) as file:
                        state = os.fstat(file.fileno())
                        stamp = FileStamp.from_stat(state)
                        if not stat.S_ISREG(state.st_mode) or stamp != source.stamp:
                            raise AllocationError("checkpoint changed after preflight", where=tensor.name)
                        mapping = HostMapping(file.fileno(), state.st_size, read_only=True)
                        identity = Mapping(
                            f"checkpoint:{mapping.address}",
                            mapping.address,
                            _round_page(len(mapping)),
                            "checkpoint",
                            mapping.prefault,
                        )
                        self._files[source.path] = mapping, stamp, identity
                    record_host_mapping(identity)
                mapping, stamp, identity = self._files[source.path]
                if stamp != source.stamp:
                    raise AllocationError("inconsistent checkpoint identity", where=tensor.name)
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message="The given buffer is not writable")
                    view = torch.frombuffer(
                        mapping.buffer,
                        dtype=tensor.dtype,
                        count=source.extent(tensor.dtype) // tensor.dtype.itemsize,
                        offset=source.start,
                    )
                    if source.logical is not None:
                        view = view.narrow(
                            0, source.logical.offset // tensor.dtype.itemsize, tensor.nbytes // tensor.dtype.itemsize
                        )
                self._views[tensor.name] = view.as_strided(tensor.shape, tensor.stride)
                self._targets[tensor.name] = torch.empty_strided(
                    tensor.shape, tensor.stride, dtype=tensor.dtype, device="meta"
                )
                self.ranges[tensor.name] = MemoryRange(mapping.address + source.offset, source.length, identity, True)
            logging.getLogger(__name__).info(
                "Checkpoint views: tensors=%d files=%d logical_bytes=%d",
                len(self.ranges),
                len(self._files),
                sum(r.length for r in self.ranges.values()),
            )
        except BaseException:
            self.close()
            raise

    def logical_view(self, name: str) -> torch.Tensor:
        """Return the full file view, including unregistered slices, without copying."""
        view = self._views[name].detach()
        logical = self._tensors[name].logical
        return logical.parent(view) if logical is not None else view

    def target(self, name: str) -> torch.Tensor:
        return self._targets[name]

    def note_written(self, name: str) -> None:
        self._written.add(name)

    def seal(self, manifest: FinalManifest) -> None:
        if self._written != self._tensors.keys():
            raise FinalizeError("incomplete checkpoint-backed tensor coverage")
        validate_bindings(self._tensors, manifest, self._targets)
        for path, (_, stamp, _) in self._files.items():
            state = os.stat(path)
            if FileStamp.from_stat(state) != stamp:
                raise FinalizeError("checkpoint changed before seal")
        rebind_live(self._tensors.values(), manifest, self._views)
        validate_bindings(self._tensors, manifest, self._views)
        self._targets.clear()

    def close(self) -> None:
        self._targets.clear()
        self._views.clear()
        self.ranges.clear()
        for mapping, _, _ in self._files.values():
            release_mapping(mapping)
        self._files.clear()

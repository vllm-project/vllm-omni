# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Measure live execution-device transient tensor storages during quantized writes."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import torch
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

_ACTIVE: ContextVar[WriteTransientPeak | None] = ContextVar("weight_write_transient", default=None)


def _allocated_storage(tensor: torch.Tensor, device: torch.device) -> torch.UntypedStorage | None:
    """Require real nonempty storage on the execution device, excluding fake and lazy wrappers."""
    if tensor.is_meta:
        return None
    try:
        storage = tensor.untyped_storage()
        if storage.device == device and storage.nbytes() and storage.data_ptr():
            return storage
    except RuntimeError:
        pass
    return None


class WriteTransientPeak(TorchDispatchMode):
    """Observe storage lifetimes without retaining tensor allocations or counting permanent targets."""

    def __init__(self, device: torch.device, permanent: Iterable[torch.Tensor] = ()) -> None:
        """Keep only permanent identities, weak transient references and per-component byte peaks."""
        super().__init__()
        self.device = device
        self._permanent = {
            storage._cdata for tensor in permanent if (storage := _allocated_storage(tensor, device)) is not None
        }
        self._live: dict[str, dict[int, tuple[StorageWeakRef, int]]] = {}
        self._component: str | None = None
        self.peaks: dict[str, int] = {}

    def _observe(self, values: object) -> None:
        """Deduplicate backing capacities and prune allocations released since the previous operation."""
        component = self._component
        assert component is not None
        live = self._live.setdefault(component, {})
        for identity, (reference, _) in tuple(live.items()):
            if reference.expired():
                del live[identity]
        for tensor in tree_flatten(values)[0]:
            if not isinstance(tensor, torch.Tensor):
                continue
            storage = _allocated_storage(tensor, self.device)
            if storage is None or storage._cdata in self._permanent:
                continue
            identity, size = storage._cdata, storage.nbytes()
            reference = live[identity][0] if identity in live else StorageWeakRef(storage)
            live[identity] = (reference, size)
        self.peaks[component] = max(self.peaks[component], sum(size for _, size in live.values()))

    @contextmanager
    def scope(self, component: str, values: object = ()) -> Iterator[None]:
        """Attribute actual inputs and nested tensor operations to one quantized component."""
        previous = self._component
        self._component = component
        self.peaks.setdefault(component, 0)
        token = _ACTIVE.set(self)
        try:
            with self:
                self._observe(values)
                yield
        finally:
            _ACTIVE.reset(token)
            self._component = previous

    def __torch_dispatch__(self, func: Any, types: Any, args: tuple = (), kwargs: dict | None = None) -> Any:
        """Measure actual input/output storage lifetimes around the ordinary operation."""
        kwargs = kwargs or {}
        self._observe((args, kwargs))
        result = func(*args, **kwargs)
        self._observe(result)
        return result


@contextmanager
def resume_materialization() -> Iterator[None]:
    """Resume only transient observation while a lazy tensor materializes beneath dispatch."""
    observer = _ACTIVE.get()
    if observer is None:
        yield
    else:
        with observer:
            yield

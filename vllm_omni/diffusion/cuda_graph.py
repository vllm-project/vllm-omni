# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CUDA-graph replay of fixed-shape keyword-only forwards.

Written for TaoMate-H3's audio teacher, which runs nine short, launch-bound
DiT forwards per five-second request; replaying a captured graph removes the
Python launch path. ``XPUGraphedForward`` (``xpu_graph.py``) derives from this
class and overrides only the device hooks below; pick the class for the
current platform with ``current_omni_platform.get_graphed_forward_cls()``.

``GraphedForward`` wraps a keyword-only ``forward``. Calls are keyed
by the *structure* of their kwargs (tensor shapes/dtypes and every non-tensor
value); the first call of a key captures a graph on static copies of the
tensors and later calls copy the live tensors into those buffers and replay.
Values that only change per request (prompt embeddings, RoPE table, row
positions) are therefore ordinary inputs and never force a re-capture; only
a new document *shape* does (a prompt with another token count, the first
request's longer audio, a reference tail present or not).

Graph capture forbids host synchronization inside the captured region, so the
wrapper (a) enters the caller's ``capture_context`` around the capture
forwards and around eager forwards inside an outer capture (TaoMate uses it
to bypass its host-keyed AdaLN projection cache),
and (b) validates the very first capture with
``torch.cuda.set_sync_debug_mode("error")`` before capturing, so a
synchronizing operator fails loudly on every rank at the same program point
instead of leaving peers waiting in a collective. Any failure disables the
wrapper for the rest of the process (agreed across the sequence-parallel
group when one is given) and the caller falls back to eager execution.
"""

from __future__ import annotations

import dataclasses
import traceback
from collections import OrderedDict
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from vllm.logger import init_logger

from vllm_omni.platforms import current_omni_platform

logger = init_logger(__name__)

_PRIMITIVES = (int, float, bool, str, bytes, type(None))


def kwargs_signature(value: Any) -> Any:
    """A hashable description of ``value`` in which tensors count by shape and dtype only."""
    if isinstance(value, torch.Tensor):
        return ("tensor", tuple(value.shape), str(value.dtype), value.device.type)
    if isinstance(value, dict):
        return ("dict", tuple((str(key), kwargs_signature(value[key])) for key in sorted(value, key=str)))
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, tuple(kwargs_signature(item) for item in value))
    if isinstance(value, _PRIMITIVES):
        return ("value", type(value).__name__, value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return (
            type(value).__qualname__,
            tuple((field.name, kwargs_signature(getattr(value, field.name))) for field in dataclasses.fields(value)),
        )
    return ("repr", type(value).__qualname__, repr(value))


def _holds_tensor(value: Any) -> bool:
    if isinstance(value, torch.Tensor):
        return True
    if isinstance(value, dict):
        return any(_holds_tensor(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_holds_tensor(item) for item in value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return any(_holds_tensor(getattr(value, field.name)) for field in dataclasses.fields(value))
    return False


def clone_static(value: Any) -> Any:
    """Deep-copy the tensors of a kwargs tree into fresh contiguous buffers.

    Tensors are reached through dicts, lists and tuples only. Any other object
    (a layout dataclass, a device, a dtype) is passed through unchanged and
    must not hold a tensor: it would keep its capture-time address without
    being refreshed on replay, so such objects are rejected.
    """
    if isinstance(value, torch.Tensor):
        return value.detach().clone(memory_format=torch.contiguous_format)
    if isinstance(value, dict):
        return {key: clone_static(item) for key, item in value.items()}
    if isinstance(value, tuple):
        items = tuple(clone_static(item) for item in value)
        cls = type(value)
        if isinstance(getattr(cls, "_fields", None), tuple) and hasattr(cls, "_make"):
            return cls._make(items)
        return items
    if isinstance(value, list):
        return [clone_static(item) for item in value]
    if isinstance(value, (*_PRIMITIVES, torch.device, torch.dtype, torch.Size)):
        return value
    if dataclasses.is_dataclass(value) and not isinstance(value, type) and not _holds_tensor(value):
        return value
    raise TypeError(
        "graph kwargs may hold tensors inside dicts, lists and tuples, primitives, torch.device/dtype/Size and "
        f"tensor-free dataclasses only, got {type(value)!r}"
    )


def copy_into(static: Any, current: Any) -> int:
    """Copy the tensors of ``current`` into the matching buffers of ``static``.

    Returns the number of tensors copied. The trees must share one signature.
    """
    if isinstance(static, torch.Tensor):
        if not isinstance(current, torch.Tensor) or static.shape != current.shape or static.dtype != current.dtype:
            raise ValueError("graph input differs in shape or dtype from the captured buffer")
        if static.data_ptr() != current.data_ptr() or static.stride() != current.stride():
            static.copy_(current)
        return 1
    if isinstance(static, dict):
        if not isinstance(current, dict) or static.keys() != current.keys():
            raise ValueError("graph input keys differ from the captured kwargs")
        return sum(copy_into(static[key], current[key]) for key in static)
    if isinstance(static, (list, tuple)):
        if not isinstance(current, (list, tuple)) or len(static) != len(current):
            raise ValueError("graph input sequence differs from the captured kwargs")
        return sum(copy_into(s, c) for s, c in zip(static, current, strict=True))
    return 0


@dataclass
class _Entry:
    graphs: tuple[Any, ...]
    static_kwargs: dict[str, Any]
    outputs: Any
    # Intermediate tensors handed from one piecewise segment graph to the next.
    # Keeping them alive guarantees their addresses inside the shared graph
    # pool are never freed or reused while the segment graphs stay resident.
    intermediates: tuple[Any, ...] = ()
    # Objects whose tensors the captured kernels read by address although
    # they are not among the kwargs (for example an embedding plan installed
    # through a context variable). The entry owns a reference so the memory
    # cannot be freed and reused while the graph is resident.
    keep_alive: tuple[Any, ...] = ()
    # Pinned entries (captured up front for a configured shape range) are
    # never evicted by later, unpinned shapes.
    pinned: bool = False

    @property
    def graph(self) -> Any:
        return self.graphs[0]


@contextmanager
def _sync_debug_mode(mode: str) -> Iterator[None]:
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode(mode)
    try:
        yield
    finally:
        torch.cuda.set_sync_debug_mode(previous)


class GraphedForward:
    """Capture-and-replay wrapper around a keyword-only callable or ``nn.Module`` forward.

    The device-specific steps are the hooks ``_graphs_supported``,
    ``_warmup_stream`` and ``_capture_graph`` (plus ``_sync_probe``); a
    platform subclass overrides those and inherits keying, static buffers,
    replay, LRU eviction and rank agreement.
    """

    # Used in log messages.
    graph_kind = "CUDA"
    # Validate the first capture with torch.cuda.set_sync_debug_mode("error").
    _sync_probe = True

    def __init__(
        self,
        module: nn.Module | Callable[..., Any],
        *,
        device: torch.device,
        max_entries: int = 16,
        warmup_iters: int = 2,
        group: torch.distributed.ProcessGroup | None = None,
        name: str = "taomate_h3",
        enabled: bool = True,
        capture_context: Callable[[], AbstractContextManager] | None = None,
        segments: Sequence[Callable[..., Any]] | None = None,
        between_segments: Callable[[], None] | None = None,
    ) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be at least 1")
        if segments is not None and len(segments) == 0:
            raise ValueError("segments must be non-empty when provided")
        self.module = module
        self.device = torch.device(device)
        self.max_entries = int(max_entries)
        self.warmup_iters = int(warmup_iters)
        self.group = group
        self.name = name
        # Entered around the probe, warm-up and capture forwards.
        self.capture_context = capture_context or nullcontext
        self.segments: tuple[Callable[..., Any], ...] | None = tuple(segments) if segments is not None else None
        self.between_segments = between_segments
        self.enabled = bool(enabled) and self._graphs_supported()
        self._entries: OrderedDict[Any, _Entry] = OrderedDict()
        self._pool: Any = None
        self._probe_pending = self._sync_probe
        self._pinned_overflow_warned = False
        self.captures = 0
        self.replays = 0
        self.evictions = 0
        self.eager_calls = 0

    # -- public --------------------------------------------------------------

    def __call__(
        self, *, variant: Any = None, keep_alive: tuple[Any, ...] = (), pin: bool = False, **kwargs: Any
    ) -> Any:
        """Run ``module(**kwargs)``, by replay when a graph of this shape exists.

        ``variant`` distinguishes module states the kwargs do not show (for
        example whether the LoRA hooks are enabled, or which embedding plan is
        installed); ``keep_alive`` holds every object outside ``kwargs`` whose
        tensors the forward reads, so a resident graph keeps them allocated;
        ``pin`` exempts a newly captured graph from LRU eviction. Returned
        tensors are clones, so the caller may hold them across the next call.
        """
        if current_omni_platform.is_graph_capturing():
            # An outer capture records these kernels anyway; it forbids host
            # syncs just like our own capture does.
            self.eager_calls += 1
            with self.capture_context():
                return self.module(**kwargs)
        if not self.enabled:
            self.eager_calls += 1
            return self.module(**kwargs)
        key = (kwargs_signature(variant), kwargs_signature(kwargs))
        entry = self._entries.get(key)
        if entry is None:
            entry = self._capture(key, kwargs, keep_alive, variant, pin=pin)
            if entry is None:
                self.eager_calls += 1
                return self.module(**kwargs)
        else:
            entry.pinned = entry.pinned or pin
            copy_into(entry.static_kwargs, kwargs)
            self._entries.move_to_end(key)
        for graph in entry.graphs:
            graph.replay()
            if self.between_segments is not None:
                self.between_segments()
        self.replays += 1
        return _clone_outputs(entry.outputs)

    def has_variant(self, variant: Any) -> bool:
        """Whether at least one resident graph entry matches *variant*."""
        if not self.enabled:
            return True
        sig = kwargs_signature(variant)
        return any(key[0] == sig for key in self._entries)

    def count_variant(self, variant: Any) -> int:
        """Number of resident graph entries matching *variant*."""
        sig = kwargs_signature(variant)
        return sum(1 for key in self._entries if key[0] == sig)

    @property
    def num_graphs(self) -> int:
        return len(self._entries)

    def stats(self) -> dict[str, int]:
        return {
            "graphs": len(self._entries),
            "pinned": sum(1 for entry in self._entries.values() if entry.pinned),
            "captures": self.captures,
            "replays": self.replays,
            "evictions": self.evictions,
            "eager_calls": self.eager_calls,
        }

    def clear(self) -> None:
        """Release captured graphs before their external weight buffers are freed."""
        self._entries.clear()

    def disable(self, reason: str) -> None:
        if self.enabled:
            logger.warning("%s %s graphs disabled: %s", self.name, self.graph_kind, reason)
        self.enabled = False
        self.clear()

    # -- capture -------------------------------------------------------------

    def _run_eager_for_capture(self, static: dict[str, Any]) -> Any:
        if self.segments is None:
            return self.module(**static)
        state = self.segments[0](**static)
        for seg in self.segments[1:]:
            state = seg(state, **static)
        return state

    def _capture_segments(self, static: dict[str, Any]) -> tuple[tuple[Any, ...], tuple[Any, ...], Any]:
        assert self.segments is not None
        graphs: list[Any] = []
        intermediates: list[Any] = []
        state: Any = None
        with self._capture_stream():
            for i, seg in enumerate(self.segments):
                if i == 0:
                    graph, state = self._capture_graph(lambda _seg=seg: _seg(**static))
                else:
                    prev = state
                    graph, state = self._capture_graph(lambda _seg=seg, _prev=prev: _seg(_prev, **static))
                graphs.append(graph)
                if i + 1 < len(self.segments):
                    intermediates.append(state)
        return tuple(graphs), tuple(intermediates), state

    def _capture(
        self,
        key: Any,
        kwargs: dict[str, Any],
        keep_alive: tuple[Any, ...] = (),
        variant: Any = None,
        *,
        pin: bool = False,
    ) -> _Entry | None:
        failure: str | None = None
        static: dict[str, Any] = {}
        graphs: tuple[Any, ...] = ()
        intermediates: tuple[Any, ...] = ()
        outputs: Any = None
        try:
            static = clone_static(kwargs)
            with self.capture_context():
                if self._probe_pending:
                    # A synchronizing operator raises here on every rank at
                    # the same point, before any capture starts.
                    with _sync_debug_mode("error"):
                        self._run_eager_for_capture(static)
                    self._probe_pending = False
                # The first capture warms lazy kernel/library state for the
                # whole process; later shapes need a single warm forward.
                warmups = self.warmup_iters if self.captures == 0 else min(self.warmup_iters, 1)
                with self._warmup_stream():
                    for _ in range(warmups):
                        self._run_eager_for_capture(static)
                if self.segments is None:
                    graph, outputs = self._capture_graph(lambda: self.module(**static))
                    graphs = (graph,)
                else:
                    graphs, intermediates, outputs = self._capture_segments(static)
        except Exception as exc:  # noqa: BLE001 - any capture failure means eager from now on
            failure = f"{type(exc).__name__}: {exc}"
            logger.warning("%s %s graph capture failed:\n%s", self.name, self.graph_kind, traceback.format_exc())
        ok = self._agree(failure is None)
        if not ok:
            del graphs, intermediates, outputs, static
            self.disable(failure or "a peer rank failed to capture")
            return None
        if len(self._entries) >= self.max_entries:
            victim = next((k for k, e in self._entries.items() if not e.pinned), None)
            if victim is None:
                if not self._pinned_overflow_warned:
                    self._pinned_overflow_warned = True
                    logger.warning(
                        "%s: all %d resident %s graphs are pinned; growing past max_entries",
                        self.name,
                        len(self._entries),
                        self.graph_kind,
                    )
            else:
                del self._entries[victim]
                self.evictions += 1
        entry = _Entry(
            graphs=graphs,
            static_kwargs=static,
            outputs=outputs,
            intermediates=intermediates,
            keep_alive=tuple(keep_alive),
            pinned=pin,
        )
        self._entries[key] = entry
        self.captures += 1
        logger.info(
            "%s %s graph captured for %s (%d resident)", self.name, self.graph_kind, variant, len(self._entries)
        )
        return entry

    # -- device hooks --------------------------------------------------------

    def _graphs_supported(self) -> bool:
        return self.device.type == "cuda"

    @contextmanager
    def _warmup_stream(self) -> Iterator[None]:
        """Run the warm-up forwards on a non-default stream, ordered after current work."""
        current = torch.cuda.current_stream(self.device)
        if current != torch.cuda.default_stream(self.device):
            yield
            return
        side = torch.cuda.Stream(device=self.device)
        side.wait_stream(current)
        with torch.cuda.stream(side):
            yield
        current.wait_stream(side)

    @contextmanager
    def _capture_stream(self) -> Iterator[None]:
        """Keep all piecewise segment captures on one non-default CUDA stream."""
        if self.device.type != "cuda":
            yield
            return
        current = torch.cuda.current_stream(self.device)
        if current != torch.cuda.default_stream(self.device):
            yield
            return
        side = torch.cuda.Stream(device=self.device)
        side.wait_stream(current)
        with torch.cuda.stream(side):
            yield
        current.wait_stream(side)

    def _capture_graph(self, body: Callable[[], Any]) -> tuple[Any, Any]:
        """Capture ``body`` into a graph; return the graph and the outputs it writes."""
        graph = torch.cuda.CUDAGraph()
        current = torch.cuda.current_stream(self.device)
        if current == torch.cuda.default_stream(self.device):
            with torch.cuda.graph(graph, pool=self._pool):
                outputs = body()
        else:
            with torch.cuda.graph(graph, pool=self._pool, stream=current):
                outputs = body()
        if self._pool is None:
            self._pool = graph.pool()
        return graph, outputs

    def _agree(self, ok: bool) -> bool:
        group = self.group
        if group is None or torch.distributed.get_world_size(group) <= 1:
            return ok
        flag = torch.tensor([1 if ok else 0], dtype=torch.int32, device=self.device)
        torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN, group=group)
        return bool(int(flag.item()))


def _clone_outputs(outputs: Any) -> Any:
    if isinstance(outputs, torch.Tensor):
        return outputs.clone()
    if isinstance(outputs, tuple):
        items = tuple(_clone_outputs(item) for item in outputs)
        cls = type(outputs)
        if isinstance(getattr(cls, "_fields", None), tuple) and hasattr(cls, "_make"):
            return cls._make(items)
        return items
    if isinstance(outputs, list):
        return [_clone_outputs(item) for item in outputs]
    if isinstance(outputs, dict):
        return {key: _clone_outputs(item) for key, item in outputs.items()}
    return outputs


__all__ = ["GraphedForward", "clone_static", "copy_into", "kwargs_signature"]

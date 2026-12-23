# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Per-stage device-event timers for MAGI-2 attention and VAE phases.

Kept independent from ``mindiesd`` so importing this module never pulls in the
MindIE-SD stack.  Recorded events are aggregated once per request in
``Magi2Pipeline._evaluate_preview``; ``MAGI2_STAGE_TIMING=0`` disables it.
"""

from __future__ import annotations

import functools
import os

import torch

_ENV_NAME = "MAGI2_STAGE_TIMING"
_FALSE_VALUES = frozenset({"0", "false", "off", "no"})
_PAIRS: dict[str, list[tuple[object, object]]] = {}
_FREE_EVENTS: list[object] = []
_DEVICE_MODULE: object | None = None
_DEVICE_PROBED = False


def phase_timing_enabled() -> bool:
    raw = os.environ.get(_ENV_NAME)
    if raw is None or not str(raw).strip():
        return True
    return str(raw).strip().lower() not in _FALSE_VALUES


def _event_device() -> object | None:
    global _DEVICE_MODULE, _DEVICE_PROBED
    if not _DEVICE_PROBED:
        _DEVICE_PROBED = True
        module = None
        for name in ("npu", "cuda"):
            backend = getattr(torch, name, None)
            if backend is None:
                continue
            try:
                if backend.is_available():
                    module = backend
                    break
            except Exception:
                continue
        _DEVICE_MODULE = module
    return _DEVICE_MODULE


def _take_event(device: object) -> object:
    if _FREE_EVENTS:
        return _FREE_EVENTS.pop()
    return device.Event(enable_timing=True)  # type: ignore[attr-defined]


class _PhaseScope:
    __slots__ = ("name", "_device", "_start")

    def __init__(self, name: str) -> None:
        self.name = name
        self._device: object | None = None
        self._start: object | None = None

    def __enter__(self) -> _PhaseScope:
        if phase_timing_enabled():
            device = _event_device()
            if device is not None:
                try:
                    start = _take_event(device)
                    start.record()  # type: ignore[attr-defined]
                except Exception:
                    start = None
                if start is not None:
                    self._device = device
                    self._start = start
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if self._start is not None and self._device is not None:
            try:
                end = _take_event(self._device)
                end.record()  # type: ignore[attr-defined]
                _PAIRS.setdefault(self.name, []).append((self._start, end))
            except Exception:
                pass
            self._start = None
        return False


def phase_timer(name: str) -> _PhaseScope:
    """Context manager recording one ``name`` phase on the current device stream."""
    return _PhaseScope(name)


def timed_phase(name: str):
    """Decorator recording one ``name`` phase around a callable."""

    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            if not phase_timing_enabled():
                return fn(*args, **kwargs)
            with _PhaseScope(name):
                return fn(*args, **kwargs)

        return wrapper

    return decorator


def _release_events(pairs: list[tuple[object, object]]) -> None:
    for start, end in pairs:
        _FREE_EVENTS.append(start)
        _FREE_EVENTS.append(end)


def reset_phases() -> None:
    """Drop all recorded phases without reading them."""
    for pairs in _PAIRS.values():
        _release_events(pairs)
    _PAIRS.clear()


def collect_phases() -> dict[str, tuple[float, int]]:
    """Synchronize once and return ``{phase: (total_seconds, call_count)}``."""
    if _PAIRS and _DEVICE_MODULE is not None:
        try:
            _DEVICE_MODULE.synchronize()  # type: ignore[attr-defined]
        except Exception:
            pass
    result: dict[str, tuple[float, int]] = {}
    for name, pairs in _PAIRS.items():
        total_ms = 0.0
        count = 0
        for start, end in pairs:
            try:
                total_ms += float(start.elapsed_time(end))  # type: ignore[attr-defined]
                count += 1
            except Exception:
                pass
        result[name] = (total_ms / 1000.0, count)
        _release_events(pairs)
    _PAIRS.clear()
    return result


__all__ = [
    "collect_phases",
    "phase_timer",
    "phase_timing_enabled",
    "reset_phases",
    "timed_phase",
]

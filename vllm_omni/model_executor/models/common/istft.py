# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Shared host-sync-free ISTFT overlap-add with bounded envelope caching."""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TypeVar

import torch
import torch.nn.functional as F

_MAX_ENVELOPE_CACHE = 64
_MAX_WINDOW_CACHE = 64
_DEFAULT_MIN_ENVELOPE = 1e-11


@dataclass(slots=True)
class _WindowCacheEntry:
    """Cached window tensor paired with CUDA producer stream and readiness event."""

    window: torch.Tensor
    producer_stream: torch.cuda.Stream | None = None
    ready_event: torch.cuda.Event | None = None


@dataclass(slots=True)
class EnvelopeCacheEntry:
    """Cached overlap-add envelope paired with window identity and NOLA state."""

    envelope: torch.Tensor
    window: torch.Tensor | None
    window_version: int | None
    nola_checked: bool
    producer_stream: torch.cuda.Stream | None = None
    ready_event: torch.cuda.Event | None = None


_K = TypeVar("_K")
_V = TypeVar("_V")

_WINDOW_CACHE: OrderedDict[tuple[int, object, torch.device, torch.dtype], _WindowCacheEntry] = OrderedDict()
_WINDOW_CACHE_LOCK = threading.Lock()
_SHARED_ENVELOPE_CACHE: OrderedDict[tuple, EnvelopeCacheEntry] = OrderedDict()
_ENVELOPE_CACHE_LOCK = threading.Lock()
_CAPTURE_STATE = threading.local()


def _cache_get(cache: OrderedDict[_K, _V] | dict[_K, _V], key: _K) -> _V | None:
    value = cache.get(key)
    if value is not None:
        if isinstance(cache, OrderedDict):
            cache.move_to_end(key)
        else:
            cache[key] = cache.pop(key)
    return value


def _cache_put(cache: OrderedDict[_K, _V] | dict[_K, _V], key: _K, value: _V, max_size: int) -> None:
    if isinstance(cache, OrderedDict):
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > max_size:
            cache.popitem(last=False)
    else:
        if key in cache:
            cache.pop(key)
        cache[key] = value
        while len(cache) > max_size:
            cache.pop(next(iter(cache)))


def _tensor_version(tensor: torch.Tensor) -> int | None:
    return None if tensor.is_inference() else tensor._version


def _is_stream_capturing(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.is_current_stream_capturing()


def _record_cuda_ready(
    device: torch.device,
    *,
    already_synced: bool = False,
) -> tuple[torch.cuda.Stream | None, torch.cuda.Event | None]:
    if device.type != "cuda":
        return None, None
    stream = torch.cuda.current_stream(device)
    if already_synced:
        return stream, None
    event = torch.cuda.Event()
    event.record(stream)
    return stream, event


def _ensure_cuda_tensor_ready(
    tensor: torch.Tensor,
    producer_stream: torch.cuda.Stream | None,
    ready_event: torch.cuda.Event | None,
    *,
    capturing: bool,
) -> bool:
    """Ensure ``tensor`` is initialized before reading on the current CUDA stream.

    Returns ``True`` when ``ready_event`` was observed as completed so the
    caller can clear it under the cache lock. During CUDA Graph capture,
    ``cudaEventQuery`` and external ``cudaStreamWaitEvent`` calls are forbidden
    by CUDA; callers warm up before entering capture so cached tensors are
    already initialized.
    """
    device = tensor.device
    if device.type != "cuda" or capturing:
        return False
    current_stream = torch.cuda.current_stream(device)
    if producer_stream is not None and current_stream == producer_stream:
        return False
    event_completed = False
    if ready_event is not None:
        if ready_event.query():
            event_completed = True
        else:
            current_stream.wait_event(ready_event)
    tensor.record_stream(current_stream)
    return event_completed


def _record_captured_tensors(
    envelope: torch.Tensor,
    effective_window: torch.Tensor,
    window: torch.Tensor,
) -> None:
    capture_stack: list[list[torch.Tensor]] | None = getattr(_CAPTURE_STATE, "stack", None)
    if not capture_stack:
        return
    for bucket in capture_stack:
        bucket.append(envelope)
        bucket.append(effective_window)
        if window is not effective_window:
            bucket.append(window)


@contextmanager
def retain_istft_tensors() -> Iterator[list[torch.Tensor]]:
    """Collect ISTFT tensors (envelopes and windows) touched during a CUDA Graph capture.

    Callers capturing CUDA Graphs should retain the yielded list for the
    lifetime of the captured graph so eager LRU eviction cannot free either
    the envelope or cached window storage while the graph still references
    their device addresses.
    """
    stack: list[list[torch.Tensor]] | None = getattr(_CAPTURE_STATE, "stack", None)
    if stack is None:
        stack = []
        _CAPTURE_STATE.stack = stack
    retained: list[torch.Tensor] = []
    stack.append(retained)
    try:
        yield retained
    finally:
        stack.pop()


def get_cached_window(
    win_length: int,
    window_fn: Callable[..., torch.Tensor],
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return a cached window tensor so stateless callers do not rebuild it per step."""
    if win_length <= 0:
        raise ValueError(f"win_length must be > 0, got {win_length}")
    key = (win_length, window_fn, device, dtype)
    capturing = _is_stream_capturing(device)
    with _WINDOW_CACHE_LOCK:
        entry = _cache_get(_WINDOW_CACHE, key)
        cached_window = entry.window if entry is not None else None
        producer_stream = entry.producer_stream if entry is not None else None
        ready_event = entry.ready_event if entry is not None else None
    if entry is not None and cached_window is not None:
        if _ensure_cuda_tensor_ready(cached_window, producer_stream, ready_event, capturing=capturing):
            with _WINDOW_CACHE_LOCK:
                entry.ready_event = None
        return cached_window

    window = window_fn(win_length, dtype=dtype, device=device)
    if not capturing:
        new_stream, new_event = _record_cuda_ready(window.device)
        new_entry = _WindowCacheEntry(
            window=window,
            producer_stream=new_stream,
            ready_event=new_event,
        )
        with _WINDOW_CACHE_LOCK:
            existing = _cache_get(_WINDOW_CACHE, key)
            if existing is None:
                _cache_put(_WINDOW_CACHE, key, new_entry, _MAX_WINDOW_CACHE)
                return window
            existing_window = existing.window
            existing_stream = existing.producer_stream
            existing_event = existing.ready_event
        if _ensure_cuda_tensor_ready(existing_window, existing_stream, existing_event, capturing=False):
            with _WINDOW_CACHE_LOCK:
                existing.ready_event = None
        return existing_window
    return window


def _validate_istft_params(
    window: torch.Tensor,
    n_fft: int,
    hop_length: int,
    n_frames: int,
    *,
    win_length: int | None,
    padding: str,
    length: int | None,
) -> int:
    if n_fft <= 0:
        raise ValueError(f"n_fft must be > 0, got {n_fft}")
    if hop_length <= 0:
        raise ValueError(f"hop_length must be > 0, got {hop_length}")
    if n_frames <= 0:
        raise ValueError(f"n_frames must be > 0, got {n_frames}")
    win_len = n_fft if win_length is None else win_length
    if win_len <= 0 or win_len > n_fft:
        raise ValueError(f"win_length must be in (0, n_fft], got win_length={win_len}, n_fft={n_fft}")
    if hop_length > win_len:
        raise ValueError(f"hop_length ({hop_length}) must be <= win_length ({win_len})")
    if window.ndim != 1:
        raise ValueError(f"window must be 1D, got {window.ndim}D tensor of shape {tuple(window.shape)}")
    if window.shape[0] != win_len:
        raise ValueError(f"window length ({window.shape[0]}) must equal win_length ({win_len})")
    if padding not in ("center", "same"):
        raise ValueError(f"Unsupported padding {padding!r}; expected 'center' or 'same'.")
    if padding == "same":
        if win_len != n_fft:
            raise ValueError(f"padding='same' requires win_length == n_fft, got {win_len} vs {n_fft}")
        if length is not None:
            raise ValueError("length is only supported with padding='center'")
    elif length is not None and length < 0:
        raise ValueError(f"length must be >= 0, got {length}")
    return win_len


def _pad_window_to_n_fft(window: torch.Tensor, n_fft: int) -> torch.Tensor:
    win_len = window.shape[0]
    if win_len == n_fft:
        return window
    left = (n_fft - win_len) // 2
    right = n_fft - win_len - left
    return F.pad(window, (left, right))


def _trim_bounds(
    n_fft: int,
    hop_length: int,
    win_length: int,
    n_frames: int,
    padding: str,
    length: int | None,
) -> tuple[int, int, int, int]:
    """Return ``(expected_len, start, end, pad_right)`` for overlap-add output."""
    if padding == "center":
        expected_len = n_fft + hop_length * (n_frames - 1)
        start = n_fft // 2
        avail = expected_len - start
        if length is None:
            return expected_len, start, avail, 0
        keep = min(length, avail)
        return expected_len, start, start + keep, max(0, length - avail)
    expected_len = win_length + hop_length * (n_frames - 1)
    pad = (win_length - hop_length) // 2
    return expected_len, pad, expected_len - pad, 0


def _validate_nola(envelope: torch.Tensor, min_envelope: float = _DEFAULT_MIN_ENVELOPE) -> None:
    if not bool((envelope > min_envelope).all()):
        raise RuntimeError("ISTFT window envelope underflowed; NOLA condition not met.")


def _compute_envelope_from_effective_window(
    effective_window: torch.Tensor,
    *,
    n_fft: int,
    hop_length: int,
    n_frames: int,
    win_len: int,
    padding: str,
    length: int | None,
    check_nola: bool,
    min_envelope: float = _DEFAULT_MIN_ENVELOPE,
) -> torch.Tensor:
    frame_width = n_fft if padding == "center" else win_len
    expected_len, start, end, _ = _trim_bounds(n_fft, hop_length, win_len, n_frames, padding, length)
    if padding == "same" and effective_window.dtype == torch.bfloat16:
        # Preserve bitwise BF16 accumulation order of F.fold on cache misses.
        window_sq = effective_window.square().expand(1, n_frames, -1).transpose(1, 2)
        envelope = F.fold(
            window_sq,
            output_size=(1, expected_len),
            kernel_size=(1, frame_width),
            stride=(1, hop_length),
        )[:, 0, 0, start:end]
    else:
        squared = effective_window.pow(2).expand(1, n_frames, frame_width)
        envelope = torch.ops.aten.unfold_backward(squared, [1, expected_len], 1, frame_width, hop_length)
        envelope = envelope[:, start:end]
    if check_nola:
        _validate_nola(envelope, min_envelope=min_envelope)
    return envelope


def compute_istft_envelope(
    window: torch.Tensor,
    n_fft: int,
    hop_length: int,
    n_frames: int,
    *,
    padding: str = "center",
    win_length: int | None = None,
    length: int | None = None,
    check_nola: bool = True,
    min_envelope: float = _DEFAULT_MIN_ENVELOPE,
) -> torch.Tensor:
    """Compute the overlap-add window envelope once for a given shape.

    Performing NOLA validation here keeps steady-state ISTFT calls free of
    device-to-host synchronization.
    """
    win_len = _validate_istft_params(
        window,
        n_fft,
        hop_length,
        n_frames,
        win_length=win_length,
        padding=padding,
        length=length,
    )
    effective_window = _pad_window_to_n_fft(window, n_fft) if padding == "center" else window
    return _compute_envelope_from_effective_window(
        effective_window,
        n_fft=n_fft,
        hop_length=hop_length,
        n_frames=n_frames,
        win_len=win_len,
        padding=padding,
        length=length,
        check_nola=check_nola,
        min_envelope=min_envelope,
    )


def _get_or_compute_envelope(
    window: torch.Tensor,
    effective_window: torch.Tensor,
    *,
    n_frames: int,
    n_fft: int,
    hop_length: int,
    win_length: int,
    padding: str,
    length: int | None,
    check_nola: bool,
    envelopes: OrderedDict[tuple, EnvelopeCacheEntry] | dict[tuple, EnvelopeCacheEntry] | None,
    cache_by_window_ptr: bool,
    window_cache_key: object | None,
) -> torch.Tensor:
    if not cache_by_window_ptr and window_cache_key is None:
        return _compute_envelope_from_effective_window(
            effective_window,
            n_fft=n_fft,
            hop_length=hop_length,
            n_frames=n_frames,
            win_len=win_length,
            padding=padding,
            length=length,
            check_nola=check_nola,
        )

    cache = _SHARED_ENVELOPE_CACHE if envelopes is None else envelopes
    window_key: object = ("ptr", window.data_ptr()) if cache_by_window_ptr else ("key", window_cache_key)
    key = (
        n_frames,
        n_fft,
        hop_length,
        win_length,
        padding,
        length,
        effective_window.device,
        effective_window.dtype,
        window_key,
    )
    window_version = _tensor_version(window) if cache_by_window_ptr else None
    capturing = _is_stream_capturing(effective_window.device)
    with _ENVELOPE_CACHE_LOCK:
        entry = _cache_get(cache, key)
        if entry is not None and cache_by_window_ptr:
            if entry.window is not window or entry.window_version != window_version:
                entry = None
        if entry is not None:
            cached_envelope = entry.envelope
            producer_stream = entry.producer_stream
            ready_event = entry.ready_event
            need_nola_check = check_nola and not entry.nola_checked
        else:
            cached_envelope = None
            producer_stream = None
            ready_event = None
            need_nola_check = False

    if entry is not None and cached_envelope is not None:
        if _ensure_cuda_tensor_ready(cached_envelope, producer_stream, ready_event, capturing=capturing):
            with _ENVELOPE_CACHE_LOCK:
                entry.ready_event = None
        if need_nola_check:
            _validate_nola(cached_envelope)
            with _ENVELOPE_CACHE_LOCK:
                entry.nola_checked = True
                entry.ready_event = None
        return cached_envelope

    envelope = _compute_envelope_from_effective_window(
        effective_window,
        n_fft=n_fft,
        hop_length=hop_length,
        n_frames=n_frames,
        win_len=win_length,
        padding=padding,
        length=length,
        check_nola=check_nola,
    )
    if not capturing:
        new_stream, new_event = _record_cuda_ready(envelope.device, already_synced=check_nola)
        new_entry = EnvelopeCacheEntry(
            envelope=envelope,
            window=window if cache_by_window_ptr else None,
            window_version=window_version,
            nola_checked=check_nola,
            producer_stream=new_stream,
            ready_event=new_event,
        )
        existing_to_reuse: EnvelopeCacheEntry | None = None
        existing_envelope: torch.Tensor | None = None
        existing_stream: torch.cuda.Stream | None = None
        existing_event: torch.cuda.Event | None = None
        with _ENVELOPE_CACHE_LOCK:
            existing = _cache_get(cache, key)
            if (
                existing is not None
                and (
                    not cache_by_window_ptr or (existing.window is window and existing.window_version == window_version)
                )
                and (existing.nola_checked or not check_nola)
            ):
                existing_to_reuse = existing
                existing_envelope = existing.envelope
                existing_stream = existing.producer_stream
                existing_event = existing.ready_event
            else:
                _cache_put(cache, key, new_entry, _MAX_ENVELOPE_CACHE)
        if existing_to_reuse is not None and existing_envelope is not None:
            if _ensure_cuda_tensor_ready(existing_envelope, existing_stream, existing_event, capturing=False):
                with _ENVELOPE_CACHE_LOCK:
                    existing_to_reuse.ready_event = None
            return existing_envelope
    return envelope


def overlap_add_istft(
    spec: torch.Tensor,
    n_fft: int,
    hop_length: int,
    window: torch.Tensor,
    *,
    win_length: int | None = None,
    padding: str = "center",
    length: int | None = None,
    constrain_value_range: bool = False,
    check_nola: bool = True,
    envelopes: OrderedDict[tuple, EnvelopeCacheEntry] | dict[tuple, EnvelopeCacheEntry] | None = None,
    cache_by_window_ptr: bool = True,
    window_cache_key: object | None = None,
) -> torch.Tensor:
    """Compute one-sided unnormalized overlap-add ISTFT with cached envelopes.

    Supports both ``padding='center'`` (matching ``torch.istft(..., center=True,
    onesided=True)``) and ``padding='same'`` (matching neural-vocoder
    ``F.fold`` overlap-add).

    Performance guarantee: NOLA validation (``check_nola=True``) can
    synchronize CUDA on the first checked call for a shape/window, including
    when hitting a previously unchecked cache entry; once a validated envelope
    is cached, subsequent calls reuse it without device-to-host
    synchronization. In-place window mutations are detected automatically for
    versioned (non-inference-mode) tensors; callers using inference-mode
    windows should replace the tensor or clear their cache on reload. When
    ``cache_by_window_ptr=False`` and ``window_cache_key=None``, envelope
    caching is bypassed so distinct windows never collide.
    """
    if not spec.is_complex():
        raise TypeError(f"Expected complex-valued spectrogram, got dtype {spec.dtype}")
    if spec.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D spectrogram, got shape {tuple(spec.shape)}")
    squeezed = spec.ndim == 2
    spec_3d = spec.unsqueeze(0) if squeezed else spec

    batch, freq_bins, n_frames = spec_3d.shape
    win_len = _validate_istft_params(
        window,
        n_fft,
        hop_length,
        n_frames,
        win_length=win_length,
        padding=padding,
        length=length,
    )
    expected_bins = n_fft // 2 + 1
    if freq_bins != expected_bins:
        raise ValueError(
            f"Expected one-sided spectrogram with {expected_bins} frequency bins for n_fft={n_fft}, got {freq_bins}"
        )
    effective_window = _pad_window_to_n_fft(window, n_fft) if padding == "center" else window
    frame_width = n_fft if padding == "center" else win_len
    expected_len, start, end, pad_right = _trim_bounds(n_fft, hop_length, win_len, n_frames, padding, length)

    envelope = _get_or_compute_envelope(
        window,
        effective_window,
        n_frames=n_frames,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_len,
        padding=padding,
        length=length,
        check_nola=check_nola,
        envelopes=envelopes,
        cache_by_window_ptr=cache_by_window_ptr,
        window_cache_key=window_cache_key,
    )
    _record_captured_tensors(envelope, effective_window, window)

    frames = torch.fft.irfft(spec_3d.transpose(1, 2), n=n_fft, dim=-1, norm="backward")
    if constrain_value_range:
        w = effective_window.view(1, 1, frame_width)
        frames = torch.where(frames >= 0, torch.minimum(frames, w), torch.maximum(frames, -w))
    frames = frames * effective_window.view(1, 1, frame_width)

    signal = torch.ops.aten.unfold_backward(frames, [batch, expected_len], 1, frame_width, hop_length)
    waveform = signal[:, start:end] / envelope
    if pad_right > 0:
        waveform = F.pad(waveform, (0, pad_right))
    return waveform.squeeze(0) if squeezed else waveform


__all__ = [
    "EnvelopeCacheEntry",
    "compute_istft_envelope",
    "get_cached_window",
    "overlap_add_istft",
    "retain_istft_tensors",
]

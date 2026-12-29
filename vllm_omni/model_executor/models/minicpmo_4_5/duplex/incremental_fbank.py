# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Incremental Stage-0 streaming fbank (HF override ``duplex_incremental_fbank``, default off).

The remote ``StreamingMelProcessorExact._extract_full`` recomputes the CPU Whisper log-mel over the whole
streaming buffer (up to its 30 s slide) on every unit. This keeps the ``|STFT|^2`` rows already computed and
recomputes only the right edge (frames whose window reaches new samples or the reflect pad) and, after a slide,
the new left edge. The mel projection, log, dynamic range and scaling still run over the whole buffer with the
original's shapes and memory layout, so the features stay bitwise equal: the mel GEMM is not row independent
(MKL's remainder kernel), and an STFT batch's last frames may take a remainder path, so recomputes start on
``_ALIGN_FRAMES`` boundaries and their last ``_ALIGN_FRAMES`` frames are not kept.
"""

from __future__ import annotations

import copy
import math
import sys
import weakref
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from threading import Lock
from typing import Any

import numpy as np
import torch
from vllm.logger import init_logger

from .duplex_zero_fbank import _has_zero_fbank_layout

logger = init_logger(__name__)

# Recompute start granularity, trailing recompute frames not kept, and the
# left-edge recompute after a slide (>= the 2 frames reading the pad).
_ALIGN_FRAMES = 16
_FEATURE_EXTRACTOR_ATTRS = ("n_fft", "hop_length", "n_samples", "sampling_rate", "mel_filters", "set_spac_log_norm")
_FEATURE_EXTRACTOR_ATTRS += ("dynamic_log_norm", "dynamic_range_db", "log_floor_db")
_INCREMENTAL_CLASSES: dict[type, type] = {}
_SELF_CHECKED: dict[tuple[type, type], bool] = {}
_IFB_POOL_LOCK = Lock()
_IFB_LOG_BUF_POOL: dict[tuple[int, int], list[np.ndarray]] = {}
_IFB_RING_POOL: dict[int, list[np.ndarray]] = {}
_IFB_POOL_CAP_PER_KEY = 64
_IFB_HANN_WINDOWS: dict[tuple[int, torch.dtype], torch.Tensor] = {}
_IFB_SCALAR_FLOORS: dict[tuple[float, torch.dtype], torch.Tensor] = {}
_IFB_MEL_FILTERS_CACHE: dict[tuple[tuple[int, ...], tuple[int, ...], str], tuple[bytes, torch.Tensor]] = {}


def _cached_scalar_floor(value: float, dtype: torch.dtype) -> torch.Tensor:
    if value == 0 or not math.isfinite(value):
        return torch.tensor(value, dtype=dtype, device="cpu")
    key = (float(value), dtype)
    tensor = _IFB_SCALAR_FLOORS.get(key)
    if tensor is None:
        with _IFB_POOL_LOCK:
            tensor = _IFB_SCALAR_FLOORS.get(key)
            if tensor is None:
                with torch.inference_mode(False):
                    tensor = torch.tensor(value, dtype=dtype, device="cpu")
                if len(_IFB_SCALAR_FLOORS) < 32:
                    _IFB_SCALAR_FLOORS[key] = tensor
    return tensor


def _is_bytes_backed(arr: np.ndarray) -> bool:
    """Return True iff ``arr`` (including reshaped/sliced views) is backed by immutable ``bytes``."""
    base = arr.base
    while isinstance(base, np.ndarray):
        base = base.base
    return isinstance(base, bytes)


def _mutable_filter_snapshot(filters: np.ndarray, snapshots: dict[int, bytes] | None) -> bytes | None:
    """Stage 0 installs bytes-backed filters. Check foreign mutable banks once per batch."""
    if _is_bytes_backed(filters):
        return None
    if snapshots is None:
        return filters.tobytes()
    key = id(filters)
    if key not in snapshots:
        snapshots[key] = filters.tobytes()
    return snapshots[key]


def _shared_mel_filters_f32(mel_filters: np.ndarray) -> torch.Tensor:
    """Zero-copy view for writable float32 filters; cache one FP32 copy otherwise."""
    if mel_filters.dtype == np.float32 and mel_filters.flags.writeable:
        with torch.inference_mode(False):
            return torch.from_numpy(mel_filters)
    raw_bytes = mel_filters.tobytes()
    key = (mel_filters.shape, mel_filters.strides, mel_filters.dtype.str)
    cached = _IFB_MEL_FILTERS_CACHE.get(key)
    if cached is not None and cached[0] == raw_bytes:
        return cached[1]
    with _IFB_POOL_LOCK:
        cached = _IFB_MEL_FILTERS_CACHE.get(key)
        if cached is not None and cached[0] == raw_bytes:
            return cached[1]
        with torch.inference_mode(False):
            arr = mel_filters if mel_filters.flags.writeable else np.array(mel_filters, copy=True)
            tensor = torch.from_numpy(arr).to(torch.float32)
        if len(_IFB_MEL_FILTERS_CACHE) < 16:
            _IFB_MEL_FILTERS_CACHE[key] = (raw_bytes, tensor)
        return tensor


def _cached_hann_window(n_fft: int) -> torch.Tensor:
    key = (n_fft, torch.get_default_dtype())
    win = _IFB_HANN_WINDOWS.get(key)
    if win is None:
        with _IFB_POOL_LOCK:
            win = _IFB_HANN_WINDOWS.get(key)
            if win is None:
                with torch.inference_mode(False):
                    win = torch.hann_window(n_fft, dtype=key[1], device="cpu")
                if len(_IFB_HANN_WINDOWS) < 16:
                    _IFB_HANN_WINDOWS[key] = win
    return win


def _acquire_log_buf(n_mels: int, max_frames: int) -> np.ndarray:
    key = (n_mels, max_frames)
    with _IFB_POOL_LOCK:
        bucket = _IFB_LOG_BUF_POOL.get(key)
        if bucket:
            return bucket.pop()
    return np.empty((1, n_mels, max_frames), dtype=np.float32)


def _release_log_buf(buf: np.ndarray) -> None:
    if (
        buf.ndim != 3
        or buf.shape[0] != 1
        or buf.dtype != np.float32
        or not buf.flags.c_contiguous
        or not buf.flags.writeable
        or not buf.flags.owndata
    ):
        return
    key = (int(buf.shape[1]), int(buf.shape[2]))
    with _IFB_POOL_LOCK:
        bucket = _IFB_LOG_BUF_POOL.setdefault(key, [])
        if len(bucket) < _IFB_POOL_CAP_PER_KEY:
            bucket.append(buf)


def _acquire_ring(needed: int) -> np.ndarray:
    with _IFB_POOL_LOCK:
        bucket = _IFB_RING_POOL.get(needed)
        if bucket:
            return bucket.pop()
    return np.empty(needed, dtype=np.float32)


def _release_ring(ring: np.ndarray | None) -> None:
    if (
        not isinstance(ring, np.ndarray)
        or ring.ndim != 1
        or ring.dtype != np.float32
        or not ring.flags.c_contiguous
        or not ring.flags.owndata
        or not ring.flags.writeable
    ):
        return
    size = int(ring.shape[0])
    with _IFB_POOL_LOCK:
        bucket = _IFB_RING_POOL.setdefault(size, [])
        if len(bucket) < _IFB_POOL_CAP_PER_KEY:
            bucket.append(ring)


def _stft_segment_len(start: int, stop: int, n_fft: int, hop: int) -> int:
    return (stop - start) * hop + n_fft


def _fill_stft_segment(dst: np.ndarray, buffer: np.ndarray, start: int, stop: int, n_fft: int, hop: int) -> None:
    """Fill ``dst`` with the centered reflect-padded STFT input for frames ``[start, stop]``."""
    half = n_fft // 2
    lo, hi = start * hop - half, stop * hop + half
    length = len(buffer)
    pad_l = max(0, -lo)
    pad_r = max(0, hi - length)
    core = buffer[max(lo, 0) : min(hi, length)]
    if pad_l == 0 and pad_r == 0:
        dst[:] = core
        return
    if pad_l < length and pad_r < length:
        seg_len = hi - lo
        dst[pad_l : seg_len - pad_r] = core
        if pad_l > 0:
            dst[:pad_l] = buffer[pad_l:0:-1]
        if pad_r > 0:
            dst[seg_len - pad_r :] = buffer[-2::-1][:pad_r]
        return
    dst[:] = np.pad(buffer, (pad_l, pad_r), mode="reflect")[lo + pad_l : hi + pad_l]


def _fill_stft_segment_concat(
    dst: np.ndarray,
    old_buf: np.ndarray,
    chunk: np.ndarray,
    start: int,
    stop: int,
    n_fft: int,
    hop: int,
) -> bool:
    """Fill ``dst`` from ``concat(old_buf, chunk)`` without mutating or allocating the full buffer."""
    half = n_fft // 2
    lo, hi = start * hop - half, stop * hop + half
    old_len = len(old_buf)
    chunk_len = len(chunk)
    length = old_len + chunk_len
    if lo < 0:
        return False
    pad_r = max(0, hi - length)
    if pad_r >= chunk_len:
        return False
    core_end = min(hi, length)
    out_pos = 0
    if lo < old_len:
        old_end = min(core_end, old_len)
        n_old = old_end - lo
        dst[:n_old] = old_buf[lo:old_end]
        out_pos = n_old
    if core_end > old_len:
        c_lo = max(0, lo - old_len)
        c_hi = core_end - old_len
        n_c = c_hi - c_lo
        dst[out_pos : out_pos + n_c] = chunk[c_lo:c_hi]
        out_pos += n_c
    if pad_r > 0:
        dst[out_pos : out_pos + pad_r] = chunk[-2::-1][:pad_r]
    return True


def _stft_power(buffer: np.ndarray, start: int, stop: int, n_fft: int, hop: int, window: torch.Tensor) -> np.ndarray:
    """``(stop - start, n_fft // 2 + 1)`` rows of ``|STFT|^2``, framed as the original's centered STFT.

    The batch is ``[start, stop]`` minus its last frame, like the original's
    ``stft(...)[..., :-1].abs() ** 2``; edge reflect padding is built explicitly.
    """
    half = n_fft // 2
    lo, hi = start * hop - half, stop * hop + half
    length = len(buffer)
    segment = buffer[max(lo, 0) : min(hi, length)]
    if lo < 0 or hi > length:
        segment = np.pad(segment, (max(0, -lo), max(0, hi - length)), mode="reflect")
    spec = torch.stft(
        torch.from_numpy(segment)[None], n_fft=n_fft, hop_length=hop, window=window, center=False, return_complex=True
    )
    return spec.transpose(1, 2).abs().square_()[0, :-1, :].numpy()


def _raw_log_mel(power: np.ndarray, mel_filters: torch.Tensor) -> torch.Tensor:
    """Raw ``log10(clamp(mel_filters.T @ |STFT|^2, min=1e-10))`` for a frame slice."""
    magnitudes = torch.from_numpy(power).unsqueeze(0).transpose(1, 2)  # [1, n_freq, T]
    return torch.clamp(mel_filters.T @ magnitudes, min=1e-10).log10_()


def _log_mel(power: torch.Tensor, mel_filters: torch.Tensor, feature_extractor: Any) -> torch.Tensor:
    """``_torch_extract_fbank_features`` from the ``|STFT|^2`` rows, op for op and layout for layout."""
    magnitudes = power.unsqueeze(0).transpose(1, 2)  # [1, n_freq, T], strides of stft(...)[..., :-1]
    log_spec = torch.clamp(mel_filters.T @ magnitudes, min=1e-10).log10()
    if feature_extractor.dynamic_log_norm:
        max_val_bt = log_spec.max(dim=2, keepdim=True)[0].max(dim=1, keepdim=True)[0]
        log_spec = torch.maximum(log_spec, max_val_bt - feature_extractor.dynamic_range_db)
    else:
        log_spec = torch.maximum(log_spec, torch.tensor(feature_extractor.log_floor_db, dtype=log_spec.dtype))
    return (log_spec + 4.0) / 4.0


class _IncrementalFbankMixin:
    """Overrides of the remote ``StreamingMelProcessorExact``, mixed in by ``enable_incremental_fbank``."""

    #: Cached raw ``log10(clamp(mel_filters.T @ |STFT|^2, 1e-10))`` frames; ``[0, _ifb_valid)`` are exact.
    #: Lazily materialized on demand so streaming hot paths avoid eager 960 KB strided scatter writes.
    _ifb_log_spec_buf: torch.Tensor | None = None
    _ifb_lazy_segs: list[tuple[int, int, torch.Tensor]] | None = None
    _ifb_log_shape: tuple[int, int] | None = None
    _ifb_log_storage: np.ndarray | None = None
    _ifb_filter_source: np.ndarray | None = None
    _ifb_filter_snapshot: bytes | None = None
    _ifb_hop: int | None = None
    _ifb_valid = 0
    #: ``left_samples_dropped`` and the buffer length when the rows were kept.
    _ifb_dropped = 0
    _ifb_length = 0
    #: All samples backing the cached rows, including the first frame's reflect padding input.
    _ifb_guard: np.ndarray | None = None
    _ifb_guard_buf: np.ndarray | None = None
    _ifb_guard_nonzero = False
    #: Cached FP32 scalar max over ``_ifb_log_spec[:, :, :_ifb_prefix_max_end]``.
    _ifb_prefix_max_buf: torch.Tensor | None = None
    _ifb_prefix_max_f: float | None = None
    _ifb_prefix_max_gpu: torch.Tensor | None = None
    _ifb_last_gpu_stream: torch.cuda.Stream | None = None
    _ifb_prefix_max_end = 0
    _ifb_window: torch.Tensor | None = None
    _ifb_mel_filters: torch.Tensor | None = None
    #: Identity of the processor that owns the mutable incremental caches.
    _ifb_cache_owner: object | None = None
    #: Private preallocated sliding audio buffer backing read-only ``self.buffer`` views.
    _ifb_ring: np.ndarray | None = None
    _ifb_ring_ro_arr: np.ndarray | None = None
    _ifb_owned_buf: np.ndarray | None = None
    _ifb_contract_key: tuple[Any, ...] | None = None
    _ifb_contract_hop: int = 0

    def _ifb_wait_for_gpu(self, stream: torch.cuda.Stream | None = None) -> None:
        # record_stream protects lifetime, not readiness. A chunk may consume
        # lazy frames or a prefix maximum produced by the previous chunk.
        previous = self._ifb_last_gpu_stream
        if previous is None:
            return
        current = stream if stream is not None else torch.cuda.current_stream(previous.device)
        if current != previous:
            current.wait_stream(previous)

    @property
    def _ifb_log_spec(self) -> torch.Tensor | None:
        if getattr(self, "_ifb_cache_owner", None) is not self:
            return None
        buf = self._ifb_log_spec_buf
        segs = self._ifb_lazy_segs
        if segs:
            shape = self._ifb_log_shape
            if shape is not None:
                return self._ifb_materialize_log_spec(shape[0], shape[1])
        return buf

    @_ifb_log_spec.setter
    def _ifb_log_spec(self, value: torch.Tensor | None) -> None:
        self._ifb_log_spec_buf = value
        self._ifb_lazy_segs = None
        if value is None:
            self._ifb_log_shape = None

    @property
    def _ifb_prefix_max(self) -> torch.Tensor | None:
        if getattr(self, "_ifb_cache_owner", None) is not self:
            return None
        t = self._ifb_prefix_max_buf
        if t is None and self._ifb_prefix_max_f is not None:
            with torch.inference_mode(False):
                t = torch.tensor(self._ifb_prefix_max_f, dtype=torch.float32)
            self._ifb_prefix_max_buf = t
        elif t is None and self._ifb_prefix_max_gpu is not None:
            self._ifb_wait_for_gpu()
            with torch.inference_mode(False):
                t = self._ifb_prefix_max_gpu.detach().to(device="cpu", dtype=torch.float32)
            self._ifb_prefix_max_buf = t
        return t

    @_ifb_prefix_max.setter
    def _ifb_prefix_max(self, value: torch.Tensor | None) -> None:
        self._ifb_prefix_max_buf = value
        self._ifb_prefix_max_f = None
        self._ifb_prefix_max_gpu = None

    def _ifb_materialize_log_spec(self, n_mels: int, max_frames: int) -> torch.Tensor:
        """Allocate (if needed) and replay any deferred ``(start, frames, raw)`` segments."""
        buf = self._ifb_log_spec_buf
        if buf is None or buf.shape != (1, n_mels, max_frames) or buf.is_inference():
            self._ifb_log_storage = _acquire_log_buf(n_mels, max_frames)
            with torch.inference_mode(False):
                buf = torch.from_numpy(self._ifb_log_storage)
            self._ifb_log_spec_buf = buf
        self._ifb_log_shape = (n_mels, max_frames)
        segs = self._ifb_lazy_segs
        if segs:
            self._ifb_wait_for_gpu()
            with torch.inference_mode(False):
                for s_start, s_end, seg_t in segs:
                    if seg_t.device.type != "cpu":
                        seg_t = seg_t.detach().to(device="cpu")
                    buf[0, :, s_start:s_end] = seg_t
            segs.clear()
        return buf

    def _ifb_log_max_on_device(self, end: int, device: torch.device) -> torch.Tensor:
        """Recover a missing prefix maximum across materialized and deferred frames."""
        segs = self._ifb_lazy_segs or ()
        cur_stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
        maxima = []
        base_end = min(end, segs[0][0]) if segs else end
        if base_end:
            assert self._ifb_log_spec_buf is not None
            maxima.append(self._ifb_log_spec_buf[:, :, :base_end].max().to(device, non_blocking=True))
        for start, stop, raw in segs:
            if start >= end:
                break
            if cur_stream is not None and raw.is_cuda:
                raw.record_stream(cur_stream)
            maxima.append(raw[:, : min(stop, end) - start].max().to(device, non_blocking=True))
        return maxima[0] if len(maxima) == 1 else torch.stack(maxima).max()

    def _ifb_reset_caches(self) -> None:
        self._ifb_last_gpu_stream = None
        self._ifb_valid = 0
        self._ifb_guard = None
        self._ifb_guard_nonzero = False
        self._ifb_prefix_max = None
        self._ifb_prefix_max_f = None
        self._ifb_prefix_max_gpu = None
        self._ifb_prefix_max_end = 0
        self._ifb_lazy_segs = None
        self._ifb_owned_buf = None
        self._ifb_ring_ro_arr = None
        self._ifb_ring = None

    def _ifb_ensure_cache_owner(self) -> None:
        if getattr(self, "_ifb_cache_owner", None) is not self:
            self._ifb_log_spec_buf = None
            self._ifb_log_shape = None
            self._ifb_log_storage = None
            self._ifb_filter_source = None
            self._ifb_filter_snapshot = None
            self._ifb_contract_key = None
            self._ifb_contract_hop = 0
            self._ifb_reset_caches()
            self._ifb_guard_buf = None
            self._ifb_window = None
            self._ifb_mel_filters = None
            self._ifb_dropped = 0
            self._ifb_length = 0
            self._ifb_cache_owner = self

    def _ifb_prepare_filters(
        self, fe: Any, n_fft: int, hop: int, snapshots: dict[int, bytes] | None = None
    ) -> tuple[int, int, bool]:
        """Keep window/mel-filter projections tied to the current extractor without eager log_buf allocation."""
        n_mels = int(fe.mel_filters.shape[1])
        max_frames = int(fe.n_samples) // hop + 1
        snapshot = _mutable_filter_snapshot(fe.mel_filters, snapshots)
        changed = (
            self._ifb_window is None
            or self._ifb_window.numel() != n_fft
            or self._ifb_hop != hop
            or self._ifb_filter_source is not fe.mel_filters
            or self._ifb_filter_snapshot != snapshot
            or (self._ifb_log_shape is not None and self._ifb_log_shape != (n_mels, max_frames))
        )
        if changed:
            self._ifb_window = _cached_hann_window(n_fft)
            self._ifb_hop = hop
            self._ifb_mel_filters = _shared_mel_filters_f32(fe.mel_filters)
            self._ifb_filter_source = fe.mel_filters
            self._ifb_filter_snapshot = snapshot
            self._ifb_log_spec_buf = None
            self._ifb_log_storage = None
            self._ifb_lazy_segs = None
            self._ifb_valid = 0
            self._ifb_prefix_max = None
            self._ifb_prefix_max_f = None
            self._ifb_prefix_max_gpu = None
            self._ifb_prefix_max_end = 0
        self._ifb_log_shape = (n_mels, max_frames)
        return n_mels, max_frames, changed

    def _ifb_prepare_buffers(
        self, fe: Any, n_fft: int, hop: int, snapshots: dict[int, bytes] | None = None
    ) -> torch.Tensor:
        """Keep the projection and its valid prefix tied to the current extractor."""
        n_mels, max_frames, changed = self._ifb_prepare_filters(fe, n_fft, hop, snapshots)
        buf = self._ifb_log_spec_buf
        if buf is None or buf.shape != (1, n_mels, max_frames) or buf.is_inference():
            buf = self._ifb_materialize_log_spec(n_mels, max_frames)
            if not changed and self._ifb_valid == 0:
                changed = True
        elif self._ifb_lazy_segs:
            buf = self._ifb_materialize_log_spec(n_mels, max_frames)
        if changed:
            self._ifb_valid = 0
            self._ifb_prefix_max = None
            self._ifb_prefix_max_f = None
            self._ifb_prefix_max_gpu = None
            self._ifb_prefix_max_end = 0
        return buf

    def _ifb_release_caches(self) -> None:
        """Return exclusively owned scratch buffers to the process pool on session close."""
        owner = getattr(self, "_ifb_cache_owner", None)
        storage = self._ifb_log_storage
        self._ifb_log_storage = None
        ring = self._ifb_ring
        owned_buf = self._ifb_owned_buf
        self._ifb_log_spec_buf = None
        self._ifb_log_shape = None
        self._ifb_contract_key = None
        self._ifb_contract_hop = 0
        self._ifb_reset_caches()
        self._ifb_guard_buf = None
        self._ifb_dropped = 0
        self._ifb_length = 0
        if owner is not self:
            return
        # from_numpy retains the owner for the entire storage lifetime, including
        # detached tensors and exported arrays that bypass the Tensor refcount.
        if storage is not None and sys.getrefcount(storage) == 2:
            _release_log_buf(storage)
        if ring is not None and getattr(self, "buffer", None) is owned_buf:
            self.buffer = np.empty(0, dtype=np.float32)
            del owned_buf
            # Recycle ring only when no view, snapshot, or ShadowFbank references it.
            if sys.getrefcount(ring) == 2:
                _release_ring(ring)

    def reset(self) -> None:
        super().reset()
        self._ifb_reset_caches()

    def restore_snapshot(self, snapshot: dict) -> None:
        super().restore_snapshot(snapshot)
        self._ifb_reset_caches()

    def _ifb_append_and_slide(self, chunk_f32: np.ndarray, *, max_samples: int) -> bool:
        """Append to private storage, preserving all previously published read-only prefixes."""
        cur = self.buffer
        old_len = len(cur)
        n_ch = len(chunk_f32)
        new_len = old_len + n_ch
        ring = self._ifb_ring
        ring_ro = self._ifb_ring_ro_arr
        if (
            cur is not self._ifb_owned_buf
            or cur.flags.writeable
            or ring is None
            or ring_ro is None
            or old_len > len(ring)
            or (self._ifb_valid and self._ifb_dropped != self.left_samples_dropped)
        ):
            self._ifb_reset_caches()
            ring = None
            ring_ro = None
        needed = max(max_samples + max(n_ch, 32768), new_len)
        if ring is None or len(ring) < needed:
            new_ring = _acquire_ring(needed)
            if old_len > 0:
                new_ring[:old_len] = cur
            ring = new_ring
            ring_ro = np.frombuffer(memoryview(ring).toreadonly(), dtype=np.float32)
        ring[old_len:new_len] = chunk_f32
        view = ring_ro[:new_len]
        self.buffer = view
        dropped = int(self.left_samples_dropped)
        self._maybe_slide_buffer()
        if self.buffer is not view:
            slid = self.buffer
            shift = int(self.left_samples_dropped) - dropped
            if (
                shift < 0
                or len(slid) + shift != new_len
                or slid.strides != view.strides
                or slid.ctypes.data != view.ctypes.data + shift * view.itemsize
            ):
                self._ifb_reset_caches()
                return False
            ring = np.empty(needed, dtype=np.float32)
            ring[: len(slid)] = slid
            ring_ro = np.frombuffer(memoryview(ring).toreadonly(), dtype=np.float32)
            self.buffer = ring_ro[: len(slid)]
        self._ifb_ring = ring
        self._ifb_ring_ro_arr = ring_ro
        self._ifb_owned_buf = self.buffer
        return True

    def _ifb_supports_process_contract(self) -> tuple[bool, int]:
        """Return ``(ok, feature_hop)`` when this processor satisfies the streaming contract."""
        try:
            if not callable(self._maybe_slide_buffer) or not callable(self._stable_frames_count):
                return False, 0
            buf = self.buffer
            sample_rate = self.sample_rate
            _ = (
                self.left_samples_dropped,
                self.chunk_count,
                self.chunk_frames,
                self.cnn_redundancy_frames,
                self.base_T,
                self.last_emitted_T,
                self.total_samples_processed,
                self.is_first,
            )
            fe = self.feature_extractor
            sampling_rate = fe.sampling_rate
            mel_filters = fe.mel_filters
            set_norm = fe.set_spac_log_norm
            _ = (fe.dynamic_log_norm, fe.dynamic_range_db, fe.log_floor_db)
            processor_hop = int(self.hop_length)
            feature_hop = int(fe.hop_length)
            n_fft = int(fe.n_fft)
            n_samples = int(fe.n_samples)
        except (AttributeError, TypeError, ValueError, OverflowError):
            return False, 0
        ok = (
            isinstance(buf, np.ndarray)
            and buf.ndim == 1
            and buf.dtype == np.float32
            and callable(set_norm)
            and feature_hop > 0
            and n_fft > 0
            and n_fft % 2 == 0
            and n_samples >= n_fft
            and isinstance(mel_filters, np.ndarray)
            and mel_filters.ndim == 2
            and mel_filters.shape[0] == n_fft // 2 + 1
            and getattr(fe, "dither", 0.0) == 0.0
            and sampling_rate == sample_rate
            and feature_hop == processor_hop
        )
        return ok, feature_hop

    def _ifb_can_fast_extract(self, fe: Any, buffer: Any) -> bool:
        return (
            isinstance(buffer, np.ndarray)
            and buffer.ndim == 1
            and buffer.dtype == np.float32
            and fe.n_fft <= len(buffer) <= fe.n_samples
            and getattr(fe, "dither", 0.0) == 0.0
            and fe.sampling_rate == self.sample_rate
        )

    def _extract_full(self) -> torch.Tensor:
        return self._ifb_extract(slice_start=None, slice_end=None)

    def _ifb_extract(
        self,
        *,
        slice_start: int | None,
        slice_end: int | None,
        trusted_append: bool = False,
    ) -> torch.Tensor:
        fe, buffer = self.feature_extractor, self.buffer
        self._ifb_ensure_cache_owner()
        if buffer is not self._ifb_owned_buf:
            self._ifb_owned_buf = None
        if not self._ifb_can_fast_extract(fe, buffer):
            # Too short (the original raises), truncated, dithered or misconfigured: the original.
            self._ifb_valid = 0
            self._ifb_guard = None
            self._ifb_guard_nonzero = False
            self._ifb_prefix_max = None
            self._ifb_prefix_max_f = None
            self._ifb_prefix_max_gpu = None
            self._ifb_prefix_max_end = 0
            full = super()._extract_full()
            if slice_start is not None and slice_end is not None:
                return full[:, :, slice_start:slice_end]
            return full
        # The original's log-floor switch, side effect on the feature extractor included.
        if len(buffer) < 5 * self.sample_rate:
            fe.set_spac_log_norm(log_floor_db=-10)
        else:
            fe.set_spac_log_norm(dynamic_range_db=8)
        n_fft, hop = int(fe.n_fft), int(fe.hop_length)
        log_buf = self._ifb_prepare_buffers(fe, n_fft, hop)
        n_mels = int(log_buf.shape[1])
        with torch.no_grad():
            frames = len(buffer) // hop
            rebased_valid, rebased_nonzero, prev_guard_matched = self._ifb_rebase(
                buffer, n_fft, hop, log_buf, trusted_append=trusted_append
            )
            # An entirely silent window has zero STFT power. Both floor modes
            # leave log10(1e-10) at -10, which normalizes to (-10 + 4) / 4.
            # Check the full buffer unless an already-verified non-zero prefix was kept.
            if not rebased_nonzero and not np.any(buffer):
                self._ifb_valid = 0
                self._ifb_guard = None
                self._ifb_guard_nonzero = False
                self._ifb_prefix_max = None
                self._ifb_prefix_max_f = None
                self._ifb_prefix_max_gpu = None
                self._ifb_prefix_max_end = 0
                out_len = (
                    max(0, min(slice_end, frames) - max(0, min(slice_start, frames)))
                    if slice_start is not None and slice_end is not None
                    else frames
                )
                return torch.from_numpy(np.full((1, n_mels, out_len), -1.5, dtype=np.float32))
            start = rebased_valid // _ALIGN_FRAMES * _ALIGN_FRAMES
            new_power = _stft_power(buffer, start, frames, n_fft, hop, self._ifb_window)
            log_buf[:, :, start:frames] = _raw_log_mel(new_power, self._ifb_mel_filters)
            # Keep frames whose window lies inside the buffer, minus the recompute's tail.
            valid = min((len(buffer) - n_fft // 2) // hop + 1, frames - _ALIGN_FRAMES)
            guard_end = (valid - 1) * hop + n_fft // 2
            if guard_end < n_fft:
                valid = 0
                self._ifb_guard = None
                self._ifb_guard_nonzero = False
            elif trusted_append:
                self._ifb_guard = None
                self._ifb_guard_nonzero = True if rebased_nonzero else bool(np.any(buffer[:guard_end]))
            else:
                gbuf = self._ifb_guard_buf
                if gbuf is None or len(gbuf) < int(fe.n_samples):
                    gbuf = np.empty(int(fe.n_samples), dtype=np.float32)
                    self._ifb_guard_buf = gbuf
                    prev_guard_matched = 0
                if prev_guard_matched > 0 and prev_guard_matched <= guard_end:
                    # Prefix [0:prev_guard_matched] was just verified equal to gbuf; copy only the delta tail.
                    if guard_end > prev_guard_matched:
                        gbuf[prev_guard_matched:guard_end] = buffer[prev_guard_matched:guard_end]
                else:
                    gbuf[:guard_end] = buffer[:guard_end]
                self._ifb_guard = gbuf[:guard_end]
                self._ifb_guard_nonzero = True if rebased_nonzero else bool(np.any(self._ifb_guard))
            self._ifb_valid = valid
            self._ifb_dropped = int(self.left_samples_dropped)
            self._ifb_length = len(buffer)
            if fe.dynamic_log_norm:
                if start > 0 and self._ifb_prefix_max is not None and self._ifb_prefix_max_end == start:
                    tail_max = log_buf[:, :, start:frames].max()
                    max_val = torch.maximum(self._ifb_prefix_max, tail_max)
                else:
                    max_val = log_buf[:, :, :frames].max()
                new_end = valid // _ALIGN_FRAMES * _ALIGN_FRAMES
                if new_end > 0:
                    if self._ifb_prefix_max is not None and self._ifb_prefix_max_end == start and start <= new_end:
                        if new_end > start:
                            self._ifb_prefix_max = torch.maximum(
                                self._ifb_prefix_max, log_buf[:, :, start:new_end].max()
                            )
                    else:
                        self._ifb_prefix_max = log_buf[:, :, :new_end].max()
                    self._ifb_prefix_max_end = new_end
                else:
                    self._ifb_prefix_max = None
                    self._ifb_prefix_max_end = 0
                floor = max_val - fe.dynamic_range_db
            else:
                self._ifb_prefix_max = None
                self._ifb_prefix_max_f = None
                self._ifb_prefix_max_gpu = None
                self._ifb_prefix_max_end = 0
                floor = torch.tensor(fe.log_floor_db, dtype=log_buf.dtype)
            if slice_start is not None and slice_end is not None:
                s = max(0, min(slice_start, frames))
                e = max(s, min(slice_end, frames))
                if s == e:
                    return torch.empty((1, n_mels, 0), dtype=torch.float32)
                target = log_buf[:, :, s:e]
            else:
                target = log_buf[:, :, :frames]
            return torch.maximum(target, floor).add_(4.0).div_(4.0)

    def process(self, audio_chunk: np.ndarray, is_last_chunk: bool = False):
        """Stream one audio chunk, normalizing only the emitted tail slice (bitwise equal to full)."""
        original_process = getattr(super(), "process", None)
        ok, feature_hop = self._ifb_supports_process_contract()
        if not ok:
            if callable(original_process):
                return original_process(audio_chunk, is_last_chunk=is_last_chunk)
            raise AttributeError("incremental fbank process requires the remote streaming processor contract")
        self._ifb_ensure_cache_owner()
        fe = self.feature_extractor
        self.chunk_count += 1
        chunk_f32 = np.asarray(audio_chunk, dtype=np.float32)
        trusted_append = self._ifb_append_and_slide(chunk_f32, max_samples=int(fe.n_samples))

        if self._ifb_can_fast_extract(fe, self.buffer):
            T_full = len(self.buffer) // feature_hop
            stable_T = min(T_full, self._stable_frames_count())
            stable_T_global = self.base_T + stable_T
            core_start_g = self.last_emitted_T
            core_end_g = core_start_g + self.chunk_frames
            required_stable_g = core_end_g + self.cnn_redundancy_frames
            if stable_T_global >= required_stable_g or is_last_chunk:
                emit_start_g = max(0, core_start_g - self.cnn_redundancy_frames)
                emit_end_g = core_end_g + self.cnn_redundancy_frames
                emit_start = max(0, min(emit_start_g - self.base_T, T_full))
                emit_end = max(emit_start, min(emit_end_g - self.base_T, T_full))
                mel_output = self._ifb_extract(
                    slice_start=emit_start,
                    slice_end=emit_end,
                    trusted_append=trusted_append,
                )
                self.last_emitted_T = core_end_g
            else:
                mel_output = self._ifb_extract(
                    slice_start=0,
                    slice_end=0,
                    trusted_append=trusted_append,
                )
        else:
            mel_full = self._extract_full()
            T_full = mel_full.shape[-1]
            stable_T = min(T_full, self._stable_frames_count())
            stable_T_global = self.base_T + stable_T
            core_start_g = self.last_emitted_T
            core_end_g = core_start_g + self.chunk_frames
            required_stable_g = core_end_g + self.cnn_redundancy_frames
            if stable_T_global >= required_stable_g or is_last_chunk:
                emit_start_g = max(0, core_start_g - self.cnn_redundancy_frames)
                emit_end_g = core_end_g + self.cnn_redundancy_frames
                emit_start = max(0, min(emit_start_g - self.base_T, T_full))
                emit_end = max(emit_start, min(emit_end_g - self.base_T, T_full))
                mel_output = mel_full[:, :, emit_start:emit_end]
                self.last_emitted_T = core_end_g
            else:
                mel_output = mel_full[:, :, 0:0]

        self.total_samples_processed += len(audio_chunk)
        self.is_first = False
        info = {
            "type": "exact_chunk",
            "chunk_number": self.chunk_count,
            "emitted_frames": mel_output.shape[-1],
            "stable_T": stable_T,
            "T_full": T_full,
            "base_T": self.base_T,
            "stable_T_global": stable_T_global,
            "buffer_len_samples": int(self.buffer.shape[0]),
            "left_samples_dropped": self.left_samples_dropped,
            "core_start": core_start_g,
            "core_end": core_end_g,
        }
        return mel_output, info

    def _ifb_rebase(
        self,
        buffer: np.ndarray,
        n_fft: int,
        hop: int,
        log_buf: torch.Tensor,
        *,
        trusted_append: bool = False,
        defer_left: bool = False,
    ) -> tuple[int, bool, int]:
        """Rows still exact for ``buffer``: ``(valid_rows, verified_nonzero, matched_guard_len)``."""
        valid, self._ifb_valid = self._ifb_valid, 0
        if valid == 0:
            self._ifb_prefix_max = None
            self._ifb_prefix_max_f = None
            self._ifb_prefix_max_gpu = None
            self._ifb_prefix_max_end = 0
            return 0, False, 0
        shift = int(self.left_samples_dropped) - self._ifb_dropped
        guard_end = (valid - 1) * hop + n_fft // 2 - shift
        if (
            shift < 0
            or shift % hop
            or len(buffer) + shift < self._ifb_length
            or guard_end < n_fft
            or (
                not trusted_append
                and (self._ifb_guard is None or not np.array_equal(buffer[:guard_end], self._ifb_guard[shift:]))
            )
        ):
            self._ifb_guard_nonzero = False
            self._ifb_prefix_max = None
            self._ifb_prefix_max_f = None
            self._ifb_prefix_max_gpu = None
            self._ifb_prefix_max_end = 0
            return 0, False, 0  # not the same stream (or not a hop-aligned slide of it): start over
        if shift == 0:
            matched = (
                guard_end
                if (not trusted_append and self._ifb_guard is not None and self._ifb_guard.base is self._ifb_guard_buf)
                else 0
            )
            return valid, self._ifb_guard_nonzero, matched
        drop = shift // hop
        valid -= drop
        self._ifb_prefix_max = None
        self._ifb_prefix_max_end = 0
        if valid <= _ALIGN_FRAMES:
            self._ifb_guard_nonzero = False
            return 0, False, 0
        log_buf[:, :, :valid] = log_buf[:, :, drop : drop + valid].clone()
        # The new left edge's frames read the reflect pad.
        if not defer_left:
            left_power = _stft_power(buffer, 0, _ALIGN_FRAMES, n_fft, hop, self._ifb_window)
            log_buf[:, :, :_ALIGN_FRAMES] = _raw_log_mel(left_power, self._ifb_mel_filters)
        return valid, False, 0


def _self_check(mel_processor: Any, incremental_cls: type) -> bool:  # Any: remote-code processor
    """Compare the incremental and the original features on a probe stream (with a slide) once per class."""
    fe = mel_processor.feature_extractor
    try:
        probe = copy.copy(mel_processor)
        probe.__class__ = incremental_cls
        hop = int(fe.hop_length)
        sr = int(mel_processor.sample_rate)
        audio = (0.1 * np.random.default_rng(0).standard_normal(8 * sr)).astype(np.float32)
        probe.feature_extractor = copy.deepcopy(fe)
        if _has_zero_fbank_layout(mel_processor.sample_rate, fe):
            for samples in (16037, 80000):
                probe.buffer = np.zeros(samples, dtype=np.float32)
                expected = type(mel_processor)._extract_full(probe)
                if not torch.equal(incremental_cls._extract_full(probe), expected):
                    return False
        # Below and above the 5 s dynamic-range switch, then a slide of 100 hops.
        for dropped, end in ((0, len(audio) // 3 + 37), (0, len(audio) - 11), (100 * hop, len(audio))):
            probe.buffer, probe.left_samples_dropped = audio[dropped:end], dropped
            expected = type(mel_processor)._extract_full(probe)
            if not torch.equal(incremental_cls._extract_full(probe), expected):
                return False
        if callable(getattr(type(mel_processor), "process", None)) and callable(
            getattr(type(mel_processor), "reset", None)
        ):
            ref_p = copy.deepcopy(mel_processor)
            inc_p = copy.deepcopy(mel_processor)
            inc_p.__class__ = incremental_cls
            ref_p.reset()
            inc_p.reset()
            pair = []
            if inc_p._ifb_supports_process_contract()[0]:
                pair = [copy.deepcopy(inc_p), copy.deepcopy(inc_p)]
                pair[1].feature_extractor = copy.copy(pair[0].feature_extractor)
            for sec in range(6):
                chunk = audio[sec * sr : (sec + 1) * sr]
                exp_mel, exp_info = ref_p.process(chunk)
                got_mel, got_info = inc_p.process(chunk)
                if not torch.equal(got_mel, exp_mel) or got_info != exp_info:
                    return False
                if pair:
                    for result in process_incremental_fbank_cpu_batch([(p, chunk) for p in pair]):
                        if result is None or not torch.equal(result[0], exp_mel) or result[1] != exp_info:
                            return False
        return True
    except Exception:
        logger.warning("MiniCPM-o incremental fbank self-check raised", exc_info=True)
        return False


def enable_incremental_fbank(mel_processor: Any) -> bool:  # Any: remote-code StreamingMelProcessorExact
    """Switch one session's streaming mel processor to the incremental ``_extract_full`` (idempotent).

    The instance's class becomes a subclass of its remote class with the mixin
    in front, so copies keep it. Returns False, leaving the full recompute, for
    a processor of another shape or one that differs on the probe stream.
    """
    if isinstance(mel_processor, _IncrementalFbankMixin):
        return True
    cls = type(mel_processor)
    fe = getattr(mel_processor, "feature_extractor", None)
    if not callable(getattr(cls, "_extract_full", None)) or not all(
        hasattr(fe, name) for name in _FEATURE_EXTRACTOR_ATTRS
    ):
        return False
    if not all(hasattr(mel_processor, name) for name in ("buffer", "sample_rate", "left_samples_dropped")):
        return False
    incremental_cls = _INCREMENTAL_CLASSES.get(cls)
    if incremental_cls is None:
        incremental_cls = type(f"Incremental{cls.__name__}", (_IncrementalFbankMixin, cls), {"__module__": __name__})
        _INCREMENTAL_CLASSES[cls] = incremental_cls
    key = (cls, type(fe))
    if key not in _SELF_CHECKED:
        _SELF_CHECKED[key] = _self_check(mel_processor, incremental_cls)
        if not _SELF_CHECKED[key]:
            logger.warning(
                "MiniCPM-o incremental fbank differs from %s._extract_full on the probe stream; "
                "the streaming fbank stays on the full recompute",
                cls.__name__,
            )
    if not _SELF_CHECKED[key]:
        return False
    mel_processor.__class__ = incremental_cls
    return True


@dataclass(frozen=True, slots=True)
class ShadowFbank:
    """One speculative append. Weak ownership prevents both id reuse and retention of the ring."""

    owner: weakref.ReferenceType
    buffer: weakref.ReferenceType
    filters: weakref.ReferenceType
    signature: tuple[int, ...]
    chunk: np.ndarray
    window: torch.Tensor
    mel_filters: torch.Tensor
    raw: torch.Tensor
    max_mid: int = 0
    raw_prefix_max: torch.Tensor | None = None
    raw_tail_max: torch.Tensor | None = None
    raw_prefix_max_f: float | None = None
    raw_tail_max_f: float | None = None


def _same_float32_bytes(a: np.ndarray, b: np.ndarray) -> bool:
    """Bit-exact float32 byte equality (including NaN and -0.0)."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.nbytes == 0:
        return True
    if not (a.flags.c_contiguous and b.flags.c_contiguous):
        a = np.ascontiguousarray(a)
        b = np.ascontiguousarray(b)
    return memoryview(a).cast("B") == memoryview(b).cast("B")


_GPU_FBANK_LOCK = Lock()
_GPU_WIN_CACHE: dict[tuple[torch.device, int], tuple[torch.Tensor, torch.Tensor, torch.cuda.Event | None]] = {}
_GPU_MF_T_CACHE: dict[
    tuple[torch.device, int, tuple[int, ...]], tuple[torch.Tensor, torch.Tensor, torch.cuda.Event | None]
] = {}
_GPU_SCALAR_CACHE: dict[tuple[torch.device, float], tuple[torch.Tensor, torch.cuda.Event | None]] = {}
_GPU_PIN_SLOTS = 8
_GPU_PIN_RINGS: dict[int | None, tuple[list[tuple[torch.Tensor | None, torch.cuda.Event | None]], int]] = {}
_GPU_F32_STAGERS: dict[int | None, Any] = {}
_GPU_I64_STAGERS: dict[int | None, Any] = {}
_GPU_RFFT_FRAME_BUCKETS: tuple[int, ...] = (128, 256, 512, 1024, 1536, 2048, 2560, 3072, 3584, 4096, 4608, 5120)


def _try_stack_contiguous_views(tensors: Sequence[torch.Tensor]) -> torch.Tensor | None:
    """Return a read-only stack of regularly spaced slices, including interleaved mel rows."""
    n = len(tensors)
    if n < 2:
        return None
    t0 = tensors[0]
    if t0.layout != torch.strided or t0.is_quantized or not t0.numel() or t0.requires_grad:
        return None
    # Inference tensors lack _base; a view's _base can also have a different
    # dtype (e.g. complex.real). Verify storage ptr and use the slice's element units.
    storage = t0.untyped_storage()
    storage_ptr = storage.data_ptr()
    storage_nbytes = storage.nbytes()
    if storage_ptr == 0:
        return None
    dev = t0.device
    dtype = t0.dtype
    shape = t0.shape
    stride0 = t0.stride()
    off0 = t0.storage_offset()
    if tensors[1].layout != torch.strided or any(s < 0 for s in stride0):
        return None
    step = tensors[1].storage_offset() - off0
    if step <= 0:
        return None
    for i in range(1, n):
        ti = tensors[i]
        ti_storage = ti.untyped_storage()
        if (
            ti.layout != torch.strided
            or ti_storage.data_ptr() != storage_ptr
            or ti_storage.nbytes() != storage_nbytes
            or ti.device != dev
            or ti.dtype != dtype
            or ti.requires_grad
            or ti.is_conj() != t0.is_conj()
            or ti.is_neg() != t0.is_neg()
            or ti.shape != shape
            or ti.stride() != stride0
            or ti.storage_offset() != off0 + i * step
        ):
            return None
    return torch.as_strided(t0, (n, *shape), (step, *stride0), off0)


def _get_gpu_small_stager(cache: dict[int | None, Any], dtype: torch.dtype, device: torch.device) -> Any:
    dev_idx = device.index if device.index is not None else torch.accelerator.current_device_index()
    stager = cache.get(dev_idx)
    if stager is None:
        from vllm_omni.utils.device_copy import DeviceStager

        with _GPU_FBANK_LOCK:
            stager = cache.get(dev_idx)
            if stager is None:
                stager = DeviceStager(dtype=dtype, slots=16, group=4, capacity=64)
                cache[dev_idx] = stager
    return stager


def _wait_ready_event(
    ready: torch.cuda.Event | None, stream: torch.cuda.Stream
) -> tuple[bool, torch.cuda.Event | None]:
    if ready is None:
        return False, None
    if ready.query():
        return True, None
    stream.wait_event(ready)
    return False, ready


def _cached_gpu_scalar(value: float, device: torch.device) -> torch.Tensor:
    key = (device, float(value))
    stream = torch.cuda.current_stream(device)
    with _GPU_FBANK_LOCK:
        entry = _GPU_SCALAR_CACHE.get(key)
        if entry is None:
            if len(_GPU_SCALAR_CACHE) >= 32:
                _GPU_SCALAR_CACHE.clear()
            with torch.inference_mode(False):
                t = torch.tensor(float(value), dtype=torch.float32, device=device)
            ready = torch.cuda.Event()
            ready.record(stream)
            _GPU_SCALAR_CACHE[key] = (t, ready)
        else:
            t, ready = entry
            cleared, new_ready = _wait_ready_event(ready, stream)
            if cleared:
                _GPU_SCALAR_CACHE[key] = (t, new_ready)
        t.record_stream(stream)
        return t


def _get_gpu_fbank_weights_locked(
    n_fft: int,
    win: torch.Tensor,
    mf: torch.Tensor,
    device: torch.device,
    *,
    mf_immutable: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    stream = torch.cuda.current_stream(device)
    if win is _cached_hann_window(n_fft):
        wkey = (device, n_fft)
        entry_w = _GPU_WIN_CACHE.get(wkey)
        if entry_w is not None and entry_w[0] is win:
            win_gpu = entry_w[1]
            cleared, new_ready = _wait_ready_event(entry_w[2], stream)
            if cleared:
                _GPU_WIN_CACHE[wkey] = (win, win_gpu, new_ready)
        else:
            if len(_GPU_WIN_CACHE) >= 8:
                _GPU_WIN_CACHE.clear()
            with torch.inference_mode(False):
                win_gpu = win.to(device=device, dtype=torch.float32)
            ready_w = torch.cuda.Event()
            ready_w.record(stream)
            _GPU_WIN_CACHE[wkey] = (win, win_gpu, ready_w)
    else:
        win_gpu = win.to(device=device, dtype=torch.float32)

    if mf_immutable:
        mkey = (device, id(mf), tuple(mf.shape))
        entry_m = _GPU_MF_T_CACHE.get(mkey)
        if entry_m is not None and entry_m[0] is mf:
            mf_gpu_t = entry_m[1]
            cleared, new_ready = _wait_ready_event(entry_m[2], stream)
            if cleared:
                _GPU_MF_T_CACHE[mkey] = (mf, mf_gpu_t, new_ready)
        else:
            if len(_GPU_MF_T_CACHE) >= 8:
                _GPU_MF_T_CACHE.clear()
            with torch.inference_mode(False):
                mf_gpu_t = mf.T.contiguous().to(device=device, dtype=torch.float32)
            ready_m = torch.cuda.Event()
            ready_m.record(stream)
            _GPU_MF_T_CACHE[mkey] = (mf, mf_gpu_t, ready_m)
    else:
        mf_gpu_t = mf.T.contiguous().to(device=device, dtype=torch.float32)
    win_gpu.record_stream(stream)
    mf_gpu_t.record_stream(stream)
    return win_gpu, mf_gpu_t


def _fill_and_raw_log_mel_cuda_async(
    jobs: Sequence[tuple[int, bool, np.ndarray, int, int]],
    seg_len: int,
    n_fft: int,
    hop: int,
    win: torch.Tensor,
    mf: torch.Tensor,
    device: torch.device,
    *,
    mf_immutable: bool = False,
) -> torch.Tensor:
    """Fill segments directly into a contiguous pinned ring slot and run one strict-FP32 GPU STFT+mel."""
    n_jobs = len(jobs)
    need_elems = n_jobs * seg_len
    dev_idx = device.index if device.index is not None else torch.accelerator.current_device_index()
    device = torch.device(device.type, dev_idx)

    with _GPU_FBANK_LOCK, torch.accelerator.device_index(dev_idx):
        win_gpu, mf_gpu_t = _get_gpu_fbank_weights_locked(n_fft, win, mf, device, mf_immutable=mf_immutable)
        ring_state = _GPU_PIN_RINGS.get(dev_idx)
        if ring_state is None:
            ring: list[tuple[torch.Tensor | None, torch.cuda.Event | None]] = [(None, None)] * _GPU_PIN_SLOTS
            slot = 0
        else:
            ring, slot = ring_state
        for offset in range(_GPU_PIN_SLOTS):
            idx = (slot + offset) % _GPU_PIN_SLOTS
            _, cand_ev = ring[idx]
            if cand_ev is None or cand_ev.query():
                slot = idx
                break
        else:
            # All slots are in flight. Fence the original round-robin slot before writing.
            ev = ring[slot][1]
            assert ev is not None
            ev.synchronize()
        next_slot = (slot + 1) % _GPU_PIN_SLOTS
        pin, _ = ring[slot]
        if pin is None or pin.numel() < need_elems:
            with torch.inference_mode(False):
                pin = torch.empty(max(need_elems, 32 * 24000), dtype=torch.float32, device="cpu", pin_memory=True)
        host_view = pin[:need_elems].view(n_jobs, seg_len)
        host_np = host_view.numpy()
        for row_i, (_, _, buf, s_start, s_stop) in enumerate(jobs):
            _fill_stft_segment(host_np[row_i], buf, s_start, s_stop, n_fft, hop)

        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        if prev_tf32:
            torch.backends.cuda.matmul.allow_tf32 = False
        try:
            h2d_ev = torch.cuda.Event()
            # If submission or recording fails, synchronize before dropping pin so DMA never reads freed memory.
            ring[slot] = (None, None)
            try:
                x_gpu = host_view.to(device=device, non_blocking=True)
                h2d_ev.record(torch.cuda.current_stream(device))
            except BaseException:
                torch.cuda.current_stream(device).synchronize()
                raise
            ring[slot] = (pin, h2d_ev)
            _GPU_PIN_RINGS[dev_idx] = (ring, next_slot)
            spec = torch.stft(
                x_gpu,
                n_fft=n_fft,
                hop_length=hop,
                window=win_gpu,
                center=False,
                return_complex=True,
            )
            power = spec[..., :-1].abs().square_()
            with torch.autocast(device.type, enabled=False):
                mel = torch.matmul(mf_gpu_t, power)
            return torch.clamp(mel, min=1e-10).log10_()
        finally:
            if prev_tf32:
                torch.backends.cuda.matmul.allow_tf32 = True


def _select_rfft_frame_bucket(total_frames: int) -> int:
    for b in _GPU_RFFT_FRAME_BUCKETS:
        if b >= total_frames:
            return b
    return total_frames


def _fill_and_raw_log_mel_cuda_coalesced(
    seg_groups: Sequence[tuple[int, Sequence[tuple[int, bool, np.ndarray, int, int]]]],
    n_fft: int,
    hop: int,
    win: torch.Tensor,
    mf: torch.Tensor,
    device: torch.device,
    *,
    mf_immutable: bool = False,
) -> list[torch.Tensor]:
    """Coalesce mixed-length STFT groups into one H2D + one prewarmed bucketed RFFT + one FP32 mel GEMM."""
    dev_idx = device.index if device.index is not None else torch.accelerator.current_device_index()
    device = torch.device(device.type, dev_idx)
    meta: list[tuple[int, int, int, int, int]] = []
    need_elems = 0
    total_frames = 0
    for seg_len, jobs in seg_groups:
        n_jobs = len(jobs)
        n_frames = (seg_len - n_fft) // hop
        meta.append((n_jobs, seg_len, n_frames, need_elems, need_elems + n_jobs * seg_len))
        need_elems += n_jobs * seg_len
        total_frames += n_jobs * n_frames
    bucket_frames = _select_rfft_frame_bucket(total_frames)

    with _GPU_FBANK_LOCK, torch.accelerator.device_index(dev_idx):
        win_gpu, mf_gpu_t = _get_gpu_fbank_weights_locked(n_fft, win, mf, device, mf_immutable=mf_immutable)
        ring_state = _GPU_PIN_RINGS.get(dev_idx)
        if ring_state is None:
            ring: list[tuple[torch.Tensor | None, torch.cuda.Event | None]] = [(None, None)] * _GPU_PIN_SLOTS
            slot = 0
        else:
            ring, slot = ring_state
        for offset in range(_GPU_PIN_SLOTS):
            idx = (slot + offset) % _GPU_PIN_SLOTS
            _, cand_ev = ring[idx]
            if cand_ev is None or cand_ev.query():
                slot = idx
                break
        else:
            ev = ring[slot][1]
            assert ev is not None
            ev.synchronize()
        next_slot = (slot + 1) % _GPU_PIN_SLOTS
        pin, _ = ring[slot]
        if pin is None or pin.numel() < need_elems:
            with torch.inference_mode(False):
                pin = torch.empty(max(need_elems, 32 * 24000), dtype=torch.float32, device="cpu", pin_memory=True)
        host_view = pin[:need_elems]
        host_np = host_view.numpy()
        for (_, jobs), (n_jobs, seg_len, _nf, s0, s1) in zip(seg_groups, meta, strict=True):
            grp_np = host_np[s0:s1].reshape(n_jobs, seg_len)
            for row_i, (_, _, buf, s_start, s_stop) in enumerate(jobs):
                _fill_stft_segment(grp_np[row_i], buf, s_start, s_stop, n_fft, hop)

        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        if prev_tf32:
            torch.backends.cuda.matmul.allow_tf32 = False
        try:
            h2d_ev = torch.cuda.Event()
            ring[slot] = (None, None)
            x_flat_gpu = host_view.to(device=device, non_blocking=True)
            h2d_ev.record(torch.cuda.current_stream(device))
            ring[slot] = (pin, h2d_ev)
            _GPU_PIN_RINGS[dev_idx] = (ring, next_slot)

            frame_buf = torch.empty((bucket_frames, n_fft), dtype=torch.float32, device=device)
            cursor = 0
            for n_jobs, seg_len, n_frames, s0, s1 in meta:
                n_group_frames = n_jobs * n_frames
                xv = x_flat_gpu[s0:s1].view(n_jobs, seg_len)
                unfolded = xv.unfold(1, n_fft, hop)[:, :n_frames, :]
                torch.mul(
                    unfolded.reshape(n_group_frames, n_fft),
                    win_gpu,
                    out=frame_buf[cursor : cursor + n_group_frames],
                )
                cursor += n_group_frames
            if bucket_frames > total_frames:
                frame_buf[total_frames:].zero_()
            spec = torch.fft.rfft(frame_buf, n=n_fft, dim=-1)[:total_frames]
            power = spec.abs().square_().transpose(0, 1)
            with torch.autocast(device.type, enabled=False):
                mel = torch.matmul(mf_gpu_t, power)
            raw = torch.clamp(mel, min=1e-10).log10_()
        except BaseException:
            # If submission or recording failed after the copy was queued, do
            # not release the pinned source until the owner stream is drained.
            # The ring entry is deliberately discarded after synchronization;
            # a failed call must not retain a possibly invalid slab.
            torch.cuda.current_stream(device).synchronize()
            ring[slot] = (None, None)
            _GPU_PIN_RINGS[dev_idx] = (ring, next_slot)
            raise
        finally:
            if prev_tf32:
                torch.backends.cuda.matmul.allow_tf32 = True

    n_mels = int(raw.shape[0])
    outs: list[torch.Tensor] = []
    cursor = 0
    for n_jobs, _seg_len, n_frames, _s0, _s1 in meta:
        n_group_frames = n_jobs * n_frames
        outs.append(raw[:, cursor : cursor + n_group_frames].view(n_mels, n_jobs, n_frames).transpose(0, 1))
        cursor += n_group_frames
    return outs


def _fbank_warmup_frames(first: int, step: int) -> tuple[int, ...]:
    """Return the first and steady segment sizes for hop-aligned streaming chunks."""
    phases = _ALIGN_FRAMES // math.gcd(step, _ALIGN_FRAMES)
    sizes = [first]
    for i in range(phases):
        frames = first + i * step
        start = max(0, frames // _ALIGN_FRAMES - 1) * _ALIGN_FRAMES
        sizes.append(frames + step - start)
    return tuple(dict.fromkeys(sizes))


@torch.no_grad()
def warmup_gpu_fbank(
    device: torch.device | str,
    *,
    n_fft: int = 400,
    hop: int = 160,
    mel_filters: np.ndarray | None = None,
    max_batch: int = 32,
    first_frames: int = 103,
    chunk_frames: int = 100,
    n_samples: int = 480000,
    out_dtype: torch.dtype | None = torch.bfloat16,
) -> bool:
    """Pre-allocate GPU fbank pinned ring slots, host ring pool, and warm cuFFT/cuBLAS plans."""
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return False
    dev_idx = dev.index if dev.index is not None else torch.accelerator.current_device_index()
    if dev_idx >= torch.accelerator.device_count() or min(n_fft, hop, first_frames, chunk_frames, max_batch) <= 0:
        return False
    dev = torch.device(dev.type, dev_idx)
    with torch.accelerator.device_index(dev_idx):
        if torch.cuda.is_current_stream_capturing():
            return False
    n_mels = int(mel_filters.shape[1]) if isinstance(mel_filters, np.ndarray) and mel_filters.ndim == 2 else 80
    mf_t = (
        _shared_mel_filters_f32(mel_filters)
        if isinstance(mel_filters, np.ndarray) and mel_filters.ndim == 2
        else torch.zeros((n_fft // 2 + 1, n_mels), dtype=torch.float32, device="cpu")
    )
    mf_imm = isinstance(mel_filters, np.ndarray) and _is_bytes_backed(mel_filters)
    win = _cached_hann_window(n_fft)
    batch = max(1, min(int(max_batch), 32))
    sizes = _fbank_warmup_frames(first_frames, chunk_frames)
    # A post-slide update can submit both the aligned left edge and the new
    # right edge for every session.  Warm the worst-case two-segment batch so
    # the first slide does not grow a pinned slab in the request path.
    left_seg_len = _stft_segment_len(0, _ALIGN_FRAMES, n_fft, hop)
    pin_elems = batch * (max(sizes) * hop + n_fft + left_seg_len)
    with _GPU_FBANK_LOCK, torch.accelerator.device_index(dev_idx), torch.autocast(dev.type, enabled=False):
        win_gpu, mf_gpu_t = _get_gpu_fbank_weights_locked(n_fft, win, mf_t, dev, mf_immutable=mf_imm)
        ring_state = _GPU_PIN_RINGS.get(dev_idx)
        if ring_state is None:
            ring: list[tuple[torch.Tensor | None, torch.cuda.Event | None]] = [(None, None)] * _GPU_PIN_SLOTS
            slot = 0
        else:
            current_ring, slot = ring_state
            ring = current_ring.copy()
        for i in range(_GPU_PIN_SLOTS):
            pin, ev = ring[i]
            if pin is None or pin.numel() < pin_elems:
                if ev is not None and not ev.query():
                    ev.synchronize()
                with torch.inference_mode(False):
                    pin = torch.empty(pin_elems, dtype=torch.float32, device="cpu", pin_memory=True)
                ring[i] = (pin, None)
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        if prev_tf32:
            torch.backends.cuda.matmul.allow_tf32 = False
        try:
            max_frames_needed = batch * (max(sizes) + _ALIGN_FRAMES)
            max_bucket = _select_rfft_frame_bucket(max_frames_needed)
            warmup_rfft_buckets = tuple(b for b in _GPU_RFFT_FRAME_BUCKETS if b <= max_bucket)
            if max_bucket not in warmup_rfft_buckets:
                warmup_rfft_buckets = (*warmup_rfft_buckets, max_bucket)
            warmed_2d_cols: set[int] = set()
            for fb in warmup_rfft_buckets:
                dummy_f = torch.zeros((fb, n_fft), dtype=torch.float32, device=dev)
                spec_b = torch.fft.rfft(dummy_f, n=n_fft, dim=-1)
                power_b = spec_b.abs().square_().transpose(0, 1)
                _ = torch.matmul(mf_gpu_t, power_b)
                warmed_2d_cols.add(fb)
            for n_frames in sizes:
                total_2d = batch * n_frames
                if total_2d not in warmed_2d_cols:
                    power_2d = torch.zeros((total_2d, n_fft // 2 + 1), dtype=torch.float32, device=dev).T
                    _ = torch.matmul(mf_gpu_t, power_2d)
                    warmed_2d_cols.add(total_2d)
                seg_len = n_frames * hop + n_fft
                x_gpu = torch.zeros((batch, seg_len), dtype=torch.float32, device=dev)
                spec = torch.stft(x_gpu, n_fft=n_fft, hop_length=hop, window=win_gpu, center=False, return_complex=True)
                power = spec[..., :-1].abs().square_()
                mel = torch.matmul(mf_gpu_t, power)
                raw = torch.clamp(mel, min=1e-10).log10_()
                mid = max(1, (n_frames // _ALIGN_FRAMES - 1) * _ALIGN_FRAMES)
                s_max = raw[:, :, :mid].amax(dim=(1, 2))
                t_max = raw[:, :, mid:].amax(dim=(1, 2)) if mid < n_frames else s_max
                fl = (torch.maximum(s_max, t_max) - 8.0).view(-1, 1, 1)
                normed = torch.maximum(raw[:, :, :chunk_frames].contiguous(), fl).add_(4.0).div_(4.0)
                if out_dtype is not None and out_dtype != torch.float32:
                    _ = normed.to(out_dtype)
            torch.cuda.current_stream(dev).synchronize()
            _GPU_PIN_RINGS[dev_idx] = (ring, slot)
        finally:
            if prev_tf32:
                torch.backends.cuda.matmul.allow_tf32 = True
    with torch.accelerator.device_index(dev_idx):
        _ = _cached_gpu_scalar(-10.0, dev)
        torch.cuda.current_stream(dev).synchronize()
    f32_stager = _get_gpu_small_stager(_GPU_F32_STAGERS, torch.float32, dev)
    i64_stager = _get_gpu_small_stager(_GPU_I64_STAGERS, torch.int64, dev)
    with torch.accelerator.device_index(dev_idx), torch.inference_mode(False):
        zero_f32 = np.zeros(64, dtype=np.float32)
        zero_i64 = np.zeros(64, dtype=np.int64)
        for _ in range(4):
            _ = f32_stager(zero_f32, dev)
            _ = i64_stager(zero_i64, dev)
        torch.cuda.current_stream(dev).synchronize()
    if n_samples > 0:
        ring_needed = int(n_samples) + 32768
        target_rings = min(batch, _IFB_POOL_CAP_PER_KEY)
        with _IFB_POOL_LOCK:
            existing_n = len(_IFB_RING_POOL.get(ring_needed, ()))
        missing = target_rings - existing_n
        if missing > 0:
            prefaulted: list[np.ndarray] = []
            for _ in range(missing):
                arr = np.empty(ring_needed, dtype=np.float32)
                arr[::1024] = 0.0
                prefaulted.append(arr)
            with _IFB_POOL_LOCK:
                bucket = _IFB_RING_POOL.setdefault(ring_needed, [])
                for arr in prefaulted:
                    if len(bucket) >= target_rings:
                        break
                    bucket.append(arr)
    return True


def _shadow_signature(proc: Any, n_fft: int, hop: int) -> tuple[int, ...]:
    return (len(proc.buffer), proc.left_samples_dropped, proc.chunk_count, proc._ifb_valid, n_fft, hop)


def _batch_raw_log_mel(arr: np.ndarray, n_fft: int, hop: int, win: torch.Tensor, mf: torch.Tensor) -> torch.Tensor:
    """Use the same frame layout and projection for speculative and scheduled jobs."""
    spec = torch.stft(torch.from_numpy(arr), n_fft=n_fft, hop_length=hop, window=win, center=False, return_complex=True)
    power = spec.transpose(1, 2).abs().square_()[:, :-1, :].transpose(1, 2)
    if len(arr) > 1 and power.shape[-1] == 1:
        # Batched GEMV can round differently from the serial single-frame projection.
        mel = torch.cat([mf.T @ row for row in power.split(1)])
    else:
        mel = mf.T @ power
    return torch.clamp(mel, min=1e-10).log10_()


@torch.no_grad()
def precompute_incremental_fbank_shadow_batch(
    items: Sequence[tuple[Any, np.ndarray]],
    *,
    existing: dict[int, ShadowFbank] | None = None,
) -> dict[int, ShadowFbank]:
    """Compute only the raw tail. The scheduled append still owns sliding and normalization."""
    out: dict[int, ShadowFbank] = {}
    snapshots: dict[int, bytes] = {}
    if not items:
        return out

    extractor_counts = Counter(id(getattr(proc, "feature_extractor", None)) for proc, _ in items)
    groups: dict[
        tuple[int, int, int, int],
        tuple[torch.Tensor, torch.Tensor, list[tuple[Any, np.ndarray, int, int]]],
    ] = {}

    for proc, audio_chunk in items:
        if not isinstance(proc, _IncrementalFbankMixin):
            continue
        if getattr(proc, "_ifb_cache_owner", None) is not proc:
            continue
        ok, feature_hop = proc._ifb_supports_process_contract()
        if not ok or extractor_counts[id(proc.feature_extractor)] != 1:
            continue
        fe = proc.feature_extractor
        n_fft = int(fe.n_fft)
        hop = feature_hop
        win = proc._ifb_window
        mf = proc._ifb_mel_filters
        if (
            win is None
            or mf is None
            or win.numel() != n_fft
            or proc._ifb_hop != hop
            or proc._ifb_filter_source is not fe.mel_filters
        ):
            continue
        # A zero-copy FP32 tensor already sees mutations. Converted banks and
        # copies of read-only views must wait for the owner's next refresh.
        if mf.data_ptr() != fe.mel_filters.ctypes.data and proc._ifb_filter_snapshot != _mutable_filter_snapshot(
            fe.mel_filters, snapshots
        ):
            continue
        old_buf = proc.buffer
        if old_buf is not proc._ifb_owned_buf or old_buf.flags.writeable or len(old_buf) < n_fft:
            continue
        chunk_f32 = np.asarray(audio_chunk, dtype=np.float32)
        if chunk_f32.ndim != 1 or len(chunk_f32) == 0:
            continue
        new_len = len(old_buf) + len(chunk_f32)
        # Only precompute non-sliding appends so _maybe_slide_buffer() is guaranteed a no-op.
        if new_len > int(fe.n_samples):
            continue
        valid = int(proc._ifb_valid)
        if valid <= 0:
            continue
        frames = new_len // hop
        start = valid // _ALIGN_FRAMES * _ALIGN_FRAMES
        if frames <= start:
            continue
        if start * hop - (n_fft // 2) < 0:
            continue
        if max(0, frames * hop + (n_fft // 2) - new_len) >= len(chunk_f32):
            continue
        cached = existing.get(id(proc)) if existing else None
        if (
            cached is not None
            and cached.owner() is proc
            and cached.buffer() is old_buf
            and cached.filters() is fe.mel_filters
            and cached.signature == (*_shadow_signature(proc, n_fft, hop), start, frames)
            and _same_float32_bytes(cached.chunk, chunk_f32)
            and torch.equal(cached.window, win)
            and torch.equal(cached.mel_filters, mf)
            and cached.raw.dtype
            == (torch.get_autocast_dtype("cpu") if torch.is_autocast_enabled("cpu") else torch.float32)
        ):
            out[id(proc)] = cached
            continue
        seg_len = _stft_segment_len(start, frames, n_fft, hop)
        key = (n_fft, hop, id(fe.mel_filters), seg_len)
        groups.setdefault(key, (win, mf, []))[2].append((proc, chunk_f32, start, frames))

    for (n_fft, hop, _mf_key, seg_len), (win, mf, jobs) in groups.items():
        if _is_bytes_backed(jobs[0][0].feature_extractor.mel_filters) and win is _cached_hann_window(n_fft):
            window, filters = win, mf
        else:
            window, filters = win.clone(), mf.clone()
        valid_jobs = []
        arr = np.empty((len(jobs), seg_len), dtype=np.float32)
        for proc, chunk_f32, start, frames in jobs:
            old_buf = proc.buffer
            # A read-only view can still have writable aliases. Only borrow immutable PCM.
            owner = chunk_f32.base
            while isinstance(owner, np.ndarray):
                owner = owner.base
            if chunk_f32.flags.c_contiguous and isinstance(owner, bytes):
                chunk = chunk_f32
            else:
                chunk = np.frombuffer(chunk_f32.tobytes(), dtype=np.float32)
            if _fill_stft_segment_concat(arr[len(valid_jobs)], old_buf, chunk, start, frames, n_fft, hop):
                sig = (*_shadow_signature(proc, n_fft, hop), start, frames)
                valid_jobs.append((proc, old_buf, sig, chunk))
        if not valid_jobs:
            continue
        raw_lm = _batch_raw_log_mel(arr[: len(valid_jobs)], n_fft, hop, window, filters)
        for slot, (proc, old_buf, sig, chunk) in enumerate(valid_jobs):
            raw_slot = raw_lm[slot].clone()
            new_len = len(old_buf) + len(chunk)
            start, frames = sig[-2], sig[-1]
            valid_after = min((new_len - n_fft // 2) // hop + 1, frames - _ALIGN_FRAMES)
            guard_end = (valid_after - 1) * hop + n_fft // 2
            if guard_end < n_fft:
                valid_after = 0
            mid = (valid_after // _ALIGN_FRAMES * _ALIGN_FRAMES) - start
            if 0 < mid < frames - start and raw_slot.numel():
                pmax = raw_slot[:, :mid].max()
                tmax = raw_slot[:, mid:].max()
                pmax_f: float | None = float(pmax.item())
                tmax_f: float | None = float(tmax.item())
            else:
                mid, pmax, tmax, pmax_f, tmax_f = 0, None, None, None, None
            out[id(proc)] = ShadowFbank(
                weakref.ref(proc),
                weakref.ref(old_buf),
                weakref.ref(proc.feature_extractor.mel_filters),
                sig,
                chunk,
                window,
                filters,
                raw_slot,
                mid,
                pmax,
                tmax,
                pmax_f,
                tmax_f,
            )
    return out


def _batch_log_maxima(
    log_buf: torch.Tensor,
    raw: torch.Tensor,
    start: int,
    frames: int,
    new_end: int,
    prefix: torch.Tensor | None,
    cached_max: tuple[int, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return the full and stable-prefix maxima after writing the raw tail into the FP32 buffer."""
    mid = new_end - start
    if (
        ((start == 0 and prefix is None) or (start > 0 and prefix is not None))
        and 0 < mid < frames - start
        and raw.dtype == log_buf.dtype
        and raw.shape == (log_buf.shape[1], frames - start)
        and raw.numel()
    ):
        if cached_max is not None and cached_max[0] == mid:
            stable = cached_max[1]
            tail_max = cached_max[2]
        else:
            stable = raw[:, :mid].max()
            tail_max = raw[:, mid:].max()
        if prefix is not None:
            stable = torch.maximum(prefix, stable)
        full = torch.maximum(stable, tail_max)
        # Tied signed zeros and NaN payloads can depend on reduction order.
        if abs(stable.item()) > 0 and abs(full.item()) > 0:
            return full, stable

    if start > 0 and prefix is not None:
        full = torch.maximum(prefix, log_buf[:, :, start:frames].max())
    else:
        full = log_buf[:, :, :frames].max()
    if new_end <= 0:
        return full, None
    if prefix is None or new_end < start:
        return full, log_buf[:, :, :new_end].max()
    if new_end > start:
        prefix = torch.maximum(prefix, log_buf[:, :, start:new_end].max())
    return full, prefix


def _slice_lazy_segs(
    segs: list[tuple[int, int, torch.Tensor]] | None,
    emit_s: int,
    emit_e: int,
    start: int,
    frames: int,
    mr_target: torch.Tensor,
    device: torch.device,
) -> torch.Tensor | None:
    """Assemble ``[emit_s, emit_e)`` directly on ``device`` without ``log_buf`` materialization."""
    if (
        not 0 <= emit_s < emit_e <= frames
        or not 0 <= start <= frames
        or mr_target.device != device
        or mr_target.dtype != torch.float32
        or mr_target.ndim != 2
        or mr_target.shape[1] != frames - start
    ):
        return None
    if emit_s >= start:
        return mr_target[:, emit_s - start : emit_e - start]
    if not segs or segs[-1][:2] != (start, frames):
        return None
    # Walk backwards across contiguous non-overlapping FP32 segments on ``device`` covering [emit_s, start).
    parts: list[torch.Tensor] = []
    if emit_e > start:
        parts.append(mr_target[:, : emit_e - start])
    cursor = min(start, emit_e)
    cur_stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
    # The last entry of segs is (start, frames, mr); scan preceding entries in reverse.
    for i in range(len(segs) - 2, -1, -1):
        seg_s, seg_e, seg_t = segs[i]
        if seg_s == seg_e or seg_s >= cursor:
            continue
        if (
            seg_s < 0
            or seg_e < cursor
            or seg_t.device != device
            or seg_t.dtype != torch.float32
            or seg_t.shape != (mr_target.shape[0], seg_e - seg_s)
        ):
            return None
        if cur_stream is not None and seg_t.is_cuda:
            seg_t.record_stream(cur_stream)
        take_s = max(emit_s, seg_s)
        parts.append(seg_t[:, take_s - seg_s : cursor - seg_s])
        cursor = take_s
        if cursor == emit_s:
            break
    if cursor != emit_s:
        return None
    parts.reverse()
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)


@torch.no_grad()
def process_incremental_fbank_cpu_batch(
    items: Sequence[tuple[Any, np.ndarray]],
    *,
    shadow_cache: dict[int, ShadowFbank] | None = None,
    device: torch.device | None = None,
    out_dtype: torch.dtype | None = None,
) -> list[tuple[torch.Tensor, dict[str, Any]] | None]:
    """Group uniform STFT segments; uses zero-sync strict FP32 CUDA when ``device`` is CUDA."""
    results: list[tuple[torch.Tensor, dict[str, Any]] | None] = [None] * len(items)
    if not items:
        return results

    extractor_counts = Counter(id(getattr(proc, "feature_extractor", None)) for proc, _ in items)
    pending: list[tuple[Any, ...]] = []
    snapshots: dict[int, bytes] = {}
    win_eq_cache: dict[tuple[int, int, tuple[int, ...], tuple[int, ...], torch.dtype], bool] = {}
    mf_eq_cache: dict[tuple[int, int, tuple[int, ...], tuple[int, ...], torch.dtype], bool] = {}
    cpu_autocast = torch.is_autocast_enabled("cpu")
    expected_raw_dtype = torch.get_autocast_dtype("cpu") if cpu_autocast else torch.float32
    use_cuda = device is not None and device.type == "cuda" and not cpu_autocast and torch.cuda.is_available()
    if use_cuda and device is not None:
        if device.index is None:
            device = torch.device(device.type, torch.accelerator.current_device_index())
        with torch.accelerator.device_index(device.index):
            use_cuda = not torch.cuda.is_current_stream_capturing()
    gpu_out_dtype = out_dtype if out_dtype is not None else torch.float32
    gpu_stream = torch.cuda.current_stream(device) if use_cuda else None

    for idx, (proc, audio_chunk) in enumerate(items):
        if not isinstance(proc, _IncrementalFbankMixin):
            continue
        fe = getattr(proc, "feature_extractor", None)
        if fe is None or extractor_counts[id(fe)] != 1:
            continue
        proc._ifb_ensure_cache_owner()
        previous = proc._ifb_last_gpu_stream
        if previous is not None and gpu_stream is not None and previous.device != gpu_stream.device:
            # Replay old lazy frames on their source device before migrating.
            if proc._ifb_lazy_segs and proc._ifb_log_shape is not None:
                proc._ifb_materialize_log_spec(*proc._ifb_log_shape)
        else:
            proc._ifb_wait_for_gpu(gpu_stream)
        pdict = proc.__dict__
        ckey = (
            type(proc),
            fe,
            getattr(fe, "n_fft", None),
            getattr(fe, "hop_length", None),
            getattr(fe, "n_samples", None),
            id(getattr(fe, "mel_filters", None)),
            getattr(fe, "dither", 0.0),
            getattr(fe, "sampling_rate", None),
            getattr(proc, "hop_length", None),
            getattr(proc, "sample_rate", None),
            getattr(proc, "chunk_frames", None),
            getattr(proc, "cnn_redundancy_frames", None),
            "_extract_full" in pdict,
            "_maybe_slide_buffer" in pdict,
            "_stable_frames_count" in pdict,
        )
        if proc._ifb_contract_key != ckey:
            ok, feature_hop = proc._ifb_supports_process_contract()
            if not ok:
                continue
            proc._ifb_contract_key = ckey
            proc._ifb_contract_hop = feature_hop
        else:
            buf_chk = proc.buffer
            if not (isinstance(buf_chk, np.ndarray) and buf_chk.ndim == 1 and buf_chk.dtype == np.float32):
                continue
            feature_hop = proc._ifb_contract_hop
        n_fft = int(fe.n_fft)
        chunk_f32 = (
            audio_chunk
            if isinstance(audio_chunk, np.ndarray) and audio_chunk.dtype == np.float32
            else np.asarray(audio_chunk, dtype=np.float32)
        )
        if chunk_f32.ndim != 1 or len(proc.buffer) + len(chunk_f32) < n_fft:
            continue

        cached = shadow_cache.pop(id(proc), None) if shadow_cache else None
        if cached is not None:
            chunk_c = chunk_f32 if chunk_f32.flags.c_contiguous else np.ascontiguousarray(chunk_f32)
            same_chunk = (
                cached.chunk is chunk_c
                or (
                    _is_bytes_backed(chunk_c)
                    and cached.chunk.shape == chunk_c.shape
                    and cached.chunk.ctypes.data == chunk_c.ctypes.data
                )
                or _same_float32_bytes(cached.chunk, chunk_c)
            )
            if (
                cached.owner() is not proc
                or cached.buffer() is not proc.buffer
                or cached.filters() is not fe.mel_filters
                or cached.signature[:-2] != _shadow_signature(proc, n_fft, feature_hop)
                or not same_chunk
            ):
                cached = None

        proc.chunk_count += 1
        trusted = proc._ifb_append_and_slide(chunk_f32, max_samples=int(fe.n_samples))
        buffer = proc.buffer
        if not proc._ifb_can_fast_extract(fe, buffer):
            mel_full = proc._extract_full()
            T_full = mel_full.shape[-1]
            stable_T = min(T_full, proc._stable_frames_count())
            stable_T_global = proc.base_T + stable_T
            core_s = proc.last_emitted_T
            core_e = core_s + proc.chunk_frames
            if stable_T_global >= core_e + proc.cnn_redundancy_frames:
                es = max(0, min(max(0, core_s - proc.cnn_redundancy_frames) - proc.base_T, T_full))
                ee = max(es, min((core_e + proc.cnn_redundancy_frames) - proc.base_T, T_full))
                mel_out = mel_full[:, :, es:ee]
                proc.last_emitted_T = core_e
            else:
                mel_out = mel_full[:, :, 0:0]
            proc.total_samples_processed += len(audio_chunk)
            proc.is_first = False
            results[idx] = (
                mel_out,
                {
                    "type": "exact_chunk",
                    "chunk_number": proc.chunk_count,
                    "emitted_frames": mel_out.shape[-1],
                    "stable_T": stable_T,
                    "T_full": T_full,
                    "base_T": proc.base_T,
                    "stable_T_global": stable_T_global,
                    "buffer_len_samples": int(buffer.shape[0]),
                    "left_samples_dropped": proc.left_samples_dropped,
                    "core_start": core_s,
                    "core_end": core_e,
                },
            )
            continue

        if len(buffer) < 5 * proc.sample_rate:
            fe.set_spac_log_norm(log_floor_db=-10)
        else:
            fe.set_spac_log_norm(dynamic_range_db=8)

        hop = feature_hop
        n_mels, max_frames, _ = proc._ifb_prepare_filters(fe, n_fft, hop, snapshots)
        frames = len(buffer) // hop
        stable_T = min(frames, proc._stable_frames_count())
        stable_T_global = proc.base_T + stable_T
        core_s = proc.last_emitted_T
        core_e = core_s + proc.chunk_frames
        if stable_T_global >= core_e + proc.cnn_redundancy_frames:
            emit_s = max(0, min(max(0, core_s - proc.cnn_redundancy_frames) - proc.base_T, frames))
            emit_e = max(emit_s, min((core_e + proc.cnn_redundancy_frames) - proc.base_T, frames))
            proc.last_emitted_T = core_e
        else:
            emit_s, emit_e = 0, 0
        proc.total_samples_processed += len(audio_chunk)
        proc.is_first = False

        shift = int(proc.left_samples_dropped) - proc._ifb_dropped
        if (
            trusted
            and shift == 0
            and proc._ifb_valid > 0
            and len(buffer) >= proc._ifb_length
            and (proc._ifb_valid - 1) * hop + n_fft // 2 >= n_fft
        ):
            rebased_valid = proc._ifb_valid
            proc._ifb_valid = 0
            rebased_nonzero = proc._ifb_guard_nonzero
            prev_guard_matched = 0
            need_left = False
            log_buf: torch.Tensor | None = None
        elif proc._ifb_valid == 0:
            proc._ifb_prefix_max = None
            proc._ifb_prefix_max_f = None
            proc._ifb_prefix_max_gpu = None
            proc._ifb_prefix_max_end = 0
            rebased_valid = 0
            rebased_nonzero = False
            prev_guard_matched = 0
            need_left = False
            log_buf = None
        else:
            log_buf = proc._ifb_materialize_log_spec(n_mels, max_frames)
            rebased_valid, rebased_nonzero, prev_guard_matched = proc._ifb_rebase(
                buffer, n_fft, hop, log_buf, trusted_append=trusted, defer_left=True
            )
            need_left = rebased_valid > 0 and shift != 0

        if not rebased_nonzero and not np.any(buffer):
            proc._ifb_valid = 0
            proc._ifb_guard = None
            proc._ifb_guard_nonzero = False
            proc._ifb_prefix_max = None
            proc._ifb_prefix_max_f = None
            proc._ifb_prefix_max_gpu = None
            proc._ifb_prefix_max_end = 0
            proc._ifb_lazy_segs = None
            out_len = max(0, emit_e - emit_s)
            mel_out = torch.from_numpy(np.full((1, n_mels, out_len), -1.5, dtype=np.float32))
            results[idx] = (
                mel_out,
                {
                    "type": "exact_chunk",
                    "chunk_number": proc.chunk_count,
                    "emitted_frames": out_len,
                    "stable_T": stable_T,
                    "T_full": frames,
                    "base_T": proc.base_T,
                    "stable_T_global": stable_T_global,
                    "buffer_len_samples": int(buffer.shape[0]),
                    "left_samples_dropped": proc.left_samples_dropped,
                    "core_start": core_s,
                    "core_end": core_e,
                },
            )
            continue

        start = rebased_valid // _ALIGN_FRAMES * _ALIGN_FRAMES
        shadow_hit: torch.Tensor | None = None
        shadow_max: tuple[int, torch.Tensor, torch.Tensor, float | None, float | None] | None = None
        if (
            cached is not None
            and trusted
            and not need_left
            and cached.signature[-2:] == (start, frames)
            and cached.raw.shape == (n_mels, frames - start)
            and cached.raw.dtype == expected_raw_dtype
            and cached.filters() is fe.mel_filters
        ):
            win_ok = cached.window is proc._ifb_window
            if not win_ok:
                wkey = (
                    id(cached.window),
                    proc._ifb_window.data_ptr(),
                    tuple(proc._ifb_window.shape),
                    tuple(proc._ifb_window.stride()),
                    proc._ifb_window.dtype,
                )
                win_ok = win_eq_cache.get(wkey)
                if win_ok is None:
                    win_ok = torch.equal(cached.window, proc._ifb_window)
                    win_eq_cache[wkey] = win_ok
            if win_ok:
                mf_ok = cached.mel_filters is proc._ifb_mel_filters
                if not mf_ok:
                    mkey = (
                        id(cached.mel_filters),
                        proc._ifb_mel_filters.data_ptr(),
                        tuple(proc._ifb_mel_filters.shape),
                        tuple(proc._ifb_mel_filters.stride()),
                        proc._ifb_mel_filters.dtype,
                    )
                    mf_ok = mf_eq_cache.get(mkey)
                    if mf_ok is None:
                        mf_ok = torch.equal(cached.mel_filters, proc._ifb_mel_filters)
                        mf_eq_cache[mkey] = mf_ok
                if mf_ok:
                    shadow_hit = cached.raw
                    if cached.max_mid > 0 and cached.raw_prefix_max is not None and cached.raw_tail_max is not None:
                        shadow_max = (
                            cached.max_mid,
                            cached.raw_prefix_max,
                            cached.raw_tail_max,
                            cached.raw_prefix_max_f,
                            cached.raw_tail_max_f,
                        )
        seg_main_len = _stft_segment_len(start, frames, n_fft, hop)
        seg_left_len = _stft_segment_len(0, _ALIGN_FRAMES, n_fft, hop) if need_left else 0
        pending.append(
            (
                idx,
                proc,
                fe,
                log_buf,
                n_mels,
                max_frames,
                n_fft,
                hop,
                frames,
                start,
                emit_s,
                emit_e,
                trusted,
                rebased_nonzero,
                prev_guard_matched,
                core_s,
                core_e,
                stable_T,
                stable_T_global,
                seg_main_len,
                seg_left_len,
                shadow_hit,
                shadow_max,
            )
        )

    if not pending:
        return results

    main_raw: list[torch.Tensor | None] = [None] * len(pending)
    left_raw: list[torch.Tensor | None] = [None] * len(pending)
    gpu_max_pair: list[tuple[int, torch.Tensor, torch.Tensor] | None] = [None] * len(pending)
    # Match the original FFT and GEMM shapes. Padding changes cuBLAS tiling
    # and a single FP32 rounding difference can cross a BF16 midpoint.
    groups: dict[
        tuple[int, int, int, int],
        tuple[torch.Tensor, torch.Tensor, bool, list[tuple[int, bool, np.ndarray, int, int]]],
    ] = {}
    for e_idx, entry in enumerate(pending):
        proc = entry[1]
        n_fft, hop, frames, start = entry[6], entry[7], entry[8], entry[9]
        seg_main_len, seg_left_len, shadow_hit = entry[19], entry[20], entry[21]
        win = proc._ifb_window
        mf = proc._ifb_mel_filters
        assert win is not None and mf is not None
        mf_raw = proc.feature_extractor.mel_filters
        mf_key = id(mf_raw)
        mf_imm = _is_bytes_backed(mf_raw)
        if shadow_hit is not None:
            main_raw[e_idx] = shadow_hit
        else:
            key_m = (n_fft, hop, mf_key, seg_main_len)
            groups.setdefault(key_m, (win, mf, mf_imm, []))[3].append((e_idx, False, proc.buffer, start, frames))
        if seg_left_len > 0:
            key_l = (n_fft, hop, mf_key, seg_left_len)
            groups.setdefault(key_l, (win, mf, mf_imm, []))[3].append((e_idx, True, proc.buffer, 0, _ALIGN_FRAMES))

    if use_cuda and device is not None and groups:
        cuda_super: dict[
            tuple[int, int, int, int],
            tuple[torch.Tensor, torch.Tensor, bool, list[tuple[int, list[tuple[int, bool, np.ndarray, int, int]]]]],
        ] = {}
        for (n_fft, hop, mf_key, seg_len), (win, mf, mf_imm, jobs) in groups.items():
            skey = (n_fft, hop, mf_key, id(win))
            entry_s = cuda_super.get(skey)
            if entry_s is None:
                cuda_super[skey] = (win, mf, mf_imm, [(seg_len, jobs)])
            else:
                entry_s[3].append((seg_len, jobs))
        for (n_fft, hop, _mf_key, _win_id), (win, mf, mf_imm, seg_groups) in cuda_super.items():
            can_coalesce = (
                win.dtype == torch.float32
                and win.ndim == 1
                and int(win.shape[0]) == n_fft
                and all(seg_len > n_fft and (seg_len - n_fft) // hop > 0 for seg_len, _ in seg_groups)
            )
            if can_coalesce:
                raw_list = _fill_and_raw_log_mel_cuda_coalesced(
                    seg_groups, n_fft, hop, win, mf, device, mf_immutable=mf_imm
                )
            else:
                raw_list = [
                    _fill_and_raw_log_mel_cuda_async(jobs, seg_len, n_fft, hop, win, mf, device, mf_immutable=mf_imm)
                    for seg_len, jobs in seg_groups
                ]
            for (seg_len, jobs), raw_lm in zip(seg_groups, raw_list, strict=True):
                frames_in_job = (seg_len - n_fft) // hop
                mid = (frames_in_job // _ALIGN_FRAMES - 1) * _ALIGN_FRAMES
                if mid > 0 and n_fft // 2 <= _ALIGN_FRAMES * hop:
                    stable = raw_lm[:, :, :mid].amax(dim=(1, 2))
                    tail = raw_lm[:, :, mid:].amax(dim=(1, 2))
                    for slot, (e_idx, is_left, _, _, _) in enumerate(jobs):
                        if not is_left:
                            gpu_max_pair[e_idx] = (mid, stable[slot], tail[slot])
                for slot, (e_idx, is_left, _, _, _) in enumerate(jobs):
                    if is_left:
                        left_raw[e_idx] = raw_lm[slot]
                    else:
                        main_raw[e_idx] = raw_lm[slot]
    else:
        for (n_fft, hop, _mf_key, seg_len), (win, mf, _mf_imm, jobs) in groups.items():
            arr = np.empty((len(jobs), seg_len), dtype=np.float32)
            for slot, (_, _, buf, s_start, s_stop) in enumerate(jobs):
                _fill_stft_segment(arr[slot], buf, s_start, s_stop, n_fft, hop)
            raw_lm = _batch_raw_log_mel(arr, n_fft, hop, win, mf)
            for slot, (e_idx, is_left, _, _, _) in enumerate(jobs):
                if is_left:
                    left_raw[e_idx] = raw_lm[slot]
                else:
                    main_raw[e_idx] = raw_lm[slot]

    norm_buckets_cpu: dict[tuple[int, int], list[tuple[int, torch.Tensor, float, dict[str, Any]]]] = {}
    norm_buckets_gpu: dict[tuple[int, int], list[tuple[int, torch.Tensor, torch.Tensor, dict[str, Any]]]] = {}
    # Deferred batched GPU prefix-max / dynamic-floor updates to replace O(B) scalar CUDA ops with 1 batched op.
    gpu_prefix_only_jobs: list[tuple[Any, int, torch.Tensor | None, float | None, torch.Tensor]] = []
    gpu_dyn_jobs: list[
        tuple[
            int,
            Any,
            int,
            float,
            torch.Tensor | None,
            float | None,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor | None,
            dict[str, Any],
        ]
    ] = []

    for e_idx, entry in enumerate(pending):
        (
            idx,
            proc,
            fe,
            log_buf,
            n_mels,
            max_frames,
            n_fft,
            hop,
            frames,
            start,
            emit_s,
            emit_e,
            trusted,
            rebased_nonzero,
            prev_guard_matched,
            core_s,
            core_e,
            stable_T,
            stable_T_global,
            _seg_main,
            _seg_left,
            _shadow_hit,
            shadow_max,
        ) = entry
        lr = left_raw[e_idx]
        mr = main_raw[e_idx]
        assert mr is not None
        if log_buf is not None:
            if lr is not None:
                log_buf[0, :, :_ALIGN_FRAMES] = lr.detach().to(device="cpu") if lr.is_cuda else lr
            log_buf[0, :, start:frames] = mr.detach().to(device="cpu") if mr.is_cuda else mr
        else:
            segs = proc._ifb_lazy_segs
            if segs is None:
                segs = []
                proc._ifb_lazy_segs = segs
            # New frames replace the prior right-edge reflect padding, including its peaks.
            while segs and segs[-1][0] >= start:
                segs.pop()
            if segs and segs[-1][1] > start:
                prev_start, _, prev = segs[-1]
                segs[-1] = (prev_start, start, prev[:, : start - prev_start])
            segs.append((start, frames, mr))

        buffer = proc.buffer
        valid = min((len(buffer) - n_fft // 2) // hop + 1, frames - _ALIGN_FRAMES)
        guard_end = (valid - 1) * hop + n_fft // 2
        if guard_end < n_fft:
            valid = 0
            proc._ifb_guard = None
            proc._ifb_guard_nonzero = False
        elif trusted:
            proc._ifb_guard = None
            proc._ifb_guard_nonzero = True if rebased_nonzero else bool(np.any(buffer[:guard_end]))
        else:
            gbuf = proc._ifb_guard_buf
            if gbuf is None or len(gbuf) < int(fe.n_samples):
                gbuf = np.empty(int(fe.n_samples), dtype=np.float32)
                proc._ifb_guard_buf = gbuf
                prev_guard_matched = 0
            if prev_guard_matched > 0 and prev_guard_matched <= guard_end:
                if guard_end > prev_guard_matched:
                    gbuf[prev_guard_matched:guard_end] = buffer[prev_guard_matched:guard_end]
            else:
                gbuf[:guard_end] = buffer[:guard_end]
            proc._ifb_guard = gbuf[:guard_end]
            proc._ifb_guard_nonzero = True if rebased_nonzero else bool(np.any(proc._ifb_guard))
        proc._ifb_valid = valid
        proc._ifb_dropped = int(proc.left_samples_dropped)
        proc._ifb_length = len(buffer)

        info = {
            "type": "exact_chunk",
            "chunk_number": proc.chunk_count,
            "emitted_frames": max(0, emit_e - emit_s),
            "stable_T": stable_T,
            "T_full": frames,
            "base_T": proc.base_T,
            "stable_T_global": stable_T_global,
            "buffer_len_samples": int(buffer.shape[0]),
            "left_samples_dropped": proc.left_samples_dropped,
            "core_start": core_s,
            "core_end": core_e,
        }

        gpu_target: torch.Tensor | None = None
        stay_gpu = (
            use_cuda
            and device is not None
            and log_buf is None
            and emit_e <= frames
            and mr.dtype == torch.float32
            and (mr.is_cuda or (proc._ifb_prefix_max_gpu is not None and proc._ifb_prefix_max_gpu.device == device))
        )
        if stay_gpu and device is not None:
            if mr.is_cuda:
                mr_gpu = mr
            else:
                mr_gpu = mr.to(device=device, non_blocking=True)
                if proc._ifb_lazy_segs and proc._ifb_lazy_segs[-1][2] is mr:
                    proc._ifb_lazy_segs[-1] = (start, frames, mr_gpu)
            if emit_s != emit_e:
                gpu_target = _slice_lazy_segs(proc._ifb_lazy_segs, emit_s, emit_e, start, frames, mr_gpu, device)
                if gpu_target is None:
                    stay_gpu = False
        if stay_gpu and device is not None:
            new_end = valid // _ALIGN_FRAMES * _ALIGN_FRAMES
            mid = new_end - start
            if fe.dynamic_log_norm:
                if 0 < mid < frames - start:
                    p_gpu = proc._ifb_prefix_max_gpu
                    prefix_gpu = (
                        p_gpu
                        if (proc._ifb_prefix_max_end == start and p_gpu is not None and p_gpu.device == device)
                        else None
                    )
                    prefix_cpu_f: float | None = None
                    if prefix_gpu is None and start > 0:
                        if proc._ifb_prefix_max_end == start and proc._ifb_prefix_max_f is not None:
                            prefix_cpu_f = float(proc._ifb_prefix_max_f)
                        else:
                            prefix_gpu = proc._ifb_log_max_on_device(start, device)
                    gp = gpu_max_pair[e_idx]
                    if gp is not None and gp[0] == mid:
                        s_g, t_g = gp[1], gp[2]
                    else:
                        s_g = mr_gpu[:, :mid].max()
                        t_g = mr_gpu[:, mid:].max()
                    target_or_none = None if emit_s == emit_e else gpu_target
                    if target_or_none is None:
                        results[idx] = (torch.empty((1, n_mels, 0), dtype=gpu_out_dtype, device=device), info)
                    gpu_dyn_jobs.append(
                        (
                            idx,
                            proc,
                            new_end,
                            float(fe.dynamic_range_db),
                            prefix_gpu,
                            prefix_cpu_f,
                            s_g,
                            t_g,
                            target_or_none,
                            info,
                        )
                    )
                    continue
                else:
                    max_g = proc._ifb_log_max_on_device(frames, device)
                    proc._ifb_prefix_max_gpu = None
                    proc._ifb_prefix_max_buf = None
                    proc._ifb_prefix_max_f = None
                    proc._ifb_prefix_max_end = 0
                    floor_g = max_g - float(fe.dynamic_range_db)
            else:
                # Maintain incremental prefix_max on GPU even before the 5s dynamic_log_norm flip
                # so crossing 5s avoids an O(B * chunks) lazy_segs scan.
                gp = gpu_max_pair[e_idx]
                if 0 < mid < frames - start and gp is not None and gp[0] == mid:
                    p_gpu = proc._ifb_prefix_max_gpu
                    prefix_gpu = (
                        p_gpu
                        if (proc._ifb_prefix_max_end == start and p_gpu is not None and p_gpu.device == device)
                        else None
                    )
                    prefix_cpu_f = (
                        float(proc._ifb_prefix_max_f)
                        if (
                            prefix_gpu is None
                            and start > 0
                            and proc._ifb_prefix_max_end == start
                            and proc._ifb_prefix_max_f is not None
                        )
                        else None
                    )
                    if start == 0 or prefix_gpu is not None or prefix_cpu_f is not None:
                        gpu_prefix_only_jobs.append((proc, new_end, prefix_gpu, prefix_cpu_f, gp[1]))
                    else:
                        proc._ifb_prefix_max = None
                        proc._ifb_prefix_max_f = None
                        proc._ifb_prefix_max_gpu = None
                        proc._ifb_prefix_max_end = 0
                else:
                    proc._ifb_prefix_max = None
                    proc._ifb_prefix_max_f = None
                    proc._ifb_prefix_max_gpu = None
                    proc._ifb_prefix_max_end = 0
                floor_g = _cached_gpu_scalar(float(fe.log_floor_db), device)

            if emit_s == emit_e:
                results[idx] = (torch.empty((1, n_mels, 0), dtype=gpu_out_dtype, device=device), info)
            else:
                assert gpu_target is not None
                norm_buckets_gpu.setdefault((int(gpu_target.shape[0]), int(gpu_target.shape[1])), []).append(
                    (idx, gpu_target, floor_g, info)
                )
            continue

        mr_cpu = mr.detach().to(device="cpu") if mr.is_cuda else mr
        floor_f: float | None = None
        floor_t: torch.Tensor | None = None
        if fe.dynamic_log_norm:
            new_end = valid // _ALIGN_FRAMES * _ALIGN_FRAMES
            mid = new_end - start
            can_fast_max = (
                not cpu_autocast
                and mr_cpu.dtype == torch.float32
                and 0 < mid < frames - start
                and mr_cpu.shape == (n_mels, frames - start)
                and mr_cpu.numel() > 0
            )
            if can_fast_max:
                prefix_f = proc._ifb_prefix_max_f if proc._ifb_prefix_max_end == start else None
                if prefix_f is None and proc._ifb_prefix_max_end == start and proc._ifb_prefix_max_gpu is not None:
                    prefix_f = float(proc._ifb_prefix_max_gpu.item())
                if prefix_f is None and start > 0:
                    if proc._ifb_log_spec_buf is None and proc._ifb_lazy_segs is not None:
                        pmax: float | None = None
                        for s_a, s_b, seg_t in proc._ifb_lazy_segs:
                            hi = min(s_b, start)
                            if hi > s_a and seg_t.dtype == torch.float32:
                                st_c = seg_t[:, : hi - s_a]
                                m = float(st_c.max().item())
                                if not math.isfinite(m):
                                    pmax = None
                                    break
                                pmax = m if (pmax is None or m > pmax) else pmax
                        prefix_f = pmax
                    else:
                        log_buf = proc._ifb_materialize_log_spec(n_mels, max_frames)
                        prefix_f = float(log_buf[:, :, :start].max().item())
                if start == 0 or prefix_f is not None:
                    if (
                        shadow_max is not None
                        and shadow_max[0] == mid
                        and shadow_max[3] is not None
                        and shadow_max[4] is not None
                    ):
                        stable_f, tail_f = shadow_max[3], shadow_max[4]
                    else:
                        stable_f = float(mr_cpu[:, :mid].max().item())
                        tail_f = float(mr_cpu[:, mid:].max().item())
                    if prefix_f is not None and prefix_f > stable_f:
                        stable_f = prefix_f
                    max_f = stable_f if stable_f >= tail_f else tail_f
                    if math.isfinite(stable_f) and math.isfinite(max_f) and abs(stable_f) > 0.0 and abs(max_f) > 0.0:
                        cand_floor = float(np.float32(max_f) - np.float32(fe.dynamic_range_db))
                        if math.isfinite(cand_floor):
                            proc._ifb_prefix_max_f = stable_f
                            proc._ifb_prefix_max_buf = None
                            proc._ifb_prefix_max_gpu = None
                            proc._ifb_prefix_max_end = new_end
                            floor_f = cand_floor
            if floor_f is None:
                log_buf = proc._ifb_materialize_log_spec(n_mels, max_frames)
                prefix = proc._ifb_prefix_max if proc._ifb_prefix_max_end == start else None
                sh_t = (shadow_max[0], shadow_max[1], shadow_max[2]) if shadow_max is not None else None
                max_val, proc._ifb_prefix_max = _batch_log_maxima(
                    log_buf, mr_cpu, start, frames, new_end, prefix, cached_max=sh_t
                )
                proc._ifb_prefix_max_f = (
                    float(proc._ifb_prefix_max_buf.item()) if proc._ifb_prefix_max_buf is not None else None
                )
                proc._ifb_prefix_max_end = new_end
                floor_t = max_val - fe.dynamic_range_db
        else:
            proc._ifb_prefix_max = None
            proc._ifb_prefix_max_f = None
            proc._ifb_prefix_max_gpu = None
            proc._ifb_prefix_max_end = 0
            floor_f = float(fe.log_floor_db) if not cpu_autocast else None
            if floor_f is None:
                floor_t = _cached_scalar_floor(fe.log_floor_db, torch.float32)

        if emit_s == emit_e:
            results[idx] = (torch.empty((1, n_mels, 0), dtype=torch.float32), info)
        else:
            cpu_target: torch.Tensor | None = None
            if mr_cpu.dtype == torch.float32 and emit_e <= frames:
                if emit_s >= start:
                    cpu_target = mr_cpu[:, emit_s - start : emit_e - start]
                elif log_buf is None:
                    cpu_target = _slice_lazy_segs(
                        proc._ifb_lazy_segs, emit_s, emit_e, start, frames, mr_cpu, mr_cpu.device
                    )
            if floor_f is not None and cpu_target is not None:
                norm_buckets_cpu.setdefault((int(cpu_target.shape[0]), int(cpu_target.shape[1])), []).append(
                    (idx, cpu_target, floor_f, info)
                )
            else:
                if cpu_target is not None:
                    target = cpu_target.unsqueeze(0)
                else:
                    log_buf = proc._ifb_materialize_log_spec(n_mels, max_frames)
                    target = log_buf[:, :, emit_s:emit_e]
                if floor_t is None:
                    assert floor_f is not None
                    floor_t = _cached_scalar_floor(floor_f, target.dtype)
                mel_out = torch.maximum(target, floor_t).add_(4.0).div_(4.0)
                results[idx] = (mel_out, info)

    if (gpu_prefix_only_jobs or gpu_dyn_jobs) and device is not None:
        # Batch any CPU->GPU prefix scalar transfers into one non-blocking H2D (zero blocking syncs).
        cpu_floats: list[float] = []
        for _, _, p_gpu, p_f, _ in gpu_prefix_only_jobs:
            if p_gpu is None and p_f is not None:
                cpu_floats.append(p_f)
        for _, _, _, _, p_gpu, p_f, _, _, _, _ in gpu_dyn_jobs:
            if p_gpu is None and p_f is not None:
                cpu_floats.append(p_f)
        cpu_floats_gpu = (
            _get_gpu_small_stager(_GPU_F32_STAGERS, torch.float32, device)(
                np.asarray(cpu_floats, dtype=np.float32), device
            )
            if cpu_floats
            else None
        )
        cf_pos = 0

        if gpu_prefix_only_jobs:
            need_max_i: list[int] = []
            need_max_p: list[torch.Tensor] = []
            need_max_s: list[torch.Tensor] = []
            for j_i, (proc, new_end, p_gpu, p_f, s_g) in enumerate(gpu_prefix_only_jobs):
                if p_gpu is None and p_f is not None:
                    assert cpu_floats_gpu is not None
                    p_gpu = cpu_floats_gpu[cf_pos]
                    cf_pos += 1
                if p_gpu is not None:
                    need_max_i.append(j_i)
                    need_max_p.append(p_gpu)
                    need_max_s.append(s_g)
                else:
                    proc._ifb_prefix_max_gpu = s_g
                    proc._ifb_prefix_max_buf = None
                    proc._ifb_prefix_max_f = None
                    proc._ifb_prefix_max_end = new_end
            if need_max_i:
                cur_stream = torch.cuda.current_stream(device)
                for pt in need_max_p:
                    if pt.is_cuda:
                        pt.record_stream(cur_stream)
                p_stacked = _try_stack_contiguous_views(need_max_p)
                if p_stacked is None:
                    p_stacked = torch.stack(need_max_p)
                s_stacked = _try_stack_contiguous_views(need_max_s)
                if s_stacked is None:
                    s_stacked = torch.stack(need_max_s)
                updated_p = torch.maximum(p_stacked, s_stacked)
                for bi, j_i in enumerate(need_max_i):
                    proc, new_end, _, _, _ = gpu_prefix_only_jobs[j_i]
                    proc._ifb_prefix_max_gpu = updated_p[bi]
                    proc._ifb_prefix_max_buf = None
                    proc._ifb_prefix_max_f = None
                    proc._ifb_prefix_max_end = new_end

        if gpu_dyn_jobs:
            cur_stream = torch.cuda.current_stream(device)
            n_dyn = len(gpu_dyn_jobs)
            s_list = [j[6] for j in gpu_dyn_jobs]
            t_list = [j[7] for j in gpu_dyn_jobs]
            s_vec = _try_stack_contiguous_views(s_list)
            if s_vec is None:
                s_vec = torch.stack(s_list)
            t_vec = _try_stack_contiguous_views(t_list)
            if t_vec is None:
                t_vec = torch.stack(t_list)
            p_idxs: list[int] = []
            p_tensors: list[torch.Tensor] = []
            for bi, job in enumerate(gpu_dyn_jobs):
                p_gpu, p_f = job[4], job[5]
                if p_gpu is None and p_f is not None:
                    assert cpu_floats_gpu is not None
                    p_gpu = cpu_floats_gpu[cf_pos]
                    cf_pos += 1
                if p_gpu is not None:
                    if p_gpu.is_cuda:
                        p_gpu.record_stream(cur_stream)
                    p_idxs.append(bi)
                    p_tensors.append(p_gpu)
            if len(p_idxs) == n_dyn:
                p_stacked = _try_stack_contiguous_views(p_tensors)
                if p_stacked is None:
                    p_stacked = torch.stack(p_tensors)
                s_vec = torch.maximum(p_stacked, s_vec)
            elif p_idxs:
                s_vec = s_vec.clone()
                p_idx_t = _get_gpu_small_stager(_GPU_I64_STAGERS, torch.int64, device)(
                    np.asarray(p_idxs, dtype=np.int64), device
                )
                p_stacked = _try_stack_contiguous_views(p_tensors)
                if p_stacked is None:
                    p_stacked = torch.stack(p_tensors)
                s_vec.index_copy_(0, p_idx_t, torch.maximum(p_stacked, s_vec.index_select(0, p_idx_t)))
            max_vec = torch.maximum(s_vec, t_vec)
            dyn_ranges = [j[3] for j in gpu_dyn_jobs]
            if len(set(dyn_ranges)) == 1:
                floor_vec = max_vec - dyn_ranges[0]
            else:
                dr_t = _get_gpu_small_stager(_GPU_F32_STAGERS, torch.float32, device)(
                    np.asarray(dyn_ranges, dtype=np.float32), device
                )
                floor_vec = max_vec - dr_t
            for bi, (idx, proc, new_end, _, _, _, _, _, target, info) in enumerate(gpu_dyn_jobs):
                proc._ifb_prefix_max_gpu = s_vec[bi]
                proc._ifb_prefix_max_buf = None
                proc._ifb_prefix_max_f = None
                proc._ifb_prefix_max_end = new_end
                if target is not None:
                    norm_buckets_gpu.setdefault((int(target.shape[0]), int(target.shape[1])), []).append(
                        (idx, target, floor_vec[bi], info)
                    )

    for _shape, bucket in norm_buckets_gpu.items():
        if len(bucket) == 1:
            idx, target, floor_g, info = bucket[0]
            mel_out = torch.maximum(target.unsqueeze(0), floor_g).add_(4.0).div_(4.0).to(gpu_out_dtype)
            results[idx] = (mel_out, info)
        else:
            targets = [t for _, t, _, _ in bucket]
            floor_items = [f for _, _, f, _ in bucket]
            stacked_view = _try_stack_contiguous_views(targets)
            floors_view = _try_stack_contiguous_views(floor_items)
            floors = (floors_view if floors_view is not None else torch.stack(floor_items, dim=0)).view(-1, 1, 1)
            if stacked_view is not None:
                # Never mutate stacked_view in-place: it aliases raw frames retained in _ifb_lazy_segs.
                normed = torch.maximum(stacked_view, floors).add_(4.0).div_(4.0)
            else:
                normed = torch.stack(targets, dim=0)
                torch.maximum(normed, floors, out=normed).add_(4.0).div_(4.0)
            out_b = normed.to(gpu_out_dtype) if gpu_out_dtype != torch.float32 else normed
            for bi, (idx, _, _, info) in enumerate(bucket):
                results[idx] = (out_b[bi : bi + 1], info)

    if gpu_stream is not None:
        for entry in pending:
            entry[1]._ifb_last_gpu_stream = gpu_stream

    for _shape, bucket in norm_buckets_cpu.items():
        if len(bucket) == 1:
            idx, target, floor_f, info = bucket[0]
            mel_out = (
                torch.maximum(target.unsqueeze(0), _cached_scalar_floor(floor_f, torch.float32)).add_(4.0).div_(4.0)
            )
            results[idx] = (mel_out, info)
        else:
            stacked = torch.stack([t for _, t, _, _ in bucket], dim=0)
            floors = torch.tensor([f for _, _, f, _ in bucket], dtype=torch.float32).view(-1, 1, 1)
            torch.maximum(stacked, floors, out=stacked).add_(4.0).div_(4.0)
            for bi, (idx, _, _, info) in enumerate(bucket):
                results[idx] = (stacked[bi : bi + 1], info)
    return results

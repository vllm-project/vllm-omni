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
from collections import Counter
from collections.abc import Callable, Sequence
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
_FEATURE_EXTRACTOR_ATTRS = (
    "n_fft",
    "hop_length",
    "n_samples",
    "sampling_rate",
    "mel_filters",
    "set_spac_log_norm",
    "dynamic_log_norm",
    "dynamic_range_db",
    "log_floor_db",
)
_PROCESS_CONTRACT_ATTRS = (
    "left_samples_dropped",
    "chunk_count",
    "chunk_frames",
    "cnn_redundancy_frames",
    "base_T",
    "last_emitted_T",
    "total_samples_processed",
    "is_first",
)
_INCREMENTAL_CLASSES: dict[type, type] = {}
_SELF_CHECKED: dict[tuple[type, type], bool] = {}
_IFB_POOL_LOCK = Lock()
_IFB_HANN_WINDOWS: dict[tuple[int, torch.dtype], torch.Tensor] = {}
_IFB_MEL_FILTERS_CACHE: dict[tuple[tuple[int, ...], tuple[int, ...], str], tuple[bytes, torch.Tensor]] = {}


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


class _IncrementalFbankMixin:
    """Overrides of the remote ``StreamingMelProcessorExact``, mixed in by ``enable_incremental_fbank``."""

    #: Cached raw ``log10(clamp(mel_filters.T @ |STFT|^2, 1e-10))`` frames; ``[0, _ifb_valid)`` are exact.
    #: Lazily materialized on demand so GPU streaming avoids eager CPU scatter writes.
    _ifb_log_spec_buf: torch.Tensor | None = None
    _ifb_lazy_segs: list[tuple[int, int, torch.Tensor]] | None = None
    _ifb_log_shape: tuple[int, int] | None = None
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
    #: Cached 0-D FP32 scalar max (CPU or CUDA) over ``_ifb_log_spec[:, :, :_ifb_prefix_max_end]``.
    _ifb_prefix_max: torch.Tensor | None = None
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

    def _ifb_wait_for_gpu(self, stream: torch.cuda.Stream | None = None) -> None:
        # record_stream protects lifetime, not readiness. A chunk may consume
        # lazy frames or a prefix maximum produced by the previous chunk.
        previous = self._ifb_last_gpu_stream
        if previous is None:
            return
        current = stream if stream is not None else torch.cuda.current_stream(previous.device)
        if current != previous:
            current.wait_stream(previous)

    def _ifb_prefix_max_cpu(self) -> torch.Tensor | None:
        p = self._ifb_prefix_max
        if p is None or p.device.type == "cpu":
            return p
        self._ifb_wait_for_gpu()
        with torch.inference_mode(False):
            p = p.detach().to(device="cpu", dtype=torch.float32)
        self._ifb_prefix_max = p
        return p

    def _ifb_clear_valid_state(self, *, clear_lazy: bool = False) -> None:
        self._ifb_valid = 0
        self._ifb_guard = None
        self._ifb_guard_nonzero = False
        self._ifb_prefix_max = None
        self._ifb_prefix_max_end = 0
        if clear_lazy:
            self._ifb_lazy_segs = None

    def _ifb_apply_norm_mode(self, fe: Any, buf_len: int) -> None:
        if buf_len < 5 * self.sample_rate:
            fe.set_spac_log_norm(log_floor_db=-10)
        else:
            fe.set_spac_log_norm(dynamic_range_db=8)

    def _ifb_materialize_log_spec(self, n_mels: int, max_frames: int) -> torch.Tensor:
        """Allocate (if needed) and replay any deferred ``(start, frames, raw)`` segments."""
        buf = self._ifb_log_spec_buf
        if buf is None or buf.shape != (1, n_mels, max_frames) or buf.is_inference():
            with torch.inference_mode(False):
                buf = torch.empty((1, n_mels, max_frames), dtype=torch.float32)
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

    def _ifb_reset_caches(self) -> None:
        self._ifb_last_gpu_stream = None
        self._ifb_clear_valid_state(clear_lazy=True)
        self._ifb_owned_buf = None
        self._ifb_ring_ro_arr = None
        self._ifb_ring = None

    def _ifb_ensure_cache_owner(self) -> None:
        if getattr(self, "_ifb_cache_owner", None) is not self:
            self._ifb_log_spec_buf = None
            self._ifb_log_shape = None
            self._ifb_filter_source = None
            self._ifb_filter_snapshot = None
            self._ifb_guard_buf = None
            self._ifb_window = None
            self._ifb_mel_filters = None
            self._ifb_dropped = 0
            self._ifb_length = 0
            self._ifb_reset_caches()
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
            self._ifb_clear_valid_state(clear_lazy=True)
        self._ifb_log_shape = (n_mels, max_frames)
        return n_mels, max_frames, changed

    def _ifb_prepare_buffers(
        self, fe: Any, n_fft: int, hop: int, snapshots: dict[int, bytes] | None = None
    ) -> torch.Tensor:
        """Keep the projection and its valid prefix tied to the current extractor."""
        n_mels, max_frames, _ = self._ifb_prepare_filters(fe, n_fft, hop, snapshots)
        buf = self._ifb_materialize_log_spec(n_mels, max_frames)
        if self._ifb_valid == 0:
            self._ifb_prefix_max = None
            self._ifb_prefix_max_end = 0
        return buf

    def _ifb_release_caches(self) -> None:
        """Clear incremental fbank scratch buffers on session close."""
        self._ifb_log_spec_buf = None
        self._ifb_log_shape = None
        self._ifb_guard_buf = None
        self._ifb_dropped = 0
        self._ifb_length = 0
        self._ifb_reset_caches()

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
            new_ring = np.empty(needed, dtype=np.float32)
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
            if not (
                callable(self._maybe_slide_buffer)
                and callable(self._stable_frames_count)
                and all(hasattr(self, attr) for attr in _PROCESS_CONTRACT_ATTRS)
            ):
                return False, 0
            buf, fe = self.buffer, self.feature_extractor
            if not all(hasattr(fe, attr) for attr in _FEATURE_EXTRACTOR_ATTRS):
                return False, 0
            feature_hop, n_fft, n_samples = int(fe.hop_length), int(fe.n_fft), int(fe.n_samples)
            ok = (
                isinstance(buf, np.ndarray)
                and buf.ndim == 1
                and buf.dtype == np.float32
                and callable(fe.set_spac_log_norm)
                and feature_hop > 0
                and feature_hop == int(self.hop_length)
                and n_fft > 0
                and n_fft % 2 == 0
                and n_samples >= n_fft
                and isinstance(fe.mel_filters, np.ndarray)
                and fe.mel_filters.ndim == 2
                and fe.mel_filters.shape[0] == n_fft // 2 + 1
                and getattr(fe, "dither", 0.0) == 0.0
                and fe.sampling_rate == self.sample_rate
            )
            return ok, feature_hop
        except (AttributeError, TypeError, ValueError, OverflowError):
            return False, 0

    def _ifb_can_fast_extract(self, fe: Any, buffer: Any) -> bool:
        return (
            isinstance(buffer, np.ndarray)
            and buffer.ndim == 1
            and buffer.dtype == np.float32
            and fe.n_fft <= len(buffer) <= fe.n_samples
            and getattr(fe, "dither", 0.0) == 0.0
            and fe.sampling_rate == self.sample_rate
        )

    def _ifb_update_guard(
        self,
        buffer: np.ndarray,
        n_fft: int,
        hop: int,
        frames: int,
        fe: Any,
        *,
        trusted: bool,
        rebased_nonzero: bool,
        prev_guard_matched: int,
    ) -> int:
        # Keep frames whose window lies inside the buffer, minus the recompute's tail.
        valid = min((len(buffer) - n_fft // 2) // hop + 1, frames - _ALIGN_FRAMES)
        guard_end = (valid - 1) * hop + n_fft // 2
        if guard_end < n_fft:
            valid = 0
            self._ifb_guard = None
            self._ifb_guard_nonzero = False
        elif trusted:
            self._ifb_guard = None
            self._ifb_guard_nonzero = True if rebased_nonzero else bool(np.any(buffer[:guard_end]))
        else:
            gbuf = self._ifb_guard_buf
            if gbuf is None or len(gbuf) < int(fe.n_samples):
                gbuf = np.empty(int(fe.n_samples), dtype=np.float32)
                self._ifb_guard_buf = gbuf
                prev_guard_matched = 0
            if 0 < prev_guard_matched <= guard_end:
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
        return valid

    def _ifb_update_dynamic_floor_cpu(
        self,
        log_buf: torch.Tensor,
        start: int,
        frames: int,
        valid: int,
        fe: Any,
    ) -> torch.Tensor:
        if not fe.dynamic_log_norm:
            self._ifb_prefix_max = None
            self._ifb_prefix_max_end = 0
            return torch.tensor(fe.log_floor_db, dtype=log_buf.dtype)
        prefix = self._ifb_prefix_max_cpu() if (start > 0 and self._ifb_prefix_max_end == start) else None
        max_val = (
            torch.maximum(prefix, log_buf[:, :, start:frames].max())
            if prefix is not None
            else log_buf[:, :, :frames].max()
        )
        new_end = valid // _ALIGN_FRAMES * _ALIGN_FRAMES
        if new_end <= 0:
            self._ifb_prefix_max = None
            self._ifb_prefix_max_end = 0
        else:
            if prefix is not None and start <= new_end:
                self._ifb_prefix_max = (
                    torch.maximum(prefix, log_buf[:, :, start:new_end].max()) if new_end > start else prefix
                )
            else:
                self._ifb_prefix_max = log_buf[:, :, :new_end].max()
            self._ifb_prefix_max_end = new_end
        return max_val - fe.dynamic_range_db

    def _ifb_plan_emit(self, t_full: int, *, is_last_chunk: bool = False) -> tuple[int, int, int, bool, dict[str, Any]]:
        """Compute ``(emit_s, emit_e, core_e, should_emit, info)`` for the current buffer."""
        stable_t = min(t_full, self._stable_frames_count())
        stable_t_global = self.base_T + stable_t
        core_s = self.last_emitted_T
        core_e = core_s + self.chunk_frames
        should_emit = stable_t_global >= core_e + self.cnn_redundancy_frames or is_last_chunk
        if should_emit:
            emit_s = max(0, min(max(0, core_s - self.cnn_redundancy_frames) - self.base_T, t_full))
            emit_e = max(emit_s, min((core_e + self.cnn_redundancy_frames) - self.base_T, t_full))
        else:
            emit_s, emit_e = 0, 0
        info = {
            "type": "exact_chunk",
            "chunk_number": self.chunk_count,
            "emitted_frames": emit_e - emit_s,
            "stable_T": stable_t,
            "T_full": t_full,
            "base_T": self.base_T,
            "stable_T_global": stable_t_global,
            "buffer_len_samples": int(self.buffer.shape[0]),
            "left_samples_dropped": self.left_samples_dropped,
            "core_start": core_s,
            "core_end": core_e,
        }
        return emit_s, emit_e, core_e, should_emit, info

    def _ifb_fallback_emit(
        self, n_samples_chunk: int, *, is_last_chunk: bool = False
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        mel_full = self._extract_full()
        emit_s, emit_e, core_e, should_emit, info = self._ifb_plan_emit(mel_full.shape[-1], is_last_chunk=is_last_chunk)
        mel_out = mel_full[:, :, emit_s:emit_e] if should_emit else mel_full[:, :, 0:0]
        if should_emit:
            self.last_emitted_T = core_e
        self.total_samples_processed += n_samples_chunk
        self.is_first = False
        return mel_out, info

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
            self._ifb_clear_valid_state()
            full = super()._extract_full()
            if slice_start is not None and slice_end is not None:
                return full[:, :, slice_start:slice_end]
            return full
        # The original's log-floor switch, side effect on the feature extractor included.
        self._ifb_apply_norm_mode(fe, len(buffer))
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
                self._ifb_clear_valid_state()
                out_len = (
                    max(0, min(slice_end, frames) - max(0, min(slice_start, frames)))
                    if slice_start is not None and slice_end is not None
                    else frames
                )
                return torch.full((1, n_mels, out_len), -1.5, dtype=torch.float32)
            start = rebased_valid // _ALIGN_FRAMES * _ALIGN_FRAMES
            new_power = _stft_power(buffer, start, frames, n_fft, hop, self._ifb_window)
            log_buf[:, :, start:frames] = _raw_log_mel(new_power, self._ifb_mel_filters)
            valid = self._ifb_update_guard(
                buffer,
                n_fft,
                hop,
                frames,
                fe,
                trusted=trusted_append,
                rebased_nonzero=rebased_nonzero,
                prev_guard_matched=prev_guard_matched,
            )
            floor = self._ifb_update_dynamic_floor_cpu(log_buf, start, frames, valid, fe)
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
        if not self._ifb_can_fast_extract(fe, self.buffer):
            return self._ifb_fallback_emit(len(audio_chunk), is_last_chunk=is_last_chunk)
        t_full = len(self.buffer) // feature_hop
        emit_s, emit_e, core_e, should_emit, info = self._ifb_plan_emit(t_full, is_last_chunk=is_last_chunk)
        mel_output = self._ifb_extract(slice_start=emit_s, slice_end=emit_e, trusted_append=trusted_append)
        if should_emit:
            self.last_emitted_T = core_e
        self.total_samples_processed += len(audio_chunk)
        self.is_first = False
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
            self._ifb_clear_valid_state()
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
            self._ifb_clear_valid_state()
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
            self._ifb_clear_valid_state()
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


_GPU_FBANK_LOCK = Lock()
_GPU_WIN_CACHE: dict[tuple[torch.device, int], tuple[Any, torch.Tensor, torch.cuda.Event | None]] = {}
_GPU_MF_T_CACHE: dict[tuple[torch.device, int, tuple[int, ...]], tuple[Any, torch.Tensor, torch.cuda.Event | None]] = {}
_GPU_SCALAR_CACHE: dict[tuple[torch.device, float], tuple[Any, torch.Tensor, torch.cuda.Event | None]] = {}
_GPU_PIN_SLOTS = 8
_GPU_PIN_RINGS: dict[int | None, Any] = {}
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


def _stack_or_view(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
    stacked = _try_stack_contiguous_views(tensors)
    return stacked if stacked is not None else torch.stack(tensors, dim=0)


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


def _get_cached_gpu_tensor_locked(
    cache: dict[Any, tuple[Any, torch.Tensor, torch.cuda.Event | None]],
    key: Any,
    token: Any,
    stream: torch.cuda.Stream,
    upload: Callable[[], torch.Tensor],
    *,
    max_entries: int = 8,
) -> torch.Tensor:
    entry = cache.get(key)
    if entry is not None and entry[0] is token:
        gpu = entry[1]
        cleared, new_ready = _wait_ready_event(entry[2], stream)
        if cleared:
            cache[key] = (token, gpu, new_ready)
        return gpu
    if len(cache) >= max_entries:
        cache.clear()
    with torch.inference_mode(False):
        gpu = upload()
    ready = torch.cuda.Event()
    ready.record(stream)
    cache[key] = (token, gpu, ready)
    return gpu


def _cached_gpu_scalar(value: float, device: torch.device) -> torch.Tensor:
    val = float(value)
    stream = torch.cuda.current_stream(device)
    with _GPU_FBANK_LOCK:
        t = _get_cached_gpu_tensor_locked(
            _GPU_SCALAR_CACHE,
            (device, val),
            None,
            stream,
            lambda: torch.tensor(val, dtype=torch.float32, device=device),
            max_entries=32,
        )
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
    win_gpu = (
        _get_cached_gpu_tensor_locked(
            _GPU_WIN_CACHE, (device, n_fft), win, stream, lambda: win.to(device=device, dtype=torch.float32)
        )
        if win is _cached_hann_window(n_fft)
        else win.to(device=device, dtype=torch.float32)
    )
    mf_gpu_t = (
        _get_cached_gpu_tensor_locked(
            _GPU_MF_T_CACHE,
            (device, id(mf), tuple(mf.shape)),
            mf,
            stream,
            lambda: mf.T.contiguous().to(device=device, dtype=torch.float32),
        )
        if mf_immutable
        else mf.T.contiguous().to(device=device, dtype=torch.float32)
    )
    win_gpu.record_stream(stream)
    mf_gpu_t.record_stream(stream)
    return win_gpu, mf_gpu_t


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

    from vllm_omni.utils.device_copy import PinnedHostBuffer

    with _GPU_FBANK_LOCK, torch.accelerator.device_index(dev_idx):
        win_gpu, mf_gpu_t = _get_gpu_fbank_weights_locked(n_fft, win, mf, device, mf_immutable=mf_immutable)
        pin_buf = _GPU_PIN_RINGS.get(dev_idx)
        if pin_buf is None:
            pin_buf = _GPU_PIN_RINGS[dev_idx] = PinnedHostBuffer(slots=_GPU_PIN_SLOTS)

        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        if prev_tf32:
            torch.backends.cuda.matmul.allow_tf32 = False
        try:
            with pin_buf.stage((need_elems,), torch.float32, device, min_elements=max(need_elems, 32 * 24000)) as hv:
                host_np = hv.numpy()
                for (_, jobs), (n_jobs, seg_len, _nf, s0, s1) in zip(seg_groups, meta, strict=True):
                    grp_np = host_np[s0:s1].reshape(n_jobs, seg_len)
                    for row_i, (_, _, buf, s_start, s_stop) in enumerate(jobs):
                        _fill_stft_segment(grp_np[row_i], buf, s_start, s_stop, n_fft, hop)
                x_flat_gpu = hv.to(device=device, non_blocking=True)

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
) -> bool:
    """Pre-allocate GPU fbank pinned ring slots and warm cuFFT/cuBLAS plans."""
    del n_samples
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
    is_mf = isinstance(mel_filters, np.ndarray) and mel_filters.ndim == 2
    n_mels = int(mel_filters.shape[1]) if is_mf else 80
    mf_t = (
        _shared_mel_filters_f32(mel_filters)
        if is_mf
        else torch.zeros((n_fft // 2 + 1, n_mels), dtype=torch.float32, device="cpu")
    )
    mf_imm = is_mf and _is_bytes_backed(mel_filters)
    win = _cached_hann_window(n_fft)
    batch = max(1, min(int(max_batch), 32))
    sizes = _fbank_warmup_frames(first_frames, chunk_frames)
    # A post-slide update can submit both the aligned left edge and the new
    # right edge for every session.  Warm the worst-case two-segment batch so
    # the first slide does not grow a pinned slab in the request path.
    left_seg_len = _stft_segment_len(0, _ALIGN_FRAMES, n_fft, hop)
    pin_elems = batch * (max(sizes) * hop + n_fft + left_seg_len)
    from vllm_omni.utils.device_copy import PinnedHostBuffer

    with _GPU_FBANK_LOCK, torch.accelerator.device_index(dev_idx), torch.autocast(dev.type, enabled=False):
        _, mf_gpu_t = _get_gpu_fbank_weights_locked(n_fft, win, mf_t, dev, mf_immutable=mf_imm)
        pin_buf = _GPU_PIN_RINGS.get(dev_idx)
        if pin_buf is None:
            pin_buf = _GPU_PIN_RINGS[dev_idx] = PinnedHostBuffer(slots=_GPU_PIN_SLOTS)
        pin_buf.prewarm(pin_elems, torch.float32, dev, count=_GPU_PIN_SLOTS)
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        if prev_tf32:
            torch.backends.cuda.matmul.allow_tf32 = False
        try:
            max_bucket = _select_rfft_frame_bucket(batch * (max(sizes) + _ALIGN_FRAMES))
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
        finally:
            if prev_tf32:
                torch.backends.cuda.matmul.allow_tf32 = True
    f32_stager = _get_gpu_small_stager(_GPU_F32_STAGERS, torch.float32, dev)
    i64_stager = _get_gpu_small_stager(_GPU_I64_STAGERS, torch.int64, dev)
    with torch.accelerator.device_index(dev_idx), torch.inference_mode(False):
        _ = _cached_gpu_scalar(-10.0, dev)
        zero_f32 = np.zeros(64, dtype=np.float32)
        zero_i64 = np.zeros(64, dtype=np.int64)
        for _ in range(4):
            _ = f32_stager(zero_f32, dev)
            _ = i64_stager(zero_i64, dev)
        torch.cuda.current_stream(dev).synchronize()
    return True


def _batch_raw_log_mel(arr: np.ndarray, n_fft: int, hop: int, win: torch.Tensor, mf: torch.Tensor) -> torch.Tensor:
    """Use the same frame layout and projection for batched CPU fbank jobs."""
    spec = torch.stft(torch.from_numpy(arr), n_fft=n_fft, hop_length=hop, window=win, center=False, return_complex=True)
    power = spec.transpose(1, 2).abs().square_()[:, :-1, :].transpose(1, 2)
    if len(arr) > 1 and power.shape[-1] == 1:
        # Batched GEMV can round differently from the serial single-frame projection.
        mel = torch.cat([mf.T @ row for row in power.split(1)])
    else:
        mel = mf.T @ power
    return torch.clamp(mel, min=1e-10).log10_()


@dataclass(slots=True)
class _PendingFbankItem:
    idx: int
    proc: _IncrementalFbankMixin
    fe: Any
    log_buf: torch.Tensor | None
    n_mels: int
    max_frames: int
    n_fft: int
    hop: int
    frames: int
    start: int
    emit_s: int
    emit_e: int
    trusted: bool
    rebased_nonzero: bool
    prev_guard_matched: int
    info: dict[str, Any]
    seg_main_len: int
    seg_left_len: int


@dataclass(slots=True)
class _GpuPrefixJob:
    proc: _IncrementalFbankMixin
    new_end: int
    prefix_gpu: torch.Tensor | None
    prefix_cpu_f: float | None
    s_g: torch.Tensor
    dyn_info: tuple[int, float, torch.Tensor, torch.Tensor | None, dict[str, Any]] | None = None


@torch.no_grad()
def process_incremental_fbank_cpu_batch(
    items: Sequence[tuple[Any, np.ndarray]],
    *,
    device: torch.device | None = None,
    out_dtype: torch.dtype | None = None,
) -> list[tuple[torch.Tensor, dict[str, Any]] | None]:
    """Group uniform STFT segments; uses zero-sync strict FP32 CUDA when ``device`` is CUDA."""
    results: list[tuple[torch.Tensor, dict[str, Any]] | None] = [None] * len(items)
    if not items:
        return results

    extractor_counts = Counter(id(getattr(proc, "feature_extractor", None)) for proc, _ in items)
    pending: list[_PendingFbankItem] = []
    snapshots: dict[int, bytes] = {}
    cpu_autocast = torch.is_autocast_enabled("cpu")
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
            proc._ifb_prefix_max_cpu()
        else:
            proc._ifb_wait_for_gpu(gpu_stream)
        ok, hop = proc._ifb_supports_process_contract()
        if not ok:
            continue
        n_fft = int(fe.n_fft)
        chunk_f32 = (
            audio_chunk
            if isinstance(audio_chunk, np.ndarray) and audio_chunk.dtype == np.float32
            else np.asarray(audio_chunk, dtype=np.float32)
        )
        if chunk_f32.ndim != 1 or len(proc.buffer) + len(chunk_f32) < n_fft:
            continue

        proc.chunk_count += 1
        trusted = proc._ifb_append_and_slide(chunk_f32, max_samples=int(fe.n_samples))
        buffer = proc.buffer
        if not proc._ifb_can_fast_extract(fe, buffer):
            results[idx] = proc._ifb_fallback_emit(len(audio_chunk))
            continue

        proc._ifb_apply_norm_mode(fe, len(buffer))
        n_mels, max_frames, _ = proc._ifb_prepare_filters(fe, n_fft, hop, snapshots)
        frames = len(buffer) // hop
        emit_s, emit_e, core_e, should_emit, info = proc._ifb_plan_emit(frames)
        if should_emit:
            proc.last_emitted_T = core_e
        proc.total_samples_processed += len(audio_chunk)
        proc.is_first = False

        log_buf: torch.Tensor | None = None
        rebased_valid, rebased_nonzero, prev_guard_matched, need_left = 0, False, 0, False
        shift = int(proc.left_samples_dropped) - proc._ifb_dropped
        if (
            trusted
            and shift == 0
            and proc._ifb_valid > 0
            and len(buffer) >= proc._ifb_length
            and (proc._ifb_valid - 1) * hop + n_fft // 2 >= n_fft
        ):
            rebased_valid, proc._ifb_valid, rebased_nonzero = proc._ifb_valid, 0, proc._ifb_guard_nonzero
        elif proc._ifb_valid == 0:
            proc._ifb_clear_valid_state(clear_lazy=True)
        else:
            log_buf = proc._ifb_materialize_log_spec(n_mels, max_frames)
            rebased_valid, rebased_nonzero, prev_guard_matched = proc._ifb_rebase(
                buffer, n_fft, hop, log_buf, trusted_append=trusted, defer_left=True
            )
            need_left = rebased_valid > 0 and shift != 0

        if not rebased_nonzero and not np.any(buffer):
            proc._ifb_clear_valid_state(clear_lazy=True)
            results[idx] = (torch.full((1, n_mels, max(0, emit_e - emit_s)), -1.5, dtype=torch.float32), info)
            continue

        if not use_cuda and log_buf is None:
            log_buf = proc._ifb_materialize_log_spec(n_mels, max_frames)
        start = rebased_valid // _ALIGN_FRAMES * _ALIGN_FRAMES
        pending.append(
            _PendingFbankItem(
                idx=idx,
                proc=proc,
                fe=fe,
                log_buf=log_buf,
                n_mels=n_mels,
                max_frames=max_frames,
                n_fft=n_fft,
                hop=hop,
                frames=frames,
                start=start,
                emit_s=emit_s,
                emit_e=emit_e,
                trusted=trusted,
                rebased_nonzero=rebased_nonzero,
                prev_guard_matched=prev_guard_matched,
                info=info,
                seg_main_len=_stft_segment_len(start, frames, n_fft, hop),
                seg_left_len=_stft_segment_len(0, _ALIGN_FRAMES, n_fft, hop) if need_left else 0,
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
        tuple[torch.Tensor, torch.Tensor, bool, dict[int, list[tuple[int, bool, np.ndarray, int, int]]]],
    ] = {}
    for e_idx, item in enumerate(pending):
        win, mf = item.proc._ifb_window, item.proc._ifb_mel_filters
        assert win is not None and mf is not None
        mf_raw = item.fe.mel_filters
        by_len = groups.setdefault(
            (item.n_fft, item.hop, id(mf_raw), id(win)),
            (win, mf, _is_bytes_backed(mf_raw), {}),
        )[3]
        by_len.setdefault(item.seg_main_len, []).append((e_idx, False, item.proc.buffer, item.start, item.frames))
        if item.seg_left_len > 0:
            by_len.setdefault(item.seg_left_len, []).append((e_idx, True, item.proc.buffer, 0, _ALIGN_FRAMES))

    if use_cuda and device is not None:
        for (n_fft, hop, _, _), (win, mf, mf_imm, by_len) in groups.items():
            seg_groups = list(by_len.items())
            raw_list = _fill_and_raw_log_mel_cuda_coalesced(
                seg_groups, n_fft, hop, win, mf, device, mf_immutable=mf_imm
            )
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
                    (left_raw if is_left else main_raw)[e_idx] = raw_lm[slot]
    else:
        for (n_fft, hop, _, _), (win, mf, _, by_len) in groups.items():
            for seg_len, jobs in by_len.items():
                arr = np.empty((len(jobs), seg_len), dtype=np.float32)
                for slot, (_, _, buf, s_start, s_stop) in enumerate(jobs):
                    _fill_stft_segment(arr[slot], buf, s_start, s_stop, n_fft, hop)
                raw_lm = _batch_raw_log_mel(arr, n_fft, hop, win, mf)
                for slot, (e_idx, is_left, _, _, _) in enumerate(jobs):
                    (left_raw if is_left else main_raw)[e_idx] = raw_lm[slot]

    norm_buckets_gpu: dict[tuple[int, int], list[tuple[int, torch.Tensor, torch.Tensor, dict[str, Any]]]] = {}
    gpu_prefix_jobs: list[_GpuPrefixJob] = []

    for e_idx, item in enumerate(pending):
        proc, fe, log_buf = item.proc, item.fe, item.log_buf
        start, frames, emit_s, emit_e = item.start, item.frames, item.emit_s, item.emit_e
        lr, mr = left_raw[e_idx], main_raw[e_idx]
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

        valid = proc._ifb_update_guard(
            proc.buffer,
            item.n_fft,
            item.hop,
            frames,
            fe,
            trusted=item.trusted,
            rebased_nonzero=item.rebased_nonzero,
            prev_guard_matched=item.prev_guard_matched,
        )

        gpu_target: torch.Tensor | None = None
        stay_gpu = (
            use_cuda
            and device is not None
            and log_buf is None
            and emit_e <= frames
            and mr.is_cuda
            and mr.device == device
            and mr.dtype == torch.float32
        )
        if stay_gpu and emit_s != emit_e:
            if emit_s >= start:
                gpu_target = mr[:, emit_s - start : emit_e - start]
            else:
                stay_gpu = False
        if stay_gpu and device is not None:
            new_end = valid // _ALIGN_FRAMES * _ALIGN_FRAMES
            mid = new_end - start
            prefix_gpu: torch.Tensor | None = None
            prefix_cpu_f: float | None = None
            if start > 0 and proc._ifb_prefix_max_end == start and proc._ifb_prefix_max is not None:
                p = proc._ifb_prefix_max
                if p.device == device:
                    prefix_gpu = p
                elif p.device.type == "cpu":
                    prefix_cpu_f = float(p.item())
            gp = gpu_max_pair[e_idx]
            has_prefix = start == 0 or prefix_gpu is not None or prefix_cpu_f is not None
            if fe.dynamic_log_norm:
                if not (0 < mid < frames - start) or not has_prefix:
                    stay_gpu = False
                else:
                    s_g, t_g = (
                        (gp[1], gp[2]) if (gp is not None and gp[0] == mid) else (mr[:, :mid].max(), mr[:, mid:].max())
                    )
                    target_or_none = None if emit_s == emit_e else gpu_target
                    gpu_prefix_jobs.append(
                        _GpuPrefixJob(
                            proc,
                            new_end,
                            prefix_gpu,
                            prefix_cpu_f,
                            s_g,
                            (item.idx, float(fe.dynamic_range_db), t_g, target_or_none, item.info),
                        )
                    )
            else:
                # Maintain incremental prefix_max on GPU even before the 5s dynamic_log_norm flip
                # so crossing 5s avoids materializing lazy_segs on CPU.
                if 0 < mid < frames - start and gp is not None and gp[0] == mid and has_prefix:
                    gpu_prefix_jobs.append(_GpuPrefixJob(proc, new_end, prefix_gpu, prefix_cpu_f, gp[1]))
                else:
                    proc._ifb_prefix_max = None
                    proc._ifb_prefix_max_end = 0
                if emit_s != emit_e:
                    assert gpu_target is not None
                    floor_g = _cached_gpu_scalar(float(fe.log_floor_db), device)
                    norm_buckets_gpu.setdefault((int(gpu_target.shape[0]), int(gpu_target.shape[1])), []).append(
                        (item.idx, gpu_target, floor_g, item.info)
                    )
            if stay_gpu:
                if emit_s == emit_e:
                    results[item.idx] = (
                        torch.empty((1, item.n_mels, 0), dtype=gpu_out_dtype, device=device),
                        item.info,
                    )
                continue

        if log_buf is None:
            log_buf = proc._ifb_materialize_log_spec(item.n_mels, item.max_frames)
        floor_t = proc._ifb_update_dynamic_floor_cpu(log_buf, start, frames, valid, fe)
        if emit_s == emit_e:
            results[item.idx] = (torch.empty((1, item.n_mels, 0), dtype=torch.float32), item.info)
        else:
            results[item.idx] = (torch.maximum(log_buf[:, :, emit_s:emit_e], floor_t).add_(4.0).div_(4.0), item.info)

    if gpu_prefix_jobs and device is not None:
        cur_stream = torch.cuda.current_stream(device)
        # Batch any CPU->GPU prefix scalar transfers into one non-blocking H2D (zero blocking syncs).
        cpu_floats = [j.prefix_cpu_f for j in gpu_prefix_jobs if j.prefix_gpu is None and j.prefix_cpu_f is not None]
        cpu_floats_gpu = (
            _get_gpu_small_stager(_GPU_F32_STAGERS, torch.float32, device)(
                np.asarray(cpu_floats, dtype=np.float32), device
            )
            if cpu_floats
            else None
        )
        s_vec = _stack_or_view([j.s_g for j in gpu_prefix_jobs])
        p_idxs: list[int] = []
        p_tensors: list[torch.Tensor] = []
        cf_pos = 0
        for bi, job in enumerate(gpu_prefix_jobs):
            p_gpu = job.prefix_gpu
            if p_gpu is None and job.prefix_cpu_f is not None:
                assert cpu_floats_gpu is not None
                p_gpu = cpu_floats_gpu[cf_pos]
                cf_pos += 1
            if p_gpu is not None:
                if p_gpu.is_cuda:
                    p_gpu.record_stream(cur_stream)
                p_idxs.append(bi)
                p_tensors.append(p_gpu)
        if len(p_idxs) == len(gpu_prefix_jobs):
            s_vec = torch.maximum(_stack_or_view(p_tensors), s_vec)
        elif p_idxs:
            s_vec = s_vec.clone()
            p_idx_t = _get_gpu_small_stager(_GPU_I64_STAGERS, torch.int64, device)(
                np.asarray(p_idxs, dtype=np.int64), device
            )
            s_vec.index_copy_(0, p_idx_t, torch.maximum(_stack_or_view(p_tensors), s_vec.index_select(0, p_idx_t)))
        for bi, job in enumerate(gpu_prefix_jobs):
            job.proc._ifb_prefix_max = s_vec[bi]
            job.proc._ifb_prefix_max_end = job.new_end
        dyn_items = [(bi, job.dyn_info) for bi, job in enumerate(gpu_prefix_jobs) if job.dyn_info is not None]
        if dyn_items:
            s_dyn = (
                s_vec if len(dyn_items) == len(gpu_prefix_jobs) else _stack_or_view([s_vec[bi] for bi, _ in dyn_items])
            )
            t_dyn = _stack_or_view([di[2] for _, di in dyn_items])
            max_vec = torch.maximum(s_dyn, t_dyn)
            dyn_ranges = [di[1] for _, di in dyn_items]
            if len(set(dyn_ranges)) == 1:
                floor_vec = max_vec - dyn_ranges[0]
            else:
                dr_t = _get_gpu_small_stager(_GPU_F32_STAGERS, torch.float32, device)(
                    np.asarray(dyn_ranges, dtype=np.float32), device
                )
                floor_vec = max_vec - dr_t
            for dj, (_, (idx, _, _, target, info)) in enumerate(dyn_items):
                if target is not None:
                    norm_buckets_gpu.setdefault((int(target.shape[0]), int(target.shape[1])), []).append(
                        (idx, target, floor_vec[dj], info)
                    )

    for _shape, bucket in norm_buckets_gpu.items():
        if len(bucket) == 1:
            idx, target, floor_g, info = bucket[0]
            mel_out = torch.maximum(target.unsqueeze(0), floor_g).add_(4.0).div_(4.0).to(gpu_out_dtype)
            results[idx] = (mel_out, info)
        else:
            targets = [t for _, t, _, _ in bucket]
            floors = _stack_or_view([f for _, _, f, _ in bucket]).view(-1, 1, 1)
            stacked_view = _try_stack_contiguous_views(targets)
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
        for item in pending:
            item.proc._ifb_last_gpu_stream = gpu_stream

    return results
